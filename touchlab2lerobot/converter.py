"""touchlab episode HDF5 conversion to LeRobot v3."""

from __future__ import annotations

import copy
import inspect
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from .config import ConverterConfig
from .reader import EpisodeRef, TouchlabEpisode, discover_episodes, read_episode

logger = logging.getLogger(__name__)

SOURCES_PATH = "meta/sources.json"


class DatasetWriter(Protocol):
    def add_frame(self, frame: dict[str, Any]) -> None: ...
    def save_episode(self) -> None: ...
    def finalize(self) -> None: ...


def build_features(episode: TouchlabEpisode) -> dict[str, dict[str, Any]]:
    # Shapes are tuples: lerobot 0.5's add_frame compares them to the array's
    # shape as-is, and a list never equals a tuple.
    features: dict[str, dict[str, Any]] = {
        "action": {"dtype": "float32", "shape": (len(episode.action_names),), "names": episode.action_names},
        "observation.state": {"dtype": "float32", "shape": (len(episode.state_names),), "names": episode.state_names},
    }
    for name, values in episode.goal.items():
        width = values.shape[1]
        features[f"observation.goal.{name}"] = {
            "dtype": "float32", "shape": (width,), "names": [f"{name}_{i}" for i in range(width)],
        }
    for key, image in episode.images.items():
        features[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": (image.height, image.width, 3),
            "names": ["height", "width", "channels"],
        }
    return {key: features[key] for key in sorted(features)}


def writer_kwargs(dataset_cls: Any) -> dict[str, Any]:
    """Skip the per-frame PNG round trip where this lerobot can.

    lerobot 0.6 can feed frames straight to the encoder (``streaming_encoding``);
    on one 2225-step, four-camera episode that took the conversion from 144 s to
    13 s with byte-identical decoded frames. 0.5 lacks it, so its PNG writes at
    least go to background threads.
    """
    parameters = inspect.signature(dataset_cls.create).parameters
    if "streaming_encoding" in parameters:
        return {"streaming_encoding": True}
    if "image_writer_threads" in parameters:
        return {"image_writer_threads": 4}
    return {}


def resolve_robot_type(config: ConverterConfig, episode: TouchlabEpisode) -> str:
    """The configured robot type, else the run's preset tagged as simulated."""
    if config.robot_type:
        return config.robot_type
    preset = (episode.metadata.get("config") or {}).get("robot_preset")
    return f"{preset}_sim" if preset else "touchlab_sim"


def resolve_task(config: ConverterConfig, episode: TouchlabEpisode, ref: EpisodeRef) -> str:
    if config.task:
        return config.task
    task = episode.result.get("task") or ref.manifest.get("task") or (episode.metadata.get("config") or {}).get("task")
    if not task:
        raise ValueError(f"{episode.path} names no task; pass one")
    return str(task)


class TouchlabToLeRobotConverter:
    """Convert touchlab demonstration episodes into one LeRobot dataset."""

    def __init__(
        self,
        inputs: list[str | Path],
        output_root: str | Path,
        config: ConverterConfig | None = None,
        overwrite: bool = False,
        dataset_factory: Callable[..., DatasetWriter] | None = None,
    ):
        self.inputs = [Path(path).expanduser() for path in inputs]
        self.output_root = Path(output_root).expanduser().resolve()
        self.config = config or ConverterConfig()
        self.overwrite = overwrite
        self.dataset_factory = dataset_factory or self._default_dataset_factory

    @staticmethod
    def _default_dataset_factory(video_codec: str | None = None, **kwargs: Any) -> DatasetWriter:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as error:
            raise ImportError("lerobot is required to write the dataset") from error
        from mcap2lerobot.converter import encoder_kwargs

        # lerobot annotates the features dict it is handed; keep ours pristine
        # for the per-episode layout check.
        kwargs["features"] = copy.deepcopy(kwargs["features"])
        kwargs.update(encoder_kwargs(LeRobotDataset, video_codec))
        kwargs.update(writer_kwargs(LeRobotDataset))
        return LeRobotDataset.create(**kwargs)

    def convert(self) -> Path:
        refs = discover_episodes(self.inputs, self.config)
        if not refs:
            raise ValueError("No touchlab episodes found")
        if self.output_root.exists() and not self.overwrite:
            raise FileExistsError(f"Output already exists: {self.output_root}")

        # Validate the first episode before anything on disk is created or
        # replaced, so a bad input never costs a previous good conversion.
        first = read_episode(refs[0], self.config)
        try:
            features = build_features(first)
            robot_type = resolve_robot_type(self.config, first)
        except Exception:
            first.close()
            raise
        if self.output_root.exists():
            shutil.rmtree(self.output_root)
        logger.info(
            "Creating LeRobot v3 dataset at %s (%d episode(s), fps=%d, robot_type=%s)",
            self.output_root, len(refs), first.fps, robot_type,
        )
        dataset = self.dataset_factory(
            repo_id=self.output_root.name,
            root=self.output_root,
            fps=first.fps,
            robot_type=robot_type,
            features=features,
            use_videos=bool(first.images),
            video_codec=self.config.vcodec,
        )
        sources: list[dict[str, Any]] = []
        try:
            episode: TouchlabEpisode | None = first
            for index, ref in enumerate(refs):
                episode = episode or read_episode(ref, self.config)
                try:
                    if build_features(episode) != features:
                        raise ValueError(f"{episode.path}: feature layout differs from {first.path}")
                    if episode.fps != first.fps:
                        raise ValueError(f"{episode.path}: {episode.fps} fps, the dataset is {first.fps}")
                    task = resolve_task(self.config, episode, ref)
                    self._write_episode(dataset, episode, task, index, len(refs))
                    sources.append(_source_record(ref, episode, index, task))
                finally:
                    episode.close()
                    episode = None
            dataset.finalize()
        except Exception:
            first.close()
            finalize = getattr(dataset, "finalize", None)
            if callable(finalize):
                try:
                    finalize()
                except Exception:
                    pass
            raise
        self._write_sources(refs, sources, robot_type)
        logger.info("Converted %d episode(s) to %s", len(sources), self.output_root)
        return self.output_root

    def _write_episode(
        self, dataset: DatasetWriter, episode: TouchlabEpisode, task: str, index: int, total: int
    ) -> None:
        streams = {key: image.frames() for key, image in episode.images.items()}
        steps = range(episode.length)
        if self.config.show_progress:
            from tqdm import tqdm

            steps = tqdm(steps, desc=f"Episode {index + 1}/{total}", unit="frame")
        for step in steps:
            frame: dict[str, Any] = {
                "observation.state": episode.state[step],
                "action": episode.action[step],
                "task": task,
            }
            for name, values in episode.goal.items():
                frame[f"observation.goal.{name}"] = values[step]
            for key, stream in streams.items():
                frame[f"observation.images.{key}"] = next(stream)
            dataset.add_frame(frame)
        dataset.save_episode()

    def _write_sources(self, refs: list[EpisodeRef], episodes: list[dict[str, Any]], robot_type: str) -> None:
        """Provenance LeRobot does not carry: the touchlab manifests and per-episode metadata.

        The actions stay in touchlab's normalized units; ``action_scales`` is
        what turns them back into metres and radians.
        """
        manifests = {}
        for ref in refs:
            if ref.root is not None:
                manifests.setdefault(str(ref.root), ref.manifest)
        record = {
            "converter": "touchlab2lerobot",
            "version": _version(),
            "robot_type": robot_type,
            "config": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in vars(self.config).items()
            },
            "manifests": manifests,
            "episodes": episodes,
        }
        path = self.output_root / SOURCES_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=_jsonable) + "\n", encoding="utf-8")


def _source_record(ref: EpisodeRef, episode: TouchlabEpisode, index: int, task: str) -> dict[str, Any]:
    return {
        "episode_index": index,
        "path": str(ref.path),
        "length": episode.length,
        "task": task,
        "split": ref.entry.get("split"),
        "seed": episode.metadata.get("seed", ref.entry.get("seed")),
        "images": {key: image.field for key, image in episode.images.items()},
        "metadata": episode.metadata,
        "result": episode.result,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _version() -> str:
    from xense_dataset_convert._version import resolve_version

    return resolve_version()
