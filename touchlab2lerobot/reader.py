"""Read touchlab (xensim-bench) episode HDF5 files.

The layout is touchlab's own ``docs/reference/data_format.md``: one file per
episode, ``actions`` and ``training/observations/*`` with T rows each (the
observation recorded before ``actions[t]`` ran), ``frames/*`` with T+1. From
schema 1.6 RGB streams are not arrays but one MP4 per camera under
``video/``, and the ``video`` group's ``aliases`` attribute maps each logical
observation path onto the MP4 holding its frames.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from .config import ConverterConfig

logger = logging.getLogger(__name__)

MANIFEST = "dataset.json"

CARTESIAN = "cartesian_delta_xyz_rotvec_gripper_v2"
DUAL_CARTESIAN = "dual_cartesian_delta_xyz_rotvec_gripper_v2"
CARTESIAN_NAMES = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper_opening")
# Poses are position [m] then a scalar-first quaternion; touchlab converts
# Isaac Lab's xyzw before it writes the frame.
POSE_NAMES = ("x", "y", "z", "qw", "qx", "qy", "qz")


@dataclass(frozen=True)
class EpisodeRef:
    """One episode file, and what the dataset manifest says about it."""

    path: Path
    manifest: dict[str, Any] = field(default_factory=dict)
    entry: dict[str, Any] = field(default_factory=dict)
    root: Path | None = None


@dataclass
class ImageSource:
    """One RGB stream: its shape, and a way to iterate its first T frames."""

    field: str
    height: int
    width: int
    frames: Callable[[], Iterator[np.ndarray]]


@dataclass
class TouchlabEpisode:
    path: Path
    length: int
    fps: int
    metadata: dict[str, Any]
    result: dict[str, Any]
    state: np.ndarray
    state_names: list[str]
    action: np.ndarray
    action_names: list[str]
    goal: dict[str, np.ndarray]
    images: dict[str, ImageSource]
    file: Any = None

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


def discover_episodes(inputs: list[Path], config: ConverterConfig) -> list[EpisodeRef]:
    """Expand dataset directories, episode directories and files into episodes.

    A directory with a ``dataset.json`` is a touchlab collection: only the
    episodes its manifest accepted are read, in manifest order, so the
    ``rejected/`` attempts never leak in. Any other directory contributes its
    ``*.h5`` files sorted by name; in-progress ``*.partial.h5`` are skipped.
    """
    refs: list[EpisodeRef] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_file():
            refs.append(EpisodeRef(path))
        elif (path / MANIFEST).is_file():
            refs.extend(_manifest_episodes(path, config))
        elif path.is_dir():
            files = sorted(p for p in path.glob("*.h5") if not p.name.endswith(".partial.h5"))
            if not files:
                raise ValueError(f"{path} has neither a {MANIFEST} nor any .h5 episode")
            refs.extend(EpisodeRef(p) for p in files)
        else:
            raise FileNotFoundError(path)
    return refs


def _manifest_episodes(root: Path, config: ConverterConfig) -> list[EpisodeRef]:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    status = manifest.get("status")
    if status != "complete" and not config.allow_incomplete:
        raise ValueError(f"{root} has status {status!r}; pass allow_incomplete to convert it anyway")
    if manifest.get("synthetic") and not config.allow_synthetic:
        raise ValueError(f"{root} is mock (synthetic) data; pass allow_synthetic to convert it anyway")
    if manifest.get("training_allowed") is False or manifest.get("diagnostic"):
        logger.warning("%s is marked diagnostic / not for training", root)
    entries = [
        entry for entry in manifest.get("episodes", [])
        if config.split == "all" or entry.get("split") == config.split
    ]
    if not entries:
        raise ValueError(f"{root} lists no {config.split!r} episodes")
    return [EpisodeRef(root / entry["path"], manifest, entry, root) for entry in entries]


def read_episode(ref: EpisodeRef, config: ConverterConfig) -> TouchlabEpisode:
    """Open one episode and validate it; image frames stay on disk until iterated."""
    import h5py

    handle = h5py.File(ref.path, "r")
    try:
        return _read(handle, ref, config)
    except Exception:
        handle.close()
        raise


def _read(handle: Any, ref: EpisodeRef, config: ConverterConfig) -> TouchlabEpisode:
    path = ref.path
    status = _text(handle.attrs.get("status"))
    if status != "complete":
        raise ValueError(f"{path}: status is {status!r}, not 'complete'")
    metadata = _json_attr(handle, "metadata")
    result = _json_attr(handle, "result")
    group = config.observation_group.strip("/")
    if group not in handle:
        raise ValueError(f"{path} has no {group}/ (only `collect` runs write learner observations)")

    action = np.asarray(handle["actions"][()], dtype=np.float32)
    if action.ndim != 2:
        raise ValueError(f"{path}: actions must be (T, D), got {action.shape}")
    length = len(action)
    if length == 0:
        raise ValueError(f"{path} has no steps")
    expected = ref.entry.get("length")
    if expected is not None and int(expected) != length:
        raise ValueError(f"{path}: {MANIFEST} says {expected} steps, actions has {length}")
    fps = _fps(handle, group, length, ref.manifest, config, path)

    parts, state_names = [], []
    contract = metadata.get("action_contract") or {}
    for name in config.state_fields:
        values = _rows(handle, f"{group}/{name}", length, path)
        parts.append(values)
        state_names.extend(_state_names(name, values.shape[1], metadata, contract))

    goal = {}
    if config.include_goal and f"{group}/goal" in handle:
        for name in sorted(handle[f"{group}/goal"]):
            goal[name] = _rows(handle, f"{group}/goal/{name}", length, path)

    return TouchlabEpisode(
        path=path,
        length=length,
        fps=fps,
        metadata=metadata,
        result=result,
        state=np.concatenate(parts, axis=1),
        state_names=state_names,
        action=action,
        action_names=action_names(contract, action.shape[1]),
        goal=goal,
        images=_images(handle, group, length, config, path),
        file=handle,
    )


def _fps(handle: Any, group: str, length: int, manifest: dict[str, Any], config: ConverterConfig, path: Path) -> int:
    """The declared fps, else the control period; the time axis must agree either way."""
    times = handle.get(f"{group.split('/')[0]}/time_s")
    if times is None:
        times = handle["frames/time_s"]
    times = np.asarray(times[:length], dtype=np.float64)
    if len(times) != length:
        raise ValueError(f"{path}: time_s has {len(times)} rows, actions has {length}")
    period = manifest.get("control_dt_s")
    if period is None:
        if length < 2:
            raise ValueError(f"{path}: one step and no control_dt_s, so fps is unknown; set fps")
        period = float(np.median(np.diff(times)))
    fps = config.fps or round(1.0 / float(period))
    if length > 1:
        drift = np.abs(np.diff(times) - 1.0 / fps).max()
        if drift > 1e-6:
            raise ValueError(f"{path}: time_s is not a uniform {fps} Hz grid (off by up to {drift:.3g} s)")
    return int(fps)


def _rows(handle: Any, name: str, length: int, path: Path) -> np.ndarray:
    if name not in handle:
        raise ValueError(f"{path} has no {name}")
    values = np.asarray(handle[name][()])
    if len(values) != length:
        raise ValueError(f"{path}: {name} has {len(values)} rows, actions has {length}")
    return values.reshape(length, -1).astype(np.float32)


def _state_names(field_name: str, width: int, metadata: dict[str, Any], contract: dict[str, Any]) -> list[str]:
    base = field_name.rsplit("/", 1)[-1]
    if base.endswith("_pose") and width == 7:
        return [f"{base.removesuffix('_pose')}.{axis}" for axis in POSE_NAMES]
    if base == "joints":
        names = metadata.get("proprio_joint_names")
        if names and len(names) == width:
            return [str(name) for name in names]
        # Parallel-gripper arms record [arm joints..., gripper_opening]; only the
        # joint-action contracts write the column names out.
        if contract.get("name") == CARTESIAN:
            return [f"joint{i}" for i in range(1, width)] + ["gripper_opening"]
    return [f"{base}_{i}" for i in range(width)]


def action_names(contract: dict[str, Any], width: int) -> list[str]:
    """Per-column names for the recorded action contract, generic past the known ones."""
    name = contract.get("name")
    joints = list(contract.get("arm_joint_names") or [])
    arms = list(contract.get("arms") or [])
    if name == CARTESIAN:
        names = list(CARTESIAN_NAMES)
    elif name == DUAL_CARTESIAN:
        names = [f"{side}_{axis}" for side in ("left", "right") for axis in CARTESIAN_NAMES]
    elif joints and arms and len(joints) % len(arms) == 0:
        per_arm = len(joints) // len(arms)
        names = [
            entry
            for index, side in enumerate(arms)
            for entry in [*joints[index * per_arm:(index + 1) * per_arm], f"{side}_gripper_opening"]
        ]
    elif joints:
        names = [*joints, "gripper_opening"]
    else:
        names = []
    return names if len(names) == width else [f"action_{i}" for i in range(width)]


def image_key(field_name: str) -> str:
    """``vision/rgb`` -> ``vision``, ``vision/inspection/rgb`` -> ``inspection``,
    ``tactile/left/rgb`` -> ``tactile_left``."""
    parts = field_name.strip("/").split("/")
    if parts[-1] == "rgb" and len(parts) > 1:
        parts = parts[:-1]
    if parts[0] == "vision" and len(parts) > 1:
        parts = parts[1:]
    return "_".join(parts)


def _images(handle: Any, group: str, length: int, config: ConverterConfig, path: Path) -> dict[str, ImageSource]:
    aliases, videos = {}, {}
    if "video" in handle:
        aliases = json.loads(_text(handle["video"].attrs.get("aliases")) or "{}")

        def embedded(_: str, item: Any) -> None:
            # Each MP4 names the frame path it replaces, e.g. frames/observable/vision/rgb.
            if "source" in item.attrs:
                videos[_text(item.attrs["source"])] = item

        handle["video"].visititems(embedded)
    prefix = group + "/"
    available: dict[str, ImageSource] = {}
    for name, alias in aliases.items():
        if name.startswith(prefix):
            field_name = name[len(prefix):]
            source = alias.get("source")
            if source not in videos:
                raise ValueError(f"{path}: {name} aliases {source!r}, which no video/ stream holds")
            available[field_name] = _video_source(videos[source], field_name, alias, length, path)

    def stored(name: str, item: Any) -> None:
        shape = getattr(item, "shape", ())
        if len(shape) == 4 and shape[-1] == 3 and item.dtype == np.uint8 and name not in available:
            available[name] = _array_source(item, name, length, path)

    handle[group].visititems(stored)
    if config.image_fields is None:
        chosen = sorted(available)
    else:
        missing = [name for name in config.image_fields if name not in available]
        if missing:
            raise ValueError(f"{path} has no RGB stream {missing} under {group}/; has {sorted(available)}")
        chosen = list(config.image_fields)
    images = {image_key(name): available[name] for name in chosen}
    if len(images) != len(chosen):
        raise ValueError(f"image fields {chosen} collapse onto the same feature names {sorted(images)}")
    return images


def _video_source(video: Any, name: str, alias: dict[str, Any], length: int, path: Path) -> ImageSource:
    frames = int(alias.get("frames", video.attrs.get("frames", 0)))
    if frames < length:
        raise ValueError(f"{path}: {name} has {frames} video frames, actions has {length}")

    def iterate() -> Iterator[np.ndarray]:
        import av

        with av.open(io.BytesIO(video[()].tobytes())) as container:
            stream = container.streams.video[0]
            count = 0
            for frame in container.decode(stream):
                yield frame.to_ndarray(format="rgb24")
                count += 1
                if count == length:
                    return
        raise ValueError(f"{path}: {video.name} decoded to {count} frames, expected {length}")

    return ImageSource(name, int(video.attrs["height"]), int(video.attrs["width"]), iterate)


def _array_source(dataset: Any, name: str, length: int, path: Path) -> ImageSource:
    if len(dataset) < length:
        raise ValueError(f"{path}: {name} has {len(dataset)} frames, actions has {length}")

    def iterate() -> Iterator[np.ndarray]:
        for index in range(length):
            yield np.asarray(dataset[index])

    return ImageSource(name, int(dataset.shape[1]), int(dataset.shape[2]), iterate)


def _json_attr(handle: Any, name: str) -> dict[str, Any]:
    value = handle.attrs.get(name)
    return json.loads(_text(value)) if value is not None else {}


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)
