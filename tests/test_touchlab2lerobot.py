from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
av = pytest.importorskip("av")

from touchlab2lerobot.config import ConverterConfig  # noqa: E402
from touchlab2lerobot.converter import TouchlabToLeRobotConverter, build_features  # noqa: E402
from touchlab2lerobot.reader import EpisodeRef, action_names, image_key, read_episode  # noqa: E402

CARTESIAN = "cartesian_delta_xyz_rotvec_gripper_v2"


def _mp4(frames: np.ndarray, fps: int = 10) -> np.ndarray:
    """Encode the way touchlab does (libx264rgb), but lossless so pixels compare exactly."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("libx264rgb", rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0"}
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def _frames(count: int, height: int, width: int, seed: int) -> np.ndarray:
    # Flat per-frame colours: distinct enough to catch an off-by-one, and cheap to encode.
    colours = np.random.default_rng(seed).integers(0, 256, (count, 1, 1, 3), dtype=np.uint8)
    return np.broadcast_to(colours, (count, height, width, 3)).copy()


def write_episode(
    path: Path,
    length: int = 5,
    *,
    status: str = "complete",
    seed: int = 42,
    video: bool = True,
    time_s: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """A schema-1.6-shaped touchlab episode: T actions, T+1 frames, RGB as embedded MP4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    frames_time = np.arange(length + 1) * 0.1 if time_s is None else time_s
    arrays = {
        "actions": rng.uniform(-1, 1, (length, 7)),
        "ee_pose": rng.normal(size=(length + 1, 7)).astype(np.float32),
        "joints": rng.normal(size=(length + 1, 8)).astype(np.float32),
        "scene": _frames(length + 1, 8, 12, seed),
        "tactile": _frames(length + 1, 14, 8, seed + 1),
    }
    with h5py.File(path, "w") as f:
        f.attrs["status"] = status
        f.attrs["schema_version"] = "1.6"
        f.attrs["metadata"] = json.dumps({
            "action_contract": {"name": CARTESIAN, "dimension": 7},
            "config": {"task": "mahjong_sort", "robot_preset": "flexiv_xense"},
            "seed": seed,
        })
        f.attrs["result"] = json.dumps({"task": "mahjong_sort", "seed": seed, "success": True})
        f["actions"] = arrays["actions"]
        f["frames/time_s"] = frames_time
        f["frames/observable/proprio/ee_pose"] = arrays["ee_pose"]
        f["frames/observable/proprio/joints"] = arrays["joints"]
        f["training/time_s"] = frames_time[:-1]
        f["training/observations/proprio/ee_pose"] = arrays["ee_pose"][:-1]
        f["training/observations/proprio/joints"] = arrays["joints"][:-1]
        f["training/observations/goal/box_origin"] = np.tile([0.4, -0.1, 0.4], (length, 1))
        f["training/observations/goal/target_positions"] = np.zeros((length, 8, 3))
        streams = {"vision/rgb": arrays["scene"], "tactile/left/rgb": arrays["tactile"]}
        if video:
            aliases = {}
            for name, frames in streams.items():
                item = f.create_dataset(f"video/observable/{name}", data=_mp4(frames))
                item.attrs.update(source=f"frames/observable/{name}", frames=length + 1,
                                  height=frames.shape[1], width=frames.shape[2])
                aliases[f"training/observations/{name}"] = {"source": f"frames/observable/{name}", "frames": length}
            f["video"].attrs["aliases"] = json.dumps(aliases)
        else:
            for name, frames in streams.items():
                f[f"training/observations/{name}"] = frames[:-1]
    return arrays


def write_collection(root: Path, splits=("train", "validation"), **manifest) -> list[dict[str, np.ndarray]]:
    episodes, entries = [], []
    for index, split in enumerate(splits):
        relative = f"episodes/episode_{index:06d}.h5"
        episodes.append(write_episode(root / relative, seed=index))
        entries.append({"path": relative, "seed": index, "length": 5, "split": split})
    write_episode(root / "rejected" / "episode_000099.h5", seed=99)
    (root / "dataset.json").write_text(json.dumps({
        "status": "complete", "synthetic": False, "task": "mahjong_sort",
        "control_dt_s": 0.1, "episodes": entries, **manifest,
    }))
    return episodes


class FakeDataset:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.frames = []
        self.episodes = []
        self.finalized = False

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        self.episodes.append(self.frames)
        self.frames = []

    def finalize(self):
        self.finalized = True


def convert(inputs, output, **config):
    created = {}

    def factory(**kwargs):
        created["dataset"] = FakeDataset(**kwargs)
        return created["dataset"]

    config.setdefault("show_progress", False)
    TouchlabToLeRobotConverter(
        [inputs] if isinstance(inputs, Path) else inputs, output, ConverterConfig(**config), dataset_factory=factory,
    ).convert()
    return created["dataset"]


def test_collection_converts_accepted_episodes_with_pixels_aligned(tmp_path):
    episodes = write_collection(tmp_path / "run")
    dataset = convert(tmp_path / "run", tmp_path / "out")

    assert dataset.finalized
    assert dataset.kwargs["fps"] == 10
    assert dataset.kwargs["robot_type"] == "flexiv_xense_sim"
    assert dataset.kwargs["repo_id"] == "out"
    # Both manifest episodes, never the one under rejected/.
    assert [len(frames) for frames in dataset.episodes] == [5, 5]

    features = dataset.kwargs["features"]
    assert features["observation.state"]["names"][:7] == ["ee.x", "ee.y", "ee.z", "ee.qw", "ee.qx", "ee.qy", "ee.qz"]
    assert features["observation.state"]["names"][7:] == [f"joint{i}" for i in range(1, 8)] + ["gripper_opening"]
    assert features["action"]["names"] == ["dx", "dy", "dz", "drx", "dry", "drz", "gripper_opening"]
    assert features["observation.images.vision"]["shape"] == (8, 12, 3)
    assert features["observation.images.tactile_left"]["shape"] == (14, 8, 3)
    assert not any(key.startswith("observation.goal") for key in features)

    for source, frames in zip(episodes, dataset.episodes):
        for step, frame in enumerate(frames):
            # training/observations[t] is the frame before actions[t], never frame t+1.
            np.testing.assert_array_equal(frame["observation.state"][:7], source["ee_pose"][step])
            np.testing.assert_array_equal(frame["observation.state"][7:], source["joints"][step])
            np.testing.assert_array_equal(frame["action"], source["actions"][step].astype(np.float32))
            np.testing.assert_array_equal(frame["observation.images.vision"], source["scene"][step])
            np.testing.assert_array_equal(frame["observation.images.tactile_left"], source["tactile"][step])
            assert frame["task"] == "mahjong_sort"

    sources = json.loads((tmp_path / "out" / "meta" / "sources.json").read_text())
    assert [entry["split"] for entry in sources["episodes"]] == ["train", "validation"]
    assert sources["episodes"][0]["images"] == {"tactile_left": "tactile/left/rgb", "vision": "vision/rgb"}
    assert sources["manifests"][str(tmp_path / "run")]["task"] == "mahjong_sort"
    assert sources["robot_type"] == "flexiv_xense_sim"


def test_split_selects_manifest_episodes(tmp_path):
    write_collection(tmp_path / "run", splits=("train", "validation", "train"))
    dataset = convert(tmp_path / "run", tmp_path / "out", split="validation")
    assert len(dataset.episodes) == 1


def test_overrides_and_goal(tmp_path):
    write_collection(tmp_path / "run", splits=("train",))
    dataset = convert(
        tmp_path / "run", tmp_path / "out",
        robot_type="custom", task="sort the tiles", include_goal=True, image_fields=("vision/rgb",),
    )
    features = dataset.kwargs["features"]
    assert dataset.kwargs["robot_type"] == "custom"
    assert features["observation.goal.box_origin"]["shape"] == (3,)
    assert features["observation.goal.target_positions"]["shape"] == (24,)
    assert [key for key in features if key.startswith("observation.images")] == ["observation.images.vision"]
    frame = dataset.episodes[0][0]
    assert frame["task"] == "sort the tiles"
    np.testing.assert_allclose(frame["observation.goal.box_origin"], [0.4, -0.1, 0.4], rtol=1e-6)


def test_plain_array_images_when_video_storage_is_off(tmp_path):
    source = write_episode(tmp_path / "episode.h5", video=False)
    dataset = convert(tmp_path / "episode.h5", tmp_path / "out")
    frames = dataset.episodes[0]
    np.testing.assert_array_equal(frames[3]["observation.images.vision"], source["scene"][3])
    # No dataset.json: the fps comes from the time axis.
    assert dataset.kwargs["fps"] == 10


def test_directory_of_episodes_skips_partial_files(tmp_path):
    write_episode(tmp_path / "eps" / "a.h5", seed=1)
    write_episode(tmp_path / "eps" / "b.h5", seed=2)
    (tmp_path / "eps" / "c.partial.h5").write_bytes(b"")
    dataset = convert(tmp_path / "eps", tmp_path / "out")
    assert len(dataset.episodes) == 2


@pytest.mark.parametrize(
    ("manifest", "options", "message"),
    [
        ({"status": "incomplete"}, {}, "status 'incomplete'"),
        ({"synthetic": True}, {}, "synthetic"),
    ],
)
def test_manifest_guards(tmp_path, manifest, options, message):
    write_collection(tmp_path / "run", splits=("train",), **manifest)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path / "run", tmp_path / "out", **options)


def test_manifest_guards_can_be_lifted(tmp_path):
    write_collection(tmp_path / "run", splits=("train",), status="incomplete", synthetic=True)
    dataset = convert(tmp_path / "run", tmp_path / "out", allow_incomplete=True, allow_synthetic=True)
    assert len(dataset.episodes) == 1


def test_episode_still_recording_is_refused(tmp_path):
    write_episode(tmp_path / "episode.h5", status="recording")
    with pytest.raises(ValueError, match="not 'complete'"):
        convert(tmp_path / "episode.h5", tmp_path / "out")


def test_irregular_time_axis_is_refused(tmp_path):
    write_episode(tmp_path / "episode.h5", time_s=np.array([0.0, 0.1, 0.2, 0.35, 0.4, 0.5]))
    with pytest.raises(ValueError, match="not a uniform 10 Hz grid"):
        convert(tmp_path / "episode.h5", tmp_path / "out")


def test_missing_image_field_names_the_available_ones(tmp_path):
    write_episode(tmp_path / "episode.h5")
    with pytest.raises(ValueError, match="tactile/left/rgb"):
        convert(tmp_path / "episode.h5", tmp_path / "out", image_fields=("vision/wrist/rgb",))


def test_existing_output_is_kept_unless_overwrite(tmp_path):
    write_episode(tmp_path / "episode.h5")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        convert(tmp_path / "episode.h5", tmp_path / "out")


def test_overwrite_keeps_the_old_output_when_the_input_is_bad(tmp_path):
    write_episode(tmp_path / "episode.h5", status="recording")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep").write_text("previous conversion")
    with pytest.raises(ValueError, match="not 'complete'"):
        TouchlabToLeRobotConverter(
            [tmp_path / "episode.h5"], tmp_path / "out", ConverterConfig(show_progress=False),
            overwrite=True, dataset_factory=FakeDataset,
        ).convert()
    assert (tmp_path / "out" / "keep").exists()


def test_feature_layout_is_stable_across_episodes(tmp_path):
    write_episode(tmp_path / "episode.h5")
    episode = read_episode(EpisodeRef(tmp_path / "episode.h5"), ConverterConfig())
    try:
        assert build_features(episode) == build_features(episode)
        assert list(build_features(episode)) == sorted(build_features(episode))
    finally:
        episode.close()


def test_image_keys():
    assert image_key("vision/rgb") == "vision"
    assert image_key("vision/inspection/rgb") == "inspection"
    assert image_key("vision/wrist/rgb") == "wrist"
    assert image_key("tactile/left/rgb") == "tactile_left"


def test_action_names_follow_the_contract():
    assert action_names({"name": CARTESIAN}, 7)[-1] == "gripper_opening"
    dual = action_names({"name": "dual_" + CARTESIAN}, 14)
    assert dual[0] == "left_dx" and dual[13] == "right_gripper_opening"
    single = action_names({"arm_joint_names": [f"joint{i}" for i in range(1, 8)]}, 8)
    assert single == [f"joint{i}" for i in range(1, 8)] + ["gripper_opening"]
    joints = [f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
    both = action_names({"arms": ["left", "right"], "arm_joint_names": joints}, 16)
    assert both[7] == "left_gripper_opening" and both[8] == "right_joint1" and both[15] == "right_gripper_opening"
    # A width the contract does not explain falls back to generic names.
    assert action_names({"name": CARTESIAN}, 26) == [f"action_{i}" for i in range(26)]
