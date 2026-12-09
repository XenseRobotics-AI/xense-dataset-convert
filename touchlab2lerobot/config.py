"""Configuration for touchlab simulation HDF5 to LeRobot conversion."""

from __future__ import annotations

from dataclasses import dataclass

SPLITS = ("all", "train", "validation")


@dataclass(frozen=True)
class ConverterConfig:
    """What to read from each episode, and how to label the dataset.

    ``None`` means "take it from the recording": the robot type from the run's
    ``robot_preset``, the task from the run's task id, the fps from the
    control period.
    """

    robot_type: str | None = None
    task: str | None = None
    fps: int | None = None
    # The learner view touchlab's own DemonstrationDataset trains on; each row
    # is the observation recorded *before* actions[t] was executed.
    observation_group: str = "training/observations"
    state_fields: tuple[str, ...] = ("proprio/ee_pose", "proprio/joints")
    # Paths relative to observation_group, e.g. "vision/rgb". None = every RGB
    # stream the group holds.
    image_fields: tuple[str, ...] | None = None
    include_goal: bool = False
    split: str = "all"
    vcodec: str = "h264"
    allow_incomplete: bool = False
    allow_synthetic: bool = False
    show_progress: bool = True

    def __post_init__(self) -> None:
        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")
        if not self.state_fields:
            raise ValueError("state_fields must not be empty")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {', '.join(SPLITS)}, got {self.split!r}")
