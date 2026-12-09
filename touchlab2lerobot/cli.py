"""Command-line entry point for touchlab HDF5 to LeRobot conversion."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

from .config import SPLITS, ConverterConfig
from .converter import TouchlabToLeRobotConverter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert touchlab simulation episodes (HDF5) to LeRobot v3")
    parser.add_argument(
        "inputs", nargs="+",
        help="A collection directory (with dataset.json), a directory of .h5 episodes, or .h5 files",
    )
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--robot-type", help="Default: the run's robot_preset + '_sim', e.g. flexiv_xense_sim")
    parser.add_argument("--task", help="Default: the run's task id, e.g. mahjong_sort")
    parser.add_argument("--fps", type=int, help="Default: 1 / control_dt_s")
    parser.add_argument("--split", choices=SPLITS, default="all", help="Which dataset.json split to read")
    parser.add_argument(
        "--images", help="Comma-separated RGB fields under the observation group, e.g. vision/rgb,tactile/left/rgb "
        "(default: all of them)",
    )
    parser.add_argument(
        "--state-fields", help="Comma-separated fields concatenated into observation.state "
        "(default: proprio/ee_pose,proprio/joints)",
    )
    parser.add_argument("--observation-group", help="Default: training/observations")
    parser.add_argument("--include-goal", action="store_true", help="Also write goal/* as observation.goal.*")
    parser.add_argument("--vcodec", choices=("h264", "hevc", "av1"), help="Default: h264")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Disable the per-episode progress bar")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    values = {
        "robot_type": args.robot_type,
        "task": args.task,
        "fps": args.fps,
        "observation_group": args.observation_group,
        "vcodec": args.vcodec,
        "image_fields": _fields(args.images),
        "state_fields": _fields(args.state_fields),
    }
    config = replace(
        ConverterConfig(),
        **{key: value for key, value in values.items() if value is not None},
        split=args.split,
        include_goal=args.include_goal,
        allow_incomplete=args.allow_incomplete,
        allow_synthetic=args.allow_synthetic,
        show_progress=not args.no_progress,
    )
    TouchlabToLeRobotConverter(args.inputs, args.output, config, overwrite=args.overwrite).convert()
    return 0


def _fields(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    return tuple(part.strip() for part in value.split(",") if part.strip())
