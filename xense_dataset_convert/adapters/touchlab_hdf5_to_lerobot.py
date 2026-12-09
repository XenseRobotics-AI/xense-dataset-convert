"""touchlab (xensim-bench) simulation episode HDF5 -> LeRobot v3, via :mod:`touchlab2lerobot`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from ..types import ConvertResult, Format
from ._support import lerobot_totals

TUPLE_OPTIONS = ("state_fields", "image_fields")
CONFIG_OPTIONS = frozenset({
    "robot_type", "task", "fps", "observation_group", "state_fields", "image_fields", "include_goal",
    "split", "vcodec", "allow_incomplete", "allow_synthetic", "show_progress",
})
ACCEPTED_OPTIONS = CONFIG_OPTIONS | {"overwrite"}


def convert(inputs: list[Path], output: Path, options: dict[str, Any]) -> ConvertResult:
    from touchlab2lerobot.config import ConverterConfig
    from touchlab2lerobot.converter import TouchlabToLeRobotConverter

    overrides = {name: options[name] for name in CONFIG_OPTIONS if name in options}
    for name in TUPLE_OPTIONS:
        if overrides.get(name) is not None:
            overrides[name] = tuple(overrides[name])
    written = TouchlabToLeRobotConverter(
        inputs, output, replace(ConverterConfig(), **overrides),
        overwrite=bool(options.get("overwrite", False)),
    ).convert()
    return ConvertResult(Format.TOUCHLAB_HDF5, Format.LEROBOT, Path(written), lerobot_totals(Path(written)))
