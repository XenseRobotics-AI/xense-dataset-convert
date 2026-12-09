# touchlab2lerobot

Convert the simulation demonstrations that
[xensim-bench](https://github.com/XenseRobotics-AI/xensim-bench) (`touchlab
collect`) records into a LeRobot **v3.0** dataset. The source layout is
touchlab's own `docs/reference/data_format.md`: one HDF5 per episode, schema
1.5 or 1.6, with RGB stored either as arrays or, from 1.6, as one MP4 per camera
embedded in the file.

## Usage

```bash
touchlab2lerobot /data/simdata/mahjong-flexiv-seed42 \
  -o /data/simdata/mahjong-flexiv-seed42_lerobot
```

An input is a collection directory (one with `dataset.json`), a directory of
`*.h5` episodes, or individual `.h5` files; repeat it for more. A collection
contributes only the episodes its manifest accepted, in manifest order, so
`rejected/` never leaks in. A collection whose `status` is not `complete` or
that is marked `synthetic` is refused unless `--allow-incomplete` /
`--allow-synthetic` is passed, the same two guards touchlab's
`DemonstrationDataset` applies.

Useful flags: `--split {all,train,validation}` (default `all`), `--task`,
`--robot-type`, `--fps`, `--images`, `--state-fields`, `--include-goal`,
`--vcodec {h264,hevc,av1}`, `--overwrite`.

For MCAP, convert the result with `lerobot2mcap`:

```bash
lerobot2mcap convert /data/simdata/mahjong-flexiv-seed42_lerobot \
  -o /data/simdata/mahjong-flexiv-seed42_mcap
```

## What it reads

Everything comes from the learner view, `training/observations/`, whose row *t*
is the observation recorded before `actions[t]` ran (`--observation-group
policy_inputs` reads the policy's view instead). `frames/*` (T+1 rows) and the
privileged simulator truth are not exported.

| Source | Becomes |
|---|---|
| `training/observations/proprio/ee_pose` | `observation.state` `ee.x/y/z`, `ee.qw/qx/qy/qz` |
| `training/observations/proprio/joints` | `observation.state` `joint1..N`, `gripper_opening` |
| `actions` | `action`, as recorded |
| `training/observations/<field>/rgb` | `observation.images.<key>` |
| `training/observations/goal/*` | `observation.goal.<name>`, only with `--include-goal` |
| `dataset.json`, file `metadata` / `result` | `meta/sources.json` |

Image keys drop the trailing `rgb` and a leading `vision/`: `vision/rgb` →
`vision`, `vision/inspection/rgb` → `inspection`, `tactile/left/rgb` →
`tactile_left`. Embedded MP4s are found through the `video` group's `aliases`
attribute, matched against each stream's `source` attribute, the way touchlab's
`EpisodeReader` resolves them.

## Conversion conventions

- **Quaternion**: scalar first (`wxyz`), as touchlab writes it. It has already
  been converted from Isaac Lab's `xyzw` at record time.
- **Joint names**: taken from `metadata.proprio_joint_names` when present (the
  joint-action contracts write it). For the 7-dim Cartesian contract, the
  parallel-gripper layout `[arm joints..., gripper_opening]` is assumed. Any
  other layout gets generic `joints_<i>` names.
- **Action**: copied unchanged, so it stays in touchlab's normalized units. For
  `cartesian_delta_xyz_rotvec_gripper_v2` that is `dx dy dz drx dry drz` in
  [-1, 1] plus an absolute `gripper_opening` in [0, 1], where 1 is open. The
  physical scales (`translation_step_m`, `rotation_step_rad`,
  `max_half_opening_m`) are in `meta/sources.json` under the manifest's
  `action_scales`. The dual Cartesian and joint-position contracts get their
  column names from the contract.
- **Time axis**: the fps is `1 / control_dt_s` from the manifest, or the
  median step of `training/time_s` without one. It is then checked: a time
  axis that is not a uniform grid at that fps is rejected rather than
  resampled.
- **Robot type**: `<robot_preset>_sim` from the run config, e.g.
  `flexiv_xense_sim`. `--robot-type` overrides it.
- **Task**: the run's task id (`mahjong_sort`), unless `--task` gives a
  sentence.
- **Goal**: off by default. For `mahjong_sort` the goal (box origin,
  inspection point, eight target cells) is constant within an episode. It is
  derived from the robot's home pose rather than the seed, so it does not
  vary between episodes either.
- **Video**: frames are decoded and handed to LeRobot's writer, which
  re-encodes to `yuv420p` (h264 by default). The source is `libx264rgb`, i.e.
  full-resolution colour, so the 4:2:0 chroma subsampling alone caps the
  rendered scene camera at about 32 dB PSNR. It measured 29 dB against the
  source after LeRobot's default CRF; the tactile cameras measured 39-40 dB.
  On lerobot 0.6 frames go straight to the encoder (`streaming_encoding`); on
  0.5 they take the PNG route on four threads.

## Measured

On `mahjong-flexiv-seed42`: one episode, 2225 steps at 10 Hz, four cameras.

| Step | Time | Size |
|---|---|---|
| HDF5 → LeRobot, lerobot 0.6.1 | 16 s | 46 MB |
| HDF5 → LeRobot, lerobot 0.5.1 | 18 s | 46 MB |
| LeRobot → MCAP (`lerobot2mcap`) | 88 s | 101 MB |

Without `streaming_encoding`, lerobot 0.6.1 took 144 s, and the decoded frames
were byte-identical. Read back through `LeRobotDataset`, state and action equal
the source exactly. `tests/validate_mcap.py` passes on the MCAP.
