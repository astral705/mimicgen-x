# MimicGen-X

MimicGen-X generates cross-embodiment demonstrations and renders cross-view observations.

## Merge Scope

This repository starts from `Hwangye/mimicgen@cross-embodiment`, which keeps the
MimicGen task, data-generation, and paired source-demo workflow intact. The
cross-view functionality is a minimal extraction from `Ericonaldo/cpgen@tst`:

- Sampled third-person cameras are added to MuJoCo XML at replay time.
- Dataset states can be replayed with multi-view RGB observations, camera matrices,
  and TCP image projections.
- CPGen's NeRF, motion-planning, real-robot, and experiment-management subsystems
  are intentionally excluded.

All simulator-facing code targets robosuite 1.5.2 only. The previous robosuite
1.4 `SingleArmEnv` path and controller fallbacks are not supported.

## Runtime

The supported simulation environment is `robosuite==1.5.2`, `mujoco==3.3.7`, and
`numpy==1.26.4`, on CPython 3.11.

The environment is managed with [uv](https://docs.astral.sh/uv/). `uv.lock` pins
every transitive package to an exact version and hash, and `.python-version`
pins the interpreter, so a checkout reproduces the verified environment on any
machine:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
git clone <this repo> && cd mimicgen-x
uv sync                                           # creates .venv from uv.lock
```

`uv sync` downloads CPython 3.11 itself if the host does not have it; no conda
and no system Python are needed. Run anything in the environment with `uv run`:

```bash
uv run pytest
uv run python -m mimicgen.scripts.replay_tcp_cross_embodiment --help
```

To change a dependency, edit `pyproject.toml` and run `uv lock`, then commit the
updated `uv.lock`. On a machine that must not resolve anything, `uv sync
--frozen` fails rather than silently re-resolving.

Notes on the locked set:

- **robomimic** is pinned to a git commit, not a PyPI release, because no
  release matches the dataset format used here. Its policy-learning
  requirements (`transformers`, `tensorboard`, `egl_probe`) are dropped through
  `[tool.uv] override-dependencies` — this repo uses only robomimic's dataset
  and environment utilities, and `egl_probe` would otherwise need a source build.
- **torch** is the CPU build, pulled from the explicit `pytorch-cpu` index. It
  exists only because robomimic imports it; nothing here trains, and offscreen
  rendering goes through MuJoCo's EGL backend rather than torch. For a CUDA
  machine, repoint the `torch`/`torchvision` entries in `[tool.uv.sources]` at
  the matching index (e.g. `https://download.pytorch.org/whl/cu128`) and re-lock.
- **Optional extras**, locked but not installed by default:
  `uv sync --extra robots` adds `robosuite_models` for the Z1 / VX300S robots
  and grippers; `uv sync --extra annotate` adds `pygame` for
  `annotate_subtasks.py`. `robosuite_task_zoo` (Kitchen, Hammer Cleanup) stays
  outside the lock because its `setup.py` pulls deprecated dependencies — see
  [docs/introduction/installation.md](docs/introduction/installation.md).
  `mimicgen/__init__.py` imports all three inside `try` blocks and warns rather
  than failing when they are absent.

### Headless GPU rendering and injected cameras

For a GPU container, confirm EGL works before launching a long render. The
container must expose the NVIDIA EGL / GLVND libraries (for Debian / Ubuntu,
install `libegl1`, `libglvnd0`, and `libgl1` when they are absent), then run:

```bash
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
```

When replaying a state HDF5 with added cameras, add the cameras to the MuJoCo
XML *before* the robosuite environment creates its observation specification.
Adding them only in a per-trajectory `model_file` is too late for Robomimic:
environment construction fails with `No camera ... exists`. Use deterministic
names (for example, `third_view_0` through `third_view_23`) in both places and
run a one-trajectory check that verifies every RGB/depth key, shape, and camera
matrix before starting the full dataset render.

## TCP Replay

`replay_tcp_cross_embodiment.py` creates paired target-robot states without
stepping contact physics. It requires a prepared MimicGen source dataset with
`datagen_info/eef_pose`, `datagen_info/gripper_action`, and object poses. Map
each source object pose to a target MuJoCo free joint explicitly:

```bash
python -m mimicgen.scripts.replay_tcp_cross_embodiment \
  --source prepared_square.hdf5 \
  --output sawyer_tcp_replay.hdf5 \
  --robot Sawyer \
  --gripper RethinkGripper \
  --object-joint square_nut=SquareNut_joint0
```

The replay preserves the source TCP trajectory and object poses through
warm-started damped least-squares IK. It is appropriate for paired visual or
state datasets, not for validating target-robot contact dynamics.

## Validation

The runtime was verified with `robosuite==1.5.2`, `mujoco==3.3.7`, and
`numpy==1.26.4`. On a NutAssemblySquare HDF5 trajectory, the validation loaded
the recorded model XML and states, added third-person cameras, rendered non-empty
offscreen RGB frames, and projected the TCP into the rendered image. Source HDF5
files were opened read-only; validation artifacts were written only under `/tmp`.
