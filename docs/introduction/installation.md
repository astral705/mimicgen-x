# Installation

MimicGen-X is a [uv](https://docs.astral.sh/uv/) project. The full environment —
interpreter and every transitive package — is locked in `uv.lock` and
`.python-version`, so installation is a single command and reproduces bit for
bit on any Linux or macOS host.

## Requirements

- Linux or macOS
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs the
  pinned CPython 3.11 for you; no conda, no system Python)
- For headless GPU rendering: NVIDIA EGL / GLVND libraries on the host or in the
  container (`libegl1`, `libglvnd0`, `libgl1` on Debian / Ubuntu)

## Install

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this repo>
cd mimicgen-x
uv sync
```

`uv sync` creates `.venv/` from `uv.lock`. Nothing is resolved, so the result
matches the environment the repository was verified against. Use `uv sync
--frozen` to make an out-of-date lock a hard error instead of a re-resolve.

Run commands inside the environment with `uv run`, which keeps `.venv` in sync
before each invocation:

```sh
uv run pytest
uv run python -m mimicgen.scripts.demo_random_action
```

Activating `.venv` manually (`source .venv/bin/activate`) also works if you
prefer a plain shell.

## Changing dependencies

Edit `pyproject.toml`, then:

```sh
uv lock          # update uv.lock
uv sync          # apply it to .venv
```

Commit `uv.lock` alongside the `pyproject.toml` change — the lock is the record
of what actually ran.

`uv add <package>` does both steps in one shot for simple additions.

## What the lock pins, and why

- **Simulator**: `robosuite==1.5.2`, `mujoco==3.3.7`, `numpy==1.26.4`. All
  simulator-facing code targets robosuite 1.5.2; the robosuite 1.4 `SingleArmEnv`
  path is not supported, and the upstream MimicGen advice to downgrade MuJoCo to
  2.3.2 does not apply here.
- **robomimic**: pinned to git commit `d309eaec`, not a PyPI release, because no
  release matches the dataset format used here. Its policy-learning requirements
  (`transformers`, `tensorboard`, `egl_probe`) are dropped via
  `[tool.uv] override-dependencies` — only robomimic's dataset and environment
  utilities are used, and `egl_probe` would otherwise require a source build.
- **torch / torchvision**: CPU builds from the explicit `pytorch-cpu` index.
  They are present only because robomimic imports them. Nothing in this
  repository trains, and offscreen rendering goes through MuJoCo's EGL backend.
  On a CUDA machine, repoint both entries in `[tool.uv.sources]` at the matching
  index (for example `https://download.pytorch.org/whl/cu128`) and re-lock.

## Optional dependencies

### pygame — subtask annotation

Needed only by `scripts/annotate_subtasks.py`. It is a locked extra:

```sh
uv sync --extra annotate
```

### robosuite_models — Z1 and VX300S embodiments

A locked extra, not installed by default. `mimicgen/__init__.py` imports it
inside a `try` block and prints a warning when it is missing, so everything else
keeps working without it.

```sh
uv sync --extra robots
```

### robosuite_task_zoo — Kitchen and Hammer Cleanup

Outside the lock, and also degraded gracefully when absent. Its `setup.py`
lists deprecated dependencies (including `mujoco-py`), so install it without
resolving them:

```sh
uv pip install --no-deps git+https://github.com/ARISE-Initiative/robosuite-task-zoo@74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
```

The pinned commit was written against robosuite ~1.4 and its `setup.py` doesn't package
non-`.py` assets (XML/mesh), so `Kitchen_D0`/`HammerCleanup_D0` fail at instantiation time
on the repo's robosuite 1.5.2 even though the import above succeeds. Run once, right after
installing:

```sh
patches/apply_robosuite_task_zoo_151_compat.sh
```

## Headless GPU rendering

Confirm EGL works before launching a long render:

```sh
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
```

See the `Headless GPU rendering and injected cameras` section of the
[README](../../README.md) for the ordering constraint between camera injection
and environment construction.

## Test your installation

```sh
uv run pytest
uv run python -m mimicgen.scripts.demo_random_action
```

To test data generation, move on to the
[Getting Started](https://mimicgen.github.io/docs/tutorials/getting_started.html)
tutorial.

## Documentation dependencies

Sphinx requirements live in the `docs` dependency group:

```sh
uv sync --group docs
cd docs
uv run make clean
uv run make apidoc
uv run make html
cp -r images _build/html/
```

Open `docs/_build/html/index.html` in a browser to view the result.
