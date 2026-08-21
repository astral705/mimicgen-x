# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Run provenance for a generated dataset: everything needed to rebuild the world it came from.

`env_args` records what robosuite was *asked* to build. It does not record what mimicgen did to
the model afterwards, nor which frame convention datagen reasoned in -- both of which change the
data. Concretely, before this module existed:

  * the gripper physics overrides (`mimicgen/utils/grip_physics.py`) mutate the live MuJoCo model
    after construction, so a policy trained on friction-x5 data was evaluated against friction-x1
    -- silently, because rebuilding from `env_args` succeeds and simply gives a different world;
  * `MG_TCP_ALIGN` changes every generated action for a non-Panda gripper and was only ever
    printed to stdout, so an aligned and an unaligned dataset were indistinguishable after the
    fact even though they are not interchangeable for policy learning;
  * the per-gripper TCP offsets are *measured* from the gripper XMLs, so a dataset is only
    interpretable against the table that was live when it was generated.

All of it goes into a single JSON blob under the dataset's `data` group, keyed by @ATTR_KEY.
Consumers call @from_hdf5 then @restore_env; @check_tcp_offsets flags asset/table drift.
"""
import json
import os
import subprocess

import mimicgen
from mimicgen.env_interfaces import transform as EefTransformModule
from mimicgen.utils import grip_physics as GripPhysics


# Bump when the layout changes in a way a reader must notice. Readers must tolerate a *lower*
# version (older dataset) by falling back to defaults rather than raising.
SCHEMA_VERSION = 1

ATTR_KEY = "mg_run_meta"

# Every MG_* knob that changes what a generation run produces. Recorded verbatim (None when
# unset) so a dataset states its whole premise, including knobs added after this list was
# written -- an unrecognised entry read back is still more useful than a missing one.
MG_ENV_VARS = (
    "MG_TCP_ALIGN",
    "MG_ABS_ACTION",
    "MG_FIX_PLACEMENT",
    "MG_GRIP_FORCE_SCALE",
    "MG_GRIP_FRICTION_SCALE",
    "MG_GRIP_TORSION_SCALE",
    "MG_GRIP_ACTUATOR_KP",
    "MG_GRIP_OPEN_CAP",
    "MG_PAIRED_INDICES",
    "MG_PAIRED_MAX_ATTEMPTS",
)


def _versions():
    out = {"mimicgen": getattr(mimicgen, "__version__", None)}
    for name in ("robosuite", "mujoco", "numpy", "robomimic", "torch"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", None)
        except Exception:
            out[name] = None
    return out


def _git():
    """Commit and dirty flag of the mimicgen checkout, or Nones outside a git tree."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(mimicgen.__file__)))
    def run(*args):
        return subprocess.check_output(
            args, cwd=repo, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    try:
        return {"commit": run("git", "rev-parse", "HEAD"),
                "dirty": bool(run("git", "status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


def collect(
    gripper_name=None,
    physics_spec=None,
    source_dataset_path=None,
    source_demo_keys=None,
    mg_config=None,
):
    """Snapshot everything about this generation run that `env_args` does not already carry.

    Args:
        gripper_name (str or None): gripper class name the run was configured with.
        physics_spec (dict or None): as returned by `grip_physics.spec_from_env()`. Defaults to
            reading the environment now.
        source_dataset_path (str or None): source hdf5 the demos were retargeted from.
        source_demo_keys (list or None): the source demo keys actually used.
        mg_config: the MG_Config for this run, if available.

    Returns:
        meta (dict): JSON-serialisable.
    """
    physics_spec = GripPhysics.spec_from_env() if physics_spec is None else physics_spec

    tcp_enabled = EefTransformModule.is_enabled()
    tcp = {
        "enabled": tcp_enabled,
        "env_var": EefTransformModule.ENABLE_ENV_VAR,
        "gripper": gripper_name,
        # the offset actually in force for this run; None when alignment is off
        "offset_m": (EefTransformModule.GRIPPER_TCP_OFFSET.get(gripper_name) if tcp_enabled else None),
        # full table snapshot: the offsets are measured from the gripper XMLs, so a dataset is
        # only interpretable against the table that produced it. This is also what lets a reader
        # re-gauge the frame later (the table's zero is a free constant -- see transform.py).
        "offset_table": dict(EefTransformModule.GRIPPER_TCP_OFFSET),
    }

    source = {
        "dataset_path": os.path.abspath(source_dataset_path) if source_dataset_path else None,
        "num_demos": (len(source_demo_keys) if source_demo_keys is not None else None),
        "demo_keys": (list(source_demo_keys) if source_demo_keys is not None else None),
    }

    generation = {}
    if mg_config is not None:
        try:
            generation = {
                "config_name": mg_config.name,
                "seed": mg_config.experiment.seed,
                "num_trials": mg_config.experiment.generation.num_trials,
                "guarantee": mg_config.experiment.generation.guarantee,
                "task_name": mg_config.experiment.task.name,
                "robot": mg_config.experiment.task.robot,
                "gripper": mg_config.experiment.task.gripper,
                "source_filter_key": mg_config.experiment.source.filter_key,
                "source_start": mg_config.experiment.source.start,
                "source_n": mg_config.experiment.source.n,
            }
        except Exception:
            generation = {}

    return {
        "schema_version": SCHEMA_VERSION,
        "env_vars": {name: os.environ.get(name) for name in MG_ENV_VARS},
        "physics": GripPhysics.normalize(physics_spec),
        "tcp_align": tcp,
        "source": source,
        "generation": generation,
        "code": _git(),
        "versions": _versions(),
    }


def to_json(meta):
    return json.dumps(meta, indent=4, sort_keys=True)


def from_hdf5(dataset_path_or_file):
    """Read the run metadata out of a generated dataset. Returns None if it predates this module.

    Accepts a path or an open h5py.File.
    """
    import h5py

    def read(f):
        raw = f["data"].attrs.get(ATTR_KEY)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    if hasattr(dataset_path_or_file, "attrs") or hasattr(dataset_path_or_file, "keys"):
        return read(dataset_path_or_file)
    with h5py.File(dataset_path_or_file, "r") as f:
        return read(f)


def restore_env(env, meta, verbose=True):
    """Re-apply the recorded gripper physics to a freshly built @env.

    This is the counterpart to generation: any consumer that rebuilds the env from `env_args`
    (robomimic rollout evaluation, `verify_demos.py`, action-space replay) must call this, or it
    is stepping a different physical world than the data was generated in.

    Note the env must have been built with `hard_reset=False` when the spec is non-trivial -- a
    hard reset recompiles the model from XML and wipes the mutations. See
    `grip_physics.needs_soft_reset`.

    Returns:
        spec (dict): the physics spec that was applied (all-defaults if @meta is None).
    """
    spec = GripPhysics.normalize((meta or {}).get("physics"))
    if verbose:
        if meta is None:
            print("[RUN-META] dataset has no recorded run metadata; assuming stock physics")
        else:
            print("[RUN-META] restoring physics: {}".format(GripPhysics.describe(spec)))
    return GripPhysics.apply(env, spec, verbose=verbose)


def check_tcp_offsets(meta, raise_on_mismatch=True):
    """Compare the offset table recorded with a dataset against the one in the running code.

    The offsets are measured from the gripper XMLs. If an asset is edited, or the table is
    re-measured or re-gauged, previously generated data no longer means what the current table
    says it means -- and nothing else in the pipeline would notice.

    Returns:
        diffs (dict): gripper -> (recorded, current) for every entry that changed or disappeared.
    """
    recorded = ((meta or {}).get("tcp_align") or {}).get("offset_table") or {}
    current = EefTransformModule.GRIPPER_TCP_OFFSET
    diffs = {
        name: (value, current.get(name))
        for name, value in recorded.items()
        if (name not in current) or (abs(current[name] - value) > 1e-9)
    }
    if diffs and raise_on_mismatch:
        raise ValueError(
            "GRIPPER_TCP_OFFSET has changed since this dataset was generated: {}. The dataset's "
            "actions were produced against the recorded table; re-measure or re-generate rather "
            "than mixing the two.".format(
                ", ".join("{} {} -> {}".format(k, v[0], v[1]) for k, v in sorted(diffs.items()))))
    return diffs


def describe(meta):
    """Compact multi-line summary for run logs."""
    if meta is None:
        return "[RUN-META] none recorded"
    tcp = meta.get("tcp_align") or {}
    code = meta.get("code") or {}
    lines = [
        "[RUN-META] physics : {}".format(GripPhysics.describe(meta.get("physics"))),
        "[RUN-META] tcp     : enabled={} gripper={} offset={}".format(
            tcp.get("enabled"), tcp.get("gripper"), tcp.get("offset_m")),
        "[RUN-META] source  : {} ({} demos)".format(
            (meta.get("source") or {}).get("dataset_path"),
            (meta.get("source") or {}).get("num_demos")),
        "[RUN-META] code    : {}{}".format(
            code.get("commit"), " (dirty)" if code.get("dirty") else ""),
    ]
    return "\n".join(lines)
