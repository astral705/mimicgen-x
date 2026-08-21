# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Gripper physics overrides, as a serialisable spec that can be re-applied to a fresh env.

WHY THIS IS A MODULE. These knobs are applied by mutating the live MuJoCo model *after* the env
is built, so none of them appear in `env.serialize()` / the dataset's `env_args`. A consumer that
rebuilds the env from `env_args` -- which is what robomimic's rollout evaluation and
`verify_demos.py` do -- therefore gets a *different physical world* than the one the data was
generated in, with no error and no warning. Recording the spec next to the data and re-applying
it from there is the only way the two can be kept in step; see `mimicgen/utils/run_meta.py`.

The knobs (all opt-in, defaults are no-ops):

  MG_GRIP_FORCE_SCALE     scale gripper actuator force range + gain
  MG_GRIP_FRICTION_SCALE  scale sliding friction on finger/pad/tip geoms
  MG_GRIP_TORSION_SCALE   scale torsional + rolling friction on those geoms; forces condim=6,
                          since MuJoCo's default condim=3 ignores friction components 1-2 entirely
  MG_GRIP_ACTUATOR_KP     set the gripper actuator kp directly (overrides the force-scale gain)
  MG_GRIP_OPEN_CAP        cap the open end of gripper travel, in [0, 1] of the closed-open span

Applying is NOT idempotent -- the scales multiply. Call it exactly once per constructed env.
"""
import os

import numpy as np


# env var -> (spec key, parser, default). Kept in one place so @spec_from_env and the docs cannot
# drift apart, and so a caller can enumerate the knobs without hardcoding names.
KNOBS = (
    ("MG_GRIP_FORCE_SCALE", "force_scale", float, 1.0),
    ("MG_GRIP_FRICTION_SCALE", "friction_scale", float, 1.0),
    ("MG_GRIP_TORSION_SCALE", "torsion_scale", float, 1.0),
    ("MG_GRIP_ACTUATOR_KP", "actuator_kp", float, None),
    ("MG_GRIP_OPEN_CAP", "open_cap", float, None),
)

DEFAULT_SPEC = {key: default for _, key, _, default in KNOBS}


def spec_from_env():
    """Read the gripper physics knobs out of the environment into a plain dict.

    Always returns every key, with defaults filled in, so a recorded spec states the physics
    positively ("friction x1") rather than by omission.
    """
    spec = dict(DEFAULT_SPEC)
    for env_var, key, parse, _ in KNOBS:
        raw = os.environ.get(env_var)
        if raw not in (None, ""):
            spec[key] = parse(raw)
    return spec


def normalize(spec):
    """Fill in any missing keys of @spec with defaults (for reading back older/partial specs)."""
    out = dict(DEFAULT_SPEC)
    out.update({k: v for k, v in (spec or {}).items() if k in DEFAULT_SPEC})
    return out


def is_identity(spec):
    """True if @spec leaves the model untouched."""
    return normalize(spec) == DEFAULT_SPEC


def needs_soft_reset(spec):
    """True if the env must be built with `hard_reset=False`.

    Model mutations only survive a reset when robosuite reuses the compiled model; a hard reset
    rebuilds it from XML and silently wipes them. The open-width cap does not touch the model
    (it wraps `format_action`), but it is cheap to keep the whole spec on one rule.
    """
    return not is_identity(spec)


def describe(spec):
    """One-line human-readable summary, for run logs."""
    spec = normalize(spec)
    if is_identity(spec):
        return "stock (no overrides)"
    return " ".join(
        "{}={:g}".format(key, spec[key]) for _, key, _, _ in KNOBS if spec[key] != DEFAULT_SPEC[key]
    )


def _robosuite_env(env):
    """Unwrap a robomimic EnvBase (or a bare robosuite env) down to the robosuite env."""
    for attr in ("base_env", "env"):
        inner = getattr(env, attr, None)
        if inner is not None and hasattr(inner, "sim"):
            return inner
    if hasattr(env, "sim"):
        return env
    raise TypeError("cannot find a robosuite env inside {!r}".format(type(env).__name__))


def _apply_force_and_friction(sim, force_scale, friction_scale, torsion_scale):
    n_actuators = 0
    for i in range(sim.model.nu):
        if "gripper" in sim.model.actuator_id2name(i):
            sim.model.actuator_forcerange[i] *= force_scale
            sim.model.actuator_gainprm[i, 0] *= force_scale
            n_actuators += 1

    # torsional friction (component 1) resists the object PIVOTING about the grip axis -- the
    # dominant insert-miss mechanism (in-hand yaw drift rotates the nut's ring off the peg).
    # rolling (component 2) resists tilting about the handle axis. Defaults are tiny (5e-3).
    n_geoms = 0
    for i in range(sim.model.ngeom):
        name = sim.model.geom_id2name(i)
        if name and "gripper" in name and ("finger" in name or "pad" in name or "tip" in name):
            sim.model.geom_friction[i, 0] *= friction_scale
            sim.model.geom_friction[i, 1] *= torsion_scale
            sim.model.geom_friction[i, 2] *= torsion_scale
            if torsion_scale != 1.0:
                # torsional/rolling friction only acts with contact condim >= 4/6
                # (MuJoCo's default condim=3 ignores components 1-2 entirely)
                sim.model.geom_condim[i] = 6
            n_geoms += 1
    return n_actuators, n_geoms


def _apply_actuator_kp(sim, actuator_kp):
    # Separate from the arm's OSC kp. Robotiq85/140 ship with kp=20 against Panda's 1000; neither
    # extreme tracked well in a kp sweep on Panda-arm + Robotiq-gripper verbatim replay.
    n = 0
    for i in range(sim.model.nu):
        if "gripper" in sim.model.actuator_id2name(i):
            sim.model.actuator_gainprm[i, 0] = actuator_kp
            sim.model.actuator_biasprm[i, 1] = -actuator_kp
            n += 1
    return n


def _apply_open_cap(robosuite_env, open_cap):
    # A gripper action is a *rate* command, not a width, so a held "open" saturates at each
    # gripper's own native opening -- 125mm on Robotiq140 against Panda's 79mm. Capping the open
    # end of the travel pins it at Panda's width. The two saturation points are measured at
    # runtime, so no per-gripper sign convention is assumed.
    gripper = robosuite_env.robots[0].gripper
    gripper = gripper["right"] if isinstance(gripper, dict) else gripper
    dof = gripper.dof

    gripper.current_action = np.zeros(dof)
    for _ in range(60):
        gripper.format_action(np.full(dof, -1.0))
    v_open = np.array(gripper.current_action, dtype=np.float64).copy()
    for _ in range(120):
        gripper.format_action(np.full(dof, 1.0))
    v_closed = np.array(gripper.current_action, dtype=np.float64).copy()
    gripper.current_action = np.zeros(dof)

    travel = v_closed - v_open
    denom = float(travel.dot(travel))
    original = gripper.format_action

    def capped_format_action(action, _o=original, _vo=v_open, _d=travel, _n=denom, _c=open_cap):
        result = np.asarray(_o(action), dtype=np.float64)
        t = float((result - _vo).dot(_d) / _n)
        return _vo + max(t, _c) * _d

    gripper.format_action = capped_format_action
    return v_open, v_closed


def apply(env, spec, verbose=True):
    """Apply a gripper physics @spec to @env, in place.

    Args:
        env: a robosuite env, or any robomimic wrapper around one.
        spec (dict): as returned by @spec_from_env, or read back from a dataset's run metadata.
        verbose (bool): print one line per knob that fired.

    Returns:
        spec (dict): the normalized spec that was applied.
    """
    spec = normalize(spec)
    if is_identity(spec):
        return spec

    robosuite_env = _robosuite_env(env)
    sim = robosuite_env.sim

    # Order matters: the actuator-kp override *sets* the gain that the force scale multiplies.
    if (spec["force_scale"], spec["friction_scale"], spec["torsion_scale"]) != (1.0, 1.0, 1.0):
        n_actuators, n_geoms = _apply_force_and_friction(
            sim, spec["force_scale"], spec["friction_scale"], spec["torsion_scale"])
        if verbose:
            print("[GRIP-PHYS] force x{:g} on {} actuators, friction x{:g} torsion x{:g} on {} geoms".format(
                spec["force_scale"], n_actuators, spec["friction_scale"], spec["torsion_scale"], n_geoms))

    if spec["actuator_kp"] is not None:
        n = _apply_actuator_kp(sim, spec["actuator_kp"])
        if verbose:
            print("[GRIP-KP] set kp={:g} on {} gripper actuators".format(spec["actuator_kp"], n))

    if spec["open_cap"] is not None:
        v_open, v_closed = _apply_open_cap(robosuite_env, spec["open_cap"])
        if verbose:
            print("[GRIP-OPEN-CAP] cap={:g} native_open={} native_closed={}".format(
                spec["open_cap"], v_open.tolist(), v_closed.tolist()))

    return spec
