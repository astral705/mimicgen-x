"""Open-loop cross-embodiment replay of a Panda source demo's absolute-pose OSC actions.

The Panda source dataset is recorded with an OSC_POSE controller in *absolute world-frame*
input mode, so every recorded action is `[target_eef_pos(3), target_eef_axisangle(3),
gripper_cmd(1)]` -- a command that is entirely embodiment-independent. Replaying the exact
same action sequence on a different arm/gripper therefore isolates one question: can the
target embodiment physically reproduce the source demo? Divergence comes only from arm
tracking (OSC kp / reachability) and from gripper geometry + contact physics.

Per demo the harness:
  1. resets the target env,
  2. copies every object free-joint pose from the source demo's initial state (world-frame,
     and the table is world-fixed in robosuite, so this transfers verbatim),
  3. steps the recorded actions verbatim,
  4. records `env._check_success()` plus tracking / grasp diagnostics.

Tuning knobs are CLI flags rather than env vars so a sweep is reproducible from the log line.

Example:
    python -m mimicgen.scripts.replay_panda_actions \
        --source Panda_source_199.hdf5 --robot IIWA --gripper YamGripper \
        --n 50 --osc-kp 500 --grip-kp 200 --friction-scale 3 --torsion-scale 100
"""
import argparse
import json
import os
import time
from copy import deepcopy

import h5py
import numpy as np
import robosuite
import robosuite.utils.transform_utils as T

import mimicgen  # registers MimicGen tasks + the calibrated/extra gripper variants
import mimicgen.utils.pose_utils as PoseUtils
from mimicgen.env_interfaces import transform as EefTransforms


# ---------------------------------------------------------------------------------------
# env construction
# ---------------------------------------------------------------------------------------

def _controller_config(source_cc, osc_kp, damping_ratio):
    """Reuse the source dataset's controller config (absolute world-frame OSC) for the target
    robot, optionally overriding kp. Handles both robosuite 1.5 composite ("body_parts") and
    the flat legacy dict layout."""
    cc = deepcopy(source_cc)
    parts = cc["body_parts"]["right"] if "body_parts" in cc else cc
    if osc_kp is not None:
        parts["kp"] = float(osc_kp)
        lo, hi = parts.get("kp_limits", [0, 300])
        parts["kp_limits"] = [lo, max(hi, float(osc_kp))]
    if damping_ratio is not None:
        parts["damping_ratio"] = float(damping_ratio)
    return cc


def make_env(env_meta, robot, gripper, osc_kp, damping_ratio, render_offscreen=False,
             camera="agentview"):
    kwargs = deepcopy(env_meta["env_kwargs"])
    kwargs.update(
        robots=[robot],
        controller_configs=_controller_config(kwargs["controller_configs"], osc_kp, damping_ratio),
        has_renderer=False,
        has_offscreen_renderer=render_offscreen,
        use_camera_obs=False,
        use_object_obs=True,
        ignore_done=True,
        # model mutations (friction / actuator gains) only survive resets without a hard reset,
        # which rebuilds the model from XML
        hard_reset=False,
        # deterministic arm start: replay success should not be confounded by joint noise
        initialization_noise=None,
    )
    if gripper is not None:
        kwargs["gripper_types"] = [gripper]
    kwargs["camera_names"] = [camera] if render_offscreen else []
    if render_offscreen:
        kwargs["camera_heights"] = 256
        kwargs["camera_widths"] = 256
    else:
        kwargs.pop("camera_depths", None)
    return robosuite.make(env_meta["env_name"], **kwargs)


# ---------------------------------------------------------------------------------------
# gripper physics knobs (mirrors the MG_GRIP_* overrides used by generate_dataset.py)
# ---------------------------------------------------------------------------------------

def _gripper_actuator_ids(sim):
    return [i for i in range(sim.model.nu) if "gripper" in (sim.model.actuator_id2name(i) or "")]


def _gripper_pad_geom_ids(sim):
    ids = []
    for i in range(sim.model.ngeom):
        name = sim.model.geom_id2name(i) or ""
        if "gripper" in name and any(t in name for t in ("finger", "pad", "tip")):
            ids.append(i)
    return ids


def _gripper_body_ids(sim):
    return [i for i in range(sim.model.nbody)
            if (sim.model.body_id2name(i) or "").startswith("gripper")]


def apply_gripper_physics(sim, grip_kp=None, force_scale=1.0, friction_scale=1.0,
                          torsion_scale=1.0, condim=None, mass_scale=1.0):
    """Model-level gripper overrides. Must be re-applied after any hard reset (we use
    hard_reset=False, so once after construction is enough)."""
    info = {}
    if mass_scale != 1.0:
        # OSC computes its task-space inertia from the full mass matrix, so a heavy gripper at a
        # fixed kp lowers the arm's effective bandwidth. Real masses differ a lot (Panda hand
        # 0.30kg, YAM 0.45kg, Hand-E 0.86kg, WSG-50 1.2kg), and end-effector tracking error is
        # the strongest single predictor of replay success in this task, so this is here to
        # separate "the gripper is heavy" from "the gripper grips badly".
        body_ids = _gripper_body_ids(sim)
        for i in body_ids:
            sim.model.body_mass[i] *= mass_scale
            sim.model.body_inertia[i] *= mass_scale
        info["mass_scale"] = (mass_scale, len(body_ids))
    act_ids = _gripper_actuator_ids(sim)
    if grip_kp is not None:
        for i in act_ids:
            sim.model.actuator_gainprm[i, 0] = grip_kp
            sim.model.actuator_biasprm[i, 1] = -grip_kp
        info["grip_kp"] = (grip_kp, len(act_ids))
    if force_scale != 1.0:
        for i in act_ids:
            sim.model.actuator_forcerange[i] *= force_scale
            sim.model.actuator_gainprm[i, 0] *= force_scale
        info["force_scale"] = (force_scale, len(act_ids))
    geom_ids = _gripper_pad_geom_ids(sim)
    if friction_scale != 1.0 or torsion_scale != 1.0 or condim is not None:
        for i in geom_ids:
            sim.model.geom_friction[i, 0] *= friction_scale
            sim.model.geom_friction[i, 1] *= torsion_scale
            sim.model.geom_friction[i, 2] *= torsion_scale
            # torsional (comp 1) / rolling (comp 2) friction is ignored unless condim >= 4/6
            if condim is not None:
                sim.model.geom_condim[i] = condim
            elif torsion_scale != 1.0:
                sim.model.geom_condim[i] = 6
        info["friction"] = (friction_scale, torsion_scale, len(geom_ids))
    return info


# ---------------------------------------------------------------------------------------
# fingertip (TCP) alignment
# ---------------------------------------------------------------------------------------

def retarget_actions_to_tcp(actions, source_gripper, target_gripper):
    """Re-aim a recorded absolute-pose action stream at the *target gripper's fingertips*
    instead of at its `grip_site`.

    A recorded action is a world pose for the source robot's `grip_site`. That site is a
    hand-placed constant in each gripper XML: measured with
    `mimicgen.scripts.measure_gripper_geometry`, the distance from the site to the open jaws'
    contact face spans 2.7 mm (Robotiq140) to 17.0 mm (RG2), against Panda's 4.4 mm. Commanding
    the target's site to the source's site therefore parks each gripper's fingers at a different
    depth on the object -- up to 13 mm of grasp-depth error on a nut handle that is only a few
    mm thick.

    mimicgen/env_interfaces/transform.py defines, per gripper, the constant translation along
    the site's own approach axis that moves the site frame onto a common fingertip-referenced
    frame ("TCP frame"). This function applies exactly the composition that module's docstring
    specifies, only in the open-loop replay direction:

        X_src   = S_src . T_src        recorded site pose -> source TCP pose
        S_tgt   = X_src . T_tgt^-1     source TCP pose    -> the target site pose to command

    Both transforms are pure translations along their own frame's +z, so orientation targets are
    untouched and the whole thing collapses to shifting each commanded position by
    (delta_src - delta_tgt) along that command's own approach axis.
    """
    T_src = EefTransforms.transform_for_gripper(source_gripper)
    T_tgt = EefTransforms.transform_for_gripper(target_gripper)
    if T_src.is_identity and T_tgt.is_identity:
        return actions, 0.0

    out = np.array(actions, dtype=np.float64, copy=True)
    for t in range(len(out)):
        pose = PoseUtils.make_pose(out[t, :3],
                                   T.quat2mat(T.axisangle2quat(out[t, 3:6])))
        pose = T_tgt.eef_to_site(T_src.site_to_eef(pose))
        pos, rot = PoseUtils.unmake_pose(pose)
        out[t, :3] = pos
        out[t, 3:6] = T.quat2axisangle(T.mat2quat(rot))
    return out, float(T_src.matrix[2, 3] - T_tgt.matrix[2, 3])


def apply_open_cap(env, cap):
    """Cap how far "open" (a held action of -1) is allowed to saturate, as a fraction of the
    gripper's native open->closed travel.

    A gripper action is a rate command, not a width: every gripper's format_action integrates
    `speed * sign(action)` and saturates at its OWN native fully-open pose. So replaying Panda's
    recorded actions on a wider gripper reproduces that gripper's native opening, not Panda's
    ~79mm -- WSG-50 opens to 110mm and OnRobot RG2 to 100mm, which changes what the fingers
    sweep through on approach. cap=0 keeps the native opening; cap=0.28 on a 110mm jaw pins
    "open" at ~79mm, i.e. Panda's.

    The two saturation points are measured at runtime by driving format_action to each extreme,
    so this works for any gripper without assuming its internal sign convention (Robotiq140's
    current_action is mixed-sign, Panda's is a mirrored pair, the slider grippers' is scalar).
    """
    gripper = env.robots[0].gripper["right"]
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

    def capped_format_action(action, _o=original, _vo=v_open, _d=travel, _n=denom, _c=cap):
        result = np.asarray(_o(action), dtype=np.float64)
        # where the native result sits on the open(0) -> closed(1) path
        t = float((result - _vo).dot(_d) / _n)
        return _vo + max(t, _c) * _d

    gripper.format_action = capped_format_action
    return {"open_cap": cap, "native_open": v_open.tolist(), "native_closed": v_closed.tolist()}


# ---------------------------------------------------------------------------------------
# object pose transfer
# ---------------------------------------------------------------------------------------

def object_free_joints(sim):
    """Names + qpos addresses of every free joint that is not part of a robot/gripper body."""
    out = {}
    for j in range(sim.model.njnt):
        if sim.model.jnt_type[j] != 0:  # mjJNT_FREE
            continue
        name = sim.model.joint_id2name(j)
        if name is None or name.startswith("robot") or "gripper" in name:
            continue
        out[name] = int(sim.model.jnt_qposadr[j])
    return out


def source_object_poses(source_sim, states):
    """Read each object free joint's 7-dof pose out of a flattened source sim state.

    robosuite flattens a sim state as [time, qpos, qvel], so qpos index i lives at state[1+i].
    """
    joints = object_free_joints(source_sim)
    return {name: np.asarray(states[1 + adr: 1 + adr + 7], dtype=np.float64)
            for name, adr in joints.items()}


def trackable_objects(env):
    """Map every non-robot free-jointed object in the scene to its contact geoms, for grasp/lift
    diagnostics. Generic across tasks (unlike `env.nuts`, which only exists for NutAssembly):
    a free joint named e.g. "piece_1_joint0" belongs to the MujocoObject whose `.name` is
    "piece_1" (robosuite's `naming_prefix` is always `"{}_".format(self.name)`), and every
    placed object -- regardless of task -- is discoverable generically via `env.model.mujoco_objects`.

    Tasks with more than one grasped object (e.g. StackThree's cubeA/cubeC, ThreePieceAssembly's
    piece_1/piece_2, Kitchen's pot/bread) all have multiple free joints in the scene, so diagnostics
    are tracked per object rather than picking a single "main" one.
    """
    objects_by_name = {obj.name: obj for obj in env.model.mujoco_objects}
    out = {}
    for joint_name in object_free_joints(env.sim):
        obj_name = joint_name.split("_joint")[0]
        obj = objects_by_name.get(obj_name)
        out[joint_name] = obj.contact_geoms if obj is not None else None
    return out


# ---------------------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------------------

def _eef_pose(env):
    """Current world-frame pose of the site the OSC controller actually regulates (each
    embodiment/gripper defines its own grip site, so this is the right common reference)."""
    pc = env.robots[0].composite_controller.part_controllers["right"]
    return np.array(pc.ref_pos, dtype=np.float64), np.array(pc.ref_ori_mat, dtype=np.float64)


def _action_pose(action):
    pos = np.asarray(action[:3], dtype=np.float64)
    rot = T.quat2mat(T.axisangle2quat(np.asarray(action[3:6], dtype=np.float64)))
    return pos, rot


def warmup_to_pose(env, first_action, num_interp, num_hold, open_gripper=True):
    """Drive the target arm from its own reset configuration onto the source demo's very first
    commanded eef pose *before* replay starts.

    Without this the first absolute-pose action is a step discontinuity from the target robot's
    home pose: the OSC saturates, the arm lunges, and the first grasp is attempted from a pose
    the arm has not converged to yet. MimicGen's own generator never sees this because it always
    interpolates from the live eef pose into each subtask's first target (see
    WaypointTrajectory.add_waypoint_sequence_for_target_pose); open-loop replay has to do the
    same thing explicitly. Also lets the gripper finish re-opening after the previous episode.
    """
    grip = -1.0 if open_gripper else float(first_action[-1])
    tgt_pos, tgt_rot = _action_pose(first_action)
    if num_interp > 0:
        cur_pos, cur_rot = _eef_pose(env)
        poses, _ = PoseUtils.interpolate_poses(
            PoseUtils.make_pose(cur_pos, cur_rot),
            PoseUtils.make_pose(tgt_pos, tgt_rot),
            num_steps=num_interp,
        )
        for pose in poses:
            pos, rot = PoseUtils.unmake_pose(pose)
            aa = T.quat2axisangle(T.mat2quat(rot))
            env.step(np.concatenate([pos, aa, [grip]]))
    for _ in range(num_hold):
        env.step(np.concatenate([first_action[:6], [grip]]))
    pos, rot = _eef_pose(env)
    pos_err = float(np.linalg.norm(pos - tgt_pos))
    ori_err = float(np.degrees(np.linalg.norm(T.quat2axisangle(T.mat2quat(rot.T.dot(tgt_rot))))))
    return pos_err, ori_err


def replay_demo(env, actions, obj_poses, object_geoms_map, warmup_interp=0,
                warmup_hold=0, hold_steps=0, video_writer=None, camera="agentview"):
    env.reset()
    sim = env.sim
    for name, pose in obj_poses.items():
        sim.data.set_joint_qpos(name, pose)
    sim.data.qvel[:] = 0.0
    sim.forward()

    align_pos_err, align_ori_err = warmup_to_pose(env, actions[0], warmup_interp, warmup_hold)

    eef_err = []
    # per-object diagnostics (lift/grasp/depth), keyed by joint name: tasks like StackThree,
    # ThreePieceAssembly and Kitchen have more than one grasped object, so a single "main object"
    # can't represent the whole episode (see trackable_objects()).
    z0 = {name: float(sim.data.get_joint_qpos(name)[2]) for name in object_geoms_map}
    z_max = dict(z0)
    grasp_steps = {name: 0 for name in object_geoms_map}
    grasp_depth = {name: None for name in object_geoms_map}
    gripper = env.robots[0].gripper["right"]

    for t in range(len(actions)):
        env.step(actions[t])
        pos, rot = _eef_pose(env)
        eef_err.append(float(np.linalg.norm(pos - actions[t, :3])))
        for name, geoms in object_geoms_map.items():
            z_max[name] = max(z_max[name], float(sim.data.get_joint_qpos(name)[2]))
            if geoms is None:
                continue
            if env._check_grasp(gripper=gripper, object_geoms=geoms):
                grasp_steps[name] += 1
                if grasp_depth[name] is None:
                    # where the object actually ends up inside the jaw, along the approach axis,
                    # measured from the grip_site. This is the quantity fingertip (TCP) alignment
                    # exists to equalise across grippers: subtract the gripper's own site->fingertip
                    # reach (measure_gripper_geometry's pad_far) to get depth behind the fingertip.
                    obj_pos = np.asarray(sim.data.get_joint_qpos(name)[:3], dtype=np.float64)
                    grasp_depth[name] = float((obj_pos - pos).dot(rot[:, 2]))
        if video_writer is not None:
            video_writer.append_data(sim.render(height=256, width=256, camera_name=camera)[::-1])

    for _ in range(hold_steps):
        env.step(actions[-1])

    lift = {name: float(z_max[name] - z0[name]) for name in object_geoms_map}
    return dict(
        success=bool(env._check_success()),
        align_pos_err=align_pos_err,
        align_ori_err=align_ori_err,
        mean_track_err=float(np.mean(eef_err)),
        max_track_err=float(np.max(eef_err)),
        lift=lift,
        grasp_steps=grasp_steps,
        grasp_depth=grasp_depth,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="Panda source HDF5 with absolute-pose actions")
    p.add_argument("--robot", default="Panda")
    p.add_argument("--gripper", default=None, help="gripper_types for the target robot")
    p.add_argument("--n", type=int, default=50, help="number of source demos to replay")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--osc-kp", type=float, default=None, help="arm OSC position gain override")
    p.add_argument("--damping-ratio", type=float, default=None)
    p.add_argument("--grip-kp", type=float, default=None, help="gripper position-actuator kp")
    p.add_argument("--force-scale", type=float, default=1.0, help="gripper actuator force scale")
    p.add_argument("--friction-scale", type=float, default=1.0, help="finger sliding friction scale")
    p.add_argument("--torsion-scale", type=float, default=1.0,
                   help="finger torsional+rolling friction scale (forces condim=6)")
    p.add_argument("--condim", type=int, default=None)
    p.add_argument("--mass-scale", type=float, default=1.0,
                   help="scale every gripper body's mass and inertia")
    p.add_argument("--tcp-align", action="store_true",
                   help="aim the replayed actions at the target gripper's fingertips instead of "
                        "its grip_site, using mimicgen/env_interfaces/transform.py's per-gripper "
                        "offsets (implies MG_TCP_ALIGN=1 for this process)")
    p.add_argument("--open-cap", type=float, default=None,
                   help="fraction of the native open->closed travel at which a held \"open\" "
                        "action saturates; use it to narrow a jaw that opens wider than Panda's")
    p.add_argument("--warmup-interp", type=int, default=20,
                   help="steps interpolating from the target robot's reset eef pose onto the "
                        "source demo's first commanded pose (0 disables the warmup)")
    p.add_argument("--warmup-hold", type=int, default=20,
                   help="steps holding the source's first pose after the interpolation, so the "
                        "arm converges and the gripper finishes re-opening")
    p.add_argument("--hold-steps", type=int, default=0,
                   help="extra steps holding the final action (lets the insert settle)")
    p.add_argument("--label", default="", help="free-form tag recorded in the JSON output")
    p.add_argument("--json", default=None, help="write per-demo results here")
    p.add_argument("--video", default=None, help="write an mp4 of the first --video-n demos")
    p.add_argument("--video-n", type=int, default=3)
    args = p.parse_args()

    if args.tcp_align:
        os.environ[EefTransforms.ENABLE_ENV_VAR] = "1"

    src = h5py.File(args.source, "r")
    env_meta = json.loads(src["data"].attrs["env_args"])
    demo_keys = sorted(src["data"].keys(), key=lambda k: int(k.split("_")[1]))
    demo_keys = demo_keys[args.start: args.start + args.n]

    # a source-embodiment env only to resolve object free-joint qpos addresses in the flattened
    # source states (nq differs per robot, so the target env's addresses do not apply)
    src_env = make_env(env_meta, env_meta["env_kwargs"]["robots"][0], None, None, None)
    src_env.reset()
    obj_poses_per_demo = [source_object_poses(src_env.sim, src["data"][k]["states"][0])
                          for k in demo_keys]
    src_gripper_cls = src_env.robots[0].gripper["right"]
    src_env.close()

    env = make_env(env_meta, args.robot, args.gripper, args.osc_kp, args.damping_ratio,
                   render_offscreen=args.video is not None)
    env.reset()
    # the source dataset records no gripper_types, so the source robot's default gripper is the
    # one whose site the recorded poses refer to
    source_gripper = type(src_gripper_cls).__name__
    target_gripper = type(env.robots[0].gripper["right"]).__name__
    # every non-robot free-jointed object in the scene, mapped to its contact geoms (may be more
    # than one for tasks like StackThree/ThreePieceAssembly/Kitchen -- see trackable_objects())
    object_geoms_map = trackable_objects(env)
    phys = apply_gripper_physics(env.sim, args.grip_kp, args.force_scale, args.friction_scale,
                                 args.torsion_scale, args.condim, args.mass_scale)
    if args.open_cap is not None:
        phys.update(apply_open_cap(env, args.open_cap))

    cfg = dict(robot=args.robot, gripper=args.gripper, osc_kp=args.osc_kp,
               damping_ratio=args.damping_ratio, grip_kp=args.grip_kp,
               force_scale=args.force_scale, friction_scale=args.friction_scale,
               torsion_scale=args.torsion_scale, condim=args.condim, open_cap=args.open_cap,
               mass_scale=args.mass_scale,
               warmup_interp=args.warmup_interp, warmup_hold=args.warmup_hold,
               hold_steps=args.hold_steps,
               n=len(demo_keys), start=args.start, label=args.label, source=args.source)
    print("[CFG] " + json.dumps(cfg), flush=True)
    print("[PHYS] " + json.dumps(phys), flush=True)

    writer = None
    if args.video is not None:
        import imageio
        writer = imageio.get_writer(args.video, fps=20)

    results, t0 = [], time.time()
    for i, key in enumerate(demo_keys):
        actions = src["data"][key]["actions"][:]
        actions, tcp_shift = retarget_actions_to_tcp(actions, source_gripper, target_gripper)
        if i == 0:
            print("[TCP] source={} target={} shift={:+.5f}m along the tool axis".format(
                source_gripper, target_gripper, tcp_shift), flush=True)
        r = replay_demo(env, actions, obj_poses_per_demo[i],
                        object_geoms_map,
                        warmup_interp=args.warmup_interp, warmup_hold=args.warmup_hold,
                        hold_steps=args.hold_steps,
                        video_writer=writer if (writer is not None and i < args.video_n) else None)
        r["demo"] = key
        results.append(r)
        lift_s = " ".join("{}={:.3f}".format(n, v) for n, v in r["lift"].items())
        grasp_s = " ".join("{}={}".format(n, s) for n, s in r["grasp_steps"].items())
        depth_s = " ".join("{}={}".format(n, "n/a" if d is None else "{:+.4f}".format(d))
                           for n, d in r["grasp_depth"].items())
        print("REPLAY {} {} align={:.4f}m/{:.1f}deg track_err={:.4f} lift[{}] grasp[{}] "
              "depth[{}]".format(
                  key, "PASS" if r["success"] else "FAIL", r["align_pos_err"], r["align_ori_err"],
                  r["mean_track_err"], lift_s, grasp_s, depth_s),
              flush=True)

    if writer is not None:
        writer.close()
    n_succ = sum(r["success"] for r in results)

    def _per_object_mean(field):
        """Mean of a per-object diagnostic (lift/grasp_steps/grasp_depth) across demos, keyed by
        object joint name. None for an object on demos where it was never observed/grasped."""
        names = set().union(*(r[field].keys() for r in results)) if results else set()
        out = {}
        for name in names:
            vals = [r[field][name] for r in results if r[field].get(name) is not None]
            out[name] = float(np.mean(vals)) if vals else None
        return out

    summary = dict(
        config=cfg,
        n=len(results),
        n_success=n_succ,
        success_rate=n_succ / max(len(results), 1),
        mean_lift=_per_object_mean("lift"),
        mean_align_pos_err=float(np.mean([r["align_pos_err"] for r in results])),
        mean_align_ori_err=float(np.mean([r["align_ori_err"] for r in results])),
        mean_track_err=float(np.mean([r["mean_track_err"] for r in results])),
        mean_grasp_steps=_per_object_mean("grasp_steps"),
        mean_grasp_depth=_per_object_mean("grasp_depth"),
        seconds=time.time() - t0,
    )
    print("SUMMARY " + json.dumps(summary), flush=True)
    print("RESULT {} {} {}/{} = {:.1%}".format(
        args.robot, args.gripper, n_succ, len(results), summary["success_rate"]), flush=True)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(dict(summary=summary, demos=results), f, indent=1)
    env.close()
    src.close()


if __name__ == "__main__":
    main()
