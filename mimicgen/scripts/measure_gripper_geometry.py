# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Measure a gripper's *physical* grasp geometry, in the frame the OSC controller commands.

Cross-embodiment replay sends target poses for the `grip_site`. Two grippers only place an
object in the same part of their jaws under the same command stream if their fingers sit the
same way relative to that site -- and they do not: `grip_site` is a hand-placed constant in
each gripper XML, and its distance to the finger geometry varies by more than 20mm across the
grippers this repo uses. This script measures that discrepancy and derives the constant TCP
offset that removes it (consumed by mimicgen/env_interfaces/transform.py).

Everything is reported in the grip_site frame, with:
    z = approach axis  (verified per gripper: the direction from the arm mount to the site)
    closing axis       = whichever of x/y the two fingerpads are separated along
Because the report is expressed in the gripper's own site frame, it does not depend on which
arm the gripper is mounted on -- `--arm` only picks a carrier and never changes the numbers.

Why this measures inside a live env instead of compiling the gripper XML standalone:
  * "fully open" is where a held -1 gripper action saturates, which is NOT init_qpos (Panda's
    init_qpos is 0.020833 of a [0, 0.04] range -- exactly half open, so a qpos-based reading
    reports a 41mm jaw for a gripper that actually opens to 87mm),
  * four-bar grippers (Robotiq85/140) only reach their real open/closed pose once the tendon
    and equality constraints settle under simulation,
  * robotiq_gripper_85.xml cannot be compiled standalone at all (it declares two meshes that
    collide on the same name once prefixed).

Usage:
    python -m mimicgen.scripts.measure_gripper_geometry                    # default gripper set
    python -m mimicgen.scripts.measure_gripper_geometry YamGripper --json
"""
import argparse
import json
import os

import mujoco
import numpy as np

import robosuite as suite

import mimicgen  # noqa: F401  (registers the mimicgen gripper variants)
from mimicgen.env_interfaces import transform
from mimicgen.utils.robosuite_1_5 import get_eef_site_name


# The gripper whose site-to-fingertip relationship defines the convention every other gripper
# is aligned to. Panda is the source embodiment for every demo in this repo, so aligning to it
# keeps Panda's own generation bit-identical (its offset is 0 by construction).
REFERENCE_GRIPPER = "PandaGripper"

DEFAULT_GRIPPERS = [
    "PandaGripper",
    "RethinkGripper",
    "Robotiq85Gripper",
    "CalibratedRobotiq85Gripper",
    "Robotiq140Gripper",
    "CalibratedRobotiq140Gripper",
    "YamGripper",
    "RobotiqHandEGripper",
    "WSG50Gripper",
    "OnRobotRG2Gripper",
]


def _geom_world_vertices(model, data, geom_id):
    """World-frame vertex cloud of one collision geom (real mesh vertices, or primitive corners).

    Mesh geoms are read vertex-by-vertex rather than approximated by geom_xpos, whose origin can
    sit far outside the mesh itself (the YAM fingers' mesh frames are ~0.2m from their surface).
    """
    pos = data.geom_xpos[geom_id]
    mat = data.geom_xmat[geom_id].reshape(3, 3)
    if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        adr, num = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        local = model.mesh_vert[adr: adr + num].astype(np.float64)
    else:
        s = model.geom_size[geom_id]
        local = np.array([[sx * s[0], sy * s[1], sz * s[2]]
                          for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return local.dot(mat.T) + pos


def _cloud_in_site_frame(sim, geom_names, origin, frame):
    """Vertex cloud of the named geoms, expressed in the grip_site frame."""
    pts = []
    for name in geom_names:
        gid = mujoco.mj_name2id(sim.model._model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0:
            pts.append(_geom_world_vertices(sim.model._model, sim.data._data, gid))
    assert len(pts), "no collision geoms resolved from {}".format(geom_names)
    return (np.concatenate(pts, axis=0) - origin).dot(frame)


def saturate_gripper(env, gripper_action, steps):
    """Hold one gripper action until the gripper stops moving (the same rate-integrated path
    datagen's own -1/+1 gripper actions take, so this reports the openness replay really reaches)."""
    action = np.zeros(env.action_dim)
    action[-1] = gripper_action
    for _ in range(steps):
        env.step(action)


def measure_state(env, origin, frame, gripper, sign):
    """Grasp geometry of the gripper's current state, in the grip_site frame @origin/@frame.

    @sign is the approach-axis sign from @approach_sign; every "reach" below is signed so that
    +ve always means "toward the fingertips", whichever way the site's +z happens to point.
    """
    sim = env.sim
    important = gripper.important_geoms

    left = _cloud_in_site_frame(sim, important["left_fingerpad"], origin, frame)
    right = _cloud_in_site_frame(sim, important["right_fingerpad"], origin, frame)
    fingers = np.concatenate([
        _cloud_in_site_frame(sim, important["left_finger"], origin, frame),
        _cloud_in_site_frame(sim, important["right_finger"], origin, frame),
    ], axis=0)

    # closing axis: the one along which the two pads are actually separated
    axis = int(np.argmax(np.abs(left.mean(0) - right.mean(0))))
    lo, hi = (left, right) if left.mean(0)[axis] < right.mean(0)[axis] else (right, left)
    pads = np.concatenate([left, right], axis=0)

    # signed approach coordinate: +ve is always "toward the fingertips"
    reach = pads[:, 2] * sign
    return dict(
        closing_axis="xyz"[axis],
        jaw_width=float(hi[:, axis].min() - lo[:, axis].max()),
        # how far the pad's contact face reaches past the site, along the approach axis.
        # THIS is the quantity the TCP offset aligns across embodiments.
        pad_far=float(reach.max()),
        pad_near=float(reach.min()),
        pad_center=float(reach.mean()),
        finger_far=float((fingers[:, 2] * sign).max()),
        # lateral offset of the grasp center off the tool axis (0 for a symmetric gripper)
        contact_center_off_axis=float(0.5 * (hi[:, axis].min() + lo[:, axis].max())),
    )


def approach_sign(env, robot):
    """Which way the grip_site's +z points, as +1 or -1.

    +1 means the site's +z runs from the arm mount toward the fingers, so a positive TCP offset
    moves the frame toward the fingertips. Every robosuite gripper XML happens to put the site
    in front of the mount, but that is a convention nothing enforces, so resolve it from
    geometry instead of assuming it.
    """
    sim = env.sim
    site_id = sim.model.site_name2id(get_eef_site_name(robot))
    mount_id = sim.model.body_name2id(robot.robot_model.eef_name["right"])
    to_site = sim.data.site_xpos[site_id] - sim.data.body_xpos[mount_id]
    sign = float(np.sign(to_site.dot(sim.data.site_xmat[site_id].reshape(3, 3)[:, 2])))
    assert sign != 0.0, "{}: site lies in the mount's xy plane".format(
        type(robot.gripper["right"]).__name__)
    return sign


def measure(gripper_name, arm="Panda", steps=100, in_eef_frame=False):
    """Measure one gripper, fully open and fully closed, in its own grip_site frame.

    With @in_eef_frame the measurement is expressed in the frame RobosuiteInterface actually
    hands to datagen instead -- i.e. it goes through transform.py and the offset table. That is
    what --verify uses: it is an end-to-end check of the real code path, not a restatement of
    the numbers this script derived.
    """
    env = suite.make(
        env_name="Lift", robots=arm, gripper_types=gripper_name,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        control_freq=20, ignore_done=True,
    )
    try:
        env.reset()
        robot = env.robots[0]
        gripper = robot.gripper["right"]
        site_id = env.sim.model.site_name2id(get_eef_site_name(robot))
        sign = approach_sign(env, robot)

        interface = None
        if in_eef_frame:
            from mimicgen.env_interfaces.robosuite import RobosuiteInterface
            interface = RobosuiteInterface(env=env)

        report = {"gripper": gripper_name, "approach_sign": sign}
        for label, gripper_action in (("open", -1.0), ("closed", 1.0)):
            saturate_gripper(env, gripper_action, steps)
            if interface is not None:
                pose = interface.get_robot_eef_pose()
                origin, frame = pose[:3, 3].copy(), pose[:3, :3].copy()
            else:
                origin = env.sim.data.site_xpos[site_id].copy()
                # site -> world, so world -> site is a right-multiply by this
                frame = env.sim.data.site_xmat[site_id].reshape(3, 3).copy()
            report[label] = measure_state(env, origin, frame, gripper, sign)
        return report
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grippers", nargs="*", default=DEFAULT_GRIPPERS,
                        help="gripper class names as registered with robosuite's GRIPPER_MAPPING")
    parser.add_argument("--arm", default="Panda",
                        help="carrier arm (does not affect the numbers, which are site-relative)")
    parser.add_argument("--steps", type=int, default=100,
                        help="steps to hold each gripper action for, to reach saturation")
    parser.add_argument("--json", action="store_true", help="dump the raw measurements as JSON")
    parser.add_argument("--verify", action="store_true",
                        help="re-measure through RobosuiteInterface with MG_TCP_ALIGN=1 and assert "
                             "every gripper's open-state contact face lands at the same place")
    args = parser.parse_args()

    names = list(dict.fromkeys(args.grippers))
    if REFERENCE_GRIPPER not in names:
        names.insert(0, REFERENCE_GRIPPER)   # needed to derive the offsets

    reports = {n: measure(n, arm=args.arm, steps=args.steps) for n in names}
    reference_far = reports[REFERENCE_GRIPPER]["open"]["pad_far"]

    print("\nAll values in mm, in the grip_site frame. 'reach' = along the approach axis, +ve "
          "toward the fingertips.")
    print("{:<28s} {:>6s} {:>8s} {:>9s} {:>9s} {:>9s} {:>10s} {:>9s}".format(
        "gripper", "state", "jaw", "pad_far", "pad_ctr", "pad_near", "finger_far", "off_axis"))
    for name in names:
        for label in ("open", "closed"):
            d = reports[name][label]
            print("{:<28s} {:>6s} {:8.1f} {:9.1f} {:9.1f} {:9.1f} {:10.1f} {:9.2f}".format(
                name if label == "open" else "", label,
                d["jaw_width"] * 1000, d["pad_far"] * 1000, d["pad_center"] * 1000,
                d["pad_near"] * 1000, d["finger_far"] * 1000,
                d["contact_center_off_axis"] * 1000))

    print("\nTCP offsets, aligning every gripper's OPEN-state pad_far to {}'s ({:.1f}mm).".format(
        REFERENCE_GRIPPER, reference_far * 1000))
    print("Open state is the reference because the gripper is always open while approaching, "
          "which makes\nthe offset task-independent. Paste into "
          "mimicgen/env_interfaces/transform.py::GRIPPER_TCP_OFFSET:\n")
    for name in names:
        # pad_far is sign-corrected ("reach"); convert the shift back into site-frame z, so
        # transform.py can stay a plain translation along the site's +z without knowing the sign.
        offset = (reports[name]["open"]["pad_far"] - reference_far) * reports[name]["approach_sign"]
        print('    "{}": {:+.5f},'.format(name, offset))

    if args.verify:
        _verify(names, arm=args.arm, steps=args.steps, expected=reference_far)

    if args.json:
        print("\n" + json.dumps(reports, indent=1))


def _verify(names, arm, steps, expected, tolerance=1e-4):
    """End-to-end check of the shipped offsets, through the interface datagen actually calls."""
    os.environ[transform.ENABLE_ENV_VAR] = "1"
    print("\nVerifying with {}=1: open-state pad_far in the eef frame RobosuiteInterface "
          "reports\n(all must equal {:.1f}mm, i.e. every gripper's fingertips land in the same "
          "place under the same command)".format(transform.ENABLE_ENV_VAR, expected * 1000))
    worst = 0.0
    for name in names:
        far = measure(name, arm=arm, steps=steps, in_eef_frame=True)["open"]["pad_far"]
        error = far - expected
        worst = max(worst, abs(error))
        print("    {:<28s} {:7.2f}mm   error {:+.3f}mm  {}".format(
            name, far * 1000, error * 1000, "ok" if abs(error) <= tolerance else "MISALIGNED"))
    assert worst <= tolerance, (
        "TCP alignment is off by up to {:.3f}mm; GRIPPER_TCP_OFFSET is stale, re-paste the block "
        "printed above".format(worst * 1000))
    print("    all aligned to within {:.3f}mm".format(worst * 1000))


if __name__ == "__main__":
    main()
