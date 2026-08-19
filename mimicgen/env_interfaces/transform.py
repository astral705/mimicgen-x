# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Constant per-gripper TCP transform, applied at the MimicGen <-> robosuite boundary.

THE PROBLEM. MimicGen replays a source demo by placing the target robot's `grip_site` where the
source robot's `grip_site` was. But `grip_site` is a hand-placed constant in each gripper XML,
and nothing in robosuite constrains where it sits relative to the fingers. Measured (see
mimicgen/scripts/measure_gripper_geometry.py), the distance from `grip_site` to the fingerpads'
contact face at full open ranges over ~11mm across the grippers this repo uses, and the pad
*centers* range over 27mm. Replaying a Panda demo on IIWA+Robotiq140 therefore lands the object
in a systematically different part of the jaw than the demo intended.

THE FIX. Give each gripper a constant offset `delta_G` along its own site +z (the approach
axis), chosen so that every gripper's open-state fingerpad contact face sits at the same place
in the shifted frame. Datagen then reasons in the shifted frame ("TCP frame") instead of the
raw site frame:

    X_G(t) = S_G(t) . T_G          S_G = grip_site world pose (what OSC actually controls)
                                   T_G = translate(delta_G * z_hat), constant
Generation composes to

    X*_tgt = T_obj' . T_obj^-1 . X_src        (object-centric transform, unchanged)
    S*_tgt = X*_tgt . T_tgt^-1                (converted back before touching the controller)
           = [T_obj' . T_obj^-1 . S_src] . translate((delta_src - delta_tgt) * z_hat)
             \\_______ what we do today _______/  \\________ everything new ________/

so the entire change is a constant translation of the target trajectory along the *target's own*
tool axis. Orientation targets are untouched (T is a pure translation), and when source and
target share a gripper the term is identity -- same-embodiment generation is unaffected.

WHY ALIGN THE FINGERTIP AND NOT THE CONTACT POINT. The depth at which an object actually sits
in the jaw varies per task and per grasp, so aligning contact points would need per-task
calibration. Aligning fingertips does not: the residual "object sits d behind the tip" is the
*same unknown* for every gripper, so it cancels in the transfer regardless of its value. The
open state is the reference because the gripper is always open while approaching, which is both
task-independent and the phase where the geometry actually matters (collisions).

WHY NOT JUST MOVE grip_site IN THE XML. `grip_site` is rigidly fixed to the palm link, which is
what an OSC reference must be -- the contact geometry of a four-bar gripper moves several mm as
it closes. Keeping the controller on `grip_site` and applying this offset only in the datagen
layer also means recorded actions, eef observations and trained policies stay valid.
"""
import os

import numpy as np


# Offsets in metres along each gripper's own grip_site +z, aligning its OPEN-state fingerpad
# contact face to PandaGripper's (Panda is the source embodiment for every demo here, so its
# offset is 0 and its own generation is bit-identical with alignment on).
#
# REGENERATE with:  python -m mimicgen.scripts.measure_gripper_geometry --json
# and paste the block it prints. Do not hand-edit: the Robotiq entries differ between the
# calibrated and native variants because capping the open width changes where the four-bar
# linkage parks the pads, which moves the contact face by several mm.
GRIPPER_TCP_OFFSET = {
    "PandaGripper": +0.00000,
    "RethinkGripper": +0.00550,
    "Robotiq85Gripper": +0.00187,
    "CalibratedRobotiq85Gripper": +0.00457,
    "Robotiq140Gripper": -0.00166,
    "CalibratedRobotiq140Gripper": +0.00347,
    "YamGripper": +0.00660,
    "RobotiqHandEGripper": +0.00560,
    "WSG50Gripper": +0.01160,
    "OnRobotRG2Gripper": +0.01260,
}

# Off by default: turning it on changes the actions generated for every non-Panda embodiment,
# so it is opt-in until a transfer run has been evaluated against the unaligned baseline.
ENABLE_ENV_VAR = "MG_TCP_ALIGN"


class EefTransform(object):
    """A constant rigid transform between the controller's `grip_site` frame and the frame
    MimicGen treats as the end effector.

    Held as a full 4x4 (not just a scalar) so that a future per-embodiment *orientation*
    correction -- e.g. the Z1 wrist correction currently monkeypatched in mimicgen/__init__.py
    -- can fold into the same object instead of stacking another patch.
    """

    def __init__(self, matrix=None):
        self.matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=np.float64)
        assert self.matrix.shape == (4, 4)
        self.inv_matrix = np.linalg.inv(self.matrix)

    @classmethod
    def from_approach_offset(cls, offset):
        """Translate the eef frame by @offset metres along the site's +z (approach) axis."""
        matrix = np.eye(4)
        matrix[2, 3] = float(offset)
        return cls(matrix)

    @property
    def is_identity(self):
        return bool(np.allclose(self.matrix, np.eye(4)))

    def site_to_eef(self, pose):
        """Raw grip_site pose(s) -> the eef pose MimicGen reasons about. Shape [..., 4, 4]."""
        return np.matmul(np.asarray(pose, dtype=np.float64), self.matrix)

    def eef_to_site(self, pose):
        """Inverse of @site_to_eef: an eef pose -> the grip_site pose to command."""
        return np.matmul(np.asarray(pose, dtype=np.float64), self.inv_matrix)

    def __repr__(self):
        return "EefTransform(dz={:+.5f}m)".format(self.matrix[2, 3])


IDENTITY_TRANSFORM = EefTransform()


def is_enabled():
    """TCP alignment is opt-in via the MG_TCP_ALIGN env var."""
    return os.environ.get(ENABLE_ENV_VAR, "0") != "0"


def transform_for_gripper(gripper_name):
    """Look up the constant TCP transform for a gripper class name.

    Raises on an unregistered gripper rather than defaulting to identity: silently falling back
    would leave a newly added gripper misaligned in exactly the way this module exists to fix,
    and the failure would only show up as a lower transfer success rate.
    """
    if not is_enabled():
        return IDENTITY_TRANSFORM
    if gripper_name not in GRIPPER_TCP_OFFSET:
        raise KeyError(
            "no TCP offset registered for gripper {!r}. Measure it with\n"
            "    python -m mimicgen.scripts.measure_gripper_geometry {}\n"
            "and add the printed entry to GRIPPER_TCP_OFFSET in {}, or unset {} to run "
            "unaligned.".format(gripper_name, gripper_name, __file__, ENABLE_ENV_VAR)
        )
    return EefTransform.from_approach_offset(GRIPPER_TCP_OFFSET[gripper_name])


def transform_for_robot(robot, arm="right"):
    """Constant TCP transform for a robosuite robot's mounted gripper."""
    if not is_enabled():
        return IDENTITY_TRANSFORM
    return transform_for_gripper(type(robot.gripper[arm]).__name__)
