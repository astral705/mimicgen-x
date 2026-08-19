# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""
Calibrated gripper variants for cross-embodiment action replay.

Background: a gripper action of -1 ("open") / +1 ("close") is not a target position -- each
gripper's format_action() integrates by `speed * np.sign(action)` every step, so holding any
constant nonzero action for enough steps saturates the gripper to its OWN native fully-open or
fully-closed extreme (there is no way to hold a stable intermediate width via a constant action
value). Panda's native open width (finger-pad-to-finger-pad) is ~87mm; Robotiq85 (used on UR5e
in this repo) natively opens to ~111mm and Robotiq140 (used on IIWA) to ~130mm. So replaying
Panda's recorded gripper actions verbatim onto UR5e/IIWA does not reproduce Panda's real open
width -- it reproduces each gripper's own, much wider, native open width instead.

The classes below cap how far the "open" saturation point is allowed to go, so that the
gripper's own native fully-open action ("-1", held) settles at ~Panda's open width instead of
its native one, while still closing all the way down to its native fully-closed position ("+1",
held) unchanged. This only rescales where "-1" saturates to; it does not change the underlying
robosuite package or its XML/ctrlrange files.

OPEN_CAP is the fraction of the native open(0)->closed(1) current_action path at which the
"open" saturation point is pinned. It was found empirically (not analytically, since the
Robotiq jaw is a nonlinear 4-bar linkage) by bisecting in simulation for the fraction whose
steady-state fingerpad separation matches Panda's ~87mm -- see
diagnostics/measure_gripper_open_width.py. Re-run that script if Panda's gripper geometry,
the task's initialization_noise, or robosuite's gripper XML files ever change.
"""
import os

import numpy as np

from robosuite.models.grippers import GRIPPER_MAPPING
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.grippers.robotiq_85_gripper import Robotiq85Gripper
from robosuite.models.grippers.robotiq_140_gripper import Robotiq140Gripper

import mimicgen

# NOTE: this path deliberately does NOT contain a directory component literally named
# "robosuite". robosuite 1.5.2 installs MujocoEnv.edit_model_xml as a default XML processor that
# runs on *every* env construction (in 1.4 it only ran when replaying a recorded model XML): it
# takes each <mesh>/<texture> file path, finds the LAST path component named "robosuite", and
# re-roots the remainder at robosuite's own package directory. An asset under
# mimicgen/models/robosuite/assets/... therefore silently becomes
# <site-packages>/robosuite/assets/... -- which either fails to open (new assets, e.g. the yam
# gripper meshes) or, worse, resolves to an unrelated robosuite mesh of the same name.
XML_ASSETS_BASE_PATH = os.path.join(mimicgen.__path__[0], "models/assets")


class _CalibratedOpenGripperMixin:
    """Caps the "open" (action=-1) saturation point of a rate-integrated gripper's
    current_action to OPEN_CAP of the way toward "closed", instead of the native 0 (fully
    open). Closing (action=+1) is left untouched -- it still saturates to the native fully
    closed current_action.

    Subclasses must define OPEN_CAP (float in [0, 1)) and NATIVE_OPEN_VEC / NATIVE_CLOSED_VEC
    (the real current_action arrays observed at native saturation -- these encode each
    gripper's own sign convention, e.g. Robotiq85 is shape (1,) uniform-sign, Robotiq140 is
    shape (2,) mixed-sign, so they can't be assumed and must be measured).

    current_action is a property, not a plain attribute: robosuite resets a gripper's openness
    between episodes by directly assigning `gripper.current_action = np.zeros(gripper.dof)`
    (GripperModel.__init__ and single_arm.py's reset path -- these are the ONLY two places
    outside a gripper's own format_action that touch current_action anywhere in robosuite, so
    this is safe to intercept). An earlier version of this class tracked openness in a plain
    `self._closedness` attribute instead, which robosuite's reset never touched -- so openness
    silently carried over from the end of one demo into the start of the next across an entire
    eval loop (env is constructed once, reset() many times), which measurably hurt success rate
    (a warmup phase with a fixed step budget doesn't get enough steps to re-open from
    "still closed from the last demo"). Routing the reset assignment through this property is
    what makes _closedness correctly go back to 0.0 (native open) every episode.
    """

    OPEN_CAP = None
    NATIVE_OPEN_VEC = None
    NATIVE_CLOSED_VEC = None

    @property
    def current_action(self):
        calibrated_closedness = self.OPEN_CAP + self._closedness * (1.0 - self.OPEN_CAP)
        return self.NATIVE_OPEN_VEC + calibrated_closedness * (
            self.NATIVE_CLOSED_VEC - self.NATIVE_OPEN_VEC
        )

    @current_action.setter
    def current_action(self, value):
        # Any external assignment (construction, or robosuite's per-episode reset) means
        # "start of episode" -- reset our internal progress tracker to native-open.
        self._closedness = 0.0

    def format_action(self, action):
        assert len(action) == self.dof
        self._closedness = np.clip(self._closedness + self.speed * np.sign(action), 0.0, 1.0)
        return self.current_action


class CalibratedRobotiq85Gripper(_CalibratedOpenGripperMixin, Robotiq85Gripper):
    """Robotiq85 (UR5e's gripper in this repo), open-capped to match Panda's ~87mm open width.

    NOTE: the vectors are length 2, not length 1. Robotiq85Gripper.format_action broadcasts its
    length-1 stored current_action up to the gripper's 2 actuators (`current_action *
    np.array([1.0, 1.0]) + ...`) on the first call of an episode, and SimpleGripController asserts
    the formatted action matches its control_dim (= 2 actuators). Returning a length-1 vector here
    raised "Delta qpos must be equal to the control dimension of the robot! Expected 2, got 1" on
    the very first env.step, i.e. this variant could not run at all before this fix."""

    OPEN_CAP = 0.3008
    NATIVE_OPEN_VEC = np.array([-1.0, -1.0])
    NATIVE_CLOSED_VEC = np.array([1.0, 1.0])


class CalibratedRobotiq140Gripper(_CalibratedOpenGripperMixin, Robotiq140Gripper):
    """Robotiq140 (IIWA's gripper in this repo), open-capped to match Panda's ~87mm open width."""

    OPEN_CAP = 0.3438
    NATIVE_OPEN_VEC = np.array([-1.0, 1.0])
    NATIVE_CLOSED_VEC = np.array([1.0, -1.0])


# Register with robosuite's gripper_factory so gripper_types="CalibratedRobotiq85Gripper" /
# "CalibratedRobotiq140Gripper" resolve, exactly like any built-in robosuite gripper name.
# This mutates robosuite's in-memory registry dict at import time -- it does not touch any
# robosuite package file on disk.
GRIPPER_MAPPING["CalibratedRobotiq85Gripper"] = CalibratedRobotiq85Gripper
GRIPPER_MAPPING["CalibratedRobotiq140Gripper"] = CalibratedRobotiq140Gripper


class YamGripper(GripperModel):
    """1-DoF genuinely parallel-jaw gripper (i.e. two independent slide fingers, not a four-bar
    linkage like Robotiq85/140 or XArm7Gripper), adapted from I2RT Robotics' YAM arm
    (i2rt-robotics/i2rt, MIT license) -- see
    mimicgen/models/robosuite/assets/grippers/yam/yam_gripper.xml for the source XML and
    adaptation notes.

    finger_joint1's range is 0 (closed) .. 0.039574 (open) -- the source hardware's own
    convention (see the XML's header comment). finger_joint2 is not independently actuated; it
    is slaved to finger_joint1 via an <equality> constraint in the XML (mirrored via opposite
    joint axis direction), the same single-motor-plus-mirror design as Robotiq85Gripper.
    """

    def __init__(self, idn=0):
        super().__init__(os.path.join(XML_ASSETS_BASE_PATH, "grippers/yam/yam_gripper.xml"), idn=idn)

    def format_action(self, action):
        """
        -1 => open, 1 => closed.

        The returned value is NOT a joint position: robosuite's SimpleGripController affinely
        maps whatever format_action returns from [-1, 1] onto the actuator's own ctrlrange
        (`scale_action`), exactly as PandaGripper/Robotiq85Gripper do. This gripper's actuator
        has ctrlrange="0 0.039574" with 0 = closed, so +1 here means fully open and -1 fully
        closed. An earlier version returned the raw joint target (0 .. 0.039574) directly, which
        the controller then rescaled a second time: a "fully open" command of 0.039574 landed at
        ctrl = 0.0206, i.e. the jaws sat frozen half-open and never moved for the whole episode
        regardless of the commanded action (0/50 success, no grasp ever completed).

        Args:
            action (np.array): gripper-specific action

        Raises:
            AssertionError: [Invalid action dimension size]
        """
        assert len(action) == 1
        self.current_action = np.clip(self.current_action - self.speed * np.sign(action), -1.0, 1.0)
        return self.current_action

    @property
    def init_qpos(self):
        # Half-open, i.e. the joint pose corresponding to robosuite's per-episode reset of
        # current_action to 0 (which maps to the midpoint of the actuator's ctrlrange). Same
        # relationship PandaGripper has between its init_qpos 0.0208 and its ctrlrange [0, 0.04].
        return np.array([0.019787, 0.019787])

    @property
    def speed(self):
        # normalized units per control step, so a full open<->close sweep takes 10 steps -- the
        # same rate as PandaGripper / Robotiq85Gripper, which is what the replayed Panda source
        # actions' grasp dwell budget assumes
        return 0.2

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["left_fingerpad_collision"],
            "right_finger": ["right_fingerpad_collision"],
            "left_fingerpad": ["left_fingerpad_collision"],
            "right_fingerpad": ["right_fingerpad_collision"],
        }


GRIPPER_MAPPING["YamGripper"] = YamGripper


class _SliderParallelJawGripper(GripperModel):
    """Shared behaviour for the hand-authored, genuinely parallel-jaw (two mirrored slide
    joints, no four-bar linkage) grippers below: WSG50Gripper and OnRobotRG2Gripper.

    Subclasses supply XML_PATH and FINGER_STROKE (the per-finger travel in metres; the full jaw
    stroke is twice that, since both jaws move symmetrically). Everything else -- action
    convention, speed, init pose, important geoms -- is identical between them because both XMLs
    were authored to the same conventions.

    Action convention: format_action returns a *normalized* target in [-1, 1], not a joint
    position in metres. robosuite's gripper controller rescales the returned vector from [-1, 1]
    onto each gripper actuator's own ctrlrange (that is why PandaGripper, whose finger_joint1
    ctrlrange is [0, 0.04], returns +-1 rather than 0/0.04). Both XMLs declare ctrlrange
    "0 FINGER_STROKE" with 0 = jaws touching, so -1 maps to fully closed and +1 to fully open,
    hence the MINUS sign here: the repo-wide gripper action convention is -1 => open,
    +1 => closed.

    The returned vector has length 1 because each XML declares exactly ONE <position> actuator
    (the second finger is slaved by an <equality> joint constraint, mirroring the real hardware's
    single spindle/motor). robosuite's SimpleGripController asserts the formatted action's length
    equals its control_dim == the number of gripper actuators, so an extra element here would
    raise "Delta qpos must be equal to the control dimension of the robot" on the first step --
    the failure mode CalibratedRobotiq85Gripper's docstring above records.
    """

    XML_PATH = None
    FINGER_STROKE = None

    def __init__(self, idn=0):
        super().__init__(os.path.join(XML_ASSETS_BASE_PATH, self.XML_PATH), idn=idn)

    def format_action(self, action):
        """
        Maps continuous action into the single finger actuator's normalized ctrl target.
        -1 => open, 1 => closed

        Args:
            action (np.array): gripper-specific action

        Raises:
            AssertionError: [Invalid action dimension size]
        """
        assert len(action) == 1
        self.current_action = np.clip(self.current_action - self.speed * np.sign(action), -1.0, 1.0)
        return self.current_action

    @property
    def init_qpos(self):
        # Fully OPEN, for both mirrored slide joints (robosuite broadcasts init_qpos across the
        # gripper's joint qpos slice). This is also what makes
        # `python -m mimicgen.scripts.measure_gripper_geometry` report the datasheet stroke as
        # the "open" jaw width -- that script reads the open pose straight off init_qpos.
        return np.array([self.FINGER_STROKE, self.FINGER_STROKE])

    @property
    def speed(self):
        # normalized units per control step, so a full open<->close sweep takes 10 steps -- the
        # same rate as PandaGripper / Robotiq85Gripper, which is what the replayed Panda source
        # actions' grasp dwell budget assumes
        return 0.2

    @property
    def _important_geoms(self):
        # The flat box pads are the ONLY collidable geoms on either jaw (all structural boxes in
        # the XMLs are visual-only), so these names are both what env._check_grasp matches on and
        # the complete contact surface of the gripper.
        return {
            "left_finger": ["left_fingerpad_collision"],
            "right_finger": ["right_fingerpad_collision"],
            "left_fingerpad": ["left_fingerpad_collision"],
            "right_fingerpad": ["right_fingerpad_collision"],
        }


class WSG50Gripper(_SliderParallelJawGripper):
    """Schunk / Weiss Robotics WSG 50-110, the parallel gripper usually mounted on a KUKA LBR
    iiwa. Hand-authored MJCF built from the published datasheet (110 mm total stroke = 55 mm per
    finger, 5-80 N grip force, 146 x 50 x 97 mm envelope, 1.2 kg) rather than converted from
    vendor CAD -- see mimicgen/models/assets/grippers/wsg50/wsg50_gripper.xml for the full
    provenance and frame-convention notes.

    Measured against PandaGripper with `python -m mimicgen.scripts.measure_gripper_geometry`:
    jaw_width_m 0.110 open / 0.0 closed, closing_axis "x", pad_center_in_site_frame [0, 0, 0]
    (Panda: "x", [0, 0, -0.0036]) -- i.e. the grip_site sits at the centre of the pad contact
    region with +z along the approach direction and +-x along the closing direction, which is
    the invariant that lets a Panda-recorded absolute-pose action stream be replayed here.
    """

    XML_PATH = "grippers/wsg50/wsg50_gripper.xml"
    FINGER_STROKE = 0.055


class OnRobotRG2Gripper(_SliderParallelJawGripper):
    """OnRobot RG2, the standard 2-finger gripper of the UR ecosystem. Hand-authored MJCF built
    from the published datasheet (100 mm total stroke = 50 mm per finger, 3-40 N grip force,
    0.78 kg).

    NOTE: modelled as an equivalent PURE PARALLEL SLIDER, not as the real RG2's 2-link
    parallelogram. The arc the real fingertips sweep displaces them by <10 mm along the approach
    axis over the whole stroke (below the replay harness's ~20 mm OSC tracking error), while a
    linkage would make jaw width a nonlinear function of the actuated joint -- exactly the
    property that forced the empirical OPEN_CAP bisection for Robotiq85/140 above. See
    mimicgen/models/assets/grippers/onrobot_rg2/onrobot_rg2_gripper.xml for the full rationale.

    Measured against PandaGripper with `python -m mimicgen.scripts.measure_gripper_geometry`:
    jaw_width_m 0.100 open / 0.0 closed, closing_axis "x", pad_center_in_site_frame [0, 0, 0]
    (Panda: "x", [0, 0, -0.0036]).
    """

    XML_PATH = "grippers/onrobot_rg2/onrobot_rg2_gripper.xml"
    FINGER_STROKE = 0.050


# Same in-memory registration as above, so gripper_types="WSG50Gripper" /
# "OnRobotRG2Gripper" resolve exactly like any built-in robosuite gripper name.
GRIPPER_MAPPING["WSG50Gripper"] = WSG50Gripper
GRIPPER_MAPPING["OnRobotRG2Gripper"] = OnRobotRG2Gripper


class RobotiqHandEGripper(_SliderParallelJawGripper):
    """Robotiq Hand-E, the compact parallel gripper commonly paired with UR e-series and IIWA
    arms. Unlike Robotiq85/140 (four-bar linkages whose jaws rotate as they close), the Hand-E's
    two jaws translate on a common rail, so it is a true parallel jaw and fits the
    _SliderParallelJawGripper contract above without any linkage linearization.

    Geometry is NOT hand-authored: it is taken from macmacal/robotiq_hande_description (Apache
    2.0), whose meshes are FreeCAD conversions of Robotiq's own published STEP files and whose
    URDF supplies every dimension (99 mm body height, 37.5 mm body radius, 0.86387 kg body /
    0.03804 kg per finger, 0..25 mm per-finger prismatic range == the datasheet's 50 mm stroke,
    130 N effort limit). See mimicgen/models/assets/grippers/robotiq_hande/
    robotiq_hande_gripper.xml for the provenance, the mesh conversion/decimation record, and the
    frame-convention derivation; the source project's license is vendored next to it.

    Measured against PandaGripper with `python -m mimicgen.scripts.measure_gripper_geometry`:
    jaw_width_m 0.050 open / 0.0 closed, closing_axis "x", pad_center_in_site_frame [0, 0, 0]
    (Panda: "x", [0, 0, -0.0036]). 50 mm is the real Hand-E stroke and is the narrowest jaw of
    any gripper in this file -- narrower than Panda's own ~80 mm native open width -- so a
    replayed Panda demo whose grasp approach relies on a wider gap will simply collide; that is
    hardware truth, not a modelling artifact.
    """

    XML_PATH = "grippers/robotiq_hande/robotiq_hande_gripper.xml"
    FINGER_STROKE = 0.025

    @property
    def _important_geoms(self):
        # Overridden (rather than inherited) because this XML splits each jaw blade into two
        # boxes: the distal 20 mm pad, which is the real contact patch and the only thing
        # env._check_grasp should count as a grasp, plus the proximal remainder of the blade,
        # which exists only so objects cannot tunnel into the back of the jaw. The proximal box
        # therefore belongs under "left_finger"/"right_finger" (the whole finger's contact
        # surface) but NOT under "left_fingerpad"/"right_fingerpad" (what _check_grasp keys on).
        return {
            "left_finger": ["left_fingerpad_collision", "left_finger_collision"],
            "right_finger": ["right_fingerpad_collision", "right_finger_collision"],
            "left_fingerpad": ["left_fingerpad_collision"],
            "right_fingerpad": ["right_fingerpad_collision"],
        }


GRIPPER_MAPPING["RobotiqHandEGripper"] = RobotiqHandEGripper
