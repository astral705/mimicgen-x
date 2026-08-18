# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

__version__ = "1.0.1"

# registers calibrated gripper variants (e.g. CalibratedRobotiq85Gripper) with robosuite's
# gripper_factory as a side effect of import
try:
    import mimicgen.models.robosuite
except ImportError as e:
    print("WARNING: mimicgen robosuite model extensions not imported...")
    print("Got error: {}".format(e))

# try to import all environment interfaces here
try:
    from mimicgen.env_interfaces.robosuite import *
except ImportError as e:
    print("WARNING: robosuite environment interfaces not imported...")
    print("Got error: {}".format(e))

# robosuite_models registers extra robots (e.g. Z1, VX300S) and their grippers (Z1Gripper,
# AlohaGripper) into robosuite's ALL_ROBOTS/ALL_GRIPPERS registries as an import side effect.
# robosuite itself already tries this import internally, but we import it explicitly here too
# so a missing install fails loudly (via the robot/gripper allowlist assert in
# mimicgen/utils/robomimic_utils.py:create_env) instead of silently falling back to fewer
# available robots.
try:
    import robosuite_models
except ImportError as e:
    print("WARNING: robosuite_models not imported (Z1/VX300S robots unavailable)...")
    print("Got error: {}".format(e))

# monkeypatch: Z1's "table" base_xpos_offset formula is copy-pasted from Panda's
# (-0.16 - table_length/2), placing Z1's base exactly as far from the table as Panda's. Z1's
# arm is much shorter than Panda's, so replayed Panda-source eef target poses (esp. positions
# near the far/inner edge of the workspace, e.g. above the peg) put the target near or beyond
# Z1's max reach - the OSC controller saturates a joint against its hard limit trying to get
# closer (verified: joint index 3 pinned to within 0.002 rad of its 1.571 rad upper limit) and
# a persistent ~6cm steady-state tracking error results, regardless of playback speed
# (playback_stretch does not help - confirms this is a reachability limit, not a rate/lag
# issue). Moving the base 0.25m closer to the table (verified via closed-loop probe: tracking
# error to the previously-worst-case target position drops from ~6cm steady-state to <0.5mm,
# with all joints comfortably inside their ranges) resolves this without affecting any other
# robot's placement.
try:
    from robosuite_models.robots.manipulators.z1_robot import Z1
    import os as _os_z1

    _Z1_OFFSET = float(_os_z1.environ.get("MG_Z1_BASE_OFFSET", "0.25"))

    def _z1_base_xpos_offset_closer(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda table_length: (-0.16 - table_length / 2 + _Z1_OFFSET, 0, 0),
        }

    Z1.base_xpos_offset = property(_z1_base_xpos_offset_closer)
except ImportError:
    pass

# monkeypatch: same root cause and fix as Z1 above (VX300S also shares Panda's "table" base
# distance formula, verified via qpos-vs-jnt_range inspection that joints 1 and 4 saturate near
# their limits during cross-embodiment replay). See Z1 comment above for full rationale.
try:
    from robosuite_models.robots.manipulators.vx300s_robot import VX300S
    import os as _os_vx300s

    _VX300S_OFFSET = float(_os_vx300s.environ.get("MG_VX300S_BASE_OFFSET", "0.25"))

    def _vx300s_base_xpos_offset_closer(self):
        return {
            "bins": (-0.5, -0.1, 0),
            "empty": (-0.29, 0, 0),
            "table": lambda table_length: (-0.22 - table_length / 2 + _VX300S_OFFSET, 0, 0),
        }

    VX300S.base_xpos_offset = property(_vx300s_base_xpos_offset_closer)
except ImportError:
    pass

# monkeypatch: robosuite 1.5.2's shipped XArm7Gripper._important_geoms references stale
# geom names ("finger1_pad_collision" / "finger2_pad_collision") that don't exist in the
# compiled xarm7_gripper.xml model (actual pad geoms are named left/right_finger_pad_1/_2).
# Since env._check_grasp() does exact string matching against real contact geom names,
# the mismatch makes grasp detection silently return False forever, regardless of actual
# contact - which breaks mimicgen's grasp-based subtask termination signal for XArm7.
try:
    from robosuite.models.grippers.xarm7_gripper import XArm7GripperBase

    def _xarm7_important_geoms_fixed(self):
        return {
            "left_fingerpad": ["left_finger_pad_1", "left_finger_pad_2"],
            "right_fingerpad": ["right_finger_pad_1", "right_finger_pad_2"],
        }

    XArm7GripperBase._important_geoms = property(_xarm7_important_geoms_fixed)
except ImportError:
    pass

# monkeypatch: robosuite 1.5.2's shipped JacoThreeFingerGripper.format_action has two bugs
# relative to PandaGripper/XArm7Gripper/Robotiq85Gripper's convention (-1 => open, 1 => closed):
# 1. Sign is inverted: it does `current_action -= speed * sign(action)` where every other
#    gripper does `+=`. Verified directly (env.step with a "close" action of +1 for 20 steps
#    drives the finger joints from qpos~0.75 down to qpos~0.001, which is the fully OPEN pose)
#    - sending mimicgen's "close" action actually commands the Jaco gripper to open.
# 2. speed is 0.01 vs. 0.2 for the other grippers (20x slower) - even with the sign fixed, a
#    full open<->close sweep would take ~200 physics steps vs. ~10, far more than mimicgen's
#    grasp dwell budget (subtask_term_offset_range, num_fixed_steps), so closing would never
#    complete before the arm departs for the next subtask.
# Together these fully explain the previously-observed symptom: fingers touch the object
# transiently (e.g. during approach) but the deliberate "close" command open the gripper
# instead, so the object never gets picked up.
try:
    from robosuite.models.grippers.jaco_three_finger_gripper import JacoThreeFingerGripper
    import numpy as _np

    def _jaco_format_action_fixed(self, action):
        assert len(action) == self.dof
        self.current_action = _np.clip(self.current_action + self.speed * _np.sign(action), -1.0, 1.0)
        return self.current_action * _np.array([1, 1, 1])

    JacoThreeFingerGripper.format_action = _jaco_format_action_fixed
    JacoThreeFingerGripper.speed = property(lambda self: 0.2)
except ImportError:
    pass

# NOTE: tried boosting JacoThreeFingerGripper's finger actuator grip force (kp 20->200/60,
# forcerange +-0.3N -> +-3.0N/1.0N) to see if the real Kinova finger force (far weaker than
# Panda's) was why contact (grasp_signal ~90% with playback_stretch=3) wasn't converting to
# task success. Result: it made things WORSE, not better - grasp_signal dropped to 20% (10x
# boost) / 70% (3x boost), and success_rate stayed 0/30 at every force level tested. Stronger
# actuators make the fingers snap shut faster, which knocks the object out of position before
# both sides achieve simultaneous contact, rather than securing it. So the bottleneck is not
# finger force - reverted to stock values. See jaco_kinova3_cross_embodiment_status.md.

# monkeypatch: robosuite_models' Z1Gripper.format_action is a naive identity pass-through
# (`return action`) straight into SimpleGripController, which affine-maps the raw [-1,1] action
# to the actuator's real ctrlrange [-1.57, 0] via `bias + weight*action` where bias=-0.785,
# weight=0.785. Since qpos=0 (the ctrlrange's upper/"0" end) is the OPEN pose (per init_qpos) and
# qpos=-1.57 is CLOSED, this maps action=+1 -> ctrl=0 (OPEN) and action=-1 -> ctrl=-1.57 (CLOSED)
# - backwards from the -1=>open/+1=>closed convention every other gripper (and the replayed Panda
# source demo actions) uses. Verified directly: sending a "close" (+1) action for 30 steps leaves
# qpos ~0 (still open); sending "open" (-1) drives qpos to -1.57 (fully closed). This is the same
# bug category as the JacoThreeFingerGripper fix above (inverted action sign), and fully explains
# why grasp contact was transient/non-load-bearing - the deliberate "close and hold" command was
# actually opening the gripper.
try:
    from robosuite_models.robots.grippers.z1_gripper import Z1Gripper
    import numpy as _np

    def _z1_gripper_format_action_fixed(self, action):
        assert len(action) == self.dof
        return -_np.asarray(action)

    Z1Gripper.format_action = _z1_gripper_format_action_fixed
except ImportError:
    pass

# monkeypatch: empirically-validated orientation correction for Z1. Z1Gripper's `eef` body
# carries a baked-in 90deg-about-(-Y) quat (0.707,0,-0.707,0 in z1_gripper.xml) relative to
# Panda's near-identity eef convention, which naive world-frame pose replay doesn't account for.
# Right-multiplying target_rot by this correction (tested in /tmp/test_z1_rot_correction.py -
# "post" variant; pre/pre_inv/post_inv all performed the same or worse) drops mean orientation
# tracking error from ~33deg to ~18deg and raises grasp_signal hit rate from ~33% to up to 67%
# (10/15) across generation sweeps. Gated to Z1 only; toggle off via MG_Z1_ORIENT_CORRECTION=0.
try:
    from mimicgen.env_interfaces.robosuite import RobosuiteInterface
    import os as _os_z1rot
    import numpy as _np_z1rot
    import robosuite.utils.transform_utils as _T_z1rot
    import mimicgen.utils.pose_utils as _PoseUtils_z1rot

    if _os_z1rot.environ.get("MG_Z1_ORIENT_CORRECTION", "1") != "0":
        _Z1_R_CORR = _T_z1rot.quat2mat(
            _T_z1rot.axisangle2quat(_np_z1rot.array([0.0, -1.0, 0.0]) * (_np_z1rot.pi / 2))
        )
        _orig_target_pose_to_action_z1 = RobosuiteInterface.target_pose_to_action

        def _target_pose_to_action_z1_corrected(self, target_pose, relative=True):
            robot_name = getattr(self.env.robots[0], "name", None)
            if robot_name == "Z1":
                target_pos, target_rot = _PoseUtils_z1rot.unmake_pose(target_pose)
                target_rot = target_rot.dot(_Z1_R_CORR)
                target_pose = _PoseUtils_z1rot.make_pose(target_pos, target_rot)
            return _orig_target_pose_to_action_z1(self, target_pose, relative=relative)

        RobosuiteInterface.target_pose_to_action = _target_pose_to_action_z1_corrected
except ImportError:
    pass

# monkeypatch: parametrize Z1Gripper's collision-geom contact physics (friction/condim/solref/
# solimp) via env vars, to test whether higher friction or additional contact dimensions (adding
# torsional+rolling friction, not just sliding) let the single-rotating-hook mechanism hold the
# nut securely. Diagnostic finding: grasp contact reaches up to 67% (grasp_signal fires) but the
# object never travels with the eef afterward ("grasp is not load-bearing" - see
# z1_vx300s_cross_embodiment_status memory). Stock z1_gripper.xml sets no friction/condim/solref/
# solimp override on stator_col/mover_col at all, so MuJoCo defaults apply (friction
# "1 0.005 0.0001", condim 3 - sliding friction only, no torsional/rolling resistance that would
# help a hook-shaped gripper resist the nut twisting/slipping out). No-op unless the relevant env
# var is set, so it doesn't affect any other robot/run.
try:
    from robosuite_models.robots.grippers.z1_gripper import Z1Gripper
    import os as _os_z1grip

    _Z1_GRIPPER_FRICTION = _os_z1grip.environ.get("MG_Z1_GRIPPER_FRICTION")
    _Z1_GRIPPER_CONDIM = _os_z1grip.environ.get("MG_Z1_GRIPPER_CONDIM")
    _Z1_GRIPPER_SOLREF = _os_z1grip.environ.get("MG_Z1_GRIPPER_SOLREF")
    _Z1_GRIPPER_SOLIMP = _os_z1grip.environ.get("MG_Z1_GRIPPER_SOLIMP")

    if any(v is not None for v in (_Z1_GRIPPER_FRICTION, _Z1_GRIPPER_CONDIM, _Z1_GRIPPER_SOLREF, _Z1_GRIPPER_SOLIMP)):
        _z1_gripper_orig_init = Z1Gripper.__init__

        def _z1_gripper_init_with_physics(self, idn=0):
            _z1_gripper_orig_init(self, idn=idn)
            for geom in self.root.iter("geom"):
                name = geom.get("name") or ""
                if name.endswith("stator_col") or name.endswith("mover_col"):
                    if _Z1_GRIPPER_FRICTION is not None:
                        geom.set("friction", _Z1_GRIPPER_FRICTION)
                    if _Z1_GRIPPER_CONDIM is not None:
                        geom.set("condim", _Z1_GRIPPER_CONDIM)
                    if _Z1_GRIPPER_SOLREF is not None:
                        geom.set("solref", _Z1_GRIPPER_SOLREF)
                    if _Z1_GRIPPER_SOLIMP is not None:
                        geom.set("solimp", _Z1_GRIPPER_SOLIMP)

        Z1Gripper.__init__ = _z1_gripper_init_with_physics
except ImportError:
    pass

# import tasks to make sure they are added to robosuite task registry
try:
    from mimicgen.envs.robosuite.threading import *
    from mimicgen.envs.robosuite.coffee import *
    from mimicgen.envs.robosuite.three_piece_assembly import *
    from mimicgen.envs.robosuite.mug_cleanup import *
    from mimicgen.envs.robosuite.stack import *
    from mimicgen.envs.robosuite.nut_assembly import *
    from mimicgen.envs.robosuite.pick_place import *
except ImportError as e:
    print("WARNING: robosuite environments not imported...")
    print("Got error: {}".format(e))

try:
    from mimicgen.envs.robosuite.hammer_cleanup import *
    from mimicgen.envs.robosuite.kitchen import *
except ImportError as e:
    print("WARNING: robosuite task zoo environments not imported, possibly because robosuite_task_zoo is not installed...")
    print("Got error: {}".format(e))

# stores released dataset links and rollout horizons in global dictionary.
# Structure is given below for each type of dataset:

# robosuite
# {
#   task:
#       url: path in Hugging Face repo
#       horizon: value
#   ...
# }
DATASET_REGISTRY = {}

# Hugging Face repo ID
HF_REPO_ID = "amandlek/mimicgen_datasets"


def register_dataset_link(dataset_type, task, link, horizon):
    """
    Helper function to register dataset link in global dictionary.
    Also takes a @horizon parameter - this corresponds to the evaluation
    rollout horizon that should be used during training.

    Args:
        dataset_type (str): identifies the type of dataset (e.g. source human data, 
            core experiment data, object transfer data)
        task (str): name of task for this dataset
        link (str): download link for the dataset
        horizon (int): evaluation rollout horizon that should be used with this dataset
    """
    if dataset_type not in DATASET_REGISTRY:
        DATASET_REGISTRY[dataset_type] = dict()
    DATASET_REGISTRY[dataset_type][task] = dict(url=link, horizon=horizon)


def register_all_links():
    """
    Record all dataset links in this function.
    """

    ### source human datasets used to generate all data ###
    dataset_type = "source"

    # info for each dataset (name, evaluation horizon, link)
    dataset_infos = [
        ("hammer_cleanup", 500, "source/hammer_cleanup.hdf5"),
        ("kitchen", 800, "source/kitchen.hdf5"),
        ("coffee", 400, "source/coffee.hdf5"),
        ("coffee_preparation", 800, "source/coffee_preparation.hdf5"),
        ("nut_assembly", 500, "source/nut_assembly.hdf5"),
        ("mug_cleanup", 500, "source/mug_cleanup.hdf5"),
        ("pick_place", 1000, "source/pick_place.hdf5"),
        ("square", 400, "source/square.hdf5"),
        ("stack", 400, "source/stack.hdf5"),
        ("stack_three", 400, "source/stack_three.hdf5"),
        ("threading", 400, "source/threading.hdf5"),
        ("three_piece_assembly", 500, "source/three_piece_assembly.hdf5"),
    ]
    for task, horizon, link in dataset_infos:
        register_dataset_link(
            dataset_type=dataset_type,
            task=task,
            horizon=horizon,
            link=link,
        )

    ### core generated datasets ###
    dataset_type = "core"
    dataset_infos = [
        ("hammer_cleanup_d0", 500, "core/hammer_cleanup_d0.hdf5"),
        ("hammer_cleanup_d1", 500, "core/hammer_cleanup_d1.hdf5"),
        ("kitchen_d0", 800, "core/kitchen_d0.hdf5"),
        ("kitchen_d1", 800, "core/kitchen_d1.hdf5"),
        ("coffee_d0", 400, "core/coffee_d0.hdf5"),
        ("coffee_d1", 400, "core/coffee_d1.hdf5"),
        ("coffee_d2", 400, "core/coffee_d2.hdf5"),
        ("coffee_preparation_d0", 800, "core/coffee_preparation_d0.hdf5"),
        ("coffee_preparation_d1", 800, "core/coffee_preparation_d1.hdf5"),
        ("nut_assembly_d0", 500, "core/nut_assembly_d0.hdf5"),
        ("mug_cleanup_d0", 500, "core/mug_cleanup_d0.hdf5"),
        ("mug_cleanup_d1", 500, "core/mug_cleanup_d1.hdf5"),
        ("pick_place_d0", 1000, "core/pick_place_d0.hdf5"),
        ("square_d0", 400, "core/square_d0.hdf5"),
        ("square_d1", 400, "core/square_d1.hdf5"),
        ("square_d2", 400, "core/square_d2.hdf5"),
        ("stack_d0", 400, "core/stack_d0.hdf5"),
        ("stack_d1", 400, "core/stack_d1.hdf5"),
        ("stack_three_d0", 400, "core/stack_three_d0.hdf5"),
        ("stack_three_d1", 400, "core/stack_three_d1.hdf5"),
        ("threading_d0", 400, "core/threading_d0.hdf5"),
        ("threading_d1", 400, "core/threading_d1.hdf5"),
        ("threading_d2", 400, "core/threading_d2.hdf5"),
        ("three_piece_assembly_d0", 500, "core/three_piece_assembly_d0.hdf5"),
        ("three_piece_assembly_d1", 500, "core/three_piece_assembly_d1.hdf5"),
        ("three_piece_assembly_d2", 500, "core/three_piece_assembly_d2.hdf5"),
    ]
    for task, horizon, link in dataset_infos:
        register_dataset_link(
            dataset_type=dataset_type,
            task=task,
            horizon=horizon,
            link=link,
        )

    ### object transfer datasets ###
    dataset_type = "object"
    dataset_infos = [
        ("mug_cleanup_o1", 500, "object/mug_cleanup_o1.hdf5"),
        ("mug_cleanup_o2", 500, "object/mug_cleanup_o2.hdf5"),
    ]
    for task, horizon, link in dataset_infos:
        register_dataset_link(
            dataset_type=dataset_type,
            task=task,
            horizon=horizon,
            link=link,
        )

    ### robot transfer datasets ###
    dataset_type = "robot"
    dataset_infos = [
        ("square_d0_panda", 400, "robot/square_d0_panda.hdf5"),
        ("square_d0_sawyer", 400, "robot/square_d0_sawyer.hdf5"),
        ("square_d0_iiwa", 400, "robot/square_d0_iiwa.hdf5"),
        ("square_d0_ur5e", 400, "robot/square_d0_ur5e.hdf5"),
        ("square_d1_panda", 400, "robot/square_d1_panda.hdf5"),
        ("square_d1_sawyer", 400, "robot/square_d1_sawyer.hdf5"),
        ("square_d1_iiwa", 400, "robot/square_d1_iiwa.hdf5"),
        ("square_d1_ur5e", 400, "robot/square_d1_ur5e.hdf5"),
        ("threading_d0_panda", 400, "robot/threading_d0_panda.hdf5"),
        ("threading_d0_sawyer", 400, "robot/threading_d0_sawyer.hdf5"),
        ("threading_d0_iiwa", 400, "robot/threading_d0_iiwa.hdf5"),
        ("threading_d0_ur5e", 400, "robot/threading_d0_ur5e.hdf5"),
        ("threading_d1_panda", 400, "robot/threading_d1_panda.hdf5"),
        ("threading_d1_sawyer", 400, "robot/threading_d1_sawyer.hdf5"),
        ("threading_d1_iiwa", 400, "robot/threading_d1_iiwa.hdf5"),
        ("threading_d1_ur5e", 400, "robot/threading_d1_ur5e.hdf5"),
    ]
    for task, horizon, link in dataset_infos:
        register_dataset_link(
            dataset_type=dataset_type,
            task=task,
            horizon=horizon,
            link=link,
        )

    ### large_interpolation datasets (larger eval horizons due to longer interpolation segments) ###
    dataset_type = "large_interpolation"
    dataset_infos = [
        ("coffee_d1", 550, "large_interpolation/coffee_d1.hdf5"),
        ("pick_place_d0", 1400, "large_interpolation/pick_place_d0.hdf5"),
        ("square_d1", 500, "large_interpolation/square_d1.hdf5"),
        ("stack_d1", 500, "large_interpolation/stack_d1.hdf5"),
        ("threading_d1", 500, "large_interpolation/threading_d1.hdf5"),
        ("three_piece_assembly_d1", 700, "large_interpolation/three_piece_assembly_d1.hdf5"),
    ]
    for task, horizon, link in dataset_infos:
        register_dataset_link(
            dataset_type=dataset_type,
            task=task,
            horizon=horizon,
            link=link,
        )

register_all_links()
