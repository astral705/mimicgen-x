# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

__version__ = "1.0.1"

# try to import all environment interfaces here
try:
    from mimicgen.env_interfaces.robosuite import *
except ImportError as e:
    print("WARNING: robosuite environment interfaces not imported...")
    print("Got error: {}".format(e))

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
