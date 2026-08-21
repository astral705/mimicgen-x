# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

"""
Collection of utilities related to robomimic.
"""
import sys
import json
import traceback
import argparse
from copy import deepcopy

import robomimic
from robomimic.utils.log_utils import PrintLogger
import robomimic.utils.env_utils as EnvUtils
from robomimic.scripts.playback_dataset import playback_dataset, DEFAULT_CAMERAS

from mimicgen.utils.misc_utils import deep_update


def make_print_logger(txt_file):
    """
    Makes a logger that mirrors stdout and stderr to a text file.

    Args:
        txt_file (str): path to txt file to write
    """
    logger = PrintLogger(txt_file)
    sys.stdout = logger
    sys.stderr = logger
    return logger


def create_env(
    env_meta,
    env_name=None,
    env_class=None,
    robot=None,
    gripper=None,
    env_meta_update_kwargs=None,
    camera_names=None,
    camera_height=84,
    camera_width=84,
    render=None, 
    render_offscreen=None, 
    use_image_obs=None, 
    use_depth_obs=None, 
):
    """
    Helper function to create the environment from dataset metadata and arguments.

    Args:
        env_meta (dict): environment metadata compatible with robomimic, see
            https://robomimic.github.io/docs/modules/environments.html
        env_name (str or None): if provided, override environment name 
            in @env_meta
        env_class (class or None): if provided, use this class instead of the
            one inferred from @env_meta
        robot (str or None): if provided, override the robot argument in
            @env_meta. Currently only supported by robosuite environments.
        gripper (str or None): if provided, override the gripper argument in
            @env_meta. Currently only supported by robosuite environments.
        env_meta_update_kwargs (dict or None): if provided, update the environment
            metadata with these kwargs
        camera_names (list of str or None): list of camera names that correspond to image observations
        camera_height (int): camera height for all cameras
        camera_width (int): camera width for all cameras
        render (bool or None): optionally override rendering behavior
        render_offscreen (bool or None): optionally override rendering behavior
        use_image_obs (bool or None): optionally override rendering behavior
        use_depth_obs (bool or None): optionally override rendering behavior
    """
    env_meta = deepcopy(env_meta)

    # maybe override some settings in environment metadata
    if env_name is not None:
        env_meta["env_name"] = env_name
    if robot is not None:
        # for now, only support this argument for robosuite environments
        assert EnvUtils.is_robosuite_env(env_meta)
        assert robot in ["IIWA", "Sawyer", "UR5e", "Panda", "Jaco", "Kinova3", "XArm7", "Z1", "VX300S"]
        env_meta["env_kwargs"]["robots"] = [robot]
    if gripper is not None:
        # for now, only support this argument for robosuite environments
        assert EnvUtils.is_robosuite_env(env_meta)
        # Validate against the live registry rather than a hardcoded list: mimicgen adds several
        # grippers (WSG50Gripper, OnRobotRG2Gripper, RobotiqHandEGripper, the Calibrated Robotiq
        # variants, ...) to GRIPPER_MAPPING at import time, and a stale literal list silently
        # blocks generation on any of them.
        from robosuite.models.grippers import GRIPPER_MAPPING
        assert gripper in GRIPPER_MAPPING, "unknown gripper {!r}; registered: {}".format(
            gripper, sorted(str(k) for k in GRIPPER_MAPPING))
        env_meta["env_kwargs"]["gripper_types"] = [gripper]

    # maybe update environment metadata with additional kwargs
    if env_meta_update_kwargs is not None:
        deep_update(env_meta, env_meta_update_kwargs)

    if EnvUtils.is_robosuite_env(env_meta):
        # MimicGen's waypoint execution (env_interfaces.robosuite.target_pose_to_action) always
        # produces normalized delta-pose actions in the world frame, regardless of what action
        # convention the source dataset's env_meta was recorded with (e.g. env_meta inherited from
        # an absolute-action source dataset would otherwise configure the arm controller with
        # input_type="absolute", causing robosuite to misinterpret these small delta values as
        # literal absolute world-frame targets). Force every arm controller part to the delta/world
        # convention that the data generation pipeline actually assumes.
        body_parts = env_meta.get("env_kwargs", {}).get("controller_configs", {}).get("body_parts", {})
        for part_config in body_parts.values():
            if isinstance(part_config, dict) and ("input_type" in part_config):
                part_config["input_type"] = "delta"
                part_config["input_ref_frame"] = "world"

    if robot == "XArm7":
        # XArm7 is a 7-DOF redundant arm (task space is 6D), so replayed source-robot eef poses
        # can drive the null-space-free redundant joint toward a joint limit (observed: arm stalls
        # at a joint limit near closest approach to the object, well short of contact). Relaxing
        # orientation stiffness relative to position gives the OSC controller's IK more slack to
        # prioritize reaching the target position over exact orientation tracking.
        right = env_meta["env_kwargs"]["controller_configs"]["body_parts"]["right"]
        pos_kp = right.get("kp", 500)
        if isinstance(pos_kp, list):
            pos_kp = pos_kp[0]
        right["kp"] = [pos_kp] * 3 + [pos_kp * 0.4] * 3

    if camera_names is None:
        camera_names = []

    # create environment
    env = EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        env_class=env_class,
        camera_names=camera_names, 
        camera_height=camera_height, 
        camera_width=camera_width, 
        reward_shaping=False,
        render=render,
        render_offscreen=render_offscreen,
        use_image_obs=use_image_obs,
        use_depth_obs=use_depth_obs,
    )

    if robot == "XArm7":
        # Bias the OSC null-space rest posture to the middle of each joint's range, instead of
        # leaving it at whatever configuration the arm happened to be built in (robosuite's
        # default). This gives the controller's null-space secondary objective room to move the
        # redundant 7th joint away from its limits without affecting the 6D end-effector task.
        import numpy as np
        raw_env = env.env if hasattr(env, "env") else env
        arm = raw_env.robots[0]
        joint_range = raw_env.sim.model.jnt_range[arm.joint_indexes]
        mid_qpos = joint_range.mean(axis=1)
        arm.part_controllers["right"].update_initial_joints(mid_qpos)

    return env


def make_dataset_video(
    dataset_path,
    video_path,
    num_render=None,
    render_image_names=None,
    use_obs=False,
    video_skip=5,
):
    """
    Helper function to set up args and call @playback_dataset from robomimic
    to get video of generated dataset.
    """
    print("\nmake_dataset_video(\n\tdataset_path={},\n\tvideo_path={},{}\n)".format(
        dataset_path,
        video_path,
        "\n\tnum_render={},".format(num_render) if num_render is not None else "",
    ))
    playback_args = argparse.Namespace()
    playback_args.dataset = dataset_path
    playback_args.filter_key = None
    playback_args.n = num_render
    playback_args.use_obs = use_obs
    playback_args.use_actions = False
    playback_args.render = False
    playback_args.video_path = video_path
    playback_args.video_skip = video_skip
    playback_args.render_image_names = render_image_names
    if (render_image_names is None):
        # default robosuite
        playback_args.render_image_names = ["agentview"]
    playback_args.render_depth_names = None
    playback_args.first = False

    try:
        playback_dataset(playback_args)
    except Exception as e:
        res_str = "playback failed with error:\n{}\n\n{}".format(e, traceback.format_exc())
        print(res_str)


def get_default_env_cameras(env_meta):
    """
    Get the default set of cameras for a particular robomimic environment type.

    Args:
        env_meta (dict): environment metadata compatible with robomimic, see
            https://robomimic.github.io/docs/modules/environments.html

    Returns:
        camera_names (list of str): list of camera names that correspond to image observations
    """
    return DEFAULT_CAMERAS[EnvUtils.get_env_type(env_meta=env_meta)]
