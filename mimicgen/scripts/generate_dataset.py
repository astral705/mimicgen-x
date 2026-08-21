# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

"""
Main data generation script.

Examples:

    # run normal data generation
    python generate_dataset.py --config /path/to/config.json

    # render all data generation attempts on-screen
    python generate_dataset.py --config /path/to/config.json --render

    # render all data generation attempts to a video
    python generate_dataset.py --config /path/to/config.json --video_path /path/to/video.mp4

    # run a quick debug run
    python generate_dataset.py --config /path/to/config.json --debug

    # pause after every subtask to debug data generation
    python generate_dataset.py --config /path/to/config.json --render --pause_subtask
"""

import os
import shutil
import json
import time
import argparse
import traceback
import random
import imageio
import numpy as np
from copy import deepcopy

import robomimic
from robomimic.utils.file_utils import get_env_metadata_from_dataset

import mimicgen
import mimicgen.utils.file_utils as MG_FileUtils
import mimicgen.utils.robomimic_utils as RobomimicUtils

from mimicgen.configs import config_factory, MG_TaskSpec
from mimicgen.datagen.data_generator import DataGenerator
from mimicgen.env_interfaces.base import make_interface


def get_important_stats(
    new_dataset_folder_path,
    num_success,
    num_failures,
    num_attempts,
    num_problematic,
    start_time=None,
    ep_length_stats=None,
):
    """
    Return a summary of important stats to write to json.

    Args:
        new_dataset_folder_path (str): path to folder that will contain generated dataset
        num_success (int): number of successful trajectories generated
        num_failures (int): number of failed trajectories
        num_attempts (int): number of total attempts
        num_problematic (int): number of problematic trajectories that failed due
            to a specific exception that was caught
        start_time (float or None): starting time for this run from time.time()
        ep_length_stats (dict or None): if provided, should have entries that summarize
            the episode length statistics over the successfully generated trajectories

    Returns:
        important_stats (dict): dictionary with useful summary of statistics
    """
    important_stats = dict(
        generation_path=new_dataset_folder_path,
        success_rate=((100. * num_success) / num_attempts),
        failure_rate=((100. * num_failures) / num_attempts),
        num_success=num_success,
        num_failures=num_failures,
        num_attempts=num_attempts,
        num_problematic=num_problematic,
    )
    if (ep_length_stats is not None):
        important_stats.update(ep_length_stats)
    if start_time is not None:
        # add in time taken
        important_stats["time spent (hrs)"] = "{:.2f}".format((time.time() - start_time) / 3600.)
    return important_stats


def generate_dataset(
    mg_config,
    auto_remove_exp=False,
    render=False,
    video_path=None,
    video_skip=5,
    video_path_per_trial=False,
    render_image_names=None,
    pause_subtask=False,
):
    """
    Main function to collect a new dataset with MimicGen.

    Args:
        mg_config (MG_Config instance): MimicGen config object

        auto_remove_exp (bool): if True, will remove generation folder if it exists, else
            user will be prompted to decide whether to keep existing folder or not

        render (bool): if True, render each data generation attempt on-screen

        video_path (str or None): if provided, render the data generation attempts to the 
            provided video path

        video_skip (int): skip every nth frame when writing video

        video_path_per_trial (bool): if True (and @video_path provided), write one video file
            per trial (named by attempt number, derived from @video_path) instead of
            concatenating every attempt into a single video file

        render_image_names (list of str or None): if provided, specify camera names to
            use during on-screen / off-screen rendering to override defaults

        pause_subtask (bool): if True, pause after every subtask during generation, for
            debugging.
    """

    # time this run
    start_time = time.time()

    # check some args
    write_video = (video_path is not None)
    assert not (render and write_video) # either on-screen or video but not both
    if pause_subtask:
        assert render, "should enable on-screen rendering for pausing to be useful"

    if write_video:
        # debug video - use same cameras as observations
        if len(mg_config.obs.camera_names) > 0:
            assert render_image_names is None
            render_image_names = list(mg_config.obs.camera_names)

    # path to source dataset
    source_dataset_path = os.path.expandvars(os.path.expanduser(mg_config.experiment.source.dataset_path))

    # get environment metadata from dataset
    env_meta = get_env_metadata_from_dataset(dataset_path=source_dataset_path)


    # set seed for generation
    random.seed(mg_config.experiment.seed)
    np.random.seed(mg_config.experiment.seed)

    # create new folder for this data generation run
    base_folder = os.path.expandvars(os.path.expanduser(mg_config.experiment.generation.path))
    new_dataset_folder_name = mg_config.experiment.name
    new_dataset_folder_path = os.path.join(
        base_folder,
        new_dataset_folder_name,
    )
    print("\nData will be generated at: {}".format(new_dataset_folder_path))

    # ensure dataset folder does not exist, and make new folder
    exist_ok = False
    if os.path.exists(new_dataset_folder_path):
        if not auto_remove_exp:
            ans = input("\nWARNING: dataset folder ({}) already exists! \noverwrite? (y/n)\n".format(new_dataset_folder_path))
        else:
            ans = "y"
        if ans == "y":
            print("Removed old results folder at {}".format(new_dataset_folder_path))
            shutil.rmtree(new_dataset_folder_path)
        else:
            print("Keeping old dataset folder. Note that individual files may still be overwritten.")
            exist_ok = True
    os.makedirs(new_dataset_folder_path, exist_ok=exist_ok)

    # log terminal output to text file
    RobomimicUtils.make_print_logger(txt_file=os.path.join(new_dataset_folder_path, 'log.txt'))

    # save config to disk
    MG_FileUtils.write_json(
        json_dic=mg_config,
        json_path=os.path.join(new_dataset_folder_path, "mg_config.json"),
    )

    print("\n============= Config =============")
    print(mg_config)
    print("")

    # some paths that we will create inside our new dataset folder

    # new dataset that will be generated
    new_dataset_path = os.path.join(new_dataset_folder_path, "demo.hdf5")

    # tmp folder that will contain per-episode hdf5s that were successful (they will be merged later)
    tmp_dataset_folder_path = os.path.join(new_dataset_folder_path, "tmp")
    os.makedirs(tmp_dataset_folder_path, exist_ok=exist_ok)

    # folder containing logs
    json_log_path = os.path.join(new_dataset_folder_path, "logs")
    os.makedirs(json_log_path, exist_ok=exist_ok)

    if mg_config.experiment.generation.keep_failed:
        # new dataset for failed trajectories, and tmp folder for per-episode hdf5s that failed
        new_failed_dataset_path = os.path.join(new_dataset_folder_path, "demo_failed.hdf5")
        tmp_dataset_failed_folder_path = os.path.join(new_dataset_folder_path, "tmp_failed")
        os.makedirs(tmp_dataset_failed_folder_path, exist_ok=exist_ok)

    # get list of source demonstration keys from source hdf5
    all_demos = MG_FileUtils.get_all_demos_from_dataset(
        dataset_path=source_dataset_path,
        filter_key=mg_config.experiment.source.filter_key,
        start=mg_config.experiment.source.start,
        n=mg_config.experiment.source.n,
    )

    # prepare args for creating simulation environment

    # auto-fill camera rendering info if not specified
    if (write_video or render) and (render_image_names is None):
        render_image_names = RobomimicUtils.get_default_env_cameras(env_meta=env_meta)
    if render:
        # on-screen rendering can only support one camera
        assert len(render_image_names) == 1

    # env args: cameras to use come from debug camera video to write, or from observation collection
    camera_names = (mg_config.obs.camera_names if not write_video else render_image_names)

    # env args: don't use image obs when writing debug video
    use_image_obs = ((mg_config.obs.collect_obs and (len(mg_config.obs.camera_names) > 0)) if not write_video else False)
    use_depth_obs = False
    
    # GRIP PHYSICS OVERRIDE precondition: model mutations only persist across resets with
    # hard_reset=False (hard reset rebuilds the model from XML and wipes them).
    if any(os.environ.get(v) for v in ("MG_GRIP_FORCE_SCALE", "MG_GRIP_FRICTION_SCALE",
                                       "MG_GRIP_ACTUATOR_KP", "MG_GRIP_OPEN_CAP")):
        env_meta["env_kwargs"]["hard_reset"] = False

    # simulation environment
    env = RobomimicUtils.create_env(
        env_meta=env_meta,
        env_class=None,
        env_name=mg_config.experiment.task.name,
        robot=mg_config.experiment.task.robot,
        gripper=mg_config.experiment.task.gripper,
        env_meta_update_kwargs=mg_config.experiment.task.env_meta_update_kwargs,
        camera_names=camera_names,
        camera_height=mg_config.obs.camera_height,
        camera_width=mg_config.obs.camera_width,
        render=render,
        render_offscreen=write_video,
        use_image_obs=use_image_obs,
        use_depth_obs=use_depth_obs,
    )

    # GRIP PHYSICS OVERRIDE (Robotiq pads slip on the thin nut handle in sim): scale gripper
    # actuator force (MG_GRIP_FORCE_SCALE) and/or finger geom friction (MG_GRIP_FRICTION_SCALE).
    # NOTE: not recorded in env_args — replay/eval envs must set the same env vars.
    if os.environ.get("MG_GRIP_FORCE_SCALE") or os.environ.get("MG_GRIP_FRICTION_SCALE"):
        _fs = float(os.environ.get("MG_GRIP_FORCE_SCALE", "1.0"))
        _rs = float(os.environ.get("MG_GRIP_FRICTION_SCALE", "1.0"))
        _sim = env.env.sim
        _nf = _ng = 0
        for _i in range(_sim.model.nu):
            if 'gripper' in _sim.model.actuator_id2name(_i):
                _sim.model.actuator_forcerange[_i] *= _fs
                _sim.model.actuator_gainprm[_i, 0] *= _fs
                _nf += 1
        # torsional friction (component 1) resists the nut PIVOTING about the grip axis — the
        # dominant insert-miss mechanism (in-hand yaw drift rotates the ring center off the peg).
        # rolling (component 2) resists tilting about the handle axis. Defaults are tiny (5e-3).
        _ts = float(os.environ.get("MG_GRIP_TORSION_SCALE", "1.0"))
        for _i in range(_sim.model.ngeom):
            _gn = _sim.model.geom_id2name(_i)
            if _gn and 'gripper' in _gn and ('finger' in _gn or 'pad' in _gn or 'tip' in _gn):
                _sim.model.geom_friction[_i, 0] *= _rs
                _sim.model.geom_friction[_i, 1] *= _ts
                _sim.model.geom_friction[_i, 2] *= _ts
                if _ts != 1.0:
                    # torsional/rolling friction only acts with contact condim >= 4/6
                    # (MuJoCo default condim=3 ignores components 1-2 entirely)
                    _sim.model.geom_condim[_i] = 6
                _ng += 1
        print("[GRIP-PHYS] force x{} on {} actuators, friction x{} torsion x{} on {} geoms".format(_fs, _nf, _rs, _ts, _ng))

    # GRIP ACTUATOR KP OVERRIDE (MG_GRIP_ACTUATOR_KP): sets the gripper's own position-actuator
    # kp directly -- separate from the arm's OSC kp (mg_config controller_configs.kp). Robotiq85/
    # 140 ship with kp=20 vs Panda's 1000; neither extreme tracked well in a kp sweep on Panda-arm
    # + Robotiq-gripper verbatim replay (see diagnostics/ kp sweep) -- kp~100 was the sweet spot.
    # NOTE: not recorded in env_args -- replay/eval envs must set the same env var.
    if os.environ.get("MG_GRIP_ACTUATOR_KP"):
        _gkp = float(os.environ.get("MG_GRIP_ACTUATOR_KP"))
        _sim = env.env.sim
        _nk = 0
        for _i in range(_sim.model.nu):
            if 'gripper' in _sim.model.actuator_id2name(_i):
                _sim.model.actuator_gainprm[_i, 0] = _gkp
                _sim.model.actuator_biasprm[_i, 1] = -_gkp
                _nk += 1
        print("[GRIP-KP] set kp={} on {} gripper actuators".format(_gkp, _nk))

    # OPEN-WIDTH CAP (MG_GRIP_OPEN_CAP): a gripper action is a *rate* command, not a width, so a
    # held "open" saturates at each gripper's own native opening -- 125mm on Robotiq140 vs Panda's
    # 79mm. Capping the open end of the travel pins it at Panda's width. Mirrors --open-cap in
    # mimicgen/scripts/replay_panda_actions.py; the two saturation points are measured at runtime
    # so no per-gripper sign convention is assumed.
    if os.environ.get("MG_GRIP_OPEN_CAP"):
        _cap = float(os.environ["MG_GRIP_OPEN_CAP"])
        _gripper = env.base_env.robots[0].gripper["right"]
        _dof = _gripper.dof
        _gripper.current_action = np.zeros(_dof)
        for _ in range(60):
            _gripper.format_action(np.full(_dof, -1.0))
        _v_open = np.array(_gripper.current_action, dtype=np.float64).copy()
        for _ in range(120):
            _gripper.format_action(np.full(_dof, 1.0))
        _v_closed = np.array(_gripper.current_action, dtype=np.float64).copy()
        _gripper.current_action = np.zeros(_dof)
        _travel = _v_closed - _v_open
        _denom = float(_travel.dot(_travel))
        _orig = _gripper.format_action

        def _capped_format_action(action, _o=_orig, _vo=_v_open, _d=_travel, _n=_denom, _c=_cap):
            result = np.asarray(_o(action), dtype=np.float64)
            t = float((result - _vo).dot(_d) / _n)
            return _vo + max(t, _c) * _d

        _gripper.format_action = _capped_format_action
        print("[GRIP-OPEN-CAP] cap={} native_open={} native_closed={}".format(
            _cap, _v_open.tolist(), _v_closed.tolist()))

    print("\n==== Using environment with the following metadata ====")
    print(json.dumps(env.serialize(), indent=4))
    print("")

    # get information necessary to create env interface
    env_interface_name, env_interface_type = MG_FileUtils.get_env_interface_info_from_dataset(
        dataset_path=source_dataset_path,
        demo_keys=all_demos,
    )
    # possibly override from config
    if mg_config.experiment.task.interface is not None:
        env_interface_name = mg_config.experiment.task.interface
    if mg_config.experiment.task.interface_type is not None:
        env_interface_type = mg_config.experiment.task.interface_type

    # create environment interface to use during data generation
    env_interface = make_interface(
        name=env_interface_name,
        interface_type=env_interface_type,
        # NOTE: env_interface takes underlying simulation environment, not robomimic wrapper
        env=env.base_env,
    )
    print("Created environment interface: {}".format(env_interface))
    # Log the active grip_site -> TCP transform: it silently changes every generated action for a
    # non-Panda gripper, and is opt-in via MG_TCP_ALIGN, so a run log must say which frame it used.
    if hasattr(env_interface, "_get_eef_transform"):
        print("[TCP-ALIGN] {} -> {}".format(
            os.environ.get("MG_TCP_ALIGN", "0"), env_interface._get_eef_transform()))

    # make sure we except the same exceptions that we would normally except during policy rollouts
    exceptions_to_except = env.rollout_exceptions

    # get task spec object from config
    task_spec_json_string = mg_config.task.task_spec.dump()
    task_spec = MG_TaskSpec.from_json(json_string=task_spec_json_string)

    # make data generator object
    data_generator = DataGenerator(
        task_spec=task_spec,
        dataset_path=source_dataset_path,
        demo_keys=all_demos,
    )

    print("\n==== Created Data Generator ====")
    print(data_generator)
    print("")

    # HACK (fixed-placement): if MG_FIX_PLACEMENT=1, set nut placement = source demo placements so the
    # generated target-robot TCP trajectory follows the Panda source (instead of randomized augmentation).
    import os as _os
    if _os.environ.get("MG_FIX_PLACEMENT") == "1":
        import h5py as _h5
        _poses = []
        import robosuite.utils.transform_utils as _T
        with _h5.File(data_generator.dataset_path, 'r') as _sf:
            for _dk in data_generator.demo_keys:
                # initial object pose from the prepared source's datagen_info (4x4 matrix)
                _m = _sf['data/' + _dk]['datagen_info/object_poses/square_nut'][0]
                _pos = _m[:3, 3]; _qx = _T.mat2quat(_m[:3, :3])  # xyzw
                _poses.append([float(_pos[0]), float(_pos[1]), float(_pos[2]),
                               float(_qx[3]), float(_qx[0]), float(_qx[1]), float(_qx[2])])  # mujoco wxyz
        data_generator._force_nut_poses = _poses
        data_generator._force_idx = 0
        print("[FIX-PLACEMENT] loaded {} source nut placements".format(len(_poses)))

    # HACK (paired-retry): if MG_PAIRED_MAX_ATTEMPTS is set (requires MG_FIX_PLACEMENT=1), instead of
    # cycling through forced source indices round-robin for @num_trials total attempts, resolve each
    # source demo index in turn: retry the same forced index up to @paired_max_attempts times until it
    # succeeds (or give up on it and move to the next index once the budget is exhausted).
    paired_max_attempts = None
    if _os.environ.get("MG_PAIRED_MAX_ATTEMPTS"):
        assert getattr(data_generator, "_force_nut_poses", None), \
            "MG_PAIRED_MAX_ATTEMPTS requires MG_FIX_PLACEMENT=1"
        paired_max_attempts = int(_os.environ["MG_PAIRED_MAX_ATTEMPTS"])
        print("[PAIRED-RETRY] will retry each of {} source demos up to {} times".format(
            len(data_generator._force_nut_poses), paired_max_attempts))

    # optional: restrict paired-retry to an explicit subset of source demo indices (e.g. to
    # re-attempt just the ones that were unresolved in a prior run), instead of all of them
    paired_indices_override = None
    if _os.environ.get("MG_PAIRED_INDICES"):
        assert paired_max_attempts is not None, "MG_PAIRED_INDICES requires MG_PAIRED_MAX_ATTEMPTS"
        paired_indices_override = [int(x) for x in _os.environ["MG_PAIRED_INDICES"].split(",")]
        print("[PAIRED-RETRY] restricting to explicit indices: {}".format(paired_indices_override))

    # we might write a video to show the data generation attempts. If @video_path_per_trial, each
    # trial gets its own video file (named by attempt number) instead of concatenating every
    # attempt into a single video -- makes it possible to watch/compare individual attempts at
    # their native (non-skipped) frame rate without them running together.
    video_writer = None
    if write_video and not video_path_per_trial:
        video_writer = imageio.get_writer(video_path, fps=20)

    # data generation statistics
    num_success = 0
    num_failures = 0
    num_attempts = 0
    num_problematic = 0
    ep_lengths = [] # episode lengths for successfully generated data
    selected_src_demo_inds_all = [] # selected source demo index in @all_demos for each trial
    selected_src_demo_inds_succ = [] # selected source demo index in @all_demos for each successful trial

    # we will keep generating data until @num_trials successes (if @guarantee_success) else @num_trials attempts
    num_trials = mg_config.experiment.generation.num_trials
    guarantee_success = mg_config.experiment.generation.guarantee
    unresolved_paired_inds = [] # only populated in paired-retry mode

    def attempt_once():
        """
        Run a single data generation attempt (retrying silently on problematic rollout
        exceptions, which don't count towards @num_attempts), do success/failure bookkeeping,
        and return whether the attempt succeeded.
        """
        nonlocal num_success, num_failures, num_attempts, num_problematic, video_writer

        while True:
            # if writing one video file per trial, open a fresh writer for this attempt (named
            # by attempt number) instead of reusing a single writer shared across every attempt.
            # Each retry after a problematic-rollout exception reuses the same attempt number
            # (num_attempts has not been incremented yet), so a retry's video overwrites the
            # discarded attempt's.
            if write_video and video_path_per_trial:
                _video_base, _video_ext = os.path.splitext(video_path)
                _trial_video_path = "{}_trial{:03d}{}".format(_video_base, num_attempts + 1, _video_ext)
                video_writer = imageio.get_writer(_trial_video_path, fps=20)

            # generate trajectory
            try:
                generated_traj = data_generator.generate(
                    env=env,
                    env_interface=env_interface,
                    select_src_per_subtask=mg_config.experiment.generation.select_src_per_subtask,
                    transform_first_robot_pose=mg_config.experiment.generation.transform_first_robot_pose,
                    interpolate_from_last_target_pose=mg_config.experiment.generation.interpolate_from_last_target_pose,
                    render=render,
                    video_writer=video_writer,
                    video_skip=video_skip,
                    camera_names=render_image_names,
                    pause_subtask=pause_subtask,
                )
            except exceptions_to_except as e:
                # problematic trajectory - do not have this count towards our total number of attempts, and re-try
                print("")
                print("*" * 50)
                print("WARNING: got rollout exception {}".format(e))
                print("*" * 50)
                print("")
                num_problematic += 1
                if write_video and video_path_per_trial:
                    video_writer.close()
                continue
            break

        if write_video and video_path_per_trial:
            video_writer.close()

        # remember selection of source demos for each subtask
        selected_src_demo_inds_all.append(generated_traj["src_demo_inds"])

        # check if generated trajectory was successful
        success = bool(generated_traj["success"])

        if success:
            num_success += 1

            # store successful demonstration
            ep_lengths.append(generated_traj["actions"].shape[0])
            MG_FileUtils.write_demo_to_hdf5(
                folder=tmp_dataset_folder_path,
                env=env,
                initial_state=generated_traj["initial_state"],
                states=generated_traj["states"],
                observations=(generated_traj["observations"] if mg_config.obs.collect_obs else None),
                datagen_info=generated_traj["datagen_infos"],
                actions=generated_traj["actions"],
                src_demo_inds=generated_traj["src_demo_inds"],
                src_demo_labels=generated_traj["src_demo_labels"],
            )
            selected_src_demo_inds_succ.append(generated_traj["src_demo_inds"])
        else:
            num_failures += 1

            # check if this failure should be kept
            if mg_config.experiment.generation.keep_failed and \
                ((mg_config.experiment.max_num_failures is None) or (num_failures <= mg_config.experiment.max_num_failures)):

                # save failed trajectory in separate folder
                MG_FileUtils.write_demo_to_hdf5(
                    folder=tmp_dataset_failed_folder_path,
                    env=env,
                    initial_state=generated_traj["initial_state"],
                    states=generated_traj["states"],
                    observations=(generated_traj["observations"] if mg_config.obs.collect_obs else None),
                    datagen_info=generated_traj["datagen_infos"],
                    actions=generated_traj["actions"],
                    src_demo_inds=generated_traj["src_demo_inds"],
                    src_demo_labels=generated_traj["src_demo_labels"],
                )

        num_attempts += 1
        print("")
        print("*" * 50)
        print("trial {} success: {}".format(num_attempts, success))
        print("have {} successes out of {} trials so far".format(num_success, num_attempts))
        print("have {} failures out of {} trials so far".format(num_failures, num_attempts))
        print("*" * 50)

        # regularly log progress to disk every so often
        if (num_attempts % mg_config.experiment.log_every_n_attempts) == 0:

            # get summary stats
            summary_stats = get_important_stats(
                new_dataset_folder_path=new_dataset_folder_path,
                num_success=num_success,
                num_failures=num_failures,
                num_attempts=num_attempts,
                num_problematic=num_problematic,
                start_time=start_time,
                ep_length_stats=None,
            )

            # write stats to disk
            max_digits = len(str(num_trials * 1000)) + 1 # assume we will never have lower than 0.1% data generation SR
            json_file_path = os.path.join(json_log_path, "attempt_{}_succ_{}_rate_{}.json".format(
                str(num_attempts).zfill(max_digits), # pad with leading zeros for ordered list of jsons in directory
                num_success,
                np.round((100. * num_success) / num_attempts, 2),
            ))
            MG_FileUtils.write_json(json_dic=summary_stats, json_path=json_file_path)

        return success

    if paired_max_attempts is not None:
        # paired-retry mode: resolve each forced source demo index in turn -- retry the same
        # index (same object placement + same forced source demo for the whole episode) up to
        # @paired_max_attempts times until it succeeds, then move on to the next index. Bounded
        # by construction (num_paired_demos * paired_max_attempts attempts, worst case), so no
        # risk of an infinite loop even if some indices never succeed.
        paired_indices = paired_indices_override if (paired_indices_override is not None) else \
            list(range(min(num_trials, len(data_generator._force_nut_poses))))
        num_paired_demos = len(paired_indices)
        for idx in paired_indices:
            demo_success = False
            for attempt in range(paired_max_attempts):
                # force this index right before the call, since data_generator.generate()
                # auto-increments _force_idx internally after reading it
                data_generator._force_idx = idx
                if attempt_once():
                    demo_success = True
                    print("[PAIRED-RETRY] source demo {} succeeded on attempt {}/{}".format(
                        idx, attempt + 1, paired_max_attempts))
                    break
            if not demo_success:
                unresolved_paired_inds.append(idx)
                print("[PAIRED-RETRY] WARNING: source demo {} did not succeed within {} attempts".format(
                    idx, paired_max_attempts))
        print("[PAIRED-RETRY] resolved {}/{} source demos ({} unresolved: {})".format(
            num_paired_demos - len(unresolved_paired_inds), num_paired_demos,
            len(unresolved_paired_inds), unresolved_paired_inds))
    else:
        while True:
            attempt_once()
            # termination condition is on enough successes if @guarantee_success or enough attempts otherwise
            check_val = num_success if guarantee_success else num_attempts
            if check_val >= num_trials:
                break

    if write_video and not video_path_per_trial:
        video_writer.close()

    # merge all new created files
    print("\nFinished data generation. Merging per-episode hdf5s together...\n")
    MG_FileUtils.merge_all_hdf5(
        folder=tmp_dataset_folder_path,
        new_hdf5_path=new_dataset_path,
        delete_folder=True,
    )
    if mg_config.experiment.generation.keep_failed:
        MG_FileUtils.merge_all_hdf5(
            folder=tmp_dataset_failed_folder_path,
            new_hdf5_path=new_failed_dataset_path,
            delete_folder=True,
        )

    # get episode length statistics
    ep_length_stats = None
    if len(ep_lengths) > 0:
        ep_lengths = np.array(ep_lengths)
        ep_length_mean = float(np.mean(ep_lengths))
        ep_length_std = float(np.std(ep_lengths))
        ep_length_max = int(np.max(ep_lengths))
        ep_length_3std = int(np.ceil(ep_length_mean + 3. * ep_length_std))
        ep_length_stats = dict(
            ep_length_mean=ep_length_mean,
            ep_length_std=ep_length_std,
            ep_length_max=ep_length_max,
            ep_length_3std=ep_length_3std,
        )

    stats = get_important_stats(
        new_dataset_folder_path=new_dataset_folder_path,
        num_success=num_success,
        num_failures=num_failures,
        num_attempts=num_attempts,
        num_problematic=num_problematic,
        start_time=start_time,
        ep_length_stats=ep_length_stats,
    )
    print("\nStats Summary")
    print(json.dumps(stats, indent=4))

    # maybe render videos
    if mg_config.experiment.render_video:
        if (num_success > 0):
            playback_video_path = os.path.join(new_dataset_folder_path, "playback_{}.mp4".format(new_dataset_folder_name))
            num_render = mg_config.experiment.num_demo_to_render
            print("Rendering successful trajectories...")
            RobomimicUtils.make_dataset_video(
                dataset_path=new_dataset_path,
                video_path=playback_video_path,
                num_render=num_render,
            )
        else:
            print("\n" + "*" * 80)
            print("\nWARNING: skipping dataset video creation since no successes")
            print("\n" + "*" * 80 + "\n")
        if mg_config.experiment.generation.keep_failed:
            if (num_failures > 0):
                playback_video_path = os.path.join(new_dataset_folder_path, "playback_{}_failed.mp4".format(new_dataset_folder_name))
                num_render = mg_config.experiment.num_fail_demo_to_render
                print("Rendering failure trajectories...")
                RobomimicUtils.make_dataset_video(
                    dataset_path=new_failed_dataset_path,
                    video_path=playback_video_path,
                    num_render=num_render,
                )
            else:
                print("\n" + "*" * 80)
                print("\nWARNING: skipping dataset video creation since no failures")
                print("\n" + "*" * 80 + "\n")

    # return some summary info
    final_important_stats = get_important_stats(
        new_dataset_folder_path=new_dataset_folder_path,
        num_success=num_success,
        num_failures=num_failures,
        num_attempts=num_attempts,
        num_problematic=num_problematic,
        start_time=start_time,
        ep_length_stats=ep_length_stats,
    )
    if paired_max_attempts is not None:
        final_important_stats["unresolved_paired_inds"] = unresolved_paired_inds

    # write stats to disk
    json_file_path = os.path.join(new_dataset_folder_path, "important_stats.json")
    MG_FileUtils.write_json(json_dic=final_important_stats, json_path=json_file_path)

    # NOTE: we are not currently saving the choice of source human demonstrations for each trial,
    #       but you can do that if you wish -- the information is stored in @selected_src_demo_inds_all
    #       and @selected_src_demo_inds_succ

    return final_important_stats


def main(args):

    # load config object
    with open(args.config, "r") as f:
        ext_cfg = json.load(f)
        # config generator from robomimic generates this part of config unused by MimicGen
        if "meta" in ext_cfg:
            del ext_cfg["meta"]
    mg_config = config_factory(ext_cfg["name"], config_type=ext_cfg["type"])

    # update config with external json - this will throw errors if
    # the external config has keys not present in the base config
    with mg_config.values_unlocked():
        mg_config.update(ext_cfg)

        # We assume that the external config specifies all subtasks, so
        # delete any subtasks not in the external config.
        source_subtasks = set(mg_config.task.task_spec.keys())
        new_subtasks = set(ext_cfg["task"]["task_spec"].keys())
        for subtask in (source_subtasks - new_subtasks):
            print("deleting subtask {} in original config".format(subtask))
            del mg_config.task.task_spec[subtask]

        # maybe override some settings
        if args.task_name is not None:
            mg_config.experiment.task.name = args.task_name

        if args.source is not None:
            mg_config.experiment.source.dataset_path = args.source

        if args.folder is not None:
            mg_config.experiment.generation.path = args.folder

        if args.num_demos is not None:
            mg_config.experiment.generation.num_trials = args.num_demos

        if args.seed is not None:
            mg_config.experiment.seed = args.seed

        # maybe modify config for debugging purposes
        if args.debug:
            # shrink length of generation to test whether this run is likely to crash
            mg_config.experiment.source.n = 3
            mg_config.experiment.generation.guarantee = False
            mg_config.experiment.generation.num_trials = 2

            # send output to a temporary directory
            mg_config.experiment.generation.path = "/tmp/tmp_mimicgen"

    # catch error during generation and print it
    res_str = "finished run successfully!"
    important_stats = None
    try:
        important_stats = generate_dataset(
            mg_config=mg_config,
            auto_remove_exp=args.auto_remove_exp,
            render=args.render,
            video_path=args.video_path,
            video_skip=args.video_skip,
            video_path_per_trial=args.video_path_per_trial,
            render_image_names=args.render_image_names,
            pause_subtask=args.pause_subtask,
        )
    except Exception as e:
        res_str = "run failed with error:\n{}\n\n{}".format(e, traceback.format_exc())
    print(res_str)
    if important_stats is not None:
        important_stats = json.dumps(important_stats, indent=4)
        print("\nFinal Data Generation Stats")
        print(important_stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="path to MimicGen config json",
    )
    parser.add_argument(
        "--debug",
        action='store_true',
        help="set this flag to run a quick generation run for debugging purposes",
    )
    parser.add_argument(
        "--auto-remove-exp",
        action='store_true',
        help="force delete the experiment folder if it exists"
    )
    parser.add_argument(
        "--render",
        action='store_true',
        help="render each data generation attempt on-screen",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="if provided, render the data generation attempts to the provided video path",
    )
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="skip every nth frame when writing video",
    )
    parser.add_argument(
        "--video_path_per_trial",
        action='store_true',
        help="write one video file per trial (named by attempt number, derived from --video_path) "
             "instead of concatenating every attempt into a single video file",
    )
    parser.add_argument(
        "--render_image_names",
        type=str,
        nargs='+',
        default=None,
        help="(optional) camera name(s) / image observation(s) to use for rendering on-screen or to video. Default is"
             "None, which corresponds to a predefined camera for each env type",
    )
    parser.add_argument(
        "--pause_subtask",
        action='store_true',
        help="pause after every subtask during generation for debugging - only useful with render flag",
    )
    parser.add_argument(
        "--source",
        type=str,
        help="path to source dataset, to override the one in the config",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        help="environment name to use for data generation, to override the one in the config",
        default=None,
    )
    parser.add_argument(
        "--folder",
        type=str,
        help="folder that will be created with new data, to override the one in the config",
        default=None,
    )
    parser.add_argument(
        "--num_demos",
        type=int,
        help="number of demos to generate, or attempt to generate, to override the one in the config",
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="seed, to override the one in the config",
        default=None,
    )

    args = parser.parse_args()
    main(args)
