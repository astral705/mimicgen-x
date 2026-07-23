"""Create paired cross-embodiment states by kinematic TCP replay."""

import argparse
import json

import h5py
import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config

import mimicgen.envs.robosuite  # Register MimicGen task environments.
from mimicgen.replay.tcp import parse_object_joint_mappings, replay_tcp_trajectory
from mimicgen.utils.robosuite_1_5 import require_robosuite_1_5_2


def make_target_env(env_metadata, robot, gripper):
    kwargs = dict(env_metadata["env_kwargs"])
    kwargs.update(
        robots=[robot],
        gripper_types=[gripper],
        controller_configs=load_composite_controller_config(robot=robot),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    return robosuite.make(env_metadata["env_name"], **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="prepared MimicGen source HDF5")
    parser.add_argument("--output", required=True)
    parser.add_argument("--robot", default="Sawyer")
    parser.add_argument("--gripper", default="RethinkGripper")
    parser.add_argument("--object-joint", action="append", required=True, metavar="OBJECT=JOINT")
    parser.add_argument("--n", type=int)
    args = parser.parse_args()

    require_robosuite_1_5_2()
    object_joint_mappings = parse_object_joint_mappings(args.object_joint)
    with h5py.File(args.source, "r") as source, h5py.File(args.output, "w") as output:
        env_metadata = json.loads(source["data"].attrs["env_args"])
        env = make_target_env(env_metadata, args.robot, args.gripper)
        output_data = output.create_group("data")
        env_metadata["env_kwargs"]["robots"] = [args.robot]
        env_metadata["env_kwargs"]["gripper_types"] = [args.gripper]
        env_metadata["env_kwargs"]["controller_configs"] = load_composite_controller_config(robot=args.robot)
        output_data.attrs["env_args"] = json.dumps(env_metadata)
        output_data.attrs["generation_method"] = "tcp_replay_cross_embodiment"
        output_data.attrs["source_dataset"] = args.source
        total = 0
        demo_keys = sorted(source["data"].keys())[: args.n]
        for demo_key in demo_keys:
            episode = source["data"][demo_key]
            info = episode["datagen_info"]
            env.reset()
            states, ik_converged = replay_tcp_trajectory(
                env,
                info["eef_pose"][:],
                info["gripper_action"][:],
                {name: info["object_poses"][name][:] for name in object_joint_mappings},
                object_joint_mappings,
                args.gripper,
            )
            output_episode = output_data.create_group(demo_key)
            output_episode.create_dataset("states", data=states)
            output_episode.create_dataset("actions", data=episode["actions"][:])
            output_episode.create_dataset("rewards", data=np.zeros(len(states)))
            output_episode.create_dataset("dones", data=np.zeros(len(states), dtype=bool))
            output_episode.attrs["num_samples"] = len(states)
            output_episode.attrs["ik_converged_steps"] = int(ik_converged.sum())
            total += len(states)
        output_data.attrs["total"] = total


if __name__ == "__main__":
    main()
