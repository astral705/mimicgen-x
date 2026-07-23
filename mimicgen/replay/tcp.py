"""Continuity-preserving TCP replay for robosuite 1.5.2."""

import numpy as np
import mujoco
import robosuite.utils.transform_utils as transforms


GRIPPER_QPOS = {
    "PandaGripper": (
        np.array([0.020833, -0.020833]),
        np.array([0.011, -0.011]),
    ),
    "RethinkGripper": (
        np.array([0.020833, -0.020833]),
        np.array([-0.0047, 0.0045]),
    ),
}


def parse_object_joint_mappings(values):
    """Parse repeated ``object_name=free_joint_name`` CLI values."""
    mappings = {}
    for value in values:
        key, separator, joint = value.partition("=")
        if not separator or not key or not joint:
            raise ValueError(f"invalid object joint mapping {value!r}; use object_name=joint_name")
        mappings[key] = joint
    return mappings


def _joint_qpos_addresses(model, joint_names):
    return np.array([model.jnt_qposadr[model.joint_name2id(name)] for name in joint_names])


def _set_free_joint_pose(sim, joint_name, pose):
    joint_id = sim.model.joint_name2id(joint_name)
    if sim.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"{joint_name!r} must be a free joint")
    address = sim.model.jnt_qposadr[joint_id]
    quaternion = transforms.mat2quat(pose[:3, :3])
    sim.data.qpos[address : address + 3] = pose[:3, 3]
    sim.data.qpos[address + 3 : address + 7] = quaternion[[3, 0, 1, 2]]


def _pose_error(sim, site_id, target_pose):
    position_error = target_pose[:3, 3] - sim.data.site_xpos[site_id]
    current_quaternion = transforms.mat2quat(sim.data.site_xmat[site_id].reshape(3, 3))
    target_quaternion = transforms.mat2quat(target_pose[:3, :3])
    quaternion_error = transforms.quat_multiply(target_quaternion, transforms.quat_inverse(current_quaternion))
    if quaternion_error[3] < 0:
        quaternion_error = -quaternion_error
    return position_error, transforms.quat2axisangle(quaternion_error)


def solve_ik(sim, site_id, qpos_addresses, dof_addresses, target_pose, max_iterations=100, position_tolerance=1e-3, rotation_tolerance=2e-2):
    """Solve a 6D TCP target with damped least squares from the current joints."""
    initial_qpos = sim.data.qpos[qpos_addresses].copy()
    best_qpos = initial_qpos.copy()
    best_cost = np.inf
    for _ in range(max_iterations):
        sim.forward()
        position_error, rotation_error = _pose_error(sim, site_id, target_pose)
        cost = np.linalg.norm(position_error) + 0.5 * np.linalg.norm(rotation_error)
        if cost < best_cost:
            best_cost = cost
            best_qpos = sim.data.qpos[qpos_addresses].copy()
        if np.linalg.norm(position_error) < position_tolerance and np.linalg.norm(rotation_error) < rotation_tolerance:
            return best_qpos, True

        jacobian_position = np.zeros((3, sim.model.nv))
        jacobian_rotation = np.zeros((3, sim.model.nv))
        mujoco.mj_jacSite(sim.model._model, sim.data._data, jacobian_position, jacobian_rotation, site_id)
        jacobian = np.vstack((jacobian_position[:, dof_addresses], 0.5 * jacobian_rotation[:, dof_addresses]))
        error = np.concatenate((position_error, 0.5 * rotation_error))
        delta = np.linalg.solve(jacobian.T @ jacobian + 1e-3 * np.eye(len(qpos_addresses)), jacobian.T @ error)
        sim.data.qpos[qpos_addresses] += np.clip(delta, -0.35, 0.35)
    sim.data.qpos[qpos_addresses] = best_qpos
    sim.forward()
    return best_qpos, False


def replay_tcp_trajectory(env, eef_poses, gripper_actions, object_poses, object_joint_mappings, gripper_name):
    """Replay source TCP and object poses into a target robot without stepping physics."""
    robot = env.robots[0]
    sim = env.sim
    arm_qpos_addresses = _joint_qpos_addresses(sim.model, robot.robot_joints)
    arm_dof_addresses = np.array(
        [sim.model.jnt_dofadr[sim.model.joint_name2id(name)] for name in robot.robot_joints]
    )
    gripper = robot.gripper["right"] if isinstance(robot.gripper, dict) else robot.gripper
    gripper_qpos_addresses = _joint_qpos_addresses(sim.model, gripper.joints)
    try:
        open_qpos, closed_qpos = GRIPPER_QPOS[gripper_name]
    except KeyError as exc:
        raise ValueError(f"unsupported gripper {gripper_name!r}; add an explicit qpos mapping") from exc
    if len(gripper_qpos_addresses) != len(open_qpos):
        raise ValueError(f"{gripper_name!r} qpos mapping does not match target gripper joints")

    controller = robot.composite_controller.part_controllers["right"]
    site_id = sim.model.site_name2id(controller.ref_name)
    states, converged = [], []
    for index, target_pose in enumerate(eef_poses):
        for object_name, joint_name in object_joint_mappings.items():
            _set_free_joint_pose(sim, joint_name, object_poses[object_name][index])
        _, step_converged = solve_ik(
            sim,
            site_id,
            arm_qpos_addresses,
            arm_dof_addresses,
            target_pose,
            max_iterations=300 if index == 0 else 100,
        )
        close_fraction = (float(np.asarray(gripper_actions[index]).reshape(-1)[0]) + 1.0) / 2.0
        sim.data.qpos[gripper_qpos_addresses] = open_qpos * (1.0 - close_fraction) + closed_qpos * close_fraction
        sim.data.qvel[:] = 0.0
        sim.forward()
        states.append(sim.get_state().flatten())
        converged.append(step_converged)
    return np.asarray(states), np.asarray(converged, dtype=bool)
