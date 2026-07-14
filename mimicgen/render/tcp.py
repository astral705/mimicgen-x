"""TCP-to-image projection with fixed output shapes."""

import numpy as np


def camera_intrinsics(sim, camera_name, height, width):
    camera_id = sim.model.camera_name2id(camera_name)
    focal = 0.5 * height / np.tan(np.deg2rad(sim.model.cam_fovy[camera_id]) / 2)
    return np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])


def camera_extrinsics(sim, camera_name):
    camera_id = sim.model.camera_name2id(camera_name)
    pose = np.eye(4)
    pose[:3, :3] = sim.data.cam_xmat[camera_id].reshape(3, 3)
    pose[:3, 3] = sim.data.cam_xpos[camera_id]
    return np.linalg.inv(pose)


def project_tcp(position, world_to_camera, intrinsics, height, width):
    """Project a world point and preserve a numeric result when it is not visible."""
    camera_position = world_to_camera @ np.append(position, 1.0)
    depth = camera_position[2]
    pixel = np.array([np.nan, np.nan, depth], dtype=np.float32)
    in_frame = False
    if depth > 0:
        projected = intrinsics @ camera_position[:3]
        pixel[:2] = projected[:2] / projected[2]
        in_frame = 0 <= pixel[0] < width and 0 <= pixel[1] < height
    return pixel, np.float32(in_frame)
