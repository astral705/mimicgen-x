"""Minimal robosuite 1.5.2 wrapper that adds sampled third-person cameras."""

import numpy as np
from scipy.spatial.transform import Rotation

from mimicgen.render.camera_config import MultiViewConfig
from mimicgen.utils.robosuite_1_5 import require_robosuite_1_5_2
from mimicgen.utils.xml_utils import add_camera_to_xml


class MultiViewEnv:
    """Wrap a robosuite environment and replay states with extra camera views."""

    def __init__(self, env, config):
        require_robosuite_1_5_2()
        self.env = env
        self.config = config
        self.added_camera_names = []
        self.sampled_camera_params = {}
        self._base_xml = None
        self._base_state = None
        self._install_cameras(config.seed)

    @property
    def camera_names(self):
        return list(self.added_camera_names)

    def _install_cameras(self, seed):
        sim = self.env.sim
        self._base_xml = sim.model.get_xml()
        self._base_state = sim.get_state().flatten().copy()
        rng = np.random.default_rng(seed)
        azimuth_range, elevation_range, distance_range = self.config.ranges()
        xml = self._base_xml
        self.added_camera_names = []
        self.sampled_camera_params = {}
        for index in range(self.config.num_third_views):
            azimuth = rng.uniform(*azimuth_range)
            elevation = rng.uniform(*elevation_range)
            distance = rng.uniform(*distance_range)
            position, quaternion = self._look_at(azimuth, elevation, distance)
            name = f"{self.config.camera_prefix}_{index}"
            xml = add_camera_to_xml(xml, name, position, quaternion, self.config.fovy)
            self.added_camera_names.append(name)
            self.sampled_camera_params[name] = {
                "azimuth": float(azimuth),
                "elevation": float(elevation),
                "distance": float(distance),
            }
        self.env.reset_from_xml_string(xml)
        self.env.sim.reset()
        self.env.sim.set_state_from_flattened(self._base_state)
        self.env.sim.forward()

    def resample(self, seed):
        """Replace third-person views using the original XML and a new seed."""
        self.env.reset_from_xml_string(self._base_xml)
        self.env.sim.reset()
        self.env.sim.set_state_from_flattened(self._base_state)
        self.env.sim.forward()
        self._install_cameras(seed)

    def _look_at(self, azimuth, elevation, distance):
        azimuth, elevation = np.deg2rad([azimuth, elevation])
        target = np.asarray(self.config.target, dtype=float)
        direction = np.array([
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ])
        position = target + distance * direction
        forward = target - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = np.column_stack((right, -up, forward))
        quat_xyzw = Rotation.from_matrix(rotation).as_quat()
        return position, (quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2])

    def reset_to(self, state):
        if hasattr(self.env, "reset_to"):
            return self.env.reset_to(state)
        if "model" in state:
            self.env.reset_from_xml_string(state["model"])
        self.env.sim.set_state_from_flattened(state["states"])
        self.env.sim.forward()
        return None

    def render(self, *args, **kwargs):
        return self.env.sim.render(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.env, name)
