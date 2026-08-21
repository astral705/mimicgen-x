# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Render the four "end effector" points onto a gripper's own geometry.

Four different things in a robosuite scene get called "the end effector", and confusing them is
easy because three of them are millimetres apart while the fourth is 10-21cm away:

    grip_site   the MuJoCo site the OSC controller drives. Also exactly what
                render_dataset_views.py stores in datasets as <camera>_tcp_pixel -- with no
                offset applied.
    tcp         grip_site shifted along its own +z by GRIPPER_TCP_OFFSET[gripper]. The frame
                MimicGen's datagen reasons in when MG_TCP_ALIGN=1. See
                mimicgen/env_interfaces/transform.py and docs/tcp_alignment_math.md.
    pad_face    the open-state fingerpad contact face, put back on the tool axis. The offsets
                exist precisely to make THIS point agree across grippers.
    eef_body    robot.robot_model.eef_name -- the wrist flange the gripper bolts onto.

The scalar geometry all comes from mimicgen/scripts/measure_gripper_geometry.py, so what is
drawn here is the same measurement the offset table was derived from, not a second opinion.

Markers are injected as mjv scene geoms rather than XML sites, so nothing about the model
changes and no env rebuild is needed. They are translucent and drawn biggest-first, so a
coincident pair (Panda's grip_site and TCP, or HandE's pad face and fingertip) reads as a
coloured shell around a differently coloured core instead of hiding one another.

Rendering needs a GL backend: set MUJOCO_GL=egl (or osmesa) before importing mujoco.
"""
import numpy as np

import mujoco

from mimicgen.env_interfaces.transform import GRIPPER_TCP_OFFSET
from mimicgen.scripts.measure_gripper_geometry import (
    approach_sign,
    measure_state,
    saturate_gripper,
)
from mimicgen.utils.robosuite_1_5 import get_eef_site_name


# marker key -> (rgba, radius scale). The scales are deliberately unequal so that coincident
# markers stay individually readable; see the module docstring.
MARKERS = (
    ("eef_body", (0.15, 0.35, 1.00, 0.50), 1.00),
    ("grip_site", (0.95, 0.10, 0.10, 0.50), 1.00),
    ("pad_face", (1.00, 0.60, 0.05, 0.50), 0.80),
    ("tcp", (0.10, 0.90, 0.20, 0.50), 0.62),
)

# view key -> (elevation, distance mode, marker radius, draw the robot see-through). Distances
# are resolved per gripper in @render_views, since a Robotiq140 is twice the size of a HandE.
VIEW_NAMES = ("A-context", "B-gripper", "C-macro")

MACRO_FIELD = 0.065     # metres across the C view: the mm-scale offsets are only legible here


def _add_sphere(scene, pos, rgba, radius):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0]), np.asarray(pos, dtype=np.float64),
        np.eye(3).flatten(), np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_rod(scene, start, end, rgba, radius):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64))
    scene.ngeom += 1


def _camera_position(azimuth, elevation, distance, lookat):
    az, el = np.radians(azimuth), np.radians(elevation)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.asarray(lookat) - distance * forward


def measure_points(env, gripper_name, steps=100):
    """Drive @env's gripper fully open and locate the four points in world coordinates.

    Open is the state GRIPPER_TCP_OFFSET is defined in (the gripper is always open while
    approaching, which makes the offset task-independent), so this is also the only state in
    which the drawn pad face matches the table.

    Returns:
        points (dict): marker key -> world position (3,)
        info (dict): the scalar geometry and framing hints, JSON-serialisable
    """
    robot = env.robots[0]
    gripper = robot.gripper["right"]
    sim = env.sim
    site_name = get_eef_site_name(robot)
    site_id = sim.model.site_name2id(site_name)
    body_name = robot.robot_model.eef_name["right"]
    body_id = sim.model.body_name2id(body_name)

    saturate_gripper(env, -1.0, steps)

    # Lift's cube spawns right between the jaws and would sit on top of every marker.
    for joint in sim.model.joint_names:
        if "cube" in joint:
            sim.data.set_joint_qpos(joint, np.array([5.0, 5.0, 5.0, 1.0, 0.0, 0.0, 0.0]))
    sim.forward()

    site_pos = sim.data.site_xpos[site_id].copy()
    frame = sim.data.site_xmat[site_id].reshape(3, 3).copy()
    z_hat = frame[:, 2].copy()
    body_pos = sim.data.body_xpos[body_id].copy()
    sign = approach_sign(env, robot)
    state = measure_state(env, site_pos, frame, gripper, sign)

    # bounding sphere of the gripper's own geoms, so the framing adapts to its size
    own = np.asarray([sim.data.geom_xpos[i] for i in range(sim.model.ngeom)
                      if (sim.model.geom_id2name(i) or "").startswith("gripper0_")])
    delta = GRIPPER_TCP_OFFSET[gripper_name]

    points = dict(
        grip_site=site_pos,
        tcp=site_pos + delta * z_hat,
        eef_body=body_pos,
        pad_face=site_pos + sign * state["pad_far"] * z_hat,
    )
    info = dict(
        gripper=gripper_name, site_name=site_name, eef_body=body_name,
        delta=delta, approach_sign=sign,
        pad_far=state["pad_far"], finger_far=state["finger_far"],
        jaw_width=state["jaw_width"], closing_axis=state["closing_axis"],
        site_to_eef=float(np.linalg.norm(site_pos - body_pos)),
        z_hat=z_hat.tolist(), closing_dir=frame[:, "xyz".index(state["closing_axis"])].tolist(),
        gripper_center=(0.5 * (own.max(0) + own.min(0))).tolist(),
        gripper_radius=float(0.5 * np.linalg.norm(own.max(0) - own.min(0))),
        **{"{}_pos".format(k): points[k].tolist() for k, _, _ in MARKERS},
    )
    return points, info


def _hide_background(model, robot):
    """Blank the mount and the first arm links, which otherwise fill every close-up.

    Alpha 0 makes mjv skip a geom entirely. Returns the saved rgba table for the caller to
    restore -- this mutates the live model.
    """
    saved = model.geom_rgba.copy()
    root = robot.robot_model.root_body
    prefix = root.rsplit("_", 1)[0] if "_" in root else root      # "robot0_base" -> "robot0"
    hidden = {root} | {"{}_link{}".format(prefix, i) for i in range(3)}
    for geom in range(model.ngeom):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom]) or ""
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if body in hidden or "mount" in body or name.startswith("fixed_mount"):
            model.geom_rgba[geom, 3] = 0.0
    return saved


def _scene_option(transparent):
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0        # hide robosuite's own grip_site glyph, which we replace
    option.geomgroup[0] = 0        # hide collision geoms; robosuite puts visuals in group 1
    option.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = False
    option.flags[mujoco.mjtVisFlag.mjVIS_LIGHT] = False
    option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = transparent
    return option


def _views(env, info):
    """The three (name, azimuth, elevation, distance, lookat, marker radius, see-through) views.

    Framing is derived from the measured geometry rather than hardcoded, so a 49mm-jaw HandE and
    a 125mm-jaw Robotiq140 both fill their frame.
    """
    site = np.asarray(info["grip_site_pos"])
    eef = np.asarray(info["eef_body_pos"])
    z_hat = np.asarray(info["z_hat"])
    sign = info["approach_sign"]
    center = np.asarray(info["gripper_center"])
    radius = info["gripper_radius"]

    # Looking along the closing axis puts a finger in front of the markers, so shoot from the
    # side the jaw gap faces; of the two such azimuths take the one pointing away from the
    # robot base, to keep the pedestal out of frame.
    closing = np.asarray(info["closing_dir"])
    base_az = np.degrees(np.arctan2(closing[1], closing[0]))
    base = env.sim.data.body_xpos[env.sim.model.body_name2id(env.robots[0].robot_model.root_body)]
    midpoint = 0.5 * (site + eef)
    azimuth = max((base_az + 90.0, base_az - 90.0),
                  key=lambda a: np.linalg.norm(_camera_position(a, -12.0, 0.30, midpoint) - base))

    d_gripper = max(0.27, 3.2 * radius)
    d_context = max(1.5 * d_gripper, 1.2 * np.linalg.norm(site - eef) + 2.6 * radius)
    # centre the macro shot between the TCP and the pad face -- the pair it exists to separate
    macro_look = site + sign * z_hat * 0.5 * (info["delta"] * sign + info["pad_far"])
    return (
        ("A-context", azimuth, -22.0, d_context, midpoint, 0.0176 * d_context, True),
        ("B-gripper", azimuth, -18.0, d_gripper,
         0.35 * center + 0.65 * (site + sign * z_hat * 0.004), 0.019 * d_gripper, False),
        ("C-macro", azimuth + 35.0, -30.0, MACRO_FIELD, macro_look, 0.0022, False),
    )


def render_views(env, points, info, width=900, height=900):
    """Render the three marked viewpoints. Returns {view name: HxWx3 uint8 image}."""
    model, data = env.sim.model._model, env.sim.data._data
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)

    site = np.asarray(info["grip_site_pos"])
    axis = info["approach_sign"] * np.asarray(info["z_hat"])
    saved_rgba = _hide_background(model, env.robots[0])
    renderer = mujoco.Renderer(model, height=height, width=width)
    images = {}
    try:
        for name, azimuth, elevation, distance, lookat, radius, transparent in _views(env, info):
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = lookat
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            renderer.update_scene(data, camera=camera, scene_option=_scene_option(transparent))
            scene = renderer.scene
            _add_rod(scene, site - 0.13 * axis, site + 0.05 * axis,     # the site's own +z
                     (1.0, 1.0, 1.0, 0.40), max(0.0004, 0.004 * distance))
            for key, rgba, scale in MARKERS:                            # biggest first
                _add_sphere(scene, points[key], rgba, radius * scale)
            images[name] = renderer.render()
    finally:
        renderer.close()
        model.geom_rgba[:] = saved_rgba
    return images
