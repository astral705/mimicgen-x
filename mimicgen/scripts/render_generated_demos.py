"""Render a generated (or source) robomimic HDF5 to per-demo mp4s.

`generate_dataset.py --video_path` records the *live* generation attempts, and
`experiment.render_video` concatenates everything into one file at `video_skip=5`. Neither is
convenient for inspecting a finished dataset demo by demo, which is what you want when checking a
new arm/gripper combination: one file per demo, at full rate, with more than one camera.

This script replays the recorded simulator states (not the actions), so what it shows is exactly
the trajectory stored in the file -- no controller, no physics knobs, no dependence on the
MG_GRIP_* / MG_TCP_ALIGN environment the demo was generated under.

Example:
    MUJOCO_GL=egl python -m mimicgen.scripts.render_generated_demos \
        --dataset outputs/gen_demos/UR5e_parallel_RobotiqHandE/demo.hdf5 \
        --output-dir outputs/gen_demos/UR5e_parallel_RobotiqHandE/videos \
        --label "UR5e + RobotiqHandEGripper"
"""
import argparse
import json
import os

import h5py
import imageio
import numpy as np

import mimicgen  # noqa: F401  (registers the extra grippers referenced by the demo's model xml)


def _make_env(dataset_path, cameras, height, width):
    """Build the recorded env straight from robosuite.

    Deliberately not robomimic's `create_env_from_metadata`: with `render_offscreen=True` that
    path imports `egl_probe` to pick a GPU, which is an optional build-from-source dependency
    that is not needed here. Playback only replays states, so the plain robosuite env is enough.
    """
    import robosuite

    with h5py.File(dataset_path, "r") as f:
        env_meta = json.loads(f["data"].attrs["env_args"])
    kwargs = dict(env_meta["env_kwargs"])
    kwargs.update(
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        use_object_obs=True,
        ignore_done=True,
        camera_names=list(cameras),
        camera_heights=height,
        camera_widths=width,
    )
    kwargs.pop("camera_depths", None)
    return robosuite.make(env_meta["env_name"], **kwargs), env_meta


def _reset_to(env, state, model_xml=None, ignore_model_file=False):
    """Load a flattened MuJoCo state (and optionally a fresh model xml) into @env."""
    if model_xml is not None and not ignore_model_file:
        env.reset()
        xml = model_xml.decode() if isinstance(model_xml, bytes) else model_xml
        try:
            env.reset_from_xml_string(xml)
            env.sim.reset()
        except Exception as exc:
            # CPGen / old robosuite files commonly contain a frozen XML with asset paths
            # that no longer exist (for example mounts/ -> bases/ in robosuite 1.5).
            # The state vector is still valid, and the environment constructed from env_args
            # has the same task model, so fall back to that model instead of aborting the
            # complete render.
            print("[render] ignoring incompatible model_file: {}".format(exc))
            env.reset()
    env.sim.set_state_from_flattened(np.asarray(state))
    env.sim.forward()


def _render(env, camera, height, width):
    # MuJoCo's offscreen buffer is bottom-up
    return env.sim.render(height=height, width=width, camera_name=camera)[::-1]


def _annotate(frame, lines):
    """Burn @lines into the top-left of @frame. Falls back to a no-op without cv2."""
    try:
        import cv2
    except ImportError:
        return frame
    frame = np.ascontiguousarray(frame)
    for i, text in enumerate(lines):
        y = 18 + 18 * i
        # black outline first so the text stays legible over both the table and the dark robot
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def render_dataset(dataset_path, output_dir, cameras, height, width, n=None, fps=20,
                   skip=1, label=None, overview=True, ignore_model_file=False):
    os.makedirs(output_dir, exist_ok=True)
    env, env_meta = _make_env(dataset_path, cameras, height, width)
    robot = env_meta["env_kwargs"]["robots"][0]
    gripper = env_meta["env_kwargs"].get("gripper_types", ["<default>"])[0]
    label = label or "{} + {}".format(robot, gripper)

    f = h5py.File(dataset_path, "r")
    demo_keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
    if n is not None:
        demo_keys = demo_keys[:n]

    overview_writer = None
    if overview:
        overview_writer = imageio.get_writer(
            os.path.join(output_dir, "overview.mp4"), fps=fps, macro_block_size=1)

    manifest = []
    for demo_key in demo_keys:
        grp = f["data/{}".format(demo_key)]
        states = grp["states"][()]
        model_xml = grp.attrs["model_file"]
        out_path = os.path.join(output_dir, "{}.mp4".format(demo_key))
        writer = imageio.get_writer(out_path, fps=fps, macro_block_size=1)

        _reset_to(env, states[0], model_xml=model_xml, ignore_model_file=ignore_model_file)
        for t in range(0, len(states), skip):
            _reset_to(env, states[t])
            tiles = [_render(env, c, height, width) for c in cameras]
            frame = _annotate(np.concatenate(tiles, axis=1),
                              [label, "{}  t={}/{}".format(demo_key, t, len(states) - 1)])
            writer.append_data(frame)
            if overview_writer is not None:
                overview_writer.append_data(frame)
        writer.close()
        manifest.append(dict(demo=demo_key, length=int(len(states)), video=os.path.basename(out_path)))
        print("[RENDER] {} -> {} ({} states)".format(demo_key, out_path, len(states)))

    if overview_writer is not None:
        overview_writer.close()
    f.close()

    meta = dict(dataset=os.path.abspath(dataset_path), robot=robot, gripper=gripper,
                cameras=list(cameras), height=height, width=width, fps=fps, skip=skip,
                demos=manifest)
    with open(os.path.join(output_dir, "manifest.json"), "w") as mf:
        json.dump(meta, mf, indent=2)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="path to a robomimic hdf5 with states")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cameras", nargs="+", default=["agentview", "robot0_eye_in_hand"])
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--n", type=int, default=None, help="render only the first N demos")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--skip", type=int, default=1, help="render every Nth state")
    p.add_argument("--label", default=None)
    p.add_argument("--no-overview", action="store_true", help="skip the concatenated overview.mp4")
    p.add_argument("--ignore-model-file", action="store_true",
                   help="ignore per-demo frozen model_file XML (useful for old CPGen data)")
    a = p.parse_args()
    render_dataset(a.dataset, a.output_dir, a.cameras, a.height, a.width, n=a.n, fps=a.fps,
                   skip=a.skip, label=a.label, overview=not a.no_overview,
                   ignore_model_file=a.ignore_model_file)


if __name__ == "__main__":
    main()
