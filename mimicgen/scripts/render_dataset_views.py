"""Render sampled third-person views from a robomimic HDF5 state dataset."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from mimicgen.render import MultiViewConfig, MultiViewEnv
from mimicgen.render.tcp import camera_extrinsics, camera_intrinsics, project_tcp
from mimicgen.utils.robosuite_1_5 import get_eef_site_name, require_robosuite_1_5_2


def _make_env(dataset, height, width):
    try:
        import robomimic.utils.env_utils as env_utils
        import robomimic.utils.file_utils as file_utils
    except ImportError as exc:
        raise RuntimeError("rendering datasets requires robomimic") from exc
    metadata = file_utils.get_env_metadata_from_dataset(dataset_path=str(dataset))
    return env_utils.create_env_for_data_processing(
        env_meta=metadata,
        camera_names=[],
        camera_height=height,
        camera_width=width,
        reward_shaping=False,
        use_depth_obs=False,
    )


def _camera_metadata(sim, camera_names, height, width):
    return {
        name: {
            "intrinsics": camera_intrinsics(sim, name, height, width).tolist(),
            "extrinsics": camera_extrinsics(sim, name).tolist(),
        }
        for name in camera_names
    }


def _robosuite_env(env):
    """Unwrap robomimic's environment adapter to its robosuite environment."""
    current = env
    while not hasattr(current, "robots"):
        current = current.env
    return current


def render_dataset(input_path, output_path, config, limit=None, require_tcp=False,
                   ignore_model_file=False):
    require_robosuite_1_5_2()
    input_path, output_path = Path(input_path), Path(output_path)
    with h5py.File(input_path, "r") as source, h5py.File(output_path, "w") as destination:
        for key in source:
            source.copy(key, destination)
        for key, value in source.attrs.items():
            destination.attrs[key] = value

        env = _make_env(input_path, config.height, config.width)
        suite_env = _robosuite_env(env)
        episodes = sorted(source["data"].keys())
        if limit is not None:
            episodes = episodes[:limit]
        for episode_index, name in enumerate(tqdm(episodes, desc="rendering views")):
            source_episode = source["data"][name]
            model = source_episode.attrs.get("model_file")
            initial_state = {"states": source_episode["states"][0]}
            if model and not ignore_model_file:
                initial_state["model"] = model
            try:
                env.reset_to(initial_state)
            except Exception as exc:
                if not model or ignore_model_file:
                    raise
                print(f"[render_dataset_views] ignoring incompatible model_file: {exc}")
                env.reset_to({"states": source_episode["states"][0]})
            view_env = MultiViewEnv(env, config)
            if episode_index:
                view_env.resample(config.seed + episode_index)

            output_episode = destination["data"][name]
            obs = output_episode.require_group("obs")
            images = {camera: [] for camera in view_env.camera_names}
            pixels = {camera: [] for camera in view_env.camera_names}
            visible = {camera: [] for camera in view_env.camera_names}
            eef_site = get_eef_site_name(suite_env.robots[0])
            site_id = suite_env.sim.model.site_name2id(eef_site)
            for state in source_episode["states"]:
                view_env.reset_to({"states": state})
                tcp = suite_env.sim.data.site_xpos[site_id].copy()
                for camera in view_env.camera_names:
                    images[camera].append(
                        suite_env.sim.render(
                            width=config.width,
                            height=config.height,
                            camera_name=camera,
                        )
                    )
                    pixel, in_frame = project_tcp(
                        tcp,
                        camera_extrinsics(suite_env.sim, camera),
                        camera_intrinsics(suite_env.sim, camera, config.height, config.width),
                        config.height,
                        config.width,
                    )
                    pixels[camera].append(pixel)
                    visible[camera].append(in_frame)
            for camera in view_env.camera_names:
                obs.create_dataset(f"{camera}_image", data=np.asarray(images[camera]), compression="gzip")
                obs.create_dataset(f"{camera}_tcp_pixel", data=np.asarray(pixels[camera]))
                obs.create_dataset(f"{camera}_tcp_in_frame", data=np.asarray(visible[camera]))
                if require_tcp and not np.all(visible[camera]):
                    raise RuntimeError(f"{name}: TCP is outside {camera} in one or more frames")
            output_episode.attrs["camera_info"] = json.dumps(_camera_metadata(suite_env.sim, view_env.camera_names, config.height, config.width))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--multi-view-preset", choices=("conservative", "wide", "hemisphere"), default="conservative")
    parser.add_argument("--num-third-views", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--n", type=int)
    parser.add_argument("--require-tcp", action="store_true")
    parser.add_argument("--ignore-model-file", action="store_true",
                        help="ignore per-demo frozen model_file XML (useful for old CPGen data)")
    args = parser.parse_args()
    render_dataset(
        args.dataset,
        args.output,
        MultiViewConfig(args.num_third_views, args.multi_view_preset, args.seed, args.width, args.height),
        args.n,
        args.require_tcp,
        args.ignore_model_file,
    )


if __name__ == "__main__":
    main()
