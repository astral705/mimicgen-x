# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Draw where grip_site, the TCP frame, the pad contact face and the eef body sit on a gripper.

The visual counterpart of mimicgen/scripts/measure_gripper_geometry.py: that script derives
GRIPPER_TCP_OFFSET as numbers, this one shows the same measurement on the gripper's geometry,
so a wrong offset or a misidentified frame is visible instead of merely wrong in a table.

Usage:
    python -m mimicgen.scripts.render_tcp_frames                    # every registered gripper
    python -m mimicgen.scripts.render_tcp_frames YamGripper --figures
    python -m mimicgen.scripts.render_tcp_frames --figures --all --out /some/dir

Writes into outputs/tcp_frames by default:
    <Gripper>_{A-context,B-gripper,C-macro}.png    the marked viewpoints
    <Gripper>_comparison.png                       one standalone figure per gripper (--figures)
    tcp_frames_overview.png                        the headline five, one row each (--figures)
    tcp_frames_overview_all.png                    every gripper rendered (--figures --all)
    points.json                                    the measured geometry, for reuse

--figures needs matplotlib, which is not a mimicgen dependency; without it only the raw
viewpoints and points.json are written. Maths: docs/tcp_alignment_math.md.
"""
import argparse
import collections
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")   # must precede the mujoco import, via robosuite

import imageio.v2 as imageio

import robosuite as suite

import mimicgen  # noqa: F401  (registers the mimicgen gripper variants)
from mimicgen.env_interfaces.transform import GRIPPER_TCP_OFFSET
from mimicgen.render.gripper_markers import measure_points, render_views
from mimicgen.scripts.measure_gripper_geometry import REFERENCE_GRIPPER


DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "outputs", "tcp_frames")

# the subset the overview sheet shows by default: the reference, the two extreme positive
# offsets, a four-bar, and the only negative offset
HEADLINE = ["PandaGripper", "OnRobotRG2Gripper", "WSG50Gripper",
            "CalibratedRobotiq85Gripper", "Robotiq140Gripper"]


def render_gripper(gripper_name, out_dir, arm="Panda", steps=100, width=900, height=900):
    """Render one gripper's three viewpoints. Returns its info dict."""
    env = suite.make(
        env_name="Lift", robots=arm, gripper_types=gripper_name,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        control_freq=20, ignore_done=True,
    )
    try:
        env.reset()
        points, info = measure_points(env, gripper_name, steps=steps)
        for view, image in render_views(env, points, info, width=width, height=height).items():
            imageio.imwrite(os.path.join(out_dir, "{}_{}.png".format(gripper_name, view)), image)
        return info
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grippers", nargs="*", default=list(GRIPPER_TCP_OFFSET),
                        help="gripper class names; default is every entry in GRIPPER_TCP_OFFSET")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--arm", default="Panda",
                        help="carrier arm (does not affect the geometry, which is site-relative)")
    parser.add_argument("--steps", type=int, default=100,
                        help="steps to hold the open action for, to reach saturation")
    parser.add_argument("--size", type=int, default=900, help="render size in pixels, square")
    parser.add_argument("--figures", action="store_true",
                        help="also compose the per-gripper comparison figures and the overview "
                             "contact sheet (needs matplotlib)")
    parser.add_argument("--all", action="store_true",
                        help="additionally write tcp_frames_overview_all.png, with every "
                             "rendered gripper on it, not just the headline five")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    infos, failed = collections.OrderedDict(), []
    for name in dict.fromkeys(args.grippers):
        try:
            infos[name] = render_gripper(name, args.out, arm=args.arm, steps=args.steps,
                                         width=args.size, height=args.size)
        except Exception as exc:            # a gripper that will not build or render
            failed.append((name, "{}: {}".format(type(exc).__name__, exc)))
            print("FAILED  {:<30s} {}".format(name, failed[-1][1]))
            continue
        print("ok      {:<30s} pad_far - delta_G = {:.3f} mm".format(
            name, 1000.0 * (infos[name]["pad_far"]
                            - infos[name]["delta"] * infos[name]["approach_sign"])))

    points_path = os.path.join(args.out, "points.json")
    with open(points_path, "w") as f:
        json.dump(infos, f, indent=1)
    print("\nwrote", points_path)

    if args.figures:
        from mimicgen.render.gripper_figures import comparison_figure, contact_sheet
        reference = infos.get(REFERENCE_GRIPPER)
        for name, info in infos.items():
            print("wrote", comparison_figure(
                info, reference, args.out,
                os.path.join(args.out, "{}_comparison.png".format(name))))
        sheets = [("tcp_frames_overview.png", HEADLINE)]
        if args.all:
            sheets.append(("tcp_frames_overview_all.png", list(infos)))
        for filename, names in sheets:
            rows = collections.OrderedDict((n, infos[n]) for n in names if n in infos)
            if rows:
                print("wrote", contact_sheet(rows, args.out,
                                             os.path.join(args.out, filename)))

    for name, why in failed:
        print("SKIPPED", name, why)


if __name__ == "__main__":
    main()
