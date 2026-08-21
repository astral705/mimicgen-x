# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].
"""Compose the marked viewpoints from gripper_markers.py into readable figures.

Two figures, sharing one legend, one numeric panel and one image row:

    comparison_figure()  one gripper, standalone: the three viewpoints, the legend, the
                         numbers, and a to-scale ruler along the tool axis that shows the
                         invariant the offset table enforces --

                             pad_far - delta_G == PandaGripper's pad_far (4.40mm)

                         drawn against a faint PandaGripper reference row, so what is being
                         aligned to what is visible rather than asserted.
    contact_sheet()      many grippers, one row each, for comparing the spread across
                         embodiments at a glance.

Needs matplotlib, which is not a mimicgen dependency -- import this module only when actually
drawing figures. Derivation of the maths these figures illustrate: docs/tcp_alignment_math.md.
"""
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle      # noqa: E402
import imageio.v2 as imageio                                           # noqa: E402

from mimicgen.render.gripper_markers import MARKERS, VIEW_NAMES
from mimicgen.scripts.measure_gripper_geometry import REFERENCE_GRIPPER


# one source of truth for the palette: the same rgba the mjv markers are drawn with
COLOR = {key: "#{:02x}{:02x}{:02x}".format(*(int(255 * c) for c in rgba[:3]))
         for key, rgba, _ in MARKERS}
COLOR["finger_tip"] = "#555555"

# how each tool-axis mark is labelled on the ruler
MARK_LABEL = {"grip_site": "grip_site", "tcp": "TCP", "pad_face": "pad face",
              "finger_tip": "finger tip"}
GREEN = "#1f8a33"        # the aligned span, on both the gripper's row and the reference row

VIEW_CAPTIONS = ("wide: wrist + gripper, robot drawn see-through",
                 "the gripper, side-on to the closing axis",
                 "macro, ~65 mm field: the mm-scale offsets")

LEGEND = (
    ("grip_site", "grip_site",
     "sim.data.site_xpos[ get_eef_site_name(robot) ]  --  the site OSC drives.",
     "Also exactly what render_dataset_views.py stores as <cam>_tcp_pixel (NO offset)."),
    ("tcp", "TCP frame",
     "env_interfaces/transform.py:  site_xpos + site_xmat[:,2] * GRIPPER_TCP_OFFSET[g].",
     "The frame MimicGen datagen reasons in when MG_TCP_ALIGN=1."),
    ("eef_body", "eef body",
     "sim.data.body_xpos[ robot.robot_model.eef_name['right'] ]  ('robot0_right_hand').",
     "The arm's mount / wrist flange -- the OTHER thing called 'the eef'."),
    ("pad_face", "pad face",
     "open-state fingerpad contact face (pad_far), put back on the tool axis.",
     "GRIPPER_TCP_OFFSET is defined precisely to make THIS point agree across grippers."),
)

HEADER = ("Panda arm, Lift env, gripper held fully OPEN (gripper action -1 for 100 steps) -- "
          "the state GRIPPER_TCP_OFFSET is defined in.\nMarkers are translucent spheres "
          "(alpha 0.5) injected as mjv scene geoms; the thin white rod is the grip_site's own "
          "+z, the axis the offset is applied along.\nMarker radii differ (grip_site > pad "
          "face > TCP) so coincident markers still read as rings.")


def signed_mm(info):
    """The four tool-axis coordinates in mm, +ve toward the fingertips, grip_site at 0."""
    return dict(
        grip_site=0.0,
        tcp=1000.0 * info["delta"] * info["approach_sign"],
        pad_face=1000.0 * info["pad_far"],
        finger_tip=1000.0 * info["finger_far"],
    )


def _delta_note(info):
    if info["delta"] == 0.0:
        return ("delta_G = 0: {} is the reference embodiment, so the TCP and grip_site "
                "coincide exactly.".format(REFERENCE_GRIPPER))
    if info["delta"] < 0:
        return ("delta_G < 0: the TCP sits BEHIND grip_site (toward the palm) -- this "
                "gripper's pads already reach less far past the site than Panda's do.")
    return ("delta_G > 0: the TCP sits AHEAD of grip_site (toward the tips), pushing the "
            "frame out to where Panda's pad face would be.")


def _numeric_lines(info):
    at = signed_mm(info)
    xyz = lambda key: "({:+.4f}, {:+.4f}, {:+.4f})".format(*info[key])
    return [
        "grip_site  {}".format(info["site_name"]),
        "eef body   {}".format(info["eef_body"]),
        "closing axis = site '{}'   approach = site +z (sign {:+.0f})".format(
            info["closing_axis"], info["approach_sign"]),
        "",
        "ALONG THE TOOL AXIS, from grip_site, +ve = toward tips",
        "   red     grip_site      0.00 mm",
        "   green   TCP        {:+7.2f} mm   <-- delta_G".format(at["tcp"]),
        "   orange  pad face   {:+7.2f} mm   <-- pad_far".format(at["pad_face"]),
        "           finger tip {:+7.2f} mm".format(at["finger_tip"]),
        "   blue    eef body   {:+7.2f} mm".format(-1000.0 * info["site_to_eef"]),
        "",
        "|grip_site - eef body| = {:6.1f} mm".format(1000.0 * info["site_to_eef"]),
        "open jaw width         = {:6.1f} mm".format(1000.0 * info["jaw_width"]),
        "",
        "WORLD POSITIONS (m)",
        "   grip_site  {}".format(xyz("grip_site_pos")),
        "   TCP        {}".format(xyz("tcp_pos")),
        "   eef body   {}".format(xyz("eef_body_pos")),
        "   pad face   {}".format(xyz("pad_face_pos")),
        "   site +z    ({:+.4f}, {:+.4f}, {:+.4f})".format(*info["z_hat"]),
    ]


def _draw_legend(ax, columns=2, y_top=0.72, row_gap=0.40, size=1.0):
    """The four-marker legend, laid out in @columns columns."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for i, (key, label, line1, line2) in enumerate(LEGEND):
        x = 0.004 + (1.0 / columns) * (i % columns)
        y = y_top - row_gap * (i // columns)
        ax.add_patch(Circle((x + 0.006, y - 0.10 * size), 0.010, color=COLOR[key], alpha=0.85,
                            transform=ax.transAxes))
        ax.text(x + 0.019, y, label, fontsize=12.5 * size, weight="bold", va="top",
                family="monospace", color=COLOR[key])
        ax.text(x + 0.080, y - 0.015, line1 + "\n" + line2, fontsize=9.8 * size, va="top",
                color="#333333", family="monospace", linespacing=1.35)


def _draw_images(fig, gs, row, directory, gripper, captions, row_label=False):
    for col, (view, caption) in enumerate(zip(VIEW_NAMES, captions)):
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(imageio.imread(os.path.join(directory, "{}_{}.png".format(gripper, view))))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#bbbbbb")
        if caption:
            ax.set_title(caption, fontsize=12.5, weight="bold", pad=6)
        if col == 0 and row_label:
            ax.set_ylabel(gripper, fontsize=15, weight="bold", labelpad=8)


def _cluster(marks, tolerance):
    """Group marks that fall within @tolerance of each other, so coincident ones share a label.

    Needed for real grippers: PandaGripper's grip_site and TCP coincide (delta_G = 0), and
    RobotiqHandE's pads run flush to its fingertips (pad_far == finger_far).
    """
    groups = []
    for mark in sorted(marks, key=lambda m: m[0]):
        if groups and abs(mark[0] - groups[-1][-1][0]) <= tolerance:
            groups[-1].append(mark)
        else:
            groups.append([mark])
    return groups


def _draw_axis_row(ax, y, info, label, x_line, x_label, label_dir, bracket_dir, faint=False):
    """One horizontal tool-axis row: the line, the marks, and the aligned-span bracket."""
    alpha = 0.35 if faint else 1.0
    at = signed_mm(info)
    marks = [(at[k], COLOR[k], MARK_LABEL[k]) for k in
             ("grip_site", "tcp", "pad_face", "finger_tip")]
    span_lo, span_hi = at["tcp"], at["pad_face"]

    ax.plot(x_line, [y, y], color="#999999" if faint else "#333333", lw=1.8 if faint else 2.6,
            alpha=alpha, zorder=2, solid_capstyle="butt")
    ax.text(x_label, y, label, ha="right", va="center", fontsize=10.0, weight="bold",
            family="monospace", color="#222222", alpha=alpha, linespacing=1.3)

    # the aligned span, shaded on both rows so the equal lengths are directly comparable
    ax.add_patch(Rectangle((span_lo, y - 0.055), span_hi - span_lo, 0.11, facecolor=COLOR["tcp"],
                           alpha=0.22 if faint else 0.32, edgecolor="none", zorder=1))
    y_bracket = y + bracket_dir * 0.20
    ax.plot([span_lo, span_hi], [y_bracket] * 2, color=GREEN, lw=1.3, alpha=alpha, zorder=3)
    for x in (span_lo, span_hi):
        ax.plot([x, x], [y_bracket - 0.045, y_bracket + 0.045], color=GREEN, lw=1.3,
                alpha=alpha, zorder=3)
    text = ("pad_far = {:.2f} mm at delta_G = 0" if faint else
            "pad_far - delta_G = {:.2f} mm").format(span_hi - span_lo)
    ax.text(0.5 * (span_lo + span_hi), y_bracket + bracket_dir * 0.06, text, ha="center",
            va="bottom" if bracket_dir > 0 else "top", fontsize=9.5 if faint else 10.5,
            color=GREEN, weight="normal" if faint else "bold", family="monospace", alpha=alpha,
            zorder=8, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

    reach = max(1.0, max(m[0] for m in marks) - min(m[0] for m in marks))
    for rank, group in enumerate(_cluster(marks, 0.012 * reach)):
        x = float(np.mean([m[0] for m in group]))
        dy = label_dir * (0.155 + 0.165 * (rank % 3))
        ax.plot([x, x], [y, y + dy - label_dir * 0.04], color=group[0][1], lw=1.0,
                alpha=0.8 * alpha, zorder=3)
        for k, (_, color, _) in enumerate(group):          # biggest first -> concentric rings
            ax.plot([x], [y], marker="o", ms=(8.0 if faint else 11.0) - 3.4 * k, color=color,
                    alpha=alpha, markeredgecolor="white", markeredgewidth=1.0 if k == 0 else 0.0,
                    zorder=5 + k)
        name = " + ".join(m[2] for m in group)
        if len(group) > 1 and not faint:
            name += "  (coincident)"
        ax.text(x, y + dy, "{}\n{:+.2f} mm".format(name, x), ha="center",
                va="bottom" if label_dir > 0 else "top", fontsize=8.4 if faint else 9.2,
                family="monospace", color="#888888" if faint else
                (group[0][1] if len(group) == 1 else "#333333"),
                alpha=alpha, linespacing=1.25, weight="normal" if faint else "bold", zorder=8,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.8))


def _draw_tool_axis(ax, info, reference):
    """The to-scale mm ruler: this gripper's row over a faint PandaGripper reference row."""
    at, ref_at = signed_mm(info), signed_mm(reference) if reference else {}
    values = list(at.values()) + list(ref_at.values())
    lo, hi = min(values + [0.0]), max(values + [0.0])
    reach = max(hi - lo, 6.0)
    # the left third is reserved for the row names and the off-scale eef arrow
    x0, x1 = lo - 0.72 * reach, hi + 0.24 * reach
    x_line = (lo - 0.30 * reach, x1 - 0.015 * reach)
    x_label = lo - 0.335 * reach

    ax.set_xlim(x0, x1)
    ax.set_ylim(-1.05, 2.45)
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position(("data", -0.85))
    ax.spines["bottom"].set_color("#666666")
    ax.tick_params(axis="x", colors="#444444", labelsize=9.5)
    ax.set_xlabel("mm along the tool axis (grip_site +z = the approach direction);  0 = "
                  "grip_site   --   drawn to scale", fontsize=10.5, color="#333333", labelpad=4)

    y_main, y_ref = 1.35, 0.35
    _draw_axis_row(ax, y_main, info, info["gripper"], x_line, x_label,
                   label_dir=+1, bracket_dir=-1)
    if reference is not None:
        _draw_axis_row(ax, y_ref, reference, "{}\n(reference)".format(REFERENCE_GRIPPER),
                       x_line, x_label, label_dir=-1, bracket_dir=+1, faint=True)
        ax.add_patch(FancyArrowPatch((at["pad_face"], y_main - 0.115),
                                     (ref_at["pad_face"], y_ref + 0.115),
                                     arrowstyle="<|-|>", mutation_scale=13, color=GREEN, lw=1.2,
                                     ls="--", connectionstyle="arc3,rad=-0.42",
                                     shrinkA=3, shrinkB=3, zorder=4))
        ax.text(x1, 2.40, "the two green spans are the SAME length ({:.2f} mm) -- that is "
                "exactly what delta_G buys".format(at["pad_face"] - at["tcp"]),
                fontsize=9.8, color=GREEN, family="monospace", va="top", ha="right",
                weight="bold", zorder=9)

    # the eef body is 10-21cm back: an off-scale arrow, rather than a distorted axis
    y_eef = 2.16
    ax.add_patch(FancyArrowPatch((lo - 0.31 * reach, y_eef), (x0 + 0.03 * reach, y_eef),
                                 arrowstyle="-|>", mutation_scale=16, color=COLOR["eef_body"],
                                 lw=2.0, alpha=0.85, zorder=4))
    ax.text(x0 + 0.03 * reach, y_eef + 0.10,
            "eef body  {}   {:.1f} mm back -- OFF SCALE".format(
                info["eef_body"], 1000.0 * info["site_to_eef"]),
            fontsize=9.4, family="monospace", color=COLOR["eef_body"], va="bottom", ha="left",
            weight="bold")
    ax.text(x0 + 0.03 * reach, y_eef - 0.10,
            "(the wrist flange: not on this mm ruler, 10-21 cm behind the site)",
            fontsize=8.6, family="monospace", color="#6b7fb5", va="top", ha="left")


def comparison_figure(info, reference, directory, out_path):
    """One standalone figure for one gripper. @reference is the PandaGripper info, or None."""
    heights = [1.85, 6.05, 1.55, 4.70]
    fig = plt.figure(figsize=(18.4, sum(heights)), facecolor="white")
    gs = fig.add_gridspec(4, 3, height_ratios=heights, hspace=0.13, wspace=0.03,
                          left=0.020, right=0.990, top=0.987, bottom=0.015)

    head = fig.add_subplot(gs[0, :])
    head.axis("off")
    head.set_xlim(0, 1)
    head.set_ylim(0, 1)
    head.text(0.0, 1.02, "{}  --  grip_site vs. TCP vs. eef body".format(info["gripper"]),
              fontsize=24, weight="bold", va="top")
    head.text(0.0, 0.60, "{}\ndelta_G = {:+.5f} m, from GRIPPER_TCP_OFFSET in "
              "mimicgen/env_interfaces/transform.py; derivation in "
              "docs/tcp_alignment_math.md.\n{}".format(HEADER, info["delta"], _delta_note(info)),
              fontsize=10.8, va="top", color="#333333", linespacing=1.55)

    _draw_images(fig, gs, 1, directory, info["gripper"],
                 ["{}  {}".format(v[0], c) for v, c in zip(VIEW_NAMES, VIEW_CAPTIONS)])

    legend = fig.add_subplot(gs[2, :])
    legend.text(0.0, 1.10, "MARKER LEGEND", fontsize=11.5, weight="bold", va="top",
                family="monospace", color="#222222")
    _draw_legend(legend)

    numbers = fig.add_subplot(gs[3, 0])
    numbers.axis("off")
    numbers.set_xlim(0, 1)
    numbers.set_ylim(0, 1)
    numbers.text(0.0, 1.0, info["gripper"], fontsize=13.5, weight="bold", va="top",
                 family="monospace")
    numbers.text(0.0, 0.925, "\n".join(_numeric_lines(info)), fontsize=9.4, family="monospace",
                 va="top", ha="left", linespacing=1.5)

    _draw_tool_axis(fig.add_subplot(gs[3, 1:]), info, reference)
    fig.savefig(out_path, dpi=100, facecolor="white")
    plt.close(fig)
    return out_path


def contact_sheet(infos, directory, out_path):
    """One row per gripper: the three viewpoints plus that gripper's numbers.

    @infos is an ordered mapping of gripper name -> info dict.
    """
    grippers = list(infos)
    image_w, text_w, header_h = 4.5, 4.9, 2.7
    fig = plt.figure(figsize=(image_w * 3 + text_w, image_w * len(grippers) + header_h),
                     facecolor="white")
    gs = fig.add_gridspec(len(grippers) + 1, 4,
                          height_ratios=[header_h] + [image_w] * len(grippers),
                          width_ratios=[image_w] * 3 + [text_w],
                          hspace=0.05, wspace=0.025,
                          left=0.024, right=0.992, top=0.99, bottom=0.008)

    head = fig.add_subplot(gs[0, :])
    head.text(0.004, 0.97, "grip_site  vs.  TCP  vs.  eef body  --  where each one actually "
              "sits on the gripper", fontsize=26, weight="bold", va="top")
    head.text(0.004, 0.73, HEADER, fontsize=12.5, va="top", color="#333333")
    _draw_legend(head, y_top=0.50, row_gap=0.22, size=1.05)

    for row, gripper in enumerate(grippers):
        info = infos[gripper]
        _draw_images(fig, gs, row + 1, directory, gripper,
                     VIEW_CAPTIONS if row == 0 else ("", "", ""), row_label=True)
        ax = fig.add_subplot(gs[row + 1, 3])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0.02, 0.965, gripper, fontsize=14, weight="bold", va="top", family="monospace")
        ax.text(0.02, 0.90, "\n".join(_numeric_lines(info)), fontsize=9.6, family="monospace",
                va="top", ha="left", linespacing=1.5)

    fig.savefig(out_path, dpi=100, facecolor="white")
    plt.close(fig)
    return out_path
