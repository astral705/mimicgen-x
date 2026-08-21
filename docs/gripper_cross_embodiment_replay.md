# Gripper cross-embodiment replay: IIWA / UR5e

Goal: pick parallel-jaw grippers that can be mounted on IIWA and UR5e for cross-embodiment
data generation. The screen is **open-loop replay of the Panda source demos' absolute-pose OSC
actions** on the target embodiment, scored by task success over 50 demos.

- Task / source: `NutAssemblySquare`, `Panda_source_199.hdf5`, demos 0–49.
- Harness: `mimicgen/scripts/replay_panda_actions.py`. §1–§8 are all open-loop replay; **§9 repeats
  the screen on the real MimicGen generation path** (`generate_dataset.py`).
- Data generation: `mimicgen/scripts/generate_dataset.py` (§9).
- Geometry instrument: `mimicgen/scripts/measure_gripper_geometry.py`.
- Fingertip (TCP) alignment: `mimicgen/env_interfaces/transform.py`, exercised here via
  `--tcp-align` (§3).
- Runtime: robosuite 1.5.2 / mujoco 3.3.7 / numpy 1.26.4, `.venv` in the repo root. Replay needs
  only robosuite; **generation additionally needs `robomimic`** (git master / 0.5.0) and torch —
  see §9.4.

Why this screen is meaningful: the source dataset's controller is `OSC_POSE` with
`input_type: absolute, input_ref_frame: world`, so every recorded action is
`[target_eef_pos(3), target_eef_axisangle(3), gripper_cmd(1)]` — a fully embodiment-independent
command. Replaying it verbatim isolates exactly two things: whether the arm can track the
trajectory, and whether the gripper can hold the nut the way Panda's does.

---

## 1. Result (50 demos each)

Three columns, all under the same 50 source demos and the same harness:

- **stock** — the source's own controller config (OSC kp 150) and stock MuJoCo contact parameters.
- **site** — best config found while aligning the *grip_site* (the earlier round). Needs
  `--torsion-scale 100`, which also forces `condim=6` on the pads.
- **tip** — best config found with **fingertip alignment** on (`--tcp-align`, §3). For every true
  parallel jaw this is the *simplified* recipe `--osc-kp 500 --friction-scale 5 --hold-steps 20`
  with **no torsion, no condim override, no open-cap**.

| Robot | Gripper | Parallel? | Stroke | stock | site | **tip** | tip config |
|---|---|---|---|---:|---:|---:|---|
| IIWA | PandaGripper | yes | 79 mm | 60% | 100% | **100%** | kp500 fr5 |
| IIWA | **YamGripper** | yes | 79 mm | 6% | 100% | **98%** | kp500 fr5 gkp3000 |
| IIWA | **RobotiqHandEGripper** | yes | 50 mm | 6% | 98% | **100%** | kp500 fr5 |
| IIWA | **WSG50Gripper** | yes | 110 mm | 6% | 96% | **100%** | kp500 fr5 |
| IIWA | **OnRobotRG2Gripper** | yes* | 100 mm | 6% | 96% | **100%** | kp500 fr5 |
| IIWA | Robotiq85Gripper | no (4-bar) | 99 mm | 0% | 100% | **100%** | kp300 fr3 tor100 cap0.30 |
| IIWA | Robotiq140Gripper | no (4-bar) | 125 mm | 24% | 92% | **96%** | kp700 fr5 tor100 cap0.34 |
| UR5e | PandaGripper | yes | 79 mm | 76% | 100% | **100%** | kp500 fr5 |
| UR5e | **YamGripper** | yes | 79 mm | 4% | 100% | **100%** | kp500 fr5 gkp3000 |
| UR5e | **RobotiqHandEGripper** | yes | 50 mm | 4% | 100% | **100%** | kp500 fr5 |
| UR5e | **WSG50Gripper** | yes | 110 mm | 8% | 96% | **100%** | kp500 fr5 |
| UR5e | **OnRobotRG2Gripper** | yes* | 100 mm | 4% | 100% | **100%** | kp500 fr5 |
| UR5e | Robotiq85Gripper | no (4-bar) | 99 mm | 0% | 100% | **100%** | kp300 fr3 tor100 cap0.30 |
| UR5e | Robotiq140Gripper | no (4-bar) | 125 mm | 0% | 96% | **98%** | kp500 fr3 tor100 cap0.34 |
| Panda | PandaGripper (reference) | yes | 79 mm | 100% | 98% | 98% | kp500 fr5 |

Bold = newly added or newly fixed in this branch. `yes*` = RG2 is modelled as an equivalent pure
slider rather than its real 2-link parallelogram (see §4).

**Recommendation for data generation.** With fingertip alignment on, every true parallel jaw —
YamGripper, RobotiqHandEGripper, WSG50Gripper, OnRobotRG2Gripper — reaches 98–100% on both arms
under the *same* simple recipe, so the choice can be made on hardware grounds rather than on
transfer yield. Hand-E and RG2 are the two genuinely common on both IIWA and UR5e in the real
world; YamGripper matches the lab's own hardware; WSG-50 is the classic IIWA gripper.
Robotiq85/140 also score well but are four-bar linkages, not parallel jaws — their jaw angle
changes with opening, they are the only grippers that still need the `condim=6` contact hack
(§6), and a policy trained on them does not transfer to a true parallel gripper.

---

## 2. Protocol

Every number above comes from the same harness and the same 50 source demos:

```bash
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.replay_panda_actions \
  --source /path/to/datasets/nutassembly-21view-matched/cross_embodiment/Panda_source_199.hdf5 \
  --robot IIWA --gripper YamGripper --n 50 \
  --osc-kp 500 --friction-scale 5 --torsion-scale 100 --grip-kp 3000 --hold-steps 20
```

Per demo the harness:

1. resets the target env with `initialization_noise=None` (deterministic arm start),
2. copies **every object free-joint pose** out of the source demo's initial state — the table is
   world-fixed in robosuite, only the robot base moves, so object world poses transfer verbatim,
3. **warms up**: interpolates the arm from its own reset pose onto the source's first commanded
   eef pose (20 steps, `PoseUtils.interpolate_poses`) and then holds it (20 steps, gripper open),
4. steps the recorded actions verbatim,
5. optionally holds the final action (`--hold-steps`) before scoring `env._check_success()`.

Step 3 matters and is not optional. Without it the first absolute-pose action is a step
discontinuity from the target robot's home pose: the OSC saturates, the arm lunges, and the
first grasp is attempted from a pose it has not converged to. MimicGen's own generator never
sees this because `WaypointTrajectory.add_waypoint_sequence_for_target_pose` always interpolates
from the live eef pose into each subtask's first target; open-loop replay has to do the same
explicitly. The harness reports the residual warmup error per demo (`align=`), which is the
first thing to check when adding a gripper — it must be < 2 mm / 1°, and it is a pure geometry
check, independent of any physics tuning.

Diagnostics printed per demo: `align` (warmup residual), `track_err` (mean ‖eef − commanded‖
over the episode), `lift` (max rise of the nut), `grasp` (steps with a detected grasp), `depth`
(where the nut sits along the approach axis at first grasp — the quantity §3 equalises).
`track_err` turned out to be the single best predictor of success: every combination that
tracks at ~0.010 m succeeds ≥92%, every one that tracks at ~0.030 m sits near 50%.

One caveat on `align`: IIWA + YamGripper converges to 0.007–0.019 m rather than the 0.0002 m
every other combination reaches, and extending `--warmup-hold` to 80 steps only brings it to
~0.010 m. It is a genuine OSC steady-state offset, not an unconverged warmup: the YAM jaws sit
40 mm off the flange axis (the real hardware's geometry), which loads the fixed-gain controller
with a moment it cannot null. It does not cost success here (50/50), but treat `align` as a
per-gripper baseline to compare against rather than an absolute threshold once a gripper's TCP
is off-axis.

---

## 3. Fingertip (TCP) alignment

`mimicgen/env_interfaces/transform.py` replaces "put the target's `grip_site` where the source's
`grip_site` was" with "put the target's *fingertips* where the source's fingertips were". It does
this with a constant per-gripper translation along the site's own approach axis, measured by
`measure_gripper_geometry` as the site→open-jaw-contact-face distance relative to Panda's:

| Gripper | site → open fingertip | TCP offset |
|---|---:|---:|
| PandaGripper (reference) | 4.4 mm | 0 |
| Robotiq140Gripper | 2.7 mm | −1.66 mm |
| Robotiq85Gripper | 6.3 mm | +1.87 mm |
| RobotiqHandEGripper | 10.0 mm | +5.60 mm |
| YamGripper | 11.0 mm | +6.60 mm |
| WSG50Gripper | 16.0 mm | +11.60 mm |
| OnRobotRG2Gripper | 17.0 mm | +12.60 mm |

In the datagen path the transform is applied inside `RobosuiteInterface` (`get_robot_eef_pose`
returns the shifted frame, `target_pose_to_action` undoes it before differencing). Open-loop
replay does not go through that interface, so `replay_panda_actions.py --tcp-align` applies the
same composition directly to the recorded action stream:
`S_tgt = S_src · T_src · T_tgt⁻¹`, i.e. each commanded position shifts by
`(delta_src − delta_tgt)` along its own approach axis. Panda's offset is 0, so
`Panda→Panda` is bit-identical (verified: 98% either way).

### 3.1 It does what it claims

The harness reports `depth=`, the object's position along the approach axis at the first
detected grasp. Converted to "how far behind the fingertip the nut sits", over the four true
parallel jaws (Yam / Hand-E / WSG-50 / RG2):

| | grip-site aligned | fingertip aligned |
|---|---|---|
| IIWA, per-gripper depth | −2.4, −2.5, −5.2, −3.7 mm | −4.2, −4.3, −4.5, −4.4 mm |
| IIWA spread | **2.8 mm** | **0.3 mm** |
| UR5e, per-gripper depth | −3.1, −3.1, −4.9, +1.0 mm | −3.4, −3.7, −3.9, −3.8 mm |
| UR5e spread | **5.9 mm** | **0.5 mm** |

A ~2.7 mm systematic residual against Panda's own −7.1 mm remains: the nut settles slightly
shallower in every non-Panda jaw because Panda's pad is only 16 mm long along the approach axis
against 20–34 mm for the others. A constant translation cannot capture that, and it is the same
for all of them, so it does not affect transfer.

### 3.2 Effect on success

At the fully tuned operating point everything is already at ceiling, so the A/B is a wash
(mean 98.1% site vs 98.4% tip over the 14 combinations). The effect resolves in a *sensitive*
regime — `--osc-kp 300 --friction-scale 3 --hold-steps 20`, i.e. everything except the torsion
hack:

| Robot | Gripper | TCP offset | site | tip | Δ |
|---|---|---:|---:|---:|---:|
| IIWA | PandaGripper | 0 | 100% | 100% | 0 |
| IIWA | RobotiqHandEGripper | 5.6 mm | 98% | 98% | 0 |
| IIWA | YamGripper | 6.6 mm | 94% | 94% | 0 |
| IIWA | WSG50Gripper | 11.6 mm | 62% | **96%** | **+34** |
| IIWA | OnRobotRG2Gripper | 12.6 mm | 78% | **96%** | **+18** |
| IIWA | Robotiq85Gripper (4-bar) | 1.9 mm | 48% | 56% | +8 |
| IIWA | Robotiq140Gripper (4-bar) | −1.7 mm | 18% | 14% | −4 |
| UR5e | PandaGripper | 0 | 100% | 100% | 0 |
| UR5e | RobotiqHandEGripper | 5.6 mm | 98% | 100% | +2 |
| UR5e | YamGripper | 6.6 mm | 96% | 94% | −2 |
| UR5e | WSG50Gripper | 11.6 mm | 40% | **100%** | **+60** |
| UR5e | OnRobotRG2Gripper | 12.6 mm | 52% | **98%** | **+46** |
| UR5e | Robotiq85Gripper (4-bar) | 1.9 mm | 30% | 36% | +6 |
| UR5e | Robotiq140Gripper (4-bar) | −1.7 mm | 16% | 8% | −8 |

The gain tracks the offset magnitude, as it should: below ~7 mm it is inside the noise of this
task's grasp tolerance, above ~10 mm it is worth 18–60 points. The two four-bar Robotiqs are the
exception in both directions — their pads translate *and rotate* several millimetres as the jaw
closes (measured: Robotiq140's closed-state grasp centre sits 8.4 mm off the tool axis), so a
constant open-state offset is a poor model of where they actually grip, and for the 140 it is a
small net loss.

### 3.3 The practically important consequence

Fingertip alignment lets the **`--torsion-scale 100` / `condim=6` hack be dropped entirely** for
every true parallel jaw. That hack was the least physical part of the recipe. With alignment on,
`--osc-kp 500 --friction-scale 5 --hold-steps 20` alone gives:

| | IIWA | UR5e |
|---|---:|---:|
| PandaGripper | 100% | 100% |
| YamGripper (+ `--grip-kp 3000`) | 98% | 100% |
| RobotiqHandEGripper | 100% | 100% |
| WSG50Gripper | 100% | 100% |
| OnRobotRG2Gripper | 100% | 100% |

Alignment alone is **not** sufficient, though: with no friction scaling at all
(`--osc-kp 300 --hold-steps 20`) the same combinations sit at 14–76%. Sliding friction ×5 is
still doing real work; what alignment removes is the need for *torsional* friction, which was
compensating for the grasp landing at the wrong depth in the jaw.

Both four-bar Robotiqs still need `--torsion-scale 100` and `--open-cap`: without them they drop
to 26–68%.

---

## 4. Grippers added

| Name | Source | License | Notes |
|---|---|---|---|
| `RobotiqHandEGripper` | `macmacal/robotiq_hande_description` @ `5ae8b97` | Apache-2.0 | DAE→STL via trimesh, body mesh decimated 63k→20k faces (bbox preserved to 0.07 mm). 25 mm/finger prismatic = the datasheet 50 mm stroke. |
| `WSG50Gripper` | hand-authored from Weiss/Schunk WSG 050-110-P datasheet | n/a (no vendor CAD used) | 55 mm/finger = 110 mm stroke, 146×50×97 mm envelope, 1.2 kg. |
| `OnRobotRG2Gripper` | hand-authored from OnRobot RG2 datasheet | n/a | 100 mm stroke, 0.78 kg. **Modelled as a pure parallel slider, not the real 2-link parallelogram.** The real arc displaces the fingertips <10 mm along approach over the full stroke — below this harness's own ~12 mm tracking error — while a linkage would make jaw width a nonlinear function of the actuated joint, which is exactly the property that forced the empirical `OPEN_CAP` bisection for Robotiq85/140. |
| `YamGripper` | `i2rt-robotics/i2rt` (pre-existing, heavily fixed here — see §4) | MIT | 79 mm stroke, matches Panda's to within 0.1 mm. |

All four follow the same conventions, all verified with `measure_gripper_geometry`:

- assets under `mimicgen/models/assets/grippers/<name>/`,
- finger meshes **visual-only**, contact carried by explicit box pads named
  `left_fingerpad_collision` / `right_fingerpad_collision` with Panda's pad parameters
  (`solref="0.01 0.5" friction="2 0.05 0.0001"`),
- one `<position>` actuator, second finger slaved by `<equality><joint polycoef="0 1 0 0 0"/>`,
- `format_action` returns a **normalized [-1, 1]** vector, -1 = open,
- `grip_site` at the pad-region centre, +z = approach, ±x = closing,
- `right_gripper` mount quat = 90° about −z, i.e. the same flange convention as every stock
  robosuite gripper.

Measured geometry, in the `grip_site` frame, via `mimicgen/scripts/measure_gripper_geometry.py`
(jaw width = gap between the two pads' inner faces; pad centre = pad-region centroid relative to
the site, so `[0, 0, ~0]` means the commanded TCP sits exactly in the grasp):

| Gripper | jaw open | jaw closed | closing axis | pad centre (m) |
|---|---:|---:|---|---|
| PandaGripper | 0.0790 | −0.0010 | x | [0, 0, −0.0036] |
| YamGripper | 0.0792 | 0.0000 | x | [0, 0, 0] |
| RobotiqHandEGripper | 0.0500 | 0.0000 | x | [0, 0, 0] |
| WSG50Gripper | 0.1100 | 0.0000 | x | [0, 0, 0] |
| OnRobotRG2Gripper | 0.1000 | 0.0000 | x | [0, 0, 0] |

---

## 5. Model bugs found and fixed

These are correctness fixes, not tuning. Each one was worth far more than any physics knob.

| # | Bug | Symptom | Fix | Effect |
|---|---|---|---|---|
| 1 | `YamGripper.format_action` returned raw joint targets (0…0.0396), but robosuite's `SimpleGripController` affinely maps the returned value from `[-1,1]` onto the actuator ctrlrange | jaws frozen half-open (`ctrl=0.0206`) for the whole episode, no matter what was commanded | return normalized `[-1,1]`; `speed` 0.01 → 0.2 to match Panda's sweep rate | Panda+Yam 0% → grasping and lifting 0.14 m |
| 2 | Yam finger STLs used as collision geoms | MuJoCo collides meshes by **convex hull**; the L-shaped blade's hull is a solid wedge — measured **4 mm** jaw opening at full open, **−75 mm** (interpenetrating) closed | mesh → visual-only, box pads on the blades' real inner faces | jaw 4 mm → 79 mm |
| 3 | Yam `eef` body at `pos="0 0 -0.13" quat="1 0 0 0"` | site +z pointed back into the wrist and the site sat ~3 cm laterally off the actual jaws; the OSC satisfied a replayed Panda orientation by flipping the whole forearm | `pos="0.040 0 -0.1315"`, `quat` = 180° about (1,1,0)/√2 | warmup residual 0.042 m/8° → 0.0002 m/0.1° |
| 4 | Yam mount `quat="1 0 0 0"` | whole gripper grew back into the flange | `quat="0 1 0 0"` (180° about x) | tracking error 0.14 m → 0.02 m |
| 5 | Hand-E / WSG-50 / RG2 authored with an identity mount→eef chain | their `grip_site` sat 90° about z off every stock robosuite gripper. The OSC absorbs it by rolling the last wrist joint 90° further — on **IIWA that pins joint 7 against its limit** (measured 0.004 rad *past* the limit vs 0.207 rad of margin with PandaGripper) | mount `quat="0.707107 0 0 -0.707107"` on all three | IIWA tracking 0.030 → 0.012 m; IIWA success **50% → 96–98%** |
| 6 | `CalibratedRobotiq85Gripper.NATIVE_OPEN_VEC/NATIVE_CLOSED_VEC` were length 1 | `AssertionError: Delta qpos must be equal to the control dimension … Expected 2, got 1` on the first `env.step` — the class could not run at all | length 2 (`Robotiq85Gripper.format_action` broadcasts its stored length-1 action up to the gripper's 2 actuators) | class is usable |
| 7 | Gripper assets lived under `mimicgen/models/robosuite/assets/` | robosuite 1.5.2 installs `MujocoEnv.edit_model_xml` as a **default XML processor on every env construction** (1.4 only ran it when replaying a recorded XML). It re-roots any asset path containing a component named `robosuite` into robosuite's own package dir, so `.../mimicgen/models/robosuite/assets/grippers/yam/meshes/gripper.stl` became `<site-packages>/robosuite/assets/grippers/yam/meshes/gripper.stl` | moved to `mimicgen/models/assets/grippers/` | Yam loads at all |

Bug 5 was the single largest effect in the whole exercise (+46 points on IIWA) and is invisible
to any geometry-only check — `measure_gripper_geometry` reports the *same* numbers before and
after, because the site is correct relative to the fingers either way. Only a joint-limit
inspection on the arm exposes it.

⚠️ Bug 7 is broader than the grippers: **mimicgen's own object assets are still under
`mimicgen/models/robosuite/assets/objects/`** and are subject to the same silent re-rooting. Not
touched here because the task used in this screen (`NutAssemblySquare`) is pure robosuite, but
worth auditing before relying on the mimicgen-specific tasks under robosuite 1.5.2.

---

## 6. Tuning: what worked, what didn't

Ablation on 50 demos. `A` = stock, then knobs added one at a time; `full` = the tuned row.

| Config | UR5e + Robotiq85 | IIWA + Robotiq140 | IIWA + Yam¹ | UR5e + Yam¹ |
|---|---:|---:|---:|---:|
| A stock | 0% | 24% | 2% | 2% |
| B `+ hold-steps 20` | 10% | 20% | 4% | 6% |
| C `+ osc-kp` | 14% | 4% | 2% | 2% |
| D `+ friction-scale 3` | 30% | 10% | 38% | 56% |
| E `+ torsion-scale 100` | 54% | 4% | 16% | 46% |
| **full (D and E together)** | **100%** | **76%** | **82%** | **88%** |

¹ measured before the Yam pad was retargeted to the blade tip (§5 bug 3); both reach 100% after.

### Worked

- **`--friction-scale 3` together with `--torsion-scale 100`.** Neither alone is enough — each
  on its own is often *worse* than stock — but together they are the difference between ~10% and
  ~100%. `--torsion-scale` also forces `condim=6` on the pads; MuJoCo's default `condim=3` has no
  torsional or rolling friction at all, so the nut pivots freely about the grip axis and its ring
  ends up rotated off the peg by drop time. Sliding friction alone lets it slip out; torsional
  friction alone with a slippery pad has nothing to bite on.
- **`--osc-kp` 300–500** (source value is 150). Consistently +10–20 points, and it is the
  knob that most directly moves `track_err`. 300 for most, 500 for Yam and for
  IIWA + Robotiq140. Above ~700 it degrades again. On the generation path the upper half of that
  range turns out to be unnecessary and costs trajectory smoothness — see §10.
- **`--hold-steps 20`.** Small on its own (+2–10) but it composes: the insert needs a moment to
  seat before `_check_success()` is read. Applied uniformly to every row in §1, including the
  Panda reference, so the comparison is fair.
- **`--open-cap`** for jaws wider than Panda's, i.e. Robotiq140 (125 mm → cap 0.3438) and
  WSG-50 on UR5e (110 mm → cap 0.28). IIWA + Robotiq140: 76% → 92%. A gripper action is a *rate*
  command, not a width, so a held `-1` saturates at each gripper's own native opening; capping
  pins it at Panda's ~79 mm. Measured at runtime by driving `format_action` to both extremes, so
  it needs no per-gripper sign convention. **Superseded for parallel jaws:** with `--tcp-align`
  on, WSG-50 (110 mm) and RG2 (100 mm) reach 100% *uncapped* on both arms. Still needed for the
  two four-bar Robotiqs.
- **Retargeting the Yam pad box to the blade tip** (x 0.031 → 0.040, pad 40×34 mm → 22×22 mm,
  matching Panda's compact contact patch): IIWA 88% → 100%, UR5e 92% → 100%.
- **`--tcp-align` (fingertip alignment, §3).** Worth +18 to +60 points for grippers whose
  site→fingertip distance is more than ~10 mm off Panda's, and — more usefully — it makes the
  `--torsion-scale` / `condim=6` hack unnecessary for every true parallel jaw. Neutral for
  grippers already within ~7 mm of Panda, mildly negative for Robotiq140.
- **`--friction-scale 5` (rather than 3) once alignment is on.** The optimum moved: with the
  torsion hack removed, ×5 beats ×3 by 2–4 points on the parallel jaws (IIWA + Hand-E 96% → 100%,
  IIWA + RG2 96% → 100%).

### Neutral (kept out of the final configs)

- **`CalibratedRobotiq85/140Gripper`** (the pre-existing open-width-capped subclasses). Once
  bug 6 was fixed and they were run under the *same* recipe as everything else, they match stock
  + `--open-cap`: IIWA + Calibrated140 92% vs 92%, UR5e + Calibrated85 98% vs 100%. The earlier
  74% / 42% readings for these classes were confounded by `--grip-kp 100`, which is harmful on
  its own (below). They are therefore neither better nor worse — just a hardcoded, hand-bisected
  version of what `--open-cap` measures at runtime. The final configs use `--open-cap` because it
  applies uniformly to every gripper.

### Didn't work

- **`--grip-kp` / gripper actuator stiffness.** ~neutral for Yam (3000 was +6 in one sweep, 0 in
  another) and clearly *harmful* for the Robotiqs: at `--osc-kp 500`, UR5e + Robotiq85 scores 48%
  with `--grip-kp 100` and 98% without it; at `--osc-kp 300`, 36% with and 100% without. This
  contradicts the earlier note in `grippers.py` that kp≈100 was the sweet spot; that finding does
  not survive the warmup phase and the friction/torsion fix.
- **`--force-scale` (gripper actuator force).** Flat to negative everywhere: Panda + Yam scored
  50/45/40/45% at force ×1/×3/×5/×10. Same conclusion the repo already reached for Jaco. Grip
  *force* is not the bottleneck; pad *friction* is.
- **`--mass-scale` (gripper mass/inertia).** No effect at all. Hand-E on IIWA: 52% at ×1.0 and
  52% at ×0.3. The obvious "the gripper is too heavy for the OSC gains" story is wrong; the
  tracking degradation was entirely bug 5.
- **`--friction-scale` beyond ~5.** Peaks at 3–5, then falls. Panda + WSG-50 (n=50): ×3 50%,
  ×5 52%, ×8 36%. Panda + Yam (n=20): ×3 75%, ×5 55%, ×8 55%. Very high pad friction makes the
  jaws grab the nut before both sides make contact and knock it out of position. (Robotiq140 is
  the exception: ×8 is its best setting, 96%.)
- **`--torsion-scale` magnitude.** 30 / 100 / 300 are within noise of each other, and
  `--condim 6` with no torsion scaling at all scores the same. What matters is *enabling*
  torsional contact, not how much. **Superseded for parallel jaws:** with `--tcp-align` on it is
  not needed at all (§3.3). It is still required for the two four-bar Robotiqs.
- **`--damping-ratio 2`** on the OSC: no change (Panda + Yam 55% either way, n=20). Dropped.
- **`--force-scale` on top of an already-tuned config** can be actively destructive, not just
  neutral: Panda + WSG-50 drops from 50% to **6%** with `--force-scale 3`.

---

## 7. Reproducing

```bash
# one config (the recommended recipe: fingertip-aligned, no contact hacks)
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.replay_panda_actions \
  --source <Panda_source_199.hdf5> --robot UR5e --gripper RobotiqHandEGripper --n 50 \
  --tcp-align --osc-kp 500 --friction-scale 5 --hold-steps 20 \
  --json outputs/gripper_replay/foo.json

# a sweep: one "<tag>|<extra args>" per line
N=50 PAR=16 mimicgen/scripts/run_gripper_sweep.sh <jobs.txt>   # writes outputs/gripper_replay/

# geometry check for a new gripper (do this before any replay run)
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.measure_gripper_geometry PandaGripper <NewGripper>
```

Checklist for adding another gripper, in the order that catches problems soonest:

1. `measure_gripper_geometry`: closing axis == `x`, jaw width at open == the real stroke, jaw
   width at closed ≈ 0, pad centre in the site frame ≈ `[0, 0, 0]`.
2. `R_site_in_flange` must equal `Rz(-90°)`, like every stock robosuite gripper (§5 bug 5).
3. Replay 10 demos on Panda: `align` < 0.002 m / 1° and `track_err` ≈ 0.011.
4. Replay 10 demos on IIWA: `track_err` must still be ≈ 0.012, not ≈ 0.030.
5. Register its TCP offset: run `measure_gripper_geometry` (it prints a ready-to-paste block)
   and add the entry to `GRIPPER_TCP_OFFSET` in `mimicgen/env_interfaces/transform.py`.
   `transform_for_gripper` raises on an unregistered gripper rather than silently defaulting to
   identity, so this step cannot be skipped by accident.
6. Only then tune, starting from `--tcp-align --osc-kp 500 --friction-scale 5 --hold-steps 20`.
   Add `--torsion-scale 100` and `--open-cap` only if it is a linkage gripper.

## 8. Known limits

- Every stroke in §1 is now measured inside a live env by saturating a held gripper action,
  which is why the two Robotiqs read 98.8 mm / 125.1 mm rather than their 85 mm / 140 mm
  marketing figures: those numbers are the fingertip *span*, and robosuite's models reach a
  different opening than the datasheet.
- One task (`NutAssemblySquare`) and one source dataset. The friction/torsion recipe is tuned
  against a thin-handled nut with a peg insert; a different object class may need a different
  balance.
- `--hold-steps` changes the success *measurement*, not the physics. It is applied identically to
  every row including the Panda reference, but any comparison against numbers produced elsewhere
  must use the same value.
- Palm/housing geometry on YamGripper, WSG-50 and RG2 is visual-only, so those bodies cannot
  collide with the scene. Fine for this task, where nothing but the fingers approaches the nut.
- The fingertip offsets are measured in the **open** state. For a four-bar gripper the pads
  translate and rotate as the jaw closes, so one constant is a poor model of the whole stroke —
  which is exactly where `--tcp-align` fails to help (Robotiq140, §3.2). A linkage-aware
  (openness-dependent) offset would be the fix if those grippers ever matter.
- Everything in §1–§7 is **open-loop replay**, not MimicGen generation. §9 repeats the screen on the
  real datagen path: the ranking survives, but the *size* of the fingertip-alignment effect does
  not — it is much larger there.

---

## 9. The real generation path

Everything above is open-loop replay of one fixed action stream. This section repeats the screen
on **MimicGen data generation** (`mimicgen/scripts/generate_dataset.py`): objects are re-placed at
random each attempt, each subtask's source segment is retargeted relative to the *new* object
pose, and the arm executes the retargeted waypoints closed-loop. That is the path that actually
produces datasets, and it exercises the TCP transform where it belongs — inside
`RobosuiteInterface`, not as a post-hoc shift of a recorded action array.

**Protocol.** Task `NutAssemblySquare`, the same 50 Panda source demos (demos 0–49 of
`Panda_source_199.hdf5`) prepared with `MG_ABS_ACTION=1` (the source's OSC is
`input_type: absolute`, so `action_to_target_pose` must not difference it). Config is the stock
`mimicgen/exps/templates/robosuite/square.json` task spec — `action_noise 0.05`,
`num_interpolation_steps 5`, `playback_stretch 1`. `num_trials=50`, `guarantee=false`, so the
denominator is 50 *attempts* and the number below is the **raw yield**, not a
retry-until-success rate. No `MG_FIX_PLACEMENT`, no paired retry, no time-dilated source, no
verification gate. Three seeds per cell where noted.

### 9.1 Result: the recommended recipe

`MG_TCP_ALIGN=1`, OSC `kp=500` (via `env_meta_update_kwargs`), `MG_GRIP_FRICTION_SCALE=5`,
plus `MG_GRIP_ACTUATOR_KP=3000` for YamGripper. No torsion, no condim override, no open-cap.

| Robot | Gripper | seed 1 | seed 2 | seed 3 | **mean** |
|---|---|---:|---:|---:|---:|
| IIWA | PandaGripper | 100% | 100% | 100% | **100.0%** |
| IIWA | YamGripper | 82% | 86% | 88% | **85.3%** |
| IIWA | RobotiqHandEGripper | 94% | 92% | 88% | **91.3%** |
| IIWA | WSG50Gripper | 94% | 94% | 90% | **92.7%** |
| IIWA | OnRobotRG2Gripper | 88% | 88% | 88% | **88.0%** |
| UR5e | PandaGripper | 100% | 100% | 100% | **100.0%** |
| UR5e | YamGripper | 98% | 98% | 100% | **98.7%** |
| UR5e | RobotiqHandEGripper | 98% | 98% | 100% | **98.7%** |
| UR5e | WSG50Gripper | 96% | 98% | 98% | **97.3%** |
| UR5e | OnRobotRG2Gripper | 96% | 94% | 98% | **96.0%** |
| Panda | PandaGripper (same-embodiment reference) | 88% | 96% | 100% | **94.7%** |

The same-embodiment reference is the number to compare against, not 100%: MimicGen re-places the
nut every attempt, so even Panda→Panda loses attempts. Every true parallel jaw on UR5e is at that
reference; on IIWA they sit 2–9 points below it.

`kp=500` here is inherited from the replay screen (§6). §10 re-examines it on this path: the true
parallel jaws that were re-screened hold the same yield at kp 200–300 while cutting jerk roughly
in half. Everything in §9 stands as measured at the kp shown; §10 is a follow-up asking which of
these cells can give that stiffness back.

### 9.2 Ablation (seed 1, 50 attempts each)

`A` = stock (source `kp=150`, stock contacts, no alignment). `B` = alignment only.
`C` = `kp500` + friction ×5, no alignment. `D` = C + alignment.

| Robot | Gripper | A stock | B align only | C kp500+fr5 | D C+align | D−C |
|---|---|---:|---:|---:|---:|---:|
| IIWA | PandaGripper | 92% | 94% | 100% | 100% | 0 |
| IIWA | YamGripper | 8% | 20% | 92% | 82% | −10 |
| IIWA | RobotiqHandEGripper | 12% | 16% | 96% | 94% | −2 |
| IIWA | WSG50Gripper | 10% | 20% | 50% | **94%** | **+44** |
| IIWA | OnRobotRG2Gripper | 12% | 16% | 38% | **88%** | **+50** |
| IIWA | Robotiq85Gripper (4-bar) | 10% | 8% | 46% | 68% | +22 |
| IIWA | Robotiq140Gripper (4-bar) | 10% | 16% | 38% | 42% | +4 |
| UR5e | PandaGripper | 94% | 94% | 100% | 100% | 0 |
| UR5e | YamGripper | 16% | 50% | 100% | 98% | −2 |
| UR5e | RobotiqHandEGripper | 24% | 28% | 98% | 98% | 0 |
| UR5e | WSG50Gripper | 12% | 28% | 62% | **96%** | **+34** |
| UR5e | OnRobotRG2Gripper | 6% | 22% | 52% | **96%** | **+44** |
| UR5e | Robotiq85Gripper (4-bar) | 8% | 16% | 36% | 64% | +28 |
| UR5e | Robotiq140Gripper (4-bar) | 0% | 2% | 56% | 26% | −30 |

Mean D−C over the eight non-Panda true-parallel cells: **+19.8 points**.

**Fingertip alignment matters more here than in replay, not less.** §3.2 had to drop to a
deliberately under-tuned operating point to see the effect at all, because at the tuned point
replay was already at ceiling (98.1% vs 98.4%). In generation the effect is visible *at the tuned
point*: WSG-50 and RG2 gain +34 to +50 points. The reason is structural. Replay commands one
fixed absolute trajectory, so a TCP error only shifts where along the jaw the nut ends up.
Generation re-derives every target from `X*_tgt = T_obj' · T_obj⁻¹ · X_src`, so the same constant
error is re-applied against a *freshly randomised* object pose in every subtask of every attempt —
it stops being a fixed depth bias and becomes an approach-pose error that the object-centric
transform propagates into the grasp and the insert. This confirms, with the sign and roughly the
magnitude expected, the hypothesis previously recorded as an untested known limit in §8.

The rest of §3.2 reproduces: the gain still tracks offset magnitude (Yam 6.6 mm and Hand-E 5.6 mm
are inside the noise — IIWA Yam's −10 is one C seed against a D spread of 82/86/88), and
Robotiq140 is still the one gripper alignment actively hurts.

### 9.3 The four-bar Robotiqs need their full recipe

Column `D` above is the parallel-jaw recipe applied to a linkage gripper, which is not what §1
recommends for them. With their own tuned configs — which add `MG_GRIP_TORSION_SCALE=100` and
`MG_GRIP_OPEN_CAP`:

| Robot | Gripper | config | s1 | s2 | s3 | **mean** | align off |
|---|---|---|---:|---:|---:|---:|---:|
| IIWA | Robotiq85Gripper | kp300 fr3 tor100 cap0.30 | 100% | 94% | 98% | **97.3%** | 100% |
| UR5e | Robotiq85Gripper | kp300 fr3 tor100 cap0.30 | 96% | 98% | 100% | **98.0%** | 96% |
| IIWA | Robotiq140Gripper | kp700 fr5 tor100 cap0.3438 | 86% | 68% | 80% | **78.0%** | 88% |
| UR5e | Robotiq140Gripper | kp500 fr3 tor100 cap0.3438 | 70% | 90% | 72% | **77.3%** | 78% |

Same conclusion as §6: torsional contact is still required for the linkage grippers and
alignment does not replace it (dropping torsion + cap costs Robotiq85 ~30 points, Robotiq140
~35). Robotiq140 also carries a seed-to-seed spread of ±10 points that no parallel jaw shows,
which is what a constant open-state offset against a stroke-varying grasp centre (§3.2, 8.4 mm)
should look like once placements are randomised.

### 9.4 What had to be fixed to run this at all

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | `RobomimicUtils.create_env` validated `gripper` against a hardcoded literal list | `AssertionError` on `WSG50Gripper` / `OnRobotRG2Gripper` / `RobotiqHandEGripper` / the Calibrated variants — the four grippers §1 recommends could not be used for generation at all, only for replay | validate against the live `GRIPPER_MAPPING` instead (`mimicgen/utils/robomimic_utils.py`) |
| 2 | No generation-side equivalent of `--open-cap` | the two Robotiqs could not be run under their own §1 config; without the cap Robotiq140 sits ~8–16 points lower | `MG_GRIP_OPEN_CAP`, a direct port of `replay_panda_actions.apply_open_cap` (runtime-measured saturation points, no per-gripper sign convention) |
| 3 | `MG_FileUtils.write_demo_to_hdf5` named each per-episode file `date_..._time_%H_%M_%S` — one-second resolution — and opened it with `h5py.File(path, "w")` | two successes landing in the same second silently **overwrote** each other, so `merge_all_hdf5` produced fewer demos than were generated (observed: 8 and 9 demos from runs that reported 10 successes). Easy to hit whenever generation is fast — low-dim obs, no video, short task. The success *rates* in §9.1–§9.3 are unaffected (counted in memory, not read back from the file), but any dataset previously generated from this repo may hold fewer demos than its `important_stats.json` claims | microsecond resolution plus a `_<n>` uniquifier when the path already exists (`mimicgen/utils/file_utils.py`) |
| 4 | `MG_TCP_ALIGN` silently changed every generated action with nothing in the run log | an aligned and an unaligned run were indistinguishable after the fact | `[TCP-ALIGN]` line printed next to `[GRIP-PHYS]` / `[GRIP-KP]` |
| 5 | `robomimic` was not installed in the repo `.venv` | the replay harness needs only robosuite, so the venv had drifted to replay-only and `generate_dataset.py` could not import | `robomimic` @ git master (0.5.0) + CPU torch/torchvision; `numpy` stays pinned at 1.26.4, robosuite at 1.5.2 |

Bug 3 is the one worth propagating upstream: it is not cross-embodiment-specific and it fails
silently in the direction of *losing data*.

Reproduce one cell:

```bash
MUJOCO_GL=egl MG_TCP_ALIGN=1 MG_GRIP_FRICTION_SCALE=5 \
  .venv/bin/python mimicgen/scripts/generate_dataset.py --config <cfg>.json --auto-remove-exp
# cfg: task.robot=UR5e, task.gripper=WSG50Gripper, generation.num_trials=50, guarantee=false,
#      task.env_meta_update_kwargs.env_kwargs.controller_configs.body_parts.right.kp=500
```

### 9.5 Caveats

- One task, one source dataset, 50 source demos, as in §1. `num_trials=50` gives a standard error
  of about ±7 points at 50% success and ±3 at 95%, which is why every headline row here is three
  seeds.
- Column `A` is measured with the *current* code, so it is not a historical baseline for the
  grippers that received model fixes (§5). It is directly comparable for the native Robotiq85/140,
  which none of those fixes touched — and it still reads 10% / 10% on IIWA. None of the lift in
  this table comes from the baseline moving.
- `--hold-steps` has no analogue here: generation holds the final pose and re-checks success on
  its own (see the settling fix in `data_generator.py`), so the two screens' success criteria are
  close but not identical.
- Not measured: whether the aligned datasets train better, only whether they generate. Alignment
  changes the recorded actions of every non-Panda embodiment, so an aligned and an unaligned
  dataset are not interchangeable for policy learning.

---

## 10. Lower OSC `kp`: smoother motion at the same success rate

§6 recommends `kp` 300–500 because it is the knob that most directly moves tracking error, and §9
generates with it. But a stiff position controller pushes hard to null that error every step, and
the §9 videos show it: the eef visibly jitters along the transit segments. This section asks
whether the stiffness can be given back once the rest of the recipe is in place — objects are
re-placed every attempt, so the question is not "does one trajectory still track" but "does the
*yield* survive".

Same task, same 50 Panda source demos, same generation path and same knobs as §9. Only OSC `kp`
changes (`env_meta_update_kwargs`; `kp_limits` is raised with it, which matters only under
variable impedance). Artifacts: `outputs/gen_demos_lowkp/` (gitignored — datasets and videos).

### 10.1 How far kp can be cut

50 attempts per cell, `guarantee=false`, so these are raw yields directly comparable to §9.1/§9.3.

| Robot | Gripper | §9 kp | kp150 | kp200 | kp250 | kp275 | kp300 | kp400 | §9 rate (3 seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IIWA | WSG50Gripper (parallel) | 500 | 70% | 86% | – | – | **96% / 90%** | 86% | 92.7% |
| UR5e | RobotiqHandEGripper (parallel) | 500 | 84% | **100% / 92%** | – | – | 96% | 94% | 98.7% |
| IIWA | Robotiq85Gripper (4-bar) | 300 | 70% | 84% | 84% | **96%** | (= §9) | – | 97.3% |
| UR5e | Robotiq85Gripper (4-bar) | 300 | 50% | 88% | **100% / 98%** | – | (= §9) | – | 98.0% |

Bold = the value taken forward; two numbers = two seeds at that kp. One seed per cell otherwise.

The two true parallel jaws tolerate a large cut — 500→300 and 500→200 — landing inside the §9
three-seed band. The four-bar Robotiq85 tolerates only a small one (300→275 / 300→250) and falls
off a cliff below that: 10–45 points by kp150. That is a property of the *combination*, not of the
gripper — `--friction-scale 3 --torsion-scale 100 --open-cap 0.30` was tuned at kp300, and the
linkage recipe depends on contact behaviour that a softer controller no longer drives the same
way. Re-tuning friction and torsion at a lower kp was not attempted.

### 10.2 The trajectories really are smoother

Ten guaranteed demos were generated at each chosen kp (`10/10` attempts, no retries; all 40 final
states re-verified with `env._check_success()`, 40/40). Acceleration and jerk are finite
differences of the *achieved* fingertip path — `datagen_info/eef_pose[:, :3, 3]` — at the 20 Hz
control rate, so they capture both the softer command profile and how well each kp tracks it:

| Config | kp | mean \|accel\| (m/s²) | max \|accel\| | mean \|jerk\| (m/s³) | max \|jerk\| |
|---|---:|---:|---:|---:|---:|
| IIWA + WSG50 | 500 | 1.66 | 6.92 | 52.1 | 255.4 |
| IIWA + WSG50 | **300** | **1.13** | 5.14 | **34.0** | 147.2 |
| IIWA + Robotiq85 | 300 | 1.17 | 5.13 | 35.1 | 148.7 |
| IIWA + Robotiq85 | **275** | 1.13 | 5.57 | 33.5 | 162.5 |
| UR5e + Hand-E | 500 | 1.44 | 8.69 | 43.5 | 207.7 |
| UR5e + Hand-E | **200** | **0.76** | 4.30 | **21.1** | 102.4 |
| UR5e + Robotiq85 | 300 | 1.02 | 4.89 | 29.7 | 114.2 |
| UR5e + Robotiq85 | **250** | 0.92 | 4.43 | 25.5 | 105.1 |

Mean jerk drops 21–52% and mean acceleration 10–47%, in proportion to the size of the kp cut: the
two parallel jaws, which could be cut hardest, roughly halve their jerk, while the two Robotiq85
rows barely move because §10.1 only allowed 300→275/250. `max` moves less than `mean`, as expected
— the peaks sit at the grasp and insert transitions, which are set by the waypoint schedule rather
than by controller stiffness.

**Recommendation.** For a true parallel jaw, generate at kp 200–300 rather than the §9 kp500: it
costs nothing measurable in yield and halves the jerk. Keep kp300 for the four-bar Robotiq85 unless
its contact recipe is re-tuned. Pick the lowest kp in the flat region of §10.1, not the single
highest-scoring cell — at n=50 the standard error is ±5–7 points mid-range, so IIWA + WSG50's
96% (kp300) vs 86% (kp400) is largely noise while its 96% vs 70% (kp150) is not.

### 10.3 Reproducing

```bash
# generate at the lower kp (config.json carries kp in controller_configs)
MUJOCO_GL=egl MG_TCP_ALIGN=1 MG_GRIP_FRICTION_SCALE=5 \
  .venv/bin/python mimicgen/scripts/generate_dataset.py \
  --config outputs/gen_demos_lowkp/UR5e_parallel_RobotiqHandE_lowkp200/config.json --auto-remove-exp

# per-demo videos (replays recorded states, so no MG_* env needed)
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.render_generated_demos \
  --dataset outputs/gen_demos_lowkp/UR5e_parallel_RobotiqHandE_lowkp200/demo.hdf5 \
  --output-dir outputs/gen_demos_lowkp/UR5e_parallel_RobotiqHandE_lowkp200/videos
```

Smoothness numbers, from any generated `demo.hdf5`:

```python
p = f["data"][ep]["datagen_info/eef_pose"][:, :3, 3]          # achieved fingertip path
a = np.diff(p, axis=0, n=2) * 20.0 ** 2                        # accel at the 20 Hz control rate
j = np.diff(p, axis=0, n=3) * 20.0 ** 3                        # jerk
np.linalg.norm(a, axis=1).mean(), np.linalg.norm(j, axis=1).mean()
```

### 10.4 Caveats

- One task and one source dataset, as everywhere above. The *direction* (stiffer → jerkier) is
  generic; the specific kp values are not — re-screen before reusing them on another task.
- Jerk is measured on the achieved trajectory, which mixes the smoother command with the looser
  tracking. Lower kp also means larger steady-state tracking error; that error is what §6 tuned
  kp up to fix, and §10.1 is the check that it has not grown enough to cost successes.
- Not measured: whether smoother demonstrations train better policies. The claim here is only that
  they cost nothing to generate.

---

## 11. Making a generated dataset self-describing

Everything above measures how well a combination *generates*. This section is about what the
resulting hdf5 does and does not say about itself, which is what decides whether the numbers
survive contact with training and evaluation.

### 11.1 The problem: `env_args` is not the premise

A generated `demo.hdf5` records `data.attrs["env_args"]` — what robosuite was *asked* to build.
Three things that change the data were not in it:

| Not recorded | How it changes the data | How it failed |
|---|---|---|
| `MG_GRIP_*` (§6, §9.4 #2) | mutates the live MuJoCo model *after* construction — friction, actuator force/kp, open-width cap | robomimic's rollout evaluation rebuilds the env from `env_args`, so a policy trained on friction ×5 data is evaluated at friction ×1. Rebuilding succeeds; it just yields a different physical world |
| `MG_TCP_ALIGN` (§3) | changes every generated action for a non-Panda gripper | an aligned and an unaligned dataset were indistinguishable after the fact, and §9.5 already notes they are not interchangeable for policy learning |
| `GRIPPER_TCP_OFFSET` | the offsets are *measured* from the gripper XMLs | a dataset is only interpretable against the table that was live when it ran; editing an asset or re-measuring silently re-interprets old data |

The symptom was visible in the tooling: `verify_demos.py` took the physics premise as CLI flags
with a docstring saying "must match generation". Nothing checked that it did.

### 11.2 What was added

`mimicgen/utils/grip_physics.py` — the `MG_GRIP_*` knobs as a serialisable spec plus an `apply`
that any consumer can call, moved out of `generate_dataset.py` so there is one implementation
rather than a generation copy and a replay copy.

`mimicgen/utils/run_meta.py` — a JSON blob under `data.attrs["mg_run_meta"]` holding the physics
spec, the TCP alignment state and the **full offset table**, the raw `MG_*` environment, the
source dataset path and demo keys, the seed / trial count / task / robot / gripper, the git commit
(with a dirty flag), and the robosuite / mujoco / numpy / robomimic versions. Consumers call
`from_hdf5` then `restore_env`; `check_tcp_offsets` raises if the live table has drifted from the
recorded one.

`MG_FileUtils.write_demo_to_hdf5` writes it, and **`merge_all_hdf5` propagates it** — that second
half is not optional. The merge previously carried only `total` and `env_args` onto the merged
file, so anything written per-episode would have been dropped from the one file anyone consumes.

`verify_demos.py` now takes both the physics and the frame premise from the dataset instead of
from flags. `--fric` / `--torsion` remain as overrides, which is the only option for datasets
generated before this existed.

```
$ python mimicgen/scripts/verify_demos.py --file <dataset>/demo.hdf5 --mode abs --gate 1
[VERIFY] physics: friction_scale=5
[VERIFY] tcp_align: True (from dataset)
[GRIP-PHYS] force x1 on 1 actuators, friction x5 torsion x1 on 6 geoms
VERIFY demo_0 PASS
VERIFY demo_1 PASS
VERIFY_SUMMARY 2/2 pass (mode=abs gate=1)
```

No flags. Before this change the same command replayed against stock physics and an identity TCP
transform, and reported `0/2 pass`.

### 11.3 Two latent traps found while wiring it up

**`MG_GRIP_TORSION_SCALE` alone was a no-op.** The old block was guarded by
`if MG_GRIP_FORCE_SCALE or MG_GRIP_FRICTION_SCALE`, so setting torsion by itself changed nothing
and said nothing. No configuration in §1–§10 hit it — every tuned linkage recipe sets `fr`
alongside `tor` — but once the spec is *recorded*, a silently-ignored knob makes the metadata lie
about the physics. The guard now fires on any of the three.

**`MG_ABS_ACTION=1` during generation corrupts `datagen_info/target_pose`.** It belongs to source
preparation (§9: the Panda demos' OSC is `input_type: absolute`, so `action_to_target_pose` must
not difference them). Generation is the opposite case — `RobomimicUtils.create_env` forces the
target controller to `delta`, so the actions passed to `get_datagen_info` are normalised deltas,
and reading them as absolute poses fills `datagen_info/target_pose` with values in [-1, 1]. The
run still generates and scores normally; only an absolute-mode replay reveals it. Generation now
prints a banner warning when it sees the variable set. It is a warning rather than an error
because it changes only a recorded field, not the trajectories — the demos themselves are fine.

### 11.4 What this does not fix

- **Datasets generated before this commit carry none of it.** Their premise has to come from the
  run log, and combined with §9.4 #3 (per-episode files could overwrite each other at one-second
  resolution) they should be regenerated rather than trusted.
- **`replay_tcp_cross_embodiment.py` still drives the target's raw `grip_site`** with source poses
  that are in the TCP frame — it never applies `T_tgt⁻¹`, so that path does raw-site-to-raw-site
  alignment regardless of `MG_TCP_ALIGN`. It bypasses `RobosuiteInterface` entirely, which is why
  the transform's two hooks never see it. Unused by §9's generation path; fix it before using it
  to produce data.
- **`prepare_src_dataset.py` does not record the frame either.** `datagen_info/eef_pose` and
  `target_pose` in a *source* dataset are written in whichever frame `MG_TCP_ALIGN` selected. It
  is invisible today because the source is Panda, whose offset is 0 by construction; preparing a
  source on any other embodiment would make the same file mean two different things.
- **Model-side frame handling is a separate concern.** Alignment at generation time decides where
  the fingers physically go; it does not make the *recorded observations* comparable across
  embodiments — `robot0_eef_pos` is still each gripper's own `grip_site`. That transform belongs
  in the training/inference wrapper, on top of these datasets, and is not part of this section.

---

## 12. Composition of the official dataset

Task and source are unchanged from everywhere above: `NutAssemblySquare`, the Panda source demos
prepared with `MG_ABS_ACTION=1`. What this section fixes is the embodiment set.

### 12.1 The set

**A 2×2 over arms and jaw kinematics, plus the same-embodiment reference.**

| # | Robot | Gripper | §9 yield (3 seeds) | Recipe |
|---|---|---|---:|---|
| 1 | IIWA | Robotiq85Gripper | 97.3% | kp300 fr3 **tor100 cap0.30** |
| 2 | UR5e | Robotiq85Gripper | 98.0% | kp300 fr3 **tor100 cap0.30** |
| 3 | IIWA | RobotiqHandEGripper | 91.3% | kp500 fr5 |
| 4 | UR5e | RobotiqHandEGripper | 98.7% | kp500 fr5 |
| — | Panda | PandaGripper (reference) | 94.7% | kp500 fr5 |

The 2×2 is deliberate. Fixing the gripper and varying the arm isolates the arm; fixing the arm
and varying the gripper isolates jaw kinematics. Both grippers are Robotiq, mount the same way,
and differ in exactly one property — 2F-85 is a four-bar linkage, Hand-E is a true parallel jaw —
so the second comparison is controlled rather than a grab-bag of hardware.

### 12.2 Why these two grippers

**Robotiq 2F-85** is what MimicGen's own robot-transfer experiment used, on these same two arms
and this same task: `generate_robot_transfer_training_configs.py` names its datasets
`demo_src_square_task_D0_robot_IIWA_gripper_Robotiq85Gripper` and
`..._robot_UR5e_gripper_Robotiq85Gripper`. It is also robosuite's default gripper for UR5e
(`ur5e_robot.py:25`), and in hardware it is the most widely deployed research gripper there is —
UR+ certified, and common on iiwa as well. Choosing it is inheriting the baseline's setup rather
than picking a favourable one.

**Robotiq Hand-E** is the same vendor and the same wrist interface, also UR+ certified, and
common in insertion and assembly work precisely because it is a true parallel jaw with flat pads
— which is what a square nut on a peg wants. It runs the *simplified* recipe: `kp500 fr5`, no
torsional contact, no `condim` override, no open-width cap.

### 12.3 What a reviewer will actually question

Not the gripper choice — the contact tuning. Two points to be clear about in writing:

- **`tor100` + `condim=6` + `open_cap` apply only to the four-bar 2F-85.** Both Hand-E rows run
  with nothing but `kp500 fr5`. The honest framing is that the parallel-jaw results need no
  contact tuning at all, and the linkage additionally needs a documented set that is applied
  identically to the Panda reference row.
- **`MG_GRIP_FRICTION_SCALE=5` applies to every row, including Panda.** robosuite's stock
  fingerpad friction is 1.0/2.0, so ×5 gives 5.0/10.0 — high for a friction coefficient. It is
  also load-bearing: §9.2's align-only column, at stock physics, sits at 16–28%.

  **Open work: a friction screen symmetric to §10's kp screen.** §10 showed that a knob tuned up
  during the replay screen can be given back on the generation path once the yield is measured
  there. Nobody has done the equivalent for friction. Finding the *smallest* scale that holds the
  yield would turn "×5" into "×N, the lowest value that survived a sweep of M", which is a
  materially different claim to defend.

### 12.4 Grippers deliberately excluded

| Excluded | Reason |
|---|---|
| **Robotiq140Gripper** | §9.3: 78.0% / 77.3%, with a ±10 point seed spread no parallel jaw shows, and it is the one gripper fingertip alignment actively hurts (§3.2, §9.2). It is robosuite's default for IIWA (`iiwa_robot.py:25`), so its absence should be stated explicitly rather than left to inference |
| **OnRobotRG2Gripper** | Modelled as an equivalent pure slider, not the real 2-link parallelogram (§4). The numbers are fine (88.0% / 96.0%); the approximation is what a reviewer who knows the RG2 would ask about |
| **YamGripper** | I2RT YAM — matches the lab's own hardware but carries no recognition outside it. Reasonable as an extra row, not as part of the core set |
| **WSG50Gripper** | The only genuinely strong alternative. Schunk/Weiss on a KUKA is a classic pairing and 92.7% is the best non-Panda IIWA number in §9.1. Held out only because a third gripper turns the controlled 2×2 into an asymmetric 2×3 |

### 12.5 A property of the set worth reporting

IIWA sits systematically below UR5e — 91.3% and 97.3% against 98.7% and 98.0% — which §9.1 frames
as 2–9 points under the same-embodiment reference. That is a real property of the arm and should
be reported as measured. §10 indicates where the headroom is if it matters: IIWA + WSG-50 held its
yield down at kp300, so kp is adjustable on this arm; neither IIWA row in this set has been
through that screen.
