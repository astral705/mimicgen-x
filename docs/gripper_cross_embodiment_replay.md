# Gripper cross-embodiment replay: IIWA / UR5e

Goal: pick parallel-jaw grippers that can be mounted on IIWA and UR5e for cross-embodiment
data generation. The screen is **open-loop replay of the Panda source demos' absolute-pose OSC
actions** on the target embodiment, scored by task success over 50 demos.

- Task / source: `NutAssemblySquare`, `Panda_source_199.hdf5`, demos 0–49.
- Harness: `mimicgen/scripts/replay_panda_actions.py` (new).
- Geometry instrument: `mimicgen/scripts/measure_gripper_geometry.py` (new).
- Runtime: robosuite 1.5.2 / mujoco 3.3.7 / numpy 1.26.4, `.venv` in the repo root.

Why this screen is meaningful: the source dataset's controller is `OSC_POSE` with
`input_type: absolute, input_ref_frame: world`, so every recorded action is
`[target_eef_pos(3), target_eef_axisangle(3), gripper_cmd(1)]` — a fully embodiment-independent
command. Replaying it verbatim isolates exactly two things: whether the arm can track the
trajectory, and whether the gripper can hold the nut the way Panda's does.

---

## 1. Result (50 demos each)

`stock` = the source's own controller config (OSC kp 150) and stock MuJoCo contact parameters.
`tuned` = the per-row config in the last column. Full protocol in §2.

| Robot | Gripper | Parallel? | Stroke | Stock | **Tuned** | Tuned config |
|---|---|---|---|---:|---:|---|
| IIWA | PandaGripper | yes | 79 mm | 60% | **100%** | kp300 fr3 tor100 |
| IIWA | **YamGripper** | yes | 79 mm | 6% | **100%** | kp500 fr5 tor100 gkp3000 |
| IIWA | Robotiq85Gripper | no (4-bar) | 85 mm | 0% | **100%** | kp500 fr3 tor100 |
| IIWA | **RobotiqHandEGripper** | yes | 50 mm | 6% | **98%** | kp300 fr3 tor100 |
| IIWA | **WSG50Gripper** | yes | 110 mm | 6% | **96%** | kp300 fr3 tor100 |
| IIWA | **OnRobotRG2Gripper** | yes* | 100 mm | 6% | **96%** | kp300 fr3 tor100 |
| IIWA | Robotiq140Gripper | no (4-bar) | 140 mm | 24% | **92%** | kp500 fr3 tor100 cap0.34 |
| UR5e | PandaGripper | yes | 79 mm | 76% | **100%** | kp300 fr3 tor100 |
| UR5e | **YamGripper** | yes | 79 mm | 4% | **100%** | kp500 fr5 tor100 gkp3000 |
| UR5e | **RobotiqHandEGripper** | yes | 50 mm | 4% | **100%** | kp500 fr3 tor100 |
| UR5e | **OnRobotRG2Gripper** | yes* | 100 mm | 4% | **100%** | kp300 fr3 tor100 |
| UR5e | Robotiq85Gripper | no (4-bar) | 85 mm | 0% | **100%** | kp300 fr3 tor100 |
| UR5e | **WSG50Gripper** | yes | 110 mm | 8% | **96%** | kp300 fr3 tor100 cap0.28 |
| UR5e | Robotiq140Gripper | no (4-bar) | 140 mm | 0% | **96%** | kp300 fr3 tor100 cap0.34 |
| Panda | PandaGripper (reference) | yes | 79 mm | 100% | 98% | kp300 fr3 tor100 |

Bold = newly added or newly fixed in this branch. `yes*` = RG2 is modelled as an equivalent pure
slider rather than its real 2-link parallelogram (see §3).

**Recommendation for data generation.** Any of YamGripper / RobotiqHandEGripper /
OnRobotRG2Gripper on either arm; WSG50Gripper is one point behind. Hand-E and RG2 are the two
that are genuinely common on both IIWA and UR5e in the real world; YamGripper is the one that
matches the lab's own hardware. Robotiq85/140 also score well but are four-bar linkages, not
parallel jaws — their jaw angle changes with opening, so a policy trained on them does not
transfer to a true parallel gripper.

---

## 2. Protocol

Every number above comes from the same harness and the same 50 source demos:

```bash
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.replay_panda_actions \
  --source /home/jw/datasets/nutassembly-21view-matched/cross_embodiment/Panda_source_199.hdf5 \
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
over the episode), `lift` (max rise of the nut), `grasp` (steps with a detected grasp).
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

## 3. Grippers added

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

## 4. Model bugs found and fixed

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

## 5. Tuning: what worked, what didn't

Ablation on 50 demos. `A` = stock, then knobs added one at a time; `full` = the tuned row.

| Config | UR5e + Robotiq85 | IIWA + Robotiq140 | IIWA + Yam¹ | UR5e + Yam¹ |
|---|---:|---:|---:|---:|
| A stock | 0% | 24% | 2% | 2% |
| B `+ hold-steps 20` | 10% | 20% | 4% | 6% |
| C `+ osc-kp` | 14% | 4% | 2% | 2% |
| D `+ friction-scale 3` | 30% | 10% | 38% | 56% |
| E `+ torsion-scale 100` | 54% | 4% | 16% | 46% |
| **full (D and E together)** | **100%** | **76%** | **82%** | **88%** |

¹ measured before the Yam pad was retargeted to the blade tip (§4 bug 3); both reach 100% after.

### Worked

- **`--friction-scale 3` together with `--torsion-scale 100`.** Neither alone is enough — each
  on its own is often *worse* than stock — but together they are the difference between ~10% and
  ~100%. `--torsion-scale` also forces `condim=6` on the pads; MuJoCo's default `condim=3` has no
  torsional or rolling friction at all, so the nut pivots freely about the grip axis and its ring
  ends up rotated off the peg by drop time. Sliding friction alone lets it slip out; torsional
  friction alone with a slippery pad has nothing to bite on.
- **`--osc-kp` 300–500** (source value is 150). Consistently +10–20 points, and it is the
  knob that most directly moves `track_err`. 300 for most, 500 for Yam and for
  IIWA + Robotiq140. Above ~700 it degrades again.
- **`--hold-steps 20`.** Small on its own (+2–10) but it composes: the insert needs a moment to
  seat before `_check_success()` is read. Applied uniformly to every row in §1, including the
  Panda reference, so the comparison is fair.
- **`--open-cap`** for jaws wider than Panda's, i.e. Robotiq140 (140 mm → cap 0.3438) and
  WSG-50 on UR5e (110 mm → cap 0.28). IIWA + Robotiq140: 76% → 92%. A gripper action is a *rate*
  command, not a width, so a held `-1` saturates at each gripper's own native opening; capping
  pins it at Panda's ~79 mm. Measured at runtime by driving `format_action` to both extremes, so
  it needs no per-gripper sign convention.
- **Retargeting the Yam pad box to the blade tip** (x 0.031 → 0.040, pad 40×34 mm → 22×22 mm,
  matching Panda's compact contact patch): IIWA 88% → 100%, UR5e 92% → 100%.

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
  jaws grab the nut before both sides make contact and knock it out of position.
- **`--torsion-scale` magnitude.** 30 / 100 / 300 are within noise of each other, and
  `--condim 6` with no torsion scaling at all scores the same. What matters is *enabling*
  torsional contact, not how much.
- **`--damping-ratio 2`** on the OSC: no change (Panda + Yam 55% either way, n=20). Dropped.
- **`--force-scale` on top of an already-tuned config** can be actively destructive, not just
  neutral: Panda + WSG-50 drops from 50% to **6%** with `--force-scale 3`.

---

## 6. Reproducing

```bash
# one config
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.replay_panda_actions \
  --source <Panda_source_199.hdf5> --robot UR5e --gripper RobotiqHandEGripper --n 50 \
  --osc-kp 500 --friction-scale 3 --torsion-scale 100 --hold-steps 20 \
  --json outputs/gripper_replay/foo.json

# a sweep: one "<tag>|<extra args>" per line
N=50 PAR=16 mimicgen/scripts/run_gripper_sweep.sh <jobs.txt>   # writes outputs/gripper_replay/

# geometry check for a new gripper (do this before any replay run)
MUJOCO_GL=egl .venv/bin/python -m mimicgen.scripts.measure_gripper_geometry PandaGripper <NewGripper>
```

Checklist for adding another gripper, in the order that catches problems soonest:

1. `measure_gripper_geometry`: closing axis == `x`, jaw width at open == the real stroke, jaw
   width at closed ≈ 0, pad centre in the site frame ≈ `[0, 0, 0]`.
2. `R_site_in_flange` must equal `Rz(-90°)`, like every stock robosuite gripper (bug 5).
3. Replay 10 demos on Panda: `align` < 0.002 m / 1° and `track_err` ≈ 0.011.
4. Replay 10 demos on IIWA: `track_err` must still be ≈ 0.012, not ≈ 0.030.
5. Only then tune: `--osc-kp 300 --friction-scale 3 --torsion-scale 100 --hold-steps 20`, plus
   `--open-cap` if the stroke is wider than Panda's 79 mm.

## 7. Known limits

- `measure_gripper_geometry` cannot load `Robotiq85Gripper` / `Robotiq140Gripper` standalone
  (their XMLs declare duplicate mesh names, which only survives because robosuite merges them
  into a larger model). Their strokes in §1 are datasheet values, not measured.
- One task (`NutAssemblySquare`) and one source dataset. The friction/torsion recipe is tuned
  against a thin-handled nut with a peg insert; a different object class may need a different
  balance.
- `--hold-steps` changes the success *measurement*, not the physics. It is applied identically to
  every row including the Panda reference, but any comparison against numbers produced elsewhere
  must use the same value.
- Palm/housing geometry on YamGripper, WSG-50 and RG2 is visual-only, so those bodies cannot
  collide with the scene. Fine for this task, where nothing but the fingers approaches the nut.
