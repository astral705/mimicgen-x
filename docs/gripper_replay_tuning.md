# Cross-Embodiment Replay Tuning

Current results use the original CPGen D1 source files, paired object placement,
TCP alignment, and the same replay warmup for every candidate:

```text
warmup_interp=20
warmup_hold=20
hold_steps=20
grip_kp=native
```

The rates below are n=50 replay measurements on `demo_0` through `demo_49`.
They are replay success rates, not final MimicGen generation rates.

| Task | Robot / gripper | OSC kp | Friction | Torsion | Force | Open cap | Success |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| StackThree | IIWA / Robotiq85 | 300 | 3 | 300 | 1 | 0.30 | 39/50 (78%) |
| ThreePieceAssembly | IIWA / Robotiq85 | 300 | 0.25 | 1000 | 1 | 0.30 | 39/50 (78%) |
| StackThree | UR5e / HandE | 600 | 0.25 | 16 | 1 | none | 32/50 (64%) |
| ThreePieceAssembly | UR5e / HandE | 600 | 1 | 1 | 1 | none | 48/50 (96%) |

Recommended command arguments:

```text
IIWA + Robotiq85, StackThree:
--osc-kp 300 --friction-scale 3 --torsion-scale 300 --open-cap 0.30

IIWA + Robotiq85, ThreePieceAssembly:
--osc-kp 300 --friction-scale 0.25 --torsion-scale 1000 --open-cap 0.30

UR5e + HandE, StackThree:
--osc-kp 600 --friction-scale 0.25 --torsion-scale 16

UR5e + HandE, ThreePieceAssembly:
--osc-kp 600 --friction-scale 1 --torsion-scale 1
```

The confirmed sweep outputs are stored under:

```text
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/linear_sweep_n50_confirm/
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/linear_sweep_n50_expanded_confirm/
```

The later interaction sweep showed that combining low sliding friction with high
torsional friction is beneficial for ThreePiece-IIWA, and combining low sliding
friction with higher torsional friction is beneficial for StackThree-UR5e. The
current four-task aggregate is 158/200 (79%). Combination outputs are stored under:

```text
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/linear_combo_n50_confirm/
```

## Measurement Record

The expanded single-parameter search used n=10 as a screening pass:

| Task / embodiment | Candidate | n=10 result |
| --- | --- | ---: |
| ThreePieceAssembly / IIWA | friction 0.25, torsion 300 | 8/10 (80%) |
| ThreePieceAssembly / IIWA | friction 0.5, torsion 300 | 8/10 (80%) |
| ThreePieceAssembly / IIWA | torsion 1000 | 8/10 (80%) |
| StackThree / UR5e | friction 0.1, torsion 1 | 4/10 (40%) |
| StackThree / UR5e | friction 0.25, torsion 1 | 4/10 (40%) |
| StackThree / UR5e | torsion 16 | 4/10 (40%) |
| StackThree / UR5e | force 2 | 4/10 (40%) |

The n=50 combination confirmations used the same first 50 demos as the baseline:

| Task / embodiment | Candidate | n=50 result |
| --- | --- | ---: |
| ThreePieceAssembly / IIWA | friction 0.25, torsion 1000 | 39/50 (78%) |
| ThreePieceAssembly / IIWA | friction 0.5, torsion 1000 | 39/50 (78%) |
| ThreePieceAssembly / IIWA | friction 0.25, torsion 600 | 36/50 (72%) |
| StackThree / UR5e | friction 0.25, torsion 16 | 32/50 (64%) |
| StackThree / UR5e | friction 0.25, torsion 1, force 2 | 30/50 (60%) |
| StackThree / UR5e | friction 0.25, torsion 1, force 4 | 27/50 (54%) |

The selected four-task aggregate is **158/200 = 79%**. All measurements used
`grip_kp=native`; grip actuator kp, mass, and damping overrides did not beat the
selected configurations.

## Coffee (official 10-demo diagnostic)

The official MimicGen Coffee source was downloaded from
`amandlek/mimicgen_datasets/source/coffee.hdf5`. It contains 10 demos, so the
Coffee numbers below cover the complete source dataset. Actions were converted
from delta to absolute pose before replay.

| Robot / gripper | Candidate | Success |
| --- | --- | ---: |
| IIWA / Robotiq85 | `OSC kp=300`, friction=0.5, torsion=1, no open cap | **10/10 (100%)** |
| IIWA / Robotiq85 | `OSC kp=300`, friction=1, torsion=1, no open cap | **10/10 (100%)** |
| IIWA / Robotiq85 | same, warmup 50/50 | **10/10 (100%)** |
| UR5e / HandE | best tested (`force=4`) | 1/10 (10%) |

Coffee's best IIWA configuration is:

```text
--osc-kp 300 --friction-scale 0.5 --torsion-scale 1
```

Use no `--open-cap`, native `grip_kp`, TCP alignment, and the standard 20/20
warmup. The equivalent friction=1 configuration is tied at 100%. Reusing the
high-torsion Robotiq85 profile from the assembly tasks reduced Coffee to 0--20%,
so Coffee needs its own gripper-physics profile. Coffee replay files are under:

```text
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/mimicgen_source/coffee_tuning_n10/
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/mimicgen_source/coffee_tuning_expanded_n10/
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/mimicgen_source/coffee_tuning_final_n10/
```

## Coffee CPGen D1 (authoritative)

The CPGen Coffee D1 RGB source contains 1000 demos. It was converted to a
replay-compatible absolute-action copy at:

```text
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/generated/coffee_d1_complete.hdf5
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/prepared/coffee_d1_absolute.hdf5
```

For UR5e + HandE, the 15-demo trend sweep covered 52 candidates. The dominant
trend was gripper force: `force_scale=8` gave 15/15, while force 0.25--2 gave
0/15 and force 4 gave 4/15. Standalone OSC kp, damping, friction, torsion,
mass, grip-kp, TCP, and warmup changes did not improve the baseline. The
combination sweep then found:

| Candidate | 15-demo result |
| --- | ---: |
| force 6, 7, 8, 10, 16 | 15/15 (100%) each |
| force 12 | 14/15 (93%) |
| force 8 + friction 0.25, 0.5, 2 | 15/15 (100%) each |
| force 8 + explicit torsion 0.25--64 | 0/15 (0%) |
| force 8 + OSC kp 300--1000 | 15/15 (100%) each |
| force 8 + damping 0.5/1.5 | 15/15 (100%) each |

The final 50-demo confirmation on demos 0--49 was:

| Candidate | Success |
| --- | ---: |
| `force_scale=6`, native friction/torsion | **50/50 (100%)** |
| `force_scale=8`, native friction/torsion | **50/50 (100%)** |
| `force_scale=10`, native friction/torsion | **50/50 (100%)** |
| `force_scale=8`, friction=0.25 | **50/50 (100%)** |
| `force_scale=8`, friction=2 | **50/50 (100%)** |

Recommended CPGen Coffee UR5e configuration:

```text
--tcp-align --osc-kp 600 --force-scale 8
--warmup-interp 20 --warmup-hold 20 --hold-steps 20
```

### Latest Validated Configuration

The currently selected Coffee CPGen UR5e + HandE replay configuration is:

```text
robot=UR5e
gripper=RobotiqHandEGripper
osc_kp=600
force_scale=8
friction_scale=native
torsion_scale=native
grip_kp=native
open_cap=none
tcp_align=true
warmup_interp=20
warmup_hold=20
hold_steps=20
```

It achieved **50/50 = 100% replay success** on CPGen Coffee D1 demos
`demo_0`--`demo_49`. The other validated force values were also 100% on this
50-demo set (`force_scale=6` and `10`), so force 8 is the selected midpoint.

Keep native HandE friction/torsion, native `grip_kp`, and no `open_cap`.
Explicitly overriding torsion forces a torsional/rolling friction model and
caused 0/15 in the combination test. Detailed outputs are under:

```text
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/coffee_ur5e_trend15/
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/coffee_ur5e_combo15/
/inspire/hdd2/project/liu-ming-huan/public/jgtian/dataset/cpgen/cross_embodiment/coffee_ur5e_final50/
```
