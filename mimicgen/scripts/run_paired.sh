#!/bin/bash
# Minimal paired-transfer driver: iterate over the source dataset, generate one verified demo per
# source demonstration, until complete.
#
#   1) orchestrate_paired.py  — loops over all source demos; each round generates the missing ones
#                               (MG_FIX_PLACEMENT pairing) and escalates speed/physics tiers for
#                               the stubborn tail
#   2) verify_demos.py        — called internally per round: replays every generated demo
#                               (anchored to recorded absolute targets, + warmstart-perturbed
#                               pass) and only verified demos are accepted
#
# Prereqs: a prepared source hdf5 (prepare_src_dataset.py; env_args must carry the intended
# controller with control_delta=true) and its _x2/_x4 time-dilated variants.
#
# Usage: ./run_paired.sh <Robot> <Gripper> [fric] [torsion]
#   e.g. ./run_paired.sh UR5e Robotiq85Gripper 3.0 100
set -uo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONUNBUFFERED=1

ROBOT=${1:?robot}; GRIPPER=${2:?gripper}
FRIC=${3:-3.0}; TORSION=${4:-100}
LO=$(echo "$ROBOT" | tr 'A-Z' 'a-z')

python mimicgen/scripts/orchestrate_paired.py \
  --robot "$ROBOT" --gripper "$GRIPPER" \
  --acc "datasets/${LO}_paired_raw.hdf5" \
  --fric "$FRIC" --torsion "$TORSION"

# standalone re-check of the final accumulator (optional):
python mimicgen/scripts/verify_demos.py --file "datasets/${LO}_paired_raw.hdf5" \
  --mode abs --gate 2 --fric "$FRIC" --torsion "$TORSION" | tail -1
