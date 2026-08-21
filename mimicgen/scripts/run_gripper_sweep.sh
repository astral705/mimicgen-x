#!/usr/bin/env bash
# Usage: [N=50] [PAR=16] [SRC=...] run_gripper_sweep.sh <jobs_file>   -- one "<tag>|<extra args>" per line
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC=${SRC:-/path/to/datasets/nutassembly-21view-matched/cross_embodiment/Panda_source_199.hdf5}
OUT=$ROOT/outputs/gripper_replay
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
N=${N:-50}
PAR=${PAR:-8}
run_one() {
  tag="${1%%|*}"; rest="${1#*|}"
  $ROOT/.venv/bin/python -m mimicgen.scripts.replay_panda_actions \
      --source "$SRC" --n "$N" --label "$tag" --json "$OUT/$tag.json" $rest \
      > "$OUT/$tag.log" 2>&1
  echo "$(grep -h '^RESULT' "$OUT/$tag.log" | tail -1)  [$tag]"
}
export -f run_one; export ROOT SRC OUT N
grep -v '^\s*#' "$1" | grep -v '^\s*$' | xargs -d'\n' -P "$PAR" -I{} bash -c 'run_one "$@"' _ {}
