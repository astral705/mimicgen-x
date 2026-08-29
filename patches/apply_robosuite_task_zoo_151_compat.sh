#!/usr/bin/env bash
# Makes the pinned robosuite_task_zoo commit (see docs/introduction/installation.md) work
# against robosuite 1.5.2. Run once, right after:
#   uv pip install --no-deps git+https://github.com/ARISE-Initiative/robosuite-task-zoo@74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
#
# Two independent problems, both against the same pinned commit:
#   1. Its setup.py doesn't ship non-.py assets (XML/mesh), so the installed wheel is missing
#      e.g. models/kitchen/stove.xml. Fetched here from the same pinned commit via a shallow clone.
#   2. Its environments/manipulation/{kitchen,hammer_place}.py were written against robosuite
#      ~1.4: `mount_types=` was renamed/folded away, and `robot.ee_force`/`robot.ee_torque` went
#      from a flat vector to a per-arm dict. Fixed by patches/robosuite_task_zoo_151_compat.patch.
#      (tool_use.py/multitask_kitchen.py have the same issues but mimicgen never instantiates
#      those envs, so they're left alone -- see mimicgen/envs/robosuite/kitchen.py's own
#      SingleArmEnv/single_arm_env shim in single_arm_env_mg.py for the *import*-time half of
#      this, which affects all four files and is fixed in mimicgen's own source, not here.)
set -euo pipefail

PIN=74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"

PKG_DIR="$("$PY" -c 'import robosuite_task_zoo, os; print(os.path.dirname(robosuite_task_zoo.__file__))')"
echo "robosuite_task_zoo installed at: $PKG_DIR"

echo "[1/2] applying $ROOT/patches/robosuite_task_zoo_151_compat.patch"
patch -p1 -d "$PKG_DIR/.." -N < "$ROOT/patches/robosuite_task_zoo_151_compat.patch" \
    || echo "  (already applied or hunks failed -- check by hand if this isn't a re-run)"

echo "[2/2] fetching missing assets (XML/mesh) from the pinned commit"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone --quiet --depth 1 https://github.com/ARISE-Initiative/robosuite-task-zoo "$TMP/src"
git -C "$TMP/src" fetch --quiet --depth 1 origin "$PIN"
git -C "$TMP/src" checkout --quiet "$PIN"
for task_dir in kitchen hammer_place; do
    find "$TMP/src/robosuite_task_zoo/models/$task_dir" -type f ! -name "*.py" ! -name "*~" \
      | while read -r f; do
        rel="${f#"$TMP"/src/robosuite_task_zoo/}"
        mkdir -p "$PKG_DIR/$(dirname "$rel")"
        cp "$f" "$PKG_DIR/$rel"
    done
done

echo "done. verify with:"
echo "  $PY -c \"import mimicgen, robosuite; e=robosuite.make('Kitchen_D0', robots=['Panda'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, use_object_obs=True, ignore_done=True); e.reset(); print('OK')\""
