"""Orchestrate multi-round paired generation until every Panda source demo has a target-robot
counterpart. Zero repo changes: rounds are plain generate_dataset runs; missing demos are
selected via robomimic filter_key masks written into the source files; stubborn demos escalate
to x2 / x4 time-dilated sources. Kept demos accumulate into --acc (one group per SOURCE name).

Usage:
  python orchestrate_paired.py --robot UR5e --gripper Robotiq85Gripper \
      --acc /data/yrhuang/mimicgen/datasets/ur5e_paired_raw.hdf5 --fric 3.0
"""
import argparse, json, os, subprocess, sys
import h5py
import numpy as np

MG = os.environ.get('MG_ROOT', '/data/yrhuang/mimicgen')
SRC_BASE = os.environ.get('MG_SRC_BASE', MG + '/datasets/source/cpgen_prepared_199abs_settle{sfx}.hdf5')
TEMPLATE_CFG = os.environ.get('MG_TEMPLATE_CFG', MG + '/robot_configs/paired_full_kp500.json')
N_SRC = int(os.environ.get('MG_N_SRC', '199'))

# Escalation schedule, looped until complete: each stage = (source_suffix, passes,
# friction_scale, verify_gate). Later stages relax physics/gate for the stubborn tail;
# every kept demo records its (sfx, fric, gate) tier in attrs.
STAGES = [
    ('',    4, None, '2'),   # None -> args.fric
    ('_zup10', 3, None, '2'),     # +10mm carry clearance (contact-blocked insert band)
    ('_x2', 4, None, '2'),
    ('_zup10_x2', 3, None, '2'),
    ('_x4', 2, None, '2'),
    ('_x2', 2, 5.0,  '2'),
    ('_x2', 2, None, '1'),   # last resorts: single gate (tagged)
    ('_x4', 2, 5.0,  '1'),
]
MAX_MEGA_LOOPS = 6


def run_round(args, rnd_i, sfx, missing, fric, gate):
    # per-robot private copy of the source (two orchestrators writing masks into the same
    # file collide on the HDF5 lock)
    base = SRC_BASE.format(sfx=sfx)
    src = base.replace('.hdf5', '_%s.hdf5' % args.robot.lower())
    if not os.path.exists(src):
        import shutil
        shutil.copy(base, src)
    key = 'orch_%s_r%d' % (args.robot.lower(), rnd_i)
    with h5py.File(src, 'r+') as f:
        if 'mask' not in f:
            f.create_group('mask')
        if key in f['mask']:
            del f['mask'][key]
        f['mask'].create_dataset(key, data=np.array(sorted(missing, key=lambda x: int(x.split('_')[1])), dtype='S'))
    cfg = json.load(open(TEMPLATE_CFG))
    cfg['experiment']['name'] = key
    cfg['experiment']['task']['robot'] = args.robot
    cfg['experiment']['task']['gripper'] = args.gripper
    cfg['experiment']['source']['dataset_path'] = src
    cfg['experiment']['source']['filter_key'] = key
    cfg['experiment']['source']['n'] = None
    cfg['experiment']['generation']['path'] = MG + '/datasets/orch_%s' % args.robot.lower()
    cfg['experiment']['generation']['num_trials'] = len(missing)
    cfg['experiment']['generation']['guarantee'] = False
    cfg['experiment']['max_num_failures'] = 0
    cfg_path = MG + ('/robot_configs/%s.json' % key)
    json.dump(cfg, open(cfg_path, 'w'), indent=4)
    env = dict(os.environ)
    # kp500/damping/control_delta are baked into the source env_args; verification is external.
    env.update(MUJOCO_GL='egl', PYTHONUNBUFFERED='1',
               MG_FIX_PLACEMENT='1', MG_GRIP_FRICTION_SCALE=str(fric),
               MG_GRIP_TORSION_SCALE=str(args.torsion))
    r = subprocess.run([sys.executable, MG + '/mimicgen/scripts/generate_dataset.py',
                        '--config', cfg_path, '--auto-remove-exp'],
                       env=env, capture_output=True, text=True, timeout=6 * 3600)
    out = MG + '/datasets/orch_%s/%s/demo.hdf5' % (args.robot.lower(), key)
    # EXTERNAL VERIFICATION (was the in-repo MG_OPENLOOP_VERIFY hook): replay every generated
    # demo (abs-anchored + warmstart-perturbed per gate); merge only PASS demos.
    passed = set()
    if os.path.exists(out):
        v = subprocess.run([sys.executable, MG + '/mimicgen/scripts/verify_demos.py',
                            '--file', out, '--mode', 'abs', '--gate', gate,
                            '--fric', str(fric), '--torsion', str(args.torsion)],
                           env=env, capture_output=True, text=True, timeout=4 * 3600)
        for line in v.stdout.splitlines():
            if line.startswith('VERIFY ') and line.endswith(' PASS'):
                passed.add(line.split()[1])
    got = []
    # src_demo_labels store SUBSET-RELATIVE indices (e.g. b'[13]'); map back to true source
    # names via the numerically-sorted missing list (robomimic sorts demo_keys numerically,
    # matching our mask order).
    import re
    subset = sorted(missing, key=lambda x: int(x.split('_')[1]))
    if os.path.exists(out):
        with h5py.File(out, 'r') as fi, h5py.File(args.acc, 'a') as fo:
            if 'data' not in fo:
                fo.create_group('data')
                fo['data'].attrs['env_args'] = fi['data'].attrs['env_args']
            for dk in fi['data']:
                if dk not in passed:
                    continue
                lbl = fi['data/' + dk + '/src_demo_labels'][0]
                lbl = lbl.decode() if isinstance(lbl, bytes) else str(lbl)
                m = re.findall(r'\d+', lbl)
                assert m, 'unparseable src label %r' % lbl
                src_name = subset[int(m[0])]
                if src_name in fo['data']:
                    continue
                fi.copy('data/' + dk, fo['data'], name=src_name)
                fo['data/' + src_name].attrs['gen_source_sfx'] = sfx
                fo['data/' + src_name].attrs['gen_fric'] = fric
                fo['data/' + src_name].attrs['gen_gate'] = gate
                got.append(src_name)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', required=True)
    ap.add_argument('--gripper', required=True)
    ap.add_argument('--acc', required=True)
    ap.add_argument('--fric', type=float, default=3.0)
    ap.add_argument('--torsion', type=float, default=100.0)
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.acc):
        with h5py.File(args.acc, 'r') as f:
            done = set(f['data'].keys()) if 'data' in f else set()
    all_src = set('demo_%d' % i for i in range(N_SRC))
    rnd_i = 0
    for mega in range(MAX_MEGA_LOOPS):
        for sfx, passes, fric, gate in STAGES:
            fric = args.fric if fric is None else fric
            for p in range(passes):
                missing = sorted(all_src - done, key=lambda x: int(x.split('_')[1]))
                if not missing:
                    break
                rnd_i += 1
                print('[orch %s] mega%d round %d (src%s fric%.1f gate%s pass %d): missing %d' % (
                    args.robot, mega + 1, rnd_i, sfx or '_x1', fric, gate, p + 1, len(missing)), flush=True)
                got = run_round(args, rnd_i, sfx, missing, fric, gate)
                done |= set(got)
                print('[orch %s] round %d got %d -> total %d/%d' % (args.robot, rnd_i, len(got), len(done), N_SRC), flush=True)
            if not (all_src - done):
                break
        if not (all_src - done):
            break
    missing = sorted(all_src - done, key=lambda x: int(x.split('_')[1]))
    print('[orch %s] FINISHED: %d/%d complete. missing: %s' % (args.robot, len(done), N_SRC, ','.join(missing) or 'NONE'), flush=True)


if __name__ == '__main__':
    main()
