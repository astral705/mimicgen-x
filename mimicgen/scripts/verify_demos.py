"""External open-loop verification (replaces the in-repo MG_OPENLOOP_VERIFY hook): iterate over a
generated demo.hdf5, replay each demo from its initial state, and report which demos pass.

Modes (matching the final training-data semantics):
  --mode abs    replay anchored to recorded absolute target poses (datagen_info/target_pose):
                action_t = target_pose_to_action(recorded_target_t) computed on the LIVE state.
  --mode delta  raw recorded delta actions (strict legacy gate; drifts over long horizons).
  --gate 2      additionally require a warmstart-perturbed replay to succeed (default); 1 = single.

Physics and frame premise: taken from the dataset's own run metadata (mimicgen/utils/run_meta.py), so the
replay steps the same world the data was generated in. --fric/--torsion override it, and are the
only option for datasets generated before that metadata existed -- there the premise has to come
from the run log, and a mismatch is silent.

Output: one line per demo `VERIFY <demo_key> PASS|FAIL`, plus a summary. Exit 0 always.

Usage:
  python verify_demos.py --file <round>/demo.hdf5 --mode abs --gate 2
"""
import argparse, json, os
import h5py
import numpy as np
import robosuite
import mimicgen  # registers Square_D0 and the other MimicGen tasks
from mimicgen.env_interfaces.base import make_interface
from mimicgen.utils import file_utils as MG_FileUtils
from mimicgen.utils import grip_physics as GripPhysics
from mimicgen.utils import run_meta as MG_RunMeta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--mode', choices=['abs', 'delta'], default='abs')
    ap.add_argument('--gate', choices=['1', '2'], default='2')
    ap.add_argument('--fric', type=float, default=None,
                    help='override the recorded friction scale (needed for pre-run_meta datasets)')
    ap.add_argument('--torsion', type=float, default=None,
                    help='override the recorded torsion scale (needed for pre-run_meta datasets)')
    args = ap.parse_args()

    f = h5py.File(args.file, 'r')
    ea = json.loads(f['data'].attrs['env_args'])

    # Physics premise: prefer what the dataset recorded, fall back to the CLI. Rebuilding from
    # env_args alone would give a *different* physical world than generation used, with no error.
    meta = MG_RunMeta.from_hdf5(f)
    spec = GripPhysics.normalize((meta or {}).get('physics'))
    if args.fric is not None:
        spec['friction_scale'] = args.fric
    if args.torsion is not None:
        spec['torsion_scale'] = args.torsion
    if meta is None and (args.fric is None and args.torsion is None):
        print('WARNING: no run metadata in this dataset and no --fric/--torsion given; '
              'replaying against stock physics, which may not be what generated it.')
    if meta is not None:
        MG_RunMeta.check_tcp_offsets(meta)
    print('[VERIFY] physics: {}'.format(GripPhysics.describe(spec)))

    # Frame premise. datagen_info/target_pose is written in whichever frame datagen reasoned in,
    # so replaying it through an interface built under a different MG_TCP_ALIGN silently replays
    # a trajectory offset by the gripper's TCP offset. Set the env var to match the dataset
    # before the env interface is constructed (the interface caches its transform on first use).
    if meta is not None:
        tcp_enabled = bool((meta.get('tcp_align') or {}).get('enabled'))
        os.environ['MG_TCP_ALIGN'] = '1' if tcp_enabled else '0'
        print('[VERIFY] tcp_align: {} (from dataset)'.format(tcp_enabled))
    else:
        # pre-run_meta dataset: leave the ambient env var alone, it is all the caller has
        print('[VERIFY] tcp_align: {} (from environment; dataset does not record it)'.format(
            os.environ.get('MG_TCP_ALIGN', '0')))
    env = robosuite.make(env_name=ea['env_name'], robots=ea['env_kwargs']['robots'],
                         gripper_types=ea['env_kwargs'].get('gripper_types'),
                         controller_configs=ea['env_kwargs']['controller_configs'],
                         has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                         use_object_obs=True, ignore_done=True, control_freq=20,
                         initialization_noise=None, hard_reset=False)
    env.reset()
    GripPhysics.apply(env, spec)
    # resolve the env-interface class from the dataset itself, like generate_dataset.py does,
    # instead of assuming NutAssemblySquare
    env_interface_name, env_interface_type = MG_FileUtils.get_env_interface_info_from_dataset(
        dataset_path=args.file, demo_keys=list(f['data'].keys()))
    intf = make_interface(name=env_interface_name, interface_type=env_interface_type, env=env)

    def replay(d, perturb):
        env.reset()
        env.sim.set_state_from_flattened(d['states'][0])
        env.sim.data.qvel[:] = 0
        if perturb:
            env.sim.data.qacc_warmstart[:] = 0
        env.sim.forward()
        acts = d['actions'][:]
        if args.mode == 'abs':
            tps = d['datagen_info/target_pose'][:]
            for t in range(len(acts)):
                pa = intf.target_pose_to_action(target_pose=tps[t])
                env.step(np.concatenate([pa, acts[t, -1:]]))
        else:
            for a in acts:
                env.step(a)
        return bool(env._check_success())

    n_pass = 0
    dks = sorted(f['data'].keys(), key=lambda x: int(x.split('_')[1]))
    for dk in dks:
        d = f['data/' + dk]
        ok = replay(d, perturb=False)
        if ok and args.gate == '2':
            ok = replay(d, perturb=True)
        n_pass += int(ok)
        print('VERIFY %s %s' % (dk, 'PASS' if ok else 'FAIL'), flush=True)
    print('VERIFY_SUMMARY %d/%d pass (mode=%s gate=%s)' % (n_pass, len(dks), args.mode, args.gate), flush=True)
    env.close(); f.close()


if __name__ == '__main__':
    main()
