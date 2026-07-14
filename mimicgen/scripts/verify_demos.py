"""External open-loop verification (replaces the in-repo MG_OPENLOOP_VERIFY hook): iterate over a
generated demo.hdf5, replay each demo from its initial state, and report which demos pass.

Modes (matching the final training-data semantics):
  --mode abs    replay anchored to recorded absolute target poses (datagen_info/target_pose):
                action_t = target_pose_to_action(recorded_target_t) computed on the LIVE state.
  --mode delta  raw recorded delta actions (strict legacy gate; drifts over long horizons).
  --gate 2      additionally require a warmstart-perturbed replay to succeed (default); 1 = single.

Physics premise (gripper friction/torsion/condim) is applied from CLI args — must match generation.

Output: one line per demo `VERIFY <demo_key> PASS|FAIL`, plus a summary. Exit 0 always.

Usage:
  python verify_demos.py --file <round>/demo.hdf5 --mode abs --gate 2 \
      --fric 3.0 --torsion 100 [--robot UR5e]
"""
import argparse, json
import h5py
import numpy as np
import robosuite
import mimicgen  # registers Square_D0
from mimicgen.env_interfaces.robosuite import MG_Square


def apply_grip_physics(sim, fric, torsion):
    n = 0
    for i in range(sim.model.ngeom):
        gn = sim.model.geom_id2name(i)
        if gn and 'gripper' in gn and ('finger' in gn or 'pad' in gn or 'tip' in gn):
            sim.model.geom_friction[i, 0] *= fric
            sim.model.geom_friction[i, 1] *= torsion
            sim.model.geom_friction[i, 2] *= torsion
            if torsion != 1.0:
                sim.model.geom_condim[i] = 6
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file', required=True)
    ap.add_argument('--mode', choices=['abs', 'delta'], default='abs')
    ap.add_argument('--gate', choices=['1', '2'], default='2')
    ap.add_argument('--fric', type=float, default=1.0)
    ap.add_argument('--torsion', type=float, default=1.0)
    args = ap.parse_args()

    f = h5py.File(args.file, 'r')
    ea = json.loads(f['data'].attrs['env_args'])
    env = robosuite.make(env_name=ea['env_name'], robots=ea['env_kwargs']['robots'],
                         gripper_types=ea['env_kwargs'].get('gripper_types'),
                         controller_configs=ea['env_kwargs']['controller_configs'],
                         has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                         use_object_obs=True, ignore_done=True, control_freq=20,
                         initialization_noise=None, hard_reset=False)
    env.reset()
    apply_grip_physics(env.sim, args.fric, args.torsion)
    intf = MG_Square(env)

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
