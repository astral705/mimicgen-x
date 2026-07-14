# MimicGen-X

MimicGen-X generates cross-embodiment demonstrations and renders cross-view observations.

## Merge Scope

This repository starts from `Hwangye/mimicgen@cross-embodiment`, which keeps the
MimicGen task, data-generation, and paired source-demo workflow intact. The
cross-view functionality is a minimal extraction from `Ericonaldo/cpgen@tst`:

- Sampled third-person cameras are added to MuJoCo XML at replay time.
- Dataset states can be replayed with multi-view RGB observations, camera matrices,
  and TCP image projections.
- CPGen's NeRF, motion-planning, real-robot, and experiment-management subsystems
  are intentionally excluded.

All simulator-facing code targets robosuite 1.5.2 only. The previous robosuite
1.4 `SingleArmEnv` path and controller fallbacks are not supported.

## Runtime

The supported simulation environment is `robosuite==1.5.2`, `mujoco==3.3.7`, and `numpy==1.26.4`.

Install with:

```bash
python -m pip install -e .
```

Cross-view HDF5 rendering additionally requires a robomimic installation compatible with the dataset format.

## Validation

The runtime was verified with `robosuite==1.5.2`, `mujoco==3.3.7`, and
`numpy==1.26.4`. On a NutAssemblySquare HDF5 trajectory, the validation loaded
the recorded model XML and states, added third-person cameras, rendered non-empty
offscreen RGB frames, and projected the TCP into the rendered image. Source HDF5
files were opened read-only; validation artifacts were written only under `/tmp`.
