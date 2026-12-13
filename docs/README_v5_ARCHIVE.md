# Hall thruster multiphysics framework v0.5

Native full-angle cylindrical `(r, theta, z)` development code for a conventional
annular xenon Hall thruster. Version 0.5 adds open Xe/Xe+ particles, electron
current/energy, current-driven finite coils and nonlinear core materials, closed
plasma/return-current sources, spatial walls, hardware dynamics, impact wear,
uniform-geometry restart, and an optional guarded ML assistance experiment.

**This is a development release with documented numerical and physical limits.**
It is not calibrated to a manufactured thruster. The default 0.4 microsecond run
is not steady operation, and the device-current prediction is not spatially
converged: the finest two tested fixed-state grids still differ by 10.35%.
Read `docs/FINAL_MULTIPHYSICS_ML_HANDOFF_V5.md` and
`CLAUDE_CODE_ASSIGNMENT.md` before extending it. Historical v1-v4 handoffs are
retained as historical evidence; this v5 handoff governs the active work.

## Install and run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m hallcyl device-run --config configs_device/quick_device.json --output outputs/quick --progress
python -m hallcyl device-run --config configs_device/device_reference.json --output outputs/device --progress
```

The current device implementation uses NumPy/SciPy and float64 on CPU. M1 is the
initial target, but the included executions were on Linux CPU. No Metal/GPU
speedup is claimed. Optional JAX currently applies to the cylindrical
**electrostatic Poisson reference**, not the whole new hybrid solver.

## Distinct model branches

| Command or script | Scope |
|---|---|
| `hallcyl device-run` | Open 3D Xe hybrid, quasineutral electron current/energy, magnetostatic materials and hardware |
| `hallcyl em-run` | Separate compatible full-Maxwell particle/circuit induction reference; closed cavity/test species |
| `hallcyl run --config configs/cylindrical_tsc_reference.json` | Smooth TSC electrostatic particle reference |
| `hallcyl components-run --output outputs/components --plots` | Separate executed thermal/feed/supply/sheath/wear fixtures |
| `python -m hallcyl.material_magnetics --output outputs/materials` | Material/interface/exterior-domain studies |
| `python -m hallcyl.current_graph --output outputs/current_graph` | Closed current-path and quadrature study |
| `python scripts/study_ml_assist.py` | Offline learned proposal, physical projection/correction experiment |
| `python scripts/study_device_sensitivity.py` | Bounded three-seed timestep/particle/refresh study |

The `hallthruster` and `reference_v2_cartesian` examples are historical reduced
or Cartesian demonstrations. The active `hallcyl` geometry is native cylindrical.

## Verification and evidence

```bash
python scripts/verify_release.py
python scripts/study_open_transport.py
python scripts/study_initial_current_spatial.py --include-finest
```

192 tests passed with no skips in the delivered Linux verification, including
optional JAX CPU tests. Without JAX installed those optional tests may skip.
Use `python scripts/verify_release.py --jax-runtime /absolute/path/to/jax`
only for a separately prepared JAX installation. All executed results, raw
histories, arrays, scripts, source hashes and explicit limits are retained under
`sample_results` and `data`. Passing identities is distinct from convergence.

## ML policy

The tiny surrogate is offline and disabled in `device-run`. It cannot repair
unconverged physics by smoothing output. Proposals require OOD checks, trusted
boundary/current constraints and true solver residuals. The small measured
warm-start test used 13.6% more aggregate iterations and 22.6% more summed
correction time than the ordinary solve, with inference additional. The handoff
records that result, worst-case prediction errors, and the research steps needed
before claiming an accelerator.

## Runtime completeness

The archive includes all source modules, drivers, configuration, packaged xenon
rate data, the source MIT data notice, tests, reproducible studies and handoff.
See `THIRD_PARTY_NOTICES.md` for provenance and historical notices. The release
manifest lists exact archive contents and hashes.
