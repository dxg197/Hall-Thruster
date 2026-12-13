# Native cylindrical Hall thruster framework, v0.7.0

Version 7 implements optional boundary-constrained full-Hall current gradients and independent anode/cathode electron thermal reservoirs. The default remains `legacy` plus direct solution. Read [the current handoff](FINAL_BOUNDARY_HANDOFF_V7.md) for the scientific decision and [the developer assignment](CLAUDE_CODE_ASSIGNMENT.md) for next work.

The framework models a full-circumference annular xenon device in native cylindrical coordinates. The hybrid driver uses kinetic Xe/Xe+, fluid electrons, current-derived magnetic fields from finite windings/plasma/return paths, thermal/material/feed/power/cathode components and explicit approximation/energy ledgers. Separate electrostatic PIC and full-Maxwell references are retained. This is a development framework, not a calibrated or converged operating-thruster predictor.

## What changed and what the evidence supports

- The radial constitutive gradient enforces full tensor current balance including pressure and ion flux; electrode derivatives use quadratic fits. The legacy face-current boundary was already conservative.
- Thermal inflow and conduction are configured independently at each terminal, including zero conductive flux with enthalpy still transported. Reversed flow is tested.
- 254 tests pass without skips. The independent 62-solve matrix improves selected potential/current metrics, but finest frozen current still changes 8.32% with grid refinement.
- The finest cell constitutive work differs from paired electron work by 31.59% for the new scheme, versus 21.98% for legacy. Most discrepancy lies in the interior. The new scheme therefore remains opt-in.
- Four 16 ns coupled cases verify boundary integration and budget bookkeeping. Particle/face-work and cathode attachment defects remain explicit.
- v6 CNN weights are rejected for v7 numerical-source/reconstruction identity. No new neural accuracy or speed claim is made.

## Quick start

```sh
python -m pip install -e .
python -m hallcyl device-run \
  --config configs_device/boundary_current_v7.json \
  --output results/boundary_current
```

Add `--current-reconstruction legacy` for the historical current scheme on that case. `configs_device/boundary_thermal_outflow_v7.json` is an illustrative mixed thermal-policy example. Both are short checks, not steady-state operation. Standard hybrid dependencies are NumPy/SciPy; JAX is optional and no M1/Metal/GPU performance was measured here.

## Verification and evidence

- [Current method](CURRENT_BOUNDARY_RECONSTRUCTION_V7.md)
- [Independent current validation](BOUNDARY_VALIDATION_V7.md)
- [Thermal boundary API](ELECTRON_BOUNDARIES_V7.md)
- [Independent physical/work review](BOUNDARY_INDEPENDENT_REVIEW_V7.md)
- Final current data: `sample_results/v7_boundaries/standard`.
- Final coupled data: `sample_results/v7_boundaries/device_final`.
- Test logs: `sample_results/verification_v7`.
- Prior v6 CNN evidence and older handoffs are historical, with their original source identities.

Use `scripts/verify_release.py` for unit suites; see the validation note for bounded full numerical-study commands. The archive includes runtime data, tests and all source files. Install external dependencies separately. New results should go to a new directory.
