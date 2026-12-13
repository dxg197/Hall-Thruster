# Hall thruster boundary and physical-closure assignment, v7

Use the complete version 0.7.0 source archive. Read `docs/FINAL_BOUNDARY_HANDOFF_V7.md`, `docs/CURRENT_BOUNDARY_RECONSTRUCTION_V7.md`, `docs/BOUNDARY_VALIDATION_V7.md`, and `docs/BOUNDARY_INDEPENDENT_REVIEW_V7.md` before changing production numerics.

## Current release decision

The new `boundary_constrained` current reconstruction is opt-in. Keep `legacy` and direct solution as defaults. The new method improves known-solution current/potential errors and reduces the frozen-state finest-grid current difference from 10.35% to 8.32%, but the finest cell-versus-paired-electron work mismatch is 31.59% versus 21.98% for legacy. These percentages are numerical consistency diagnostics, not measured true-heating errors. No mesh-converged current or heating claim is permitted.

## Implement next

1. Reproduce the known-continuum, frozen-state and cell/face-work audits using the supplied scripts and unchanged inputs. Check source hashes. Preserve all adverse results.
2. Diagnose and replace the full current/field/work stencil with an anisotropy-aware compatible formulation. Most frozen-state work mismatch lies in the interior. Compare a mathematically specified multipoint, mixed/mimetic or weak-form implementation; document how it produces conservative face currents for magnetic feedback. Keep full Hall response, cylindrical metrics, nonaxisymmetric periodic angle, pressure force and ion/wall currents.
3. Demonstrate a stable asymptotic refinement range using independent continuum forcing, current and potential errors, constitutive field/work consistency, radial/axial directional refinements and equal linear tolerances. Do not use finest-grid output as truth, tune physical coefficients to hide error, smooth results with a CNN, or rescale work to make a budget appear exact.
4. Build one consistent anode sheath potential/current/heat-flux closure, then a capacity- and energy-limited cathode attachment model. Respect electron flow reversal. Connect electrical pressure state and thermal boundary state explicitly. Account for sheath work, electron enthalpy and external hardware power exactly once.
5. Improve heavy-particle coupling and full anisotropic heat transport only with independent timestep/particle/grid studies and positive-temperature checks. Retain the reported particle/face-work defect until the coupling itself removes it by convergence.
6. Regenerate CNN data only after the operator is stable, with new source/geometry/policy contracts and independently held-out data. The packaged v6 weights are historical and must reject v7 deployment. Compare equal-tolerance total cost against ordinary previous/extrapolated/ILU baselines; a trained model is not automatically useful.

## Preserve

- Native full-angle r–theta–z geometry and physical cylindrical cell/face measures.
- Exact supplied particle-crossing ion-face currents and closed current return paths.
- Finite winding/core feedback, current/power/thermal inputs and explicit omission of hybrid induction/back-EMF.
- Signed separate terminal advection/conduction and radial wall-energy ledgers.
- Uncalibrated-hardware and unresolved-sheath/attachment flags; no invented performance or lifetime values.
- All runtime files, xenon tables, drivers, tests, baseline data, source hashes and reproducible logs in the next complete archive.

## Starting commands

```sh
python -m pip install -e .
python -m hallcyl device-run \
  --config configs_device/boundary_current_v7.json \
  --output results/boundary_v7
python scripts/study_boundaries_v7.py \
  --suite manufactured --preset smoke \
  --output results/current_smoke
python scripts/study_device_boundaries_v7.py \
  --output results/coupled_boundaries
```

Read the detailed verification note for the full-grid study's explicit timeout and budget controls. The 254 recorded tests pass with no skips on Linux CPU; this is not a hardware calibration or M1/GPU performance result. New experiments must use new output directories and retain source/data identities.
