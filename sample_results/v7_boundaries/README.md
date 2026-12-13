# v7 boundary-current verification

The release evidence is in `standard/`. Read [the independent validation note](../../docs/BOUNDARY_VALIDATION_V7.md) before interpreting the numbers.

- `standard/manufactured_report.json`: 48 full-PDE solves, six analytic continuum problems, four spatial levels, two current methods, equal physical inputs and tolerances.
- `standard/device_report.json`: 14 frozen device-state solves, shared historical magnetic cache, main and directional grid refinements.
- `standard/constitutive_consistency.json`: 32 exact-potential gradient/flux consistency evaluations, separate from PDE solves.
- `standard/recovery_work_audit.json`: physical cell work and conservative face work recovered from the 14 stored accepted device potentials.
- `standard/boundary_verification_v7.png` and `.pdf`: static scientific plots of measured errors and grid sensitivity.
- `standard/environment.json`: runtime versions and the limitation that these are container CPU timings, not Mac M1 or GPU benchmarks.
- Per-case `.json` and `.npz`: source hashes, physical-input hash, potential, actual constitutive gradients, pressure, face currents, geometry, and continuum references where applicable.

The new method reduces several tilted-field current/potential errors. The finest device-current change remains 8.32%, and the cell-versus-face electron-work discrepancy remains −31.59% of paired electron work (legacy −21.98%). Neither spatially converged performance nor predictive heating is established. Keep `boundary_constrained` opt-in.

The `smoke/` directory preserves the earlier API smoke run and is not the release source snapshot. Use the final `standard/` reports and their recorded source hashes for reproduction.
