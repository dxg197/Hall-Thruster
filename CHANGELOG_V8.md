# v0.8 development changelog (from v0.7.0)

## Reproduction (assignment step 1)
- All 728 archive files matched `SOURCE_MANIFEST_SHA256.json`.
- Baseline unit suites on Apple M1 (Python 3.13, NumPy 2.5, SciPy 1.18, JAX 0.12): 253/254 passed,
  0 skipped. The single failure was a Linux-bitwise parity test (8e-14 relative difference). See
  `results/m1_verification_baseline`.
- The v7 manufactured and frozen-device studies were rerun with unchanged inputs and tolerances.
  Legacy and boundary-constrained results are identical to the v7 records. See `results/v8_study`.

## Added
- `src/hallcyl/compatible_current.py`: the `compatible_corner` work-compatible corner-flux
  reconstruction, with an exact work audit. It is opt-in through
  `HybridElectronCurrent(..., reconstruction='compatible_corner', compatible_options=...)`, the
  `DeviceConfig.electron_current_reconstruction` setting, and
  `--current-reconstruction compatible_corner`.
- `configs_device/compatible_current_v8.json`: the v7 boundary configuration with the new scheme.
- `scripts/study_compatible_v8.py`: work decomposition by tensor part, and the sensitivity study.
- `scripts/plot_compatible_v8.py`: the evidence figure and summary table.
- `src/hallcyl/gui/`: local web GUI, started with `python -m hallcyl gui`.
- `tests_device/test_compatible_current.py`: 8 tests covering:
  - the exact work identity and zero Hall work;
  - positive definiteness of the symmetric operator part;
  - agreement with legacy when unmagnetized;
  - linear exactness and Boltzmann equilibrium;
  - gauge invariance, the prescribed wall current, and the device config.
- `docs/COMPATIBLE_CURRENT_V8.md`: diagnosis, scheme, evidence and limitations.

## Changed
- `scripts/study_boundaries_v7.py`:
  - also runs `compatible_corner` and hashes its source;
  - records cell and paired electron work and the compatible audit;
  - pairs methods generically.
- `tests_device/test_current_system.py`: v5 parity is required to 1e-12 relative instead of
  bitwise, because bitwise agreement is not portable across platforms.
- `tests_device/test_boundary_validation_v7.py`: the job-matrix count follows `METHODS`.
- `open_transport.py`:
  - recognizes the third reconstruction;
  - corrects the corner-scheme metadata strings;
  - reports `None` for face-local constitutive defects, which do not apply to corner fluxes.

## Unchanged by design
- The defaults stay `legacy` with a direct solve.
- The v6 CNN weights are still rejected. The CNN contract does not support `compatible_corner`, so
  CNN mode falls back to the physical solve with a recorded model error.
- No physical coefficient, reservoir temperature or magnetic field was tuned. Nothing is rescaled
  or smoothed.
- The particle/face-work defect and the cathode attachment gap are still reported.

## Verification after the change
- 262 tests passed, 0 skipped. See `results/m1_verification_v8`.
- 93/93 study solves were accepted, and source hashes were unchanged during the studies.
- The coupled 16-step `compatible_corner` device run passed. See `results/v8_coupled`.
