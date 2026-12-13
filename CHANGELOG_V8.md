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

- **Thrust diagnostic** (`hallcyl.device.thrust_diagnostics`):
  - **Formula:** a control-volume axial momentum balance on the heavy gas,
    F = dP_channel/dt + exhaust ion and neutral momentum flux − injected momentum flux + exit-plane electron
    pressure. The dP/dt term makes the value meaningful during start-up.
  - **Outputs:**
    - per-step and running-mean thrust in `history.csv`;
    - a second-half mean, its components, specific impulse (measured anode flow) and thrust/power in
      `metadata.json['thrust']`;
    - the same values in the GUI Device run tab.
  - **Scope:** a diagnostic only. It excludes the plume, cathode flow and ion pressure, and has no
    reaction-force cross-check.
  - **Tests:** `tests_device/test_thrust_diagnostic.py`.
- **Opt-in ILU-factor reuse:** `preconditioner='ilu_reuse'` (`--current-preconditioner ilu_reuse`).
  - The ILU factor of an earlier matrix preconditions later, slowly changing matrices.
  - Only the preconditioner is stale. GMRES and the true-residual and current acceptance always use the
    current matrix.
  - Every solve records whether the factor was fresh or reused, plus its age and any refresh reason.
  - The factor is refreshed when the settings or operator change, after `ilu_reuse_max_age` reuses, or when
    iterations exceed `ilu_reuse_iteration_ratio` × those of the last fresh factor.
  - A failed stale solve is retried with a fresh factor before any direct fallback.
  - **Tests:** `tests_device/test_ilu_reuse.py`.
  - **Coupled benchmark** (`scripts/benchmark_ilu_reuse_v8.py`; `results/v8_ilu_reuse`): at 6×16×12, current
    solve time was 0.284 s direct vs 0.242 s with a fresh ILU vs 0.073 s with reuse. The final potential agreed
    with the direct run to 1.1e-9 V. One stale factor failed and was refreshed and retried as designed.
  - At this grid the current solve is <1% of the run. Isolated solves at 24×64×48 take 104 s direct, 10.1 s
    with a fresh ILU and 0.25 s with a reused factor.
- **Exact θ-symmetric Biot–Savart response** (`ConservativeCurrentGraph`; `magnetic_theta_symmetric_response`,
  default on):
  - **Problem:** profiling showed 85% of a 6×16×12 coupled run in the plasma self-field refresh. Its response
    cache (192 MB limit) needed ~0.8 GB for cells plus ~0.4 GB for faces, so every refresh recomputed the
    integrals or thrashed the cache.
  - **Method:** interior-face current paths are exact θ-rotations of one another. Native-component responses
    depend only on the angle difference, so they are circulant. The response is built for one target θ
    column and applied by FFT. Collector arcs and the external return stay as ordinary paths.
  - **Accuracy:** the same quadrature as before. It matches the uncached integral to 1e-12 (test). Coupled
    runs are unchanged to roundoff (test, with the old evaluation as a switch).
  - **Speed:** a 6×16×12 refresh takes 0.015 s instead of ~35 s, and the 8-step coupled run 36 s instead of
    123 s.
  - **Cache size:** the cache limit is now `magnetic_response_cache_mb` (default 1024).
- **Axial force balance and reaction forces** (`metadata.json['thrust']['force_balance']`, history `force_*`
  columns, GUI table):
  - **Plasma forces:**
    - J×B;
    - the electric force on ions and on electrons;
    - the electron pressure gradient;
    - electron–neutral, anomalous and floor drag;
    - the electron momentum residual.
  - **Heavy-particle ledger:** checked against F_E(ions) minus the momentum absorbed at walls and anode.
  - **Reactions on the device:** the magnetic circuit (−∫J×B), electron pressure on the anode and wall
    absorption. Their sum is compared with the momentum-balance thrust.
  - **Standard 16 ns case:**
    - momentum thrust 8.156 mN vs summed reactions 8.118 mN (0.47%);
    - heavy ledger residual 1.5 µN;
    - electron balance residual 0.26% of J×B;
    - reaction on the magnetic circuit −7.93 mN;
    - anomalous drag (a momentum sink with no modeled reaction) 7 µN.
- **Ballistic plume diagnostics** (`src/hallcyl/plume.py`, `metadata.json['plume']`, GUI):
  - **Method:** each exhausted ion is projected along a straight line to a far-field arc.
  - **Outputs:**
    - beam current and mass utilization;
    - 50/90/95% divergence half-angles and divergence efficiency;
    - far-field current density against angle;
    - a sensitivity to the remaining exit potential.
  - **Not included:** the plume field, charge exchange and the cathode plume.
- **Tests:** `tests_device/test_theta_symmetric_field.py` and `tests_device/test_plume_and_forces.py`.
- **Moment snapshots** (`snapshot_every`, opt-in; `snapshots.npz`):
  - Each step records ion and neutral densities and fluxes, Te, φ, E, B, the exact ion face transfers and
    ionization per cell.
  - Per-cell ion continuity closes to 1e-16 (`tests_device/test_snapshots.py`).
- **Learned conservative ion-moment predictor study**, pre-registered (`docs/FLOW_MOMENT_PREREG_V8.md`;
  results in `docs/FLOW_MOMENT_RESULTS_V8.md`; code in `scripts/flow_moment_v8.py`):
  - **Setup:** 34 coupled runs; arms are persistence, rate extrapolation, a local CNN, and DTRN variants with
    field-aligned plane rotations and/or global attention with a learned relative bias.
  - **Primary, DTRN vs CNN:** NOT_SEPARATED (−0.0002 [−0.0017, +0.0014] skill).
  - **Noise floor:** every learned arm sits at 1.02–1.04× the twin-run particle-noise floor.
  - **Versus classical (post hoc):** learned arms beat the best classical predictor (persistence) by ≈4.5% MSE.
  - **Limit:** in the 0.5 µs start-up window, particle noise, not model structure, limits prediction.
- **Admissible stabilization closure for `compatible_corner`** (opt-in; `src/hallcyl/stabilization_closure.py`;
  pre-registered in `docs/STABILIZATION_CLOSURE_PREREG_V8.md`; results in `docs/STABILIZATION_CLOSURE_RESULTS_V8.md`):
  - **Construction:** replaces the stabilization weight with a learned positive local scale plus a skew, field-aligned
    Hall coupling. Dissipation stays ≥ 0, Hall work is exactly 0, the work identity closes, and the result is
    bit-identical when off. Exact adjoint training.
  - **Primary, learned vs a tuned constant on 24 fresh cases at a held-out grid:** NOT_SEPARATED
    (0.96 [0.92, 1.01]).
  - **Physics-fixed Hall variant** (no learned parameters): a small, robust 4–6% gain.
  - **Context:** `boundary_constrained` stays ~30% more accurate. The closure is kept research-only.
  - **Tests:** `tests_device/test_stabilization_closure.py`.
- **GUI:** a Forces, reactions and plume panel, plus `#job=<id>` to reopen a finished run (strict id pattern).

## Changed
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
- 280 tests passed, 0 skipped. See `results/m1_verification_v8`.
- 93/93 study solves were accepted, and source hashes were unchanged during the studies.
- The coupled 16-step `compatible_corner` device run passed. See `results/v8_coupled`.
