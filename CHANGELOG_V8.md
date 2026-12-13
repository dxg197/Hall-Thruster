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
    with the direct run to 1.1e-9 V. Two stale factors failed and were refreshed and retried as designed.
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
    - momentum thrust 9.207 mN (including the 1.051 mN injector reaction) vs summed reactions 9.172 mN (0.38%);
    - heavy ledger residual 0.23 µN;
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

## Full-code review fixes (2026-12-13)
Four independent review agents (Fable) covered the electron solve, the device loop, the magnetics and the
ML/GUI/CLI/scripts. Every fix below was reproduced first and has a regression test
(`tests_device/test_review_fixes_v8.py`, `tests_device/test_gui_cli_guards.py`).

**Physics and numerics**
- **Azimuthal-field guard:** with an azimuthal field (B_θ) at Hall parameter ≳ 3, `legacy` and
  `boundary_constrained` returned *accepted* but unphysical fields.
  - Example: 30 V discharge, potential −903 to +2338 V, some solves with negative anode current.
  - The assembly now refuses an azimuthal Hall parameter above 2.5 for those two schemes and points to
    `compatible_corner`, which stays physical.
  - Device states peak at about 0.4, so the guard never triggers there.
- **`compatible_corner` operator v2:** θ- and z-face weights at interior corners now use cylindrical
  sub-volumes, (1 ± dr/4r).
  - The ±dr/(8r) error in wall-cell face currents is removed (uniform J_z is now exact).
  - Results computed with v1 (the v8 study and the stabilization-closure study) were not rerun.
- **Acceptance gate:**
  - It now also requires terminal balance, which the current graph needs. Before, GMRES/CNN device runs
    could pass the gate and then crash.
  - It uses a physical current-scale floor, so equipotential states are accepted instead of raising.
  - GMRES that meets its l2 tolerance but not the current gate continues once with a 1000× tighter
    tolerance before falling back to the direct solve.
- **ILU reuse:**
  - The cache key no longer includes the matrix entry count, which made `compatible_corner` refactor at
    every step.
  - Stale-failure bookkeeping is fixed (age and refresh scheduling).

**Device diagnostics** (these change reported numbers, not the dynamics)
- **Thrust definition:** thrust no longer subtracts the injected gas momentum. The gas distributor is part
  of the thruster, so the standard case goes from 8.156 to 9.207 mN.
  - The channel-only force is reported separately as `channel_force_on_gas_N`, and the injector reaction
    as `injected_gas_momentum_flux_N`.
- **Force averaging window:** it is shifted one record, because a field acts in the step after it is
  recorded. The heavy-ledger residual drops from 1.5 µN to 0.23 µN.
- **Snapshots:** they accumulate sources between snapshots, so `snapshot_every > 1` is exact.
- **Single-step runs:** `steps = 1` now has a real averaging window.
- **Plume:** efficiency and the far-field histogram use forward ions only. A backward beam no longer scores
  as collimated.

**Magnetics**
- The Biot–Savart cache evicts its oldest entries instead of clearing everything.
- An empty cached target no longer crashes.

**Tools**
- **CLI:** a preconditioner or CNN model flag that the chosen solver would ignore is now an error.
- **GUI:**
  - It accepts only same-origin localhost JSON posts, with at most 2 concurrent device runs.
  - stderr is merged into stdout, removing a pipe deadlock.
  - Non-object bodies get a 400, and ring maps use the run's radii.
- **Study metrics:**
  - The flow-moment bootstrap now resamples training seeds, as pre-registered. Field alignment is no longer
    separated.
  - Terminal-current ratios in the closure study are floored at 1e-10.

**Known limitations found but not changed:** see the next section; the sheath, θ-face and Bz items
were fixed afterwards, and the material-magnetics source faces in the section after that.

## Wall-sheath redesign and remaining review fixes (2026-12-13)

**Wall sheath (default device dynamics change).**
- The floating-wall sheath drop ΔV = Te·ln((1−γ)I_sat/I) used the per-step macro-ion shot current.
  On the standard case single hits looked like ~100× the Bohm flux, giving ΔV ≈ 0.8–1.4 Te. ΔV fell
  as dt was refined and the run aborted at dt = 2.5e-10 s.
- New default `wall_sheath_current='time_averaged'`: ΔV uses an exponentially averaged wall ion flux
  per wall cell, measured in units of the local Bohm current e·n·e^(−1/2)·√(eTe/m_i)·A. It starts
  at 1, so at start-up ΔV is the classical floating drop (5.55 Te for Xe at γ = 0.2). Time constant
  `wall_sheath_averaging_time_s` = 100 ns (fixed in physical time, so it does not change with dt).
- The energy pairing is unchanged and exact: the fluid debit, the ion sheath work and the material
  heat all use the ions that actually reached the wall this step, so sheath work lands only in cells
  with incident ions. `floating_wall_coefficients(..., sheath_current_A=...)` separates the drop
  driver from the exchanged current; the default (`None`) is bit-identical to v0.7.
- `wall_sheath_current='per_step'` reproduces v0.7. New maxima: `wall_sheath_log_ratio_min/max`,
  `wall_sheath_flux_factor_max`. The GUI device form exposes both settings.

| dt (s) | wall heat, time-averaged (J) | ΔV/Te | v0.7 per-step |
|---|---|---|---|
| 1e-9 | 5.244e-8 | 4.81–5.15 | ΔV/Te 0.79–1.44 |
| 5e-10 | 5.210e-8 | 4.81–5.15 | ΔV/Te 0.11–0.74 |
| 2.5e-10 | 5.174e-8 | 4.80–5.15 | aborts (sheath capacity) |
| 1.25e-10 | 5.164e-8 | 4.80–5.14 | aborts |

(boundary_current_v7 config, 16 ns, magnetic refresh off; only 4 wall ion macro-impacts, so this checks
dt consistency, not particle-count convergence.) Standard 16-step run: thrust 9.2072 mN (9.2074 per-step),
device reactions 9.1721 mN, wall heat 5.23e-8 J vs 3.14e-8 J per-step (+67%), Te_max 9.650 eV.

**θ-face interpolation in `legacy` and `boundary_constrained` (default operator changes).**
- Rigid rotation of neighbouring cell vectors shrank B_r, B_θ (and other vectors) on θ-faces by
  cos(Δθ/2). Both schemes now interpolate native cylindrical components, as `compatible_corner` does.
- The azimuthal Hall face current for an axisymmetric radial B over the exact value was 1.981 / 1.410 /
  1.082 at nθ = 3 / 4 / 8; it is now 1.0000 at every nθ (both schemes).
- Operator versions: `cylindrical_hall_current_v5_discretization_v2_componentwise_theta` and
  `cylindrical_hall_current_v7_boundary_constrained_v2_componentwise_theta`. Earlier study results
  used v1.
- `HybridElectronCurrent(..., theta_basis='rotated_v7')` reproduces the v1 operators (and their version
  strings) for archived results; the saved v0.5 field regression test uses it.

**Smaller fixes.**
- `gather_magnetic_field`: B_z is divided by the annular face measure r_c·dr·dθ, so a uniform B_z is
  exact off the cell centre (was ±dr/2r, e.g. 0.248 for 0.3 T). Cell-centre gathers are unchanged; only
  the em-run branch uses it. B_θ remains the cell-average form.
- B-H tables must have dB/dH ≥ μ0 on every segment (node checks alone accepted 0.088 μ0).
- Supply voltage solve: brentq is limited by its 4ε relative tolerance, not xtol = 1e-12 V.
- CEX runs on a trailing partial interval with that interval's dt (runs with steps not divisible by
  `cex_every` skipped the last CEX update).
- Not changed: the np.gradient pressure diagnostic. Its end cells use the same one-sided difference as
  a linearly extrapolated face pressure, so it already telescopes.

## Exact magnetic source faces (2026-12-13)

**Problem.** The magnetostatic solve needs the free-current field on each face as a face average
(flux/area). The coil, plasma current-graph and volume-current producers supplied face-centre point
samples. Those are O(h²) wrong, and in iron the H_free − ∇ψ cancellation multiplies that error by μr.
For an iron sector around an axial current (B_θ = μ0c/r) the iron flux was wrong by 26% / 2.6× / 26×
at μr = 30 / 300 / 3000 on a 4-cell radial mesh (`results/stokes_sources_v8/iron_sector.log`).

**Fix.** Face fluxes are now Stokes circulations of the vector potential, Φ = ∮A·dl, over the face
edges (`stokes_face_fields`, `stokes_source_faces`, `magnetic_edge_quadrature`; 4-point Gauss–Legendre
per edge). Every source kernel already returned A with B = curl A exactly, including the regularized
current-graph kernel.
- Each edge integral is shared by the faces that meet there, so the source flux divergence vanishes
  to roundoff (1.2e-14 relative on the device; it was O(h²)).
- Analytic uniform B_z, B_θ = c/r and B_r = c/r faces are exact to 1e-13. The iron-sector repro is
  exact to 3e-11 at every μr and mesh.
- Coil z-face averages match dense quadrature to 9e-6 (face-centre samples: 1.5%).
- Coaxial circular windings have only A_θ(r,z), so the coil path needs just one A_θ per (r,z) mesh
  corner. Magnetic setup is faster than before (4.2 s vs 5.9 s for the coil pack); the standard
  device run takes 14.5 s.
- `ConservativeCurrentGraph.field_with_faces` caches one tangential A component per edge node
  (theta-circulant layout kept). `FreeCurrentField.field_with_faces` takes a target mesh, and the
  device `volume_only` source uses it.
- With exactly solenoidal sources a vacuum solve reproduces the source to roundoff; the old
  "projection error halves on refinement" test now asserts < 1e-14.

**Round-wire interior.** The coil pack's 0.8 mm wires on a 1 mm pitch fill most of its cross-section.
Mesh points inside a wire aborted the run, so magnetic meshes such as 24×30 and 48×60 failed even with
v0.7 face-centre points. `CircularWinding.field_per_amp(..., interior='uniform_current')` uses the
filament field at the tube surface plus the straight round-conductor self-field change
(ΔA_θ = μ0N(1−ρ²/a²)/4π, ΔB = μ0N(ρ/a−1)/2πa). A and B are continuous at the surface, and curvature
terms of the self part are O(a/R). The default still rejects in-wire points;
`winding_source_fields` opts in.

**Device effect** (solved core field, Stokes vs v0.7 face samples, same sources):

| Magnetic mesh | Core field difference | B_θ in core | Non-core |
|---|---|---|---|
| 16×8×20 (default) | 0.37% | 3.4% | 0.36% |
| 24×8×30 | 0.23% | 2.4% | 0.55% |
| 32×8×40 | 0.13% | 2.2% | 0.20% |

(24×30 previously aborted in the wire tubes.) Standard 16-step run: thrust 9.2080 mN (was 9.2072),
device reactions 9.1728 mN, magnetic reaction −7.9345 mN. The cell-interpolated fallback used when
`source_face_B_T` is omitted is unchanged and still O(h²).

## Unchanged by design
- The defaults stay `legacy` with a direct solve.
- The v6 CNN weights are still rejected. The CNN contract does not support `compatible_corner`, so
  CNN mode falls back to the physical solve with a recorded model error.
- No physical coefficient, reservoir temperature or magnetic field was tuned. Nothing is rescaled
  or smoothed.
- The particle/face-work defect and the cathode attachment gap are still reported.

## Verification after the change
- 292 tests passed, 0 skipped. See `results/m1_verification_v8`.
- After the wall-sheath redesign and remaining fixes: 301 tests passed, 0 skipped. See
  `results/m1_verification_v8b`; sheath dt-refinement logs are in `results/sheath_dt_refinement_v8`.
- After the exact magnetic source faces: 308 tests passed, 0 skipped. See `results/m1_verification_v8c`.
- 93/93 study solves were accepted, and source hashes were unchanged during the studies.
- The coupled 16-step `compatible_corner` device run passed. See `results/v8_coupled`.
