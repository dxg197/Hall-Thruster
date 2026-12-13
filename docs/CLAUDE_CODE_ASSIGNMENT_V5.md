# Hall thruster v0.5: development assignment

12 December 2026.

## Objective and current status

Continue the existing native cylindrical Hall-thruster framework toward a credible, calibrated simulation with useful ML assistance. The user wants a conventional annular xenon thruster, full nonaxisymmetric geometry, current-driven magnetic fields, moving-charge feedback, thermal/material/feed/power nonlinearities, M1 execution first, and larger GPU capability later.

Version 0.5 advances all nine requested areas through implemented components and executed checks. Several original accuracy and physical-completeness criteria remain open. It is a development release, not a completed predictive thruster model. Its most urgent finding is that the fixed-state device-current solution remains strongly dependent on radial and axial grid resolution. **Do not train a production flow model or claim device performance from the present coarse runs.** Fix and quantify the numerical limitation first.

The optional ML implementation is an offline baseline. It predicts potential/current for one synthetic steady case family, projects currents with known reference boundary information, and verifies physical linear corrections. It does not predict particle flow, denoise the simulation, learn transport from kinetic data, or accelerate the coupled driver. Its aggregate correction benchmark is slower than the baseline.

## Read these files first

1. `docs/FINAL_MULTIPHYSICS_ML_HANDOFF_V5.md`: governing scope, physics, numerical results, limitations, and next gates.
2. `sample_results/v5_numerics/initial_current_spatial/README.md`: the unresolved accuracy problem and the boundary diagnosis.
3. `docs/PLASMA_MATERIAL_ENERGY_AUDIT_V5.md`: ownership of all plasma/boundary transfers and the measured particle/face work defect.
4. `docs/ML_ASSIST_V5.md` and `docs/ML_INDEPENDENT_REVIEW_V5.md`: actual ML behavior, worst cases, benchmark scope, and limitations.
5. `docs/XENON_MODEL_V5.md`, `docs/MAGNETIC_MATERIALS_V5.md`, `docs/THERMAL_HARDWARE_WEAR_V5.md`, and `docs/BOUNDARY_ENERGY_AND_UNIFORM_RESTART_V5.md`: component contracts and data provenance.

Earlier handoffs remain historical. Preserve their reference cases, but do not copy their earlier scope claims into current results. `SOURCE_MANIFEST_SHA256.json` identifies the delivered files. `sample_results/verification/verification_v5.json` records 192 passing tests, no skips, and source hashes in the Linux CPU environment.

## Nonnegotiable implementation contracts

- Keep the active grid native `(r, theta, z)` and periodic over the full angle. Do not replace the device with a Cartesian grid or enforce axisymmetry.
- Keep all vector interpolation and differential operators consistent with the rotating cylindrical basis, cell volumes, face areas, and metric factors. The domain is annular and does not include the coordinate axis.
- Distinguish the open quasineutral Xe hybrid from the separate electrostatic PIC and full-Maxwell references. A feature existing in one branch is not automatically integrated into another.
- Use one accepted face current for continuity, boundary current, circuit coupling, current-source construction, and the corresponding field/fluid work. Account for the actual particle work separately until compatible gathering removes that defect.
- Preserve atoms, charge and event bookkeeping during particle creation, loss, splitting, and charge exchange. Do not hide invalid temperature, rate, or source states with silent clipping.
- Preserve physical data provenance, units, ranges, calibration flags, licenses, and endpoint-extension counters. Generic material fixtures must not become measured data by renaming them.
- Keep ML disabled by default until it passes a declared coupled benchmark. Store its raw proposal, correction, domain decision, model/data hashes, and fallback outcome.
- Report failures and adverse results. A failed convergence study is useful evidence, not an output to omit.

## Work package A: anisotropic current discretization

### Problem

At identical prescribed physical state and the same cached magnetic field, terminal current changes from 11.720739 A on 2×8×4 to 5.029792 A on 3×8×8, 2.551577 A on 6×16×16, 2.040448 A on 9×24×24, and 1.849106 A on 12×32×32. The last pair still differs by 10.35% of the finer result. Radial and axial changes dominate this initial state. The conductivity anisotropy reaches approximately 2197.

The near-wall transverse reconstruction uses the nearest interior radial slope and is locally first order. Oblique magnetic field and mixed insulating/equipotential boundaries amplify sensitivity. The zero radial boundary rows in `D` are excluded from `cell_average`, so **do not “fix” an alleged implicit Er=0 condition without new evidence**. The targeted analytic flux audit already demonstrates nonzero reconstructed radial field and decreasing flux error for a smooth insulating-wall solution.

### Implementation

Work in `src/hallcyl/open_transport.py`. Compare a boundary-constrained higher-order reconstruction with an anisotropy-aware conservative multipoint flux formulation. Derive the normal wall gradient from total normal current, including ion flux, electron pressure, full conductivity/Hall terms, and any imposed inductive field. Use the same reconstruction in adjoining transverse fluxes. Constant electrode potential must imply the appropriate zero tangential electrode derivative.

Use physical face state to form conductivity; retain the existing fix that avoids averaging conductivity tensors across a magnetic reversal. Preserve the antisymmetric Hall contribution and correct vector rotations across angular faces. Retain a sparse solve and expose the actual assembled operator and residual through a clean public interface useful to both tests and later ML warm starts.

### Acceptance

Run analytic Ohmic and Hall-sign cases, the magnetic-reversal face test, manufactured full-PDE cases at three or more refinements, and the tilted insulating-wall flux audit. Repeat the cached-field fixed-state device-current study and directional isolation. Measure terminal current, full potential/current errors, boundary flux distributions, continuity, and terminal/face work. Set numerical targets before accepting results. A proposed initial engineering target is less than 2% change in selected integrated quantities over the last two refinements with acceptable local-field behavior; do not treat that alone as universal convergence proof.

Keep the v0.5 data in a labeled historical result directory and write new results with current source hashes. Do not overwrite adverse evidence or reuse a previous verification label after changing physics source.

## Work package B: compatible particle work and integration

The open hybrid still uses NGP moments/gathering. The smooth TSC implementation belongs to the electrostatic PIC reference. The hybrid reference run records a particle-work versus face-work defect of 8.70771e-8 J, 0.04315% of accumulated terminal work. Its independently audited unexplained remainder is tiny because the defect is explicitly counted; that is not exact coupled energy conservation.

Design compatible heavy-particle interpolation, trajectory current, and temporal centering for the open hybrid. Preserve first-hit boundary handling and exact event/face ledgers. Extend from controlled single-particle motions to particles crossing cells, the angular seam, electrodes, and radial walls. Include reactions and variable weights only after the no-reaction coupling is understood.

Keep the independent audit outside the main driver. Demonstrate that the defect decreases under relevant refinement without post-hoc energy rescaling. Repeat matched-physical-duration timestep, particle-count, and magnetic/thermal refresh comparisons. Use ensembles when stochastic differences dominate. Report signed and absolute energy errors against clearly stated normalizations.

## Work package C: physical boundaries and xenon data

Calibrate neutral inlet velocity/temperature and mass flow, ceramic accommodation/reflection/recycling, cathode emission and attachment energy, secondary emission versus energy/angle/temperature, and electrode losses. The present ceramic neutral boundary absorbs inventory and thermalizes incident kinetic energy; a recycling model must return particles and energy explicitly.

Replace the default low-energy CEX endpoint extension with a justified broader dataset or physical continuation, retaining a strict mode and range counters. Preserve the xenon Maxwellian table-coordinate conversion and pinned licenses. Add Xe2+ or metastables only with complete reaction products, charge, mass, momentum assumptions, and energy bookkeeping.

For dynamic dielectric charging, couple the existing surface capacitance/charge state to the current and sheath model rather than applying an independent floating potential on the same surface. Define how secondary emission changes boundary current and energy, and handle the breakdown of classical floating-sheath assumptions explicitly. The current gamma≥1 rejection does not implement an inverse or space-charge-limited sheath.

## Work package D: magnetic/circuit and thermal completion

The current hybrid solves magnetostatics from finite coils, closed plasma/return paths, and nonlinear core response. It does not include the induced electric field, nonlinear flux-linkage transient, or back-EMF from plasma/core evolution. The separate Maxwell reference demonstrates compatible field/circuit work only in a small closed test geometry.

Extend a consistent induction formulation to open device boundaries. Include actual coil/lead/return geometry, current continuity including charge accumulation where relevant, boundary electromagnetic power, and nonlinear material work. Do not combine a changing A field with an electrostatic force while silently omitting its induced E. Do not double-count magnetic energy in both a volume integral and a lumped inductance. Choose the approximation from the desired frequency range and verify it against the full reference on tractable cases.

Replace the coil-temperature proxy for the core with a physical thermal state when corresponding data are available. Current spatial thermal evolution is in the ceramic walls; detailed anode, cathode, coil, core, mounts, and thermal contact networks remain work. Fit resistance, heat capacity, conductivity, radiation, and contacts from appropriate measurements before fitting plasma parameters to compensate for hardware discrepancies.

## Work package E: uniform restart to evolving geometry

The existing restart supports uniform recession only and conservatively transfers particles, electron energy, solid enthalpy, surface state, and geometry-dependent operators. Nonuniform maps intentionally raise an error. Preserve that behavior until a conservative curvilinear/nonuniform remap exists.

Build a complete application checkpoint including the feed, circuits, cathode, magnetic/thermal update clocks, particle random generator, cumulative ledgers, and material state. Verify restart continuation against an uninterrupted deterministic case. Then add nonuniform boundary metrics and overlap/remap treatment. Track removed material mass and sensible enthalpy, capacitance-geometry work, and any sputtered/redeposited species. Do not assert a wear lifetime from an imposed geometry displacement.

## Work package F: ML assistance that earns deployment

### F1. Harden the model contract

Before coupling, validate model shape, finite values, units, feature definitions/order, output mesh and face orientation, geometry ID, operator version, material/rate data hashes, and supported operating envelope. A feature box detects extrapolation only. All 16 current test points pass it, despite a 194.4% worst raw current-field error.

Decide explicit handling of solver and acceptance-callback exceptions. The current wrapper falls back when a returned candidate fails acceptance; it does not catch such exceptions. Failure must never be converted into an accepted learned output. Add only tests that exercise meaningful contract failure modes.

### F2. Benchmark the actual target solve

The present benchmark uses a fixed Poisson matrix and manufactured `b=A@phi_reference`. It is not a benchmark of the Hall current operator. Expose the current operator through work package A, and compare learned guesses with zero, previous accepted solution, temporal extrapolation, and a conventional preconditioner at the same physical tolerance. For nonlinear material/energy solves, specify the correction and stopping criterion separately.

The current aggregate benchmark uses 400 CG iterations with ML versus 352 without, and 6.2325 ms summed correction time versus 5.0833 ms, excluding additional inference cost. Preserve this baseline. Measure end-to-end cost, iteration distribution, worst cases, fallback rate, and amortization of training data. Accept ML only if it improves a declared objective without relaxing physics tolerances.

### F3. Remove evaluation-only boundary information

The current conservation projection receives boundary currents from the reference solution. Its median current error falls from 29.3348% to 6.0515%, but its worst projected error is still 34.9091%. This is a constraint demonstration with extra physical truth, not autonomous discharge prediction.

Supply unknown terminal currents through the real electrode/circuit/cathode closure. Project current to the correct discrete continuity equation: zero local net current for the quasineutral model, or negative cell charge change divided by timestep when modeling charge accumulation. Then verify constitutive transport and energy. Conservation alone is insufficient.

### F4. Build a trustworthy flow dataset

After numerical-quality gates, save complete trajectories with cell moments, oriented fluxes, potential/E/B, reaction rates, surface heat and impact distributions, operating inputs, material state, and raw particle statistics. Tag numerical resolution, convergence, calibration provenance, and model omissions.

Hold out entire runs and operating points. Use separate extrapolation tests for geometry and regimes. Do not put adjacent frames from a trajectory on both sides of a split. Start by predicting density, velocity moments, temperature, and flux distributions, rather than exact computational-particle paths. Use cell-volume-weighted losses, native vector bases, positive states, periodic angle, and physical boundaries.

A later candidate is an angular Fourier model combined with radial/axial finite-volume or graph operations, optionally implemented in JAX with a suitable neural-network library. Begin with compact baselines. The present release's surrogate uses NumPy/SciPy and requires no neural-network library.

### F5. Denoising and learned transport

Compare quiet/stratified sampling where applicable, more particles, conventional conservative filters, and control-variate estimators before accepting an ML denoiser. Generate frozen-state or ensemble-aligned low/high-statistics pairs. Independent chaotic trajectories are not pointwise ground truth for one another.

Preserve total inventory, charge/current constraints, mode amplitude/phase and growth rates, wall-impact distributions, heat flux, and current spectra. Keep raw fields. Run the denoiser inside the evolving solver to measure feedback, not just image error on saved frames.

For electron transport, learn from resolved kinetic references and independent measurements. Constrain nonnegative collision rates or dissipative transport, preserve the skew Hall contribution, and test nonlocal/history dependence when needed. Validate coupled rollouts and multiple observables; a fitted transport profile can fail after feedback changes the plasma state.

## M1 and GPU execution

Keep float64 NumPy/SciPy CPU execution as the numerical reference. The supplied measurements are Linux CPU, not M1 benchmarks. Optional JAX currently covers the electrostatic Poisson reference. Apple's documented Metal plugin is experimental and does not support float64 or complex64/complex128; assess precision and supported operations before porting any solver.

Profile before rewriting. Target expensive particle, rate, iterative field, and batched inference kernels. Avoid treating nondifferentiable particle birth/death, stochastic collisions, and changing sparse systems as automatically differentiable because another component uses JAX. Verify gradients on deterministic subproblems and define stochastic estimators explicitly.

## Reproduction commands

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python scripts/verify_release.py

python -m hallcyl device-run \
  --config configs_device/device_reference.json \
  --output outputs/device --progress

python scripts/study_initial_current_spatial.py --include-finest
python scripts/study_initial_current_spatial.py --diagnostic-levels
python scripts/audit_radial_boundary_gradient.py
python scripts/study_open_transport.py
python scripts/study_device_sensitivity.py \
  --output outputs/device_sensitivity --workers 3 \
  --include-magnetic-refresh
python scripts/study_ml_assist.py
```

JAX tests are optional unless JAX is installed. To reproduce the delivered no-skip verification, prepare a compatible JAX CPU environment and rerun the same script. Do not copy the execution host's absolute dependency paths into a user's installation command.

## Required next handoff

Deliver complete source and runtime data, exact tested configuration/dependency versions, source/data/model hashes, raw failed and successful results, mesh/timestep/particle studies, conservation and energy ledgers, benchmark definitions, and a clear implemented-versus-planned table. Include an extracted-archive installation/CLI check so imports and data files cannot be omitted. Provide updated plain-language documentation and a concise list of remaining accuracy gates.

Do not report all nine physical approximations as removed. Do not label the current short startup as an operating-performance or lifetime validation. The next release should earn its claims through a corrected discretization, independently tested predictions, and an ML comparison that shows a real benefit at the same accuracy.
