# Hall thruster boundary upgrade, v7

Development handoff, 12 December 2026. Package version 0.7.0.

## Release decision and plain-language summary

Version 7 adds a more complete treatment of electric current near the walls and electrodes, independently configurable electron thermal boundaries, and the evidence needed to judge both. The new current method is selectable as `boundary_constrained`. The default remains `legacy`, with a direct physical linear solve. The new method reduces several tested tilted-field potential and current errors, but does not establish a converged operating current. An independent review found a substantial disagreement between local constitutive heating and conserved face-current power. That disagreement is larger under the new method on the finest frozen device grid. These findings prevent promotion of the new method to the default.

The modeled device remains a conventional annular xenon Hall thruster, represented in native cylindrical radius, angle, and axial position over the full circumference. Xenon atoms and singly charged ions move as particles; electrons are a quasineutral fluid. The discharge circuit, finite winding pack, synthetic nonlinear magnetic core, closed plasma/return-current paths, wall heating, feed dynamics, cathode capacity and impact-based wear remain connected through the existing development driver. This release does not add a resolved plasma sheath, a measured cathode attachment model, or full electromagnetic induction to that coupled driver.

In ordinary terms, the wall must receive the prescribed net current, but that does not generally mean the electric field perpendicular to it is zero. A tilted magnetic field links current in different directions. The new method calculates the wall-normal field from the complete current balance, then uses it when calculating neighboring currents and particle forces. At the anode and cathode, a curved local fit replaces the old first-order boundary derivative. The physical thermal inputs are also exposed: the two ends can have different electron reservoir temperatures, and conduction can be disabled at either end without erasing the energy carried by moving electrons.

The main remaining numerical question is now more specific: can the complete interior and boundary discretization give mutually consistent currents, forces and local electrical work as the grid is refined? Exact total-current and power bookkeeping alone cannot answer that question. The supplied studies expose the discrepancy and keep it visible.

## Implemented current calculations

The electron current follows the existing inertialess magnetized-fluid law. Temperatures in this expression are in electron-volts, so the pressure term has the same units as an electric field:

$$
\mathbf{J}_e=\boldsymbol{\sigma}\left(-\nabla\phi+T_e\nabla\ln n_e+\nabla T_e+\mathbf{E}_{\rm ind}\right).
$$

The conductivity contains the parallel, perpendicular, and antisymmetric Hall contributions. The production hybrid driver does not currently supply an inductive field; the optional imposed-field argument remains a verification interface. The total current is the electron current plus the supplied ion current, and its discrete divergence must vanish in every cell.

### Full wall-current constraint

At each radial face, `boundary_constrained` eliminates the unknown radial potential derivative using the prescribed total wall current. In the oriented +r face convention, the elimination is

$$
\sigma_{rr}\partial_r\phi=\boldsymbol{\sigma}_{r\cdot}\cdot(\mathbf{P}+\mathbf{E}_{\rm ind})+(I_i-I_{\rm wall})/A-\sigma_{r\theta}r^{-1}\partial_\theta\phi-\sigma_{rz}\partial_z\phi.
$$

Here P is the pressure-force term above, A is the cylindrical face area, and I denotes integrated conventional current in amperes. A floating radial boundary normally specifies zero total current. Ion and electron contributions can still be nonzero and cancel. The new elimination retains those contributions, the pressure force, and any prescribed inductive term. It does not replace the wall condition with a guessed zero radial electric field.

The old method already conserved its explicitly prescribed radial face current. Its unused radial boundary-gradient row was zero, while the adjacent-cell field came from the nearest interior slope. A large constitutive defect obtained by substituting that unused zero row into the Hall tensor is not evidence that the old solver leaked charge or forced every adjacent-cell radial field to zero.

### Electrode derivatives and physical state

The new electrical derivative at each fixed-potential terminal uses the terminal value and the first two cell centers in a one-sided quadratic fit. Tangential derivatives of electrostatic potential on a constant-potential terminal remain zero. Radial wall gradients are incorporated in the neighboring transverse reconstruction. Scalar density and collision frequency are extrapolated in logarithmic form at physical boundaries to preserve positivity. Magnetic vectors and cell-derived ion currents use native cylindrical basis rotation and boundary extrapolation. An explicitly supplied ion-face-current array from particle crossings takes precedence over this cell-current interpolation.

Pressure gradients use one-sided extrapolation of interior log-density and temperature instead of imposing zero terminal normal slopes. If a face-temperature extrapolation becomes negative, the code uses the adjacent nonnegative cell value and counts the affected faces. This is a boundary reconstruction fallback; it does not clip the stored electron temperature or add thermal energy. A mesh with only two radial cells uses the explicitly documented lower-order free-scalar derivative.

These changes establish local consistency properties, not a globally second-order solution for every strongly anisotropic problem. The tests include quadratic terminal fields, Boltzmann pressure equilibrium, nonzero prescribed ion and wall current, imposed induction, and the two-cell case.

### Force and work remain separate diagnostics

The recovered cell electric field uses the selected constitutive reconstruction. Conserved electrical work still pairs each accepted face current with the matching discrete potential drop. The code also reconstructs a radial wall potential when a nonzero radial port current is prescribed and includes that port's signed electrical power. A gauge-shift test verifies the complete power balance.

The method does not rescale currents, fields or heating to force agreement between different reconstructions. It reports cell constitutive electron work, paired face electron work, radial constitutive current defects and the remaining particle/face-work mismatch separately. This distinction is essential to interpreting the results below.

## Implemented physical thermal boundaries

`ElectronTerminalBoundary` specifies an incoming plasma electron temperature and either a fixed conductive temperature or zero conductive heat flux. `ElectronEnergyBoundaries` holds independent anode and cathode policies. The legacy factory reproduces the previous equal 2 eV reservoirs. An optional conductive temperature can differ from the incoming-particle temperature; that explicitly represents a separate external thermal reservoir.

| Setting | Meaning and resulting behavior |
|---|---|
| Incoming electron temperature | Used only on faces where electrons enter the plasma domain. A normally outgoing terminal still needs a value because its flow can reverse. |
| Fixed conductive temperature | The thermal equation exchanges heat with the specified external reservoir. The signed exchange is recorded. |
| Zero conductive flux | Removes the entire conductive boundary row. Incoming and outgoing electron enthalpy still crosses the boundary. |
| Outgoing electron enthalpy | Uses the interior upwind electron temperature, rather than the external reservoir temperature. |
| Cathode solid temperature | Remains a separate hardware quantity. It is not automatically converted into a plasma-reservoir electron temperature. |

The electron energy equation retains backward-Euler finite-volume time stepping, first-order upwind enthalpy and diagonal magnetized conduction. Each terminal now reports signed advective energy, signed conductive energy, positive incoming enthalpy and positive outgoing enthalpy. Their sum reproduces the actual boundary energy used in the update. Radial sheath heat remains a separate wall transfer. Invalid, nonfinite, or contradictory settings are rejected, and negative evolved temperatures still raise an error rather than being clipped.

Fixed-temperature reservoirs are a recognizable modeling baseline: the [historical HallThruster.jl boundary documentation](https://um-pepl.github.io/HallThruster.jl/stable/boundary_conditions/) describes fixed 2–3 eV values at both ends. Its [current configuration documentation](https://um-pepl.github.io/HallThruster.jl/dev/reference/config/) distinguishes sheath and fixed-temperature anode options and a separate cathode temperature. These sources motivate explicit closure choices; they do not calibrate this project's temperatures.

The new policies remain approximations. The electrical pressure reconstruction extrapolates the interior state, while the thermal operator exchanges heat with a prescribed reservoir. They do not yet constitute one shared sheath/current/heat-flux boundary model. Also, zero normal temperature gradient is equivalent to zero normal conductive flux only for the present diagonal thermal closure. A future full thermal tensor must constrain the complete normal heat flux, including contributions from tangential gradients.

## Independent numerical evidence

All 254 automated tests pass with no skips in the recorded Linux CPU environment, including the optional JAX tests. Independent studies additionally solve 48 manufactured continuum problems and 14 frozen-state device problems at unchanged tolerances. These studies are separate from the routine unit tests. Every requested solve passes the same unpreconditioned equation-residual, local face-current and paired-work checks. They isolate the current discretization: no particle noise, time evolution, CNN, smoothing or self-field feedback is included.

The manufactured references use analytic potentials and independently integrate physical ion-current face sources using cylindrical surface quadrature. A separate 3×3 momentum inversion produces the reference conductivity. The labels are not constructed by applying the production discrete matrix to an exact potential. The artificial signed ion source is a PDE verification device, not a physical xenon particle population.

### Known-solution errors

The table gives errors at 12 × 32 × 32 cells. Each arrow shows legacy → boundary constrained. Potential error is a cylindrical volume-weighted RMS. The electron-current error uses surface-integrated currents and the declared face-dual-volume weighting.

| Continuum problem | Potential RMS error (V) | Electron-current error |
|---|---:|---:|
| Unmagnetized | 0.0035 → 0.0035 | 0.0429% → 0.0433% |
| Radial magnetic field | 0.0028 → 0.0028 | 0.2293% → 0.2292% |
| Tilted field, Hall parameter ≈18.4 | 0.1420 → 0.0485 | 1.0024% → 0.2415% |
| Tilted field, Hall parameter 50 | 0.3020 → 0.0813 | 0.9688% → 0.2089% |
| Varying density and temperature | 1.5745 → 0.7074 | 1.9487% → 0.7770% |
| Tilted insulating-wall case | 1.0942 → 0.2085 | 3.0368% → 0.4903% |

The tilted insulating-wall case also has a known nonzero terminal current of 5.026548 A. The old method returns 6.215760 A and the new one 4.779966 A on the finest tested grid: relative errors of 23.66% and 4.91%. This is a substantial improvement, but the new result is not exact.

The controls retain near-second-order potential behavior. Strongly tilted and variable-pressure cases have slower or nonmonotone convergence over the tested grid range. Exact-potential gradient checks approach second order locally, while the solved PDE does not do so uniformly. Therefore “quadratic boundary reconstruction” must not be advertised as globally second-order accuracy.

### Frozen thruster-state sensitivity

The state and cached finite-winding/core field match the earlier v5 study: 100 V discharge, 8 eV electrons, prescribed density and collision profiles, zero total radial current, and a 2 A winding. Only the plasma current grid changes. The magnetic cache itself is not refined in this study.

| Plasma grid (r × theta × z) | Legacy current (A) | Boundary-constrained current (A) |
|---|---:|---:|
| 3 × 8 × 8 | 5.029792 | 4.456235 |
| 6 × 16 × 16 | 2.551577 | 2.465575 |
| 9 × 24 × 24 | 2.040448 | 2.052829 |
| 12 × 32 × 32 | 1.849106 | 1.895092 |

The difference between the last two currents, divided by the finer current, falls from 10.35% to 8.32%. The corresponding interpolated potential difference falls from about 4.13% to 2.90%. The finest new current is a sensitivity result, not an estimate of a validated hardware operating point. Independent directional refinements still show large radial and axial effects. Changing only the angle count from 16 to 32 at 12 radial and 32 axial cells changes this smooth-state current by about 0.39%; this does not establish adequate angular resolution for spokes or turbulent transport.

### Material unresolved work discrepancy

Two different quantities can be calculated from the same accepted solution: local constitutive work, obtained from the recovered cell current dotted with the recovered cell electric field and integrated over volume; and the paired electron face-current work used in the conserved energy ledger. The finest frozen device values are:

| Method | Cell constitutive work (W) | Paired electron work (W) | Difference / paired work |
|---|---:|---:|---:|
| Legacy | 137.983 | 176.857 | -21.98% |
| Boundary constrained | 124.134 | 181.456 | -31.59% |

For the new method the difference is −57.322 W, or −31.59% of paired electron work and −30.25% of terminal power. The separate comparison using constitutive normal gradients directly on faces differs from paired total work by only about 0.47%; it must not be substituted for this larger cell-work diagnostic. The larger number measures disagreement between discrete reconstructions. It is not a measured error against true physical heating.

The spatial audit places approximately −47.122 W of the new cell-work difference in interior cells, −4.896 W in radial-wall-adjacent cells excluding terminal cells, and −5.304 W in terminal-adjacent cells. The corresponding old-method contributions are −45.604, +9.077 and −2.347 W. Thus the old wall contribution partly offsets its interior deficit, and improving the wall treatment alone cannot resolve the dominant interior inconsistency. The next numerical milestone must address the complete current/field/work discretization. A learned smoothing step would conceal this diagnostic.

## Coupled thermal and hardware checks

Four short coupled simulations use the same seed, full cylindrical grid, particles, 200-turn finite winding pack, nonlinear core, closed current returns and physical power inputs. Each runs 16 steps of 1 ns on 3 × 8 × 8 cells. They introduce one change at a time: current reconstruction, cathode reservoir temperature, then anode conductive policy. The 2 and 3 eV values are illustrative sensitivity inputs, not measured temperatures.

| Coupled case | Final current (A) | Temperature range during run (eV) |
|---|---:|---:|
| Legacy, both ends 2 eV | 4.845498 | 3.686–10.107 |
| New current, both ends 2 eV | 4.398110 | 3.434–9.698 |
| New current, cathode 3 eV | 4.431043 | 3.441–9.780 |
| Above + zero anode conduction | 4.138192 | 4.587–9.861 |

All four finish with positive electron temperature, accepted current continuity, consistent signed terminal energy components and the existing plasma/material budget identity. The maximum local relative current defect is 2.339e-13. The maximum remaining energy residual after explicitly accounting for particle/face-work mismatch is 2.437e-14 of the study's energy scale. The maximum terminal-component summation discrepancy is 1.271e-21 J.

The particle/face-work defect is not corrected away: its largest magnitude is 0.30242% of terminal work in these short runs. A small residual after accounting for that defect certifies the bookkeeping identity, not exact particle-field energy conservation. The cathode attachment energy gap also remains explicitly reported as a separate unresolved power transfer. These 16 ns runs verify integration and boundary sensitivity; they do not demonstrate steady operation, breathing modes, efficiency, lifetime or a converged discharge.

The source hashes remain unchanged through the final coupled and current studies. Preliminary development runs are not the release evidence. The primary results are the `standard` and `device_final` directories plus the independent review audits.

## Remaining physical approximations and work order

1. **Current, field and work consistency across the whole mesh.** Resolve the interior discrepancy above before treating current, local heating or accelerated-ion power as quantitatively predictive. Preserve current and energy ledgers while testing an independent anisotropy-aware or weak-form discretization. A lower residual of the existing matrix cannot resolve its truncation error.

2. **One consistent electrode/sheath boundary model.** Solve the electrode-to-plasma potential drop, electron collection current, sheath-filtered energy flux and bulk pressure/thermal state together. The present fixed scalar potential and selectable thermal reservoirs are inputs, not a resolved anode sheath. Retain reverse-flow behavior and distinguish sheath electrical work from bulk fluid enthalpy.

3. **Cathode attachment and realistic power closure.** Couple demanded emission, the cathode's capacity, plasma injection energy, keeper/heater power and the attachment potential. The current driver raises an error if capacity cannot meet demand and records the energy gap. It does not determine a capacity-limited discharge or provide missing attachment power by first principles.

4. **Particle coupling and heat transport.** Move beyond nearest-grid-point heavy-particle coupling and first-order partitioning, with independent particle-count and time-step studies. Add the full anisotropic thermal flux only with a compatible boundary treatment and verified positive-temperature behavior. The electrical Hall tensor is already retained; the complete thermal tensor is not.

5. **Wall, neutral and electron-distribution physics.** The walls absorb heavy particles, with no reflected, desorbed or recycled xenon population. The instantaneous floating sheath uses constant secondary emission, and the electron fluid assumes a Maxwellian distribution and empirical anomalous transport. These assumptions influence ionization, near-wall current and heat. Calibration of a closure in isolation is insufficient; [Marks and Jorns' coupled-closure study](https://thomasmarks.space/files/marks_jorns_2023_psst_challenges.pdf) shows why the coupled simulation must be tested against independent measurements.

6. **Induction and hardware calibration.** Magnetic fields respond to the winding, plasma and return currents through magnetostatic refreshes. The integrated hybrid driver still omits induced electric fields and reciprocal winding back-EMF; a separate full-Maxwell reference exists. Actual winding/lead geometry, B–H and thermal material properties, cathode parameters, surface coefficients and feed/supply dynamics remain to be characterized for a real device.

7. **Longer operation, plume and lifetime.** Reaction data and charge states remain limited, the annular domain ends at the exhaust plane, and recession maps do not remesh the plasma/solid geometry. Longer converged simulations, a suitable plume domain and measured erosion/transport data are required before performance or lifetime claims.

These are staged development priorities. This release makes boundary assumptions explicit and tests them; it does not eliminate all seven approximation groups.

## Technologies and machine learning status

The active hybrid driver uses Python, NumPy and SciPy sparse solvers in native cylindrical coordinates. Direct solution remains the baseline; GMRES supports the nonsymmetric Hall operator with the existing true-residual and local-current gates. The framework retains separate cylindrical electrostatic PIC and full-Maxwell particle/circuit references. They should not be confused with a fully kinetic electron treatment in the coupled hybrid device model.

JAX remains available for the earlier electrostatic reference and the optional CNN. The CNN predicts only a starting potential correction, which must pass its domain checks and be corrected by the physical solver. Its v6 experiment did not demonstrate a useful advantage. Version 7 explicitly binds model identity to the selected current reconstruction as well as numerical source hashes. The packaged v6 weights are rejected for v7 deployment; a focused test verifies rejection and successful ordinary physical correction. No new CNN accuracy or speed claim is made, and the old weights/data are retained as historical evidence.

Recorded tests and timings are from Linux CPU execution. M1 CPU use remains the first target, and GPU/Metal performance has not been measured here. The [Apple JAX Metal documentation](https://developer.apple.com/metal/jax/) describes an experimental backend; installing it is not proof that these sparse hybrid solves or double-precision requirements are accelerated. Dependencies are installed separately from the source archive.

## Running the delivered code

From the extracted `hall_thruster_framework_v7` directory, install the package in an isolated Python environment. The main hybrid simulation does not require JAX.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m hallcyl device-run \
  --config configs_device/boundary_current_v7.json \
  --output results/boundary_current_v7
```

The example explicitly selects the research boundary method. To retain the old current scheme on the same case, add `--current-reconstruction legacy`. The optional mixed thermal example is `configs_device/boundary_thermal_outflow_v7.json`. It sets a 3 eV cathode plasma reservoir and zero anode conductive flux, while preserving anode outgoing enthalpy. These are short verification configurations, not steady-thruster operating prescriptions.

For a small independent numerical check:

```sh
python scripts/study_boundaries_v7.py \
  --suite manufactured --preset smoke \
  --output results/boundary_smoke
python scripts/study_device_boundaries_v7.py \
  --output results/coupled_boundary_comparison
```

The full study commands and explicit runtime limits are in `docs/BOUNDARY_VALIDATION_V7.md`. The unit-suite driver is `scripts/verify_release.py`. Install the optional CNN/JAX dependency before requiring all JAX tests; without it, optional tests may skip. The recorded release verification has no skips. Use a fresh results directory for new experiments so the supplied evidence remains intact.

## Next developer assignment and acceptance criteria

Begin from this complete source snapshot and reproduce the three distinct result classes: known-continuum errors, frozen-state grid sensitivity, and short coupled energy ledgers. Keep the current defaults until the evidence supports a change. Retain every unfavorable metric alongside the favorable ones.

The first implementation task is a current/force/work formulation with a consistent discrete relationship between potential, all current components and electrical work. Compare a carefully specified multipoint, mixed/mimetic or weak-form method with both existing schemes. An independent formulation must retain the complete Hall tensor, cylindrical metric factors, periodic angle, pressure force and prescribed physical boundary currents. If a weak-form reference does not itself produce locally conservative face currents, identify its flux recovery and validation separately; do not silently reuse a nonconservative current as the magnetic source.

Acceptance requires a reproducible mesh sequence beyond a single favorable pair, accurate nonaxisymmetric manufactured potential and flux, preserved true-residual/current gates, and improving local force/work diagnostics. Use independently integrated continuum sources, not discrete manufactured labels or the finest solution as truth. For generalized force F = total electric field + pressure force, test nonnegative F dot sigma_s F and zero F dot sigma_H F for the symmetric and skew tensors. With a pressure gradient, the Hall current can contribute to electrical E dot J, so do not require that electrical contribution to vanish independently. Do not tune the anomalous collision fraction, reservoir temperatures or magnetic field to offset numerical error.

After that numerical gate, implement the shared anode/sheath closure and cathode attachment energy/current model. Add analytic limiting cases, reverse-flow checks, separate stored/transferred electrical and thermal energy, and a combined budget that avoids counting sheath work twice. Repeat the boundary-condition sensitivity and coupled studies before attempting long-duration discharge behavior.

Only regenerate CNN training data after the physical numerical operator is stable. Bind the new dataset and weights to the new source, geometry, boundary policies and reconstruction. Compare against previous-potential, extrapolated and ordinary preconditioned solvers at equal tolerances, including training/inference overhead. Keep direct solution as a fallback; never use a CNN to remove grid sensitivity or conceal a conservation/work defect.

## Source and evidence map

| Location | Purpose |
|---|---|
| `src/hallcyl/open_transport.py` | Legacy and constrained current assembly, physical field recovery, exact face-work ledger and conservative electron energy update. |
| `src/hallcyl/electron_boundaries.py` | Independent terminal thermal policies, native face binding and signed energy components. |
| `src/hallcyl/device.py` | Coupled configuration, boundary policies, current-driven magnetic feedback and recorded budgets. |
| `src/hallcyl/cnn_features.py`, `src/hallcyl/cnn_solver.py` | Reconstruction-specific model identity, deployment rejection and checked physical solve. |
| `tests_device/test_boundary_reconstruction.py` | Current, pressure, boundary-port power and limiting-grid checks. |
| `tests_device/test_electron_boundaries.py` | Analytic conduction and reversed-flow enthalpy cases. |
| `tests_device/test_boundary_device_v7.py` | Configuration, coupled thermal accounting and obsolete CNN rejection. |
| `scripts/study_boundaries_v7.py` | Independent continuum and frozen-state refinements with hashes and runtime bounds. |
| `scripts/study_device_boundaries_v7.py` | Four coupled thermal/current sensitivity cases. |
| `sample_results/v7_boundaries/standard` | Final current study, accepted fields, consistency/recovery audits and figures. |
| `sample_results/v7_boundaries/device_final` | Final coupled states, configurations, histories and energy audits. |
| `sample_results/verification_v7` | Complete test logs and release verification. |
| `docs/BOUNDARY_INDEPENDENT_REVIEW_V7.md` | Independent physical and work-consistency review. |
| `sample_results/v6_cnn` and earlier handoffs | Preserved historical data, trained weights and limitations, rather than current v7 deployment claims. |

The archive contains all runtime source, packaged xenon data, drivers, tests, configuration examples, current results and the earlier reference evidence. Its manifest records file sizes and SHA-256 hashes. The release remains a research framework with explicit numerical and physical limitations; hardware validation, mesh-converged current and local heating, M1/GPU acceleration, steady-state operation and lifetime remain unclaimed.
