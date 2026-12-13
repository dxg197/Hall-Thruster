# Hall thruster multiphysics and machine learning

## Development handoff, version 0.5

12 December 2026. Target: a conventional annular xenon Hall thruster, a full cylindrical circumference, a Mac M1 first, and larger GPU simulations later.

**Version 0.5 advances all nine requested development areas through implemented components and executed checks, with different levels of integration. It also adds an optional machine-learning assistance prototype. The original accuracy and physical-completeness criteria remain open in several areas. The code is a research framework; its present device results are not spatially converged or calibrated predictions of a manufactured thruster.** The most important new numerical finding is a strong radial and axial grid sensitivity in the electron-current solution. Correcting that limitation takes priority over training a predictive flow model on these results.

This document governs the active development. Earlier handoffs in the archive document earlier model branches. The complete source archive includes drivers, imports, configuration, runtime xenon tables, provenance, tests, raw numerical results, study scripts, and the developer assignment. The primary package is `hallcyl`; the older `hallthruster` and Cartesian demonstrations are retained for reference.

## 1. The project in plain language

The simulation represents xenon entering a ring-shaped channel. Some atoms lose an electron and become positively charged ions. The electric field accelerates those ions toward the exit. The magnetic field changes how electrons move through the channel, affecting where electrical energy is deposited and where ionization occurs. Particle impacts heat and gradually erode the surrounding ceramic. The electrical supply, cathode, gas feed, magnetic circuit, and walls influence one another.

The plasma model permits nonaxisymmetric states on a full three-dimensional cylindrical grid: the active grid has radius, angle, and axial position, and covers the full 360 degrees. The channel geometry remains an annulus. Particle positions and vector components use the cylindrical basis. Angular variation is retained in density, potential, current, temperature, and particle motion. An axisymmetric source winding does not force the plasma into an axisymmetric solution. However, angular resolution and a three-dimensional grid alone do not demonstrate that physical rotating spokes or their electron-scale instability mechanisms are resolved.

The practical device branch is a **hybrid particle/fluid model**. Weighted computational particles represent xenon atoms and singly charged xenon ions. Each computational particle stands for many physical atoms or ions. Electrons are represented by density, current, and energy fields rather than individual particles. This avoids resolving the fastest electron motions in every device calculation. It introduces a significant physical approximation: the electron distribution is represented through a Maxwellian temperature and prescribed transport closure.

Magnetic field strength is calculated from current and geometry. The development fixture contains a finite 200-turn winding pack, an illustrative connected magnetic core, and explicit paths for plasma current and the return conductor. Moving charges change the total current; that current changes the magnetic field used in later plasma updates. Coil resistance and finite supply limits connect electrical input to current and heating. The device branch updates magnetostatics and therefore omits induction and back-EMF from its evolving plasma and nonlinear core. A separate full-Maxwell reference demonstrates compatible charge, field, circuit, and energy coupling in a much smaller closed test problem. These two capabilities must not be described as one fully integrated electromagnetic thruster simulation.

The heat model follows temperature through layers of the inner and outer channel walls and along angle and axial position. The material model evaluates impacts, sheath acceleration, secondary electron emission, recombination heat, sputtering yield, and recession. A separate restart utility can conservatively enlarge a uniformly eroded annulus. Spatially varying wear is recorded, but general nonuniform remeshing remains future work.

The proposed ML layer has a bounded role. It can learn useful patterns from well-resolved simulations and measurements, propose a field solution, predict operating trends, or supply a better electron-transport closure. The numerical model must still check the physical equations. A visually smoother density map is not evidence of a more accurate thruster simulation.

## 2. What was built across priorities 1–9

### 1. Numerical consistency and convergence

The electrostatic particle reference now supports a smooth quadratic TSC deposition and its paired variational force. This addresses a demonstrated force discontinuity in the earlier CIC reference when particles started on interpolation knots. At a fixed mesh and fixed physical duration, halving the timestep produced approximately fourfold reductions in successive potential and electric-field differences. The finest pair differed by approximately 0.0022%. This is a successful fixed-grid temporal check for that reference, not a convergence result for the open hybrid device.

The hybrid uses conservative cylindrical face currents, physical face conductivity, a particle trajectory charge ledger, and explicit energy transfers. The ledger is exact to accumulation roundoff for the represented split particle paths and NGP cell inventory, not for the underlying continuous orbit. Its active particle moments and electric-field gathering still use NGP, a low-order cell assignment; the TSC improvement above belongs to the separate electrostatic reference. Conductivity is evaluated from interpolated density, collision rate, and physical magnetic vector at a face. Averaging neighboring conductivity tensors was removed because it could produce artificial parallel transport around a magnetic-field reversal.

Manufactured potential studies show near second-order errors for the unmagnetized and radial-field cases. The tilted-field case approaches first order. The fixed-state device-current refinement described in Section 3 remains the most important unresolved accuracy gate. Do not replace it with a small linear residual, a passing conservation test, or ML smoothing.

### 2. Current-driven magnetic fields and moving-charge feedback

The material solver computes the free-current field and a nonlinear magnetic-material correction on a native cylindrical exterior mesh. The plasma source can use an explicit conservative current graph built from the same face currents as the electron-current solve. It closes through terminal collectors and a return conductor; it retains azimuthal structure. An unclosed volume-current approximation remains an explicit alternative, not the default source.

The graph checks local node and terminal current balance. Its default path quadrature is 1.25 mm. In the recorded near-wire component study, the field difference at that setting was approximately 0.0136% relative to the finer quadrature reference. This is a path-integration check, not a bound on source geometry, filament regularization, exterior boundaries, or material-field error.

The integrated hybrid is quasistatic. The separate Maxwell branch retains compatible trajectory current, electromagnetic field work, and reciprocal winding/circuit coupling. Extending that treatment to open xenon boundaries, nonlinear core materials, and the full device is a remaining task. The reversible magnetic energy integral and circuit flux linkage must be handled consistently; the same magnetic energy cannot also be counted as an independent lumped-inductor store. The relevant physical distinction is described in [MIT’s treatment of magnetic energy and terminal relations](https://web.mit.edu/6.013_book/www/chapter11/11.4.html).

### 3. Physical xenon and the electron approximation

The new particle module uses physical xenon mass and elementary charge. It supports neutral Xe and Xe+, native cylindrical motion, open boundaries, partial-weight ionization, and resonant charge exchange. Ionization creates matched ion inventory and ionization-energy storage while reducing neutral inventory. Partial conversion prevents one large neutral macroparticle from becoming an excessively noisy ion macroparticle. Unequal-weight charge-exchange events split particles as needed and preserve atom count, charge, momentum, and kinetic energy in the tested event model.

Electrons remain quasineutral, inertialess, and Maxwellian in the device branch. Potential is obtained from conservation of total electron-plus-ion current, with divergence of total current equal to zero; it does not come from a Debye-scale space-charge Poisson solve. Electron density follows ion density, with a configurable conditioning floor whose activation is reported and must be assessed if used. The full Hall conductivity tensor is retained, with an effective collision frequency containing ordinary neutral collisions and an explicitly prescribed anomalous term. Electron inertia, a kinetic electron distribution, Xe2+, metastable populations, and resolved electron-scale turbulence are absent. Local electric sheaths are unresolved boundary models. The separate kinetic electrostatic and Maxwell references do not remove these approximations from the device branch.

Runtime rate data are bundled with pinned provenance from the UM-PEPL HallThruster.jl source, commit `417dba4b3b033c8386cd190d8760b203dfaa8a49`, and its MIT notice. The table coordinate is mean electron energy, so this implementation evaluates it at 1.5 times the Maxwellian temperature expressed in eV. The original experimental provenance of the upstream excitation table is incomplete and is disclosed. The release does not label those data as a new measured xenon database.

### 4. Inlet, anode, cathode, ceramic walls, and exhaust

The particle driver treats the inlet/anode, the downstream exit, and both radial ceramics as physical boundaries. It records the first boundary reached during a particle trajectory. Particles do not wrap axially or silently reflect from ceramic surfaces. Gas injection follows the feed state and the selected angular distribution.

The electron-current closure uses electrode potential boundaries and zero net current into the floating radial wall model. The unresolved sheath balances ion influx and primary/secondary electron contributions under its stated classical assumptions. Surface impacts use the corresponding sheath energy and angle correction. The same transfer is not counted twice.

Several boundary simplifications remain substantial. Xenon hitting a ceramic is absorbed; reflected, desorbed, and recycled neutral populations are absent. The cathode is represented by a capacity and energy model, not a resolved hollow-cathode plume or attachment region. The electron-energy solve uses a fixed 2 eV boundary temperature at both axial ends for conduction and incoming enthalpy. The signed difference between imposed axial electron energy and the cathode emission model is recorded. Dynamic dielectric charging exists as a tested component but is not coupled into the default floating-wall device solve. These closures must be calibrated to actual hardware. The [HallThruster.jl boundary-condition documentation](https://um-pepl.github.io/HallThruster.jl/stable/boundary_conditions/) provides a useful example of the role of electrode and electron-temperature boundaries in reduced Hall models.

### 5. Reactions, electron energy, and transport

The simulation includes electron-impact xenon ionization, excitation energy loss, elastic electron-neutral collision rates, resonant ion-neutral charge exchange, electrical work, electron enthalpy transport, and a conduction approximation. Ionization consumes the available electron-energy budget and adds stored ionization energy. The accepted electron temperature and floating-wall energy coefficients are iterated together. Negative-energy states are rejected rather than hidden by a temperature clip.

Electron conduction currently uses the normal diagonal conductivity contribution. General off-diagonal thermal transport is not implemented. The elastic rate enters momentum transport; electron-heavy collisional thermal equilibration is absent. Excitation is an immediate effective 8.32 eV energy sink, without an evolved excited-state population or radiation field. The anomalous collision-frequency coefficient is prescribed; it is not predicted from resolved turbulence.

The combined Maxwellian rate evaluation supports electron temperatures of 0–100 eV and rejects high-energy extrapolation. Charge exchange uses a 1–300 eV laboratory-energy fit, zero-angle resonant exchange, and a low-probability first-order pairing algorithm. The default endpoint extension is counted in output: the reference run recorded 214,360 such queries. A strict range-error mode is available. This extension should be replaced with a justified broader cross-section treatment before claiming accurate low-energy neutral/plume behavior. A conservative heavy elastic-scattering primitive is tested separately, but a physical statistical Xe–Xe elastic-collision model is not active in the driver.

The general hybrid current/energy formulation is consistent with the modeling family described in the [HallThruster.jl physics documentation](https://um-pepl.github.io/HallThruster.jl/stable/physics/), but this implementation and its numerical evidence are independent. Agreement with a model family does not validate the chosen closure coefficients.

### 6. Winding geometry and magnetic materials

The device fixture now resolves 200 separate circular turns in a finite rectangular winding pack and includes an illustrative connected inner pole, outer pole, and back yoke. It calculates saturation through a reversible nonlinear material law. Tabulated material input includes unit, range, and calibration checks. Interface reconstruction uses the continuous normal magnetic flux; a radial series-reluctance test improves from approximately 0.136% to 0.0354% field error under the tested refinement.

The supplied core law and geometry are engineering fixtures, not measured material or manufactured-device specifications. Hysteresis, remanence, eddy currents, detailed conductor skin effects, and actual lead feedthroughs are omitted. Core temperature currently follows a coil-temperature proxy. The field solver resolves the winding pack, but the coil transient uses a separate mean-path vacuum inductance estimate; it does not yet include the full nonlinear core/plasma reciprocal flux linkage. Strict calibration mode rejects the generic fixtures.

### 7. Spatial heat and material feedback

The wall mesh includes through-thickness conduction, azimuthal and axial conduction, contact transfer, radiation, and deposited plasma/surface heat. Energy accumulates across the faster plasma steps and is transferred to the slower thermal update. The component supports temperature-dependent solid properties; this fixture uses constants. Wall temperature is passed to the surface interface, but the default secondary-emission and sputter laws do not depend on it.

The executed 0.4 microsecond device startup is much too short to demonstrate macroscopic wall warming or lifetime behavior. Its maximum wall temperature changed only approximately 2.3e-7 K. Separate imposed-load component studies exercise a two-second thermal response and nonzero erosion; they must remain labeled as component studies. Detailed anode, cathode, coil, and core solid thermal meshes, thermal expansion, realistic mounting conductance, and measured optical/emissivity properties remain future calibration and modeling work.

### 8. Feed, cathode, and power dynamics

The feed model evolves an isothermal ideal-gas inventory, valve response, and mass flow through a selected effusive or choked outlet law. Choked pressure-ratio validity is checked; the effusive law assumes molecular flow, whose Knudsen regime and actual conductance require characterization. The electrical supply has finite response, output capacitance, and voltage/current/power limits. The supply and electron-current solver iterate to the same midpoint terminal voltage, so the discharge work is based on the accepted coupled voltage and current. The cathode model includes heater/keeper input, emission capacity, and cooling. The device stops on unmet cathode demand rather than solving a capacity-limited cathode attachment.

The driver asks the cathode to supply gross incoming electron current, rather than confusing it with total current that also contains outgoing positive ions. This distinction matters when the cathode plane has both particle and electron-fluid fluxes. Feed, discharge supply, coil supply, cathode heater/keeper, and thermal reservoirs retain distinct energy or inventory ledgers. Detailed control electronics, cathode chemistry, ignition physics, and measured attachment losses remain approximations.

### 9. Wear, aging, and geometry

The surface model evaluates impact energy and angle after unresolved sheath acceleration, records fluence, and calculates sputtering and recession. It can apply a user-supplied fluence-dependent sputter multiplier; the shipped fit has no wall-temperature dependence and aging is disabled in the device fixture. The illustrative hBN sputter fit is documented against [Smith, Boyd, and Kamhawi’s molecular-dynamics study](https://ntrs.nasa.gov/api/citations/20160000938/downloads/20160000938.pdf?attachment=true). The target mass is the mean mass per sputtered atom; it is not incorrectly treated as an entire BN molecule when the yield counts atoms.

The uniform-annulus restart preserves particles and conservatively remaps electron energy and remaining solid enthalpy. It exports the sensible enthalpy of removed wall material, updates geometry-dependent areas and capacitance, and rebuilds field/current operators. For nonzero dielectric charge, the capacitance change has a reported geometry-work term that must enter the electrical/mechanical ledger. New plasma volume is not silently filled with energy or particles. The tested example changes the inner radius from 30 to 29.8 mm and the outer radius from 50 to 50.4 mm without asserting a physical time needed to produce that wear.

This utility deliberately rejects angle- or axial-position-dependent recession instead of averaging it away. The main run still uses fixed geometry while recording wear. A complete application checkpoint must also preserve circuits, feed, clocks, and random-number state. Nonuniform moving boundaries, sputtered-material transport, self-consistent redeposition, cracks, and long-term measured lifetime validation remain open.

## 3. Numerical evidence and the principal accuracy limitation

The delivered verification report records **192 passing tests and no skips**, including optional JAX CPU tests. Executions used Linux CPU, Python 3.12.16, NumPy 2.3.5, and SciPy 1.17.0. They were not run on an M1, Metal, or a discrete GPU. The test suite checks identities, analytic and manufactured cases, component dynamics, data handling, and failure paths. Passing those tests does not establish that the device mesh resolves its operating current.

### Spatial refinement must come first

The strongest diagnostic holds density, electron temperature, collision law, ion current, geometry, and external coil/core field fixed while refining only the plasma-current mesh. It excludes particle noise, time integration, reactions, ML, and plasma self-field. Consequently the large difference cannot be explained as stochastic particle variation.

| Cylindrical mesh, radius × angle × axial | Anode current |
| --- | ---: |
| 2 × 8 × 4 | 11.720739 A |
| 3 × 8 × 8 | 5.029792 A |
| 6 × 16 × 16 | 2.551577 A |
| 9 × 24 × 24 | 2.040448 A |
| 12 × 32 × 32 | 1.849106 A |

The last two currents still differ by **10.35% of the finer result**. The corresponding potential fields differ by **4.129%** under the recorded interpolation and volume-weighted norm. The finest current is another measured sensitivity point; it is not a trusted estimate of the continuum current.

Independent radial and axial refinements at fixed angle change current by roughly 14–18%. Doubling angle from 16 to 32 at 12 radial and 32 axial cells changes it by about 0.36%. This diagnoses the initial state only; it does not establish angular resolution for a spoke-bearing transient. The conductivity anisotropy reaches approximately 2,197. Wall-adjacent transverse derivatives use a first-order reconstruction, and concentrated terminal currents are sensitive to field orientation and mixed insulating/electrode boundaries.

A suspected zero-radial-electric-field implementation bug was investigated and was not established. The zero radial-boundary rows of the normal-gradient matrix are excluded from adjacent-cell reconstruction. A targeted analytic tilted-field test, with nonzero radial wall electric field and exactly insulating wall current, shows decreasing active-face flux error of 11.72%, 5.95%, and 2.42% on the three tested meshes. That supports consistency for the particular smooth flux test, while leaving the demonstrated device-current accuracy problem unresolved.

The next numerical task is a boundary-constrained higher-order reconstruction or an anisotropy-aware conservative multipoint flux method. Its normal-current boundary condition must include ion current, pressure, and the full Hall tensor. Preserve the same accepted face currents in electrical work. Repeat both manufactured full-PDE tests and the fixed-state device-current study before accepting the new discretization. Tightening an already tiny linear residual cannot remove truncation error.

The complete evidence is in `sample_results/v5_numerics/initial_current_spatial`. It includes the shared exterior-field cache, prescribed state, all fields and currents, source hashes, directional diagnostics, the boundary audit, scripts, and plots.

### The coupled startup example

The reference driver executes 200 steps of 2 ns on a 3 × 8 × 8 plasma mesh, with a 16 × 8 × 20 exterior magnetic mesh. The simulated time is **0.4 microseconds**. With illustrative inputs it ends at approximately 5.209 A, 99.999 V, electron temperatures of 3.86–11.34 eV, and a channel magnetic-field RMS of 7.803 mT. These are reproducible code outputs, not validated hardware performance. The strong grid sensitivity above governs their interpretation.

The final computational population is 38,731 particles. Atom balance closes to approximately 3.0e-16 relative, and current closure remains below 3e-13 relative. No density-conditioning floor or unmet cathode current was activated. Wall heating is tiny on this duration; the run produces no erosion. It does not demonstrate ignition, sustained breathing oscillations, steady thrust, thermal equilibrium, or lifetime.

The accumulated discharge terminal work is 2.01823e-4 J. The integrated mismatch between actual ion particle work and the ion face work used by the fluid/field equations is **8.70771e-8 J**, or **0.04315%** of terminal work. The combined plasma/material-transfer audit reproduces that mismatch with only 1.4e-18 J unexplained. That is a transparent numerical defect, not exact energy conservation. The implementation reports it instead of correcting the books after the fact. The independent derivation and column mapping are in `docs/PLASMA_MATERIAL_ENERGY_AUDIT_V5.md`.

A separate three-seed, 80 ns study compares timestep, particle count, and field-refresh cadence. Halving timestep changes mean final current by −0.285%; doubling initial particle count changes it by −2.071%. Full potential-field differences are larger than changes in the scalar RMS. Reducing magnetic refresh from 20 to 10 ns changes the matched final current by only 0.00232%, while accumulated terminal work changes by −0.4548%. The largest energy coupling defect across these short cases is 0.20894% of terminal work, without demonstrated monotonic reduction. These bounded sensitivities are useful; they do not constitute temporal, statistical, or spatial convergence of the full thruster.

## 4. Where machine learning belongs

JAX supplies array computation, compilation, batching, differentiation, and device execution. A learned model supplies a relationship fitted to examples. They can be used together, but installing JAX does not add learned physics. The distinction follows the [official JAX description](https://docs.jax.dev/en/latest/index.html).

### Recommended development order

| Order | Learned task | Useful output | Required safeguard |
| --- | --- | --- | --- |
| 1 | Solver starting guesses or preconditioners | Potential, magnetic material state, or electron-energy proposal | Solve the physical correction and check the actual residual |
| 2 | Operating-envelope surrogate | Current, flow moments, heat load, power, thrust-related quantities | Held-out operating points, calibrated uncertainty, physical reference checks |
| 3 | Electron transport closure | Effective anomalous collision rate or transport tensor | Positivity/dissipation constraints and complete coupled trajectory validation |
| 4 | Transient flow/state model | Density, velocity moments, temperature, current, spoke statistics | Conservative native fluxes, spectral checks, stable long rollouts |
| 5 | Particle-noise estimation and reduction | Moment estimates with an uncertainty estimate | Preserve inventories, face continuity, real mode amplitudes and phase |
| 6 | Adaptive computational effort | Where to add particles, refine cells, or refresh a field | Error estimator checked against independent refinement |

The first task can be attempted before every physical closure is calibrated, because the final accepted solution still solves the original discrete equations. Even then, it accelerates only that discrete problem; it does not repair an inaccurate mesh. Tasks two through six need training labels with explicitly known numerical and physical limits.

### Predict flow distributions before individual particle paths

Useful targets include neutral and ion density, mean velocity and velocity spread, electron temperature, ionization rate, exit angular/energy distributions, discharge current and spectrum, wall heat flux, and impact energy/angle distributions. These directly support operating and design questions. A surrogate can later estimate integrated momentum flux and power-based performance metrics, provided the diagnostic includes all relevant mass, pressure, and energy terms.

The first flow model should predict distributions and conservative moments. Exact long-time paths of individual computational particles are poor targets because particle weighting, stochastic collisions, and instability phases can change while the physically useful statistics remain similar. Particle birth, death, splitting, and merging also make a fixed particle-to-particle training target fragile.

Use the cylindrical geometry in the model itself. Angular layers must be periodic; radial and axial boundaries must retain their physical meanings. Vector components need basis-aware transport between locations. Weight field errors by cylindrical cell volumes, and predict oriented face fluxes with the correct face areas. A reasonable later architecture combines Fourier operations around the periodic angle with finite-volume or graph operations in radius and axial position. [Fourier neural operators](https://arxiv.org/abs/2010.08895) provide a research precedent for learning maps between function fields; their benchmark results on other PDEs are not a promised speedup for this thruster.

Start with small models and establish a baseline. A quadratic response surface, Gaussian-process surrogate, or compact neural model can be more informative than a large architecture when there are few trustworthy runs. Compare against simple interpolation, previous-state warm starts, extrapolated warm starts, ordinary preconditioning, and reduced-order models before attributing a gain to ML.

### Electron transport is the highest-value physics opportunity

The present anomalous collision coefficient is one of the major closures that a learned model might improve. Train from resolved kinetic subproblems and suitable experimental measurements, with local magnetization, density and temperature gradients, field orientation, wall distance, and relevant history or nonlocal information. Express nonnegative rates through a positive parameterization. Separate dissipative tensor components from the skew Hall contribution so that fitting does not introduce arbitrary negative dissipation.

A good fit to a collision-frequency profile is insufficient. [Marks and Jorns (2023)](https://thomasmarks.space/files/marks_jorns_2023_psst_challenges.pdf) found that Hall-thruster closures that matched inferred profiles could depart substantially after being coupled into the simulation. Therefore validate complete evolutions: current, ion velocity, temperature, ionization location, power partition, spectra, and wall loads together. Fit several independent observables; otherwise missing cathode, wall, or magnetic physics may be absorbed into an apparently successful transport coefficient.

### Numerical error and particle noise require different treatments

| Issue | What it means | Appropriate response |
| --- | --- | --- |
| Particle sampling noise | Too few computational particles to estimate moments precisely | More particles, improved loading/estimators, or validated conservative denoising |
| Incomplete linear/nonlinear solve | The selected discrete equations were not solved accurately | Residual-controlled iteration, better preconditioning, or a checked ML starting guess |
| Spatial/timestep error | The discrete equations poorly approximate the continuum model | Better discretization and refinement; learn a correction only with independent fine references |
| Physical model discrepancy | Missing or inaccurate electron, wall, cathode, reaction, or material physics | Additional physics and calibration against independent measurements |
| Real plasma fluctuation | A physical instability, oscillation, or intermittent impact | Preserve it and evaluate its effect; do not remove it merely because it looks noisy |

A denoiser must be compared against a credible classical baseline. [Picklo and colleagues](https://arxiv.org/abs/2308.12807) studied SIAC filtering of PIC moment data and examined its Fourier-space behavior. Such methods provide a useful comparison; they are not ML. For this project, save the raw moments and every applied correction. Check angle/time spectra, phase, growth rate, ion flux, heat flux, inventories, and current continuity. A filter that preserves total mass while destroying an important azimuthal mode still fails.

A future low/high-statistics pair must represent the same physical distribution or aligned ensemble statistics. Two independently evolved turbulent trajectories will not necessarily have pointwise matching phases. Training one to reproduce the other can teach artificial phase averaging. Initially use frozen-state resampling, controlled manufactured perturbations, and ensembles with known mode content, followed by tests inside the coupled solver.

### Uncertainty and active selection of new runs

Separate uncertainty from particle sampling, numerical resolution, input/material parameters, surrogate prediction, and missing physics. A narrow ML prediction interval cannot certify the original solver or physical model. [Eckels and colleagues’ Hall-thruster uncertainty study](https://link.springer.com/article/10.1007/s44205-024-00079-w) illustrates the importance of remaining model discrepancy after calibration.

Split data by complete simulation, operating point, geometry, and random seed as appropriate. Adjacent snapshots from one trajectory must not be scattered between training and test sets. Keep final tests untouched until selection is complete. Evaluate separate held-out geometry and operating-regime tests, not just interpolation among nearby points.

Select new expensive simulations where uncertainty is high, where a physical constraint fails, or where a design decision is sensitive. Preserve the failed cases in the dataset with their status. Do not silently accept an out-of-range input by clipping it into a training box. The operating-envelope model should report that it needs a physical solve.

## 5. The ML prototype that is actually included

`src/hallcyl/ml_assist.py` is a small NumPy/SciPy implementation with seven passing tests. It requires no deep-learning package and is disabled in the coupled driver. It contains a standardized quadratic ridge surrogate, an empirical training-domain gate, a local current-conservation projection, and a true-residual correction wrapper with a physical fallback. No learned denoiser or learned electron closure is inserted into the discharge.

The executed study generates **81 synthetic steady current-closure cases** on a 3 × 8 × 6 grid. It varies anode potential, reference magnetic field, collision frequency, and density modulation. Temperature and geometry are fixed. The split holds out entire operating points: 49 for fitting, 16 for empirical error calibration, and 16 untouched test points. The outputs are 144 cell potentials and 504 oriented face currents. The training data do not contain measured thruster results, particle trajectories, transient spokes, or erosion.

| Relative L2 error on the 16 final test points | Median | Worst point |
| --- | ---: | ---: |
| Potential field | 2.1690% | 6.7813% |
| Raw current field | 29.3348% | 194.3991% |
| Current after conservation projection | 6.0515% | 34.9091% |

The projection uses boundary currents from the reference solver. Therefore its improvement is conditional on already knowing those boundary currents; it is not an autonomous prediction of discharge current and not an ML-only gain. It preserves the supplied boundary values and enforces local continuity to a maximum residual of 3.2641e-13 A, while leaving constitutive transport and energy correctness unverified. The remaining current error demonstrates the difference between conservation and accuracy.

All 16 final test inputs pass the feature-domain gate, including the largest-error cases. A gate that detects extrapolation does not certify accuracy inside its bounds. Fourteen of the 16 test points fall inside the empirical calibration-error radius; that statistic is not a guaranteed 95% uncertainty interval. The independent review verified disjoint splits, training-only normalization, exact saved-model reproduction, and matching source hashes. It found no train/test leakage into the fitted coefficients; the projection's extra reference boundary information is separately disclosed.

The potential proposal was also tested as a warm start for a native cylindrical Poisson correction problem. The right-hand side was manufactured as the Poisson matrix applied to a reference potential. This checks the correction mechanism; it is not a benchmark of accelerating the full hybrid current solve. Both baseline and assisted calculations target the same true relative residual of 1e-10.

| Measured correction benchmark | Ordinary start | ML proposal plus correction |
| --- | ---: | ---: |
| Median CG iterations | 26 | 25 |
| Total CG iterations over all 16 cases | 352 | 400 |
| Median timed solve/correction and acceptance | 0.3583 ms | 0.3966 ms |
| Summed timed solve/correction and acceptance | 5.0833 ms | 6.2325 ms |
| Largest relative solution error | 2.5225e-11 | 3.2173e-11 |

**The measured assisted correction was slower. No speedup is claimed.** Aggregate iterations increased 13.6% and the summed recorded solve time increased 22.6%, with inference additional. The median iteration count alone conceals that aggregate loss. These small timings do not establish end-to-end runtime: data generation, fitting, prediction, matrix assembly, transfers, and any fallback must be counted in a real accelerator benchmark. The value of this prototype is that its failures, correction size, residual, and timing are visible and reproducible.

The future integration contract is: produce a proposal, check its input domain, solve the original physical correction, check residual and model-specific conservation/energy conditions, then accept or use the ordinary solve. The present wrapper falls back when a returned candidate fails its acceptance check; exceptions raised by the supplied solver or callback propagate. It does not yet recover automatically from those exceptions. Model loading also needs stronger units, shape, finiteness, mesh/operator, and provenance binding before coupled deployment.

A small correction is not automatically a correct solution, and a small residual in an unconverged discretization is not physical validation. `docs/ML_ASSIST_V5.md` documents the actual APIs, training split, stored weights, limits, and reproduction commands. `docs/ML_INDEPENDENT_REVIEW_V5.md` records the separate audit.

## 6. Architecture and data ownership

| Module | Responsibility |
| --- | --- |
| `mesh.py`, `open_transport.py` | Cylindrical metrics, oriented faces, electron current and energy |
| `xenon.py`, `src/hallcyl/data` | Xe/Xe+ motion, injection, ionization, charge exchange, runtime rates |
| `material_magnetics.py`, `current_graph.py` | Winding/core magnetostatics and closed plasma/return paths |
| `thermal_mesh.py`, `surfaces.py`, `boundary_energy.py` | Wall temperature, material impacts, paired sheath/heat transfers |
| `hardware.py`, `power.py`, `windings.py` | Feed, cathode, electrical supply, winding/circuit components |
| `device.py`, `energy_audit.py` | Coupled hybrid driver and independent accounting checks |
| `geometry_restart.py` | Conservative uniform-wear geometry restart |
| `coupling.py`, `simulation.py`, `jax_solver.py` | Electrostatic particle reference and optional JAX Poisson solver |
| `electromagnetics.py`, `em_simulation.py` | Separate compatible full-Maxwell particle/circuit reference |
| `ml_assist.py` | Optional surrogate, domain gate, projection, residual correction |

The coupled step moves heavy particles, records exact face and boundary transfers, applies reactions and energy budgets, closes electron current with the supply, updates electron energy and wall exchanges, and refreshes slower magnetic, thermal, and hardware states at declared intervals. The implementation order is in `device.py`; an alternative integrator must preserve the same ownership of each transfer. Store iteration convergence and subcycling intervals in every result.

Every run should retain the complete input configuration, code/data hashes, random seed and generator state for restart, numerical tolerances, mesh, timestep, refresh intervals, particle weights/counts, boundary fluxes, residuals, range-extension/floor counters, and energy ledgers. For ML, also retain model hash, training-data provenance, feature transformations, gate decisions, correction norms, fallback counts, and the unmodified physical inputs. Never substitute an ML-smoothed plot for raw evidence.

## 7. Installation, execution, and reproducibility

Create a Python 3.10 or newer environment on the M1. The required device code uses NumPy/SciPy on CPU with float64. This is the accuracy baseline. JAX is optional for the existing electrostatic reference; install the `jax` extra alongside `plots` to run optional CPU tests without skips. According to [Apple’s JAX Metal documentation](https://developer.apple.com/metal/jax/), the plugin is experimental and its unsupported types include float64 and complex64/complex128. A direct move of this reference solver to Metal therefore requires a separate precision and functionality check.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'

python -m hallcyl device-run \
  --config configs_device/quick_device.json \
  --output outputs/quick --progress

python -m hallcyl device-run \
  --config configs_device/device_reference.json \
  --output outputs/device --progress

python scripts/verify_release.py
python scripts/study_open_transport.py
python scripts/study_initial_current_spatial.py --include-finest
python scripts/audit_radial_boundary_gradient.py
python scripts/study_ml_assist.py
```

The independent component and restart examples and the device energy audit can be reproduced separately:

```bash
python -m hallcyl components-run \
  --output outputs/components --plots

python - <<'PY'
from hallcyl.geometry_restart import run_uniform_restart_demo
from hallcyl.energy_audit import audit_device_output_directory
run_uniform_restart_demo('outputs/uniform_restart')
audit_device_output_directory('outputs/device')
PY
```

The current implementation is not wholly differentiated through JAX: particle creation/absorption, stochastic collisions, sparse material/current solves, and surface changes require additional design before gradients through the entire simulation are reliable. Start with differentiable deterministic subproblems or ensemble objectives, and check selected derivatives against finite differences. Treat events and random sampling explicitly.

For larger GPUs, first profile the real workload. Useful targets include particle pushing/deposition, batched rate evaluation, iterative field kernels, cached current-source operations, and small ML inference batches. The existing tiny direct-solve examples may not benefit from a GPU. Keep a float64 CPU oracle, test mixed precision against it, and measure complete physical time advanced per wall-clock time. Metal acceleration has not been benchmarked in this release.

The quick configuration is a small software demonstration with a simplified winding path. The reference configuration uses the finite pack and illustrative core. Both remain coarse research cases. The separate commands `em-run`, `run`, `power-run`, and `components-run` retain their own model scopes; consult their configuration README files before comparing outputs.

## 8. Next development work and acceptance gates

### Gate A: trustworthy current and particle-field coupling

Implement and compare the improved anisotropic current discretization described in Section 3. Establish manufactured solution behavior, wall/electrode consistency, and a stable refinement trend for fixed-state terminal current and local fields. Set tolerances before reviewing the results. An initial engineering target could be less than 2% change in selected integrated quantities over the last two refinements, accompanied by local-field and flux checks; that is a proposed project gate, not a universal physics criterion or an achieved result.

Next reduce the measured ion particle-work/face-work inconsistency through compatible deposition, interpolation, and time centering in the open hybrid. Demonstrate its behavior under refinement and preserve the independent audit. Do not force the audit to close by adding a fitted energy correction. Repeat the bounded stochastic studies after the discretization changes, with enough seeds to distinguish numerical effects from particle variance.

### Gate B: calibrated device, boundaries, and material inputs

Obtain actual channel geometry, coil turns and conductor paths, return-current routing, measured field maps at several currents, core B–H/temperature data, winding resistance versus temperature, thermal contacts/emissivity, xenon flow conditions, supply response, and cathode operating data. Calibrate each component against its own measurement before tuning the plasma transport closure.

Required plasma validation should include measured discharge voltage/current and spectrum, ion velocity or energy distributions, plume angular current, wall temperature or heat load, and a thrust or momentum measurement where available. Keep some operating points entirely outside calibration. Identify measurement uncertainty and probe disturbance where relevant. The framework does not contain these hardware measurements, and strict calibration mode should remain available to reject generic fixtures.

### Gate C: longer physical evolution and electromagnetic completion

After the current and energy gates, advance long enough to assess the specific phenomenon: statistically sustained plasma oscillations, slower thermal settling, and wear require different durations. Select duration from measured transients and convergence of statistics, rather than treating the 0.4 microsecond startup as representative operation.

For dynamic magnetic feedback, choose a physically consistent induction model suitable for the desired frequencies. Extend the compatible electromagnetic/circuit approach to open boundaries and material constitutive work, including actual return paths and flux linkage. Demonstrate Faraday induction, charge/current compatibility, divergence control, reciprocal terminal work, and energy transfer. Include nonlinear material loss mechanisms only with explicit energy accounting and data support. Preserve a quasistatic mode when its error is demonstrably acceptable for the observable of interest.

### Gate D: ML that improves a measured objective

Only expand the operating-envelope training set after numerical-quality labels are available. Keep the small ridge model as a baseline. Test an ordinary previous-state start and a classical preconditioner before a learned starting guess. Count inference, correction, fallback, and data-transfer costs. Report the largest and percentile errors, not only median error.

For a flow surrogate, hold out complete trajectories and operating regimes; test long rollouts, integrated outputs, mode spectra, and energy/particle budgets. For a learned closure, compare coupled outcomes against kinetic references and independent measurements. For a denoiser, compare against more particles and a conventional conservative filter at equal total cost. Treat deployment outside the supported envelope as a request for a physical solve.

Proposed success means lower total cost at the same independently checked accuracy, or improved predictive accuracy at the same cost. It does not mean a smoother animation, a lower training loss, or a model that agrees with its own biased labels. Exact conservation is necessary for some model contracts, but does not establish correct transport or hardware performance.

### Gate E: useful design decisions and lifetime predictions

Build design comparisons from validated quantities and uncertainties: magnetic-current/power sweeps, channel geometry, mass flow, wall material, cathode setting, and cooling assumptions. Confirm candidate improvements with an independent finer simulation and, where possible, measurement. Extend wear to nonuniform geometry only after conservation during remap and the actual erosion laws are established.

The intended high-quality result is a simulator that gives a reproducible prediction, a stated operating envelope, an uncertainty estimate, and a visible reason to trust or reject the result. The current release provides the architecture, component implementations, failure checks, and evidence needed to work toward that standard without concealing the unresolved numerical problem.

## 9. Evidence map

| Evidence location | What it establishes |
| --- | --- |
| `sample_results/verification/verification_v5.json` | Executed test counts, environment, logs, source hashes |
| `sample_results/v5_numerics/tsc_refinement.json` | Fixed-grid temporal behavior of the TSC electrostatic reference |
| `sample_results/v5_numerics/open_transport_spatial_v5.json` | Manufactured unmagnetized/radial/tilted current-closure behavior |
| `sample_results/v5_numerics/initial_current_spatial` | Unresolved fixed-state device-current grid sensitivity and diagnosis |
| `sample_results/device_v5` | Short coupled startup, raw fields/particles/history, independent energy audit |
| `sample_results/device_sensitivity_v5` | Three-seed timestep/particle studies and field-refresh comparison |
| `data/magnetic_verification_v5` | Magnetic material, interface, source projection, exterior-domain checks |
| `data/magnetic_current_graph_verification` | Closed path continuity and quadrature study |
| `sample_results/thermal_hardware_wear_v5` | Separate imposed thermal/feed/supply/charging/wear fixtures |
| `sample_results/uniform_wear_restart_v5` | Conservative uniform geometry remap and field rebuild |
| `sample_results/v5_ml` | Training split, portable model, untouched test predictions, correction benchmark |

