# Hall thruster simulation architecture

## Purpose and baseline

Build a research framework for a conventional annular xenon Hall thruster. Start with CPU execution on an Apple Silicon Mac, then add a GPU implementation for kinetic calculations. The main engineering target is an axisymmetric axial-radial hybrid model: kinetic ions and neutrals, fluid electrons, an electrostatic potential solve, electron energy transport, a solid thermal model, an applied magnetic field model, and power-supply and propellant-feed dynamics. A separate axial-azimuthal kinetic branch is required for electron drift instabilities and rotating structures.

The supplied Python code is **version 0, a prescribed-field development demonstrator**. It advances one-dimensional heavy-species transport and nonlinear thermal/circuit components. Electric field and electron temperature are prescribed. Its magnetic field affects a mobility diagnostic, not the discharge solution. It does not solve a plasma electron-energy budget or predict calibrated device performance. Every result must preserve this distinction. The design specification describes the target model, not features already implemented.

This choice makes the first implementation small enough to inspect and verify while retaining a clear route to physical closure. HallThruster.jl provides a useful independent reference for the next one-dimensional stage because it solves self-consistent discharge current, electric field and electron energy with documented verification cases: [physics](https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/) and [verification](https://um-pepl.github.io/HallThruster.jl/dev/explanation/verification/).

## Fidelity levels

| Level | Geometry and model | Questions it can address | Required exit evidence |
|---|---|---|---|
| V0, delivered | 1D axial heavy-species fluid transport; prescribed electric field and electron temperature; thermal/circuit ODEs | Software behavior, mass bookkeeping, imposed flow perturbations, simple thermal and coil responses | Conservation and analytic component tests; reproducible output metadata |
| V1 | Self-consistent 1D quasineutral fluid discharge | Mean discharge structure, response to flow and field changes, candidate breathing oscillations within a specified closure | Manufactured solutions and matched LANDMARK Case 3; current and energy budgets |
| V2, engineering target | Axisymmetric r-z hybrid kinetic ions/neutrals plus electron fluid | Wall fluxes, radial losses, charge exchange, nonuniform heating, geometry and field topology | Particle tests, mesh/particle/time convergence, measured field and thermal maps, independent device data |
| V3 | Axial-azimuthal electron-ion PIC/MCC sector or annulus | Electron drift instability, azimuthal transport, mode growth, spoke-related physics within represented domain | LANDMARK kinetic benchmark, sector-length and noise studies, sufficient run duration |
| V4 | Selected 3D near-field plume, cathode and geometry coupling | Azimuthal asymmetry, cathode placement, thrust-vector changes, plume impingement | Cathode and facility calibration, angular distributions, independent validation |

An r-z model cannot resolve nonaxisymmetric spokes. An axial-azimuthal slice does not simultaneously resolve inner and outer wall structure. A full annulus is needed when the admissible azimuthal wavelengths matter. “Hybrid PIC” must specify which species are kinetic and which field equations are solved.

## Module contracts for the target solver

These interfaces are design contracts to implement as the corresponding milestones begin. They are not claims that a production backend exists in this archive.

| Module | Inputs | Outputs and invariants |
|---|---|---|
| Geometry and mesh | CAD-derived boundaries, material IDs, cell faces and volumes | Axisymmetric cell volume pi*(r_outer^2-r_inner^2)*dz; face areas; outward normals; no Cartesian-volume substitution |
| Heavy particles | Positions, three velocity components, physical weights, species and charge state, fields | Particle transport, boundary fluxes, deposited moments; preserve physical atom number under splitting/merging |
| Collisions and chemistry | Local electron distribution closure, particle distributions, rate data | Equal and opposite transfer ledgers for atoms, charge, momentum and energy; bounded event probability |
| Electron closure | Ion moments, neutral density, B vector, wall states, cathode/anode conditions | Potential, electron current, electron energy, residuals; no independent arbitrary prescription of both current and voltage |
| Sheaths and walls | Incident distributions, material state, wall voltage or dielectric charge | Absorption, reflection, secondary emission, heat, sputtering; one signed flux/energy convention |
| Solid thermal | Heat flux by surface patch, coil Joule heat, radiation environment | Component temperatures and heat flows; thermal energy balance |
| Magnetics | Coil currents, temperatures, measured field map or geometry and B-H data | Br and Bz on mesh; divergence and interpolation checks; permeability state if nonlinear |
| Electrical circuit | Supply command, actual discharge and coil currents, capacitor and inductive state | Terminal voltage/current and power; include saturation-dependent flux linkage when warranted |
| Feed/plenum | Valve command, plenum pressure and gas energy, wall accommodation, injector geometry | Particle injection distribution and mass/momentum/energy flux, rather than density alone |
| Coupler | Time-window-averaged fluxes and slow state | Converged exchange, budget ledger and rejected-step history |
| Diagnostics | Solver state and boundary ledgers | Profiles, spectra, performance definitions, uncertainties and fidelity metadata |

State arrays must be contiguous, explicit in units, and separate from plotting and serialization. Use structure-of-arrays particle storage so a later GPU backend can retain the same logical model without host-device copies in the time loop. Keep chemistry data as tables with immutable provenance. Use configuration objects rather than hidden global parameters.

## Recommended numerical sequence

1. Validate geometry, materials, reaction data and boundary conditions. Determine whether the selected fidelity can answer the requested observable. Reject a request for spoke amplitude from an axisymmetric calculation.
2. Solve or load the cold applied magnetic field. Record current, temperature and map provenance. Check vector units, orientation and solenoidality away from interpolation error.
3. Initialize a small explicitly recorded seed plasma, neutral inflow, electron energy and wall state. Separate ignition transients from established operation; the supplied demonstrator does not model cathode ignition or breakdown.
4. For a fast plasma step, predict particle moments and neutral density, solve electron current continuity and potential, advance electron energy and reaction sources, push particles, then correct the coupled state. A nonlinear implicit solve or a controlled predictor-corrector iteration is preferable to an unmonitored one-pass update.
5. Accumulate boundary currents, wall heat, neutral accommodation and particle exhaust over a physical averaging window. Never average away the oscillation being studied.
6. Advance slow thermal, coil and feed states using the accumulated powers and fluxes. Recompute field and injection conditions. Iterate the outer coupling until the chosen state-change and residual tolerances pass.
7. If a wall, field or injection update is too large, reduce the slow time step. If nonlinear iteration fails, reject the step rather than clipping potential, charge or temperature into an apparently stable answer.
8. Write checkpoints with all state needed for a deterministic continuation, including random-number state in kinetic versions, adaptation history, material state and case provenance.

For a steady thermal operating point, plasma-window averaging followed by a thermal equilibrium solve is appropriate only after checking that the plasma statistics and the thermal boundary conditions are stationary. For startup, shutdown or temperature-induced mode transitions, evolve real physical slow time. A frozen-plasma thermal run is a useful component test, not proof of a coupled warm-start solution.

## Magnetic-field implementation

Begin V1/V2 with an externally supplied vector field map measured or computed for the actual magnetic circuit. In a linear material range, unit-current basis maps can be superposed. Once pole material saturates, solve the nonlinear magnetostatic problem or interpolate a validated map family indexed by current and temperature; scalar multiplication of one map cannot change topology correctly.

The standalone `extras/vacuum_coils.py` provides a divergence-free vacuum reference by direct Biot-Savart integration around circular current loops. Its tests compare the on-axis field to the closed form and verify symmetry, superposition and decreasing discretized divergence under refinement. It intentionally contains no ferromagnetic pole pieces, B-H law, hysteresis, eddy currents or plasma self-field. It exports the proposed `r_m,z_m,B_r_T,B_z_T` map format. This module is not wired into the prescribed-field discharge.

The circuit target is V = R(T)*I + d(lambda(I,T))/dt. A constant-inductance circuit and a saturating B proxy are acceptable as explicitly separate component demonstrations; they do not define an energy-consistent saturating magnetic circuit. A predictive magnetothermal model requires flux linkage and stored/coenergy conventions consistent with the field solution. Model coil and core temperatures as separate states when their thermal differences matter.

Before deciding that the applied B field is fixed, estimate plasma beta and a current-induced perturbation scale, then compare a self-field estimate with the applied field. Low beta alone is not a complete proof that discharge-current magnetic fields are negligible. Add Maxwell or quasistatic induction only when the ordering and validation target require them; electrostatic Hall-discharge modeling and thermal magnetostatics are separate field problems.

## CPU and GPU strategy

Use NumPy and double precision for reference solvers and bookkeeping on the M1. Add compiled CPU kernels only after profiling identifies particle, collision, deposition or sparse-solve costs. Do not assume CUDA, HIP or SYCL code executes on Apple Metal. An optional Metal experiment should reproduce CPU conservation and benchmark results before becoming a supported backend.

For the kinetic branch, investigate a WarpX adapter based on the published axial-azimuthal Hall-thruster benchmark implementation: [Marks and Gorodetsky, 2025](https://link.springer.com/article/10.1007/s44205-025-00133-1). Use upstream particle management, deposition, electrostatic solvers and GPU execution where they match the case. The built-in [WarpX ion-scale hybrid model](https://warpx.readthedocs.io/en/latest/theory/models_algorithms/kinetic_fluid_hybrid_model.html) is not automatically the same closure as an externally driven, weakly ionized Hall discharge with sheaths and collisional electron transport.

Do not start with a rewrite of an entire PIC runtime. First reproduce a published case through a thin adapter, then add Hall-specific collisions, wall models and coupling. Keep the independently verified CPU model as a reference. Preserve units, reaction semantics and flux ledgers between backends. Particle sorting, merging, mixed precision and resampling require physics regression because they can alter distributions and heating.

## Reproducibility and data schema

Every run must preserve: configuration; source revision or archive checksum; code version; dependency versions; CPU/GPU model; floating-point precision; seed; mesh/particle/time resolution; field-map identity; collision/material dataset identity, units, valid range and checksum; closure coefficients; averaging window; stopped/rejected step counts; convergence and conservation residuals; and the capability label of the solver.

The first version writes CSV, NPZ and JSON. V2 should use a documented HDF5/openPMD-style hierarchy for field, particle and boundary data. Diagnostics should be understandable without the originating Python process. Include cumulative balance terms, not only a final residual. Refuse silent extrapolation of reaction or material tables; the permitted interpolation and extrapolation policy is part of the case.

Keep field data, experimental observations and calibration parameters separate. Never overwrite a measured diagnostic with a model prediction. Separate calibration operating points from held-out validation points, and report uncertainty in both. A reasonable visual match is not a quantitative validation claim.

## Performance observables

Compute thrust from a declared control-volume momentum balance, including relevant pressure and incoming flux terms. An exit ion momentum-flux diagnostic alone omits neutral exhaust, divergence, wall interactions and other terms and must be labeled accordingly. Use total supplied propellant, including cathode flow when relevant, for system specific impulse. Distinguish anode efficiency from total system efficiency: coil power, cathode power and supply losses belong in the latter. Track ion charge fractions, divergence, ion utilization and electron current separately rather than collapsing all behavior into one efficiency.

A PSD peak under an imposed sinusoidal inlet is a forced response. To claim self-excited breathing, use an autonomous discharge model with steady forcing, demonstrate growth or persistence after a small perturbation is removed, and perform mesh/time/closure/averaging checks. To claim an azimuthal instability, also vary azimuthal extent and particle noise. These are development acceptance requirements, not results already established by this package.
