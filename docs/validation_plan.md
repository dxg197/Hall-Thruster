# Verification, validation, and experiment plan

Date: 12 December 2026. Target: a conventional annular xenon Hall thruster, with an M1-compatible reduced starter and later GPU-capable kinetic models.

## 1. Claims and evidence levels

This plan distinguishes numerical verification (solving the selected equations correctly), code comparison (reproducing another implementation with matching assumptions), experimental validation (comparison with measurements), and calibration (estimating model parameters from measurements). Passing one does not establish the others. All tolerances below are proposed engineering gates for this project, not achieved performance or a universal standard.

The supplied v0 starter is a prescribed-field, prescribed-electron-temperature transport demonstration with a nonlinear thermal and coil-circuit model. It does not solve the electron energy equation or a self-consistent discharge potential. Its magnetic field changes an electron mobility diagnostic; that diagnostic is not a self-consistent feedback into the plasma field solution. Therefore it must not be described as a validated Hall discharge solver, a prediction of anomalous transport, or an energy-closed thruster model. The first major upgrade is electron current continuity plus potential and energy closure.

Every output should carry a fidelity label, model options, numerical settings, random seed if applicable, provenance of material/rate tables, and the source revision. Keep separate directories for synthetic demonstrations, mathematical verification, published benchmark reproduction, calibration, and held-out experimental validation.

## 2. Ordered development gates

| Gate | Scope | Evidence required before advancing |
|---|---|---|
| V0 | Current reduced starter | Conservative neutral/ion conversion and transport; nonnegative states; accounted boundary fluxes; independently verified thermal/circuit updates; unambiguous prescribed-field labeling. |
| V1 | Self-consistent 1D discharge | Electron energy and current equations; voltage and current residuals; manufactured solutions; species/energy accounting; all selected LANDMARK case-3 assumptions reproduced. |
| V2 | Axisymmetric r-z hybrid model | Particle transport with cylindrical volume factors; conservative deposition; kinetic neutrals; wall fluxes and sheath closure; converged field-aligned/anisotropic transport. |
| V3 | Coupled device model | Solid conduction/radiation, measured magnetic maps or nonlinear magnetostatics, coil circuit, gas thermal accommodation and injector response; independent component measurements. |
| V4 | Azimuthal kinetic physics | LANDMARK local E-cross-B benchmarks; particle/time/grid/domain convergence; mode spectra and transport compared over multiple seeds. |
| V5 | Device prediction | Held-out operating points and transients; experimental uncertainty; calibrated-parameter uncertainty; documented applicability limits. |

Do not postpone V0 conservation checks until a GUI or GPU backend exists. Conversely, do not spend GPU resources optimizing an unverified closure.

## 3. Elementary verification cases

The following tests are deliberately simpler than an operating thruster so that the expected answer is independent of the implementation.

**Species transport and chemistry.** Advect a smooth periodic density profile with prescribed velocity and compare with its translated analytic solution. Test open-boundary advection against integrated inlet and outlet fluxes. In a uniform isolated cell, compare neutral-to-ion conversion with an exponential solution when electron density is frozen, or with the analytic logistic solution when quasineutral electron density follows the created ions. Verify the xenon-nucleus inventory in both cases. A multicharge upgrade must conserve nuclei and account for electron production by stoichiometry. Test ionization thresholds, out-of-range rate-table queries, and interpolation at table knots. Extrapolation must be an explicit model choice.

**Ion dynamics.** Check constant-field acceleration against \(v(t)=v_0+qEt/m\) and the corresponding position. For kinetic particles, check a uniform-B gyro-orbit, kinetic-energy constancy with E=0, and E-cross-B drift. A cylindrical particle pusher must also conserve angular momentum in the appropriate force-free test; cylindrical metric terms cannot be omitted.

**Electron subsystem.** Before coupling chemistry, compare a constant-coefficient drift/diffusion solution with an analytic profile and imposed terminal voltage. Add manufactured density, temperature, and potential profiles with independent source terms. Demonstrate the expected spatial and temporal order on smooth solutions. Inspect both the linear/nonlinear solver residual and the physically integrated voltage/current residual. Tight linear tolerances do not establish discretization accuracy.

**Thermal subsystem.** Compare an isolated lumped heat capacity under constant power with \(T=T_0+Pt/C\); check a linear thermal-resistance network against its analytic exponential. For nonlinear radiation, verify the equilibrium using an independently evaluated heat balance. For distributed solids, use a 1D slab conduction solution before temperature-dependent conductivity or radiation view factors. An isolated two-body conduction exchange must preserve total thermal energy.

**Circuit and magnetics.** Verify an RL circuit step, the zero-inductance limit if supported, and \(I^2R\) heating. Compare current-driven and voltage-driven cases as resistance changes with temperature. Test vacuum coil fields against an analytic circular-loop axis solution; verify magnetic divergence to the method's expected accuracy and map interpolation against withheld points. A vacuum coil field is not a validated ferromagnetic magnetic circuit. Nonlinear B-H material data, temperature dependence, and hysteresis require their own tests when introduced.

**Surface processes.** Test a nonemitting floating-sheath limit before secondary emission. Test diffuse reemission against a flux-weighted half-range Maxwellian, not an unweighted Maxwellian. For charge exchange, verify the neutral/ion identity exchange, momentum and energy limits, and sampled collision probability in a controlled homogeneous gas.

## 4. Conservation diagnostics

Maintain cumulative boundary and source ledgers using the same accepted time step as the state update. Do not calculate balances only from sparsely saved snapshots.

For xenon nuclei, define

\[
R_M(t)=M(t)-M(0)-\int_0^t
[\dot m_{\rm in}-\dot m_{\rm out}-\dot m_{\rm retained}+
\dot m_{\rm desorbed}]\,dt.
\]

Ionization changes charge state, not xenon mass. Wall recombination changes the neutral source and wall energy transfer; it is not an untracked disappearance of particles. Report absolute mass residual and its normalization by total injected mass or initial inventory, with a documented small-denominator convention.

For charge, include all electrode, wall, plume, and emitted-electron currents, together with stored plasma and dielectric surface charge when the model evolves them. In a quasineutral interior, check current continuity and the boundary/circuit compatibility separately. An algebraic neutrality constraint does not prove that the external current circuit closes.

For energy, list each modeled reservoir: heavy-particle kinetic energy, electron internal energy, ionization/excitation bookkeeping, solid thermal energy, and electromagnetic/circuit energy when evolved. Record electrical terminal power, injected particle enthalpy, beam/outlet power, wall exchange, radiation, and mount conduction. Distinguish internal transfers from external sinks. A sheath energy loss deducted from electrons and deposited at the wall is one transfer, not two independent losses.

The v0 transport model has prescribed fields and temperatures. Report their work/heating implications as diagnostics where implemented, but state that the plasma energy balance is not closed. The lumped thermal subsystem may pass its own balance without the complete discharge passing an energy balance. If numerical kinetic-energy dissipation is inferred from before/after states, its inclusion can make the residual an accounting identity; verify electric work and boundary energy flux independently in analytic tests rather than treating that residual alone as proof of energy accuracy.

Proposed acceptance targets: deterministic conversion and closed-box exchange should conserve to floating-point accumulation accuracy; full transport mass residual should initially be below \(10^{-6}\) of the relevant inventory in controlled tests. Later particle models may use a looser tolerance justified by macro-particle weight and boundary sampling. Once the full discharge energy equation exists, aim for less than 1% mean unexplained power over a stationary averaging window and demonstrate reduction with solver/time refinement. Never hide corrections behind clipping; count corrected particles, charge, mass, and energy.

## 5. Published benchmark ladder

### LANDMARK case 3: self-consistent axial discharge

This is the first discharge-level comparison after V1. The community definition prescribes a magnetic profile, transport assumptions, and simplified electron-wall losses while solving the electric field and ionization coupling. Different model assumptions can alter even the presence of low-frequency oscillations. Reproduce the specification before adding thermal feedback, complex walls, or a different anomalous mobility. [V1]

Archive the exact benchmark document and input data version. Match geometry, neutral injection, anode recombination, viscosity where specified, reaction fits, electron heat conductivity, energy-loss closure, and boundary conditions. Compare time means and fluctuation measures of ion/neutral density, electron energy, potential, field, discharge current, and ion velocity. Use the organizer's results as one reference and a pinned HallThruster.jl run as an independent implementation comparison. HallThruster.jl documents manufactured-solution checks and reproductions of the three case-3 loss settings; it also identifies its own modeling assumptions. [V2,V3]

Agreement with another reduced model verifies the common equations; it does not validate wall temperatures, erosion, or a real thruster's turbulent transport.

### LANDMARK cases 1, 2a, and 2b: azimuthal kinetic physics

Use these after adding kinetic electrons and a resolved azimuthal coordinate. Case 2a treats axial-azimuthal dynamics with a prescribed ionization profile. Consequently it can assess the E-cross-B instability implementation but cannot demonstrate neutral-depletion breathing feedback. Case 2b adds radial wall effects with an imposed axial field. [V4,V5]

Compare averaged transport, field/particle moments, mode frequency and wavenumber spectra, and energy transfer, following the exact published boundary/reinjection rules. Repeat with larger azimuthal period: a narrow periodic sector restricts the admissible modes and can change the inferred mobility. These local benchmarks are not a complete annular thruster or plume validation.

## 6. Experimental measurements and comparison metrics

| Measurement | Simulation quantity | Main interpretation issue |
|---|---|---|
| Calibrated thrust stand | Net axial momentum flux and pressure contribution, with control-surface convention | Mount, tare, facility, and cathode contributions. |
| Discharge voltage/current traces | Terminal power, mean current, RMS and spectrum | Probe bandwidth, supply impedance, cable capacitance, time synchronization. |
| Calibrated xenon flow and plenum pressure/temperature | Nucleus injection rate and inlet velocity distribution | Species-specific flow calibration, leaks, injector conductance. |
| Hall-probe field map over coil currents and temperatures | Br/Bz, peak position, wall tangency, topology | Probe alignment, magnetic material state, temperature dependence. |
| Thermocouples and calibrated IR | Temperatures at actual sensor locations; thermal transient | Contact resistance, emissivity, view factors, line-of-sight averaging. |
| Laser-induced fluorescence ion velocities | Velocity distribution and acceleration-region location | Optical averaging, metastable-state selection and inversion uncertainty. |
| Faraday/RPA and charge-state diagnostics | Angular ion current, ion energy, charge fractions | Collector sheath, facility charge exchange, angular acceptance. |
| Wall profilometry and surface analysis | Erosion rate versus location and exposure | Threshold yields, redeposition, changing composition, detection limits. |

NASA/JPL thermal work provides an example of correlating a solid thermal model with test temperatures and emphasizes conduction/radiation paths and uncertain plasma heat loads. Magnetic-shielding studies compare near-wall potential, electron temperature, and erosion as well as bulk performance. Those are more discriminating observables than thrust alone. [V6,V7] Published device reports are a starting point for dataset acquisition; do not digitize plots and silently treat them as exact raw measurements.

Use relative error for clearly nonzero global quantities, absolute error near zero, volume-weighted field-profile errors, and uncertainty-normalized residuals. Preserve spatial registration uncertainty. For distributions, compare moments and cumulative distributions rather than only fitted peaks. For spectra, report averaging windows, detrending, sample rate, confidence intervals, and frequency resolution \(1/T_{\rm window}\).

Report \(I_{\rm sp}=F/(\dot m g_0)\) and state whether \(\dot m\) includes the cathode. For efficiency, state whether the denominator includes only discharge power or also coil, cathode, and power-processing losses. A v0 outlet momentum-flux proxy should not be renamed validated total thrust.

## 7. Nonlinear experiments and negative controls

Run steady forcing before adding sinusoidal flow. Then use separately labeled mass-flow steps, pulses, broadband perturbations, inlet-temperature changes at fixed mass flow, voltage disturbances, coil-current ramps, and mounting-temperature ramps. Change one forcing channel at a time before factorial combinations.

To identify a self-excited breathing mode, use constant external controls and resolve neutral depletion/refill and ionization. Repeat from different small perturbations. Compare the phase among density, ionization, neutral inventory and discharge current. Disable the coupling or fix neutral density as a negative control. A current oscillation at the imposed mass-flow frequency demonstrates forced response, not spontaneous breathing.

For spokes, require an azimuthal domain and mode-resolved diagnostics. Repeat with altered sector length, cell count, particle count and random seeds. Axisymmetric structure, a rotating animation of an axisymmetric field, or a prescribed mobility ripple is not a resolved spoke.

For thermal feedback, compare frozen-temperature and coupled runs at the same initial state. For magnetic feedback, separately test frozen B, current-regulated coils and voltage-regulated coils. Separate the consequences of hot neutral injection, temperature-dependent wall emission, and temperature-dependent magnetic properties.

## 8. Convergence, uncertainty, and release decisions

Use at least three systematic grid resolutions and a separate time-step refinement for deterministic cases. Smooth manufactured solutions should approach their designed order; shocks/steep fronts need integral convergence instead. For PIC, vary particles per cell, time step and mesh independently; repeat seeds and increase the averaging duration before calling stochastic differences physical. Include domain-length and boundary-location studies.

An initial project target is less than 2% change in mean global performance and less than 5% in selected mode frequencies or RMS amplitudes on further refinement, with confidence intervals. These are acceptance targets to adapt to measurement precision, not evidence that this release has passed them.

Calibrate a small, identified set of uncertain parameters, such as anomalous-transport coefficients, electron-wall energy losses, thermal contact conductance and accommodation coefficients. Reserve operating points and transients for validation. Do not fit independent mobility profiles at every operating point and then call the model predictive. Propagate cross-section, magnetic-map, flow, cathode and facility uncertainties; inspect parameter identifiability and interactions.

The release report must distinguish passed tests, planned tests, observed disagreements, and unsupported outputs. Save raw diagnostics and a machine-readable summary so that an apparent performance gain can be traced to numerical changes, physical changes, or altered calibration.

## Primary references

[V1] LANDMARK, test case 3 and linked model/results documents: https://jpb911.wixsite.com/landmark/test-case-3

[V2] HallThruster.jl, verification and validation: https://um-pepl.github.io/HallThruster.jl/dev/explanation/verification/

[V3] HallThruster.jl, physics model: https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/

[V4] LANDMARK, axial-azimuthal PIC benchmark: https://jpb911.wixsite.com/landmark/test-case-2a

[V5] LANDMARK, radial-azimuthal PIC benchmark: https://jpb911.wixsite.com/landmark/test-case-2b

[V6] Myers et al., Hall Thruster Thermal Modeling and Test Data Correlation, NASA report 20170000961 (2016): https://ntrs.nasa.gov/citations/20170000961

[V7] Mikellides et al., Design of a Laboratory Hall Thruster with Magnetically Shielded Channel Walls, Phase III: Comparison of Theory with Experiment (2012): https://ntrs.nasa.gov/citations/20150008765

[V8] LANDMARK benchmark overview and references to the peer-reviewed benchmark papers: https://jpb911.wixsite.com/landmark/test-cases

