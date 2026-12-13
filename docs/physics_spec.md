# Hall thruster multiphysics specification

## 1. Purpose, scope, and implementation boundary

This document specifies the physics to build beyond the accompanying starter. The initial target is a conventional annular xenon Hall thruster, developed first on an Apple M1 CPU and then extended to GPU execution. It is a research and engineering framework, not a validated prediction of a particular thruster.

**The starter is a reduced axial finite-volume demonstrator.** Its prescribed electron temperature and voltage-normalized electric field permit integration and conservation checks, particle-flow perturbations, and thermal/circuit demonstrations. Magnetic-field changes affect a transport diagnostic, but do not yet alter a self-consistent electron current, electron energy, or electric-field solution. Consequently, starter output is not evidence of predictive discharge current, breathing instability, anomalous transport, magnetic shielding, efficiency, erosion, or lifetime. A fluctuation driven by an imposed inlet perturbation is a forced response, not a demonstrated spontaneous plasma instability.

The first physics upgrade is a coupled electron-current/electron-energy solver. The engineering target after that is a two-dimensional axisymmetric hybrid model: kinetic ions and neutrals, fluid electrons, surface/sheath closures, solid thermal conduction, and a magnetostatic circuit. An axial-azimuthal or three-dimensional kinetic branch is a separate development track for azimuthal modes and electron transport. A radial-axial axisymmetric calculation cannot resolve rotating spokes or the azimuthal electron cyclotron drift instability. The published WarpX Hall-thruster study provides a concrete example of the axial-azimuthal kinetic track, but its simplified benchmark is not a complete thermal thruster model [R1].

| Fidelity | Resolved quantities | Closures or prescribed inputs | Appropriate purpose |
| --- | --- | --- | --- |
| Starter | Axial ion/neutral finite-volume state; lumped thermal and coil states | Prescribed electron temperature and electric-field shape; illustrative reaction/material laws | Software interfaces, conservation checks, forced-flow experiments |
| Axial self-consistent model | Heavy-species moments, electron current, electron energy, axial potential | Cross-field electron transport, radial wall losses, prescribed magnetic shape | Discharge dynamics, parameter sweeps, calibration studies |
| Axisymmetric hybrid model | Ion/neutral distributions in r-z with three velocity components; electron fluid; solid temperature; magnetic field | Unresolved electron turbulence, sheath/EEDF closures | Wall loads, geometry, magnetic topology, plume and thermal coupling |
| Azimuthal kinetic model | Electron/ion distributions and azimuthal electric-field fluctuations | Boundary/source reductions specific to benchmark | ECDI, anomalous-transport studies; closure training and testing |
| Full device extension | Selected three-dimensional discharge, cathode, and plume dynamics | Remaining atomic, surface, and material data | Geometry-specific higher-fidelity research after validation |

These are development stages, not interchangeable numerical settings. A reduced model should remain available for rapid screening even after the kinetic branch exists. HallThruster.jl is a useful independently developed axial model to compare against when the assumptions are matched; it uses quasineutral electrons, drift-diffusion momentum, electron energy, and heavy-species fluid equations [R2].

## 2. Coordinate system, units, and state contract

Use cylindrical coordinates `(r, theta, z)`, with positive `z` from anode toward plume and positive `r` outward. Electron charge is `-e`; charge state `Z` has charge `Z e`; conventional electron current is `j_e = -e n_e u_e`. Store all vectors with a documented component order. Store particle velocities in a local cylindrical basis only if the particle mover includes the corresponding geometric terms; a Cartesian velocity representation with cylindrical positions is another valid implementation.

The axisymmetric divergence of a vector is

`div(a) = (1/r) d(r a_r)/dr + d(a_z)/dz`.

Cell volume is `pi (r_outer^2 - r_inner^2) dz`, not `dr dz`. Face areas, particle weights, deposition, surface impacts, and integrated currents must all use the same physical annular volume. One computational particle represents a number of physical atoms or ions; its weight is not a charge. A change in ion charge state changes charge but does not create a second xenon atom.

Use SI internally: distance m, time s, mass kg, number density m^-3, current A, magnetic flux density T, energy J, power W, and heat flux W m^-2. Electron temperature may be accepted as eV at the API, with an explicit conversion:

`theta_e = k_B T_e[K] = e T_e[eV]` in joules; `p_e = n_e theta_e`; `w_e = (3/2) n_e theta_e`.

For a Maxwellian EEDF, mean electron random energy is `(3/2) T_e[eV]`. That distinction is essential when importing reaction tables: some HallThruster.jl tables are parameterized by mean electron energy, although configuration fields elsewhere use temperature [R3]. Every table must declare its independent variable, units, EEDF assumption, source, valid range, version, interpolation rule, and checksum. Never infer the axis from a filename.

Minimum state groups are heavy-species particles or conservative moments; electron energy and potential; surface potential/charge; surface impact histograms; solid temperatures; coil currents; magnetic solution; inlet/plenum state; and a cumulative conservation ledger. Solver residuals and limiter activity belong in the output, not only a debug log.

## 3. Heavy species and particle-flow nonlinearities

### 3.1 Kinetic target equations

For each xenon charge state, use

`df_Z/dt + v . grad_x(f_Z) + (Z e/m_Xe) (E + v x B) . grad_v(f_Z) = C_Z + S_Z`.

For neutrals, omit the Lorentz term. The collision operator includes the selected elastic collisions and charge exchange; reaction sources include creation and destruction of charge states. Retaining ion magnetic force is inexpensive in a particle mover and avoids hard-coding the unmagnetized-ion approximation. Its physical significance should be assessed from ion gyro-radius and device scale. Neutrals need full velocity distributions once gas heating, wall reflection, counterflow, or plume ingestion matters.

Choose kinetic neutrals when the mean free path is comparable to or larger than the geometry. Add DSMC neutral-neutral collisions when the local Knudsen number makes collisionless transport inadequate. Avoid forcing a continuum gas model into free-molecular regions, or collisionless neutrals into a dense plenum. A plenum/annular-injector model may therefore use a different solver from the channel.

### 3.2 Conservative axial bridge

For a constant-area axial prototype, evolve `n_n`, `n_Z`, and `m_Xe n_Z u_Z`; an optional neutral momentum/energy system follows. The finite-volume equations are

`d(n_s)/dt + d(n_s u_s)/dz = S_s`,

`d(m n_Z u_Z)/dt + d(m n_Z u_Z^2 + p_Z)/dz = Z e n_Z E_z + R_Z`.

For varying area, use the geometric conservative form with `A(z)` and the pressure-area source in momentum. Do not multiply a Cartesian momentum equation by a variable area and omit its geometry term. A prescribed constant neutral speed is an explicit first-stage approximation; it prevents the solver from predicting gas heating and acceleration.

When an atom ionizes, the newborn ion inherits the parent atom's velocity to leading order in electron-to-ion mass ratio. For single ionization with rate `S_ion`, this supplies ion momentum `m_Xe S_ion u_n` and removes the same neutral momentum. Initializing every newborn ion at zero velocity violates this exchange. The energy model must similarly transfer its parent translational energy and account for the ionization energy taken from electrons.

### 3.3 Required flow disturbances

Support independent, time-dependent inlet controls for total mass flow, temperature, velocity distribution, composition, and spatial distribution. Their relationship is constrained: for a directed inlet, `mdot = integral(m n u . n_in dA)`; choosing density, speed, temperature, and mass flow independently generally over-specifies the boundary.

Implement steps, ramps, sinusoidal modulation, pulses, and reproducible band-limited stochastic fluctuations. Each disturbance records amplitude, phase, bandwidth, random seed, ramp time, and whether total mass flow or plenum pressure is controlled. Add azimuthal injector nonuniformity only in an azimuthally resolved model; an axisymmetric run can represent its circumferential average and uncertainty, not its local structure.

The thermal feedback of the injector matters. Wall-accommodated gas can change velocity distribution and residence time, which alters ionization exposure even at fixed total mass flow. Interior xenon laser-induced-fluorescence measurements demonstrate spatially changing neutral velocity and temperature; a constant-speed approximation therefore needs a declared range of use [R4].

Add a lumped plenum first:

`dM_p/dt = mdot_supply - mdot_channel`,

with an energy balance and a documented conductance/orifice model. Choose molecular, transitional, or continuum injection based on the physical regime. Do not impose a sonic inlet merely because a thruster channel is present.

### 3.4 Reactions and collisions

Use a reaction registry with stoichiometry, electron energy loss, event rates, and particle products. Begin with electron-impact excitation and single ionization. Add Xe2+ and Xe3+ through both direct and sequential channels where data support them. Optional later additions include metastable-assisted ionization, recombination, and impurity species. Different charge states accelerate differently and modify the mapping between current, particle flux, and thrust.

For a fluid-electron rate, `S_a = n_e n_target k_a` in m^-3 s^-1. Obtain `k_a` from a declared EEDF and cross sections, rather than treating a convenient analytic toy fit as measured xenon kinetics. LXCat is a source for collision data; provider, original publication, data conditions, and redistribution terms must accompany any imported dataset [R5]. Independently compiled xenon cross-section sets can differ, so dataset sensitivity belongs in uncertainty analysis [R6].

For MCC events, the collision probability is `1 - exp(-nu dt)`. A null-collision implementation needs a verified bound on the actual collision frequency. Reaction subcycling or a coupled positive update is required when a cell would lose an appreciable fraction of a species in one step. Each event must conserve xenon nuclei and the appropriate charge; log changes in kinetic, internal, excitation, and ionization energy.

Resonant `Xe+ + Xe -> Xe + Xe+` charge exchange approximately swaps charge labels while preserving velocities: a fast ion becomes a fast neutral and a slow neutral becomes a slow ion. This produces low-energy ions and energetic neutrals that can reach surfaces or alter plume diagnostics. A cell-average drag term cannot reproduce both distribution tails. For unequal particle weights, use a conservative split/remainder strategy, not the deletion of an entire larger-weight particle.

## 4. Electron transport, potential, and energy

### 4.1 Quasineutral hybrid closure

In the bulk hybrid model,

`n_e = sum_Z(Z n_Z)` and `div(j_i + j_e) = 0`,

where `j_i = sum_Z(Z e n_Z u_Z)`. This is not a Poisson model and does not resolve Debye sheaths. Thin sheath physics enters through boundary conditions. When nonneutral plume or sheath regions become important, introduce a separately verified kinetic/Poisson region or transition treatment; do not silently mix incompatible constraints.

Neglecting electron inertia and using stationary heavy-species friction for the initial closure,

`0 = -e n_e (E + u_e x B) - grad(p_e) - m_e n_e nu_eff u_e`.

Define `F = E + grad(p_e)/(e n_e)`, `b = B/|B|`, `beta = e |B|/(m_e nu_eff)`, and `sigma_0 = e^2 n_e/(m_e nu_eff)`. The resulting conventional electron current is

`j_e = sigma_0 F_parallel + sigma_P F_perp + sigma_H (b x F)`,

`sigma_P = sigma_0/(1 + beta^2)`, `sigma_H = sigma_0 beta/(1 + beta^2)`.

The sign of the Hall term follows the stated electron-current convention. Verify it with uniform crossed fields: electron guiding-center velocity approaches `E x B/B^2`, while electron current points oppositely. For appreciable neutral/ion drift, use the momentum equation with the actual collision partners' velocities rather than assuming stationary friction.

### 4.2 Nonlinear transport options

The effective collision model includes electron-neutral momentum transfer, selected electron-ion collisions, and a separately identified anomalous contribution. Wall transport must be included only if the selected closure requires it; combining an empirical near-wall term with a fully resolved wall transport mechanism can double count the same process.

An initial anomalous option is `nu_an = alpha(r,z,state) omega_ce`. The coefficient is a closure parameter, not a universal physical constant. Supply a classical-only option, a smooth spatial Bohm-type profile, and an externally supplied calibrated closure. HallThruster.jl exposes several such transport models, including spatially varying Bohm coefficients [R7]. Record all fit data and hold out operating conditions for validation.

The feedback is strong: neutral density changes collision frequency; magnetization changes cross-field mobility; current closure changes electric field; heating changes ionization; depletion changes neutral density again. A published breathing-mode study isolates this feedback within its particular calibrated axial model [R8]. The framework should test whether a specified closure supports the observed instability; it must not guarantee a breathing mode or tune a closure until every case oscillates.

### 4.3 Axial current solve

For a constant area and purely radial magnetic field, write

`j = j_i + sigma_P [E_z + (1/(e n_e)) dp_e/dz]`.

When there is no net sidewall current, total axial current density is spatially constant. With plasma-domain voltage drop `Delta_phi = integral(E_z dz)`,

`j = [Delta_phi + integral(j_i/sigma_P dz) + integral((1/(e n_e)) dp_e/dz dz)] / integral(1/sigma_P dz)`.

Then reconstruct `E_z`, integrate `dphi/dz = -E_z`, and verify the voltage and current residuals. Use `I/A(z)` in a varying-area model. With dielectric charging or conductive sidewall leakage, include the sidewall current in continuity instead of enforcing constant axial current. The voltage drop across the quasineutral domain is the applied terminal voltage adjusted for the selected anode and cathode coupling/sheath model; it is not always the full supply voltage.

At extremely low density or conductivity, this equation becomes ill-conditioned. Density floors and conductivity regularization must be reported with their contribution to current and energy. A large floor that carries the discharge is not a valid solution. The axisymmetric version solves `div(j_i + j_e(phi)) = 0` with a tensor-aware spatial scheme and the same boundary accounting.

### 4.4 Electron energy

Use a consistent low-electron-inertia energy convention. One suitable total-electron-energy form, with electron bulk kinetic energy neglected, is

`d(w_e)/dt + div[(w_e + p_e) u_e + q_e] = j_e . E - Q_inelastic - Q_eh - Q_surface`,

where `w_e = (3/2) n_e theta_e`, and every term is in W m^-3. Here surface losses are either boundary fluxes or a deliberate axial wall-loss closure, never both. An equivalent internal-energy/pressure-work formulation is acceptable if derived and tested consistently. Do not add a separate full Ohmic-heating term to this equation: that can count the electric work twice.

Use anisotropic heat conduction with independently documented parallel, perpendicular, and optional off-diagonal coefficients. Add a flux limiter when the assumed local collisional closure would exceed an admissible kinetic energy flux, and report limiter activation. A prescribed Maxwellian EEDF is a closure; wall losses and magnetized electron kinetics can make that assumption poor. Kinetic simulations of secondary emission exhibit non-Maxwellian and anisotropic electron distributions [R9].

The loss from reaction `a` is `Q_a = S_a e E_loss,a[eV]`, with a registry that distinguishes threshold energy, excitation storage, photon escape, and translational energy exchange. Newly created electrons change the number density; updating energy density conservatively automatically changes temperature appropriately. Advecting temperature alone without accounting for density changes does not.

Solve the coupled potential, transport, electron energy, and reaction system by Picard iteration initially, with bounded under-relaxation and step rejection. Upgrade to Newton-Krylov or IMEX treatment only after residuals and conservation are correct. Convergence is determined from current continuity, energy balance, and state changes, not a fixed iteration count.

## 5. Surfaces, sheaths, secondary emission, and erosion

Every solid surface has material identity, temperature, electrical state, local normal, incident particle records, and surface interaction laws. Distinguish anode, inner ceramic, outer ceramic, front poles, cathode-facing surfaces, and chamber surfaces. Their potentials and particle accommodation laws are not interchangeable.

For a simple negative floating sheath with Maxwellian electrons, define `Delta_phi_s = phi_plasma - phi_wall > 0`. A useful initial current-balance relation is

`(1 - delta_eff) Gamma_e0 exp(-e Delta_phi_s/theta_e) = sum_Z(Z Gamma_Z)`,

where `Gamma_e0 = n_e sqrt(theta_e/(2 pi m_e))` and all `Gamma` are number fluxes. Ion fluxes should come from the hybrid solution/sheath model; a Bohm condition is a boundary consistency condition rather than a blanket prescription that all wall-facing ions have a fixed speed.

The formula is valid only on its ordinary negative-sheath branch. If the required drop is negative or the emission model approaches/exceeds the admissible branch, request a space-charge-limited/inverse-sheath treatment or flag that model as out of scope. Do not silently clip emission to keep a logarithm finite. Effective SEE depends on incident energy and angle distributions, material state, elastic reflection, true secondary yield, and recapture. A scalar yield at mean temperature is a reduced approximation.

For a dielectric, evolve deposited surface charge and its electrical capacitance/network consistently with incoming ion current, incoming primary electrons, outgoing secondary electrons, and leakage. The ordinary floating relation is its steady limit. For a conducting biased surface, use its circuit potential and solve net current; floating potential is inappropriate.

Distinguish energy removed from plasma at the sheath edge from heat deposited in the material. An electron that climbs a negative sheath loses kinetic energy to the field; an ion gains kinetic energy. For each species, record its energy at sheath entry, sheath acceleration/deceleration, energy arriving at the material, reflected energy, emitted-electron energy, neutralization/recombination energy, and photon losses. A fluid electron wall coefficient and a kinetic ion impact distribution must use the same sheath drop. Otherwise thermal heat flux can be wrong even when net current is correct.

Return neutralized ions as neutrals according to a stated sticking/reemission model, with finite residence time if needed. For diffuse reemission, sample the outgoing *flux-weighted* half-space Maxwellian at wall temperature, rather than simply taking the absolute value of a Maxwellian normal velocity. Preserve net xenon mass including adsorbed inventory. Add a specular/diffuse accommodation mixture when supported by data.

For erosion, integrate the incident distribution against a material-specific yield `Y(E, angle, T, surface_state)`. Wall recession speed follows removed solid mass per area divided by solid density. Store low-energy extrapolation and threshold assumptions; do not promise lifetime from a single generic yield curve. Geometry changes then affect field topology, channel area, sheath orientation, view factors, and particle flight paths. Use conservative remapping and an erosion-timescale update after short-time plasma validation.

Magnetic shielding acts largely through the coupled plasma potential, electron temperature, and near-wall ion trajectories; it is not direct magnetic deflection of every unmagnetized ion. The JPL shielding study identifies reductions in near-wall acceleration, sheath drop, and ion density as the protective mechanisms [R10]. A prescribed axial `B(z)` cannot reproduce this topology-dependent effect.

## 6. Solid thermal model and thermal feedback

For each solid component, solve

`rho_s c_p(T) dT/dt = div[k_s(T) grad(T)] + q_ohmic + q_vol`.

Allow tensor conductivity for anisotropic materials. At plasma-facing boundaries, apply the net deposited flux from the surface model; at radiating boundaries, use a radiation model; at interfaces, use finite thermal contact conductance. Channel walls, anode, coils, core, poles, supports, and mount should be distinct thermal regions. NASA's thruster thermal work emphasizes conduction, radiation, plasma deposition, coil heating, and correlation to measured temperatures [R11].

A lumped network is a legitimate starter:

`C_i(T_i) dT_i/dt = P_i + sum_j[G_ij(T_i,T_j)(T_j - T_i)] - P_rad,i`.

However, a lumped temperature cannot support a claim about local wall hot spots or coil insulation peak temperature. Require a Biot-number/gradient assessment before using it for those decisions. Do not advance slow thermal states by multiplying fast-time increments without an averaging assumption and a convergence check.

For a surface radiating to a large uniform environment, `q_rad = epsilon(T) sigma_SB (T^4 - T_env^4)` is appropriate. For mutually visible hot thruster surfaces, solve diffuse-gray radiosity with view factors, enclosure energy conservation, and reciprocity. Treating every internal surface as if it radiates directly to cold space overpredicts cooling. Facility walls and a spacecraft mount have different boundary temperatures and conductances.

Temperature feedback enters through at least seven routes: coil resistance; magnetic material properties; neutral accommodation/injection; SEE and surface state where data support it; solid conductivity and heat capacity; emissivity and contact conductance; and thermal expansion changing geometry or gaps. Use measured/certified material curves with valid temperature ranges. Any placeholder coefficient is labeled illustrative and excluded from predictive runs.

The thermal ledger separately records deposition from ions, primary electrons, neutrals, radiation absorption, cathode radiation, and coil resistance. Prevent double counting of power already included in a fitted wall deposition model. Store an energy closure for each solid and the assembly, including internal-energy change and mount/radiation loss.

## 7. Magnetic circuit, coils, and temperature dependence

Begin with measured field maps or externally computed maps, not a guessed Gaussian described as a magnet design. The axisymmetric magnetostatic target uses `B = curl(A)` and

`curl[H(B,T)] = J_coil + J_plasma`, with `div(B) = 0`.

For a reversible isotropic soft-magnetic material, `H = nu_m(|B|,T) B`; use differential reluctivity in nonlinear iteration. Saturation must come from a material B-H curve or a clearly illustrative surrogate. If hysteresis matters, a single-valued B-H table is insufficient. Permanent magnets require remanence/coercivity and temperature/history treatment, not a coil-current multiplier.

For the axisymmetric poloidal field driven by azimuthal coil/current density, use `A_theta` and evaluate `B_r = -dA_theta/dz`, `B_z = (1/r) d(r A_theta)/dr`. Meridional plasma currents can also produce a toroidal magnetic component; include that component separately if solving their self-field. A divergence-free representation prevents artificial field sources during interpolation. The magnetic solver domain must include the return path and exterior space; the plasma channel alone cannot determine a complete magnetic circuit. Validate cold and warm maps at multiple coil currents, including sensitivity near saturation.

For each coil, solve

`V_coil = R(T) I_coil + d(lambda)/dt`,

where flux linkage `lambda` may depend on current, temperature, magnetic history, and geometry. A constant-inductance first approximation gives `L dI/dt = V_coil - R(T) I`. Heating is `P_coil = I^2 R(T)`. With current control, heating rises as resistance rises while current is held; with ideal voltage control at steady state, current falls as resistance rises and heating is `V^2/R`. Include supply compliance, controller bandwidth, and current limits before attributing a transient to the plasma. NASA's thermal model explicitly evaluates coil resistance and resistive heat at coil temperature [R11].

Use magnetostatic updates on the slow thermal/current scale when justified. For rapid coil or plasma transients, assess induced electric fields and eddy currents; a sequence of static maps omits them. A decrease of field amplitude with temperature is not always the main effect: topology and wall alignment can change as well.

Applied field is usually a sensible first approximation, but document the self-field check. Estimate `delta_B ~ mu_0 J_plasma L` and compare with the applied field, then verify with an actual current distribution if the ratio is not small relative to the required accuracy. Plasma beta is another diagnostic, not a substitute for this current-based check. Both azimuthal Hall current and other current paths contribute to the field. Never infer negligible self-field merely because net discharge current is small.

## 8. Cathode, plume, facility, and external circuit

The first cathode boundary may prescribe a downstream electron temperature and a reference plasma potential, with a documented coupling-voltage approximation. Do not simultaneously prescribe every electron current and potential at the same boundary. Add a current-limited electron emitter and cathode/plume model when required by the use case. Cathode mass flow is separate from anode flow and enters total propellant efficiency accounting.

Extend the plume far enough to evaluate divergence and charge exchange, and test domain truncation. Particle boundaries must distinguish outflow, thermal inflow, imposed beam injection, and wall reflection. A zero-gradient plasma boundary does not by itself create the correct ingested background gas.

For a stationary Maxwellian background, `n_bg = p_bg/(k_B T_bg)` and inward number flux onto a planar surface is `n_bg sqrt(k_B T_bg/(2 pi m_Xe))`. This is a baseline assumption. Facility gas can have directed velocity, nonuniform pressure, and non-Maxwellian distributions. Pressure gauge location, xenon correction, pumping geometry, and chamber wall electrical connection should accompany a test dataset. Pressure also changes cathode coupling, not just neutral ingestion; a dedicated experimental/model study treats this dependence [R12].

A simple discharge supply model is

`C_d dV_d/dt = I_supply - I_discharge`,

`L_s dI_supply/dt = V_bus - R_s I_supply - V_d`,

with an explicit controller or source characteristic. Add measured filter/cable parameters and enable an ideal-voltage-source limit. Circuit resonances can alter discharge oscillations. Keep physical electrical damping separate from artificial numerical smoothing.

Startup, ignition, and extinction require electron seeding, emission, low-density treatment, and possibly nonneutral physics beyond the operating-state quasineutral model. The first validated operating-state solver should initialize a conducting plasma and explicitly defer claims about ignition voltage and breakdown.

## 9. Multirate coupling and conservation contracts

Each accepted macro step proceeds through these operations:

1. Obtain inlet and electrical controls at consistent time levels. Predict slow solid temperatures, coil currents, geometry, and magnetic field.
2. Advance heavy species with conservative particle motion/advection and reactions. Accumulate charge, current, and surface event records.
3. Solve the coupled electron potential, transport, and energy equations; recompute rates and repeat heavy/electron coupling as required. Use a converged predictor-corrector or explicit lag with measured splitting error.
4. Apply the sheath/surface model once, returning electrical current, energy, reemitted particles, and erosion increments. Deposit the same physical events to plasma, solid, and circuit ledgers.
5. Average verified fast-time heat/current over a declared interval for slow thermal/magnetic updates. Iterate slow feedback when changes exceed configured tolerances.
6. Reject or reduce the step if positivity, nonlinear residual, conservation, or statistical quality checks fail. Save an accepted checkpoint with state, random streams, table hashes, and coupling history.

Thermal equilibration by frozen-state averaging is permitted only when the fast discharge reaches a statistically repeatable state on a much shorter timescale. During startup or strong transitions, restore time-accurate coupling. Reporting an averaged thermal solution does not mean the plasma was simulated continuously for the full warmup time.

Maintain four ledgers. Xenon-nucleus balance includes particles, adsorbed inventory, injection, exit flux, and surface return. Charge balance includes terminal currents and surface charge. Momentum balance includes boundary flux, electric/magnetic force, and wall impulse. Energy balance includes external electrical work, injected enthalpy/kinetic energy, plasma energy, field/circuit storage where retained, excitation/ionization energy, solid internal energy, escaping particles, radiation, and mount conduction.

For thrust, use an axial control-volume momentum balance with plume ion and neutral flux, pressure terms, and electromagnetic stress where the retained model requires it. Compare against integrated force on device surfaces as an independent diagnostic. A sum of `mdot_i sqrt(2 Z e V/m)` is only a reduced idealized estimate: it omits divergence, velocity distributions, residual neutrals, wall losses, and potential utilization. Distinguish anode efficiency from total efficiency including cathode flow and auxiliary electric power.

## 10. Acceptance evidence and model limitations

The developer must provide unit tests for sign conventions, eV conversion, geometry factors, reaction stoichiometry, charge-exchange conservation, half-space injection sampling, sheath current/energy matching, thermal enclosure conservation, and current/voltage coil control. Manufactured solutions test the tensor potential solver and heat diffusion. Closed-system tests exercise conservation without open-boundary ambiguity.

Each physics upgrade needs mesh/time-step refinement, particle-count convergence where applicable, domain-size sensitivity, and comparison to a documented reference case. The axial model should first reproduce a matched reduced benchmark; the azimuthal branch should reproduce a specified LANDMARK case before adding real neutrals, walls, or thermal feedback. A benchmark agreement verifies a defined configuration, not all thruster physics. Particle resampling deserves a dedicated energy-distribution check because the WarpX study observed spurious distribution broadening under some resampling choices [R1].

Validate warm-state behavior with wall/core/coil temperature histories, magnetic maps at temperature/current, discharge voltage/current spectra, thrust, mass flow, and plume/ion velocity diagnostics. Closure parameters fitted to one condition cannot also count that condition as independent validation. Use uncertainty bands for reaction data, mobility, SEE, accommodation, emissivity, contact conductance, and magnetic properties; report which parameter changes dominate the quantities of interest.

The first engineering release should make a claim only within its verified geometry, propellant, operating window, and closures. Predictions of shielding, erosion lifetime, ignition, spoke dynamics, or flight performance require the corresponding physics and evidence. This is a boundary on interpretation, not a reason to delay useful reduced simulations.

## References and source use

The equations and implementation contracts above are the proposed framework design. References support the identified physical mechanisms and comparison choices; they are not a claim that those publications validate this new code. Accessed 12 December 2026.

- **[R1]** Marks, T. A., and Gorodetsky, A. A. (2025), *GPU-accelerated kinetic Hall thruster simulations in WarpX*, Journal of Electric Propulsion 4, 34. DOI: 10.1007/s44205-025-00133-1. https://link.springer.com/article/10.1007/s44205-025-00133-1
- **[R2]** University of Michigan PEPL, *HallThruster.jl: Physics model*, current development documentation. https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/
- **[R3]** University of Michigan PEPL, *HallThruster.jl: Collisions and Reactions*, stable documentation. Explicitly distinguishes rate-table electron mean energy from temperature. https://um-pepl.github.io/HallThruster.jl/stable/collisions/
- **[R4]** Huang, W., Gallimore, A. D., and Hofer, R. R. (2011), *Neutral flow evolution in a six-kilowatt Hall thruster*, Journal of Propulsion and Power. Author-affiliation publication record with experimental abstract: https://scholars.duke.edu/publication/1585203
- **[R5]** LXCat, Plasma Data Exchange Project, official project description and data portal. https://us.lxcat.net/home/
- **[R6]** Bordage, M. C., et al. (2013), *Comparisons of sets of electron-neutral scattering cross sections and swarm parameters in noble gases: III. Krypton and xenon*, Journal of Physics D 46, 334003. DOI: 10.1088/0022-3727/46/33/334003. https://iopscience.iop.org/article/10.1088/0022-3727/46/33/334003
- **[R7]** University of Michigan PEPL, *HallThruster.jl: Anomalous Transport*. https://um-pepl.github.io/HallThruster.jl/stable/anomalous_transport/
- **[R8]** *On the onset of breathing mode in Hall thrusters and the role of electron mobility fluctuations* (2022), Frontiers in Physics. DOI: 10.3389/fphy.2022.951960. https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2022.951960/full
- **[R9]** Sydorenko, D., Smolyakov, A., Kaganovich, I., and Raitses, Y. (2006), *Kinetic simulation of secondary electron emission effects in Hall thrusters*, Physics of Plasmas 13, 014501. Author-hosted paper: https://w3.pppl.gov/~ikaganov/Kinetic%20Simulation%202006.pdf
- **[R10]** Mikellides, I. G., Katz, I., Hofer, R. R., and Goebel, D. M., *Magnetic Shielding of the Channel Walls in a Hall Plasma Accelerator*. NASA NTRS record 20120013809; DOI: 10.1063/1.3551583. https://ntrs.nasa.gov/citations/20120013809
- **[R11]** Myers, J., Kamhawi, H., Yim, J., and Clayman, L. (2016), *Hall Thruster Thermal Modeling and Test Data Correlation*, NASA NTRS record 20170000961. https://ntrs.nasa.gov/citations/20170000961 ; full paper: https://ntrs.nasa.gov/api/citations/20170000961/downloads/20170000961.pdf
- **[R12]** Jorns, B. A., and Byrne, M. P. (2021), *Model for the dependence of cathode voltage in a Hall thruster on facility pressure*, Plasma Sources Science and Technology 30, 015012. DOI: 10.1088/1361-6595/abd3b6. Author-hosted paper: https://pepl.engin.umich.edu/wp-content/uploads/pdf/2021_PSST_Jorns.pdf
- **[R13]** Goebel, D. M., Katz, I., and Mikellides, I. G. (2023), *Fundamentals of Electric Propulsion*, second edition. General background on Hall-thruster operating principles, conventional/shielded configurations, and model hierarchy. Official JPL book access: https://descanso.jpl.nasa.gov/SciTechBook/SciTechBook.html

