# Hall Thruster: Final Current-Feedback Handoff

Version 0.4 — 12 December 2026

## Project in plain language

The intended program models a conventional annular xenon Hall thruster in three
cylindrical coordinates: distance from the center, angle around the ring and
distance downstream. It will follow propellant, charged particles, electric and
magnetic fields, electrical supplies and heat, allowing their changes to affect
one another. The full angular dimension is retained so nonuniform flow and
rotating disturbances can eventually be studied.

The new executable reference calculates magnetic fields from winding current
and moving electrons. Changing fields induce electric fields and return voltage
to the coil circuit. Current heats the winding, temperature changes resistance,
and supply limits determine actual delivered power. A separate 30-second
winding example demonstrates the slower heating response. They establish the
coupling architecture; the current tiny plasma example is still a numerical
cavity with fixed background charge, not a working xenon discharge.

This handoff puts the approximation roadmap first, then explains the implemented
physics and finally records the executed evidence. The companion archive has
all source, inputs, tests, results, primary-source physics specification and a
concrete developer assignment. Main runtime is NumPy/SciPy double precision;
JAX currently applies only to the separate electrostatic field solver. The target
development machine is the Mac M1 CPU, with GPU work following numerical parity.

## Part I: Approximations in the order to tackle them

Version 0.4 development roadmap — 12 December 2026

### Recommended order

First establish that the numerical model transports charge and energy consistently. Then complete the current-driven electromagnetic feedback, introduce physical species and boundaries, and add the discharge, material and hardware response needed for an operating Hall thruster. Species and boundaries should be developed together: a realistic plasma cannot operate indefinitely in the current closed reference.

The ordering below is the recommended engineering sequence, not a statement that every item must finish before any work on the next can begin. Independent material measurements, reaction-data selection, thermal characterization and supply characterization can proceed in parallel. Coupled predictions must wait until their dependencies are verified.

**Status convention:** “Reference” means a controlled numerical/component model; “planned” means the physical effect is not established by the delivered reference. The completed short-interval temporal study is identified below. Test totals and additional acceptance results must come from the recorded execution report; successful short-interval refinement does not establish a complete physical discharge. This roadmap does not infer success from equations or proposed tests alone.

| Priority | Approximation to replace | Main dependency |
|---|---|---|
| 1 | Inadequately demonstrated numerical convergence | Establish charge, field and energy consistency before interpreting physics. |
| 2 | Prescribed magnetic field with one-way coupling | Complete coil/plasma current, induction and reciprocal circuit feedback. |
| 3 | Fixed positive background and cold electron test | Introduce physical xenon species and an appropriate electron model. |
| 4 | Periodic axial and ideal reflecting/conducting boundaries | Develop physical inlet, electrodes, ceramics and plume alongside species. |
| 5 | Simplified reactions and imposed electron state | Close ionization, collisions, electron energy and current with verified data. |
| 6 | Simplified winding/core geometry and vacuum magnetic material | Add the actual magnetic domain and characterized warm material response. |
| 7 | Lumped temperatures and prescribed heat | Derive local thermal loading from plasma and electrical losses. |
| 8 | Simplified feed, cathode and power-processing dynamics | Couple characterized hardware response and operating limits. |
| 9 | Fixed surfaces and geometry over life | Add erosion, aging and evolving geometry after wall predictions converge. |

### 1. Numerical consistency and convergence

**Current status:** The earlier electrostatic reference established useful operator, particle and accounting checks, but its finer-timestep comparison still showed approximately 9% final-potential differences despite small energy variation. That result is documented in the inherited cylindrical verification report and must not be treated as a converged physical discharge. The first electromagnetic study exposed another concrete limitation: over 160 ps, steps of 5, 2.5 and 1.25 ps preserved the energy ledger but did not demonstrate convergence of coil current and electric field. The winding-port/external-lead system introduced a mode near `4.18936e11 rad/s`, or a 15 ps period, that the vacuum CFL check did not cover. That failed study remains part of the record.

The reference now uses a combined vacuum-field, winding/lead and nominal plasma-frequency accuracy guard, `dt*Omega_guard <= 0.2`, while retaining 40 turns. The selected default is 0.2 ps for 80 steps, or 16 ps, at nonlinear relative tolerance `1e-13`. The completed refinement study compares 0.4, 0.2 and 0.1 ps at the same final time. The retained execution record (../sample_results/em_independent_refinement.json), in `tight_nonlinear_tolerance_followup`, reports observed orders near 1.9–2.0 for electric/magnetic field, physical velocity, coil current and source work, while final-current differences from the finest run remain 2.70% and 0.541% for the two coarser steps. The earlier `2e-11` study is also retained; tightening the nonlinear tolerance restored the expected velocity-refinement trend. The detailed frequency estimate is in `CURRENT_MAGNETIC_PHYSICS_SPEC.md`. This evidence is limited to the 16 ps study and does not validate the previous 160 ps result or later physical operation.

**Why first:** Every later physical conclusion depends on numerics that actually converge. A convincing plot, a small linear-solver residual, conserved total charge or a small energy drift can coexist with an inaccurate distribution or field. Preserving an identity and approximating the intended continuum solution are separate requirements.

**Acceptance:** Verify raw local charge continuity, Gauss and magnetic-divergence constraints, native geometric operators, particle/mesh work, reciprocal circuit work and the combined energy ledger. Refine timestep, spatial grid, particle sampling, interpolation and nonlinear tolerance while comparing actual field/current/particle observables. Include near-wall behavior and exact physical weights. Identify unsupported wall events explicitly rather than letting particles disappear or silently changing a trajectory.

### 2. Current-driven magnetic field and induction

**Current status:** This is the active version 0.4 upgrade. The architecture includes free-space circular-winding calculations, wire-derived resistance/thermal capacity, bounded electrical controls and a native full-Maxwell implicit-midpoint cavity reference. Plasma current and winding current enter compatible field equations, with reciprocal induced voltage returned to the circuit. Its full coupled execution status comes from the upgrade report.

**Why next:** This directly addresses the requested magnetic/power feedback. A prescribed field cannot show how coil heating, supply response or plasma current changes the magnetic environment. Updating magnetic force alone also misses electric work from changing flux.

**Acceptance:** Demonstrate field polarity and amplitude from current/geometry; a circuit transient; constrained voltage/current/input power; plasma-current influence; reciprocal induced voltage; and source/particle/field/thermal energy balance. Count resolved coil magnetic energy once and separately identify external lead inductance. Keep free-space winding fields distinct from the PEC/periodic cavity fields. All electrical example values remain illustrative until a device operating point is supplied.

This reference retains full Maxwell displacement current and induction. It is not a Darwin approximation. Implicit time stepping does not establish that unresolved electromagnetic transients are accurate.

### 3. Physical xenon species and an appropriate electron population

**Current status:** The electromagnetic numerical reference uses cold drifting electrons and fixed positive background charge. Its charge-neutral, current-carrying initial state starts with zero electric and magnetic fields and zero coil current, so it deliberately evolves a startup transient. The revised default 16 ps interval is not a steady Hall discharge or a physical ignition study. The inherited cold electrostatic test starts without random thermal motion and has very sparse representative-particle sampling. Separate xenon-flow and neutral-injection components do not yet constitute a connected xenon electromagnetic discharge.

**Why it matters:** Ions must accelerate and leave the engine for a thrust calculation. Neutrals must enter, deplete, collide and become ionized. Electron energy and velocity distributions determine which reaction and transport closures are appropriate. A fixed background cannot supply those responses.

**Acceptance:** First connect neutral xenon and singly charged ions with explicit species masses, charges, weights and temperatures. Verify atom, charge, momentum and energy budgets before adding additional charge states. Choose either a resolved kinetic electron population or a documented fluid electron current/energy closure for each branch. Do not transfer claims between them. Demonstrate sampling and temperature convergence, then extend to more detailed distributions only when the operating regime requires them.

**Dependency:** Develop this together with item 4. A species population in a periodic box is a useful physics test, but not sustained thruster operation.

### 4. Physical inlet, electrodes, ceramic walls and plume boundaries

**Current status:** The new electromagnetic field reference is an annular cavity with perfectly conducting radial boundaries and periodic axial boundaries. The inherited electrostatic particle reference provides ideal reflection; the new electromagnetic trajectory/current implementation rejects radial crossings and does not yet supply absorption, reflection or emission events. These are numerical choices. They do not describe an anode, charging ceramic, cathode or open exhaust.

**Why it matters:** Boundaries determine how matter, charge, current and energy enter or leave. Grounding a ceramic surface or returning exhaust particles through the inlet can alter the solution fundamentally. The magnetic cavity also changes the winding field relative to free space.

**Acceptance:** Add open axial transport and explicitly defined anode/cathode/electrical terminals. Verify particle and energy fluxes, current closure, wall charging and electric-field boundary work. Introduce dielectric/sheath and secondary-emission models through independent tests before predicting wall-impact heat. Compare an expanding downstream domain and its boundary treatment. A plume crossing the central axis needs an axis-compatible discretization or a separately verified domain treatment; a tiny arbitrary hole is not a physical axis.

### 5. Reactions, electron energy and electron transport

**Current status:** Earlier reduced flow demonstrations use prescribed electric field/electron temperature and illustrative reaction behavior. The electron-background electromagnetic reference is not yet a collisional xenon discharge. The current-driven magnetic extension does not supply the missing reaction or transport closures automatically.

**Why it matters:** Ionization changes neutral and plasma density; electron heating changes ionization; collisions and transport change discharge current; these changes affect the fields again. Prescribed temperature or unsupported reaction data can suppress or create feedback incorrectly.

**Acceptance:** Introduce documented xenon elastic, excitation, ionization and charge-exchange data over the energy range actually sampled. Preserve reaction thresholds and energy exchange. Verify limiting cases, source normalization and conservation before coupled runs. A hybrid electron model needs current continuity, anisotropic transport and an energy equation consistent with its magnetic field. Record empirical transport parameters and sensitivity instead of presenting a fitted coefficient as a first-principles prediction.

**Dependency:** Physical species and boundaries are prerequisites for interpreting a steady discharge. Selected reaction and electron-energy tests can be developed earlier in isolation.

### 6. Actual winding/core geometry and magnetic material

**Current status:** The standalone winding component represents coaxial circular mean-radius paths in free space. The electromagnetic grid reference uses vacuum permeability and simple embedded closed currents. Neither is a model of a manufactured iron return path with measured temperature-dependent magnetic behavior.

**Why it matters:** Winding placement, pole pieces, return flux, saturation and temperature response determine the field seen by the plasma. Their effect cannot be recovered reliably from a generic field-strength multiplier. A cavity boundary can also alter a field even when the winding current is correct.

**Acceptance:** Supply actual winding/lead/core geometry, polarity and measured or justified electrical properties. Validate the vacuum/current field against independent measurements first. Introduce characterized magnetic constitutive data, including saturation and temperature dependence; add hysteresis, remanence and eddy-current response when relevant. Refine the exterior magnetic domain. Solve coil and plasma sources in the same nonlinear material state, and reconcile magnetic energy and material loss with the electrical/thermal ledger.

This work should progress in parallel with items 3–5 when geometry and measurement data are available. Its coupled validation depends on a credible plasma-current solution.

### 7. Spatial thermal response driven by the plasma and coils

**Current status:** Separate component models represent limited wall/coil temperatures and prescribed thermal loading. The electrical upgrade provides a route from actual current and resistance to Joule heating. A local plasma-impact-to-thermal feedback loop and a spatial warm-core model remain additional work.

**Why it matters:** Local heating can alter resistance, emission, material properties and magnetic response. A single average temperature cannot locate a hot spot. Assigning a heat source independently of the particles does not determine wall loading self-consistently.

**Acceptance:** Map incident particle energy, sheath work, emission and recombination consistently into surface heat; include coil/hardware losses once. Resolve the thermal layers and angular/axial variation needed by the geometry. Verify conduction, contacts, cooling and radiation with known component cases, then refine thermal/plasma coupling intervals. Use measured thermal material data and clear external sink conditions. Confirm combined energy balance before discussing temperature limits.

**Dependency:** Wall-impact predictions from items 3–5 and magnetic/electrical losses from items 2 and 6 must be credible first. Thermal hardware characterization can begin immediately.

### 8. Feed system, cathode and realistic supply dynamics

**Current status:** The injector can prescribe nonuniform flow; standalone controls limit voltage, current and positive input power. These are useful components, but they do not model an upstream plenum, actual valve/control dynamics, cathode discharge, or a characterized power-processing unit. The present power mode is a nominal-voltage command with an input-power ceiling, not an exact constant-power regulator.

**Why it matters:** Changes in propellant delivery or electrical loading can feed back through real hardware time scales. A prescribed inlet or ideal source can miss that interaction. Real supplies also have startup, bandwidth, compliance and energy-absorption constraints.

**Acceptance:** Add measured feed impedance, plenum/valve response, injector distribution and cathode operating behavior to the degree needed by the target study. Give separate coil, discharge, keeper and heater supplies their own controller/limit models. Verify load steps, startup and current interruption, including returned energy and protection paths. Compare terminal measurements and flow response before interpreting coupled oscillations.

### 9. Erosion, surface aging and changing geometry

**Current status:** Geometry and surface properties are fixed for the reference calculations. Erosion, redeposition, evolving roughness and long-term changes in wall emission or magnetic geometry are future capabilities.

**Why last:** Erosion is driven by wall particle fluxes and impact-energy/angular distributions. If those inputs are not converged and physically validated, an erosion model will amplify their uncertainty. Geometry changes also feed back into fields, temperatures and flow.

**Acceptance:** Use justified sputtering/surface data with uncertainty and material-state dependence. Verify a fixed-geometry erosion calculation before evolving geometry. Conserve removed/deposited material where modeled, remesh or update metrics consistently, and rerun field/current/thermal conservation checks. Validate against measured wear before making lifetime predictions.

### Assumptions that remain explicit across the roadmap

- **Classical, nonrelativistic particle motion:** retained initially. Monitor velocity scales and the intended plasma regime; full Maxwell fields do not make a nonrelativistic particle mover relativistic.
- **Finite representative particles, cells and timesteps:** unavoidable numerical approximations. Replace insufficient resolution with demonstrated convergence, not a claim that the approximation disappeared.
- **Vacuum linear magnetic response:** retained in the current reference; replaced by item 6 when characterized materials are supplied.
- **Full angular dimension:** already retained. Native cylindrical coordinates do not impose axisymmetry. A separate axisymmetric winding geometry is an identified source approximation, not a restriction on plasma angular variation.
- **Full Maxwell field equations in the new reference:** retained; Darwin or another quasistatic model would be a separately labeled future option with its own validity study.
- **CPU, JAX and GPU choices:** implementation/performance choices, not physical approximations. They become a numerical issue only if precision, operators or coupling are changed; compare equivalent cases before claiming accuracy or speedup.

### Evidence and related files

Read `CURRENT_POWER_UPGRADE_HANDOFF.md` for the implemented architecture and its limits, `CURRENT_MAGNETIC_PHYSICS_SPEC.md` for the equations and primary references, and the version-specific execution report for actual results. The inherited `CYLINDRICAL_VERIFICATION_REPORT.md` and `sample_results/cylindrical_independent_review.json` document the earlier electrostatic convergence limitation. Do not apply their test counts or error figures to the new electromagnetic solver without executing the corresponding study.

## Part II: Implemented framework and physics handoff

Development handoff, version 0.4 — 12 December 2026

### What this upgrade changes

The magnetic field should be an outcome of the electrical system and moving charges. A coil produces a field because current flows through its turns. That current depends on its supply, resistance, temperature and changing linked magnetic flux. Moving electrons and ions also produce current and modify the field. A changing magnetic field, in turn, produces an electric field that can transfer energy to particles and induce voltage in the coils.

This upgrade provides a concrete numerical framework for that feedback. It adds current-driven winding calculations and power/circuit components, and selects a small, native cylindrical **full-Maxwell electromagnetic reference** with coupled plasma and winding current. It retains all three coordinates around the annulus. It does not convert a requested number of watts directly into a magnetic-field amplitude.

The distinction between a numerical reference and a physical thruster remains essential. The electromagnetic reference uses an ideal conducting annular cavity, periodic axial boundaries, electrons and a fixed positive background. It is not yet the xenon discharge, ceramic channel, cathode, open plume and iron magnetic circuit of an operating device. No measured winding geometry, supply response, discharge setting or magnetic-material data were supplied for this development step. Example dimensions, material constants and electrical inputs are therefore illustrative.

### 1. Two magnetic calculations, with different purposes

#### Free-space winding component

The standalone winding calculation uses closed circular turn paths in vacuum. Its input is physical current and geometry: mean radius, axial location, signed turn count and wire size. It integrates the Biot–Savart field and magnetic vector potential and returns native cylindrical components. Positive and negative current or turn orientation reverse the result. Contributions from multiple windings may be added because this component assumes a linear vacuum medium.

For a coaxial circular winding, the magnetic field has radial and axial components, and the vector potential has an angular component. An axisymmetric winding geometry is a useful physical source model; it does not require the plasma calculation to be axisymmetric. Nonuniform plasma density and current can still vary around the full ring.

The wire dimensions also determine conductor length, resistance, mass and thermal capacity. The present geometry approximates turns as coincident mean-radius paths. It does not resolve winding-pack layers, leads, insulation, an iron core, or the field inside the wire. Queries inside the wire exclusion tube must fail explicitly instead of returning a silently softened filament field. Thin-wire inductance and mutual linkage are documented approximations, not a substitute for measured coil inductance.

#### Electromagnetic cavity reference

The full-Maxwell reference evolves electric and magnetic fields on a native `(r, theta, z)` grid. Closed angular winding currents are embedded as source ports on that grid; plasma current is deposited from particle motion. The same computed electric field supplies the induced voltage seen by the winding circuit. Magnetic fields generated by the winding and by the plasma are therefore part of the same field state.

The grid has perfectly conducting radial electromagnetic boundaries and periodic axial boundaries. These impose a cavity problem with screening and repeated axial geometry. Its winding field is consequently **not** the free-space field of the standalone component. The two calculations must not be compared as though they used identical boundaries, or added together in a way that counts the same coil source twice. Free-space coil/core and open-plume boundaries remain later production work.

The coupled example begins with a cold, angularly modulated electron stream, a matching fixed positive charge background, zero electric and magnetic fields, and zero coil current. It is initially charge neutral but carries plasma current. Maxwell's equations then evolve its startup fields and the circuit response. This is an intentionally transient numerical initial condition, not a model of steady Hall operation or physical discharge ignition. The selected default is 80 steps of 0.2 picoseconds, covering only 16 picoseconds. That interval cannot establish a coil operating temperature or slow supply response, and results over it must not be extrapolated to a longer operating interval.

### 2. Electrical inputs have a defined meaning

A voltage-controlled supply specifies terminal voltage, possibly with a ramp and compliance limits. Current-controlled operation uses finite proportional gain, with optional resistive feedforward, to approach a current target. The present power mode requests a nominal voltage subject to a positive input-power cap; it is **power-limited voltage operation**, not a separate exact constant-power regulator. These are different control modes; voltage, current and power cannot all be prescribed independently.

For a winding, the circuit relationship is

$$
V=R(T)I+\frac{d\lambda}{dt},
$$

where linked flux includes all relevant magnetic sources. A changing plasma current can alter that flux. A voltage-driven coil then changes its current response; a current-regulated supply must provide the corresponding induced voltage, within its limits. This is the reciprocal electrical response required by the user, rather than a one-way field map.

The standalone controller must support startup from zero current without evaluating an unbounded `P/I`. It must enforce the specified voltage, endpoint current, midpoint current and positive input-power limits using the actual step response. Current limiting is not accomplished by changing a computed current afterward: that would break the circuit equation and its energy balance. If limits prevent the requested setpoint, record the limiting condition and actual delivered voltage, current and power.

Negative terminal power means energy is returning toward the source. The implemented reference assumes an ideal bidirectional supply that can absorb this returned energy; its positive input-power cap does not impose a separate regeneration limit. The cold-stream startup can induce a voltage larger than the commanded terminal voltage, reverse the coil current and return energy to that source. This behavior is part of the chosen initial condition and ideal circuit, not evidence that a particular laboratory supply can absorb it. A real power-processing unit needs its own absorption, protection and bandwidth model.

Coil, discharge, cathode heater and keeper supplies are separate physical circuits. The current through an excitation coil is not the discharge current, and neither is a complete measure of the circulating Hall current. Future operating-point inputs must preserve those distinctions.

### 3. Wire heating and resistance

For the documented circular-path approximation, wire length is the number of turns times the circumference. Resistance follows resistivity times length divided by wire area. The component uses a stated temperature dependence for resistance; conductor mass and specific heat determine thermal capacity.

Electrical heating is `I^2*R(T)`. Heating raises temperature and changes resistance. Under fixed voltage this tends to reduce current; under fixed current it increases the required voltage and electrical heating. A supply can therefore change the feedback behavior without changing the winding geometry.

The standalone thermal/circuit calculation is a component reference. Its thermal capacity and resistance have physical units, but the numerical defaults do not characterize a particular manufactured coil. Lead resistance, winding contact, temperature-dependent specific heat, cooling, insulation limits and radiation need measured or justified inputs before an operating-temperature prediction is credible. Local coil/core temperatures and heat from the actual plasma must eventually replace a single prescribed thermal state where spatial gradients matter.

### 4. Full-Maxwell field and particle representation

The electromagnetic mesh stores integrated quantities with a clear physical meaning:

| Stored quantity | Meaning and units |
|---|---|
| Edge electric field `e` | Electric field integrated along an oriented edge, in volts. |
| Face magnetic flux `b` | Magnetic field integrated through an oriented face, in webers. |
| Nodal charge `Q` | Charge associated with the nodal dual control volume, in coulombs. |
| Deposited current `j_p` | Time-centered current through the corresponding dual faces, in amperes. |
| Circuit current `I` | Physical current through a defined winding port, in amperes. |

These are not interchangeable with cell-centered volts per meter, teslas, or charge density. Reconstruction uses native edge lengths, areas and volumes. Particle positions remain `(r, theta, z)` and their velocities remain physical radial, angular and axial components. Angular velocity is the angular component divided by radius.

Compatible gradient, curl and divergence operators satisfy `C*G=0` and `D*C=0`. These identities express that the curl of a gradient and divergence of a curl vanish on the discrete mesh. Cylindrical metric and material information belongs in the field energy operators and reconstruction. The method does not solve three unrelated scalar Poisson equations for the components of a vector.

Maxwell’s equations retain displacement current and magnetic induction. The reference advances them with the implicit midpoint rule. This differs from a Darwin approximation, which removes propagating light waves and requires its own formulation and verification. Implicit treatment can avoid the explicit light-wave stability restriction, but it does not make a coarse grid or large time step physically accurate. Field, particle and circuit time scales still require convergence studies.

The first 160 ps study exposed that distinction. Steps of 5, 2.5 and 1.25 ps preserved the energy ledger well but did not demonstrate convergence of coil current and electric field. The field/circuit system contains a fast winding-port/external-lead oscillation, about `4.18936e11 rad/s` or a 15 ps period for that configuration. A check based on the vacuum Maxwell CFL estimate alone missed it. The failed study is retained as a diagnosis, not a successful refinement result.

The revised reference also checks `dt*Omega_guard <= 0.2`, where the squared frequency estimate adds the vacuum-field bound, `S.T*M_e^-1*S/L_ext` from the reciprocal winding port, and the nominal electron plasma frequency squared. The winding remains at 40 turns; the correction is not a reduction of its physical coupling. This check limits time resolution for the reference, while fixed-final-time comparisons still have to establish observable accuracy. The new 16 ps study uses 0.4, 0.2 and 0.1 ps steps. Its results apply to that interval only and do not repair or validate the previous 160 ps trajectory.

### 5. How plasma current and field feedback are coupled

The field source must come from the particles that actually moved. Integrating the interpolation functions along each particle trajectory gives a current compatible with the change in nodal charge. The local identity is a discrete continuity equation: charge increase in a control volume equals net charge entering it, including any specified source or surface event.

This requirement is stronger than conserving total charge over the entire domain. It also differs from taking a velocity moment at only the beginning or end of the step. A current projection may help a particular field formulation, but it cannot conceal an incorrect raw continuity equation.

The same trajectory coupling must determine electric work on particles. Particle kinetic-energy change and mesh `electric field × current` work must match under the chosen time and spatial discretization. The particle orbits, their current and the field/circuit response are iterated together. Stopping after a converged field solve while the particle current is still changing would leave the coupled step unconverged.

Magnetic force changes velocity direction but does no direct work. Electric fields generated by changing magnetic flux perform the associated energy exchange. Therefore a plasma-generated magnetic-field update without the accompanying induced electric field would not meet this upgrade’s requirements.

The initial reference retains moving electrons and a stationary positive background. A Hall discharge must later include all ion charge states actually modeled and the corresponding electron current, whether kinetic or represented through a justified fluid current/energy closure. Neutral particles contribute to mass flow and collisions; their direct electrical current is zero.

### 6. Reciprocal ports and energy accounting

The same winding map `S` is used in two directions. It distributes circuit current into the field equations, and its transpose returns the field’s induced electromotive force to the circuit. With the selected signs, field power contains `-e_mid.T*S*I_mid`, while circuit power contains the equal and opposite term. That cancellation is an explicit requirement of the implementation.

The grid already stores magnetic energy produced by resolved winding and plasma currents. Adding another full coil self-inductance energy to that same calculation would count it twice. The coupled field reference may include a separate `L_ext` only for an inductance outside the resolved field model, such as omitted leads. By contrast, the standalone lumped circuit uses its stated self/mutual inductance approximation because it does not simultaneously evolve the same field energy on the grid.

The numerical record must reconcile delivered source energy with changes in particle kinetic energy, electric and magnetic field energy, unresolved lead-inductance energy and thermal energy, plus genuine outward losses. Coil resistive heating transfers energy into the coil thermal state; it is not an additional external loss if that thermal state is already included in the combined system.

Record actual voltage, current, input power, induced port voltage, resistive heat, field energies, particle work and cumulative balance residual. If the chosen reference holds temperature fixed, report dissipated resistive energy as energy leaving the electrical/field subsystem and do not imply that the coil temperature was evolved. Boundary fluxes, particle losses, emission and thermal radiation need consistent signs when introduced later.

Reported magnetic RMS values in the present driver are unweighted averages over cell-center samples. They are useful comparison diagnostics, not volume-weighted magnetic-energy measures. Use the discrete field-energy operators for the energy ledger; add explicit cylindrical-volume weighting if a volume RMS is needed.

### 7. What is deliberately outside the first reference

The first reference uses vacuum permeability. It does not include an iron core, temperature-dependent measured `B-H` curves, hysteresis, saturation, remanence or conducting-core eddy currents. Those require material state and a geometry-dependent field solve. In nonlinear magnetic material, independently calculated coil and plasma fields generally cannot simply be added.

The radial reference walls are perfect conductors, not charging ceramics. The new electromagnetic driver rejects radial particle crossings and has no reflection, absorption or emission event model; the older electrostatic branch's reflection algorithm is not automatically part of this coupling. The periodic axial boundary is not an anode, gas inlet, cathode or exhaust. Neither reference supplies a complete discharge-current closure, xenon chemistry, charge exchange, secondary electron emission or erosion prediction. Electrical input in watts does not fill in those missing physical models.

The free-space winding model also omits noncircular winding packs and lead fields. Any future magnetic map must state whether it represents vacuum, measured hardware, a modeled warm core or a plasma-loaded operating state. Mixing those maps without identifying their sources risks counting or omitting fields.

### 8. Verification and next development steps

The recorded independent refinement study (../sample_results/em_independent_refinement.json) retains the failed 160 ps study, the completed `resolved_mode_followup` over 16 ps, and the final `tight_nonlinear_tolerance_followup`. The final study uses nonlinear relative tolerance `1e-13`. Its successive absolute differences show observed temporal orders of 1.90 for the electric field, 2.00 for the magnetic field, 2.00 for physical velocity, 2.00 for coil current and 1.90 for source work. The field comparisons use the discrete energy-weighted field norms. These are evidence of improved temporal resolution for this particular short reference, not spatial, particle-sampling or device validation.

| Step size | Steps to 16 ps | Final coil current | Difference from the 0.1 ps current |
|---|---:|---:|---:|
| 0.4 ps | 40 | 31.2006 microamperes | 2.70% |
| 0.2 ps | 80 | 31.8922 microamperes | 0.541% |
| 0.1 ps | 160 | 32.0657 microamperes | Comparison reference |

The 0.2 ps case at nonlinear relative tolerance `1e-13` was selected as the default; the 0.4 ps case remains the coarse comparison. The table reports the final tight-tolerance study. The finest run is a comparison reference, not an exact answer. The looser `2e-11` study remains recorded separately: tightening the coupled solve restored the expected velocity-refinement trend without materially changing the field/current results. The selected case required at most 12 nonlinear iterations per step and reached a maximum accepted relative residual of `4.63e-14`.

Energy residuals must identify their normalization. For the selected case, the maximum absolute residual was approximately `4.84e-21 J`: `1.16e-12` relative to initial accounted energy, or `6.18e-7` relative to the final cumulative source work. The latter uses one fixed final-work denominator. Use the execution report and exact configurations for other measured outcomes. Preserve the distinction between a passed algebraic identity, demonstrated refinement of an observable and agreement with an experiment.

Required checks include independent winding-axis fields and polarity; mutual-linkage reciprocity; circuit startup and limiting behavior; electrical/thermal energy balance; cylindrical metric and incidence identities; manufactured angularly varying fields; trajectory-based local continuity; particle/mesh work equality; and coupled field–particle–circuit residuals. Refine the actual observables with time step, grid, particle sampling and solver tolerance. The inherited electrostatic example already demonstrated why small energy drift alone does not establish field convergence.

Follow `APPROXIMATION_PRIORITY_ROADMAP.md` for the ordered development gates. Numerical consistency and observable convergence come first, followed by the current-driven electromagnetic upgrade. Evolving xenon species and physical electrode, ceramic and open-plume boundaries are the next connected tasks and should progress together. Reactions and electron transport, actual magnetic geometry/materials, spatial thermal coupling, realistic feed and supply dynamics, and erosion follow with their own acceptance evidence. Compare with an identified laboratory operating point and its uncertainty before reporting predictive thruster performance.

Use CPU double precision for the initial M1 development reference. The existing JAX electrostatic solver remains useful but is not already a JAX Maxwell or full-PIC backend. Any later GPU port must preserve the native metric, current continuity, reciprocal electrical ports and energy accounting, then be measured on the target hardware.

### Supporting specification and primary sources

`CURRENT_MAGNETIC_PHYSICS_SPEC.md` gives the governing equations, discrete field/circuit energy identity, material requirements, boundary/topology constraints and detailed acceptance gates.

- Markidis and Lapenta, [The Energy Conserving Particle-in-Cell Method](https://arxiv.org/abs/1108.1959): primary precedent for concurrently solved implicit-midpoint particle/Maxwell equations. It does not certify this implementation.
- Haus and Melcher, MIT, [Energy Storage](https://web.mit.edu/6.013_book/www/chapter11/11.4.html) and [Electromagnetic Dissipation](https://web.mit.edu/6.013_book/www/chapter11/11.5.html): terminal flux linkage, stored energy and dissipative processes.
- Haus and Melcher, MIT, [Magnetization Constitutive Laws](https://web.mit.edu/6.013_book/www/chapter9/9.4.html): magnetic material response beyond vacuum coils.
- Thomas, Gascon and Cappelli, [Hall-current magnetic-field measurements](https://sppl.stanford.edu/wp-content/uploads/2020/10/ThomasNonIntrusive.pdf): evidence that plasma self-fields can affect a Hall thruster, with quantitative effects specific to its experiment.

## Part III: Executed verification and practical limits

Version 0.4 — executed 12 December 2026

### Scope and environment

The release contains an executed native cylindrical electromagnetic particle/coil
reference and a separate executed free-space winding power/thermal component.
Neither is a validated Hall discharge. Execution used Linux CPU, Python
3.12.16, NumPy 2.3.5 and SciPy
1.17.0. Optional JAX electrostatic tests ran on CPU; this
does not make the new Maxwell/particle solver JAX-based. M1, Metal and GPU
performance were not measured. Physical Maxwell constants are retained.

### Test suites

| Suite | Tests | Outcome |
|---|---:|---|
| Original reduced flow/thermal components | 17 | Passed |
| Vacuum-field component tests | 4 | Passed |
| Native cylindrical electrostatic, JAX, Maxwell, winding, power and coupled tests | 74 | Passed |
| Total | 95 | All passed |

The 35 added tests cover compatible cylindrical Maxwell operators, trajectory
continuity and work, physical winding fields and properties, supply/thermal
coupling, limits, reciprocal feedback and failure guards. Logs and exact commands
are under `sample_results/verification`. Test success establishes these specified
checks, not convergence of every physical observable.

### Selected coupled electromagnetic sample

The example has 4 radial × 12 angular × 4 axial cells and 96 weighted cold
drifting electron representatives. A fixed positive background cancels initial
nodal charge. Initial fields and coil current are zero. Radial field boundaries
are PEC; angle and axial position are periodic. Radial particle crossings fail
explicitly. The mesh winding has 40 turns and 1 microhenry of separately modeled
external lead inductance. The supply has nominal 24 V, 24 V compliance, 2 A
current compliance and a 20 W positive input-power cap; actual transient power
is much smaller and can reverse into the ideal bidirectional source.

The accepted default uses 80 steps of 0.2 ps, ending at 16 ps, with nonlinear
relative tolerance 1e-13. Source and plasma currents generate nonzero magnetic
fields, including angular variation, and their evolving field returns induced
voltage to the winding circuit. Coil/plasma field components describe realized
coupled current histories, not a counterfactual coil-off experiment. RMS field
values are unweighted cell-center diagnostics.

| Diagnostic | Executed value |
|---|---:|
| Final coil current | 31.89221485 microamperes |
| Final cumulative source work | 7.843111377e-15 J |
| Maximum absolute combined energy residual | 4.843358481e-21 J |
| Maximum energy residual / initial accounted energy | 1.157921749e-12 |
| Maximum energy residual / fixed final source work | 6.175302439e-07 |
| Maximum normalized Gauss residual | 2.778201974e-15 |
| Maximum raw local continuity residual | 2.516192528e-25 C |
| Maximum active Ampere residual | 3.880209578e-29 C |
| Maximum normalized magnetic flux divergence | 8.572003212e-16 |
| Maximum accepted nonlinear residual | 4.633519005e-14 |
| Maximum nonlinear iterations | 12 |
| Measured Linux CPU wall time | 13.663 s |

The initial energy is approximately 4.182802927e-9 J. The final-source-work ratio
uses one fixed denominator; it is not the maximum instantaneous ratio as source
work crosses zero. The energy balance includes particle motion, electromagnetic
fields, unresolved lead inductance, coil heat, terminal work and outward heat.
Joule transfer is internal and is not counted again as an external loss.

### Failed study, diagnosis and limited temporal refinement

The original fixed-160 ps study at 5, 2.5 and 1.25 ps steps did not show converged
coil current or electric field, despite good energy balance. It is preserved in
`sample_results/em_independent_refinement.json`. A lossless discrete field/port/
lead mode near 4.18936e11 rad/s, with a period near 15 ps, was missed by the
vacuum-only timestep check. This is a frequency of the implemented discrete
model, not a measured self-resonance of a manufactured 40-turn coil.

The driver now also requires dt times a conservative combined field/lead
frequency bound plus an initial-density plasma-frequency estimate to be at most
0.2. This guard controls time resolution of the reference; it does not prove
nonlinear convergence or device accuracy. Winding turns and all physical
parameters were retained. A new fixed-16 ps study uses 0.4, 0.2 and 0.1 ps.

| Quantity | Observed temporal order at tolerance 1e-13 | Default difference from finest |
|---|---:|---:|
| Electric field in energy-weighted norm | 1.900 | 0.0029388% |
| Magnetic field in energy-weighted norm | 1.995 | 0.0135980% |
| Physical particle velocity | 1.996 | 8.4650e-10 relative |
| Final coil current | 1.995 | 0.540936% |
| Source work | 1.898 | 0.0143305% |

The earlier 2e-11 nonlinear tolerance obscured the tiny velocity-refinement
signal. A targeted 1e-13 sensitivity study restored the trend without changing
physical parameters. The finest run is a numerical comparison, not an exact
solution. Exact configurations, source hashes, norms and the failed and improved
studies are retained. This evidence covers 16 ps only: no spatial, particle-count,
long-interval, thermal-timescale or experimental discharge validation follows.
The inherited electrostatic branch's approximately 9% potential sensitivity
remains a separate unresolved result.

### Separate 30-second winding power and thermal example

An illustrative 200-turn circular winding of radius 0.065 m uses wire radius
0.00025 m and documented copper-like properties. A nominal 24 V source has
24 V and 2.5 A compliance plus a 30 W positive input-power cap. Ambient is
293.15 K with prescribed conductance and radiation. This component uses a
thin-wire self-inductance approximation and separately stated external
inductance. It has no plasma, magnetic core or spatial solid temperature.

After 30 s the current is approximately 2.015284 A, temperature 307.636389 K
(34.486389 degrees C), and resistance 7.386683 ohm, up from 6.988800 ohm.
Actual terminal voltage is 14.886236 V at 30 W. At the stated native probe
(r=0.045 m, theta=0, z=0.020 m), the field is approximately
(-1.958587, 0, 4.541695) mT, with magnitude 4.946014 mT. These values belong
to the specified illustrative free-space winding, not a Hall operating point.

The energy ledger is approximately 899.983263 J terminal input, 801.460238 J
retained conductor heat, 98.485190 J transferred to the environment and
0.037835 J stored magnetic energy. The reported cumulative residual rounds to
zero in floating point; individual step residuals remain below 7e-17 J.
This is a numerical identity, not experimental accuracy.

Halving every timestep bound changes the maximum saved current history by
1.39335e-5 A, or 6.72523e-6 of its peak. Final current, temperature and probe
field-magnitude differences are about 1.51e-11 A, 4.05e-9 K and 3.70e-14 T.
The saved refined history is interpolated at coarse sample times for the
history comparison. Inputs, source hashes, timing, CSV histories, map and exact
refinement results are under `sample_results/coil_power`.

### What the results allow next

The current/field/induction/circuit architecture is concretely demonstrated in
its declared reference. Numerical convergence work remains an ongoing gate.
The next connected physical milestone is evolving xenon neutrals and ions,
appropriate electron current/energy physics, and physical injection, electrodes,
ceramic walls, cathode and exhaust boundaries. Follow the ordered approximation
roadmap before adding core-material, spatial-thermal or lifetime predictions.