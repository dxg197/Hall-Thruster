# Ordered roadmap for replacing the major approximations

Version 0.4 development roadmap — 12 December 2026

## Recommended order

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

## 1. Numerical consistency and convergence

**Current status:** The earlier electrostatic reference established useful operator, particle and accounting checks, but its finer-timestep comparison still showed approximately 9% final-potential differences despite small energy variation. That result is documented in the inherited cylindrical verification report and must not be treated as a converged physical discharge. The first electromagnetic study exposed another concrete limitation: over 160 ps, steps of 5, 2.5 and 1.25 ps preserved the energy ledger but did not demonstrate convergence of coil current and electric field. The winding-port/external-lead system introduced a mode near `4.18936e11 rad/s`, or a 15 ps period, that the vacuum CFL check did not cover. That failed study remains part of the record.

The reference now uses a combined vacuum-field, winding/lead and nominal plasma-frequency accuracy guard, `dt*Omega_guard <= 0.2`, while retaining 40 turns. The selected default is 0.2 ps for 80 steps, or 16 ps, at nonlinear relative tolerance `1e-13`. The completed refinement study compares 0.4, 0.2 and 0.1 ps at the same final time. [The retained execution record](../sample_results/em_independent_refinement.json), in `tight_nonlinear_tolerance_followup`, reports observed orders near 1.9–2.0 for electric/magnetic field, physical velocity, coil current and source work, while final-current differences from the finest run remain 2.70% and 0.541% for the two coarser steps. The earlier `2e-11` study is also retained; tightening the nonlinear tolerance restored the expected velocity-refinement trend. The detailed frequency estimate is in `CURRENT_MAGNETIC_PHYSICS_SPEC.md`. This evidence is limited to the 16 ps study and does not validate the previous 160 ps result or later physical operation.

**Why first:** Every later physical conclusion depends on numerics that actually converge. A convincing plot, a small linear-solver residual, conserved total charge or a small energy drift can coexist with an inaccurate distribution or field. Preserving an identity and approximating the intended continuum solution are separate requirements.

**Acceptance:** Verify raw local charge continuity, Gauss and magnetic-divergence constraints, native geometric operators, particle/mesh work, reciprocal circuit work and the combined energy ledger. Refine timestep, spatial grid, particle sampling, interpolation and nonlinear tolerance while comparing actual field/current/particle observables. Include near-wall behavior and exact physical weights. Identify unsupported wall events explicitly rather than letting particles disappear or silently changing a trajectory.

## 2. Current-driven magnetic field and induction

**Current status:** This is the active version 0.4 upgrade. The architecture includes free-space circular-winding calculations, wire-derived resistance/thermal capacity, bounded electrical controls and a native full-Maxwell implicit-midpoint cavity reference. Plasma current and winding current enter compatible field equations, with reciprocal induced voltage returned to the circuit. Its full coupled execution status comes from the upgrade report.

**Why next:** This directly addresses the requested magnetic/power feedback. A prescribed field cannot show how coil heating, supply response or plasma current changes the magnetic environment. Updating magnetic force alone also misses electric work from changing flux.

**Acceptance:** Demonstrate field polarity and amplitude from current/geometry; a circuit transient; constrained voltage/current/input power; plasma-current influence; reciprocal induced voltage; and source/particle/field/thermal energy balance. Count resolved coil magnetic energy once and separately identify external lead inductance. Keep free-space winding fields distinct from the PEC/periodic cavity fields. All electrical example values remain illustrative until a device operating point is supplied.

This reference retains full Maxwell displacement current and induction. It is not a Darwin approximation. Implicit time stepping does not establish that unresolved electromagnetic transients are accurate.

## 3. Physical xenon species and an appropriate electron population

**Current status:** The electromagnetic numerical reference uses cold drifting electrons and fixed positive background charge. Its charge-neutral, current-carrying initial state starts with zero electric and magnetic fields and zero coil current, so it deliberately evolves a startup transient. The revised default 16 ps interval is not a steady Hall discharge or a physical ignition study. The inherited cold electrostatic test starts without random thermal motion and has very sparse representative-particle sampling. Separate xenon-flow and neutral-injection components do not yet constitute a connected xenon electromagnetic discharge.

**Why it matters:** Ions must accelerate and leave the engine for a thrust calculation. Neutrals must enter, deplete, collide and become ionized. Electron energy and velocity distributions determine which reaction and transport closures are appropriate. A fixed background cannot supply those responses.

**Acceptance:** First connect neutral xenon and singly charged ions with explicit species masses, charges, weights and temperatures. Verify atom, charge, momentum and energy budgets before adding additional charge states. Choose either a resolved kinetic electron population or a documented fluid electron current/energy closure for each branch. Do not transfer claims between them. Demonstrate sampling and temperature convergence, then extend to more detailed distributions only when the operating regime requires them.

**Dependency:** Develop this together with item 4. A species population in a periodic box is a useful physics test, but not sustained thruster operation.

## 4. Physical inlet, electrodes, ceramic walls and plume boundaries

**Current status:** The new electromagnetic field reference is an annular cavity with perfectly conducting radial boundaries and periodic axial boundaries. The inherited electrostatic particle reference provides ideal reflection; the new electromagnetic trajectory/current implementation rejects radial crossings and does not yet supply absorption, reflection or emission events. These are numerical choices. They do not describe an anode, charging ceramic, cathode or open exhaust.

**Why it matters:** Boundaries determine how matter, charge, current and energy enter or leave. Grounding a ceramic surface or returning exhaust particles through the inlet can alter the solution fundamentally. The magnetic cavity also changes the winding field relative to free space.

**Acceptance:** Add open axial transport and explicitly defined anode/cathode/electrical terminals. Verify particle and energy fluxes, current closure, wall charging and electric-field boundary work. Introduce dielectric/sheath and secondary-emission models through independent tests before predicting wall-impact heat. Compare an expanding downstream domain and its boundary treatment. A plume crossing the central axis needs an axis-compatible discretization or a separately verified domain treatment; a tiny arbitrary hole is not a physical axis.

## 5. Reactions, electron energy and electron transport

**Current status:** Earlier reduced flow demonstrations use prescribed electric field/electron temperature and illustrative reaction behavior. The electron-background electromagnetic reference is not yet a collisional xenon discharge. The current-driven magnetic extension does not supply the missing reaction or transport closures automatically.

**Why it matters:** Ionization changes neutral and plasma density; electron heating changes ionization; collisions and transport change discharge current; these changes affect the fields again. Prescribed temperature or unsupported reaction data can suppress or create feedback incorrectly.

**Acceptance:** Introduce documented xenon elastic, excitation, ionization and charge-exchange data over the energy range actually sampled. Preserve reaction thresholds and energy exchange. Verify limiting cases, source normalization and conservation before coupled runs. A hybrid electron model needs current continuity, anisotropic transport and an energy equation consistent with its magnetic field. Record empirical transport parameters and sensitivity instead of presenting a fitted coefficient as a first-principles prediction.

**Dependency:** Physical species and boundaries are prerequisites for interpreting a steady discharge. Selected reaction and electron-energy tests can be developed earlier in isolation.

## 6. Actual winding/core geometry and magnetic material

**Current status:** The standalone winding component represents coaxial circular mean-radius paths in free space. The electromagnetic grid reference uses vacuum permeability and simple embedded closed currents. Neither is a model of a manufactured iron return path with measured temperature-dependent magnetic behavior.

**Why it matters:** Winding placement, pole pieces, return flux, saturation and temperature response determine the field seen by the plasma. Their effect cannot be recovered reliably from a generic field-strength multiplier. A cavity boundary can also alter a field even when the winding current is correct.

**Acceptance:** Supply actual winding/lead/core geometry, polarity and measured or justified electrical properties. Validate the vacuum/current field against independent measurements first. Introduce characterized magnetic constitutive data, including saturation and temperature dependence; add hysteresis, remanence and eddy-current response when relevant. Refine the exterior magnetic domain. Solve coil and plasma sources in the same nonlinear material state, and reconcile magnetic energy and material loss with the electrical/thermal ledger.

This work should progress in parallel with items 3–5 when geometry and measurement data are available. Its coupled validation depends on a credible plasma-current solution.

## 7. Spatial thermal response driven by the plasma and coils

**Current status:** Separate component models represent limited wall/coil temperatures and prescribed thermal loading. The electrical upgrade provides a route from actual current and resistance to Joule heating. A local plasma-impact-to-thermal feedback loop and a spatial warm-core model remain additional work.

**Why it matters:** Local heating can alter resistance, emission, material properties and magnetic response. A single average temperature cannot locate a hot spot. Assigning a heat source independently of the particles does not determine wall loading self-consistently.

**Acceptance:** Map incident particle energy, sheath work, emission and recombination consistently into surface heat; include coil/hardware losses once. Resolve the thermal layers and angular/axial variation needed by the geometry. Verify conduction, contacts, cooling and radiation with known component cases, then refine thermal/plasma coupling intervals. Use measured thermal material data and clear external sink conditions. Confirm combined energy balance before discussing temperature limits.

**Dependency:** Wall-impact predictions from items 3–5 and magnetic/electrical losses from items 2 and 6 must be credible first. Thermal hardware characterization can begin immediately.

## 8. Feed system, cathode and realistic supply dynamics

**Current status:** The injector can prescribe nonuniform flow; standalone controls limit voltage, current and positive input power. These are useful components, but they do not model an upstream plenum, actual valve/control dynamics, cathode discharge, or a characterized power-processing unit. The present power mode is a nominal-voltage command with an input-power ceiling, not an exact constant-power regulator.

**Why it matters:** Changes in propellant delivery or electrical loading can feed back through real hardware time scales. A prescribed inlet or ideal source can miss that interaction. Real supplies also have startup, bandwidth, compliance and energy-absorption constraints.

**Acceptance:** Add measured feed impedance, plenum/valve response, injector distribution and cathode operating behavior to the degree needed by the target study. Give separate coil, discharge, keeper and heater supplies their own controller/limit models. Verify load steps, startup and current interruption, including returned energy and protection paths. Compare terminal measurements and flow response before interpreting coupled oscillations.

## 9. Erosion, surface aging and changing geometry

**Current status:** Geometry and surface properties are fixed for the reference calculations. Erosion, redeposition, evolving roughness and long-term changes in wall emission or magnetic geometry are future capabilities.

**Why last:** Erosion is driven by wall particle fluxes and impact-energy/angular distributions. If those inputs are not converged and physically validated, an erosion model will amplify their uncertainty. Geometry changes also feed back into fields, temperatures and flow.

**Acceptance:** Use justified sputtering/surface data with uncertainty and material-state dependence. Verify a fixed-geometry erosion calculation before evolving geometry. Conserve removed/deposited material where modeled, remesh or update metrics consistently, and rerun field/current/thermal conservation checks. Validate against measured wear before making lifetime predictions.

## Assumptions that remain explicit across the roadmap

- **Classical, nonrelativistic particle motion:** retained initially. Monitor velocity scales and the intended plasma regime; full Maxwell fields do not make a nonrelativistic particle mover relativistic.
- **Finite representative particles, cells and timesteps:** unavoidable numerical approximations. Replace insufficient resolution with demonstrated convergence, not a claim that the approximation disappeared.
- **Vacuum linear magnetic response:** retained in the current reference; replaced by item 6 when characterized materials are supplied.
- **Full angular dimension:** already retained. Native cylindrical coordinates do not impose axisymmetry. A separate axisymmetric winding geometry is an identified source approximation, not a restriction on plasma angular variation.
- **Full Maxwell field equations in the new reference:** retained; Darwin or another quasistatic model would be a separately labeled future option with its own validity study.
- **CPU, JAX and GPU choices:** implementation/performance choices, not physical approximations. They become a numerical issue only if precision, operators or coupling are changed; compare equivalent cases before claiming accuracy or speedup.

## Evidence and related files

Read `CURRENT_POWER_UPGRADE_HANDOFF.md` for the implemented architecture and its limits, `CURRENT_MAGNETIC_PHYSICS_SPEC.md` for the equations and primary references, and the version-specific execution report for actual results. The inherited `CYLINDRICAL_VERIFICATION_REPORT.md` and `sample_results/cylindrical_independent_review.json` document the earlier electrostatic convergence limitation. Do not apply their test counts or error figures to the new electromagnetic solver without executing the corresponding study.
