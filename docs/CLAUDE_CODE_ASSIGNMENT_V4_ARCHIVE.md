# Developer assignment: current-driven electromagnetic extension

Version 0.4 final handoff — 12 December 2026

This is the authoritative current developer assignment. The delivered reference is implemented and its 95 tests pass on Linux CPU, including the optional JAX electrostatic tests. See docs/CURRENT_POWER_VERIFICATION_REPORT.md for executed results, failed refinement evidence and scope. Preserve these records while building the next physical milestones.

## Objective and fixed decisions

Build a conventional annular xenon Hall-thruster framework in native, full-angle cylindrical coordinates. Electrical current, geometry, material response and moving plasma charge must determine the magnetic field. Voltage/current/power controls must have physical terminal meaning. Plasma-induced flux must act back on the field and winding circuit.

The selected electromagnetic baseline is **full Maxwell with implicit midpoint**, compatible edge electric fields, face magnetic fluxes and nodal charge. It is not an explicit Darwin algorithm and is not three componentwise scalar-Poisson solves. Preserve the earlier electrostatic branch as an independently identified reference.

The initial electromagnetic problem is a closed numerical cavity: PEC radial electromagnetic boundaries, periodic theta and z, vacuum permeability, moving electrons, fixed positive background and closed embedded winding ports. State these restrictions in every run summary. The future physical discharge needs different boundaries and additional species/material physics.

The selected default is a cold, initially charge-neutral drifting stream with zero initial fields and coil current, advanced for 16 ps with 80 steps of 0.2 ps. Its nonlinear relative tolerance is `1e-13`, supported by the completed sensitivity study. This is a short startup reference. It neither establishes steady operation nor validates a 160 ps trajectory. The ideal bidirectional source can absorb returned energy; the new electromagnetic branch rejects radial particle crossings.

## Preserve the distinction between components

- The free-space winding calculator integrates circular-path Biot–Savart and vector-potential kernels, returning physical cylindrical components. Its field is not the cavity grid field.
- The standalone thermal/circuit component uses wire-derived resistance and thermal capacity plus a documented lumped inductance approximation. Its material and geometric defaults are illustrative.
- The electromagnetic grid evolves resolved coil and plasma fields together. Do not add the same free-space coil field or lumped coil energy again.
- A separate `L_ext` in the grid circuit represents only unresolved external inductance. Document the physical object it stands for.
- No iron `B-H`, saturation, hysteresis, measured device settings or validated Hall-thruster performance is currently implied.

## Required contracts

### Native electromagnetic field state

Retain oriented edge-voltage degrees of freedom `e`, face fluxes `b`, and compatible charge/current arrays. Document locations, dimensions, SI units, edge lengths, face areas, volumes and orientation signs. Derive native physical field reconstruction from those quantities.

Use the same incidence operators in the solve and diagnostics. Preserve `C*G=0` and `D*C=0` after boundary restriction. Account for annular global fluxes and initialize Gauss/divergence constraints consistently. A separate centered-difference residual cannot replace the solved operator’s residual.

### Particle current and work

Integrate current from the actual particle orbit, with shape derivatives, crossing segmentation and cylindrical metrics consistent with charge deposition. Test `Delta Q = dt*G.T*j_p` under the chosen orientation, before any correction/projection. Include physical macro-particle weights.

The electric gather must be the work-conjugate of this orbit current. Verify particle work against `dt*e_mid.T*j_p`, including all physical velocity components. Native geometric terms must preserve the intended free-flight invariants and do no spurious kinetic work. Diagnose particle, field and coupled nonlinear residuals separately; reject a failed solve instead of accepting the last iterate.

### Reciprocal winding circuit

For a closed winding map `S`, verify `G.T*S=0`. Use

\[
M_e\Delta e/\Delta t=C^TM_b b_{mid}-j_{p,mid}-S I_{mid},
\]
\[
\Delta b/\Delta t=-Ce_{mid},\qquad
L_{ext}\Delta I/\Delta t+R I_{mid}=V_{src,mid}+S^Te_{mid}.
\]

The two port-power terms must cancel. Grid electric/magnetic energy and external lead-inductance energy are distinct. Include thermal energy when it is actually advanced; otherwise track resistive energy as leaving the solved subsystem.

### Coupled temporal resolution

Retain the failed 160 ps refinement study as diagnostic evidence: 5, 2.5 and 1.25 ps steps conserved energy well but did not demonstrate coil-current/electric-field convergence. The winding/lead mode had angular frequency approximately `4.18936e11 rad/s` (about a 15 ps period). A vacuum Maxwell CFL check alone missed this mode.

Enforce the reference accuracy guard `dt*sqrt((2/dt_CFL_vac)^2 + S_a.T*M_e,a^-1*S_a/L_ext + omega_pe^2) <= 0.2`, using the active winding map and the nominal configured density for `omega_pe`. Keep 40 turns in the selected 0.2 ps, 80-step default. Record this estimate, the timestep and the separate particle/cyclotron accuracy restrictions. The completed 0.4, 0.2 and 0.1 ps studies at the same 16 ps final time are in [the retained execution record](sample_results/em_independent_refinement.json): `resolved_mode_followup` used nonlinear tolerance `2e-11`; `tight_nonlinear_tolerance_followup` used the selected `1e-13` and restored the physical-velocity order to approximately 2. Preserve both the improved orders and remaining finite differences. The guard and energy identity cannot substitute for these comparisons, and successful short-interval refinement cannot be extrapolated to 160 ps.

### Supplies and thermal state

Support the stated voltage, finite-gain current and power-limited nominal-voltage modes with actual voltage and current limits. The current power mode is an input-power ceiling, not an exact constant-power target regulator. Use the discrete circuit response when selecting voltage. Handle zero-current startup, setpoint infeasibility, sign changes and regeneration explicitly. Do not clamp current after the circuit solve or implement power as an unconstrained `P/I` division.

Calculate resistance and thermal capacity from recorded wire geometry/material parameters. Maintain a common energy ledger when resistance depends on temperature. Identify approximations in inductance, winding-pack geometry, cooling, leads and thermal uniformity. Numerical defaults are not device characterization data.

## Acceptance work and reporting

First preserve and execute existing relevant tests. Add only checks that address a distinct physical/numerical failure mode:

1. Independent circular-loop axis field, current/turn polarity, off-axis field/vector-potential consistency, mutual linkage and conductor-property dimensions.
2. Known RL transient, controlled-source startup/limits, reciprocal coil response and electrical/thermal balance.
3. Native metric reconstruction, positive field-energy weights, incidence identities and PEC/periodic boundary behavior.
4. Raw local current continuity and particle/mesh work for angular variation and multi-cell orbits. State explicitly which wall events and source processes are supported.
5. Zero-current and uncoupled limits; driven field/circuit power balance; plasma-current enabled/disabled comparison at the same physical settings.
6. Coupled residual and refinement studies. Small energy error is necessary but not sufficient; compare current, field amplitudes, phase and particle observables.

Record exact inputs, executed environment, precision, software versions, residual definitions, iteration limits, measured failures and exclusions. Identify the present magnetic RMS diagnostics as unweighted cell-center samples, not volume RMS or magnetic energy. A long timestep can be stable while inaccurate. Do not claim M1 or GPU execution from Linux CPU results. Do not publish an operating-thruster result from the cavity case.

## Next production milestones

Replace the cavity with verified electrode/cathode/plume conditions and an exterior magnetic return-field domain. Introduce all required xenon and electron current/energy physics, conserving charge through reactions and surface exchange. Add dielectric/SEE/sheath handling before impact-based thermal predictions. Couple measured supply/winding properties and spatial temperatures, then measured nonlinear magnetic material laws and conducting-hardware losses as needed.

With nonlinear material response, solve coil and plasma sources in the same material state; do not blindly superpose two nonlinear solutions. Verify source work and material/thermal energy transfers. Validate the complete result against an identified experimental operating point only after numerical refinement.

Read `docs/CURRENT_POWER_UPGRADE_HANDOFF.md` for the plain-language architecture and `docs/CURRENT_MAGNETIC_PHYSICS_SPEC.md` for governing equations and primary sources. Finalize runnable commands and current test counts from the implemented API and execution report, not from guessed filenames or proposed interfaces.


## Runnable entry points and first new milestone

```bash
python -m pip install -e '.[plots]'
python -m hallcyl em-run --config configs_em/current_feedback.json --output outputs/current_feedback
python -m hallcyl power-run --config configs_power/coil_power.json --output outputs/coil_power
python -m unittest discover -s tests_cyl -v
```

Use `docs/APPROXIMATION_PRIORITY_ROADMAP.md` as the implementation order.
The current-feedback reference milestone is implemented; do not restart it from
a prescribed B-field. First preserve the numerical gates and select a tractable
physical discharge branch: full kinetic electrons for small resolved benchmarks,
or a separately labeled ion/neutral PIC plus electron-fluid current/energy model
for a whole-device M1 development case. Record the closure and its limitations.
Both branches retain native cylindrical geometry and explicit angular variation.

Develop moving xenon species and physical boundaries together. Define species,
charge-changing source and surface-event contracts first; implement mass,
charge, momentum, energy and terminal-current ledgers with them. Add verified
collision data and electron energy/transport before claiming sustained discharge.
Validate basic wall/sheath treatment before increasing secondary-emission detail.
Actual magnetic geometry/material characterization may proceed in parallel.

The source archive includes every local runtime import and input example, with
a SHA-256 manifest. External NumPy/SciPy/JAX/Matplotlib dependencies are declared
in pyproject.toml and are not vendored. Preserve failed evidence, exact inputs
and environment metadata. Do not claim performance or hardware calibration from
the short cavity reference or the illustrative 30-second winding component.
