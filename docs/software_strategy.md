# Software strategy and implementation roadmap

Date: 12 December 2026. These recommendations define a development path; integrations listed here are not included or tested unless the package's implementation-status report explicitly says otherwise.

## 1. Recommended architecture

Build a modular Hall-thruster application around an independently verifiable reduced model. Use an existing Hall-discharge code as a reference and optionally as a backend. Introduce a mature particle/HPC library when kinetic transport and scale justify it. Keep the device-specific physics and validation data outside the GUI and outside any one accelerator backend.

The immediate target is a conventional annular xenon thruster. The M1 version should run small deterministic models and verification problems with ordinary CPU numerical libraries. The main research target is axisymmetric r-z hybrid kinetic-ion/neutral plus electron-fluid transport, coupled to solid thermal and magnetic-circuit models. A separate axial-azimuthal or radial-azimuthal kinetic branch is needed to investigate turbulent electron transport; a final 3D model is a later decision.

The current starter transports ions and neutrals under prescribed E and electron temperature, and demonstrates nonlinear thermal/circuit coupling. Its B-dependent mobility is a diagnostic. It does not implement the target electron closure, resolve sheaths, or self-consistently predict a Hall discharge. Keeping that boundary explicit makes it useful as a test scaffold without presenting it as a completed multiphysics simulator.

## 2. Existing software: role and limits

| Candidate | Recommended role | What must still be developed or checked |
|---|---|---|
| HallThruster.jl | Independent 1D discharge reference, parameter studies, optional solver adapter | Thermal solids, evolving neutral velocity distribution, 2D geometry, kinetic wall interactions and azimuthal turbulence require additional models. |
| WarpX | Candidate backend for local electrostatic PIC-MCC benchmarks and later particle/HPC infrastructure | Hall electron transport, external current circuit, neutral depletion, device wall/sheath models and thermal/magnetic coupling are application work. |
| AMReX directly | Alternative for custom hybrid field/particle solvers when WarpX's solver organization is too restrictive | Greater implementation responsibility for deposition, fields, collisions, boundaries and verification. |
| External magnetostatic/thermal solver | Independent field-map generation or partitioned coupling | Match geometric coordinates, material laws, boundary conditions, time averaging, interpolation and conservation of transferred heat. |

### HallThruster.jl

The project is an open 1D Julia Hall-discharge solver with an MIT license. Its official model includes multiple ion charge states, drift-diffusion electron momentum, current/potential closure, and electron internal energy. The documented neutral simplification fixes velocity and temperature; the model is globally quasineutral and is not a sheath-resolving PIC code. [S1,S2] These properties make it a useful benchmark partner while also showing where this user's particle-flow and thermal requirements go beyond its base assumptions.

Use a process boundary first: write a versioned JSON input, invoke a pinned Julia environment, and read a versioned JSON result. The official documentation exposes JSON and Python workflows. [S3] Process isolation avoids making the M1 starter's basic installation depend on Julia and makes failures explicit. A reference wrapper must record the Julia version, project/manifest hashes, solver revision, input schema version and physical closure settings.

Do not compare nominally identical thrusters until the assumptions are matched: neutral injection, anode return, wall energy losses, transport coefficients, charge states, electron heat conductivity, viscosity, and inlet/outlet conditions. Agreement after shared calibration is weaker evidence than an independent prediction at held-out settings.

### WarpX

WarpX provides electromagnetic/electrostatic particle infrastructure, CPU/GPU support and collision modules. Its documented background MCC treats a fixed neutral background, while its other particle-collision pathways have different capabilities. [S4,S5] A static neutral background cannot capture neutral depletion/refill feedback by itself. Any integration must choose a genuinely evolving neutral model and demonstrate consistent creation/removal of particles and energy.

The existing WarpX hybrid option advances magnetic fields with Faraday's law and constructs currents through Ampere's law and an Ohm-law closure. [S6] The presence of the phrase "hybrid PIC" does not make it the required electrostatic Hall-discharge model. The target application needs boundary-driven current continuity, anisotropic electron transport, electron energy, collision chemistry, cathode/anode physics, and solid heat coupling. Treat the suitability decision as a short technical prototype, not a naming match.

A practical evaluation project is to reproduce one published electrostatic E-cross-B benchmark with minimal code changes, inspect boundary and particle-source hooks, and measure memory/time on the intended GPU. If achieving the Hall-specific electron closure requires replacing most of the field update, a custom solver on AMReX may be cleaner. Keep input and diagnostic conventions common so either path can be selected later.

## 3. Interfaces that preserve physics

Each subsystem should expose its inputs, outputs, units, validity domain and energy/particle ledger. Avoid a global state dictionary whose fields can be modified without ownership.

1. Geometry provides cell volumes, face areas, material regions, surface normals and boundary labels. In r-z, volumes include \(2\pi r\); an axial-azimuthal local model must identify its reference radius and periodic extent.
2. Species declares mass, charge state, representation, reaction participation and particle weight convention. Neutral xenon is a separate state, not an immutable density parameter.
3. Electron closure accepts heavy-species moments, B, wall/cathode conditions and circuit voltage/current. It returns electron flux/current, E/potential, temperature/energy flux and residuals.
4. Chemistry accepts local state and approved rate data. It returns stoichiometric particle sources, momentum transfer and energy exchange. Rate tables need independent metadata and range checks.
5. Wall models accept incident distributions or moments and return reflected/emitted species, surface charge and net heat. The wall thermal module must receive the same energy transfer that the plasma loses.
6. Magnetic models return vector B and source metadata from measured maps, analytic vacuum coils or nonlinear material solves. Distinguish these methods in every output.
7. Thermal models evolve component or mesh temperatures and return material-dependent parameters, radiation/conduction heat rates and an energy residual.
8. Circuits evolve supply, cable and coil state, enforce the chosen current/voltage control law, and expose external electrical work.
9. Diagnostics compute conserved quantities and observables from accepted states, including statistical averaging and time-step metadata.

Define normal directions once. Use SI internally; if electron temperature is represented in eV, name the field accordingly and convert \(k_BT_e=eT_{e,\mathrm{eV}}\) explicitly. Do not use the same "temperature" variable for kelvin and eV. A library adapter must perform one audited unit conversion at its boundary.

## 4. Staged implementation tasks

### Phase A: harden the reduced scaffold

Keep dependency-light NumPy/SciPy code, validated configuration, a CLI, diagnostics and reproducible cases. Complete elementary conservation and thermal/circuit tests. Save the implemented equations in a short model card. The prescribed E and electron temperature are controls, not self-consistent solution fields.

Add rate-table import with metadata, separate neutral temperature from wall temperature, and distinguish fixed mass flow from fixed inlet density. A gas-temperature change at fixed mass flow must modify the appropriate density/velocity relation; changing both independently silently changes the propellant input.

### Phase B: self-consistent 1D electrons

Add a conservative electron energy equation and a potential/current solution that meets terminal voltage and boundary flux constraints. Implement stiff chemistry and energy loss carefully, then reproduce LANDMARK case 3 before adding extra material feedback. Use an existing 1D solver for cross-checking, not as a source of undocumented numerical constants.

This is the first stage allowed to describe predicted discharge-current dynamics within a selected closure. If the anomalous collision frequency is prescribed, the model predicts the consequences of that closure; it does not predict the turbulence that causes the transport.

### Phase C: axisymmetric hybrid device

Introduce ions and neutrals as particles, initially with known fixed B and a verified electron-fluid solver. Validate cylindrical motion, particle weights, deposition and open boundaries separately. Add wall fluxes, accommodation, recombination and sheath energy transfer, then couple distributed thermal solids and field maps. Include anode return and downstream/cathode closure.

Dynamic neutral flow should support injector angular distribution, plenum response, particle temperature, wall scattering, gas recirculation and charge exchange. Add multiple charge states only after singly ionized mass/current/energy ledgers close.

### Phase D: azimuthal kinetic transport

Use local 1D-azimuthal, 2D axial-azimuthal or radial-azimuthal benchmarks to assess transport and wall effects. These are distinct geometries with distinct boundary assumptions. Extract a closure with validity bounds for the r-z model only after a parameter study; do not assume one fitted coefficient works for all B, density, wall states or propellants.

The device model and kinetic benchmark branch should share reaction data and diagnostic definitions without requiring identical spatial meshes or time integrators. Learn whether the expensive model changes a design decision before expanding to a complete 3D discharge.

## 5. Multi-rate coupling and numerical controls

Separate fast plasma transport, slower thermal evolution and still slower geometry erosion. The exact step sizes must come from stability, accuracy and convergence studies rather than hard-coded physical-time ratios.

At each macro step, advance the plasma with frozen or interpolated solid/magnetic state; accumulate particle and energy fluxes; update thermal/circuit/magnetic state; then check coupling residuals. Use subiteration when the changed B, gas injection or wall response materially changes the plasma load. A load averaged over too few oscillation periods aliases the thermal source. A macro step across a change of discharge regime can invalidate a frozen-load approximation.

Underrelaxation is a convergence tool, not physical damping. Save relaxation factors and show that converged results do not depend on them. If the electron solve fails or leaves the rate-table validity range, stop or reduce the step with a logged event. Do not conceal failures by clipping E, neutral inventory, or temperature without tracking the intervention.

Treat power-supply impedance as physics when investigating low-frequency oscillations; a perfectly imposed voltage and a finite-impedance circuit are different experiments. Likewise, current-driven and voltage-driven magnet coils have different thermal feedback.

## 6. Data contracts and reproducible runs

A run manifest should contain:

- Schema version, case identifier, source revision, runtime/backend versions and configuration hash.
- Geometry and operating values with explicit units; initial state and boundary conditions.
- Every active model and whether it is prescribed, solved, calibrated, synthetic, or unsupported.
- Material, cross-section and field-map identifiers, original sources, retrieval dates, license/redistribution status and content hashes.
- Time steps, mesh, particle counts/weights, random seed and all adaptive tolerances.
- Conservation summaries, solver failures, clipping/floor counters, convergence state and averaging interval.
- Hardware, elapsed wall time, peak memory where measured, diagnostic I/O size and separate startup/solve costs.

Use portable NumPy/CSV/JSON for the starter. For large runs, choose a structured HDF5 or openPMD layout after establishing the field/particle schema. Store restart state separately from plotted summaries. The restart must include RNG state, circuit state, surface charge and cumulative ledgers, not only plasma density.

Figures must label synthetic prescribed-field runs and measured comparisons. A finished plot is not evidence that the governing model is validated.

## 7. M1 and GPU planning

The M1 is appropriate for development, small 1D studies, reduced thermal networks, unit verification, data preparation and modest reference calculations. Do not assume that an available GPU API accelerates sparse solves or particle deposition automatically. WarpX's documented GPU paths target NVIDIA/AMD/Intel; Apple Metal is a separate engineering task, not an existing feature of this plan. [S4]

Measure a small workload before buying or reserving large GPU time. Report cells, particles, time steps, modeled time, precision, output cadence and hardware. Include host/device transfer and compilation/setup time. Compare CPU and GPU using identical physics and accepted accuracy, not merely identical iteration count.

An explicit kinetic-electron solver may be constrained by plasma frequency, electron gyromotion, Debye-scale resolution and particle transit. An electrostatic field solve removes electromagnetic-wave propagation from the model but does not remove those kinetic stability and accuracy constraints. A quasineutral hybrid model trades some of those costs for closure assumptions and nonlinear field solves.

Estimate memory from stored arrays and live particle attributes, then measure allocation overhead. Scale from a representative short run only after confirming that the selected physical transient and diagnostic averaging duration are adequate. No wall-clock prediction or M1/GPU speedup is claimed in this handoff.

## 8. Reuse, licenses, and delivery

HallThruster.jl identifies the MIT license; WarpX identifies BSD-3-Clause-LBNL, and AMReX publishes its own redistribution conditions. [S1,S7,S8] Preserve the actual license and notices for any incorporated code and pin versions. A software license does not automatically grant redistribution rights to every reaction table, material dataset or experimental file used by that software.

LXCat provides community cross-section data, but its published general terms reserve ownership to contributors and restrict third-party redistribution and commercial use. [S9] Therefore the starter should ship clearly synthetic illustrative rates or independently authorized data, plus a loader for user-provided tables. Record permission and attribution for any production dataset. Do not silently copy a cross-section table into a commercial product merely because it was downloadable.

Keep the user's project license decision separate from third-party licenses. Deliver all runtime modules, configuration examples, verification tests, data schemas, documentation and dependency declarations in the source archive. Optional integrations must state how to obtain their external dependency and must fail clearly when unavailable; a no-op stub cannot be marked implemented.

## Primary references

[S1] HallThruster.jl repository, license and project overview: https://github.com/UM-PEPL/HallThruster.jl

[S2] HallThruster.jl physics model: https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/

[S3] HallThruster.jl documentation, including JSON/Python workflows: https://um-pepl.github.io/HallThruster.jl/dev/

[S4] WarpX supported features and computing backends: https://warpx.readthedocs.io/en/latest/

[S5] WarpX collision algorithms: https://warpx.readthedocs.io/en/latest/theory/multiphysics/collisions.html

[S6] WarpX kinetic-fluid hybrid model: https://warpx.readthedocs.io/en/latest/theory/models_algorithms/kinetic_fluid_hybrid_model.html

[S7] WarpX license: https://github.com/BLAST-WarpX/warpx/blob/development/LICENSE.txt

[S8] AMReX license: https://github.com/AMReX-Codes/amrex/blob/development/LICENSE

[S9] LXCat terms and citation instructions: https://nl.lxcat.net/instructions/how_reference.php

[S10] Marks, Schedler and Jorns, HallThruster.jl: a Julia package for 1D Hall thruster discharge simulation, JOSS 8(86), 4672 (2023): https://doi.org/10.21105/joss.04672

