# Hall Thruster Simulation Framework

## Development handoff

Baseline selected on 12 December 2026: conventional annular xenon Hall thruster, Apple M1 first, GPU execution later.

## 1. Recommended development direction

Build a coupled plasma, gas-flow, surface, thermal, magnetic, and circuit simulator. The main engineering model should be two-dimensional and axisymmetric in radius and axial position, with kinetic ions and neutrals and a fluid electron model. Retain a fast one-dimensional model for verification, calibration, and parameter screening. Add a separate azimuthally resolved kinetic branch when the question requires electron drift turbulence or rotating spokes.

The package provides a working Python foundation and a detailed design for the physics upgrades. Its executable is a reduced prescribed-field demonstrator: it transports neutrals and singly charged ions, maintains conservative atom accounting, and integrates nonlinear wall/coil thermal states and the coil circuit. The electric field and electron temperature are prescribed. The magnetic field affects an electron-mobility diagnostic but does not yet feed back into discharge potential, electron energy, or ionization. This implementation boundary is deliberate and recorded in every simulation result.

The next task is therefore a coupled electron-current, electric-potential and electron-energy solver. Adding more physics to a prescribed discharge before this closure exists would make it easy to produce attractive plots with an incomplete energy and current balance. An independent axial model such as [HallThruster.jl](https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/) provides a useful comparison once geometry, equations, source terms and boundary conditions are matched.

### What is delivered

- Complete importable Python source, a command-line interface, default configuration and numerical verification tests.
- A finite-volume axial ion/neutral demonstrator with conservative single ionization, ion acceleration, inlet perturbations and cumulative flux accounting.
- Two-node wall/coil thermal dynamics, fourth-power radiation, thermal conductances, temperature-dependent coil resistance, current and voltage drive modes, and an explicitly illustrative magnetic-amplitude proxy.
- A separate vacuum-coil vector-field generator with analytic and divergence-refinement checks.
- Scripts for reproducible demonstrations and plotting, a quickstart notebook, and generated sample results.
- Detailed physics, architecture, software-reuse and validation specifications, plus an implementation assignment suitable for Claude Code.

The supplied parameter values define a development example. They are not a characterized commercial thruster, a reproduction of a published device, or validated xenon reaction/material data.

## 2. Fidelity and capability boundary

| Stage | Implemented or intended model | Main purpose |
|---|---|---|
| V0, delivered | 1D heavy-species fluid transport with prescribed E and electron temperature; lumped thermal/circuit model | Verify interfaces, atom conservation, forced flow changes and component couplings |
| V1, next | Self-consistent 1D quasineutral discharge with electron current, potential and energy | Mean discharge structure, closure studies and candidate breathing oscillations |
| V2, engineering target | Axisymmetric r-z ion/neutral PIC plus electron fluid, sheaths, solid heat transfer and vector magnetostatics | Wall loads, radial transport, neutral distributions, geometry and warm magnetic behavior |
| V3, kinetic branch | Axial-azimuthal electron-ion PIC/MCC, with domain appropriate to the mode | Electron drift instability and azimuthal transport |
| V4, selective extension | Three-dimensional cathode, discharge or plume regions | Azimuthal asymmetry, thrust vector and plume interactions |

Two-dimensional axisymmetry includes radial losses and separate inner/outer walls but removes azimuthal variation by construction. It cannot resolve rotating spokes or azimuthal electron drift instabilities. Conversely, a flat axial-azimuthal sector omits radial wall structure and may constrain the wavelengths that can develop. Choose geometry by the observable, not by the label “2D.” The [LANDMARK axial-azimuthal benchmark](https://jpb911.wixsite.com/landmark/test-case-2a) explicitly states its magnetic-field, source and boundary assumptions.

The V0 implementation has only directed neutral flow and cold, forward-moving ions. It omits ion pressure and backflow, radial wall losses, charge exchange, multiple charge states, cathode coupling, a plume and resolved electron kinetics. Its ion exit momentum flux is a useful numerical observable, but it is not a complete or calibrated thrust calculation. Ion exit current is not total discharge current. The full limitations are serialized in the output metadata.

## 3. The nonlinear couplings the full model must contain

The essential development requirement is two-way coupling. Changing a thermal, magnetic or flow input must ultimately change the plasma through a physically specified path, and the resulting plasma loads must return to the solids, gas and circuits. The following register separates the mechanisms from their implementation status.

| Mechanism | Why it matters | V0 status and next action |
|---|---|---|
| Neutral depletion and refill | Ionization removes available propellant while inflow replenishes it | Conservative single ionization and directed inflow implemented; add self-consistent electron energy |
| Gas temperature and accommodation | Changes neutral speed, density, residence time and wall return | Wall-temperature-dependent uniform speed surrogate implemented; add velocity distributions and gas energy |
| Inlet steps and periodic disturbances | Tests flow-controller response and discharge sensitivity | Step and sinusoidal mass-flow forcing implemented; add plenum and spatial injector profiles |
| Electron heating and ionization | Rates can change sharply with electron energy | Prescribed electron temperature; implement conservative electron energy and rate feedback |
| Magnetized transport | Mobility depends on B, collisions, density and electron state | Mobility diagnostic implemented; connect it to current/potential solve in V1 |
| Anomalous cross-field transport | Unresolved electron turbulence affects discharge closure | Illustrative diagnostic coefficient; create calibrated, replaceable closure interface |
| Charge exchange and multicharge ions | Changes velocity tails, wall impacts, current and thrust relationships | Designed for V2; require event-level conservation and provenance-aware data |
| Sheath and secondary emission | Couples wall current, electron loss, ion impact energy and surface heating | Designed; implement branch-aware sheath and emission model |
| Surface charging and leakage | Can change local potentials and the assumption of constant axial current | Designed; include charge storage and current continuity |
| Wall and coil heating | Alters resistance, gas accommodation and material state | Lumped thermal states implemented; plasma deposition remains prescribed |
| Radiation and contact conduction | Heat removal is nonlinear and geometry dependent | Ambient T-to-the-fourth radiation and conductance network implemented; add enclosure view factors and contact data |
| Temperature-dependent resistance | Current and Joule heat respond differently to drive mode | Implemented with current/voltage modes and an independent energy ledger |
| Magnetic saturation and warm field topology | Affects electron confinement and wall-facing field geometry | Scalar saturation/temperature proxy only; replace with vector field maps or nonlinear magnetostatics |
| Plasma-induced magnetic field | Applied-field approximation can fail at the required accuracy | Designed; assess current-based field perturbation before adding self-field solve |
| Cathode and external circuit | Electron supply, coupling potential and electrical dynamics affect discharge | Coil circuit only; add discharge supply and cathode boundary models |
| Facility ingestion and plume | Ground-test pressure and walls change inflow and measured behavior | Designed; separate facility and flight conditions |
| Erosion and geometry evolution | Changes channel shape, surface properties and field alignment over time | Designed as a slow model after validated wall-impact spectra |

Magnetic geometry deserves special attention. [NASA/JPL magnetic-shielding research](https://ntrs.nasa.gov/citations/20120013809) relates wall protection to changes in near-wall field/potential structure, ion impact energy and particle flux. A change in the amplitude of a one-dimensional B profile cannot reproduce that physics. Likewise, the [NASA thermal-model study](https://ntrs.nasa.gov/citations/20170000961) treats conduction, radiation and component temperatures as a coupled assembly problem; a single temperature cannot establish a local hot-spot limit.

## 4. Governing-equation contract

The complete derivation, conventions and boundary models are in `docs/physics_spec.md`. The principal implementation contracts are summarized here. Use cylindrical coordinates with positive axial direction from anode to plume. Use SI internally; electron temperature may be accepted in eV only through an explicit conversion to energy in joules. The electron charge is negative, and conventional electron current is opposite electron particle flux.

### 4.1 Heavy species

Conserve xenon nuclei across all reactions. Ionization changes charge state and creates an electron; it does not create another xenon atom. In the axial bridge, evolve neutral number density, ion number density and ion momentum as conservative quantities. A newborn ion inherits the parent neutral velocity. In the kinetic model, each macroparticle carries a physical atom/ion count separate from charge state.

$$
\frac{\partial n_n}{\partial t}+\nabla\cdot(n_n\mathbf{u}_n)=-S_{\mathrm{ion}}
$$

$$
\frac{\partial n_i}{\partial t}+\nabla\cdot(n_i\mathbf{u}_i)=S_{\mathrm{ion}}
$$

For axisymmetric cells, use the physical annular volume and the matching face areas. Do not use Cartesian cell volumes or omit the radial geometry factors in particle deposition. Add neutral-neutral DSMC only where the collisional regime calls for it; use a kinetic or free-molecular treatment where neutral mean free paths are comparable to the channel. Treat the plenum and channel with different flow models when their regimes differ.

Charge exchange should preserve the relevant distributions. In resonant Xe+/Xe exchange, the fast ion becomes a fast neutral and the slow neutral becomes a slow ion to leading order. A drag-only substitute does not preserve both populations. Multiple charge states require their own continuity, momentum and energy bookkeeping. Each collision model must specify its valid energy range and interpolation policy.

### 4.2 Electron current and potential

For the bulk hybrid model, obtain electron density from charge-weighted ion density. Solve total current continuity with the electron drift-diffusion momentum closure. Retain the electron pressure-gradient term and a consistent Hall-current sign. A uniform crossed-field test must reproduce the correct E-cross-B electron drift.

$$
\mu_\perp=\frac{e\nu_{\mathrm{eff}}}{m_e(\nu_{\mathrm{eff}}^2+\omega_{ce}^2)},\qquad \omega_{ce}=\frac{e|B|}{m_e}
$$

The effective collision rate combines identified collisional processes and a separately labeled anomalous contribution. It is a model closure. The framework must permit more than one closure and retain its calibration data and coefficients. Do not give one fitted Bohm-like coefficient the status of a universal material property.

In the one-dimensional constant-area limit, use the applied plasma-domain voltage integral to solve total current and reconstruct axial electric field. If sidewall leakage or charging carries net current, modify continuity; a spatially constant axial current is then generally incorrect. Apply anode and cathode/sheath drops consistently with the declared plasma-domain voltage.

### 4.3 Electron energy

Evolve electron energy density conservatively, not temperature alone. Include electric work, energy transport, excitation, ionization, electron-heavy-species exchange and appropriate wall losses. Use either a consistent enthalpy-flux or pressure-work form. Counting full electric work and a duplicate Ohmic heating term injects energy twice.

$$
\frac{\partial w_e}{\partial t}+\nabla\cdot[(w_e+p_e)\mathbf{u}_e+\mathbf{q}_e]=S_e
$$

$$
S_e=\mathbf{j}_e\cdot\mathbf{E}-Q_{\mathrm{inelastic}}-Q_{\mathrm{eh}}-Q_{\mathrm{surface}}
$$

The electron distribution assumption must accompany reaction data. Temperature in eV and mean electron energy in eV differ by a factor of 3/2 for a Maxwellian. The [HallThruster.jl collision documentation](https://um-pepl.github.io/HallThruster.jl/stable/collisions/) illustrates why table-axis metadata matters. The supplied loader accepts a declared electron-temperature axis and rejects a mismatched axis rather than silently converting an unspecified distribution.

### 4.4 Thermal and magnetic subsystems

The target solid model solves temperature-dependent heat conduction with surface deposition, Joule heating, thermal contacts and radiation. A lumped network is appropriate for early component studies; spatial solids are needed to resolve local hot spots and gradients. A surface radiating directly to a uniform environment is different from a hot internal enclosure with mutual radiation.

$$
\rho_s c_p(T)\frac{\partial T}{\partial t}=\nabla\cdot[k(T)\nabla T]+q_{\mathrm{Joule}}+q_{\mathrm{vol}}
$$

$$
q_{\mathrm{rad}}=\epsilon(T)\sigma_{\mathrm{SB}}(T^4-T_{\mathrm{env}}^4)
$$

The magnetic model should begin with a measured vector field or an independently validated magnetostatic map. Add temperature-dependent magnetic properties and nonlinear B-H behavior when the operating range requires them. Unit-current maps can be superposed only within an appropriate linear regime. Saturating poles may change field topology as well as magnitude.

$$
V_c=R(T_c)I_c+\frac{d\lambda(I_c,T_c)}{dt},\qquad P_{\mathrm{Joule}}=I_c^2R(T_c)
$$

Under ideal current control, current remains fixed while resistance and Joule heating rise with temperature. Under fixed voltage at steady state, current decreases as resistance rises. With nonlinear magnetic material, the flux linkage in the circuit must be consistent with the field solution and stored magnetic energy. The V0 constant-L circuit and B saturation proxy are separate component approximations, not an energy-consistent saturating magnetic circuit.

## 5. Thermal and particle-flow design details

Divide the full thermal model into inner ceramic, outer ceramic, anode, pole pieces, core, coils, supports and mount. Feed each surface patch its actual incident particle distribution and sheath-corrected energy deposition. Record ion, electron, neutral, absorbed-radiation and coil-heating contributions separately. Do not add a fitted total wall heat on top of the same resolved particle deposition.

Represent temperature-dependent conductivity, heat capacity, emissivity, contact conductance and magnetic properties using explicit data curves and validity limits. Do not infer a material law from a generic coefficient. For secondary electron emission or accommodation, temperature dependence should be included only with a documented physical or empirical model. A proposed effect and a measured property must remain distinguishable.

Use a surface energy ledger that includes reflected and emitted particles, sheath work, recombination and internal-energy changes. Compute the same event once and distribute its energy/current consistently to plasma, wall and circuit. The ordinary negative-sheath formula must not be continued through an inadmissible high-emission regime by clipping the emission yield.

Neutral injection must be specified through flux. If total mass flow is fixed, raising neutral temperature changes the velocity distribution and hence the density required to deliver that flow. Holding both inlet density and mass flow fixed while changing speed over-specifies the boundary. For a directed mean-flow prototype, the constraint is:

$$
\dot{m}_n=m_{\mathrm{Xe}}A n_n u_n
$$

For kinetic injection, sample the flux-weighted incoming distribution, not an unweighted volume Maxwellian. Add spatially nonuniform injection, plenum pressure, valve dynamics and composition only through a boundary model that conserves mass, momentum and energy. Steps and sinusoids are useful controlled experiments, but the production feed model should also support finite ramps, pulses and seeded band-limited fluctuations.

In V0, wall temperature changes a spatially uniform neutral-speed surrogate and its corresponding inlet density. It does not solve gas momentum or energy, nor the finite travel time of a thermal change from injector to downstream cells. This limitation is particularly relevant for rapid temperature transients. The target kinetic neutral model removes that approximation.

## 6. Numerical architecture and coupling order

Keep physics modules independent of plotting, file formats and hardware. Use separate state objects for heavy species, electrons, surfaces, solids, magnetic field, coil circuit, discharge supply and feed system. Every module returns fluxes and residuals as well as state. Explicit units and sign conventions are part of the interface, not comments left for later.

The first self-consistent plasma step should predict heavy-species moments, solve current continuity and potential, advance electron energy, update reactions and correct the heavy-species state. Iterate this coupled update until current, energy and state-change residuals pass. If the iteration fails, reject or reduce the step. Record regularization, rejected steps and positivity interventions.

Use fast plasma windows to accumulate heat, surface currents and particle return. Advance thermal and magnetic states on a slower time scale, then update injection and transport. Under-relax or iterate slow feedback when needed. Do not multiply thermal time by an arbitrary acceleration factor and call the result a real startup transient. For a steady thermal solve, show that the fast discharge statistics used as forcing are repeatable and insensitive to the averaging window.

Different physics has different resolution requirements. Explicit electron PIC can be constrained by electron time and Debye-length scales; the hybrid model avoids resolving electron particles but introduces transport and sheath closures. Full electron kinetics should be used for targeted mechanisms rather than assumed necessary for every thermal design question. Published [WarpX Hall-thruster simulations](https://link.springer.com/article/10.1007/s44205-025-00133-1) provide a concrete kinetic reference and also show why solver tolerance and resampling choices require physical checks.

Checkpoint files must include all solver state, random streams for kinetic models, material history where applicable, collision and field-map identities, circuit states and cumulative ledgers. A restart that loses accumulated surface charge, changes the seed or resets circuit state is a different experiment.

## 7. Running the supplied framework

Use a native arm64 Python installation on the M1. From the extracted project root, create an isolated environment and install the package with plotting support:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m unittest discover -s tests -v
python -m unittest discover -s extras -v
python -m hallthruster inspect --config configs/demo.json
python -m hallthruster run --config configs/demo.json --output outputs/demo
python scripts/plot_results.py outputs/demo
```

Run the long thermal component demonstration separately from the plasma time loop:

```bash
python -m hallthruster thermal --config configs/demo.json --duration 300 --output outputs/thermal
python extras/vacuum_coils.py --output outputs/vacuum_map --plot
python scripts/run_demo_suite.py --output outputs/demo_suite
```

The thermal command prescribes wall heating and does not solve plasma during the long time interval. The vacuum-map command models circular filaments in vacuum, not a ferromagnetic thruster circuit. The demonstration suite compares baseline, an imposed flow step, a hotter wall and a magnetic diagnostic control, then compares fixed-voltage and fixed-current thermal runs.

The quickstart notebook exposes the same Python API. Edit a configuration, run it and inspect the generated profiles and ledgers. The command-line path is the reproducibility reference; the notebook is a convenience layer. All runtime imports, configurations, source modules and required support scripts are included.

### Inputs to change first

| Configuration group | Examples | Interpretation |
|---|---|---|
| geometry | Channel length, inner/outer radius, axial cells | Annular area and axial discretization; no resolved radial structure in V0 |
| plasma | Voltage, electron-temperature profile, ion seed, rate selection | Voltage and temperature profiles are prescribed development inputs |
| flow | Mass flow, gas temperature, accommodation, step or sinusoid | Total inflow includes the explicitly recorded small ion seed fraction |
| thermal | External wall heat, heat capacities, conductances, emissivities, initial temperatures | Illustrative component laws, not characterized materials |
| circuit | Current or voltage mode, resistance law, inductance and initial current | Constant-current mode requires a compatible initial current |
| magnetic | Reference amplitude, reference current, saturation and temperature coefficients | Synthetic B amplitude; mobility diagnostic only |
| run | Duration, output interval, maximum step, CFL and maximum steps | Change resolution separately from physical controls |

The baseline has a 30 mm channel, 40/50 mm inner/outer radii, 300 V, 5 mg/s, and an imposed electron-temperature profile. These values are illustrative design inputs. Changing them does not establish that a real thruster with those dimensions operates stably or has the displayed momentum flux.

### Outputs

The plasma command writes `history.csv`, `profiles.csv`, `potential_edges.csv`, `result.npz` and `metadata.json`. Histories include neutral/ion inventories, cumulative inlet and outlet atom counts, ion exit current and momentum flux, thermal/circuit states and conservation residuals. Edge-centered potential is stored separately from cell-centered quantities, preventing silent truncation or centering ambiguity.

Metadata contains the complete effective configuration, rate provenance, fidelity level, numerical work and limitations. The demonstration suite adds an environment record and a concise numerical summary. Read the interpretation with the output. Small bookkeeping residuals establish that a numerical balance was implemented consistently; they do not validate the physical closure or the synthetic input data.

## 8. Development work packages and acceptance gates

### Package A: preserve and verify the foundation

Run the delivered tests and demonstrations from a clean extraction. Confirm that source files, imports and inputs are complete. Verify the discrete voltage normalization, conservative source update, steady matched-flow case, independent acceleration case, thermal analytic limits, RL response and vacuum field reference. Record the host and dependency versions. Retain results as regression data with tolerances justified by the numerical scheme.

### Package B: close the axial discharge

Implement electron-current continuity, potential and conservative electron energy. Add documented wall-loss/anode/cathode closures. Use manufactured solutions before comparing a discharge benchmark. Match the [LANDMARK axial fluid/hybrid case](https://jpb911.wixsite.com/landmark/test-case-3) term by term, including magnetic profile, atom transport, anomalous transport, source terms, sheath assumptions and electron energy losses. Run at multiple meshes and time steps and compare time-averaged profiles plus time-resolved current behavior.

Do not calibrate the new solver to a benchmark while changing the benchmark equations. Label each change from the published problem. A verified implementation may still disagree with a real thruster because the model assumptions or input data differ.

### Package C: make neutrals and surfaces physical

Introduce kinetic neutrals, wall accommodation and CEX. Extend ion populations to multiple charge states after data and source bookkeeping pass. Add surface absorption/reflection, particle-current balance, secondary electron emission, and wall deposition with shared ledgers. Verify a half-space injector, a ballistic transport problem, charge-exchange velocity swapping, unequal particle weights and sheath current/energy closure.

### Package D: build the axisymmetric hybrid solver

Implement conservative cylindrical geometry, ion/neutral particle push and deposition, and a tensor electron-fluid solve. Verify analytic geometry factors and manufactured potential/heat fields. Test particle and mesh convergence, sensitivity to wall spacing and boundary placement, and convergence of surface flux statistics. Include inner and outer wall quantities separately.

### Package E: close thermal, magnetic and feed feedback

Replace external wall heat with plasma deposition and replace the B proxy with measured/FEM vector maps. Add spatial solids or a justified thermal network, contact conductance and radiation enclosure. Add separate coil/core states and a consistent nonlinear flux-linkage model if saturation matters. Add injector/plenum dynamics and flow-distribution control. Validate current-controlled and voltage-controlled hot-field behavior at multiple conditions.

### Package F: add targeted kinetic/GPU capability

Reproduce a published axial-azimuthal case before adding extra processes. Prefer a thin WarpX adapter to rewriting particle management, deposition and parallel infrastructure. The documented [WarpX hybrid model](https://warpx.readthedocs.io/en/latest/theory/models_algorithms/kinetic_fluid_hybrid_model.html) has its own electromagnetic and electron-pressure assumptions; it is not automatically the externally driven Hall-discharge closure needed here. Preserve a double-precision CPU reference for comparison. Validate every performance change that could alter distributions or conservation.

### Package G: establish predictive scope

Use measured geometry, field maps, flow, electrical waveforms, wall/core/coil temperatures, thrust and plume diagnostics. Separate calibration conditions from validation conditions. Freeze closure parameters before evaluating held-out operating points. Report uncertainty and the operating window in which a stated accuracy is supported. Add erosion or lifetime estimates only after incident-ion distributions, surface yield laws and evolving geometry are supported independently.

## 9. Experiment and measurement plan

The initial numerical experiments are designed to isolate causes. First vary mass flow at fixed inlet temperature and field; then vary temperature at fixed total mass flow; then compare coil control modes under identical initial conditions. In the self-consistent model, sweep field strength and shape independently of mass flow. Vary closure coefficients separately so a change attributed to magnetic hardware is not actually a transport retuning.

For flow experiments, measure or input time-resolved mass flow, injector/plenum conditions, discharge current and voltage, and neutral/ion velocity or density where available. For thermal experiments, retain warmup and cooldown records, coil resistance/current, wall and mount temperatures, emissivity assumptions, contact boundaries and chamber conditions. For magnetic experiments, use vector maps at multiple currents and temperatures. A single cold centerline B trace is insufficient for topology-dependent wall physics.

Use experimental uncertainty as part of comparison. Temperature inferred by infrared imaging depends on emissivity and viewing geometry; pressure readings depend on gas species and gauge location; intrusive plasma diagnostics can perturb the discharge. Record these conditions rather than treating every measurement as an exact constraint. Identify the observables the solver actually represents.

Breathing-mode claims need special controls. A peak caused by a sinusoidal inlet is a forced response. To demonstrate a self-excited mode, use steady boundary controls, perturb the autonomous discharge slightly, and test growth/persistence after forcing is removed. Compare frequency, amplitude, phase and spatial structure across grid, time-step and closure variations. The fixed-ionization kinetic LANDMARK case suppresses the neutral feedback needed for that test.

For azimuthal behavior, vary sector length or full-annulus resolution, particle count and seed. Report allowable mode numbers and the role of periodic boundaries. For plume studies, vary downstream/radial domain extent and facility pressure. For thermal equilibrium, compare different averaging windows and warm/cold initial states to detect multiple equilibria or hysteresis-like behavior.

## 10. Conservation and evidence

Maintain four coupled ledgers: xenon nuclei, electric charge, momentum and energy. They must include injection, exhaust, wall absorption/reemission, surface storage, electrical work, chemical/internal energy, radiation and mount losses as appropriate to the selected model. Internal transfers appear once as a loss and once as a gain. Do not compare independently calculated wall heat and plasma energy loss and assume equality.

The delivered mass balance is a useful end-to-end numerical check. The thermal/circuit ledger independently integrates supplied power and rejected heat and includes inductive stored energy. The ion kinetic-energy ledger also records numerical mixing and advection dissipation; because those terms can be inferred from before/after energy, its near-zero residual is bookkeeping rather than an independent proof of physical energy accuracy. Analytic acceleration and convergence tests supply separate evidence.

Use proposed acceptance thresholds as development decisions, not achieved performance claims. The detailed validation plan specifies component limits, convergence studies, benchmark metrics and held-out validation. Any threshold should be revised when measurement uncertainty, numerical order or the requested engineering decision requires it. No published Hall-thruster benchmark or experimental validation has been completed by this delivery.

## 11. M1 execution and GPU expansion

The delivered implementation uses NumPy and SciPy on the CPU. It is designed for small runs on an M1, but the included timing measurements were produced on the execution host recorded in the sample metadata, not on the user's Mac. Run the same suite locally to establish actual M1 performance. Do not promise a specific device runtime from those measurements.

Profile before optimizing. The first likely targets in a particle implementation are pushing, collisions, deposition, sparse field solves and output volume. Retain contiguous arrays and clean module boundaries. Add compiled CPU kernels as a separate verified backend. A single GPU backend should first reproduce the CPU reference with identical equations and controlled statistical differences.

CUDA/HIP/SYCL availability does not imply Apple Metal support. The GPU research branch should target supported NVIDIA/AMD/Intel infrastructure through an appropriate upstream runtime; an M1 Metal backend would be an additional development and validation task. Do not claim automatic differentiability merely because a Python interface exists. If optimization or learning is later added, start with finite-difference/ensemble sensitivity checks and document stochastic/non-smooth behavior.

## 12. Data required for a particular thruster

To move from framework to a specific device, collect channel and pole geometry; wall materials; anode and cathode configuration; coil winding/current/drive information; cold and warm vector field maps; thermal contacts and mount boundary; calibrated propellant flows; discharge/cathode electrical data; facility pressure and geometry; and measurement uncertainties. Cross sections and surface/material laws need provenance and applicable conditions.

The first device-calibration task should fill a data manifest and leave missing quantities explicit. Use parameter ranges for unmeasured quantities and assess sensitivity before asking for expensive measurements. Do not invent a detailed material curve or field map to make the input file look complete. Preserve synthetic examples as examples, with distinct filenames and metadata.

The implementation assignment, source and validation specifications make the next action concrete: close the one-dimensional electron current and energy system, verify it independently, then expand to axisymmetric particles and two-way thermal/magnetic/flow coupling.
