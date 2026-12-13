# Native cylindrical Hall-thruster framework — v0.4

**Current-driven magnetic fields, moving-charge feedback, and an ordered path to
a physical xenon Hall discharge.** The active geometry is `(r, theta, z)` with
the full angular dimension. Positions and physical velocities remain native
cylindrical quantities. No axisymmetry is imposed on the plasma.

This release adds a hand-coded, fully coupled implicit **Maxwell–particle–coil
circuit reference** and a separate longer **winding power/thermal example**.
Both compute magnetic field from current. The electromagnetic reference also
computes moving-charge fields, induction, and reciprocal coil back-EMF.

These are working numerical/component references, not a validated Hall discharge.
The coupled example has cold drifting electrons, a fixed positive background,
conducting radial field boundaries, periodic axial boundaries, and no particle
wall-crossing model. It contains no evolving xenon ions, chemistry, cathode,
dielectric sheath, open exhaust, or magnetic core. Inputs are illustrative.

## Start here

1. `docs/APPROXIMATION_PRIORITY_ROADMAP.md`: ordered approximations and gates.
2. `docs/CURRENT_POWER_UPGRADE_HANDOFF.md`: implemented physics and limitations.
3. `docs/CURRENT_POWER_VERIFICATION_REPORT.md`: actual results and failed studies.
4. `CLAUDE_CODE_ASSIGNMENT.md`: concrete next developer assignment.
5. `docs/CURRENT_MAGNETIC_PHYSICS_SPEC.md`: equations and primary sources.
6. `configs_em/README.md` and `configs_power/README.md`: exact input meanings.

The final Word/PDF handoff in `docs` combines the roadmap, implementation handoff
and verification results. Older files retain original version labels. Current
v0.4 decisions take precedence over historical designs.

## Run on the M1 CPU first

From the extracted project root, with Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m hallcyl em-run --config configs_em/current_feedback.json --output outputs/current_feedback
python scripts/plot_current_feedback.py outputs/current_feedback
python -m hallcyl power-run --config configs_power/coil_power.json --output outputs/coil_power
python scripts/plot_coil_power.py outputs/coil_power
```

The electromagnetic default has 96 representative electrons on 4 radial × 12
angular × 4 axial cells, physical Maxwell constants, 40 turns, and 80 steps of
0.2 ps. Its duration is **16 ps**: a numerical startup test, not physical ignition,
thermal prediction or steady operation. `configs_em/quick_feedback.json` gives
a four-step smoke run.

The separate power example runs an illustrative 200-turn winding for 30 s,
demonstrating current rise, supply limits, Joule heating, resistance feedback,
and field changes. It has no plasma or iron core. Its free-space field boundaries
differ from the Maxwell cavity; do not add the two coil fields or their energies.

NumPy/SciPy CPU double precision is the electromagnetic backend. Verification
ran on Linux CPU; M1/Metal and GPU timings were not measured. Matplotlib is
optional for plots. No external PIC engine is required.

## Electrical inputs and energy meaning

Coil current follows voltage, resistance, linked flux and supply compliance.
Current mode uses a finite-gain controller. Power mode is nominal voltage with
a positive input-power ceiling, not exact constant-power regulation. The ideal
reference source can absorb returned energy; regeneration is logged. Real
nonregenerative supplies need characterized protection and bandwidth models.

The same winding port deposits current and returns induced loop voltage.
The field equations retain displacement current and induction: full Maxwell,
not Darwin. Charge-conserving trajectory deposition and work-conjugate electric
gather couple native particle orbits to fields. Unconverged coupled steps and
unsupported radial particle crossings fail explicitly.

The energy ledger includes particle motion, resolved electric/magnetic energy,
unresolved external lead inductance, coil heat, source work and outward heat.
Resolved winding inductance is not counted again as lumped coil energy. CSV
names contain SI units; metadata records exact inputs, methods and limitations.

## Verification and remaining approximations

```bash
python -m unittest discover -s tests_cyl -v
python -m unittest discover -s tests -v
python -m unittest discover -s extras -v
```

Without optional JAX, its specific tests skip. Exact executed counts, versions
and logs are in `sample_results/verification/verification_v4.json`. Tests cover
analytic/manufactured fields, topology, local continuity, particle/mesh work,
reciprocal circuits, limits, thermal balance and the coupled driver.

The first 160 ps electromagnetic study conserved energy but failed state
refinement. A fast discrete winding/lead mode was missed by the vacuum-only
time-resolution check. The new combined guard rejects those steps. At a fixed
16 ps final time, 0.4, 0.2 and 0.1 ps studies show approximately second-order
field/current refinement. The default final current still differs by about
0.54% from the finest comparison. This is limited temporal evidence, not spatial,
particle, long-duration or device validation. Both studies are retained in
`sample_results/em_independent_refinement.json`.

Priority order: numerical convergence; current/field/circuit feedback; physical
species and boundaries developed together; reactions and electron energy/transport;
actual magnetic hardware; spatial thermal response; feed/cathode/power dynamics;
erosion/aging. The roadmap separates completed reference gates from missing physics.

## Retained electrostatic and reduced components

```bash
python -m hallcyl run --config configs_cyl/quick_cylindrical.json --output outputs/electrostatic
python -m hallthruster run --config configs/demo.json --output outputs/flow
python -m hallthruster thermal --config configs/demo.json --duration 300 --output outputs/thermal
```

The separate v0.3 electrostatic branch retains its own approximately 9%
potential-refinement sensitivity; the new Maxwell results do not resolve that
older result. The 1D flow/thermal examples and native neutral injector are
components, not already-connected xenon electromagnetic PIC. Historical
Cartesian v0.2 files are under `reference_v2_cartesian` and are not installed
or selected by the active cylindrical entry point.

The optional JAX scalar Poisson backend remains available:

```bash
python -m pip install -e '.[jax,plots]'
python scripts/compare_jax_poisson.py
```

It does not make Maxwell, particles or chemistry JAX-based. Any GPU port must
preserve native metrics, constraints, current/work identities and refinement
evidence. All runtime files, configs, tests, results and handoffs are included.
`SOURCE_MANIFEST_SHA256.json` records the archive inventory and hashes; external
Python dependencies are not vendored. See `docs/README_v3_ARCHIVE.md` for history.
