# Hall Thruster: native cylindrical hybrid framework

A research framework for a full-circumference annular xenon Hall thruster in native cylindrical
coordinates: radius, angle (fully periodic, nonaxisymmetric) and axial position.

- **Heavy species.** Xenon atoms and Xe⁺ ions are kinetic particles.
- **Electrons.** Electrons are a quasineutral fluid with the full magnetized conductivity tensor,
  including the Hall response and the pressure force.
- **Magnetic field.** Fields come from a finite 200-turn winding pack, a nonlinear core, and the
  plasma and return currents.
- **Couplings.** Thermal, material, feed, power-supply and cathode models are coupled, and their
  energy ledgers are explicit.

It is a **development framework, not a calibrated or converged thruster predictor**. Every
acceptance gate, unfavourable metric and unresolved approximation is kept visible.

This repository contains release v0.7.0 plus a v0.8 development increment, summarized below.
New users: start with the [user guide](docs/USER_GUIDE.md), which covers what the simulator calculates, every GUI setting and how to read the results.
Read [the v7 handoff](docs/FINAL_BOUNDARY_HANDOFF_V7.md) and the [v7 README](docs/README_V7.md)
for the scientific state, and [docs/COMPATIBLE_CURRENT_V8.md](docs/COMPATIBLE_CURRENT_V8.md) for
the new work.

## What v0.8 adds

| Area | Change | Evidence |
|---|---|---|
| Diagnosis | Explains the v7 cell/face electron-work mismatch (22–32%). It is a cancellation between ~10 kW symmetric normal and off-diagonal terms caused by inconsistent compact and averaged gradients under strongly tilted parallel conductivity. The Hall term contributes under 1 W. | `scripts/study_compatible_v8.py` |
| Numerics | New opt-in `compatible_corner` reconstruction. A corner (mimetic) gradient is shared by the anisotropic flux, the force and the local work. The perpendicular flux is compact, and an O(h²) hourglass stability term is added. There is an exact work identity, zero Hall work, and a positive-definite symmetric operator part. | `tests_device/test_compatible_current.py` (8 tests) |
| Device sensitivity | Frozen device current changes 1.13% over the finest grid pair, versus 10.35% (legacy) and 8.32% (boundary). The cell − paired work mismatch is −7.4%, versus −22.0% and −31.6%. | `results/v8_study` |
| Caveats | Less accurate than `boundary_constrained` on magnetized manufactured potentials. The device current still depends on the stability coefficient (−3%/+5% for γ = 0.25/4 at 12×32×32). **Defaults unchanged.** | same |
| Tests | The Linux-bitwise parity test is now portable (1e-12 relative). The study job-count test covers all methods. | 338 tests, 0 skips, Apple M1 |
| Wall sheath | The default floating-wall sheath is now classical (`wall_sheath_current='bohm'`: ion flux = Bohm flux, set after the third sweep). `time_averaged` (θ-pooled, Bohm-normalized wall ion flux average) is optional, and `per_step` reproduces v0.7. Energy still pairs with each step's actual wall ions. Runs now complete and agree under dt refinement to 1.25e-10 s; v0.7 aborted at 2.5e-10 s. | `CHANGELOG_V8.md`, `tests_device/test_sheath_and_review_v8b.py` |
| Magnetic sources | Coil, plasma-current and volume-current fields enter the material magnetostatic solve as exact face averages (Stokes circulations of A), so source fluxes are solenoidal to roundoff. Face-centre samples had errors amplified by μr in iron (26% at μr = 30 in the review repro, now 3e-11). Mesh points inside coil wires use a uniform-current interior, so refined magnetic meshes run. | `results/stokes_sources_v8`, `tests_device/test_stokes_sources.py` |
| θ faces | `legacy` and `boundary_constrained` interpolate native cylindrical components on θ-faces (v0.7 rotation shrank B_r by cos(Δθ/2), 8% at nθ = 8). Operator versions bumped to v2; the device-sensitivity and study numbers above were measured with v1. | same |
| Third bug sweep | Particles gather and deposit in the local cylindrical basis (axisymmetric fields exert no sideways force). CEX conserves expected exchanges for any weight ratio. Ionization caps unaffordable events instead of rejecting them. θ-pooled sheath average plus a classical `bohm` option. Pack inductance uses the cross-section GMD. Strict config/GUI validation and escaping. | `CHANGELOG_V8.md`, `results/sweep3_v8` |
| Thrust | Control-volume momentum-balance thrust, specific impulse and thrust/power for every device run (history, metadata, GUI). Start-up runs are transients; this is a diagnostic, not a validated thrust. | `tests_device/test_thrust_diagnostic.py` |
| Solver speed | Opt-in `--current-preconditioner ilu_reuse`: an explicitly recorded reuse of the ILU factor across closure calls, with a fresh-factor retry on failure. Isolated 24×64×48 solve takes 0.25 s vs 10.1 s (fresh ILU) and 104 s (direct). | `results/v8_ilu_reuse`, `tests_device/test_ilu_reuse.py` |
| Reaction forces | Axial force budget: J×B reaction on the magnetic circuit, electric forces, pressure and drag terms. The summed device reactions, including the injector reaction, reproduce the momentum thrust (0.38% on the standard case). | `tests_device/test_plume_and_forces.py` |
| Plume | Ballistic far-field projection of exhausted ions: beam current, mass utilization, divergence angles and efficiency, far-field current density. No plume field or charge exchange. | `src/hallcyl/plume.py` |
| Magnetics speed | Exact θ-circulant (FFT) Biot–Savart response for the plasma self-field. Same quadrature, 1e-12 agreement; 6×16×12 refresh takes 0.015 s instead of ~35 s. | `tests_device/test_theta_symmetric_field.py` |
| Learned flow moments | A pre-registered, conservative (flux-form) ion-moment predictor on 34 coupled runs. Learned arms reach the particle-noise floor and beat persistence by ≈4.5% MSE. DTRN structure (field-aligned rotations, attention) is not separated from a local CNN. | `docs/FLOW_MOMENT_RESULTS_V8.md` |
| Stabilization closure | An opt-in, admissible learned closure for `compatible_corner` (dissipation ≥ 0, zero Hall work, exact work identity). Pre-registered result: not separated from a tuned constant. A physics-fixed Hall variant gives 4–6%. Research-only. | `docs/STABILIZATION_CLOSURE_RESULTS_V8.md` |
| GUI | Local browser GUI with three tabs: current lab, coupled device runs, and convergence-study browser. | `python -m hallcyl gui --open` |

![v8 evidence](results/v8_study/compatible_v8_evidence.png)

## Quick start

```sh
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[plots]"          # add ".[jax]" for the optional JAX/CNN tests

python -m hallcyl gui --open                  # GUI at http://127.0.0.1:8770
python -m hallcyl device-run --config configs_device/compatible_current_v8.json --output results/my_run
python -m hallcyl device-run --config configs_device/boundary_current_v7.json --output results/my_v7_run
python scripts/verify_release.py --output results/my_verification   # all unit suites
PY=python results/v8_study/run_all.sh                                 # regenerate the v8 study
```

`--current-reconstruction legacy|boundary_constrained|compatible_corner` overrides the scheme for any
device run. Short configs (16 × 1 ns) are integration checks, not steady-state operation.

### GUI

`python -m hallcyl gui` serves a local page bound to 127.0.0.1 only. It has three tabs:

- **Current lab.** Solve the electron-current problem for the frozen device state or any
  manufactured continuum case. Choose the grid and compare reconstructions side by side.
  - Results: anode current, terminal power, paired and cell work, acceptance gates and the
    compatible work audit.
  - Maps (r–z and r–θ ring): potential, current components, local work density and the error
    against the exact solution.
- **Device run.** Launches `device-run` in a subprocess, with reconstruction and electron
  thermal-boundary policies selectable, and follows its progress. When it finishes, it plots any
  history column and the final potential, Te and ion-density maps.
- **Convergence study.** Browses `*_report.json` files from `scripts/study_boundaries_v7.py`,
  plotting any metric against grid for each method, with the full record table.

Rejected solves are shown as errors, never as results. URL shortcuts: `#solve`, `#device`, `#study`, `#job=<id>` (reopen a finished run).

## Layout

| Path | Contents |
|---|---|
| `src/hallcyl/` | Active cylindrical framework (`open_transport.py` current operators, `compatible_current.py` v8 scheme, `device.py` coupled driver, `gui/`) |
| `src/hallthruster/` | Small legacy entry point retained by `pyproject.toml` |
| `tests/`, `tests_cyl/`, `tests_device/`, `extras/` | Unit suites (`scripts/verify_release.py` runs all four) |
| `scripts/` | Study, audit and plotting drivers (v5–v8) |
| `configs*/`, `data/`, `examples/` | Configurations, xenon/material data, and the device-data template |
| `docs/` | Handoffs, specifications, validation reports and reviews (Markdown) |
| `sample_results/` | Inputs the tests and studies need (v5 frozen-state magnetic cache, v6 CNN weights for the rejection test) plus v7 summary evidence |
| `results/` | v0.8 evidence: `v8_study` (final), `v8_study_pass1_terminal_zero` (exploratory pass with the `zero` terminal rule), `v8_coupled`, and M1 verification logs before and after the change |

## Not included

The original v7 archive's large historical artefacts are not in this repository: the per-case `.npz` field
arrays, v5/v6 run directories, older handoff `.docx`/`.pdf` copies and the archived v0.2 Cartesian
reference. All of them can be regenerated or are superseded. Absolute machine paths in generated
evidence files were normalized to repository-relative paths.

## Scope and limitations

The following remain unclaimed: hardware validation, mesh-converged current and local heating, steady
operation, efficiency and lifetime. The same goes for M1/GPU acceleration; all timings are CPU,
and JAX is optional. The anode sheath, cathode attachment closure, induction and back-EMF in the
hybrid driver, and full anisotropic heat flux remain the priority list in the v7 handoff. See
`THIRD_PARTY_NOTICES.md` for the xenon cross-section data licence.
