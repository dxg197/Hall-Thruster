# Standalone winding, supply and thermal demonstration

`coil_power.json` defines a reproducible vacuum-coil example. It starts a current from zero, resolves the initial RL transient, limits terminal input power, and evolves the resulting conductor temperature. Temperature changes resistance; the constrained supply then changes current and the directly calculated magnetic field. This example contains no plasma or iron and uses illustrative geometry and material values.

## Inputs

| Section | Meaning |
|---|---|
| `winding` | Mean circular turn radius and axial position in meters; signed turn count; wire radius; resistivity at its reference temperature; linear temperature coefficient; density and specific heat. The default is 200 turns at r=65 mm, z=35 mm, with 0.25 mm wire radius. |
| `drive` | `power` means nominal voltage with a positive midpoint-input-power ceiling. The example requests 24 V, capped at 24 V, 2.5 A and 30 W. It is not an unlimited constant-power source. The component also supports `voltage` and finite-gain `current` modes. |
| `circuit` | External lumped inductance and whether to include the approximate DC internal-wire contribution. External self inductance uses the documented thin circular-wire formula. The total inductive energy is counted once. |
| `thermal` | Environment temperature, thermal conductance to that environment, emissivity and exposed radiating area. The example uses 293.15 K, 0.4 W/K, 0.3 and 0.02 m², respectively. These are illustrative thermal-boundary inputs. |
| `run` | Duration, initial current/temperature, startup step bound, later maximum step, electrical resolution fraction, output interval, refinement factor and step budget. The default runs 30 s and executes a second run with every time bound halved. |
| `probe` | Physical native position `(r_m, theta_rad, z_m)` where B, A and induced E are recorded. The default is `(0.045 m, 0 rad, 0.020 m)`. |
| `field_map` | Optional final r-z vacuum-field map bounds and sample counts. Theta independence belongs to this circular source, not to the separate 3D plasma solver. |

Circular path length, wire area and material values determine resistance and thermal mass. The field comes from closed-loop Biot–Savart and vector-potential integrals. There is no fitted magnetic multiplier. Coincident mean turn paths, one conductor temperature and the thin-wire inductance approximation do not replace a characterized winding pack, lead layout or magnetic core.

## Time steps and output interpretation

The initial 20 ms uses steps no larger than 25 microseconds. Every subsequent step is also bounded by the differential electrical relaxation time, including the power-regulator slope. This prevents unresolved sign-alternating implicit-midpoint relaxation from being interpreted as a physical oscillation. `convergence_refinement=2` halves the step bounds for the comparison; setting it to 1 skips that additional run.

Voltage and powers are accepted-substep midpoint values. Current, temperature, resistance and B/A are endpoint values. Both endpoint time and midpoint time are saved. The current ceiling constrains endpoints as well as midpoints. The power ceiling applies to positive terminal input; signed regeneration is reported explicitly.

Joule heating can briefly be slightly greater than input power when decreasing current releases magnetic energy. Joule heat is a transfer into the conductor, not an additional loss to be added on top of stored heat and environmental transfer.

## Run and inspect

From the installed project, the direct Python API is:

```python
from hallcyl.power_demo import run_power_demo
metadata = run_power_demo("configs_power/coil_power.json", "outputs/coil_power")
```

With the plotting extra installed:

```bash
python scripts/plot_coil_power.py outputs/coil_power
```

The output directory contains a plain-language `README.md`, complete inputs, source hashes and environment metadata, current/power/thermal/field history, signed energy ledger, optional finer-step history and comparison, and optional final field map. Supplied executed results are in `sample_results/coil_power`.

The recorded 30 s case finishes at about 2.01528 A, 307.636 K, 7.38668 ohm and 4.94601 mT probe-field magnitude. Its current begins at zero and peaks at about 2.07182 A before thermal feedback lowers it. These are illustrative model results, not measured thruster values. Timing was measured on Linux CPU; M1 and GPU performance were not measured.
