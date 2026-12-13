# Executed verification report

Date: 12 December 2026. Code fidelity: `reduced_prescribed_field_1d` and separate
thermal/RL and vacuum-field components. This document reports numerical checks,
not validation of a physical Hall thruster.

## Environment and commands

Executed with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on
Linux-6.18.64-x86_64-with-glibc2.41. This is not an M1 performance measurement.
The package requires Python >=3.10 and retains a CPU reference implementation.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python -m unittest discover -s extras -v
PYTHONPATH=src python scripts/run_demo_suite.py --output sample_results/demo_suite
python extras/vacuum_coils.py --output sample_results/vacuum_map --plot
```

## Test outcome

**21 tests passed: 17 main solver/component tests and 4 standalone vacuum-coil tests.**

The main tests cover closed ionization atom conservation and positivity;
ionization momentum transfer; finite-volume boundary conservation; invalid-CFL
rejection; independently analytic electric acceleration and work; modulated
mass-flow accounting; fixed mass flow under changed neutral temperature;
prescribed-voltage normalization on several meshes; the unmagnetized mobility
limit; analytic adiabatic heating and RL current; current-source voltage
adjustment; the declared saturation/temperature proxy; configuration guards;
reaction-table axis and extrapolation rejection; and explicit failure of
unimplemented predictive solvers.

The vacuum-field tests compare the on-axis field with its closed form, check
reflection/current symmetry and superposition, check reduction of the discrete
divergence error under mesh refinement, and reject singular/invalid coordinates.

## Four recorded plasma demonstrations

All four cases use 32 axial cells, 300 V prescribed potential drop, 400 microseconds
of simulated time and an illustrative electron-temperature/rate model. The
baseline anode-plus-seed total inflow is 5 mg/s. Input data are preserved in each
case's metadata.

| Case | Variation | Steps | Maximum relative mass residual |
|---|---|---:|---:|
| Baseline | Unperturbed development inputs | 15,941 | 4.32e-15 |
| Flow step | 20% inlet increase at 200 microseconds | 16,756 | 5.83e-15 |
| Hot wall | Initial lumped wall temperature 700 K instead of 500 K | 14,951 | 8.46e-15 |
| Half-B control | Reference B amplitude reduced by half | 15,941 | 4.32e-15 |

The mass residual is the current neutral-plus-ion inventory minus initial
inventory and cumulative net boundary inflow, normalized by initial inventory
plus cumulative inflow. Source conversion preserves xenon nuclei. Output
sampling and flux integration use the simulation's accepted steps.

The discrete voltage integral is 300.0 V in all four cases. The half-B control
changes the final mean mobility diagnostic by a factor of approximately 1.4204,
while its ion-density profile is identical to the baseline. This is deliberate
evidence of a V0 limitation: B has no feedback into the prescribed E/Te plasma
model. It is not evidence that a real Hall thruster is insensitive to B.

The suite completed in approximately 16.4 seconds on the recorded execution host,
including plotting and the thermal demonstrations. This timing is incidental,
not a reproducible M1 runtime promise or a scaling benchmark.

## Thermal and circuit demonstrations

Both runs begin at coil temperature 350 K and current 2 A, use the same initial
wall temperature and prescribed wall heating, and integrate for 300 seconds.
The voltage-drive case begins with voltage chosen to give the same resistive
operating point. Material parameters and B response are illustrative.

| Quantity after 300 seconds | Fixed voltage | Fixed current |
|---|---:|---:|
| Coil temperature | 381.952 K | 387.132 K |
| Coil current | 1.81383 A | 2.00000 A |
| Magnetic amplitude proxy | 17.4132 mT | 19.0819 mT |
| Maximum combined energy residual | 3.94e-8 J | 5.82e-11 J |

The combined ledger includes wall and coil internal-energy change, constant-L
magnetic stored-energy change, external wall heating, coil-source work,
radiation and sink conduction. Internal wall-to-coil transfer cancels in the
assembly total. Joule heat is an internal electrical-to-thermal transfer and is
not counted a second time in total supplied energy.

The B amplitude proxy is not derived from the constant-L stored energy. These
are separate reduced components; there is no energy-consistent nonlinear
magnetostatic or magnetic-hysteresis solve in V0.

## Independent review and interpretation

Independent source review checked thermal energy signs, the RL supply-work
balance, injection mass conservation, rate-table units/energy axis, field
normalization and explicit unsupported-solver behavior. Review identified and
resolved a reaction-energy metadata mismatch and degenerate-field guards.

Additional independent component checks preserved uniform open flow exactly
when acceleration and chemistry were disabled and matched an isolated constant
heat input analytically. The quickstart notebook's seven code cells executed
successfully and contain three rendered figures.

The ion kinetic-energy ledger records inferred numerical losses. A near-zero
residual in that ledger alone is an accounting identity, not independent
physical-energy validation. The analytic acceleration test, conservation tests,
thermal analytic limits and future convergence/benchmark studies are needed
to judge discretization and model accuracy.

No device efficiency, validated thrust, erosion lifetime, magnetic shielding,
self-excited breathing instability, or spoke result is claimed. The next
scientific gate is a self-consistent axial electron-current/potential/energy
solve with manufactured solutions and a matched LANDMARK comparison.
