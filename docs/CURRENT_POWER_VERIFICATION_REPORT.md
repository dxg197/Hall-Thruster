# Current and power verification report

Version 0.4 — executed 12 December 2026

## Scope and environment

The release contains an executed native cylindrical electromagnetic particle/coil
reference and a separate executed free-space winding power/thermal component.
Neither is a validated Hall discharge. Execution used Linux CPU, Python
3.12.16, NumPy 2.3.5 and SciPy
1.17.0. Optional JAX electrostatic tests ran on CPU; this
does not make the new Maxwell/particle solver JAX-based. M1, Metal and GPU
performance were not measured. Physical Maxwell constants are retained.

## Test suites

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

## Selected coupled electromagnetic sample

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

## Failed study, diagnosis and limited temporal refinement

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

## Separate 30-second winding power and thermal example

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

## What the results allow next

The current/field/induction/circuit architecture is concretely demonstrated in
its declared reference. Numerical convergence work remains an ongoing gate.
The next connected physical milestone is evolving xenon neutrals and ions,
appropriate electron current/energy physics, and physical injection, electrodes,
ceramic walls, cathode and exhaust boundaries. Follow the ordered approximation
roadmap before adding core-material, spatial-thermal or lifetime predictions.
