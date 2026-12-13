# Native cylindrical verification report — v0.3

Executed 12 December 2026. The active solver uses native `(r,theta,z)` and
physical local-basis velocity/field components. All results below are numerical
component or reference-PIC evidence, not Hall-device validation.

## Environment and tests

Host: Linux x86_64; Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0.
The optional electrostatic backend was executed with JAX 0.12.1 and
jaxlib 0.12.1 on `cpu:0`. The M1 and Metal were not available for measurement.

| Test group | Tests | Status |
|---|---:|---|
| Original fluid/thermal/circuit/rate components | 17 | Pass |
| Original vacuum magnetic-field reference | 4 | Pass |
| Cylindrical mesh/fields/deposition/virtual work | 14 | Pass |
| Native cylindrical motion/reflection/injection | 16 | Pass |
| Coupled driver, inventory, units and guards | 4 | Pass |
| Optional JAX operator/solve/precision/failure/derivative checks | 5 | Pass on CPU |
| Total with optional JAX installed | 60 | Pass |

Without JAX installed, its five tests explicitly skip; the base package does
not require JAX. Test logs identify the exercised environment. Existing v0.1
and archived v0.2 results retain historical version metadata.

## Geometry, field equation and conservative coupling

The mesh uses exact cylindrical cell volumes and radial/azimuthal/axial face
metrics. The volume-weighted norm is used for reported spatial errors. The
integrated sparse Poisson operator is symmetric positive definite with radial
Dirichlet conductors; theta and z are periodic. It supports volume net charge
balanced by radial flux, with no mean-charge subtraction.

Tests establish exact annular volume, positive/symmetric operator structure,
physical density from volume-weighted quiet particles, charge conservation,
periodic wrapping, radial-clamp behavior, scalar-gather adjoint consistency,
and a finite-difference virtual-work identity against the complete solved
field energy. The electric particle force is minus charge times the physical
gradient of the same interpolated potential used by deposition, including
`1/r_particle` in its angular component.

An initial centered-cell-field gather failed the coupled energy check. It was
replaced with the work-consistent potential-gradient force. The initial
failure is recorded here to explain the change; all delivered sample results
use the corrected force. Exact time-discrete energy conservation is not claimed.

## Analytical coaxial capacitor

`configs_cyl/verify_fields.py` uses independent analytical potential, radial E
and stored-energy expressions for conducting concentric cylinders. Inner/outer
radii are 0.02/0.04 m, length 0.03 m, and conductor potentials 100/-25 V. Charge is zero.

| Radial cells | Potential relative L2 error | Radial E relative L2 error | Field-energy relative error |
|---:|---:|---:|---:|
| 8 | 0.467025% | 0.107813% | 0.140418% |
| 16 | 0.116697% | 0.027188% | 0.035192% |
| 32 | 0.029171% | 0.006812% | 0.008804% |

The errors decrease consistently with second-order spatial refinement in this
smooth field problem. Gauss and integrated conductor-flux checks are separate.

## Truly nonaxisymmetric manufactured field

The independently specified potential is
`phi = 10*(r-ri)*(ro-r)/(ro-ri)^2 * cos(theta) * cos(2*pi*z/L)`.
Its source uses the **analytical continuous cylindrical Laplacian**, not the
implemented discrete operator. Thus this is a nontrivial spatial-accuracy test
with nonzero radial, angular and axial physical electric components.

| Mesh (nr,ntheta,nz) | Potential relative L2 error | Physical E-vector relative L2 error |
|---|---:|---:|
| (4,8,4) | 17.2441% | 21.0076% |
| (8,16,8) | 4.0979% | 5.1960% |
| (12,24,12) | 1.8053% | 2.3059% |

Exact formulas, inputs, field energies, residual normalization and environment
are in `sample_results/cylindrical_field_convergence.json`. The coarse grids
demonstrate convergence; their errors are not presented as a production target.

## Native particles and boundary events

The mover stores and advances only native cylindrical state. Independent tests
compare force-free trajectories with analytical physical motion, using Cartesian
oracles only inside the tests. Speed and axial angular momentum are conserved
in free flight and specular radial reflection to arithmetic accuracy.

Tests include multiple bounces, oblique contact, boundary-start directions,
endpoint reflection, an inner-hole crossing with a valid unconstrained endpoint,
theta/z wrapping, local Boris signs/reversibility, and incoming thermal moments.
Injection preserves prescribed physical mass while radius is sampled by area.

An independent 500-particle forward/reversal check traversed 4,120 radial events
and up to 32 bounces per particle. Forward and reversed event counts agreed;
maximum relative velocity reversal error was about 1.56e-14 and maximum relative
speed-squared change about 4.45e-15. Exact conditions and provenance are in
`sample_results/cylindrical_independent_review.json`.

## Executed coupled cylindrical PIC reference

`configs_cyl/cylindrical_3d.json` has 8 radial, 32 angular and 12 axial cells, 3,072
electron macros, a uniform immobile positive background and 240 steps with
`omega_pe*dt=0.04`. Theta spans 2pi; z is periodic. Radial electrical boundaries
are grounded conductors and particles reflect elastically. One quiet macro
per cell has physical weight proportional to cell volume.

| Diagnostic | Recorded result |
|---|---:|
| Maximum sampled charge-deposition relative error | 1.18879e-16 |
| Maximum sampled relative net charge | 2.22690e-17 |
| Maximum sampled relative discrete Gauss residual | 4.74650e-15 |
| Maximum sampled absolute boundary-flux minus volume-charge difference | 1.64921e-29 C |
| Maximum sampled absolute relative total-energy variation | 0.0739471% |
| Maximum conservative particle transit bound | 0.00337392 cells/step |
| Measured wall time for this run | 2.12 s, Linux CPU |

Diagnostic sampling is every two steps plus the final step; transit is checked
every step. Integer-time velocities are used with same-time positions/fields.
Grounded boundary potentials permit the kinetic-plus-field energy diagnostic
without nonzero electrode-voltage work. Future driven electrodes need that work.

## Timestep sensitivity and unresolved coupled convergence

The reproducible timestep script holds final `t*omega_pe=9.6` and records every
step. Its maximum total-energy variations are:

| omega_pe*dt | Steps | Maximum energy variation |
|---:|---:|---:|
| 0.08 | 120 | 0.175704% |
| 0.04 | 240 | 0.0739773% |
| 0.02 | 480 | 0.0230499% |

The independent review additionally measured 0.0174662% at 0.01 with 960 steps.
Energy behavior improves, but **this does not establish convergence of the
coupled fields**. Against that 0.01 run, the final-potential relative
volume-weighted L2 differences were 9.19% for 0.04 and 9.14% for 0.02.
The finer run is a comparison reference, not an established exact solution.

The data do not establish a universal second-order coupled convergence rate.
The cold one-macro-per-cell loading, CIC knot crossings, particle statistics,
shape choice, radial wall support and mesh resolution need further study.
No physical thrust, spoke, wall heat or plasma-frequency accuracy claim follows
from the small energy variation. Current tests support implementation and
subsequent refinement rather than predictive device operation.

## JAX nonaxisymmetric field solve

The optional module hand-codes the integrated cylindrical operator without
assembling its sparse matrix, then uses JAX preconditioned CG. It independently
checks the actual residual. Five tests cover operator equivalence, float64
nonaxisymmetric potential/Gauss/flux, float32/nonzero conductor voltages,
iteration exhaustion, zero RHS, and an implicit source-amplitude derivative.

The standalone comparison uses a 3,072-cell nonaxisymmetric manufactured
source with analytical potential
`phi = f(r) [0.25 + cos(2 theta) cos(2 pi z/L)]`, where
`f(r) = 10 (r-ri) (ro-r)/(ro-ri)^2`, and an independently evaluated continuous
cylindrical Laplacian for the source. This differs from the cos(theta) case in
the spatial-refinement study above. It compares both implementations of the
**same discrete equation**:

| Precision on CPU | Relative potential difference vs SciPy | Checked relative linear residual |
|---|---:|---:|
| JAX float64 | 2.847e-15 | 5.999e-14 |
| JAX float32 | 3.718e-7 | 6.586e-6 |

The computed angular electric field is nonzero, with RMS about 40.398 V/m for
that particular manufactured case. The relative potential error against its
continuous analytical solution is about 2.205% on this coarse mesh for both
backends. Close implementation agreement does not establish equally small
continuum error or Hall-device validation. The spatial-refinement study is
reported separately above. `sample_results/jax_poisson_comparison.json` records exact
mesh, source, software/device/dtype, residuals and measured call times.

The pure potential operation is JIT/AD-compatible and its source-amplitude
derivative was checked. That does not establish differentiability of particle
stencil changes, collisions, walls, geometry, thermal feedback or the complete
Hall model. JAX solving is optional and separate from the NumPy/SciPy PIC driver.
No M1 Metal or other GPU execution was measured.

## Remaining physical limits

The reference requires positive inner radius, so plume cells at the axis need
a new regular treatment. Its current clamped radial shapes give zero radial
potential-gradient force in boundary half cells. Production sheath and wall
energy studies require improved shapes and physical boundaries. The code does
not yet include xenon chemistry, kinetic heavy species in the discharge,
anode/cathode closure, dielectric charging/emission, open plume, or coupled
thermal/magnetic/feed/circuit response. Those are explicit next milestones.
