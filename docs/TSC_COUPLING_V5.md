# Smooth particle shapes for the cylindrical electrostatic reference

## Result and scope

Version 5 adds a quadratic **TSC**, or triangular-shaped cloud, particle shape to the existing native cylindrical electrostatic reference. The particle still has one position, velocity, and physical weight. Its numerical influence on neighboring mesh cells changes smoothly as it moves. Deposition and force gathering use the same shape, so the particle force is the derivative of the represented electrostatic field energy.

This change addresses a measured problem in the inherited CIC reference: its potential is continuous but its force jumps at interpolation knots, where all 3,072 quiet-start particles initially sit in the radial coordinate. The TSC potential is continuously differentiable, and its force is continuous at those knots. The full cylindrical finite-volume Poisson equation, the `(r, theta, z)` positions, physical `(v_r, v_theta, v_z)` velocities, physical particle weights, and exact native drift are retained.

The fixed-grid TSC refinement is successful. At the common final time `t * omega_pe = 9.6`, reducing `dt * omega_pe` from 0.01 to 0.005 changes final potential by **0.00219951%** and the diagnostic electric field by **0.00216615%**. Successive absolute differences decrease by approximately four, which is measured second-order timestep behavior for this case. The archived CIC runs still show their previously reported gap. Neither result establishes spatial convergence, adequate particle statistics, or experimental Hall-thruster validation.

## Interface and compatibility

New `CylPICConfig()` instances select `particle_shape='tsc'`. Select `particle_shape='cic'` to reproduce the earlier interpolation model. JSON passed through `load_config` that predates the shape option, and therefore has no `particle_shape` key, explicitly retains **CIC**. Written configurations and metadata always record the selected shape.

The low-level functions in `coupling.py` accept the keyword `particle_shape`, including `deposit_charge`, `gather_scalar`, `gather_vector`, `gather_potential_gradient`, and `gather_electric_from_potential`. Their existing call signatures continue to select CIC unless the keyword is supplied. The driver supplies it explicitly at every deposition and particle-force gathering operation.

```python
from hallcyl import CylPICConfig, run_pic

config = CylPICConfig(
    particle_shape='tsc',
    dt_omega_pe=0.01,
    steps=960,
    output_every=1,
)
result = run_pic(config)
```

`configs/cylindrical_tsc_reference.json` supplies this explicit full-run configuration. The reference still uses mobile electrons, an immobile positive background, reflecting radial particle walls, grounded radial electrostatic boundaries, and periodic axial and angular coordinates. It remains separate from the new open xenon/electron-fluid device branch and the electromagnetic Maxwell reference. No GPU implementation or M1 timing is inferred from this CPU NumPy/SciPy study.

## Numerical construction

In each mesh coordinate, let `x` be the continuous index measured from the first cell center, `j = floor(x + 1/2)` the nearest center index, and `d = x - j`, with `-1/2 <= d < 1/2`. The three one-dimensional weights are

\[
w_{-1}=\tfrac12(\tfrac12-d)^2,\qquad
w_0=\tfrac34-d^2,\qquad
w_{+1}=\tfrac12(\tfrac12+d)^2.
\]

Their derivatives with respect to `x` are

\[
w'_{-1}=d-\tfrac12,\qquad w'_0=-2d,\qquad w'_{+1}=d+\tfrac12.
\]

The three-dimensional weight is the tensor product of these shapes, so each particle contributes to up to 27 entries. The weights sum to one and their derivatives sum to zero. Shape values and their first derivatives agree when the selected nearest center changes. Theta and axial stencil indices wrap periodically. A radial index outside the finite mesh is clamped to the closest boundary cell; **both its weight and its derivative** are accumulated there. No charge is discarded or renormalized at the wall.

Charge deposition divides the weighted physical charge by each receiving cell's exact cylindrical volume. Force gathering differentiates the actual scalar shape:

\[
\mathbf E_p=-\left(\frac{\partial\phi_p}{\partial r},\,
\frac1{r_p}\frac{\partial\phi_p}{\partial\theta},\,
\frac{\partial\phi_p}{\partial z}\right).
\]

The angular metric uses the particle's physical radius. This is the derivative of the deposited-potential interpolant, not interpolation of a centered diagnostic electric field. For the symmetric Poisson operator with grounded boundaries and a fixed background, it gives the work relation

\[
\frac{dU_E}{ds}=-\sum_p q_p\,\mathbf E_p\cdot\frac{d\mathbf x_p}{ds}.
\]

The tests evaluate this relation by independently perturbing particles and resolving the full Poisson problem, including particles close to radial walls and on interpolation knots. Prescribed nonzero electrode potentials would additionally require their electrode work in a total-energy audit.

## Boundary loading is explicit

The quiet start keeps one macroparticle at each cell center and its original weight `n0 * cell_volume`. All particles and physical weights are therefore identical between the shape comparisons. Because radial volumes depend on radius, spreading and clamping those weights with TSC slightly changes the initial density in the first and last radial cell layers. Interior cells still deposit the exact uniform density for an unperturbed quiet start, and the global physical inventory is unchanged.

The implementation does not adjust weights, subtract a different charge background, or hide this boundary effect. The initial fields therefore differ between the selected CIC and TSC spatial models. Each timestep-refinement sequence uses its own identical initial state and fields at every timestep. The TSC sequence demonstrates temporal convergence of the selected smoother model; it does not establish that the CIC and TSC finite-grid trajectories should coincide. The radial clamped shape remains a numerical reference boundary model and is unsuitable as a resolved dielectric sheath without further development.

## Measured evidence

![Executed fixed-grid timestep studies for CIC and TSC](../sample_results/v5_numerics/tsc_convergence.png)

The old CIC gap was reproduced before changing the coupling. Even at `dt * omega_pe = 0.005`, the 0.01-to-0.005 comparison differed by **9.34386% in potential** and **15.4367% in diagnostic field**. Absolute and initial-state-normalized norms establish that a nearly zero final denominator does not explain this result. The original reports and full new CIC arrays remain in `sample_results/v5_numerics`.

A separate operator check holds the **same initial CIC potential, particle positions, and physical weights fixed**, changes only the gathering shape, and probes both sides of each initial radial knot:

| Radial probe distance | CIC force difference, weighted RMS | TSC force difference, weighted RMS |
| --- | ---: | ---: |
| `1e-8 * dr` | 0.402330606 V/m | 7.56636579e-9 V/m |
| `5e-9 * dr` | 0.402330606 V/m | 3.78318289e-9 V/m |

The CIC difference stays finite as the probe shrinks. The TSC difference halves, as expected for a continuous, locally varying force. This directly verifies that the implemented shape change removes the observed force discontinuity.

The complete TSC fixed-grid study uses the same 3,072 particles and `(8, 32, 12)` mesh, evaluates every integration step, and stops at `t * omega_pe = 9.6`:

| dt × omega_pe | Steps | Maximum relative energy variation | Final potential RMS, V | Final field RMS, V/m |
| --- | ---: | ---: | ---: | ---: |
| 0.02 | 480 | 6.26481779e-5 | 0.000886824041 | 0.353389933 |
| 0.01 | 960 | 1.56630564e-5 | 0.000886748094 | 0.353361996 |
| 0.005 | 1,920 | 3.91576453e-6 | 0.000886729107 | 0.353355012 |

| Comparison | Absolute potential RMS difference, V | Absolute field RMS difference, V/m |
| --- | ---: | ---: |
| 0.02 versus 0.01 | 7.80142616e-8 | 3.06164923e-5 |
| 0.01 versus 0.005 | 1.95037122e-8 | 7.65418852e-6 |
| Ratio of successive differences | 3.99996989 | 3.99996580 |

The finest run has a maximum discrete Gauss residual of `4.52e-15` relative to the solver's defined norm and no radial wall hits. The energy variation at that step is about **0.000391576%**. These are numerical checks, not an error bar on a physical thruster prediction.

The relevant artifacts are:

- `sample_results/v5_numerics/tsc_refinement.json`: actual run configurations, source hashes, environment, norms, and comparisons.
- `sample_results/v5_numerics/tsc_refinement_arrays.npz`: initial and final fields/particles and complete sampled histories.
- `sample_results/v5_numerics/tsc_coupling_verification.json`: same-potential continuity probes, observed refinement ratios, and the recorded default-selection-only source update after the study.
- `sample_results/v5_numerics/review_tsc_refinement.py`: reproducible study entry point.
- `sample_results/v5_numerics/tsc_convergence.png` and `.pdf`: plots of the executed refinement and energy data; their source script reads the saved JSON without generating new simulation results.
- `tests_cyl/test_tsc.py`: six focused verification tests.

Run the focused checks and reproduce the bounded study from the project directory:

```bash
PYTHONPATH=src python -m unittest discover -s tests_cyl -p test_tsc.py -v
PYTHONPATH=src python sample_results/v5_numerics/review_tsc_refinement.py
```

Six TSC tests, the 14 inherited geometry/Poisson/CIC-coupling tests, and four driver tests passed after this addition. The driver tests exercise the new default and retain an explicitly CIC uniform-loading check. The study did not need another finer step to establish its approximately fourfold difference ratios. Spatial refinement, increased particle counts, alternate boundary shapes, warm and magnetized kinetic cases, and a physical discharge comparison remain separate required studies.
