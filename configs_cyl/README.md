# Native cylindrical reference inputs and outputs

The active module is `hallcyl`. SI units are used except theta in radians and
electron temperature in electronvolts. This is a full 3D r-theta-z numerical
reference with radial conductors/specular reflection and periodic theta/z.

## Configuration

| Key | Default | Meaning |
|---|---:|---|
| nr, ntheta, nz | 8,32,12 | Number of radial, full-circumference angular and axial cells |
| r_inner_m, r_outer_m | .04,.05 | Positive inner and larger outer radius |
| length_m | .03 | Axial periodic length |
| number_density_m3 | 1e12 | Electron density and fixed positive background inventory |
| temperature_eV | 0 | Cold verification default; warm cases require initial Debye spacing |
| theta_displacement_rad | .015 | Initial angular displacement amplitude |
| axial_displacement_fraction | .001 | Axial displacement amplitude divided by length |
| azimuthal_mode, axial_mode | 2,1 | Initial coupled angular/axial harmonic; strictly below Nyquist |
| dt_omega_pe | .04 | Timestep times electron plasma angular frequency |
| steps, output_every | 240,2 | Integrator steps and diagnostic sampling interval |
| magnetic_model | none | none, uniform_axial, or radial_inverse_r |
| magnetic_reference_T | 0 | Bz for uniform_axial or Br at mean channel radius for radial_inverse_r |
| max_particle_cell_crossing | .4 | Conservative per-step transit bound; violation raises an error |
| random_seed | 197 | Seed for optional initial thermal velocities |
| positive_background | uniform_immobile | Explicit supported fixed background declaration |

One macro starts at each cell center, with physical weight `n0*cell_volume`.
The coordinates are perturbed by products of radial sine, angular sine/cosine
and axial sine/cosine factors. The exact functions are in `initial_particles`.
This cold quiet start is not a production particle-count recommendation.

The gyrofrequency timestep and initial warm Debye-spacing guards reject
unresolved settings. Cold defaults deliberately test a cold analytical limit;
they do not imply a physical zero-Debye-length discharge can be resolved.
The reference has no automatic mass/permittivity scaling or hidden neutralizer.

## Fields and charge

Charge deposition divides physical charge by exact annular-sector volume.
The radial support clamps to boundary cell centers; theta and z wrap. Scalar
gather is the volume-weighted deposition adjoint. The electric field is the
negative physical gradient of this interpolated potential, including the 1/r
angular metric; the electric particle force is charge times that field.
The centered cell E array is for field diagnostics and visualization.

Radial Dirichlet boundaries allow nonzero volume charge, balanced by the
computed radial electric flux. The driver starts with equal total positive
and negative inventory. It does not remove mean charge from the Poisson RHS.

## Outputs

`history.csv` contains time/step, kinetic/field/total energy, energy variation,
deposited and net charge diagnostics, local/global Gauss residuals, angular and
axial momentum, angular/axial charge-mode amplitude, native field RMS values,
wall-event counts and maximum particle transit.

`result.npz` contains final native positions, physical local-basis velocities,
physical particle weights, charge density, potential, centered physical E and
the complete recorded history. It is a diagnostic artifact, not a restart.

`metadata.json` identifies coordinates, component units, method, physical and
numerical parameters, actual software/host, boundary types and limitations.
Energy/charge/Gauss extrema refer to recorded samples; transit is checked every
step. The diagnostic time equals the particle/field time because this driver
stores integer-time velocities after the second half kick.

## Native neutral injection example

```python
from hallcyl.particles import sample_neutral_injection

batch = sample_neutral_injection(
    2500, 5e-6, 1e-6, 400,
    ri=0.04, ro=0.05, amplitude=0.65, mode=3, phase_rad=0.4, seed=23,
)
position = batch.position_rtheta_z
velocity = batch.velocity_rtheta_z_m_s
weights = batch.weights_atoms
```

This creates one batch on z=0. Positions remain native cylindrical; velocities
are in m/s. It samples uniform physical annular area with the declared angular
modulation and incoming thermal-flux velocities. Total mass is exactly the
prescribed mass flow times interval up to arithmetic rounding. Birth-time
scheduling, neutral evolution, wall reemission and chemistry are future coupling.

## Reproduce independent studies

```bash
python configs_cyl/verify_fields.py
python configs_cyl/verify_timestep.py
```

The first writes exact coaxial and 3D manufactured-solution comparisons. The
second holds end time fixed while changing timestep; its diagnostics record
every step. See the verification report for the separate field-sensitivity
finding and the limits of using energy error alone.
