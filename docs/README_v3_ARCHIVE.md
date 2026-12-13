# Native cylindrical Hall-thruster framework — v0.3

**The active geometry is (r, theta, z), resolving the full circumference.**
Particle velocities are physical `(v_r, v_theta, v_z)` in m/s; the angular
position evolves with `theta_dot = v_theta / r`. Axisymmetry is not imposed.

This release replaces the previous Cartesian architecture with a hand-coded,
nonaxisymmetric cylindrical electrostatic PIC reference. NumPy implements the
particle/grid operations and SciPy solves the sparse field equation. An optional
JAX field-solver path uses the same finite-volume operator; see the explicit
execution status in the verification report before making acceleration claims.

## What is implemented

- Native annular mesh with exact cylindrical volumes and face metrics.
- Full 3D finite-volume Poisson equation with radial conducting boundaries and
  periodic full 2pi theta/periodic z reference boundaries.
- Conservative weighted charge deposition and particle forces from the gradient
  of the same CIC potential, including the physical `1/r` angular derivative.
- Local Lorentz kicks and exact native cylindrical free drift, rotating-basis
  velocity updates, first wall events and conservative specular reflection.
- Native cylindrical neutral injection with correct area, angular and incoming
  thermal-flux distributions and preserved injected mass.
- A coupled 3D electron-PIC reference, complete output metadata, independent
  analytical field tests, particle invariants and energy/timestep diagnostics.
- The earlier 1D fluid/thermal/circuit components, retained independently.

This is a **framework and numerical reference**, not a validated xenon Hall
discharge. The PIC reference has electrons plus a declared uniform immobile
positive background. Its radial conductors and reflecting particles are not
ceramic/sheath models, and periodic z is not an anode/cathode/open plume.

## Start here

1. `docs/CYLINDRICAL_HANDOFF.md`: governing coordinate decision and development plan.
2. `CLAUDE_CODE_ASSIGNMENT.md`: concrete implementation tasks and acceptance gates.
3. `docs/CYLINDRICAL_VERIFICATION_REPORT.md`: actual results and remaining limits.
4. `docs/CYLINDRICAL_BACKEND_STRATEGY.md`: backend contracts and pinned WarpX review.
5. `docs/CYLINDRICAL_PARTICLE_METHOD.md`: native mover, injection and event details.
6. `configs_cyl/README.md`: inputs, outputs and coordinate conventions.
7. `docs/JAX_ELECTROSTATICS_PLAN.md`: tested JAX field backend and M1/GPU acceptance plan.

The Cartesian v0.2 code and its old instructions are archived under
`reference_v2_cartesian`; they are not installed or selected by the active
`hallcyl` entry point. The older general Hall-physics specification remains
useful background, but the new coordinate/backend decisions take precedence.

## Run on CPU

From the extracted project root, with Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python -m unittest discover -s tests_cyl -v
python -m hallcyl run --config configs_cyl/cylindrical_3d.json --output outputs/cylindrical
python scripts/plot_cylindrical.py outputs/cylindrical
python configs_cyl/verify_fields.py
python configs_cyl/verify_timestep.py
```

Use `configs_cyl/quick_cylindrical.json` for a short smoke run. If dependencies
are already installed, prefix commands with `PYTHONPATH=src` instead of using an
editable install. The base requires NumPy/SciPy; plots also require Matplotlib.

The sample has 8 radial, 32 angular and 12 axial cells (3,072 computational
electrons). It is a cold quiet-start verification problem, not a resolved
physical thruster mesh. Particle weights vary with radial cell volume.

## Optional JAX electrostatic path

Install the optional extra in an appropriate CPU JAX environment:

```bash
python -m pip install -e '.[jax,plots]'
python scripts/compare_jax_poisson.py
```

Use the standalone comparison to verify the exact JAX version, device, dtype
and residuals before using it elsewhere. CPU float64 is the initial reference.
Apple Metal needs a separately tested compatible JAX/plugin stack and float32;
no measured M1/Metal speedup is claimed. JAX field solving does not make the
NumPy particle mover, collisions or wall events GPU-accelerated or differentiable.

## Verification interpretation

The cylindrical reference preserves deposited charge at roundoff and solves
the discrete field equation accurately. Analytical coaxial and
theta-dependent manufactured solutions show spatial field convergence.
Virtual-work tests tie the particle force to solved field energy.

The supplied coupled run has about 0.074% sampled energy variation. At fixed
end time, reducing `omega_pe*dt` from 0.08 to 0.04 to 0.02 reduces maximum
every-step energy variation from 0.1757% to 0.07398% to 0.02305%.
These results do not establish complete particle/field convergence: an
independent finer-step comparison still found about 9% relative final-potential
differences. The one-macro-per-cell cold loading and nonsmooth interpolation
require further particle, shape, space and time studies before prediction.

Radial interpolation clamps in the boundary half cells. A physical sheath and
wall-power model needs improved wall-compatible shapes and independently
verified boundaries. Detailed limits and exact inputs are in the report.

## Existing reduced components

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s extras -v
python -m hallthruster run --config configs/demo.json --output outputs/flow
python -m hallthruster thermal --config configs/demo.json --duration 300 --output outputs/thermal
```

These remain prescribed-field 1D fluid/component demonstrations. They are not
coupled to the new PIC reference. Historical outputs retain their original
version metadata. All runtime source/imports, input examples, tests, numerical
artifacts and handoffs are included; the archive manifest records file hashes.
