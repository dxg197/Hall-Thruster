# Boundary energy and uniform cylindrical wear restart

This addition closes two specific development gaps: it checks the electron/sheath/material energy exchange using a shared helper, and it executes a conservative geometry update when each channel wall has accumulated **uniform** recession. It does not resolve a spatially varying worn boundary or establish a thruster lifetime.

The source modules are `src/hallcyl/boundary_energy.py` and `src/hallcyl/geometry_restart.py`. The verification file is `tests_device/test_boundary_geometry_restart.py`.

## Floating-wall exchange

A classical floating wall receives ions, primary electrons and emitted secondary electrons. With secondary yield `gamma`, zero net wall current requires the primary electron current to equal the ion current divided by `1-gamma`. A Maxwellian retarding sheath then determines the potential drop from the ratio of electron saturation current to this primary current.

The helper `floating_wall_coefficients(...)` computes the outgoing electron-energy coefficients used by the implicit fluid energy solve. Calling its `.evaluate(accepted_temperature_eV, dt_s)` method gives the exactly paired material terms.

For positive ion current into the wall, the electron energy removed at the plasma edge is

\[
\Delta U_e=I_i\Delta t\left[\Delta V+
\frac{2T_e}{1-\gamma}-\frac{2\gamma T_{\rm sec}}{1-\gamma}\right].
\]

Temperatures in this expression are in electronvolts, so multiplying by current and time gives joules. The same quantity is the sum of ion sheath acceleration, primary-electron thermal energy delivered to the wall, and the negative of secondary-electron energy emitted from it. The ion's kinetic energy already represented by its trajectory and its recombination energy are separate material inputs.

This paired accounting prevents a common mistake: adding ion sheath acceleration to the wall without removing its source energy from the plasma. It also prevents counting that acceleration a second time when it was already resolved in the particle push.

```python
closure = floating_wall_coefficients(
    ion_current_A, electron_density_m3, old_temperature_eV, area_m2,
    secondary_yield=0.2, secondary_temperature_eV=2.0,
)
# Place closure.coefficient_W_eV and closure.constant_W on radial faces.
# Advance the electron energy equation, then evaluate at its accepted Te:
exchange = closure.evaluate(new_temperature_eV, dt_s)

surface_step = surface.apply_impacts(
    state, theta_cell, z_cell, physical_count, ion_energy_eV, impact_angle_rad,
    unresolved_sheath_work_J=exchange.ion_sheath_work_J,
    electron_heat_in_J=exchange.incident_electron_material_energy_J,
    emitted_electron_energy_J=exchange.emitted_electron_energy_J,
)
```

The helper freezes the logarithmic current ratio at the old or predicted temperature while the energy equation solves for the new temperature. This is a partitioning approximation. A tighter coupling should iterate the closure. Zero ion-current bins are explicitly marked inactive and contribute zero exchange; they are not evidence of a physical infinite sheath. Sparse impact counts can violate the classical saturation condition because of sampling noise. That failure calls for particle/time-averaging convergence or a dynamically charged/resolved boundary. Yield at or above unity is rejected because a space-charge-limited or inverse-sheath model is then required.

The test connects the actual `advance_electron_energy` operator and `SurfaceModel.apply_impacts`. It verifies that the radial electron-energy sink equals the additional material input, including nonzero secondary emission and unresolved ion acceleration.

## What the geometry restart changes

`uniform_annulus_restart(...)` accepts the current cylindrical plasma mesh, physical particles, electron cell energy, two surface models/states, and two thermal wall models. Each wall must have the same recession in every theta/z cell. The inner wall moves inward; the outer wall moves outward. The solid backing surfaces remain fixed, so the remaining liner becomes thinner.

The plasma fields and temperatures may remain fully nonaxisymmetric. Uniformity is required only for the geometry update. Theta and axial cells are never averaged together.

The update performs these operations:

1. Validate that particle, plasma-boundary and solid geometry agree. Reject nonuniform maps, consumed walls, inconsistent material density and excessive motion.
2. Build a new native cylindrical mesh with the changed inner and outer radii.
3. Preserve every particle's physical position, velocity, statistical weight and charge state.
4. Transfer integrated electron internal energy using exact cylindrical cell-overlap volumes. No energy or particles are inserted into the newly exposed volume.
5. Remap each remaining solid's enthalpy and tiny pending energy. Export the sensible enthalpy and mass of the removed material.
6. Rebuild surface area, remaining thickness and capacitance. Preserve cumulative sputtered mass, redeposited mass, fluence and charge. Reset local recession relative to the new surface radius.
7. Invalidate the old field state. The companion rebuilding function reconstructs magnetic fields, electrical operators, potential and electric field on the new mesh.

The radial overlap is proportional to the integral of `r dr`, not radial width alone. For overlap limits `a` and `b`, its volume contribution is proportional to `(b*b-a*a)/2`. This conserves the cell inventory in cylindrical coordinates.

The first-order overlap remap stores a cell average when one new cell contains both old plasma and freshly exposed empty space. It does not resolve that interface inside the cell. Solid enthalpy is also piecewise constant within each old cell, so sharp thermal gradients require radial refinement. The heat-capacity table is integrated and inverted consistently; it is not replaced by a fixed heat capacity during remapping.

## API and restart sequence

```python
restart = uniform_annulus_restart(
    old_mesh, particles, electron_energy_J_cells,
    surface_models, surface_states, wall_thermal_models,
)

fields = rebuild_hybrid_after_uniform_restart(
    restart,
    magnetic_field_builder,       # callable(new_mesh, heavy_moments) -> B
    collision_frequency_model,    # positive scalar/array or callable(mesh, moments, Te)
    anode_voltage_V,
    cathode_V=0.0,
)

mesh = restart.mesh
particles = restart.particles
electron_energy_J_cells = restart.electron_energy_J_cells
surface_models = restart.surface_models
surface_states = restart.surface_states
wall_thermal_models = restart.wall_thermal_models
current_solver = fields.current_solver
current_result = fields.current_result
```

The magnetic callback receives the changed mesh. It must evaluate winding fields and, where applicable, rebuild the plasma-current and exterior magnetic-material solves for that geometry. Copying the old field arrays by index is not a valid callback.

Before this checkpoint operation, finish pending particle/field exchanges and apply externally accumulated surface heat to the old solid. After it, retain the exported removed-material enthalpy in the global outflow ledger. If dielectric charge is nonzero, changing the capacitance changes stored electrical energy; `dielectric_geometry_work_required_J` records that mechanical/electromagnetic work requirement. It cannot be silently discarded.

This is a plasma/material state-transfer component. A full application restart must additionally preserve supply, coil, plenum, cathode, random-generator, time and diagnostic-accumulator states. Those are not reconstructed by this utility. A quasistatic field rebuild does not conserve a full electromagnetic field-energy state and does not resolve induction during wall motion.

## Executed example

Run from the project root:

```bash
PYTHONPATH=src python -c 'from hallcyl.geometry_restart import run_uniform_restart_demo; run_uniform_restart_demo("outputs/uniform_wear_restart_v5")'
```

The shipped example uses an imposed 0.2 mm inner-wall recession and 0.4 mm outer-wall recession. These values make the remap measurable; they are **not** accelerated time-evolved wear. The full-angle grid contains nonaxisymmetric plasma density, electron temperature and solid temperature.

Recorded output in `sample_results/uniform_wear_restart_v5/`:

| Quantity | Executed result |
|---|---:|
| Inner radius | 30.0 mm to 29.8 mm |
| Outer radius | 50.0 mm to 50.4 mm |
| Added, initially unpopulated volume | `4.912194273152971e-6 m3` |
| Electron energy before/after | `1.884499846866982e-5 J` |
| Particle atom and kinetic-energy residuals | zero |
| Electron remap residual | zero at reported precision |
| Removed inner/outer solid mass | `0.0023671272 / 0.0079484807 kg` |
| Exported inner/outer sensible enthalpy | `700.66966 / 2098.39892 J` |
| Thermal remap residuals | zero at reported precision |
| Rebuilt current relative residual | about `7.7e-14` |
| Recomputed RMS magnetic field | about `1.5056 mT` to `1.5119 mT` |

The example evaluates two current-driven circular windings in vacuum at the changed grid positions and resolves the electron potential again. It deliberately identifies its omitted core and plasma self-field; the device's complete magnetic callback can provide those. The output contains an NPZ with before/after fields and a JSON ledger with input parameters and source hash.

## Limits retained

- Theta/z-dependent wall shape requires a body-fitted, cut-cell or equivalent conservative solver; the utility rejects it instead of replacing it by an average radius.
- Sputtered products are not transported. Exported solid mass and sensible enthalpy are accounting outputs, not newly created simulation particles.
- Redeposition beyond the current material boundary requires coating-growth geometry.
- No moving-boundary dynamics, geometry-induced electromagnetic induction or full electromagnetic remap is modeled.
- Surface data, material properties and operating conditions require characterization before a physical wear or lifetime prediction.

The underlying sheath and surface model provenance is documented in `THERMAL_HARDWARE_WEAR_V5.md`. These new tests verify numerical conservation and coupling identities; they do not constitute experimental validation.
