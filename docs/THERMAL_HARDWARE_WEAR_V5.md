# Spatial heat, hardware dynamics, dielectric charging and surface wear

Version 0.5 component implementation — 12 December 2026

## Scope and executed status

The modules `thermal_mesh.py`, `hardware.py` and `surfaces.py` provide executable
models for roadmap items 7–9 and a dielectric/sheath helper for item 4. They use
native cylindrical geometry, physical SI units, explicit source/transfer ledgers,
and rejection of unsupported material or operating regimes. They are additional
components for the full-angle discharge driver; none independently validates a
physical Hall thruster or predicts its service life.

Twenty-three analytic, limiting-case and conservation tests passed in
`tests_device/test_thermal_hardware_wear.py`. Separate executed examples are under
`sample_results/thermal_hardware_wear_v5`. The examples do not share one physical
time history: each isolates its own response to explicit illustrative inputs.
All work ran on Linux CPU. No M1/Metal or GPU speedup is claimed.

## 1. Spatial solid temperature

`CylindricalWallMesh(radial_edges_m, ntheta, nz, length_m, plasma_side)` describes
an annular solid layer with radial subdivisions and full angular/axial variation.
Use `plasma_side='inner'` for the outer channel wall and `'outer'` for the inner
channel wall. Theta is periodic, axial end faces are insulated, and the radial
back face exchanges heat with a specified reservoir. Exact annular cell volumes
and face metrics are used. This is a spatial temperature field, not one average
temperature per wall.

`ThermalMaterial` supplies positive density, heat capacity and conductivity.
Optional temperature tables interpolate heat capacity and conductivity; the
energy equation uses the exact integral of the piecewise-linear heat capacity.
Queries outside a supplied table fail rather than extrapolating. Constant and
tabulated examples remain uncalibrated until actual material data are supplied.

The backward-Euler heat solve balances cell internal-energy change with deposited
energy, conservative conduction, contact transfer and nonlinear thermal radiation.
It iterates temperature-dependent terms and rejects unresolved steps. Its sparse
conductance matrix is symmetric and preserves internal flux exchange. Tiny heat
increments that cannot change the floating-point temperature are retained in a
separate energy remainder and included in the ledger. A constant reference is
subtracted before the conduction matrix product so uniform-temperature conduction
is exactly zero, even when incident heat is extremely small.

```python
from hallcyl.thermal_mesh import (
    CylindricalWallMesh, ThermalMaterial, WallThermalModel,
)
mesh = CylindricalWallMesh((0.05, 0.051, 0.052), 12, 8, 0.03,
                          plasma_side="inner")
material = ThermalMaterial(2000.0, 800.0, 3.0,
                           name="illustrative thermal fixture")
wall = WallThermalModel(mesh, material, initial_temperature_K=350.0,
                       ambient_K=300.0, contact_h_W_m2_K=100.0,
                       emissivity=0.6)
# incident_J has shape (12, 8), with physical energy deposited this step.
result = wall.step(dt_s, incident_J)
```

`ThermalStep` reports the full temperature array, plasma-face temperature,
incident energy, stored-energy change, contact/radiation transfer, energy
residual and nonlinear iteration count. Volumetric heat can be supplied through
`volumetric_energy_J`. Negative incident energy is permitted only as explicitly
modeled cooling. Resistive heat already counted in a coil state must not be
deposited here again without identifying a genuine transfer between components.

Remaining assumptions: homogeneous isotropic density, fixed solid geometry
during a step, no structural expansion, insulated axial ends, and prescribed
contact/radiation environment. Solid remeshing after substantial erosion must
conserve retained material enthalpy; this module does not silently change its
mass when a separate wear map changes.

## 2. Dielectric charging and unresolved sheath closure

`dielectric_sheath_step` takes wall charge/capacitance, area, electron density and
temperature, plasma potential, incident ion current, and timestep as broadcastable
arrays. The ion current is positive into the wall and must come from actual
particle events or a justified sheath-edge model. The electron thermal current
is attenuated by the electron-repelling potential barrier and saturates at its
one-sided Maxwellian value. Secondary yield is an emitted/incident electron
count ratio. The implicit monotone scalar solves couple current to changing
wall voltage instead of advancing a stiff capacitance explicitly.

```python
from hallcyl.surfaces import dielectric_sheath_step
result = dielectric_sheath_step(
    charge_C, capacitance_F, area_m2, ne_m3, Te_eV, phi_V,
    ion_current_A, dt_s, backing_potential_V=0.0,
    secondary_yield=0.2, time_centering="midpoint",
)
```

Midpoint time centering gives an exact capacitor-work pairing. The optional
`backward_euler` mode uses endpoint charge and reports its nonnegative numerical
dissipation explicitly. Returned quantities include new charge, wall potential,
sheath drop, incident/emitted electron counts, net wall current, capacitor-energy
change, backing-electrode work and charge residual. Electron-attracting saturation
is flagged; it is not relabeled a classical ion sheath.

`floating_sheath_drop_V` is a separate steady closure using Maxwellian electrons
and Bohm ions. It rejects parameters that leave the classical electron-repelling
regime. `linear_secondary_yield(E)` provides the published reduced reference
delta=E/51.1 eV from Troyetsky, Bögel and Hara (2026), Eq. 28. Their study also
describes why secondary emission can require a space-charge-limited or inverse
sheath treatment. This implementation rejects delta>=1 rather than clipping it
and pretending that those regimes were solved. [1]

The helper is not a sheath-resolving field calculation. Its net charge and
currents must be included in the discharge boundary ledger. Ion sheath energy
must be added only when that acceleration was unresolved in the particle/field
advance. Secondary emission energy must leave the material and enter the modeled
electron/field system once. Capacitor energy is separate from deposited kinetic
heat; a consistent caller must account for both.

## 3. Propellant feed dynamics

`PlenumModel` evolves a finite gas inventory and a first-order inlet-valve flow.
At fixed gas temperature, pressure follows the ideal-gas equation. Outlet flow
is either an effusive aperture law or a choked ideal-gas law with discharge
coefficient. The choked branch uses the sonic-flow relation and checks its
critical pressure ratio, including possible internal pressure extrema. [2]

The coupled mass/valve equations have an exact linear matrix-exponential update
for a constant command over each step, avoiding an inventory clip and preserving
the tiny second-order-in-time inventory growth of an initially empty plenum.
Input mass, outlet mass, inventory
change and the isothermal reservoir heat exchange are returned. The effusive
model assumes molecular flow into vacuum; establishing the actual Knudsen regime
and aperture coefficient is an external characterization requirement. The model
does not invent a transition between molecular, choked and subsonic flow.

```python
from hallcyl.hardware import PlenumModel, PlenumState, angular_mass_distribution
feed = PlenumModel(volume_m3=1e-5, gas_temperature_K=300.0,
                   outlet_area_m2=1e-5, valve_time_constant_s=0.003)
step = feed.step(PlenumState(mass_kg=initial_mass,
                            valve_flow_kg_s=5e-6), dt_s, 8e-6)
mass_by_theta = angular_mass_distribution(step.mass_to_inject_kg, 12,
                                         amplitude=0.4, mode=1)
```

The angular distribution preserves total injected mass exactly to summation
roundoff and supports a resolved full-annulus mode. A particle injector must use
this actual outlet mass rather than counting the inlet command as already injected.

## 4. Discharge supply and cathode response

`DischargeSupply` evolves output-capacitor voltage with a finite-bandwidth current
controller, voltage compliance, source-current compliance, and positive source
power limit. A supplied load current is constant during each circuit step;
coupled plasma/circuit iteration or step refinement remains the caller's duty.
The capacitor equation uses midpoint terminal power so its energy change matches
source, load, bleeder and dump transfers. A demand that would empty the capacitor
below zero voltage fails rather than creating free energy.

The default source is nonregenerative. Returned load energy charges the capacitor;
an explicit ideal overvoltage dump receives any excess. Optional regeneration
has its own power limit. These are characterized-model interfaces, not a claim
that a particular laboratory supply behaves this way. The controller state is a
filtered current demand, not an additional inductor with hidden stored energy.

```python
from hallcyl.hardware import DischargeSupply, SupplyState
supply = DischargeSupply(voltage_setpoint_V=300.0,
                         output_capacitance_F=2e-5,
                         controller_time_constant_s=5e-5)
step = supply.step(SupplyState(voltage_V=296.0,
                               controller_current_A=2.0), dt_s, load_current_A)
```

`SupplyStep.terminal_voltage_V` is the midpoint voltage used for energy accounting;
`state.voltage_V` is the endpoint voltage. Current and power limits apply to the
source. A prescribed load can temporarily exceed source current by drawing from
the output capacitor; source limiting does not arbitrarily clip plasma current.

`CathodeModel` adds a reduced thermionic emission capacity and temperature state,
with separate heater and keeper power and specified cooling. Emission is limited
by both requested current and temperature-dependent capacity. It reports unmet
current, emitted energy, heat transfers and residual. The example assumes keeper
power thermalizes in the modeled cathode; real hardware needs that fraction and
effective emission properties characterized. This is a boundary-capacity model,
not a resolved hollow-cathode plasma or an ignition prediction. Coil supplies
remain separate in `power.py`; their energy is not duplicated in this module.

## 5. Surface erosion, redeposition and aging

`YieldTable` loads energy-angle yield data with source, calibration flag, process,
and temperature validity interval. Interpolation is linear; out-of-range queries
fail. `require_calibrated=True` rejects synthetic or uncharacterized data for
real-material/lifetime use. `SurfaceAgingLaw` similarly accepts fluence-dependent
sputter and secondary-emission multipliers and refuses extrapolation.

The additional `Smith2015HBNYield` implements a published h-BN reference fit,
with both normal-incidence parameter sets and the paper's 100 eV angular fit.
The two fits are a model-sensitivity comparison. Their parameters and provenance
are retained in `data/surface_smith2015_hbn_parameters.json`. The reference is
MD-derived, includes total sputtered atoms, and lacks a characterized warm-wall
law. It is therefore not marked device-calibrated. [3]

`SurfaceModel.apply_impacts` consumes actual weighted ion impacts with theta/z
cell indices, energy and incidence angle. It returns material heat, removed atom
count/mass, binding and ejected kinetic energy, fluence, recession and new local
radius. Incident electron heat, secondary electron energy, unresolved sheath
work and redeposited mass can be passed explicitly. Unresolved ion sheath work
is distributed per incident ion and added to the normal kinetic energy before
the material impact energy/angle and yield are evaluated. It is not merely a
heat correction that leaves the erosion input unchanged. If the particle push
already resolved that acceleration, the extra work must be zero. Any surface loss larger
than its incoming energy is rejected.

Radius change follows exact annular volume removal. A rationalized increment
retains wear smaller than an ULP of the nominal centimeter-scale radius.
Redeposition reduces net recession and has its own mass ledger. Excess coating
growth, complete wall consumption, and motion beyond a configured fraction of a
plasma radial cell fail explicitly. `impact_histogram` preserves weighted counts
and rejects a histogram range that loses events.

The returned radius map is a **geometry-update contract**. A discharge integrator
must rebuild or conservatively remap its mesh/fields and material enthalpy before
claiming geometry feedback. Returning a wear map alone is not a coupled lifetime
calculation. This component does not track sputtered-particle transport or infer
where material redeposits; a transport module must supply redeposited mass and
its energy. It does not account for roughness beyond an explicitly supplied aging
law. Those remaining models require data and verification.

## 6. Reproduce the executed component examples

```python
from hallcyl.hardware import run_component_demo
run_component_demo("outputs/thermal_hardware_wear_v5")
```

The 2-second wall example uses a nonuniform full-angle ion-impact map, three
radial solid layers, conduction, contact transfer and radiation. A 1-to-1.5 A
illustrative ion-current step heats the surface nonuniformly. The published
sputter fit generates a small wear map, but the thermal/plasma geometry remains
fixed in this component example. Other CSV files isolate a discharge-supply load
step, inlet valve/plenum transient, cathode thermal response and implicit dielectric
charging. Metadata records exact study choices, source hashes and environment.

These examples establish implemented responses and conservation under their
declared inputs. They do not substitute for a physical discharge calculation or
measured geometry, surface, material, feed, cathode and supply characterization.

## Primary sources

1. Troyetsky, Bögel and Hara, *Comparison of two-dimensional five-moment fluid and
   kinetic simulations for the discharge plasma in a Hall effect thruster*,
   Journal of Electric Propulsion 5, 34 (2026), equations 27–30 and discussion of
   emission regimes. https://doi.org/10.1007/s44205-026-00210-z
2. NASA Glenn, *Mass Flow Choking*, sonic-flow equation and applicability.
   https://www.grc.nasa.gov/www/k-12/airplane/mflchk.html
3. Smith, Boyd and Kamhawi, *Hybrid-PIC Modeling of the Transport of Atomic Boron
   in a Hall Thruster*, IEPC-2015-252, equations 11–12 and tables 2–3.
   https://ntrs.nasa.gov/api/citations/20160000938/downloads/20160000938.pdf?attachment=true
4. Haus and Melcher, *Electromagnetic Fields and Energy*, MIT, section 11.5,
   energy conversion and electromagnetic dissipation.
   https://web.mit.edu/6.013_book/www/chapter11/11.5.html
