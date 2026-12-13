# Electron thermal boundaries: v7 handoff

## What changed

The electron energy update now has independently specified anode-side and
cathode-side plasma reservoirs. Each terminal controls the temperature of
incoming electrons and either a fixed conductive reservoir temperature or
zero conductive heat flux. The two mechanisms have separate signed energy
entries. The historical fixed 2 eV condition at both ends remains selectable
and is the compatibility default.

This makes a consequential physical approximation visible and testable. It
does **not** establish that a chosen reservoir temperature represents a
particular thruster, resolve an electrode sheath, or determine cathode
attachment physics. No physical accuracy improvement is claimed from merely
replacing one configurable closure by another.

## The physical meanings

The main electron model is a quasineutral, inertialess fluid. Its thermal
energy equation transports both electron enthalpy and conductive heat. For
the existing monatomic isotropic-fluid closure, the outward enthalpy carried
with electron number flow is proportional to `5/2 * Te`. This is distinct
from diffusion of thermal energy down a temperature gradient.

The published HallThruster.jl physics description explicitly separates the
enthalpy and conductive terms in its electron energy equation [1]. Its older
boundary documentation describes fixed electron temperatures near 2–3 eV at
both ends [2]. These sources support retaining the shared 2 eV case as a
recognizable simplified baseline, not treating that value as a measured
property of this project’s device.

| Policy setting | Meaning | Required incoming temperature |
| --- | --- | --- |
| `fixed_temperature` | The boundary face connects conductively to a prescribed plasma temperature. The boundary can heat or cool the simulated plasma. | Explicit, positive temperature in eV |
| `zero_flux` | No conductive thermal energy crosses that terminal. Electrons may still enter or leave and carry enthalpy. | Still required, including at a normally outgoing boundary |

An incoming face uses its external reservoir temperature. An outgoing face
uses the interior upwind electron temperature; imposing the reservoir
temperature on outgoing enthalpy would impose an extra, unintended energy
condition. Electron-flow direction can differ between faces of the same
terminal in a nonaxisymmetric run. The decision is therefore made for every
face from the signed electron current, not once from the net terminal
current.

An anode with zero conductive heat flux and a fixed-temperature cathode is a
useful sensitivity case. Panelli et al. apply a zero derivative of electron
temperature at their anode and a fixed-temperature cathode in a hybrid model
that uses magnetic streamlines [3]. Their coordinate reduction is different
from this full cylindrical mesh, so this is physical precedent for a closure
choice, not validation of this implementation or its parameter values.
Current HallThruster.jl configuration also distinguishes an anode treatment
with a computed sheath potential from a fixed-temperature alternative [4].

## API and integration

The new module is `src/hallcyl/electron_boundaries.py`:

```python
from hallcyl.electron_boundaries import (
    ElectronTerminalBoundary,
    ElectronEnergyBoundaries,
)

# Illustrative sensitivity case; these temperatures are not calibrated data.
boundaries = ElectronEnergyBoundaries(
    anode=ElectronTerminalBoundary(
        inflow_temperature_eV=2.0,
        conduction="zero_flux",
    ),
    cathode=ElectronTerminalBoundary(
        inflow_temperature_eV=3.0,
        conduction="fixed_temperature",
    ),
)

result = advance_electron_energy(
    faces, energy_J_cells, ne_m3, old_temperature_eV, current, dt_s,
    electron_boundaries=boundaries,
)
```

For a fixed-temperature terminal, `conduction_temperature_eV=None` means
use the explicitly specified incoming temperature for conduction too. A
different positive conductive temperature can be supplied when the external
model justifies separate advective and conductive reservoirs. A zero-flux
terminal rejects a conductive temperature instead of silently ignoring it.

Compatibility is explicit:

```python
legacy = ElectronEnergyBoundaries.legacy_fixed_temperature(2.0)
```

The energy routine also accepts the historical
`boundary_temperature_eV=2.0` argument. Supplying both that scalar and an
explicit boundary object is rejected because their precedence would be
ambiguous. Supplying neither retains the historical 2 eV baseline.

`DeviceConfig` carries the following settings separately for the anode and
cathode:

| Field suffix, following `electron_anode_` or `electron_cathode_` | Units / values | Default |
| --- | --- | --- |
| `inflow_temperature_eV` | Positive scalar, eV | 2.0 |
| `conduction` | `fixed_temperature` or `zero_flux` | `fixed_temperature` |
| `conduction_temperature_eV` | Positive scalar, eV, or `None` | `None` |

The policy metadata records the effective temperatures and the selected
conductive modes. The policy does not silently infer temperature from the
discharge voltage, electrode temperature, cathode emission capacity, or coil
power.

## Native cylindrical assembly

Face powers are positive along their native `+r`, `+theta`, or `+z`
orientation. At the anode, outward is `-z`; at the cathode, outward is `+z`.
Let `Ie` be the conventional electrical electron current through an oriented
face in amperes. Electron particle flow is opposite that current, so the
existing enthalpy discretization uses

```text
flow_W_per_eV = -2.5 * Ie
enthalpy_power_W = flow_W_per_eV * upwind_temperature_eV
```

The eV convention is numerical `k_B T / e`: multiplying amperes by the
corresponding energy-per-charge temperature gives watts. An additional
factor of elementary charge in this face-power formula would be incorrect.

`bind_electron_energy_boundaries(faces, boundaries)` returns:

- `inflow_temperature_eV`: one value on each axial terminal face; `NaN`
  elsewhere so accidental reuse as a radial wall condition is detectable.
- `conduction_multiplier`: one on normal thermal rows, zero on terminals
  configured for zero conductive flux.
- `temperature_gradient_offset_eV_m`: the separate fixed-temperature
  gradient offsets at the two terminals.
- `metadata`: the effective closure settings and unresolved physics flags.

All three arrays are read-only. The routine uses the existing normal thermal
derivative `faces.D` and actual cylindrical face areas. The conductive flux
is assembled as

```python
kappa = kappa * bound.conduction_multiplier
diffusion = -sparse.diags(kappa * faces.area) @ faces.D
conductive_offset = -kappa * faces.area * bound.temperature_gradient_offset_eV_m
conductive_flux = diffusion @ new_temperature_eV + conductive_offset
```

Zero conductive flux requires removing the **entire boundary conductive
row**, not merely setting the reservoir’s gradient offset to zero. Removing
only the offset would leave a spurious thermal sink or source. The terminal
policy does not modify the advective coefficient or the radial sheath heat
closure. It also does not substitute the electrical Hall-current boundary
reconstruction into the scalar thermal diffusion operator.

The present heat closure retains only the diagonal normal conductivity.
Within that approximation, zero normal conductive flux corresponds to a
zero normal temperature derivative. For a future full anisotropic thermal
tensor, the condition must instead constrain the complete normal heat flux;
tangential temperature gradients can contribute to that flux. The present
operator and its tests do not validate that future tensor treatment.

## Energy accounting and input guards

The energy update preserves its conservative finite-volume balance:

```text
change in plasma electron thermal energy
  = electric work - reaction losses - net boundary energy exported
```

`result.boundary_energy_J` retains the net outward energy for the anode,
cathode, and radial walls. The additional
`result.metadata['terminal_energy_ledger_J']` contains, for each axial
terminal:

- `advective_outward_J`: signed net enthalpy exported;
- `conductive_outward_J`: signed conductive heat exported;
- `total_outward_J`: their sum;
- `advective_incoming_J` and `advective_outgoing_J`: separate positive
  magnitudes before taking the net.

Negative outward energy means that the boundary supplies energy to the
plasma. An external reservoir’s imported thermal power is an open-system
energy input. It is not automatically assigned to the electrical supply or
cathode heater. The wider device budget must keep this external exchange
visible until an actual cathode or electrode model supplies it.

`terminal_energy_ledger` accepts the actual evaluated integrated face powers
used in the update, in watts, plus a positive timestep in seconds. It does
not reconstruct a second, potentially inconsistent flux. Its masks include
only axial terminals; radial sheath power is not mislabeled as terminal
enthalpy or conduction.

Temperatures must be real, finite, positive scalars; booleans, arrays, zero,
negative values, NaNs, and infinities are rejected. Unsupported mode names,
contradictory fixed-temperature data under zero flux, and malformed terminal
topology also fail explicitly. No artificial temperature floor or hidden
energy clipping is introduced. The module does not impose an arbitrary
upper temperature threshold; the reaction tables and other selected
physical closures have their own validity ranges. Temperature names carry
their eV unit: supplying a Kelvin number remains a caller error that a
bare scalar cannot detect reliably.

## Verification

Run the focused checks with:

```bash
PYTHONPATH=src python -m unittest discover -s tests_device -p test_electron_boundaries.py -v
```

The 14 tests include:

- An exact linear conductive profile between different terminal
  temperatures on the full annular mesh, including the analytic terminal
  power and cancellation of the two signed exchanges.
- An insulated anode and fixed-temperature cathode relaxing to the uniform
  steady conductive solution.
- The closed-form backward-Euler upwind temperature recurrence for both
  electron-flow directions, including reversed inflow at the anode.
- Invariance to the outgoing reservoir’s temperature when conduction is
  disabled, proving outgoing enthalpy uses the interior value.
- Conservation in an insulated domain and signed conductive exchange
  between unequal reservoirs, with the component ledger matching the
  actual energy update.
- Exact agreement between the historical scalar-temperature argument and
  the explicit legacy policy, plus rejection of ambiguous simultaneous
  inputs.
- Input guards, independent inflow/conduction temperatures, and radial
  power exclusion from the axial terminal ledger.

These tests establish discrete boundary behavior and bookkeeping. They do
not validate a cathode temperature, physical sheath model, or experimental
thruster performance.

## The next physical approximation to address

**Highest-priority boundary follow-up: couple the anode sheath potential,
electron collection current, and electron heat flux consistently.** The
current thermal policy still treats the anode-side edge as an external
plasma reservoir and uses bulk-fluid enthalpy. An absorbing electrode
collects a sheath-filtered velocity distribution; its collected energy and
current should therefore come from the same sheath closure and potential
drop. The updated HallThruster.jl configuration’s separate anode sheath
treatment demonstrates that this is a distinct physical model choice [4].

Implementing it should connect the sheath-edge plasma state, anode solid
potential, electron and ion current, and transferred thermal/electrical
energy in one ledger. It should include admissibility and transition checks
for the sheath regime, with limiting-case tests, before integration into
the main device loop. Merely choosing zero conduction is not that model.

Other limitations remain: a kinetic cathode attachment region, spatially
varying terminal reservoirs, non-Maxwellian electron distributions, and the
full thermal conductivity tensor are not implemented by this change. A
cathode solid/emitter temperature must not be converted to a terminal
plasma temperature automatically. Such a conversion is only defensible if
the boundary truly represents that emitted-electron reservoir and the
intervening sheath, acceleration, scattering, and energy exchange are
accounted for.

## Primary sources

1. UM-PEPL, [HallThruster.jl physics model](https://um-pepl.github.io/HallThruster.jl/dev/explanation/physics/): fluid electron energy equation, distinct enthalpy and heat-conduction terms, and the quasineutral model’s sheath limitations.
2. UM-PEPL, [HallThruster.jl historical stable boundary documentation](https://um-pepl.github.io/HallThruster.jl/stable/boundary_conditions/): simplified fixed electron temperatures at both axial ends. The page identifies its generation date as November 8, 2023; it is a historical baseline, not a description of all later releases.
3. M. Panelli, D. Morfei, B. Milo, F. A. D’Aniello, and F. Battista, [“Axisymmetric Hybrid Plasma Model for Hall Effect Thrusters,” *Particles* 4, 296–324 (2021)](https://doi.org/10.3390/particles4020026), Section 2.2.4: electron thermal boundary choices in a published hybrid model.
4. UM-PEPL, [HallThruster.jl development configuration reference](https://um-pepl.github.io/HallThruster.jl/dev/reference/config/): distinct anode sheath and fixed-temperature options and independent cathode temperature. This is development documentation and may change; it supplies model context, not an execution dependency.
