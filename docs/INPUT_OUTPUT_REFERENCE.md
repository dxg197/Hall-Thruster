# Input and output reference

This reference enumerates the implemented V0 API and file schema. It describes a reduced one-dimensional cold-ion/directed-neutral finite-volume model with prescribed electric field and electron temperature. It is **not** a hybrid-PIC or validated Hall-thruster solver.

The runtime source is the authority: `src/hallthruster/config.py`, `simulation.py`, `thermal.py`, `rates.py`, `flow.py`, and `fields.py`. No measured material or reaction dataset is bundled.

## Configuration structure

JSON accepts the seven groups below. Omitted groups and fields receive these exact demonstration defaults. Unknown groups or fields are rejected. Numbers use SI except fields explicitly marked eV. Invalid or nonfinite inputs are rejected; configuration does not silently convert units.

Load with `load_config(path)`, or create a mutable `Config()`, edit its dataclasses, and call `validate()`. `Config.to_dict()` returns the resolved configuration. Derived annular area is `geometry.area_m2 = pi*(outer_radius_m**2-inner_radius_m**2)` and is not a JSON input.

### `geometry`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `length_m` | m | `0.03` | Axial channel length. |
| `inner_radius_m` | m | `0.04` | Inner annular radius; positive. |
| `outer_radius_m` | m | `0.05` | Outer radius; greater than inner radius. |
| `cells` | count | `64` | Axial finite-volume cells; integer at least 4. |

### `plasma`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `discharge_voltage_V` | V | `300.0` | Prescribed axial voltage drop; nonnegative. |
| `Te_peak_eV` | eV | `20.0` | Peak parameter of the prescribed electron-temperature Gaussian. |
| `Te_floor_eV` | eV | `3.0` | Positive baseline prescribed electron temperature; no energy equation is solved. |
| `field_peak_fraction` | 1 | `0.75` | Gaussian center as a fraction of channel length, in [0,1]. |
| `field_width_fraction` | 1 | `0.2` | Gaussian standard deviation divided by channel length; at least half a cell must resolve it. |
| `initial_ion_density_m3` | m^-3 | `1e+16` | Positive initial uniform Xe+ density. |
| `ion_injection_fraction` | 1 | `0.001` | Artificial Xe+ fraction of inlet nuclei flux, in [0,1); included in the mass ledger. |
| `ion_inlet_speed_m_s` | m/s | `500.0` | Positive axial speed of the artificial inlet ion seed. |
| `rate_model` | text | `"synthetic_demo"` | synthetic_demo or table. |
| `rate_table` | path or null | `null` | JSON rate table; relative paths resolve against the configuration directory. |
| `synthetic_rate_prefactor_m3_s` | m^3/s | `2e-13` | Prefactor for the unvalidated synthetic ionization formula. |
| `synthetic_threshold_eV` | eV | `12.13` | Exponential activation parameter of the synthetic rate; independent of ionization-energy cost. |
| `ionization_energy_eV` | eV | `12.13` | Threshold-only energy demand per synthetic ionization event; table mode uses its own required metadata instead. |
| `synthetic_momentum_cross_section_m2` | m^2 | `5e-19` | Illustrative constant electron-neutral momentum cross section, used only in a mobility diagnostic. |
| `anomalous_collision_factor` | 1 | `0.0625` | Diagnostic anomalous collision frequency divided by electron cyclotron frequency; a prescribed coefficient, not resolved turbulence. |

### `flow`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `mass_flow_kg_s` | kg/s | `5e-06` | Positive nominal total xenon nuclei mass flow, including the ion seed fraction. |
| `gas_temperature_K` | K | `400.0` | Positive base gas temperature. |
| `accommodation_to_wall` | 1 | `0.3` | Interpolation coefficient a in Tn=(1-a)Tgas+aTwall; in [0,1]. |
| `modulation_fraction` | 1 | `0.0` | Amplitude of imposed sinusoidal mass-flow modulation; in [0,1). |
| `modulation_frequency_Hz` | Hz | `10000.0` | Nonnegative imposed mass-flow frequency. |
| `step_time_s` | s or null | `null` | Optional nonnegative inlet step time. |
| `step_fraction` | 1 | `0.0` | Multiplier after step is 1+step_fraction; must be greater than -1. |

### `magnetic`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `B_reference_T` | T | `0.02` | Nonnegative peak proxy field at reference current and reference temperature. |
| `current_reference_A` | A | `2.0` | Positive normalization current for the saturation proxy. |
| `saturation_current_A` | A | `8.0` | Positive current scale inside tanh; not a measured magnetic-circuit saturation law. |
| `core_temp_coefficient_per_K` | K^-1 | `0.0005` | Nonnegative exponential thermal sensitivity. Coil temperature stands in for core temperature in V0. |
| `reference_temperature_K` | K | `293.15` | Reference temperature of the magnetic proxy. |

### `thermal`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `wall_heat_W` | W | `250.0` | Nonnegative external wall heat input; not computed from sheath or particle losses. |
| `wall_heat_tracks_flow` | boolean | `false` | If true, externally prescribed heat is multiplied by instantaneous/nominal inlet mass flow. |
| `wall_capacity_J_K` | J/K | `250.0` | Positive lumped wall heat capacity. |
| `coil_capacity_J_K` | J/K | `200.0` | Positive lumped coil heat capacity. |
| `wall_conductance_W_K` | W/K | `0.3` | Nonnegative wall-to-sink conductance. |
| `coil_conductance_W_K` | W/K | `0.4` | Nonnegative coil-to-sink conductance. |
| `wall_coil_conductance_W_K` | W/K | `0.1` | Nonnegative wall-to-coil conductance. |
| `wall_area_m2` | m^2 | `0.025` | Nonnegative radiating wall area. |
| `coil_area_m2` | m^2 | `0.01` | Nonnegative radiating coil area. |
| `wall_emissivity` | 1 | `0.8` | Wall emissivity in [0,1]. |
| `coil_emissivity` | 1 | `0.6` | Coil emissivity in [0,1]. |
| `sink_temperature_K` | K | `293.15` | Positive fixed sink and radiation-environment temperature. |
| `initial_wall_temperature_K` | K | `500.0` | Positive initial wall temperature. |
| `initial_coil_temperature_K` | K | `350.0` | Positive initial coil temperature. |

### `circuit`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `mode` | text | `"voltage"` | voltage or current; both commands are constant in the present circuit. |
| `resistance_ref_ohm` | ohm | `8.0` | Positive reference coil resistance. |
| `resistance_reference_K` | K | `293.15` | Positive reference temperature of the linear resistance law. |
| `alpha_per_K` | K^-1 | `0.00393` | Nonnegative resistance temperature coefficient. |
| `inductance_H` | H | `0.05` | Positive constant inductance. |
| `voltage_V` | V | `20.0` | Nonnegative commanded voltage in voltage mode; ignored as a command in current mode. |
| `current_A` | A | `2.0` | Nonnegative commanded current in current mode. |
| `initial_current_A` | A | `2.0` | Nonnegative initial current. Current mode requires exact equality with current_A; ideal current jumps are unsupported. |

### `run`

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `duration_s` | s | `0.0002` | Positive plasma-simulation duration. |
| `max_step_s` | s | `5e-08` | Positive maximum step; advection/acceleration, output, input-step, and coil constraints can reduce it. |
| `cfl` | 1 | `0.4` | Advection safety factor in (0,0.8]. |
| `output_interval_s` | s | `1e-06` | Positive requested history interval; final time is also sampled. |
| `max_steps` | count | `2000000` | Positive integer step cap; exceeding it raises an error rather than declaring completion. |

## Implemented couplings

The electric field is normalized so the discrete axial integral equals `discharge_voltage_V`. Electron temperature is a prescribed Gaussian-plus-floor profile; it is not obtained by solving electron energy transport.

Neutral speed uses the Maxwellian mean speed as a **directed axial speed approximation**. Inlet density is divided by that speed so the specified number and mass flux are preserved. This is not a half-range Maxwellian injector or a kinetic/DSMC neutral distribution.

Coil resistance is `R_ref*(1 + alpha*(Tcoil-Tref))`. Voltage mode evolves `L*dI/dt = V-R*I`. Constant-current mode holds I fixed and reports the required supply voltage `R*I`. The magnetic map is a prescribed axial shape multiplied by a tanh current-saturation proxy and an exponential temperature factor. It only affects the cross-field mobility diagnostic; it does not feed back into the plasma solution.

External wall heat, radiation, wall/coil conduction, coil Joule heating, and circuit work are integrated with explicit accounting. No plasma-wall heat flux is inferred from the ion momentum-flux proxy.

## Rate-table JSON

Use `plasma.rate_model="table"` and set `plasma.rate_table` to a JSON file. The bundled `configs/synthetic_rate_table_example.json` demonstrates the format only.

Required metadata:

| Metadata key | Required value or meaning |
|---|---|
| `axis` | Exact string `electron_temperature_eV`. |
| `rate_units` | Exact string `m3/s`. |
| `eedf` | Exact string `Maxwellian`. |
| `reaction` | Exact string `Xe + e -> Xe+ + 2e`. |
| `source` | Nonempty source description or citation. |
| `provenance` | Nonempty dataset provenance. |
| `ionization_energy_eV` | Positive finite threshold-only energy cost per ionization event; independent of the rate fit. |

The top-level arrays are `electron_temperature_eV` and `rate_m3_s`. They must have equal length of at least two. Temperature values must be finite, positive, and strictly increasing; rates must be finite and nonnegative. The loader uses linear interpolation and rejects extrapolation. A mean-electron-energy abscissa is rejected rather than silently interpreted as temperature. Optional metadata such as `validated` is carried into output metadata; the presence of such a flag does not validate the simulation.

## CLI and public API

From an installed checkout:

```bash
python -m hallthruster inspect --config configs/demo.json
python -m hallthruster run --config configs/demo.json --output outputs/my_run
python -m hallthruster thermal --config configs/demo.json --duration 30 --samples 301 --output outputs/my_thermal
python -m unittest discover -s tests -v
```

A source-only launch can prefix these commands with `PYTHONPATH=src` on macOS/Linux. Without `--config`, the CLI uses `Config()` defaults. An existing output directory is reused and its standard result filenames are overwritten, so use a new directory for each case you want to retain.

| Python call | Returned value |
|---|---|
| `load_config(path)` | Validated `Config`; a rate-table path is resolved relative to its configuration file. |
| `run_simulation(config)` | `SimulationResult` with `x_m`, `history`, `profiles`, and `metadata`. |
| `write_results(result, output_directory)` | Creates the output directory/files and returns its `Path`. |
| `run_thermal_transient(config, duration_s=30.0, samples=301)` | A dictionary of thermal/circuit history arrays. No plasma solve or automatic result write is performed. |

The standalone thermal integrator uses adaptive Radau integration and resolves any configured heat waveform. It cannot automatically replace plasma dynamics with a valid steady-state heat estimate. High-frequency `wall_heat_tracks_flow` forcing can make a long thermal run expensive because the waveform must be resolved.

## Plasma output files

| File | Contents |
|---|---|
| `history.csv` | One row per output time, including t=0 and final time. Columns are enumerated below. |
| `profiles.csv` | Final cell-centered profiles, with one row per axial cell. |
| `potential_edges.csv` | Edge-centered `x_m` and `potential_V`, with cells+1 rows. Edge data are not truncated to cell count. |
| `result.npz` | Compressed NumPy arrays with `history__` and `profile__` key prefixes. |
| `metadata.json` | Resolved configuration, fidelity/limitations, rate metadata, completion flag, step count, measured runtime, initial inventories, and residual summaries. |

### History columns

All inventory and cumulative-flow quantities refer to the modeled finite channel volume and its two axial boundaries.

| Column | Unit | Meaning |
|---|---|---|
| `time_s` | s | Physical time. |
| `mass_flow_in_kg_s` | kg/s | Instantaneous prescribed inlet nuclei mass flow. |
| `neutral_temperature_K` | K | Lumped effective neutral temperature. |
| `neutral_speed_m_s` | m/s | Directed neutral speed surrogate. |
| `neutral_inventory_atoms` | count | Domain neutral inventory. |
| `ion_inventory_ions` | count | Domain Xe+ inventory. |
| `mass_residual_kg` | kg | Current total nuclei mass minus initial mass minus cumulative inflow plus outflow. |
| `mass_residual_relative` | 1 | Mass residual divided by initial mass plus cumulative incoming mass. |
| `ion_exit_current_A` | A | Outgoing Xe+ number flux times elementary charge; not discharge current. |
| `ion_exit_momentum_flux_N` | N | Outgoing cold-ion axial momentum flux; not calibrated thrust. |
| `ion_exit_kinetic_power_W` | W | Outgoing cold-ion kinetic-energy flux. |
| `neutral_exit_mass_flow_kg_s` | kg/s | Outgoing directed-neutral mass flux. |
| `ion_exit_mass_flow_kg_s` | kg/s | Outgoing ion mass flux. |
| `mean_mobility_diagnostic_m2_V_s` | m^2/(V s) | Arithmetic cell mean of the illustrative Pedersen mobility diagnostic. |
| `electron_ionization_energy_demand_J` | J | Cumulative threshold-only demand on the externally sustained prescribed-Te reservoir. |
| `ion_kinetic_energy_J` | J | Domain cold-ion kinetic energy. |
| `ion_energy_residual_J` | J | Ion kinetic-energy bookkeeping residual including numerical losses; not global thruster closure. |
| `ion_momentum_residual_N_s` | N s | Axial ion momentum balance residual. |
| `nuclei_in` | count | Cumulative incoming neutral plus ion nuclei. |
| `nuclei_out` | count | Cumulative outgoing neutral plus ion nuclei. |
| `ionized_nuclei` | count | Cumulative neutral-to-Xe+ events. |
| `electric_work_J` | J | Integrated kinetic-energy change from electric acceleration substeps. |
| `ion_kinetic_in_J` | J | Cumulative inlet ion kinetic-energy flux. |
| `ion_kinetic_out_J` | J | Cumulative outlet ion kinetic-energy flux. |
| `ion_birth_kinetic_J` | J | Directed-neutral kinetic energy assigned to newly born ions. |
| `ionization_mixing_loss_J` | J | Tracked kinetic-energy loss when ion-birth momentum mixes into a cold-fluid cell; not assigned to wall heat. |
| `advection_kinetic_dissipation_J` | J | Tracked donor-cell kinetic-energy loss; numerical, not physical wall heating. |
| `ion_momentum_in_N_s` | N s | Integrated incoming ion momentum flux. |
| `ion_momentum_out_N_s` | N s | Integrated outgoing ion momentum flux. |
| `electric_impulse_N_s` | N s | Integrated electric impulse on modeled ions. |
| `ion_birth_impulse_N_s` | N s | Momentum injected with newly born ions. |
| `wall_temperature_K` | K | Lumped wall temperature. |
| `coil_temperature_K` | K | Lumped coil temperature; also used by the magnetic thermal proxy. |
| `coil_current_A` | A | Coil circuit current. |
| `coil_resistance_ohm` | ohm | Temperature-dependent coil resistance. |
| `coil_supply_voltage_V` | V | Specified voltage or required constant-current supply voltage. |
| `coil_joule_power_W` | W | Instantaneous I^2 R. |
| `B_peak_proxy_T` | T | Peak magnetic proxy; not a nonlinear magnetostatic solution. |
| `external_wall_heat_J` | J | Cumulative prescribed external wall heat. |
| `coil_supply_work_J` | J | Integrated electrical supply work V*I. |
| `coil_joule_heat_J` | J | Integrated coil Joule heating. |
| `radiation_to_environment_J` | J | Net wall-plus-coil radiation to the fixed environment; signed. |
| `conduction_to_sink_J` | J | Net wall-plus-coil conduction to the fixed sink; signed. |
| `wall_to_coil_heat_J` | J | Integrated inter-node heat transfer, positive from wall to coil. |
| `solid_thermal_energy_residual_J` | J | Thermal-energy change minus external wall heat plus Joule heat minus radiation/conduction. |
| `solid_and_circuit_energy_residual_J` | J | Thermal plus inductor-energy change minus wall heat plus supply work minus radiation/conduction. |

### Final profile arrays

| Array key | Unit | Centering and meaning |
|---|---|---|
| `x_m` | m | Cell centers. |
| `neutral_density_m3` | m^-3 | Final neutral density. |
| `ion_density_m3` | m^-3 | Final Xe+ density. |
| `ion_speed_m_s` | m/s | Cold-ion axial velocity. |
| `ion_number_flux_m2_s` | m^-2 s^-1 | Conserved n_i*u_i variable; not mass-momentum density. |
| `E_prescribed_V_m` | V/m | Prescribed cell-centered axial E. |
| `Te_prescribed_eV` | eV | Prescribed cell-centered electron temperature. |
| `B_proxy_T` | T | Prescribed shape scaled by the coil saturation/temperature proxy. |
| `mobility_diagnostic_m2_V_s` | m^2/(V s) | Illustrative cross-field mobility; no current-continuity solve. |
| `collision_frequency_diagnostic_s_1` | s^-1 | Synthetic neutral plus prescribed anomalous collision frequency. |
| `cyclotron_frequency_s_1` | s^-1 | Electron angular cyclotron frequency magnitude, e*abs(B)/m_e. |
| `ionization_rate_m3_s` | m^3/s | Evaluated ionization coefficient at prescribed Te. |
| `ionization_source_per_m3_s` | m^-3 s^-1 | Local source k*n_i*n_n using n_e=n_i in the rate approximation. |
| `potential_edge_x_m` | m | Edge positions; cells+1 values, NPZ/API only under this name. |
| `potential_edges_V` | V | Prescribed edge potential; cells+1 values, NPZ/API only under this name. |

The source-array name `ionization_source_per_m3_s` denotes a **number source in m^-3 s^-1**, distinct from the ionization rate coefficient in m^3/s.

### Metadata

`version`, `fidelity`, `validated_physical_prediction`, `completed`, `config`, `rate_metadata`, and `limitations` identify the code/model status. `steps` and `wall_clock_seconds` report this particular execution. `initial_nuclei` and `initial_ion_kinetic_energy_J` provide starting inventories. Residual summaries are `max_abs_mass_residual_relative`, `max_abs_ion_energy_residual_J`, `max_abs_ion_momentum_residual_N_s`, and `max_abs_solid_and_circuit_energy_residual_J`. `discrete_voltage_integral_V` reports the actual discrete imposed voltage drop. `ionization_energy_note` and `advection_energy_note` explain the restricted energy bookkeeping.

The simulator sets `fidelity="reduced_prescribed_field_1d"` and `validated_physical_prediction=false`. A completed run is a numerical completion flag, not a validation certificate.

## Thermal-only output

The thermal CLI writes `thermal_history.csv` with `time_s` and every thermal/circuit history column from `wall_temperature_K` through `solid_and_circuit_energy_residual_J` above. Its `metadata.json` contains `fidelity="two_node_thermal_and_RL_circuit"`, the resolved `config`, `duration_s`, explicit `limitations`, and `max_abs_combined_energy_residual_J`. It does not generate plasma profiles or `result.npz`.

## Explicitly unsupported API boundaries

`ElectronTransportSolver.solve`, `AxisymmetricHybridPIC.step`, and `PlasmaWallBoundary.interact` raise `NotImplementedError`. They declare future extension boundaries only. `MagneticFieldProvider` is a sampling protocol declaration and has no bundled predictive magnetic solver implementation. Negative axial ion velocities are rejected by the reduced transport operator; they are not reflected or silently zeroed. Both zero magnetic field and zero collision frequency make the steady mobility diagnostic undefined and are rejected.
