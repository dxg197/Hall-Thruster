"""Reproducible standalone winding/current/power/temperature demonstration.

run_power_demo(config_path=None, output='outputs/coil_power') writes complete
inputs, native-coordinate probe histories, energy ledgers, a finer-step check,
and an optional final vacuum field map. The coupled plasma/Maxwell example is
separate: this demonstration contains no plasma, iron, fitted B multiplier,
or claim that the illustrative winding pack describes actual hardware.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from .power import CircuitState, PowerDrive, midpoint_power_step
from .windings import CircularWinding


DEFAULT_CONFIG = {
    "description": "Illustrative closed copper-like circular winding; not a characterized Hall-thruster coil",
    "winding": {
        "radius_m": 0.065, "axial_position_m": 0.035, "turns": 200,
        "wire_radius_m": 0.00025, "resistivity_ref_ohm_m": 1.68e-8,
        "resistance_reference_K": 293.15, "alpha_per_K": 0.00393,
        "density_kg_m3": 8960.0, "specific_heat_J_kg_K": 385.0,
    },
    "drive": {
        "mode": "power", "voltage_V": 24.0, "current_setpoint_A": 0.0,
        "max_voltage_V": 24.0, "max_current_A": 2.5, "power_limit_W": 30.0,
        "current_controller_gain_ohm": 1.0,
    },
    "circuit": {"external_inductance_H": 0.0002, "include_internal_wire_inductance": True},
    "thermal": {
        "ambient_temperature_K": 293.15, "thermal_conductance_W_K": 0.4,
        "emissivity": 0.3, "radiating_area_m2": 0.02,
    },
    "run": {
        "duration_s": 30.0, "initial_current_A": 0.0, "initial_temperature_K": 293.15,
        "startup_duration_s": 0.02, "startup_max_step_s": 0.000025,
        "max_step_s": 0.002, "electrical_resolution_fraction": 0.8,
        "sample_interval_s": 0.05, "convergence_refinement": 2, "max_steps": 1000000,
    },
    "probe": {"r_m": 0.045, "theta_rad": 0.0, "z_m": 0.020},
    "field_map": {"enabled": True, "nr": 31, "nz": 41,
                  "r_min_m": 0.035, "r_max_m": 0.055, "z_min_m": 0.0, "z_max_m": 0.04},
}


def _configuration(config_path):
    config = deepcopy(DEFAULT_CONFIG)
    if config_path is not None:
        supplied = json.loads(Path(config_path).read_text(encoding="utf-8"))
        unknown = set(supplied)-set(config)
        if unknown:
            raise ValueError(f"Unknown winding-demo configuration sections: {sorted(unknown)}")
        for key, value in supplied.items():
            if isinstance(config[key], dict):
                if not isinstance(value, dict) or set(value)-set(config[key]):
                    raise ValueError(f"Unknown or invalid keys in configuration section {key}.")
                config[key].update(value)
            else:
                config[key] = value
    return config


class _EnergySum:
    def __init__(self):
        self.value = 0.0
        self.remainder = 0.0

    def add(self, increment):
        adjusted = increment-self.remainder
        updated = self.value+adjusted
        self.remainder = (updated-self.value)-adjusted
        self.value = updated


def _simulate(config, refinement=1):
    started = time.perf_counter()
    winding = CircularWinding(**config["winding"])
    drive = PowerDrive(**config["drive"])
    run = config["run"]
    for name in ("duration_s", "startup_max_step_s", "max_step_s", "sample_interval_s"):
        if not np.isfinite(run[name]) or run[name] <= 0:
            raise ValueError(f"run.{name} must be positive and finite.")
    if not np.isfinite(run["startup_duration_s"]) or run["startup_duration_s"] < 0:
        raise ValueError("Startup duration must be nonnegative and finite.")
    if not 0 < run["electrical_resolution_fraction"] <= 1:
        raise ValueError("Electrical resolution fraction must be in (0,1].")
    if not isinstance(run["max_steps"], int) or run["max_steps"] < 1:
        raise ValueError("max_steps must be a positive integer.")
    lead_inductance = config["circuit"]["external_inductance_H"]
    if not np.isfinite(lead_inductance) or lead_inductance < 0:
        raise ValueError("External lumped inductance must be nonnegative and finite.")
    include_internal = config["circuit"]["include_internal_wire_inductance"]
    if not isinstance(include_internal, bool):
        raise ValueError("include_internal_wire_inductance must be boolean.")
    external_self_L = winding.thin_wire_self_inductance_H()
    self_L = winding.thin_wire_self_inductance_H(include_internal=include_internal)
    total_L = self_L+lead_inductance
    initial = CircuitState(run["initial_current_A"], run["initial_temperature_K"])
    state = initial
    probe = np.array([config["probe"]["r_m"], config["probe"]["theta_rad"], config["probe"]["z_m"]])
    unit_B, unit_A = winding.field_per_amp(probe)
    thermal = config["thermal"]
    parameters = dict(total_inductance_H=total_L, resistance_ref_ohm=winding.resistance_ref_ohm,
                      temperature_coefficient_per_K=winding.alpha_per_K,
                      reference_temperature_K=winding.resistance_reference_K,
                      heat_capacity_J_K=winding.thermal_capacity_J_K,
                      modeled_field_inductance_H=external_self_L,
                      inductance_convention="lumped_total", **thermal)
    ledger_names = ("input_energy_J", "joule_energy_J", "magnetic_energy_change_J",
                    "thermal_energy_change_J", "environment_loss_J", "work_to_external_flux_J")
    ledger = {name: _EnergySum() for name in ledger_names}
    rows = []
    elapsed = 0.0
    steps = 0
    max_step_seen = 0.0
    min_step_seen = np.inf
    max_relaxation_step = 0.0
    maximum_current = abs(state.current_A)
    peak_positive_current = state.current_A
    maximum_voltage = maximum_power = maximum_joule = maximum_residual = 0.0
    active_limit_steps = {name: 0 for name in ("voltage", "current", "positive_input_power")}

    # For a positive power cap, an active V=P/I branch must have |I|>=P/Vmax.
    # Thus |dV/dI|<=Vmax^2/P. This is a conservative bound across limiter entry.
    control_slope_bound = drive.current_controller_gain_ohm if drive.mode == "current" else 0.0
    if drive.power_limit_W is not None and drive.power_limit_W > 0:
        control_slope_bound = max(control_slope_bound, drive.max_voltage_V**2/drive.power_limit_W)

    def record(last=None, step_start=0.0, dt=0.0):
        magnetic, potential = state.current_A*unit_B, state.current_A*unit_A
        supplied = ledger["input_energy_J"].value
        accounted = (ledger["magnetic_energy_change_J"].value+ledger["thermal_energy_change_J"].value
                     +ledger["environment_loss_J"].value+ledger["work_to_external_flux_J"].value)
        values = {
            "time_s": elapsed, "step_midpoint_time_s": step_start+dt/2 if last else 0.0,
            "last_step_s": dt, "current_A": state.current_A,
            "current_mid_A": last.current_mid_A if last else state.current_A,
            "terminal_voltage_V": last.voltage_V if last else 0.0,
            "input_power_W": last.input_power_W if last else 0.0,
            "regenerated_power_W": last.regenerated_power_W if last else 0.0,
            "joule_power_W": last.joule_power_W if last else 0.0,
            "environment_loss_power_W": last.environment_loss_power_W if last else 0.0,
            "temperature_K": state.temperature_K, "resistance_ohm": winding.resistance(state.temperature_K),
            "resistance_mid_ohm": last.resistance_mid_ohm if last else winding.resistance(state.temperature_K),
            "probe_B_r_T": magnetic[0], "probe_B_theta_T": magnetic[1], "probe_B_z_T": magnetic[2],
            "probe_B_magnitude_T": float(np.linalg.norm(magnetic)),
            "probe_A_r_T_m": potential[0], "probe_A_theta_T_m": potential[1], "probe_A_z_T_m": potential[2],
            "probe_inductive_E_theta_V_m": -unit_A[1]*(state.current_A-previous_current)/dt if last else 0.0,
            "stored_lumped_magnetic_energy_J": 0.5*total_L*state.current_A**2,
            "thermal_roundoff_remainder_J": state.thermal_roundoff_J,
            **{f"cumulative_{name}": amount.value for name, amount in ledger.items()},
            "cumulative_accounted_energy_J": accounted, "cumulative_energy_residual_J": supplied-accounted,
            **{f"{name}_limit_active": int(last is not None and name in last.drive_info["active_limits"])
               for name in active_limit_steps},
        }
        rows.append(values)

    previous_current = state.current_A
    record()
    next_sample_index = 1
    duration = float(run["duration_s"])
    sample_time = min(run["sample_interval_s"], duration)
    time_tolerance = 32*np.finfo(float).eps*duration
    while elapsed < duration:
        if steps >= run["max_steps"]:
            raise RuntimeError("Winding demo exhausted max_steps before its requested duration.")
        startup_gap = run["startup_duration_s"]-elapsed
        if 0 < startup_gap <= time_tolerance:
            # Snap a roundoff-only event gap rather than inventing a nearly
            # zero-duration circuit step and an unreliable delta-I/dt sample.
            elapsed = float(run["startup_duration_s"])
        resistance = winding.resistance(state.temperature_K)
        relaxation_time = total_L/(resistance+control_slope_bound)
        dt = min(run["max_step_s"]/refinement,
                 run["electrical_resolution_fraction"]*relaxation_time/refinement,
                 duration-elapsed, sample_time-elapsed)
        if elapsed < run["startup_duration_s"]:
            dt = min(dt, run["startup_max_step_s"]/refinement, run["startup_duration_s"]-elapsed)
        if dt <= 0 or elapsed+dt == elapsed:
            raise RuntimeError("Winding-demo timestep underflow.")
        before = elapsed
        previous_current = state.current_A
        step = midpoint_power_step(state, drive, dt, **parameters)
        state = step.state
        elapsed += dt
        steps += 1
        for name in ledger_names:
            ledger[name].add(getattr(step, name))
        min_step_seen, max_step_seen = min(min_step_seen, dt), max(max_step_seen, dt)
        max_relaxation_step = max(max_relaxation_step, dt/relaxation_time)
        maximum_current = max(maximum_current, abs(state.current_A), abs(step.current_mid_A))
        peak_positive_current = max(peak_positive_current, state.current_A)
        maximum_voltage = max(maximum_voltage, abs(step.voltage_V))
        maximum_power = max(maximum_power, step.input_power_W)
        maximum_joule = max(maximum_joule, step.joule_power_W)
        maximum_residual = max(maximum_residual, abs(step.energy_residual_J))
        for name in step.drive_info["active_limits"]:
            active_limit_steps[name] += 1
        at_sample = elapsed >= sample_time-time_tolerance
        if at_sample:
            elapsed = sample_time
            next_sample_index += 1
            sample_time = min(next_sample_index*run["sample_interval_s"], duration)
        if elapsed <= run["startup_duration_s"]+time_tolerance or at_sample or elapsed >= duration:
            record(step, before, dt)

    final = rows[-1]
    final_direct_thermal = (winding.thermal_capacity_J_K*(state.temperature_K-initial.temperature_K)
                            +state.thermal_roundoff_J-initial.thermal_roundoff_J)
    direct_delta_magnetic = 0.5*total_L*(state.current_A-initial.current_A)*(state.current_A+initial.current_A)
    summary = {
        "duration_s": duration, "internal_steps": steps, "saved_samples": len(rows),
        "refinement_factor": refinement,
        "current_final_A": state.current_A, "current_peak_A": peak_positive_current,
        "temperature_final_K": state.temperature_K,
        "temperature_rise_K": state.temperature_K-initial.temperature_K,
        "resistance_initial_ohm": winding.resistance(initial.temperature_K),
        "resistance_final_ohm": winding.resistance(state.temperature_K),
        "voltage_final_V": final["terminal_voltage_V"], "input_power_final_W": final["input_power_W"],
        "joule_power_final_W": final["joule_power_W"],
        "probe_B_final_rtheta_z_T": [final[f"probe_B_{name}_T"] for name in ("r", "theta", "z")],
        "probe_B_final_magnitude_T": final["probe_B_magnitude_T"],
        "probe_A_final_rtheta_z_T_m": [final[f"probe_A_{name}_T_m"] for name in ("r", "theta", "z")],
        "peak_abs_current_A": maximum_current, "peak_abs_voltage_V": maximum_voltage,
        "peak_midpoint_input_power_W": maximum_power, "peak_midpoint_joule_power_W": maximum_joule,
        "active_limit_internal_steps": active_limit_steps,
        "energy_ledger_J": {name: accumulator.value for name, accumulator in ledger.items()},
        "energy_residual_J": final["cumulative_energy_residual_J"],
        "relative_energy_residual": final["cumulative_energy_residual_J"]/max(abs(final["cumulative_input_energy_J"]), np.finfo(float).tiny),
        "max_step_energy_residual_J": maximum_residual,
        "direct_final_thermal_change_J": final_direct_thermal,
        "direct_final_magnetic_change_J": direct_delta_magnetic,
        "wall_clock_seconds": time.perf_counter()-started,
        "timestep": {"minimum_s": min_step_seen, "maximum_s": max_step_seen,
                     "max_step_over_differential_relaxation_time": max_relaxation_step,
                     "power_regulator_slope_bound_ohm": control_slope_bound},
    }
    derived = {
        "circular_conductor_length_m": winding.conductor_length_m,
        "conductor_cross_section_m2": winding.conductor_area_m2,
        "conductor_mass_kg": winding.conductor_mass_kg,
        "thermal_capacity_J_K": winding.thermal_capacity_J_K,
        "resistance_at_reference_temperature_ohm": winding.resistance_ref_ohm,
        "external_self_inductance_estimate_H": external_self_L,
        "internal_wire_inductance_estimate_H": self_L-external_self_L,
        "unresolved_external_inductance_H": lead_inductance, "total_lumped_inductance_H": total_L,
        "probe_B_per_amp_rtheta_z_T_A": unit_B.tolist(), "probe_A_per_amp_rtheta_z_T_m_A": unit_A.tolist(),
    }
    return rows, summary, derived


def _write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_run_readme(destination, metadata):
    run = metadata["run"]
    config = metadata["configuration"]
    ledger = run["energy_ledger_J"]
    probe = config["probe"]
    comparison = metadata["convergence"]
    refinement_text = "No additional time-refinement run was requested."
    if comparison["executed"]:
        values = comparison["comparisons"]
        refinement_text = (
            f"Dividing every timestep bound by {comparison['refinement_factor']} changes the maximum saved current history "
            f"by {values['current_A']['maximum_absolute_history_difference']:.6g} A after interpolation to the same sample times. "
            f"The final-current difference is {values['current_A']['absolute_final_difference']:.6g} A and the final-temperature "
            f"difference is {values['temperature_K']['absolute_final_difference']:.6g} K. The finer run is a comparison, not an exact solution.")
    text = f"""# Standalone winding power and thermal demonstration

This calculation connects an actual circular-winding current to its vacuum magnetic field while modeling the supply, conductor resistance and temperature. It uses illustrative geometry and material inputs. It contains no plasma or iron, and it does not establish an operating Hall-thruster magnetic design.

## What happens

Current starts at zero. The voltage supply first drives the RL rise, then lowers its voltage to keep positive midpoint terminal input at or below {config['drive']['power_limit_W']:g} W. As the wire heats, its resistance rises. Under the power ceiling, current decreases, and the directly calculated Biot–Savart field decreases with it. There is no fitted field-versus-temperature multiplier.

| Quantity | Recorded value |
|---|---:|
| Physical run duration | {run['duration_s']:g} s |
| Peak current | {run['current_peak_A']:.9f} A |
| Final current | {run['current_final_A']:.9f} A |
| Initial / final resistance | {run['resistance_initial_ohm']:.9f} / {run['resistance_final_ohm']:.9f} ohm |
| Initial / final conductor temperature | {config['run']['initial_temperature_K']:.6f} / {run['temperature_final_K']:.6f} K |
| Final terminal voltage | {run['voltage_final_V']:.9f} V |
| Final terminal input power | {run['input_power_final_W']:.9f} W |
| Final probe magnetic magnitude | {1e3*run['probe_B_final_magnitude_T']:.9f} mT |

The native-coordinate probe is r={probe['r_m']:g} m, theta={probe['theta_rad']:g} rad, z={probe['z_m']:g} m. Complete signed B and A components are in the CSV and JSON outputs. The optional final field map is an r-z view of the axisymmetric winding source; it does not impose axisymmetry on the separate plasma framework.

## Energy accounting

Supplied electrical energy is {ledger['input_energy_J']:.9f} J. The stored conductor-heat increase is {ledger['thermal_energy_change_J']:.9f} J, transfer to the environment is {ledger['environment_loss_J']:.9f} J, and the lumped magnetic-energy increase is {ledger['magnetic_energy_change_J']:.9f} J. The signed final residual is {run['energy_residual_J']:.6g} J. Joule heating transfers electrical energy into the conductor; it is not counted a second time as an external loss.

Copper Joule heating can be slightly above terminal input while decreasing current releases stored magnetic energy. The power ceiling applies to terminal input, not to Joule power alone. Coil field energy is included once through the documented total inductance. The B/A maps are diagnostics and are not added again as stored energy.

## Numerical resolution

Small startup steps resolve the initial RL transient. Every later step remains bounded by the differential electrical relaxation time, including the power-regulator slope, avoiding sign-alternating implicit-midpoint relaxation. The main run used {run['internal_steps']:,} accepted steps and took {run['wall_clock_seconds']:.3f} s on the recorded host. This is not an M1 or GPU benchmark.

{refinement_text}

Current, temperature, resistance and B/A are reported at `time_s`. Terminal voltage, power and induced E belong to the last accepted substep midpoint, whose time is recorded separately. The initial row is the state before energization.

## Reproduce from the project root

```python
from hallcyl.power_demo import run_power_demo
run_power_demo("configs_power/coil_power.json", "outputs/coil_power")
```

With the plotting extra installed:

```bash
python scripts/plot_coil_power.py outputs/coil_power
```

`input_config.json` preserves the complete inputs; `metadata.json` records materials, geometry-derived R/C/L, limits, timing, source hashes and approximation scope. `history.csv` is the main history. `refinement_history.csv` and `convergence.json`, when enabled, preserve the finer-step comparison. `final_field_map.csv` contains the final optional vacuum map.

The model uses one uniform conductor temperature, a thin-wire inductance estimate, coincident mean turn paths, and illustrative thermal conductance/exposed area. Real winding layers, leads, materials, core saturation, skin/proximity effects and hardware control dynamics need characterized inputs and additional models.
"""
    (destination/"README.md").write_text(text, encoding="utf-8")


def run_power_demo(config_path=None, output="outputs/coil_power"):
    """Execute, save and return metadata for the complete standalone coil demo."""
    config = _configuration(config_path)
    refinement = config["run"]["convergence_refinement"]
    if not isinstance(refinement, int) or isinstance(refinement, bool) or refinement < 1:
        raise ValueError("convergence_refinement must be an integer >= 1; 1 disables the extra run.")
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    input_text = json.dumps(config, indent=2, allow_nan=False)+"\n"
    (destination/"input_config.json").write_text(input_text, encoding="utf-8")
    rows, summary, derived = _simulate(config)
    _write_csv(destination/"history.csv", rows)
    convergence = {"executed": False}
    if refinement > 1:
        refined_rows, refined_summary, _ = _simulate(config, refinement)
        _write_csv(destination/"refinement_history.csv", refined_rows)
        fine_time = np.array([row["time_s"] for row in refined_rows])
        main_time = np.array([row["time_s"] for row in rows])
        comparisons = {}
        for name in ("current_A", "temperature_K", "probe_B_magnitude_T"):
            coarse = np.array([row[name] for row in rows])
            fine = np.array([row[name] for row in refined_rows])
            compared = np.interp(main_time, fine_time, fine)
            comparisons[name] = {
                "maximum_absolute_history_difference": float(np.max(np.abs(coarse-compared))),
                "maximum_history_difference_relative_to_peak": float(np.max(np.abs(coarse-compared))/max(float(np.max(np.abs(fine))), np.finfo(float).tiny)),
                "absolute_final_difference": float(abs(coarse[-1]-fine[-1])),
            }
        convergence = {
            "executed": True, "refinement_factor": refinement,
            "comparison_method": "All timestep bounds are divided by the refinement factor; saved fine history is linearly interpolated at coarse sample times.",
            "finer_case_is_not_an_exact_solution": True, "comparisons": comparisons,
            "refined_run": refined_summary,
        }
        (destination/"convergence.json").write_text(json.dumps(convergence, indent=2, allow_nan=False)+"\n", encoding="utf-8")

    if config["field_map"]["enabled"]:
        mapping = config["field_map"]
        if any(not isinstance(mapping[name], int) or mapping[name] < 2 for name in ("nr", "nz")):
            raise ValueError("Field-map grid dimensions must be integers >= 2.")
        r, z = np.meshgrid(np.linspace(mapping["r_min_m"], mapping["r_max_m"], mapping["nr"]),
                           np.linspace(mapping["z_min_m"], mapping["z_max_m"], mapping["nz"]), indexing="ij")
        positions = np.column_stack((r.ravel(), np.zeros(r.size), z.ravel()))
        unit_B, unit_A = CircularWinding(**config["winding"]).field_per_amp(positions)
        current = summary["current_final_A"]
        field_rows = [{"r_m": float(point[0]), "theta_rad": 0., "z_m": float(point[2]),
                       "B_r_T": float(current*magnetic[0]), "B_theta_T": float(current*magnetic[1]),
                       "B_z_T": float(current*magnetic[2]), "A_theta_T_m": float(current*potential[1]),
                       "B_magnitude_T": float(abs(current)*np.linalg.norm(magnetic))}
                      for point, magnetic, potential in zip(positions, unit_B, unit_A)]
        _write_csv(destination/"final_field_map.csv", field_rows)

    source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                     for name in ("power_demo.py", "power.py", "windings.py")}
    metadata = {
        "model": "closed_circular_winding_bounded_power_and_lumped_thermal_reference",
        "configuration": config, "derived_geometry_and_material_values": derived, "run": summary,
        "convergence": convergence, "output_directory": str(destination.resolve()),
        "energy_convention": "One lumped total L includes estimated external and internal self inductance plus specified external L. Actual B/A maps are diagnostic and their field energy is not added again.",
        "time_convention": "Current, temperature, resistance and B/A are at row time_s. Voltage, powers and inductive E are midpoint quantities of the last accepted substep. Initial row is the pre-energization state.",
        "timestepping": "Initial small steps resolve the RL rise. Every later step remains <= electrical_resolution_fraction*L/[R(T)+controller_slope_bound]. With fraction<=1 this avoids sign-alternating implicit-midpoint relaxation; no unresolved CN ringing is presented as a physical oscillation.",
        "source_sha256": source_hashes,
        "input_sha256": hashlib.sha256(input_text.encode()).hexdigest(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "scipy": scipy.__version__},
        "limits": [
            "Illustrative geometry and copper-like constant material parameters; no measured device or winding-pack model.",
            "All turns share one mean circular path for the vacuum field; conductor length counts 200 individual turn paths in the default configuration.",
            "Thin-wire self-inductance is an explicit approximation; leads are represented only by the specified external L.",
            "One uniform conductor temperature; thermal conductance and radiating area are illustrative boundary inputs.",
            "Temperature affects resistance, actual constrained current, and therefore the Biot-Savart field. There is no fitted B-temperature multiplier.",
            "Power mode is nominal voltage with a positive midpoint-input-power ceiling, not unlimited or exact constant-power regulation.",
            "No plasma, iron, saturation, hysteresis, skin/proximity effect, or magnetic field solved from plasma currents in this standalone demonstration.",
            "The current/power caps constrain the numerical step endpoints and midpoint as documented; switching waveforms and detailed hardware protection are not resolved.",
            "Execution timing is measured on the recorded host, not an M1 or GPU benchmark.",
        ],
    }
    (destination/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    _write_run_readme(destination, metadata)
    return metadata
