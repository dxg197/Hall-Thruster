"""Nonlinear two-node thermal model and constant-voltage/current coil circuit.

Wall heat is an EXTERNAL forcing, not obtained from a plasma-wall/sheath solve.
Standalone long thermal runs hold that forcing (or configured waveform) fixed;
they do not silently extrapolate a microsecond plasma transient to steady state.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from .constants import STEFAN_BOLTZMANN_W_M2_K4 as SIGMA
from .flow import mass_flow
from .fields import magnetic_peak


def resistance(config, temperature_K):
    c = config.circuit
    r = c.resistance_ref_ohm * (1 + c.alpha_per_K * (temperature_K-c.resistance_reference_K))
    if r <= 0:
        raise ValueError("Linear coil resistance became nonpositive; material law outside domain")
    return r


def initial_solid_state(config):
    # [Tw, Tc, I, cumulative external wall heat, supply work, Joule heat,
    #  radiation to environment, conduction to sink, wall->coil heat]
    return np.array([config.thermal.initial_wall_temperature_K,
                     config.thermal.initial_coil_temperature_K,
                     config.circuit.initial_current_A, 0, 0, 0, 0, 0, 0], dtype=float)


def solid_rhs(config, time_s, state):
    th, c = config.thermal, config.circuit
    tw, tc, current = state[:3]
    if tw <= 0 or tc <= 0:
        raise FloatingPointError("Nonpositive solid absolute temperature")
    r = resistance(config, tc)
    drive_voltage = c.voltage_V if c.mode == "voltage" else current * r
    di = (drive_voltage-current*r)/c.inductance_H if c.mode == "voltage" else 0.0
    wall_heat = th.wall_heat_W
    if th.wall_heat_tracks_flow:
        wall_heat *= mass_flow(config, time_s) / config.flow.mass_flow_kg_s
    rad_w = th.wall_emissivity * SIGMA * th.wall_area_m2 * (tw**4-th.sink_temperature_K**4)
    rad_c = th.coil_emissivity * SIGMA * th.coil_area_m2 * (tc**4-th.sink_temperature_K**4)
    cond_w = th.wall_conductance_W_K*(tw-th.sink_temperature_K)
    cond_c = th.coil_conductance_W_K*(tc-th.sink_temperature_K)
    coupling = th.wall_coil_conductance_W_K*(tw-tc)
    joule = current*current*r
    dtw = (wall_heat-rad_w-cond_w-coupling)/th.wall_capacity_J_K
    dtc = (joule-rad_c-cond_c+coupling)/th.coil_capacity_J_K
    return np.array([dtw, dtc, di, wall_heat, drive_voltage*current, joule,
                     rad_w+rad_c, cond_w+cond_c, coupling])


def advance_solid(config, time_s, state, dt_s):
    """RK4 step for plasma microsteps; reject unresolved coil time scales."""
    electrical_tau = config.circuit.inductance_H / resistance(config, state[1])
    if config.circuit.mode == "voltage" and dt_s > 0.25*electrical_tau:
        raise ValueError("Thermal/circuit RK step too large; use run_thermal_transient for long transients")
    k1 = solid_rhs(config, time_s, state)
    k2 = solid_rhs(config, time_s+dt_s/2, state+dt_s*k1/2)
    k3 = solid_rhs(config, time_s+dt_s/2, state+dt_s*k2/2)
    k4 = solid_rhs(config, time_s+dt_s, state+dt_s*k3)
    result = state + dt_s*(k1+2*k2+2*k3+k4)/6
    if not np.all(np.isfinite(result)) or np.any(result[:2] <= 0):
        raise FloatingPointError("Invalid solid state")
    return result


def solid_diagnostics(config, state):
    th, c = config.thermal, config.circuit
    tw, tc, current, heat, supply, joule, radiation, conduction, coupling = state
    dthermal = th.wall_capacity_J_K*(tw-th.initial_wall_temperature_K) + th.coil_capacity_J_K*(tc-th.initial_coil_temperature_K)
    dmagnetic = 0.5*c.inductance_H*(current**2-c.initial_current_A**2)
    r = resistance(config, tc)
    voltage = c.voltage_V if c.mode == "voltage" else current*r
    return {"wall_temperature_K": float(tw), "coil_temperature_K": float(tc),
            "coil_current_A": float(current), "coil_resistance_ohm": float(r),
            "coil_supply_voltage_V": float(voltage), "coil_joule_power_W": float(current**2*r),
            "B_peak_proxy_T": magnetic_peak(config, current, tc),
            "external_wall_heat_J": float(heat), "coil_supply_work_J": float(supply),
            "coil_joule_heat_J": float(joule), "radiation_to_environment_J": float(radiation),
            "conduction_to_sink_J": float(conduction), "wall_to_coil_heat_J": float(coupling),
            "solid_thermal_energy_residual_J": float(dthermal-(heat+joule-radiation-conduction)),
            "solid_and_circuit_energy_residual_J": float(dthermal+dmagnetic-(heat+supply-radiation-conduction))}


def run_thermal_transient(config, duration_s=30.0, samples=301):
    """Long thermal/circuit transient; no plasma solve is performed here."""
    config.validate()
    if duration_s <= 0 or samples < 2:
        raise ValueError("Positive duration and at least two samples required")
    times = np.linspace(0, duration_s, samples)
    # Radau accommodates millisecond RL and seconds-long solid time scales.
    # Limit steps to resolve any configured heat waveform rather than alias it.
    heat_frequency = config.flow.modulation_frequency_Hz if config.thermal.wall_heat_tracks_flow and config.flow.modulation_fraction else 0.0
    max_step = 1/(20*heat_frequency) if heat_frequency else np.inf
    boundaries = [0.0, duration_s]
    step = config.flow.step_time_s
    if config.thermal.wall_heat_tracks_flow and step is not None and 0 < step < duration_s:
        boundaries.insert(1, step)
    state = initial_solid_state(config)
    columns = np.empty((len(state), len(times)))
    columns[:, 0] = state
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        solution = solve_ivp(lambda t, y: solid_rhs(config, t, y), (start, stop), state,
                             method="Radau", rtol=1e-8, atol=1e-10, dense_output=True, max_step=max_step)
        if not solution.success:
            raise RuntimeError(solution.message)
        mask = (times > start) & (times <= stop)
        columns[:, mask] = solution.sol(times[mask])
        state = solution.y[:, -1]
    history = {"time_s": times}
    for j in range(len(times)):
        for key, value in solid_diagnostics(config, columns[:, j]).items():
            if key not in history:
                history[key] = np.empty(len(times))
            history[key][j] = value
    return history
