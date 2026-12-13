"""Bounded winding power supply and implicit midpoint circuit/thermal component.

The supply is an ideal bidirectional voltage converter with explicit voltage,
current, and optional positive midpoint-input-power limits. Current mode is a finite-gain
proportional controller with optional resistive feedforward, not an unlimited
ideal current source. Negative terminal power is explicitly reported as energy
returned to the source. Real controller bandwidth, switching, protection loads,
material curves, and winding pack geometry require measured device inputs.

Energy conventions MUST be chosen by the caller:
* lumped_total: L contains all modeled self/mutual plus unresolved inductance;
  0.5*L*I^2 is counted ONCE. A modeled-field L is only a diagnostic subset.
* unresolved_port: L contains only inductance outside a resolved field solve;
  supplied external linkage contains the resolved coil AND plasma linkage.
  Add that field solver's energy separately, never its L a second time.

The standalone midpoint routine accepts a known linkage change. A fully coupled
Maxwell port should instead use select_drive_voltage with its implicit response
I_mid=a*V+b, so the resolved self linkage is solved together with the circuit.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8


class PowerLimitError(RuntimeError):
    """No supply voltage can satisfy the declared simultaneous constraints."""


@dataclass(frozen=True)
class CircuitState:
    current_A: float
    temperature_K: float
    thermal_roundoff_J: float = 0.0

    def __post_init__(self):
        if not all(np.isfinite(value) for value in (self.current_A, self.temperature_K, self.thermal_roundoff_J)):
            raise ValueError("Circuit state must be finite.")
        if self.temperature_K <= 0:
            raise ValueError("Absolute winding temperature must be positive.")


@dataclass(frozen=True)
class PowerDrive:
    mode: str = "voltage"
    voltage_V: float = 0.0
    current_setpoint_A: float = 0.0
    max_voltage_V: float = 100.0
    max_current_A: float = 100.0
    power_limit_W: float | None = None
    current_controller_gain_ohm: float = 1.0

    def __post_init__(self):
        if self.mode not in ("voltage", "current", "power"):
            raise ValueError("Drive mode must be voltage, current, or power (power-limited voltage).")
        if not all(np.isfinite(v) for v in (self.voltage_V, self.current_setpoint_A,
                                             self.max_voltage_V, self.max_current_A,
                                             self.current_controller_gain_ohm)):
            raise ValueError("Drive parameters must be finite.")
        if self.max_voltage_V <= 0 or self.max_current_A <= 0 or self.current_controller_gain_ohm <= 0:
            raise ValueError("Voltage/current caps and current-controller gain must be positive.")
        if self.power_limit_W is not None and (not np.isfinite(self.power_limit_W) or self.power_limit_W < 0):
            raise ValueError("Positive-input-power cap must be finite and nonnegative.")
        if self.mode == "power" and self.power_limit_W is None:
            raise ValueError("Power-limited voltage mode requires power_limit_W and a nominal voltage_V.")


def select_drive_voltage(drive, *, current_response_A_per_V, current_offset_A,
                         previous_current_A, resistance_mid_ohm=None):
    """Choose feasible V for an implicit passive response I_mid=a*V+b.

    Returns (V, info). Constraints include |V|<=Vmax, |I_mid|<=Imax,
    |I_end|=|2*I_mid-I_previous|<=Imax, and V*I_mid<=Pmax when provided.
    The power inequality is solved as a quadratic in V; there is no P/I
    startup division. Regenerated power (V*I_mid<0) is reported separately.

    Voltage and power modes request voltage_V before limits. Current mode uses
    V = voltage_V + R_mid*I_set + Kp*(I_set-I_mid), with the R feedforward omitted
    if resistance_mid_ohm is None. A finite-gain offset is therefore possible
    without feedforward or with an external back EMF. The gain is in ohms.

    Initial current may be nonzero but must already satisfy its declared cap.
    An infeasible response/constraint intersection raises rather than clipping
    current and discarding inductive energy. A physical protection model would
    need an explicit alternative path for that energy.
    """
    if not isinstance(drive, PowerDrive):
        raise TypeError("drive must be PowerDrive.")
    a, b, previous = (float(current_response_A_per_V), float(current_offset_A), float(previous_current_A))
    if not all(np.isfinite(value) for value in (a, b, previous)) or a <= 0:
        raise ValueError("Require finite response coefficients and positive dI_mid/dV.")
    if resistance_mid_ohm is not None and (not np.isfinite(resistance_mid_ohm) or resistance_mid_ohm < 0):
        raise ValueError("Optional midpoint resistance must be nonnegative and finite.")
    current_tolerance = 64*np.finfo(float).eps*max(drive.max_current_A, abs(previous))
    if abs(previous) > drive.max_current_A+current_tolerance:
        raise PowerLimitError("Initial current already exceeds max_current_A; specify a consistent pre-energized state or a protection model.")

    lower, upper = -drive.max_voltage_V, drive.max_voltage_V
    # Both midpoint and endpoint bounds are explicit, even though the midpoint
    # bound follows from bounded endpoints for an exactly linear-in-time step.
    lower = max(lower, (-drive.max_current_A-b)/a, ((previous-drive.max_current_A)/2-b)/a)
    upper = min(upper, (drive.max_current_A-b)/a, ((previous+drive.max_current_A)/2-b)/a)
    if drive.power_limit_W is not None:
        power_cap = drive.power_limit_W
        root = np.hypot(b, 2*np.sqrt(a*power_cap))
        q = -0.5*(b+np.copysign(root, b))
        if q == 0:
            power_lower = power_upper = 0.0
        else:
            power_lower, power_upper = sorted((q/a, -power_cap/q))
        lower, upper = max(lower, power_lower), min(upper, power_upper)
    voltage_tolerance = 64*np.finfo(float).eps*max(drive.max_voltage_V, abs(lower), abs(upper))
    if lower > upper+voltage_tolerance:
        raise PowerLimitError("No voltage satisfies current, voltage, and input-power limits for the implicit field/circuit response.")
    if lower > upper:
        lower = upper = 0.5*(lower+upper)
    if drive.mode == "current":
        gain = drive.current_controller_gain_ohm
        feedforward = drive.voltage_V
        if resistance_mid_ohm is not None:
            feedforward += resistance_mid_ohm*drive.current_setpoint_A
        requested = (feedforward+gain*(drive.current_setpoint_A-b))/(1+gain*a)
    else:
        requested = drive.voltage_V
    voltage = float(np.clip(requested, lower, upper))
    midpoint = a*voltage+b
    endpoint = 2*midpoint-previous
    power = voltage*midpoint
    active = []
    if abs(voltage) >= drive.max_voltage_V-voltage_tolerance:
        active.append("voltage")
    if max(abs(midpoint), abs(endpoint)) >= drive.max_current_A-current_tolerance:
        active.append("current")
    if drive.power_limit_W is not None:
        power_tolerance = 128*np.finfo(float).eps*max(1.0, drive.power_limit_W, abs(power))
        if power >= drive.power_limit_W-power_tolerance:
            active.append("positive_input_power")
        if power > drive.power_limit_W+power_tolerance:
            raise PowerLimitError("Selected voltage violates input-power limit beyond roundoff.")
    if max(abs(midpoint), abs(endpoint)) > drive.max_current_A+current_tolerance:
        raise PowerLimitError("Selected voltage violates current limit beyond roundoff.")
    info = {
        "mode": drive.mode, "requested_unlimited_voltage_V": float(requested),
        "voltage_V": voltage, "current_mid_A": float(midpoint), "current_end_A": float(endpoint),
        "input_power_W": float(power), "regenerated_power_W": float(max(-power, 0.0)),
        "active_limits": tuple(active), "limited": bool(abs(voltage-requested) > voltage_tolerance),
        "feasible_voltage_interval_V": (float(lower), float(upper)),
        "power_limit_scope": "positive midpoint terminal input power; bidirectional regeneration is reported separately",
    }
    return voltage, info


@dataclass(frozen=True)
class PowerStep:
    state: CircuitState
    voltage_V: float
    current_mid_A: float
    resistance_mid_ohm: float
    input_power_W: float
    regenerated_power_W: float
    joule_power_W: float
    environment_loss_power_W: float
    input_energy_J: float
    joule_energy_J: float
    magnetic_energy_change_J: float
    thermal_energy_change_J: float
    environment_loss_J: float
    work_to_external_flux_J: float
    electrical_residual_J: float
    thermal_residual_J: float
    energy_residual_J: float
    thermal_solve_residual_J: float
    modeled_field_energy_change_J: float | None
    unresolved_lumped_energy_change_J: float
    drive_info: dict
    inductance_convention: str

    @property
    def current_A(self):
        return self.state.current_A

    @property
    def temperature_K(self):
        return self.state.temperature_K


def midpoint_power_step(state, drive, dt_s, *, total_inductance_H,
                         resistance_ref_ohm, temperature_coefficient_per_K,
                         reference_temperature_K, heat_capacity_J_K,
                         ambient_temperature_K=293.15, thermal_conductance_W_K=0.0,
                         emissivity=0.0, radiating_area_m2=0.0,
                         delta_external_flux_Wb_turn=0.0,
                         modeled_field_inductance_H=None,
                         inductance_convention="lumped_total"):
    """Coupled implicit-midpoint RL, winding-temperature and supply update.

    L*(I1-I0) + dt*R(Tmid)*Imid + delta_external_flux = dt*Vmid.
    C*(T1-T0) = dt*(Imid^2*R(Tmid)-G*(Tmid-Tenv)
                    -eps*sigma*A*(Tmid^4-Tenv^4)), with compensated roundoff.

    External linkage is Wb-turn, including its sign and winding polarity. Its
    work is Imid*delta_external_flux. In lumped_total mode it normally means
    plasma/external linkage, excluding the self linkage already in L. In
    unresolved_port mode it means ALL linkage represented by the resolved
    field solver; supplied L then contains only the remaining lumped elements.

    modeled_field_inductance_H is only a subset diagnostic in lumped_total
    mode; it is never added to L or to the total energy. The thermal remainder
    preserves heat too small to change a floating-point temperature in one
    plasma time step. It is part of stored thermal energy, not a loss term.
    """
    if not isinstance(state, CircuitState) or not isinstance(drive, PowerDrive):
        raise TypeError("state and drive must be CircuitState and PowerDrive.")
    values = (dt_s, total_inductance_H, resistance_ref_ohm, temperature_coefficient_per_K,
              reference_temperature_K, heat_capacity_J_K, ambient_temperature_K,
              thermal_conductance_W_K, emissivity, radiating_area_m2, delta_external_flux_Wb_turn)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Circuit, material, and thermal parameters must be finite.")
    if (dt_s <= 0 or total_inductance_H <= 0 or heat_capacity_J_K <= 0
            or reference_temperature_K <= 0 or ambient_temperature_K <= 0):
        raise ValueError("dt, lumped inductance, heat capacity, and absolute temperatures must be positive.")
    if min(resistance_ref_ohm, temperature_coefficient_per_K, thermal_conductance_W_K, radiating_area_m2) < 0 or not 0 <= emissivity <= 1:
        raise ValueError("R, alpha, thermal conductance and area must be nonnegative; emissivity must be in [0,1].")
    if inductance_convention not in ("lumped_total", "unresolved_port"):
        raise ValueError("Choose an explicit supported inductance energy convention.")
    if modeled_field_inductance_H is not None:
        if not np.isfinite(modeled_field_inductance_H) or not 0 <= modeled_field_inductance_H <= total_inductance_H:
            raise ValueError("Modeled-field inductance must be a nonnegative subset of the lumped total.")
        if inductance_convention == "unresolved_port" and modeled_field_inductance_H != 0:
            raise ValueError("Resolved self-field inductance must not also be counted in unresolved lumped L.")
    old_temperature, old_current = state.temperature_K, state.current_A
    external_emf = delta_external_flux_Wb_turn/dt_s
    coefficient = 2*total_inductance_H/dt_s

    def evaluate(delta_temperature):
        midpoint_temperature = old_temperature+delta_temperature/2
        if old_temperature+delta_temperature <= 0 or midpoint_temperature <= 0:
            raise ValueError("Thermal midpoint step reaches a nonpositive absolute temperature; reduce dt.")
        resistance = resistance_ref_ohm*(1+temperature_coefficient_per_K*(midpoint_temperature-reference_temperature_K))
        if resistance < 0 or not np.isfinite(resistance):
            raise ValueError("Temperature leaves the positive-resistance material-law domain.")
        a = 1/(coefficient+resistance)
        b = (coefficient*old_current-external_emf)*a
        voltage, drive_info = select_drive_voltage(
            drive, current_response_A_per_V=a, current_offset_A=b,
            previous_current_A=old_current, resistance_mid_ohm=resistance)
        current_mid = drive_info["current_mid_A"]
        joule_power = current_mid*current_mid*resistance
        environment_power = (thermal_conductance_W_K*(midpoint_temperature-ambient_temperature_K)
                             +emissivity*STEFAN_BOLTZMANN_W_M2_K4*radiating_area_m2
                             *(midpoint_temperature**4-ambient_temperature_K**4))
        heat = dt_s*(joule_power-environment_power)
        residual = heat_capacity_J_K*delta_temperature-heat-state.thermal_roundoff_J
        return residual, voltage, drive_info, resistance, joule_power, environment_power, heat

    at_zero = evaluate(0.0)
    f_zero = at_zero[0]
    if f_zero == 0:
        delta_temperature = 0.0
    else:
        # Solve for the increment, rather than absolute T, so small heat inputs
        # remain representable even on the very short plasma time scale.
        trial = -2*f_zero/heat_capacity_J_K
        minimum_delta = -old_temperature+32*np.finfo(float).eps*old_temperature
        if temperature_coefficient_per_K > 0 and resistance_ref_ohm > 0:
            zero_resistance_temperature = reference_temperature_K-1/temperature_coefficient_per_K
            minimum_delta = max(minimum_delta, 2*(zero_resistance_temperature-old_temperature)
                                +32*np.finfo(float).eps*old_temperature)
        trial = max(trial, minimum_delta)
        if trial == 0:
            trial = np.copysign(np.finfo(float).tiny, -f_zero)
        for _ in range(80):
            f_trial = evaluate(trial)[0]
            if np.signbit(f_trial) != np.signbit(f_zero) or f_trial == 0:
                lower, upper = sorted((0.0, trial))
                delta_temperature = brentq(lambda value: evaluate(value)[0], lower, upper,
                                            xtol=np.finfo(float).tiny, rtol=8*np.finfo(float).eps,
                                            maxiter=150)
                break
            next_trial = max(2*trial, minimum_delta)
            if next_trial == trial or not np.isfinite(next_trial):
                raise RuntimeError("Could not bracket a physical thermal midpoint; reduce dt or revise material/cooling inputs.")
            trial = next_trial
        else:
            raise RuntimeError("Thermal midpoint failed to bracket a finite solution.")

    thermal_solve_residual, voltage, drive_info, resistance, joule_power, environment_power, heat = evaluate(delta_temperature)
    new_temperature = old_temperature+delta_temperature
    represented_heat = heat_capacity_J_K*(new_temperature-old_temperature)
    remainder = state.thermal_roundoff_J+heat-represented_heat
    new_current = drive_info["current_end_A"]
    new_state = CircuitState(float(new_current), float(new_temperature), float(remainder))
    midpoint_current = drive_info["current_mid_A"]
    input_energy = voltage*midpoint_current*dt_s
    joule_energy = joule_power*dt_s
    environment_energy = environment_power*dt_s
    # Factored square difference preserves small increments at a pre-energized I.
    delta_magnetic = 0.5*total_inductance_H*(new_current-old_current)*(new_current+old_current)
    delta_thermal = represented_heat+remainder-state.thermal_roundoff_J
    external_work = midpoint_current*delta_external_flux_Wb_turn
    electrical_residual = input_energy-delta_magnetic-joule_energy-external_work
    thermal_residual = joule_energy-delta_thermal-environment_energy
    total_residual = input_energy-delta_magnetic-delta_thermal-environment_energy-external_work
    modeled_change = (None if modeled_field_inductance_H is None else
                      delta_magnetic*modeled_field_inductance_H/total_inductance_H)
    unresolved_change = delta_magnetic-(modeled_change or 0.0)
    return PowerStep(new_state, float(voltage), float(midpoint_current), float(resistance),
                     float(voltage*midpoint_current), float(max(-voltage*midpoint_current, 0.0)),
                     float(joule_power), float(environment_power), float(input_energy),
                     float(joule_energy), float(delta_magnetic), float(delta_thermal),
                     float(environment_energy), float(external_work), float(electrical_residual),
                     float(thermal_residual), float(total_residual), float(thermal_solve_residual),
                     None if modeled_change is None else float(modeled_change),
                     float(unresolved_change), drive_info, inductance_convention)
