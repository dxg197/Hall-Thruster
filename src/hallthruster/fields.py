"""Prescribed axial E/Te and magnetic-circuit proxy; mobility is diagnostic only."""
from __future__ import annotations
import numpy as np
from .constants import ELEMENTARY_CHARGE_C as QE, ELECTRON_MASS_KG as ME


def prescribed_profiles(config):
    g, p = config.geometry, config.plasma
    dx = g.length_m / g.cells
    if p.field_width_fraction*g.length_m < 0.5*dx:
        raise ValueError("Prescribed field width is smaller than half a cell; increase cells or broaden the field")
    x = (np.arange(g.cells) + 0.5) * dx
    shape = np.exp(-0.5 * ((x / g.length_m - p.field_peak_fraction) / p.field_width_fraction)**2)
    if not np.all(np.isfinite(shape)) or shape.sum() <= 0:
        raise ValueError("Prescribed field profile is unresolved or nonfinite")
    electric = p.discharge_voltage_V * shape / (shape.sum() * dx)
    temperature = p.Te_floor_eV + (p.Te_peak_eV - p.Te_floor_eV) * shape
    # Discrete edge potential exactly spans the requested discharge voltage.
    potential_edges = p.discharge_voltage_V - np.concatenate(([0.0], np.cumsum(electric) * dx))
    return x, electric, temperature, shape, potential_edges


def magnetic_peak(config, current_A: float, coil_temperature_K: float) -> float:
    """Tanh saturation and thermal sensitivity proxy, NOT a B-H/FEM solution."""
    m = config.magnetic
    scale = np.tanh(current_A/m.saturation_current_A) / np.tanh(m.current_reference_A/m.saturation_current_A)
    temperature_factor = np.exp(-m.core_temp_coefficient_per_K * (coil_temperature_K - m.reference_temperature_K))
    return float(m.B_reference_T * scale * temperature_factor)


def crossfield_mobility(config, B_T, neutral_density_m3, temperature_eV):
    """Positive Drude cross-field mobility [m2/(V s)], illustrative collisions.

    This does not calculate current continuity, electron pressure, an EEDF,
    a self-consistent electron energy equation, or anomalous transport physics.
    """
    B = np.asarray(B_T)
    nn = np.asarray(neutral_density_m3)
    te = np.asarray(temperature_eV)
    if np.any(~np.isfinite(B)) or np.any(~np.isfinite(nn)) or np.any(~np.isfinite(te)) or np.any(nn < 0) or np.any(te <= 0):
        raise ValueError("Mobility diagnostic requires finite B, nonnegative neutral density, and positive Te")
    omega = QE * np.abs(B) / ME
    electron_speed = np.sqrt(8 * QE * te / (np.pi * ME))
    nu = nn * config.plasma.synthetic_momentum_cross_section_m2 * electron_speed
    nu = nu + config.plasma.anomalous_collision_factor * omega
    denominator = nu**2 + omega**2
    if np.any(denominator == 0):
        raise ValueError("Steady drift mobility is undefined when both collision frequency and B vanish")
    mu = QE*nu/(ME*denominator)
    return mu, nu, omega
