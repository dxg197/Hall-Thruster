"""Directed neutral inflow surrogate with an exactly specified nuclei mass flow."""
from __future__ import annotations
import math
from .constants import BOLTZMANN_J_K, XENON_ATOM_MASS_KG


def mass_flow(config, time_s: float) -> float:
    f = config.flow
    multiplier = 1 + f.modulation_fraction * math.sin(2 * math.pi * f.modulation_frequency_Hz * time_s)
    if f.step_time_s is not None and time_s >= f.step_time_s:
        multiplier *= 1 + f.step_fraction
    return f.mass_flow_kg_s * multiplier


def neutral_temperature(config, wall_temperature_K: float) -> float:
    f = config.flow
    return (1 - f.accommodation_to_wall) * f.gas_temperature_K + f.accommodation_to_wall * wall_temperature_K


def neutral_speed(config, wall_temperature_K: float) -> float:
    """Maxwellian mean speed used as a directed axial speed approximation.

    This is NOT a half-range Maxwellian injector and is not a DSMC model.
    The inlet density compensates changes in this speed at fixed mass flow.
    """
    temp = neutral_temperature(config, wall_temperature_K)
    if temp <= 0:
        raise ValueError("Neutral temperature must be positive")
    return math.sqrt(8 * BOLTZMANN_J_K * temp / (math.pi * XENON_ATOM_MASS_KG))


def inlet_fluxes(config, time_s: float, wall_temperature_K: float):
    nuclei_flux = mass_flow(config, time_s) / (XENON_ATOM_MASS_KG * config.geometry.area_m2)
    fi = config.plasma.ion_injection_fraction
    un = neutral_speed(config, wall_temperature_K)
    return {"neutral_number_flux_m2_s": (1-fi) * nuclei_flux,
            "ion_number_flux_m2_s": fi * nuclei_flux,
            "neutral_inlet_density_m3": (1-fi) * nuclei_flux / un,
            "neutral_speed_m_s": un,
            "ion_speed_m_s": config.plasma.ion_inlet_speed_m_s}
