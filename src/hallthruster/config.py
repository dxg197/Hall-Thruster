"""Typed configuration, strict key checking, and physical unit checks.

All values are SI except names ending _eV. Material properties and synthetic
rates in the defaults are pedagogical inputs, not a characterized thruster.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass
class Geometry:
    length_m: float = 0.03
    inner_radius_m: float = 0.04
    outer_radius_m: float = 0.05
    cells: int = 64

    @property
    def area_m2(self) -> float:
        return math.pi * (self.outer_radius_m**2 - self.inner_radius_m**2)


@dataclass
class Plasma:
    discharge_voltage_V: float = 300.0
    Te_peak_eV: float = 20.0
    Te_floor_eV: float = 3.0
    field_peak_fraction: float = 0.75
    field_width_fraction: float = 0.20
    initial_ion_density_m3: float = 1e16
    ion_injection_fraction: float = 0.001
    ion_inlet_speed_m_s: float = 500.0
    rate_model: str = "synthetic_demo"
    rate_table: str | None = None
    synthetic_rate_prefactor_m3_s: float = 2e-13
    synthetic_threshold_eV: float = 12.13
    ionization_energy_eV: float = 12.13
    synthetic_momentum_cross_section_m2: float = 5e-19
    anomalous_collision_factor: float = 0.0625


@dataclass
class Flow:
    mass_flow_kg_s: float = 5e-6
    gas_temperature_K: float = 400.0
    accommodation_to_wall: float = 0.3
    modulation_fraction: float = 0.0
    modulation_frequency_Hz: float = 10000.0
    step_time_s: float | None = None
    step_fraction: float = 0.0


@dataclass
class Magnetic:
    B_reference_T: float = 0.020
    current_reference_A: float = 2.0
    saturation_current_A: float = 8.0
    core_temp_coefficient_per_K: float = 0.0005
    reference_temperature_K: float = 293.15


@dataclass
class Thermal:
    wall_heat_W: float = 250.0
    wall_heat_tracks_flow: bool = False
    wall_capacity_J_K: float = 250.0
    coil_capacity_J_K: float = 200.0
    wall_conductance_W_K: float = 0.3
    coil_conductance_W_K: float = 0.4
    wall_coil_conductance_W_K: float = 0.1
    wall_area_m2: float = 0.025
    coil_area_m2: float = 0.01
    wall_emissivity: float = 0.8
    coil_emissivity: float = 0.6
    sink_temperature_K: float = 293.15
    initial_wall_temperature_K: float = 500.0
    initial_coil_temperature_K: float = 350.0


@dataclass
class Circuit:
    mode: str = "voltage"
    resistance_ref_ohm: float = 8.0
    resistance_reference_K: float = 293.15
    alpha_per_K: float = 0.00393
    inductance_H: float = 0.05
    voltage_V: float = 20.0
    current_A: float = 2.0
    initial_current_A: float = 2.0


@dataclass
class Run:
    duration_s: float = 2e-4
    max_step_s: float = 5e-8
    cfl: float = 0.4
    output_interval_s: float = 1e-6
    max_steps: int = 2000000


@dataclass
class Config:
    geometry: Geometry = field(default_factory=Geometry)
    plasma: Plasma = field(default_factory=Plasma)
    flow: Flow = field(default_factory=Flow)
    magnetic: Magnetic = field(default_factory=Magnetic)
    thermal: Thermal = field(default_factory=Thermal)
    circuit: Circuit = field(default_factory=Circuit)
    run: Run = field(default_factory=Run)

    def to_dict(self):
        return asdict(self)

    def validate(self) -> "Config":
        for group_name, group in self.__dict__.items():
            for item in fields(group):
                value = getattr(group, item.name)
                if isinstance(value, (float, int)) and not math.isfinite(value):
                    raise ValueError(f"{group_name}.{item.name} must be finite")
        g, p, f, m, th, c, r = (self.geometry, self.plasma, self.flow, self.magnetic, self.thermal, self.circuit, self.run)
        if not isinstance(g.cells, int) or isinstance(g.cells, bool) or g.cells < 4:
            raise ValueError("geometry.cells must be an integer >= 4")
        if not 0 < g.inner_radius_m < g.outer_radius_m or g.length_m <= 0:
            raise ValueError("Require 0 < inner radius < outer radius and positive channel length")
        positive = {
            "plasma.Te_peak_eV": p.Te_peak_eV, "plasma.Te_floor_eV": p.Te_floor_eV,
            "plasma.ionization_energy_eV": p.ionization_energy_eV,
            "plasma.field_width_fraction": p.field_width_fraction,
            "plasma.initial_ion_density_m3": p.initial_ion_density_m3,
            "plasma.ion_inlet_speed_m_s": p.ion_inlet_speed_m_s,
            "flow.mass_flow_kg_s": f.mass_flow_kg_s, "flow.gas_temperature_K": f.gas_temperature_K,
            "magnetic.current_reference_A": m.current_reference_A,
            "magnetic.saturation_current_A": m.saturation_current_A,
            "thermal.wall_capacity_J_K": th.wall_capacity_J_K,
            "thermal.coil_capacity_J_K": th.coil_capacity_J_K,
            "thermal.sink_temperature_K": th.sink_temperature_K,
            "thermal.initial_wall_temperature_K": th.initial_wall_temperature_K,
            "thermal.initial_coil_temperature_K": th.initial_coil_temperature_K,
            "circuit.resistance_ref_ohm": c.resistance_ref_ohm,
            "circuit.resistance_reference_K": c.resistance_reference_K,
            "circuit.inductance_H": c.inductance_H,
            "run.duration_s": r.duration_s, "run.max_step_s": r.max_step_s,
            "run.output_interval_s": r.output_interval_s,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < r.cfl <= 0.8:
            raise ValueError("run.cfl must be in (0, 0.8]")
        if not isinstance(r.max_steps, int) or r.max_steps < 1:
            raise ValueError("run.max_steps must be a positive integer")
        if p.discharge_voltage_V < 0 or p.Te_peak_eV < p.Te_floor_eV:
            raise ValueError("Require nonnegative voltage and Te_peak >= Te_floor")
        if not 0 <= p.field_peak_fraction <= 1 or not 0 <= p.ion_injection_fraction < 1:
            raise ValueError("Field peak fraction must lie in [0,1], ion injection fraction in [0,1)")
        if not 0 <= f.accommodation_to_wall <= 1 or not 0 <= f.modulation_fraction < 1:
            raise ValueError("Accommodation must lie in [0,1]; modulation fraction in [0,1)")
        if f.modulation_frequency_Hz < 0 or f.step_fraction <= -1 or (f.step_time_s is not None and f.step_time_s < 0):
            raise ValueError("Invalid flow frequency, step time, or step fraction")
        if p.rate_model not in {"synthetic_demo", "table"}:
            raise ValueError("Only synthetic_demo and table rates are implemented")
        if p.rate_model == "table" and not p.rate_table:
            raise ValueError("A rate_table path is required for table rates")
        nonnegative = {
            "synthetic rate": p.synthetic_rate_prefactor_m3_s,
            "synthetic threshold": p.synthetic_threshold_eV,
            "momentum cross section": p.synthetic_momentum_cross_section_m2,
            "anomalous factor": p.anomalous_collision_factor,
            "B reference": m.B_reference_T, "core temperature coefficient": m.core_temp_coefficient_per_K,
            "wall heat": th.wall_heat_W, "wall conductance": th.wall_conductance_W_K,
            "coil conductance": th.coil_conductance_W_K, "wall-coil conductance": th.wall_coil_conductance_W_K,
            "wall area": th.wall_area_m2, "coil area": th.coil_area_m2,
            "coil voltage": c.voltage_V, "coil current": c.current_A,
            "initial coil current": c.initial_current_A, "resistivity coefficient": c.alpha_per_K,
        }
        for name, value in nonnegative.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
        if any(not 0 <= v <= 1 for v in (th.wall_emissivity, th.coil_emissivity)):
            raise ValueError("Emissivities must lie in [0,1]")
        if c.mode not in {"voltage", "current"}:
            raise ValueError("Circuit mode must be voltage or current")
        if c.mode == "current" and c.initial_current_A != c.current_A:
            raise ValueError("Constant current mode requires initial_current_A == current_A; ideal jumps are unsupported")
        for temp in (th.initial_coil_temperature_K, th.sink_temperature_K):
            if 1 + c.alpha_per_K * (temp - c.resistance_reference_K) <= 0:
                raise ValueError("The linear resistance law is nonpositive in the requested temperature range")
        return self


def config_from_dict(data: dict) -> Config:
    groups = {"geometry": Geometry, "plasma": Plasma, "flow": Flow, "magnetic": Magnetic,
              "thermal": Thermal, "circuit": Circuit, "run": Run}
    unknown = set(data) - set(groups)
    if unknown:
        raise ValueError(f"Unknown configuration groups: {sorted(unknown)}")
    result = {}
    for name, cls in groups.items():
        supplied = data.get(name, {})
        if not isinstance(supplied, dict):
            raise ValueError(f"{name} must be an object")
        unknown_fields = set(supplied) - {x.name for x in fields(cls)}
        if unknown_fields:
            raise ValueError(f"Unknown {name} keys: {sorted(unknown_fields)}")
        result[name] = cls(**supplied)
    return Config(**result).validate()


def load_config(path: str | Path) -> Config:
    path = Path(path)
    cfg = config_from_dict(json.loads(path.read_text(encoding="utf-8")))
    if cfg.plasma.rate_table:
        source = Path(cfg.plasma.rate_table)
        if not source.is_absolute():
            cfg.plasma.rate_table = str((path.parent / source).resolve())
    return cfg
