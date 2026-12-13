"""Implicit native cylindrical particle/Maxwell/winding reference.

The resolved coil and plasma fields share the same full Maxwell solve. A closed
theta winding port is reciprocal: its source current and measured loop EMF use
the same vector. Only unresolved external lead inductance is lumped separately.
This annular PEC/axially periodic cavity is a numerical verification problem,
not the magnetic boundary or material model of an operating Hall thruster.
"""
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import csv
import json
import platform
import time
import numpy as np
import scipy
from .constants import QE, ME, EPS0
from .mesh import CylindricalMesh
from .electromagnetics import (CylindricalDEC, MaxwellMidpoint, C_LIGHT,
    build_trajectory_coupling, deposit_nodal_charge, gather_magnetic_field)
from .power import PowerDrive, select_drive_voltage, STEFAN_BOLTZMANN_W_M2_K4
from .windings import CircularWinding


@dataclass
class CylEMConfig:
    nr: int = 4
    ntheta: int = 12
    nz: int = 4
    r_inner_m: float = 0.02
    r_outer_m: float = 0.08
    length_m: float = 0.06
    dt_s: float = 2e-13
    steps: int = 80
    number_density_m3: float = 1e14
    electron_azimuthal_speed_m_s: float = 4e5
    azimuthal_modulation_fraction: float = 0.2
    azimuthal_mode: int = 1
    axial_velocity_fraction: float = 0.1
    winding_radial_node: int = 1
    winding_axial_node: int = 2
    winding_turns: int = 40
    wire_radius_m: float = 0.00025
    external_lead_inductance_H: float = 1e-6
    supply_mode: str = "voltage"
    supply_voltage_V: float = 24.0
    current_setpoint_A: float = 1.0
    max_voltage_V: float = 24.0
    max_current_A: float = 2.0
    power_limit_W: float = 20.0
    current_controller_gain_ohm: float = 10.0
    initial_coil_temperature_K: float = 293.15
    ambient_temperature_K: float = 293.15
    thermal_conductance_W_K: float = 0.1
    coil_emissivity: float = 0.3
    nonlinear_rtol: float = 1e-13
    nonlinear_max_iterations: int = 80
    iteration_relaxation: float = 0.8
    max_particle_cell_crossing: float = 0.25

    @property
    def mesh(self):
        return CylindricalMesh(self.nr, self.ntheta, self.nz,
                              self.r_inner_m, self.r_outer_m, self.length_m)

    @property
    def winding(self):
        mesh = self.mesh
        return CircularWinding(float(mesh.r_edges_m[self.winding_radial_node]),
                               float(self.winding_axial_node*mesh.dz_m),
                               self.winding_turns, wire_radius_m=self.wire_radius_m)

    @property
    def drive(self):
        return PowerDrive(self.supply_mode, self.supply_voltage_V,
                          self.current_setpoint_A, self.max_voltage_V,
                          self.max_current_A, self.power_limit_W,
                          self.current_controller_gain_ohm)

    def validate(self):
        mesh = self.mesh
        for name in ("steps", "azimuthal_mode", "nonlinear_max_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if mesh.nr < 4:
            raise ValueError("Electromagnetic reference needs nr>=4 to separate particles from radial boundaries")
        for name, lower, upper in [("winding_radial_node", 1, self.nr-1),
                                   ("winding_axial_node", 0, self.nz-1)]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower},{upper}]")
        for name in ("dt_s", "number_density_m3", "external_lead_inductance_H",
                     "initial_coil_temperature_K", "ambient_temperature_K", "nonlinear_rtol"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("electron_azimuthal_speed_m_s", "axial_velocity_fraction",
                     "azimuthal_modulation_fraction", "thermal_conductance_W_K", "coil_emissivity"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.azimuthal_modulation_fraction < 1 or 2*self.azimuthal_mode >= self.ntheta:
            raise ValueError("Resolve the requested nonaxisymmetric current modulation")
        if self.thermal_conductance_W_K < 0 or not 0 <= self.coil_emissivity <= 1:
            raise ValueError("Invalid thermal conductance or emissivity")
        if not 0 < self.iteration_relaxation <= 1 or not 0 < self.max_particle_cell_crossing <= 0.5:
            raise ValueError("Invalid relaxation or particle cell-crossing bound")
        if self.nonlinear_rtol >= 1e-3:
            raise ValueError("Nonlinear tolerance is too loose for the reference accounting")
        self.winding
        self.drive
        return self


def load_em_config(path):
    values = json.loads(Path(path).read_text())
    unknown = set(values)-{field.name for field in fields(CylEMConfig)}
    if unknown:
        raise ValueError(f"Unknown electromagnetic configuration keys: {sorted(unknown)}")
    return CylEMConfig(**values).validate()


def closed_winding_port(dec, radial_node, axial_node, turns):
    """Transferred coil charge is dt*S*I; loop EMF is S.T*edge_voltage."""
    source = np.zeros(dec.n_edges)
    source[dec.edge_index["theta"][radial_node, :, axial_node]] = turns
    if np.any(dec.G.T@source):
        raise AssertionError("Winding port must form a closed current path")
    if np.any(source[dec.constrained_edge_indices]):
        raise ValueError("Winding port must lie away from PEC radial walls")
    return source


class WindingFieldPort:
    """Schur-complement field/circuit update, including thermal resistance."""
    def __init__(self, maxwell, cfg):
        self.maxwell, self.cfg = maxwell, cfg
        self.dec, self.dt = maxwell.dec, maxwell.dt_s
        self.winding, self.drive = cfg.winding, cfg.drive
        self.source = closed_winding_port(self.dec, cfg.winding_radial_node,
                                          cfg.winding_axial_node, cfg.winding_turns)
        self.source_active = self.source[self.dec.active_edge_indices]
        self.response = maxwell.solve_active(self.source_active)
        self.field_impedance_ohm = self.dt/2*float(np.dot(self.source_active, self.response))
        if self.field_impedance_ohm <= 0:
            raise AssertionError("Passive Maxwell port must have positive midpoint impedance")
        self.radiating_area_m2 = 2*np.pi*self.winding.effective_wire_radius_m*self.winding.conductor_length_m

    def advance(self, old_e, old_b, particle_transfer, old_current_A, old_thermal_energy_J):
        """Thermal energy is stored relative to initial temperature to retain tiny increments."""
        cfg, dt, dec = self.cfg, self.dt, self.dec
        active = dec.active_edge_indices
        rhs = self.maxwell.unforced_rhs(old_e, old_b)-0.5*particle_transfer[active]
        base = self.maxwell.solve_active(rhs)
        base_emf = float(np.dot(self.source_active, base))
        lead_impedance = 2*cfg.external_lead_inductance_H/dt
        thermal = old_thermal_energy_J
        capacity = self.winding.thermal_capacity_J_K
        for iteration in range(40):
            temperature_mid = cfg.initial_coil_temperature_K+(old_thermal_energy_J+thermal)/(2*capacity)
            if temperature_mid <= 0:
                raise RuntimeError("Nonphysical coil temperature in implicit coupling")
            resistance = self.winding.resistance(temperature_mid)
            denominator = lead_impedance+resistance+self.field_impedance_ohm
            a = 1/denominator
            b = (lead_impedance*old_current_A+base_emf)/denominator
            voltage, limit_info = select_drive_voltage(self.drive, current_response_A_per_V=a,
                current_offset_A=b, previous_current_A=old_current_A, resistance_mid_ohm=resistance)
            current_mid = a*voltage+b
            joule = current_mid**2*resistance
            ambient = cfg.ambient_temperature_K
            cooling = cfg.thermal_conductance_W_K*(temperature_mid-ambient)
            cooling += cfg.coil_emissivity*STEFAN_BOLTZMANN_W_M2_K4*self.radiating_area_m2*(temperature_mid**4-ambient**4)
            target_thermal = old_thermal_energy_J+dt*(joule-cooling)
            difference = abs(target_thermal-thermal)
            scale = max(abs(target_thermal), abs(old_thermal_energy_J), 1e-30)
            thermal = target_thermal
            if difference <= 1e-12*scale:
                break
        else:
            raise RuntimeError("Thermal/field/port midpoint iteration did not converge")
        midpoint_e = np.zeros(dec.n_edges)
        midpoint_e[active] = base-dt/2*self.response*current_mid
        current_new = 2*current_mid-old_current_A
        coil_transfer = dt*self.source*current_mid
        field = self.maxwell.finish(old_e, old_b, midpoint_e, particle_transfer+coil_transfer)
        emf = float(np.dot(self.source, midpoint_e))
        input_energy = dt*voltage*current_mid
        joule_energy = dt*joule
        cooling_energy = dt*cooling
        external_change = 0.5*cfg.external_lead_inductance_H*(current_new**2-old_current_A**2)
        circuit_residual = external_change+joule_energy-input_energy-dt*current_mid*emf
        thermal_residual = thermal-old_thermal_energy_J-joule_energy+cooling_energy
        return {"field": field, "current_A": current_new, "current_mid_A": current_mid,
            "thermal_energy_J": thermal, "temperature_K": cfg.initial_coil_temperature_K+thermal/capacity,
            "resistance_ohm": resistance, "voltage_V": voltage, "loop_emf_V": emf,
            "input_energy_J": input_energy, "joule_energy_J": joule_energy,
            "cooling_energy_J": cooling_energy, "lead_energy_change_J": external_change,
            "coil_transfer_C": coil_transfer, "circuit_residual_J": circuit_residual,
            "thermal_residual_J": thermal_residual, "limits": limit_info}


def _initial_particles(cfg):
    mesh = cfg.mesh
    # Only middle radial cells are populated; no wall impacts are hidden.
    position = mesh.centers_rtheta_z[1:-1].reshape(-1, 3).copy()
    weights = cfg.number_density_m3*mesh.volumes_m3[1:-1].ravel().copy()
    theta, z = position[:, 1], position[:, 2]
    mode = np.cos(cfg.azimuthal_mode*theta)*np.cos(2*np.pi*z/cfg.length_m)
    velocity = np.zeros_like(position)
    velocity[:, 1] = cfg.electron_azimuthal_speed_m_s*(1+cfg.azimuthal_modulation_fraction*mode)
    velocity[:, 2] = cfg.axial_velocity_fraction*cfg.electron_azimuthal_speed_m_s*np.sin(cfg.azimuthal_mode*theta)
    return position, velocity, weights


def _position_from_velocity(old_position, old_velocity, new_velocity, dt):
    midpoint = 0.5*(old_velocity+new_velocity)
    result = old_position.copy()
    result[:, 0] += dt*midpoint[:, 0]
    radius_mid = 0.5*(old_position[:, 0]+result[:, 0])
    if np.any(radius_mid <= 0):
        raise RuntimeError("Particle midpoint reached the cylindrical coordinate singularity")
    result[:, 1] += dt*midpoint[:, 1]/radius_mid
    result[:, 2] += dt*midpoint[:, 2]
    return result


def coupled_midpoint_step(cfg, dec, port, old_position, old_velocity, charges,
                          old_e, old_b, old_current, old_thermal):
    """Solve particles, trajectory current, full Maxwell and reciprocal port together."""
    dt = cfg.dt_s
    velocity = old_velocity.copy()
    position = _position_from_velocity(old_position, old_velocity, velocity, dt)
    scale = max(float(np.max(np.linalg.norm(old_velocity, axis=1))), 1.0)
    last = None
    for iteration in range(1, cfg.nonlinear_max_iterations+1):
        orbit = build_trajectory_coupling(dec, old_position, position, charges, periodic_path="unwrapped")
        response = port.advance(old_e, old_b, orbit.transferred_charge_C, old_current, old_thermal)
        electric = orbit.gather_electric(response["field"].electric_midpoint_V)
        midpoint_position = 0.5*(old_position+position)
        magnetic = gather_magnetic_field(dec, response["field"].magnetic_midpoint_Wb, midpoint_position)
        midpoint_velocity = 0.5*(old_velocity+velocity)
        radius = midpoint_position[:, 0]
        acceleration = -QE/ME*(electric+np.cross(midpoint_velocity, magnetic))
        acceleration[:, 0] += midpoint_velocity[:, 1]**2/radius
        acceleration[:, 1] -= midpoint_velocity[:, 0]*midpoint_velocity[:, 1]/radius
        target_velocity = old_velocity+dt*acceleration
        target_position = _position_from_velocity(old_position, old_velocity, target_velocity, dt)
        residual = float(np.max(np.linalg.norm(target_velocity-velocity, axis=1)))/scale
        # The position is always generated from the same velocity iterate.
        if residual <= cfg.nonlinear_rtol:
            last = (position, velocity, orbit, response, iteration, residual)
            break
        relaxation = cfg.iteration_relaxation
        velocity += relaxation*(target_velocity-velocity)
        position = _position_from_velocity(old_position, old_velocity, velocity, dt)
    if last is None:
        raise RuntimeError(f"Coupled electromagnetic orbit iteration failed after {iteration} iterations; residual={residual:.3g}")
    position, velocity, orbit, response, iteration, residual = last
    if np.max(np.linalg.norm(velocity, axis=1))/C_LIGHT >= 0.05:
        raise RuntimeError("Nonrelativistic reference requires particle speed below 0.05 c")
    mesh = dec.mesh
    physical_steps = np.abs(orbit.physical_displacement_m)
    spacings = np.column_stack([np.full(len(position), mesh.dr_m),
                              0.5*(old_position[:, 0]+position[:, 0])*mesh.dtheta_rad,
                              np.full(len(position), mesh.dz_m)])
    transit = float(np.max(physical_steps/spacings))
    if transit > cfg.max_particle_cell_crossing:
        raise RuntimeError("Particle transit exceeds configured accuracy bound; reduce dt")
    return last+(transit,)


@dataclass
class CylEMResult:
    positions_rtheta_z: np.ndarray
    velocities_rtheta_z_m_s: np.ndarray
    weights_physical_particles: np.ndarray
    electric_edge_V: np.ndarray
    magnetic_face_Wb: np.ndarray
    coil_magnetic_face_Wb: np.ndarray
    plasma_magnetic_face_Wb: np.ndarray
    cell_magnetic_rtheta_z_T: np.ndarray
    cell_plasma_magnetic_rtheta_z_T: np.ndarray
    history: dict
    metadata: dict


def run_em_reference(config):
    cfg = config.validate()
    started = time.perf_counter()
    mesh = cfg.mesh
    dec = CylindricalDEC(mesh)
    maxwell = MaxwellMidpoint(dec, cfg.dt_s)
    if cfg.dt_s/maxwell.vacuum_cfl_s > 0.5:
        raise ValueError("This verification driver limits dt to half its reported vacuum CFL bound for wave accuracy; midpoint stability alone is insufficient")
    port = WindingFieldPort(maxwell, cfg)
    omega_port_squared = float(np.sum(
        port.source_active**2 / dec.electric_hodge_F[dec.active_edge_indices]
    )) / cfg.external_lead_inductance_H
    omega_plasma_squared = cfg.number_density_m3*QE**2/(ME*EPS0)
    coupled_omega_bound = float(np.sqrt(
        (2/maxwell.vacuum_cfl_s)**2 + omega_port_squared + omega_plasma_squared
    ))
    if cfg.dt_s*coupled_omega_bound > 0.2:
        raise ValueError("Timestep does not resolve the coupled field/winding-lead frequency bound; require dt*omega_bound<=0.2 and perform refinement")
    position, velocity, weights = _initial_particles(cfg)
    if np.max(np.linalg.norm(velocity, axis=1))/C_LIGHT >= 0.05:
        raise ValueError("Initial velocity exceeds nonrelativistic reference limit")
    charges = -QE*weights
    background = -deposit_nodal_charge(dec, position, charges)
    electric = np.zeros(dec.n_edges)
    magnetic = np.zeros(dec.n_faces)
    e_coil, e_plasma = electric.copy(), electric.copy()
    b_coil, b_plasma = magnetic.copy(), magnetic.copy()
    conductor = np.zeros(dec.n_nodes)
    current = thermal = 0.0
    cumulative_input = cumulative_cooling = cumulative_joule = cumulative_particle_work = 0.0
    rows = []
    initial_kinetic = float(0.5*ME*np.sum(weights[:, None]*velocity**2))
    initial_total = initial_kinetic
    charge_scale = max(float(np.max(background)), np.finfo(float).tiny)
    max_raw_continuity_C = 0.0
    max_particle_work_residual = 0.0
    max_global_residual = 0.0
    max_nonlinear_residual = 0.0
    max_component_sum_error = 0.0
    zeros = {"voltage_V": 0.0, "current_mid_A": 0.0, "loop_emf_V": 0.0,
        "temperature_K": cfg.initial_coil_temperature_K, "resistance_ohm": cfg.winding.resistance(cfg.initial_coil_temperature_K),
        "input_energy_J": 0.0, "joule_energy_J": 0.0, "cooling_energy_J": 0.0,
        "circuit_residual_J": 0.0, "thermal_residual_J": 0.0,
        "limits": {"limited": False, "regenerated_power_W": 0.0}}

    def record(step, response, orbit=None, iterations=0, nonlinear_residual=0.0,
               particle_work_residual=0.0, step_global_residual=0.0, transit=0.0,
               plasma_emf=0.0, field_residual=0.0, active_ampere_residual_C=0.0):
        kinetic = float(0.5*ME*np.sum(weights[:, None]*velocity**2))
        field_energy = dec.field_energy_J(electric, magnetic)
        lead_energy = 0.5*cfg.external_lead_inductance_H*current**2
        total = kinetic+field_energy+lead_energy+thermal
        q = deposit_nodal_charge(dec, position, charges)+background+conductor
        gauss = dec.charge_from_electric(electric)-q
        divergence = np.asarray(dec.D@magnetic).ravel()
        cell_position = mesh.centers_rtheta_z.reshape(-1, 3)
        cell_b = gather_magnetic_field(dec, magnetic, cell_position).reshape(mesh.shape+(3,))
        cell_bp = gather_magnetic_field(dec, b_plasma, cell_position).reshape(mesh.shape+(3,))
        cell_bc = gather_magnetic_field(dec, b_coil, cell_position).reshape(mesh.shape+(3,))
        angular_part = cell_bp-cell_bp.mean(axis=1, keepdims=True)
        normalizer = max(initial_total, abs(cumulative_input), np.finfo(float).tiny)
        rows.append({"step": step, "time_s": step*cfg.dt_s,
            "coil_current_A": current, "coil_voltage_V": response["voltage_V"],
            "coil_midpoint_current_A": response["current_mid_A"],
            "coil_input_power_W": response["input_energy_J"]/cfg.dt_s,
            "coil_joule_power_W": response["joule_energy_J"]/cfg.dt_s,
            "environment_loss_power_W": response["cooling_energy_J"]/cfg.dt_s,
            "regenerated_power_W": response["limits"]["regenerated_power_W"],
            "coil_temperature_K": response["temperature_K"], "coil_resistance_ohm": response["resistance_ohm"],
            "total_loop_emf_V": response["loop_emf_V"], "plasma_loop_emf_V": plasma_emf,
            "kinetic_energy_J": kinetic, "electromagnetic_field_energy_J": field_energy,
            "external_lead_energy_J": lead_energy, "coil_thermal_energy_change_J": thermal,
            "total_accounted_energy_J": total, "source_work_J": cumulative_input,
            "environment_loss_J": cumulative_cooling, "joule_transfer_J": cumulative_joule,
            "particle_electric_work_J": cumulative_particle_work,
            "global_energy_residual_J": total-initial_total-cumulative_input+cumulative_cooling,
            "relative_global_energy_residual": (total-initial_total-cumulative_input+cumulative_cooling)/normalizer,
            "step_global_energy_residual_J": step_global_residual,
            "particle_work_residual_J": particle_work_residual,
            "field_work_residual_J": field_residual,
            "max_active_ampere_residual_C": active_ampere_residual_C,
            "circuit_work_residual_J": response["circuit_residual_J"],
            "thermal_work_residual_J": response["thermal_residual_J"],
            "max_raw_continuity_residual_C": 0.0 if orbit is None else float(np.max(np.abs(orbit.continuity_residual_C))),
            "max_gauss_residual_C": float(np.max(np.abs(gauss))),
            "relative_gauss_residual": float(np.max(np.abs(gauss)))/charge_scale,
            "max_magnetic_divergence_T_m": float(np.max(np.abs(divergence)/mesh.volumes_m3.ravel())),
            "relative_magnetic_flux_divergence": float(np.max(np.abs(divergence)))/max(float(np.max(np.abs(magnetic))), 1e-300),
            "total_B_rms_T": float(np.sqrt(np.mean(np.sum(cell_b**2, axis=-1)))),
            "coil_B_rms_T": float(np.sqrt(np.mean(np.sum(cell_bc**2, axis=-1)))),
            "plasma_B_rms_T": float(np.sqrt(np.mean(np.sum(cell_bp**2, axis=-1)))),
            "nonaxisymmetric_plasma_B_rms_T": float(np.sqrt(np.mean(np.sum(angular_part**2, axis=-1)))),
            "nonlinear_iterations": iterations, "nonlinear_relative_residual": nonlinear_residual,
            "max_particle_cell_crossing": transit, "supply_limited": int(response["limits"]["limited"])})

    record(0, zeros)
    for step in range(1, cfg.steps+1):
        kinetic_old = float(0.5*ME*np.sum(weights[:, None]*velocity**2))
        total_old = kinetic_old+dec.field_energy_J(electric, magnetic)+0.5*cfg.external_lead_inductance_H*current**2+thermal
        position_new, velocity_new, orbit, response, iterations, residual, transit = coupled_midpoint_step(
            cfg, dec, port, position, velocity, charges, electric, magnetic, current, thermal)
        # Separate linear-source field histories for diagnosis only. Stored
        # total field energy includes their mutual term and is counted once.
        component_plasma = maxwell.step(e_plasma, b_plasma, orbit.transferred_charge_C)
        component_coil = maxwell.step(e_coil, b_coil, response["coil_transfer_C"])
        e_plasma, b_plasma = component_plasma.electric_edge_V, component_plasma.magnetic_face_Wb
        e_coil, b_coil = component_coil.electric_edge_V, component_coil.magnetic_face_Wb
        plasma_emf = float(np.dot(port.source, component_plasma.electric_midpoint_V))
        position, velocity = position_new.copy(), velocity_new.copy()
        position[:, 1] %= 2*np.pi
        position[:, 2] %= cfg.length_m
        field = response["field"]
        electric, magnetic = field.electric_edge_V, field.magnetic_face_Wb
        conductor += field.conductor_charge_change_C
        current, thermal = response["current_A"], response["thermal_energy_J"]
        cumulative_input += response["input_energy_J"]
        cumulative_cooling += response["cooling_energy_J"]
        cumulative_joule += response["joule_energy_J"]
        particle_work = orbit.particle_work_J(field.electric_midpoint_V)
        cumulative_particle_work += particle_work
        kinetic_new = float(0.5*ME*np.sum(weights[:, None]*velocity**2))
        particle_residual = kinetic_new-kinetic_old-particle_work
        total_new = kinetic_new+dec.field_energy_J(electric, magnetic)+0.5*cfg.external_lead_inductance_H*current**2+thermal
        global_residual = total_new-total_old-response["input_energy_J"]+response["cooling_energy_J"]
        component_error = max(float(np.max(np.abs(electric-e_coil-e_plasma)))/max(float(np.max(np.abs(electric))), 1e-300),
                              float(np.max(np.abs(magnetic-b_coil-b_plasma)))/max(float(np.max(np.abs(magnetic))), 1e-300))
        max_component_sum_error = max(max_component_sum_error, component_error)
        max_raw_continuity_C = max(max_raw_continuity_C, float(np.max(np.abs(orbit.continuity_residual_C))))
        max_particle_work_residual = max(max_particle_work_residual, abs(particle_residual))
        max_global_residual = max(max_global_residual, abs(global_residual))
        max_nonlinear_residual = max(max_nonlinear_residual, residual)
        record(step, response, orbit, iterations, residual, particle_residual, global_residual,
               transit, plasma_emf, field.energy_balance_residual_J,
               float(np.max(np.abs(field.active_ampere_residual_C))))

    history = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    centers = mesh.centers_rtheta_z.reshape(-1, 3)
    cell_b = gather_magnetic_field(dec, magnetic, centers).reshape(mesh.shape+(3,))
    cell_bp = gather_magnetic_field(dec, b_plasma, centers).reshape(mesh.shape+(3,))
    metadata = {"version": "0.4.0", "fidelity": "native_cylindrical_full_Maxwell_particle_winding_reference",
        "coordinate_system": "cylindrical_r_theta_z", "axisymmetric": False,
        "physical_speed_of_light_m_s": C_LIGHT, "plasma_magnetic_feedback": True,
        "inductive_electric_field": True, "reciprocal_coil_back_emf": True,
        "hall_thruster_discharge": False, "config": asdict(cfg), "particle_count": len(position),
        "physical_electrons": float(np.sum(weights)), "source_winding": asdict(cfg.winding),
        "coil_resistance_ref_ohm": cfg.winding.resistance_ref_ohm,
        "coil_thermal_capacity_J_K": cfg.winding.thermal_capacity_J_K,
        "dt_over_vacuum_cfl_bound": cfg.dt_s/maxwell.vacuum_cfl_s,
        "coupled_field_lead_initial_plasma_frequency_bound_rad_s": coupled_omega_bound,
        "dt_times_coupled_frequency_bound": cfg.dt_s*coupled_omega_bound,
        "frequency_guard_scope": "Conservative lossless linear field/lead bound plus initial-density plasma frequency estimate; not a substitute for nonlinear-state refinement",
        "magnetic_rms_convention": "Unweighted RMS over diagnostic physical cell-center vectors; source components are histories of the realized coupled currents, not coil-off counterfactual runs",
        "background": "Fixed positive nodal charge matching the initial electron loading; no evolving ions",
        "boundaries": {"radial_fields": "PEC cavity, tangential E=0", "theta": "full 2pi periodic", "z": "periodic",
                       "particles": "radial crossings rejected; no absorption, reflection or secondary emission in this new reference"},
        "method": {"field": "compatible cylindrical finite-integration full Maxwell, implicit midpoint",
                   "current": "straight logical-coordinate orbit, face splitting and exact bilinear Whitney integration",
                   "particles": "nonrelativistic native midpoint with curvature, work-conjugate orbit E and midpoint magnetic force",
                   "nonlinear": "relaxed fixed-point solve; each accepted step satisfies declared residual",
                   "power": "reciprocal closed theta winding port; self/plasma field storage in Maxwell; only unresolved external lead inductance is lumped",
                   "thermal": "one wire-temperature state, geometric wire R(T) and heat capacity, prescribed ambient conduction/radiation",
                   "source_decomposition": "coil/plasma fields separately advanced only as a linear-vacuum diagnostic; total field energy includes cross terms"},
        "max_raw_continuity_residual_C": max_raw_continuity_C,
        "max_particle_work_residual_J": max_particle_work_residual,
        "max_step_global_energy_residual_J": max_global_residual,
        "max_abs_relative_global_energy_residual": float(np.max(np.abs(history["relative_global_energy_residual"]))),
        "max_relative_gauss_residual": float(np.max(history["relative_gauss_residual"])),
        "max_relative_magnetic_flux_divergence": float(np.max(history["relative_magnetic_flux_divergence"])),
        "max_nonlinear_relative_residual": max_nonlinear_residual,
        "max_source_decomposition_relative_error": max_component_sum_error,
        "limitations": ["Small cold drifting-electron numerical reference with fixed positive background; no xenon chemistry or physical discharge.",
            "PEC radial and periodic axial boundaries define a cavity and do not represent the real open thruster magnetic environment.",
            "Coil turns are a mesh-regularized closed current path; pack geometry, leads and vacuum/core field calibration remain unresolved.",
            "Linear vacuum permeability; no iron saturation, hysteresis, eddy currents or material temperature dependence of B-H.",
            "Physical Maxwell constants are retained; finite mesh, particle sampling, timestep and orbit model still require convergence.",
            "No radial particle-wall crossing model in the new electromagnetic reference; crossing raises an error.",
            "One winding thermal state; plasma-wall heat, full solid thermal field and discharge/cathode supply are not implemented.",
            "NumPy/SciPy CPU only for this electromagnetic branch; no JAX/Metal/GPU acceleration or real-device validation claim."],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform()},
        "wall_clock_seconds": time.perf_counter()-started, "completed": True}
    return CylEMResult(position, velocity, weights, electric, magnetic, b_coil, b_plasma, cell_b, cell_bp, history, metadata)


def write_em_results(result, output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    with (path/"history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(result.history)
        writer.writerows(zip(*result.history.values()))
    np.savez_compressed(path/"result.npz", positions_rtheta_z=result.positions_rtheta_z,
        velocities_rtheta_z_m_s=result.velocities_rtheta_z_m_s,
        weights_physical_particles=result.weights_physical_particles,
        electric_edge_V=result.electric_edge_V, magnetic_face_Wb=result.magnetic_face_Wb,
        coil_magnetic_face_Wb=result.coil_magnetic_face_Wb, plasma_magnetic_face_Wb=result.plasma_magnetic_face_Wb,
        cell_magnetic_rtheta_z_T=result.cell_magnetic_rtheta_z_T,
        cell_plasma_magnetic_rtheta_z_T=result.cell_plasma_magnetic_rtheta_z_T,
        **{f"history__{key}": value for key, value in result.history.items()})
    (path/"metadata.json").write_text(json.dumps(result.metadata, indent=2, allow_nan=False)+"\n")
    return path
