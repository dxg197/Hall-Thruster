"""Runnable 1D cold-ion/neutral model with explicit accounting and limitations."""
from __future__ import annotations
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import time
import numpy as np
from .config import Config
from .constants import ELEMENTARY_CHARGE_C as QE, XENON_ATOM_MASS_KG as MI
from .fields import prescribed_profiles, magnetic_peak, crossfield_mobility
from .flow import inlet_fluxes, mass_flow, neutral_speed, neutral_temperature
from .numerics import velocity, kinetic_energy, conservative_ionization, advect_positive, electric_kick
from .rates import build_rate
from .thermal import initial_solid_state, advance_solid, solid_diagnostics, resistance


LIMITATIONS = [
    "Reduced 1D cold-ion and directed-neutral finite-volume model; not PIC and not validated thruster prediction.",
    "Axial E and electron temperature are prescribed; no self-consistent electron current or energy solve.",
    "Magnetic field affects a mobility diagnostic only; B has no feedback into prescribed E, Te, or the plasma transport.",
    "Magnetic saturation and temperature sensitivity are proxies, not nonlinear magnetostatics or a measured B-H law.",
    "External wall heat is prescribed, optionally scaled with mass flow; no plasma-wall/sheath energy closure.",
    "Neutral mean thermal speed is used as directed axial speed; no kinetic neutral distribution or DSMC.",
    "Ion inflow fraction is an artificial seed counted in the incoming mass budget, not a cathode model.",
    "Only singly charged xenon ionization is represented; no CEX, multicharge ions, recombination, SEE, or erosion.",
    "No ion backflow, ion pressure, radial losses, azimuthal spokes, ECDI, cathode coupling, or plume are resolved.",
    "Ion exit momentum flux is a proxy, not calibrated thrust; ion exit current is not discharge current.",
    "Conservation accounting is within the implemented reduced subsystems, not a global thruster energy balance.",
]


@dataclass
class SimulationResult:
    x_m: np.ndarray
    history: dict[str, np.ndarray]
    profiles: dict[str, np.ndarray]
    metadata: dict


def run_simulation(config: Config) -> SimulationResult:
    cfg = config.validate()
    clock_start = time.perf_counter()
    g, p, r = cfg.geometry, cfg.plasma, cfg.run
    dx = g.length_m/g.cells
    volume = g.area_m2*dx
    x, E, Te, shape, potential_edges = prescribed_profiles(cfg)
    rate = build_rate(cfg)
    kval = rate(Te)
    solid = initial_solid_state(cfg)
    inlet0 = inlet_fluxes(cfg, 0.0, solid[0])
    nn = np.full(g.cells, inlet0["neutral_inlet_density_m3"])
    ni = np.full(g.cells, p.initial_ion_density_m3)
    pi = ni * p.ion_inlet_speed_m_s
    initial_nuclei = float(np.sum(nn+ni)*volume)
    initial_ke = kinetic_energy(ni, pi, volume)
    initial_momentum = float(MI*np.sum(pi)*volume)
    ledger = {name: 0.0 for name in (
        "nuclei_in", "nuclei_out", "ionized_nuclei", "electric_work_J",
        "ion_kinetic_in_J", "ion_kinetic_out_J", "ion_birth_kinetic_J",
        "ionization_mixing_loss_J", "advection_kinetic_dissipation_J",
        "ion_momentum_in_N_s", "ion_momentum_out_N_s", "electric_impulse_N_s", "ion_birth_impulse_N_s")}
    history_lists = {}

    def sample(t):
        un = neutral_speed(cfg, solid[0])
        u = velocity(ni, pi)
        current_nuclei = float(np.sum(nn+ni)*volume)
        mass_residual = MI*(current_nuclei-initial_nuclei-ledger["nuclei_in"]+ledger["nuclei_out"])
        balance_scale = MI*(initial_nuclei+ledger["nuclei_in"])
        ke = kinetic_energy(ni, pi, volume)
        ke_expected = (initial_ke+ledger["electric_work_J"]+ledger["ion_kinetic_in_J"]-ledger["ion_kinetic_out_J"]
                       +ledger["ion_birth_kinetic_J"]-ledger["ionization_mixing_loss_J"]-ledger["advection_kinetic_dissipation_J"])
        momentum = MI*float(np.sum(pi))*volume
        momentum_expected = (initial_momentum+ledger["electric_impulse_N_s"]+ledger["ion_momentum_in_N_s"]
                             -ledger["ion_momentum_out_N_s"]+ledger["ion_birth_impulse_N_s"])
        peakB = magnetic_peak(cfg, solid[2], solid[1])
        B = peakB*shape/np.max(shape)
        mu, nu, omega = crossfield_mobility(cfg, B, nn, Te)
        data = {"time_s": t, "mass_flow_in_kg_s": mass_flow(cfg, t),
                "neutral_temperature_K": neutral_temperature(cfg, solid[0]), "neutral_speed_m_s": un,
                "neutral_inventory_atoms": float(np.sum(nn)*volume), "ion_inventory_ions": float(np.sum(ni)*volume),
                "mass_residual_kg": mass_residual, "mass_residual_relative": mass_residual/balance_scale,
                "ion_exit_current_A": float(QE*g.area_m2*pi[-1]),
                "ion_exit_momentum_flux_N": float(MI*g.area_m2*pi[-1]*u[-1]),
                "ion_exit_kinetic_power_W": float(0.5*MI*g.area_m2*pi[-1]*u[-1]**2),
                "neutral_exit_mass_flow_kg_s": float(MI*g.area_m2*nn[-1]*un),
                "ion_exit_mass_flow_kg_s": float(MI*g.area_m2*pi[-1]),
                "mean_mobility_diagnostic_m2_V_s": float(np.mean(mu)),
                "electron_ionization_energy_demand_J": float(ledger["ionized_nuclei"]*rate.ionization_energy_eV*QE),
                "ion_kinetic_energy_J": ke, "ion_energy_residual_J": ke-ke_expected,
                "ion_momentum_residual_N_s": momentum-momentum_expected,
                **ledger, **solid_diagnostics(cfg, solid)}
        for key, value in data.items():
            history_lists.setdefault(key, []).append(float(value))

    def react(dt, un):
        nonlocal nn, ni, pi
        nn, ni, pi, created, mixed = conservative_ionization(nn, ni, pi, kval, dt, un)
        count = float(np.sum(created)*volume)
        ledger["ionized_nuclei"] += count
        ledger["ion_birth_kinetic_J"] += 0.5*MI*count*un**2
        ledger["ionization_mixing_loss_J"] += float(np.sum(mixed)*volume)
        ledger["ion_birth_impulse_N_s"] += MI*count*un

    def kick(dt):
        nonlocal pi
        before = kinetic_energy(ni, pi, volume)
        next_pi = electric_kick(ni, pi, E, dt)
        added = next_pi-pi
        pi = next_pi
        ledger["electric_work_J"] += kinetic_energy(ni, pi, volume)-before
        ledger["electric_impulse_N_s"] += MI*float(np.sum(added))*volume

    time_s, steps = 0.0, 0
    sample(0.0)
    output_index = 1
    next_output = min(r.output_interval_s, r.duration_s)
    max_a = float(np.max(QE*E/MI))
    while time_s < r.duration_s:
        if steps >= r.max_steps:
            raise RuntimeError(f"Reached max_steps={r.max_steps}; duration not completed")
        u = velocity(ni, pi)
        un = neutral_speed(cfg, solid[0])
        safe_speed = max(float(np.max(u)), un, p.ion_inlet_speed_m_s) + np.sqrt(max_a*dx)
        dt = min(r.max_step_s, r.cfl*dx/safe_speed, next_output-time_s, r.duration_s-time_s)
        if cfg.circuit.mode == "voltage":
            dt = min(dt, 0.2*cfg.circuit.inductance_H/resistance(cfg, solid[1]))
        step_time = cfg.flow.step_time_s
        if step_time is not None and time_s < step_time < time_s+dt:
            dt = step_time-time_s
        if dt <= 0 or time_s+dt == time_s:
            raise FloatingPointError("Time-step underflow")
        inlet = inlet_fluxes(cfg, time_s+dt/2, solid[0])
        kick(dt/2)
        react(dt/2, un)
        before_ke = kinetic_energy(ni, pi, volume)
        old_u_exit = velocity(ni, pi)[-1]
        nn, ni, pi, fn, fi, fp = advect_positive(nn, ni, pi, un, inlet, dt, dx)
        in_ke = 0.5*MI*fi[0]*inlet["ion_speed_m_s"]**2*g.area_m2*dt
        out_ke = 0.5*MI*fi[-1]*old_u_exit**2*g.area_m2*dt
        ledger["ion_kinetic_in_J"] += in_ke
        ledger["ion_kinetic_out_J"] += out_ke
        ledger["advection_kinetic_dissipation_J"] += before_ke+in_ke-out_ke-kinetic_energy(ni, pi, volume)
        ledger["nuclei_in"] += (fn[0]+fi[0])*g.area_m2*dt
        ledger["nuclei_out"] += (fn[-1]+fi[-1])*g.area_m2*dt
        ledger["ion_momentum_in_N_s"] += MI*fp[0]*g.area_m2*dt
        ledger["ion_momentum_out_N_s"] += MI*fp[-1]*g.area_m2*dt
        react(dt/2, un)
        kick(dt/2)
        solid = advance_solid(cfg, time_s, solid, dt)
        if any(np.any(~np.isfinite(a)) or np.any(a < 0) for a in (nn, ni, pi)):
            raise FloatingPointError("Nonfinite or negative plasma state; no density clipping performed")
        time_s = min(time_s+dt, r.duration_s)
        if r.duration_s-time_s <= 32*np.finfo(float).eps*r.duration_s:
            time_s = r.duration_s
        steps += 1
        if time_s >= next_output-8*np.finfo(float).eps*max(r.duration_s, 1e-20):
            sample(time_s)
            output_index += 1
            next_output = min(output_index*r.output_interval_s, r.duration_s)
            if r.duration_s-time_s <= 8*np.finfo(float).eps*r.duration_s:
                time_s = r.duration_s
    B = magnetic_peak(cfg, solid[2], solid[1])*shape/np.max(shape)
    mu, nu, omega = crossfield_mobility(cfg, B, nn, Te)
    history = {key: np.asarray(value) for key, value in history_lists.items()}
    profiles = {"x_m": x, "neutral_density_m3": nn, "ion_density_m3": ni,
                "ion_speed_m_s": velocity(ni, pi), "ion_number_flux_m2_s": pi,
                "E_prescribed_V_m": E, "Te_prescribed_eV": Te, "B_proxy_T": B,
                "mobility_diagnostic_m2_V_s": mu, "collision_frequency_diagnostic_s_1": nu,
                "cyclotron_frequency_s_1": omega, "ionization_rate_m3_s": kval,
                "ionization_source_per_m3_s": kval*ni*nn,
                "potential_edge_x_m": np.linspace(0, g.length_m, g.cells+1),
                "potential_edges_V": potential_edges}
    metadata = {"version": "0.3.0", "fidelity": "reduced_prescribed_field_1d",
                "validated_physical_prediction": False, "completed": True,
                "config": cfg.to_dict(), "rate_metadata": rate.metadata,
                "limitations": LIMITATIONS,
                "steps": steps, "wall_clock_seconds": time.perf_counter()-clock_start,
                "initial_nuclei": initial_nuclei, "initial_ion_kinetic_energy_J": initial_ke,
                "max_abs_mass_residual_relative": float(np.max(np.abs(history["mass_residual_relative"]))),
                "max_abs_ion_energy_residual_J": float(np.max(np.abs(history["ion_energy_residual_J"]))),
                "max_abs_ion_momentum_residual_N_s": float(np.max(np.abs(history["ion_momentum_residual_N_s"]))),
                "max_abs_solid_and_circuit_energy_residual_J": float(np.max(np.abs(history["solid_and_circuit_energy_residual_J"]))),
                "ionization_energy_note": "Threshold-only demand on an externally sustained prescribed-Te reservoir; excitation and electron transport excluded.",
                "advection_energy_note": "Tracked donor-cell kinetic dissipation is a numerical loss, not wall heating.",
                "discrete_voltage_integral_V": float(np.sum(E)*dx)}
    return SimulationResult(x, history, profiles, metadata)


def write_csv(path, columns):
    keys = list(columns)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows(zip(*(columns[key] for key in keys)))


def write_results(result: SimulationResult, output: str | Path):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder/"history.csv", result.history)
    # Edge quantities use a different centering, so never silently truncate them.
    cell_columns = {key: value for key, value in result.profiles.items() if len(value) == len(result.x_m)}
    write_csv(folder/"profiles.csv", cell_columns)
    write_csv(folder/"potential_edges.csv", {"x_m": result.profiles["potential_edge_x_m"], "potential_V": result.profiles["potential_edges_V"]})
    np.savez_compressed(folder/"result.npz", **{f"history__{k}": v for k,v in result.history.items()},
                        **{f"profile__{k}": v for k,v in result.profiles.items()})
    (folder/"metadata.json").write_text(json.dumps(result.metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return folder
