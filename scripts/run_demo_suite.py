"""Run reproducible component demonstrations and record the actual results.

This is a verification/development suite, not a calibrated performance study.
"""
from pathlib import Path
import argparse
import copy
import json
import platform
import sys
import time

import numpy as np
import scipy
from hallthruster import load_config, run_simulation, write_results, run_thermal_transient
from hallthruster.simulation import write_csv
from hallthruster.thermal import resistance
from plot_results import case_figure, thermal_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    parser.add_argument("--output", type=Path, default=Path("sample_results/demo_suite"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = load_config(args.config)
    base.geometry.cells = 32
    base.run.duration_s = 4e-4
    base.run.output_interval_s = 2e-6
    base.run.max_step_s = 1e-7
    case_specs = ["baseline", "flow_step", "hot_wall", "half_B_diagnostic_control"]
    results = {}
    start = time.perf_counter()
    for name in case_specs:
        cfg = copy.deepcopy(base)
        if name == "flow_step":
            cfg.flow.step_time_s = 2e-4
            cfg.flow.step_fraction = 0.2
        elif name == "hot_wall":
            cfg.thermal.initial_wall_temperature_K = 700.0
        elif name == "half_B_diagnostic_control":
            cfg.magnetic.B_reference_T *= 0.5
        print(f"Running {name}", flush=True)
        result = run_simulation(cfg)
        write_results(result, args.output / name)
        fig = case_figure(args.output / name)
        fig.savefig(args.output / name / "diagnostics.png", dpi=160)
        import matplotlib.pyplot as plt
        plt.close(fig)
        results[name] = result

    thermal_summary = {}
    for name, mode in [("thermal_voltage", "voltage"), ("thermal_current", "current")]:
        cfg = copy.deepcopy(base)
        cfg.circuit.mode = mode
        cfg.circuit.initial_current_A = cfg.circuit.current_A = 2.0
        cfg.circuit.voltage_V = 2.0 * resistance(cfg, cfg.thermal.initial_coil_temperature_K)
        history = run_thermal_transient(cfg, duration_s=300.0, samples=601)
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        write_csv(folder / "thermal_history.csv", history)
        meta = {"fidelity": "thermal_RL_component_test", "config": cfg.to_dict(), "duration_s": 300.0,
                "prescribed_wall_heat": True, "plasma_solved": False,
                "max_abs_combined_energy_residual_J": float(np.max(np.abs(history["solid_and_circuit_energy_residual_J"])))}
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        thermal_summary[name] = {"final_coil_temperature_K": float(history["coil_temperature_K"][-1]),
                                 "final_coil_current_A": float(history["coil_current_A"][-1]),
                                 "final_B_proxy_mT": float(history["B_peak_proxy_T"][-1] * 1e3),
                                 "energy_residual_J": meta["max_abs_combined_energy_residual_J"]}
    fig = thermal_comparison(args.output / "thermal_voltage", args.output / "thermal_current")
    fig.savefig(args.output / "thermal_comparison.png", dpi=180)
    plt.close(fig)
    a, b = results["baseline"], results["half_B_diagnostic_control"]
    negative_control = {"max_abs_ion_density_difference_m3": float(np.max(np.abs(a.profiles["ion_density_m3"] - b.profiles["ion_density_m3"]))),
                        "mobility_ratio_final_mean": float(np.mean(b.profiles["mobility_diagnostic_m2_V_s"]) / np.mean(a.profiles["mobility_diagnostic_m2_V_s"])),
                        "interpretation": "B changes the mobility diagnostic but not the v0 plasma solution. This records a model limitation, not magnetic insensitivity of a real thruster."}
    summary = {"purpose": "Reduced-model numerical verification and component demonstrations; no physical validation claim",
               "environment": {"python": platform.python_version(), "platform": platform.platform(),
                               "numpy": np.__version__, "scipy": scipy.__version__, "hardware_is_user_M1": False},
               "wall_clock_seconds": time.perf_counter() - start,
               "plasma_cases": {n: {"cells": int(v.metadata["config"]["geometry"]["cells"]),
                                       "duration_s": v.metadata["config"]["run"]["duration_s"],
                                       "steps": v.metadata["steps"],
                                       "max_relative_mass_residual": v.metadata["max_abs_mass_residual_relative"],
                                       "voltage_integral_V": v.metadata["discrete_voltage_integral_V"],
                                       "final_ion_exit_momentum_flux_N": float(v.history["ion_exit_momentum_flux_N"][-1])}
                                for n,v in results.items()},
               "thermal_cases": thermal_summary, "magnetic_negative_control": negative_control}
    (args.output / "suite_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
