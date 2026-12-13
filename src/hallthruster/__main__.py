"""Command line entry point. Results always identify their reduced fidelity."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .config import Config, load_config
from .simulation import run_simulation, write_results, write_csv, LIMITATIONS
from .thermal import run_thermal_transient


def main():
    parser = argparse.ArgumentParser(description="Reduced Hall-thruster multiphysics framework (not a validated PIC solver)")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "thermal", "inspect"):
        item = sub.add_parser(command)
        item.add_argument("--config", default=None, help="JSON config; omitted keys use documented demo defaults")
        if command != "inspect":
            item.add_argument("--output", required=True)
        if command == "thermal":
            item.add_argument("--duration", type=float, default=30.0, help="Seconds of thermal-only forcing")
            item.add_argument("--samples", type=int, default=301)
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else Config().validate()
    if args.command == "inspect":
        print(json.dumps({"config": cfg.to_dict(), "limitations": LIMITATIONS}, indent=2))
    elif args.command == "run":
        result = run_simulation(cfg)
        folder = write_results(result, args.output)
        print(json.dumps({"output": str(folder), "fidelity": result.metadata["fidelity"],
                          "steps": result.metadata["steps"], "wall_clock_seconds": result.metadata["wall_clock_seconds"],
                          "max_abs_mass_residual_relative": result.metadata["max_abs_mass_residual_relative"],
                          "validated_physical_prediction": False}, indent=2))
    else:
        history = run_thermal_transient(cfg, args.duration, args.samples)
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder/"thermal_history.csv", history)
        metadata = {"fidelity": "two_node_thermal_and_RL_circuit", "config": cfg.to_dict(),
                    "duration_s": args.duration,
                    "limitations": ["No plasma solve: external heat is prescribed.",
                                    "Lumped temperatures and synthetic magnetic saturation proxy.",
                                    "Material properties are unvalidated demonstration inputs."],
                    "max_abs_combined_energy_residual_J": float(max(abs(history["solid_and_circuit_energy_residual_J"])))}
        (folder/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        print(json.dumps({"output": str(folder), **{k: float(v[-1]) for k,v in history.items() if k in ("wall_temperature_K","coil_temperature_K","coil_current_A","B_peak_proxy_T")}}, indent=2))


if __name__ == "__main__":
    main()
