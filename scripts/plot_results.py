"""Plot the saved reduced-model results without rerunning a simulation."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def case_figure(folder):
    folder = Path(folder)
    with np.load(folder / "result.npz") as data:
        h = {k.removeprefix("history__"): data[k] for k in data.files if k.startswith("history__")}
        p = {k.removeprefix("profile__"): data[k] for k in data.files if k.startswith("profile__")}
    meta = json.loads((folder / "metadata.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.8), constrained_layout=True)
    x = p["x_m"] * 1e3
    t = h["time_s"] * 1e6
    axs[0, 0].semilogy(x, p["neutral_density_m3"], label="Xe neutrals")
    axs[0, 0].semilogy(x, p["ion_density_m3"], label="Xe+ ions")
    axs[0, 0].set(xlabel="Axial position (mm)", ylabel="Density (m$^{-3}$)", title="Final heavy-species density")
    axs[0, 0].legend()
    axs[0, 1].plot(x, p["ion_speed_m_s"] / 1e3)
    axs[0, 1].set(xlabel="Axial position (mm)", ylabel="Ion speed (km/s)", title="Cold-ion fluid speed")
    axs[0, 2].plot(x, p["E_prescribed_V_m"] / 1e3, label="E (kV/m)")
    axs[0, 2].plot(x, p["Te_prescribed_eV"], label="Te (eV)")
    axs[0, 2].set(xlabel="Axial position (mm)", ylabel="Values in labeled units", title="Prescribed inputs")
    axs[0, 2].legend()
    axs[1, 0].plot(t, h["ion_exit_current_A"])
    axs[1, 0].set(xlabel="Time (microseconds)", ylabel="Ion exit current (A)", title="Not total discharge current")
    axs[1, 1].plot(t, h["mass_flow_in_kg_s"] * 1e6, label="Inlet total")
    axs[1, 1].plot(t, (h["neutral_exit_mass_flow_kg_s"] + h["ion_exit_mass_flow_kg_s"]) * 1e6, label="Exit total")
    axs[1, 1].set(xlabel="Time (microseconds)", ylabel="Mass flow (mg/s)", title="Transient inlet / exit flow")
    axs[1, 1].legend()
    axs[1, 2].plot(t, h["mass_residual_relative"])
    axs[1, 2].set(xlabel="Time (microseconds)", ylabel="Relative mass residual", title="Inventory + cumulative flux check")
    for ax in axs.ravel():
        ax.grid(alpha=0.2)
    fig.suptitle("Reduced Hall-thruster demonstrator: prescribed E and Te; synthetic reaction law\n"
                 "Software verification output - not a calibrated device prediction", fontsize=12)
    return fig


def thermal_comparison(voltage_folder, current_folder):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for folder, label in [(voltage_folder, "Fixed voltage"), (current_folder, "Fixed current")]:
        h = np.genfromtxt(Path(folder) / "thermal_history.csv", delimiter=",", names=True)
        axs[0, 0].plot(h["time_s"], h["coil_temperature_K"], label=label)
        axs[0, 1].plot(h["time_s"], h["coil_current_A"], label=label)
        axs[1, 0].plot(h["time_s"], h["coil_joule_power_W"], label=label)
        axs[1, 1].plot(h["time_s"], h["B_peak_proxy_T"] * 1e3, label=label)
    for ax, title, ylabel in zip(axs.ravel(),
                               ["Coil temperature", "Coil current", "Resistive heating", "Illustrative field amplitude"],
                               ["Temperature (K)", "Current (A)", "Power (W)", "B proxy (mT)"]):
        ax.set(title=title, xlabel="Time (s)", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("Nonlinear thermal / coil comparison\nPrescribed wall heating; same initial current and coil temperature", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    figure = case_figure(args.case)
    target = args.output or args.case / "diagnostics.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)
    print(target.resolve())


if __name__ == "__main__":
    main()
