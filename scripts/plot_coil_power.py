"""Plot the saved standalone winding example; requires the [plots] extra."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_coil_power(result_directory):
    directory = Path(result_directory)
    history = np.genfromtxt(directory/"history.csv", delimiter=",", names=True)
    metadata = json.loads((directory/"metadata.json").read_text())
    config, run = metadata["configuration"], metadata["run"]
    startup = history["time_s"] <= config["run"]["startup_duration_s"]*(1+1e-12)
    warmed = history["time_s"] >= config["run"]["startup_duration_s"]*(1-1e-12)
    t = history["time_s"]
    fig, axes = plt.subplots(4, 2, figsize=(13, 15))
    ax = axes.ravel()
    ax[0].plot(t[startup]*1e3, history["current_A"][startup], label="Resolved RL rise")
    refined_path = directory/"refinement_history.csv"
    if refined_path.exists():
        refined = np.genfromtxt(refined_path, delimiter=",", names=True)
        use = refined["time_s"] <= config["run"]["startup_duration_s"]*(1+1e-12)
        ax[0].plot(refined["time_s"][use]*1e3, refined["current_A"][use], "--", lw=1, color="0.35", label="Finer time steps")
    ax[0].axhline(config["drive"]["max_current_A"], color="tab:red", ls=":", label="Current ceiling")
    ax[0].set(title="Startup current rises from zero", xlabel="Time (ms)", ylabel="Current (A)")
    ax[0].legend(fontsize=9)

    ax[1].plot(t[startup]*1e3, history["terminal_voltage_V"][startup], color="tab:orange")
    ax[1].axhline(config["drive"]["max_voltage_V"], color="0.35", ls=":")
    ax[1].set(title="Voltage falls as the power ceiling engages", xlabel="Time (ms)", ylabel="Terminal voltage (V)")

    ax[2].plot(t, history["input_power_W"], label="Supply input")
    ax[2].plot(t, history["joule_power_W"], "--", label="Copper Joule heating")
    ax[2].axhline(config["drive"]["power_limit_W"], color="tab:red", ls=":", label="Input-power ceiling")
    ax[2].set(title="Accepted midpoint powers", xlabel="Time (s)", ylabel="Power (W)")
    ax[2].legend(fontsize=9)

    ax[3].plot(t, history["temperature_K"]-273.15, color="tab:red")
    ax[3].set(title="Conductor warms while cooling to the environment", xlabel="Time (s)", ylabel="Uniform conductor temperature (°C)")

    ax[4].plot(t, history["resistance_ohm"], color="tab:purple")
    ax[4].set(title="Geometric conductor resistance increases with temperature", xlabel="Time (s)", ylabel="Resistance (ohm)")

    ax[5].plot(t[warmed], history["current_A"][warmed], color="tab:blue")
    ax[5].set(title="After startup, the power limit lowers current as R rises", xlabel="Time (s)", ylabel="Current after startup (A)")

    ax[6].plot(t[warmed], history["probe_B_magnitude_T"][warmed]*1e3, color="tab:green")
    probe = config["probe"]
    ax[6].set(title=f"Actual winding field at r={probe['r_m']*1e3:g} mm, z={probe['z_m']*1e3:g} mm",
              xlabel="Time (s)", ylabel="Probe magnetic-field magnitude (mT)")

    ax[7].plot(t, history["cumulative_input_energy_J"], color="black", label="Supplied electrical energy")
    ax[7].plot(t, history["cumulative_accounted_energy_J"], "--", color="tab:green", label="Stored + environmental transfer")
    ax[7].plot(t, history["cumulative_thermal_energy_change_J"], color="tab:red", label="Stored conductor heat")
    ax[7].plot(t, history["cumulative_environment_loss_J"], color="tab:blue", label="Transferred to environment")
    ax[7].set(title="Signed energy ledger closes", xlabel="Time (s)", ylabel="Energy relative to initial state (J)")
    ax[7].legend(fontsize=8)
    for panel in ax:
        panel.grid(alpha=.23)
    coil, drive = config["winding"], config["drive"]
    fig.suptitle(
        f"Illustrative circular winding: {coil['turns']} turns, {coil['radius_m']*1e3:g} mm radius\n"
        f"{drive['voltage_V']:g} V nominal, {drive['power_limit_W']:g} W input ceiling — vacuum field, no iron or plasma",
        fontsize=16, y=.99)
    fig.text(.02, .01,
             f"B and A follow the solved current through the circular-winding line integrals; no fitted B multiplier. "
             f"Final energy residual: {run['energy_residual_J']:.3g} J.\n"
             "Voltage/power samples are the last accepted substep midpoint; current/temperature/field samples are its endpoint. "
             "Geometry, thermal area and material values are illustrative.", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .95))
    figure_path = directory/"coil_power_overview.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    map_path = directory/"final_field_map.csv"
    results = [figure_path]
    if map_path.exists():
        fields = np.genfromtxt(map_path, delimiter=",", names=True)
        radius, axial = np.unique(fields["r_m"]), np.unique(fields["z_m"])
        shape = (len(radius), len(axial))
        magnitude = fields["B_magnitude_T"].reshape(shape)*1e3
        br, bz = fields["B_r_T"].reshape(shape), fields["B_z_T"].reshape(shape)
        fig, panel = plt.subplots(figsize=(8.5, 6), layout="constrained")
        contour = panel.contourf(axial*1e3, radius*1e3, magnitude, levels=22, cmap="viridis")
        panel.streamplot(axial*1e3, radius*1e3, bz, br, color="white", density=1.1, linewidth=.6)
        panel.plot(probe["z_m"]*1e3, probe["r_m"]*1e3, "o", color="tab:red", markersize=7, label="Recorded channel probe")
        panel.set(xlabel="Axial coordinate z (mm)", ylabel="Radius r (mm)",
                  title=f"Final vacuum winding field: I={run['current_final_A']:.4f} A at t={run['duration_s']:g} s\n"
                        f"Closed source loop at r={coil['radius_m']*1e3:g} mm, z={coil['axial_position_m']*1e3:g} mm")
        panel.legend(loc="lower left", fontsize=9)
        fig.colorbar(contour, ax=panel, label="Magnetic-field magnitude (mT)")
        field_figure = directory/"coil_field_map.png"
        fig.savefig(field_figure, dpi=180)
        plt.close(fig)
        results.append(field_figure)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", nargs="?", default="sample_results/coil_power")
    args = parser.parse_args()
    for path in plot_coil_power(args.result_directory):
        print(path.resolve())


if __name__ == "__main__":
    main()
