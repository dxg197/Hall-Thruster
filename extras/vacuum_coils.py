"""Axisymmetric vacuum circular-coil field reference (SI units).

This independent reference integrates Biot-Savart, not an iron-core Hall
thruster magnetostatic solution.  It is not coupled to the v0 discharge.
It provides a vector-map format and a useful analytic verification target.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MU0 = 1.25663706212e-6  # H/m; precision is immaterial to this reference.


@dataclass(frozen=True)
class CircularCoil:
    radius_m: float
    axial_position_m: float
    ampere_turns: float

    def __post_init__(self):
        if not all(np.isfinite(v) for v in vars(self).values()):
            raise ValueError("Coil inputs must be finite.")
        if self.radius_m <= 0:
            raise ValueError("Coil radius must be positive.")


def vacuum_field(r_m, z_m, coils, *, n_phi=512, wire_exclusion_m=1e-5):
    """Return (Br, Bz), Tesla, for broadcast-compatible r and z arrays.

    Positive ampere_turns means counterclockwise current viewed from +z.
    Periodic trapezoidal quadrature is spectrally accurate away from wires.
    Filament-near evaluations are rejected instead of regularizing a singular
    current distribution into an undocumented finite wire model.
    """
    if not isinstance(n_phi, int) or n_phi < 32:
        raise ValueError("n_phi must be an integer >= 32.")
    if not np.isfinite(wire_exclusion_m) or wire_exclusion_m <= 0:
        raise ValueError("wire_exclusion_m must be positive and finite.")
    r, z = np.broadcast_arrays(np.asarray(r_m, float), np.asarray(z_m, float))
    if np.any(r < 0) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(z)):
        raise ValueError("Coordinates must be finite with r >= 0.")
    original_shape = r.shape
    rf, zf = r.ravel(), z.ravel()
    br, bz = np.zeros_like(rf), np.zeros_like(rf)
    phi = (2 * np.pi / n_phi) * np.arange(n_phi)
    cos_phi = np.cos(phi)[None, :]
    for coil in coils:
        a = coil.radius_m
        dz_all = zf - coil.axial_position_m
        if np.any(np.hypot(rf - a, dz_all) <= wire_exclusion_m):
            raise ValueError("Requested point is inside the filament exclusion radius.")
        prefactor = MU0 * coil.ampere_turns / (2 * n_phi)
        for start in range(0, rf.size, 128):
            sl = slice(start, min(start + 128, rf.size))
            rr, dz = rf[sl, None], dz_all[sl, None]
            distance2 = rr * rr + a * a - 2 * a * rr * cos_phi + dz * dz
            inv_distance3 = distance2 ** -1.5
            br[sl] += prefactor * np.sum(a * cos_phi * dz * inv_distance3, axis=1)
            bz[sl] += prefactor * np.sum((a * a - a * rr * cos_phi) * inv_distance3, axis=1)
    br[rf == 0] = 0.0
    return br.reshape(original_shape), bz.reshape(original_shape)


def on_axis_field(z_m, coil):
    dz = np.asarray(z_m, float) - coil.axial_position_m
    a = coil.radius_m
    return MU0 * coil.ampere_turns * a * a / (2 * (a * a + dz * dz) ** 1.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sample_results/vacuum_map"))
    parser.add_argument("--plot", action="store_true", help="Requires matplotlib.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    coils = [CircularCoil(0.025, 0.035, 600.0), CircularCoil(0.065, 0.035, -800.0)]
    r_axis = np.linspace(0.029, 0.060, 80)
    z_axis = np.linspace(-0.005, 0.055, 120)
    zz, rr = np.meshgrid(z_axis, r_axis)
    br, bz = vacuum_field(rr, zz, coils)
    with (args.output / "field_map.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["r_m", "z_m", "B_r_T", "B_z_T"])
        writer.writerows(zip(rr.ravel(), zz.ravel(), br.ravel(), bz.ravel()))
    metadata = {
        "model": "vacuum_circular_filaments_Biot_Savart",
        "units": {"coordinates": "m", "field": "T", "coil_excitation": "A turns"},
        "coils": [vars(c) for c in coils],
        "n_phi": 512,
        "coupled_to_starter_discharge": False,
        "limitations": ["No iron yoke or pole pieces", "No B-H saturation or hysteresis",
                        "No plasma self-field", "Illustrative geometry; not a real thruster design"],
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
        magnitude = np.hypot(br, bz) * 1e3
        contour = ax.contourf(zz * 1e3, rr * 1e3, magnitude, levels=25, cmap="viridis")
        ax.streamplot(z_axis * 1e3, r_axis * 1e3, bz, br, color="white", density=1.1, linewidth=0.6)
        ax.add_patch(Rectangle((0, 35), 25, 15, fill=False, lw=2, edgecolor="orange"))
        ax.text(1, 35.8, "Illustrative channel", color="orange", fontsize=9)
        ax.set(xlabel="Axial position z (mm)", ylabel="Radius r (mm)",
               title="Vacuum coil field reference - no iron or plasma response")
        fig.colorbar(contour, ax=ax, label="Magnetic field magnitude (mT)")
        fig.savefig(args.output / "vacuum_field_map.png", dpi=180)
        plt.close(fig)
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
