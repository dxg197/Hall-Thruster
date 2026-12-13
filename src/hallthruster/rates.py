"""Ionization-rate interfaces. No measured xenon rate dataset is bundled.

JSON tables must identify an electron TEMPERATURE axis in eV, Maxwellian EEDF,
reaction, output units, citation, and provenance. Mean electron energy is a
different quantity; it is deliberately rejected instead of silently converted.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class SyntheticDemoRate:
    def __init__(self, prefactor_m3_s=2e-13, threshold_eV=12.13, ionization_energy_eV=12.13):
        self.prefactor = float(prefactor_m3_s)
        self.threshold_eV = float(threshold_eV)
        self.ionization_energy_eV = float(ionization_energy_eV)
        if self.prefactor < 0 or self.threshold_eV < 0 or self.ionization_energy_eV <= 0:
            raise ValueError("Rate coefficients must be nonnegative")
        self.metadata = {"kind": "synthetic_demo", "validated": False,
                         "axis": "electron_temperature_eV", "units": "m3/s",
                         "ionization_energy_eV": self.ionization_energy_eV,
                         "warning": "Pedagogical formula only; replace before physical validation."}

    def __call__(self, temperature_eV):
        t = np.asarray(temperature_eV, dtype=float)
        if np.any(~np.isfinite(t)) or np.any(t <= 0):
            raise ValueError("Electron temperature must be finite and positive")
        return self.prefactor * np.sqrt(t / 20.0) * np.exp(-self.threshold_eV / t)


class TabulatedRate:
    def __init__(self, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.metadata = data.get("metadata", {})
        required = {"axis": "electron_temperature_eV", "rate_units": "m3/s",
                    "eedf": "Maxwellian", "reaction": "Xe + e -> Xe+ + 2e"}
        for key, value in required.items():
            if self.metadata.get(key) != value:
                raise ValueError(f"Rate-table metadata {key} must be {value!r}")
        if not self.metadata.get("source") or not self.metadata.get("provenance"):
            raise ValueError("Rate table must include source and provenance")
        self.ionization_energy_eV = float(self.metadata.get("ionization_energy_eV", 0))
        if not np.isfinite(self.ionization_energy_eV) or self.ionization_energy_eV <= 0:
            raise ValueError("Rate table must declare a positive ionization_energy_eV independent of its rate fit")
        self.t = np.asarray(data["electron_temperature_eV"], dtype=float)
        self.k = np.asarray(data["rate_m3_s"], dtype=float)
        if self.t.ndim != 1 or len(self.t) < 2 or self.k.shape != self.t.shape:
            raise ValueError("Rate table requires equal one-dimensional arrays of length >= 2")
        if np.any(~np.isfinite(self.t)) or np.any(~np.isfinite(self.k)) or np.any(np.diff(self.t) <= 0) or np.any(self.t <= 0) or np.any(self.k < 0):
            raise ValueError("Rate table axes must increase; rates must be finite and nonnegative")

    def __call__(self, temperature_eV):
        t = np.asarray(temperature_eV, dtype=float)
        if np.any(~np.isfinite(t)) or np.any(t < self.t[0]) or np.any(t > self.t[-1]):
            raise ValueError("Requested Te is outside rate table; extrapolation is prohibited")
        return np.interp(t, self.t, self.k)


def build_rate(config):
    p = config.plasma
    if p.rate_model == "table":
        return TabulatedRate(p.rate_table)
    return SyntheticDemoRate(p.synthetic_rate_prefactor_m3_s, p.synthetic_threshold_eV, p.ionization_energy_eV)
