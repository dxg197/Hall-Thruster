"""Milestone interfaces. Unsupported predictive solvers fail explicitly."""
from typing import Protocol
import numpy as np


class MagneticFieldProvider(Protocol):
    def sample(self, positions_m: np.ndarray, current_A: np.ndarray, temperatures_K: np.ndarray) -> np.ndarray:
        """Return B [tesla] with shape (particle_count, 3)."""


class ElectronTransportSolver:
    def solve(self, *args, **kwargs):
        raise NotImplementedError("Milestone: conservative quasineutral electron current and energy equations with sheath BCs")


class AxisymmetricHybridPIC:
    def step(self, *args, **kwargs):
        raise NotImplementedError("Milestone: r-z ion/neutral particles, cylindrical weights, charge-state reactions, and electron fluid coupling")


class PlasmaWallBoundary:
    def interact(self, *args, **kwargs):
        raise NotImplementedError("Milestone: sheath-consistent particle/energy flux, secondary emission, recycling, and material model")
