"""Reduced Hall-thruster framework. This package is not a validated hybrid-PIC solver."""
from .config import Config, load_config
from .simulation import SimulationResult, run_simulation, write_results
from .thermal import run_thermal_transient

__version__ = "0.3.0"
__all__ = ["Config", "load_config", "SimulationResult", "run_simulation", "write_results", "run_thermal_transient"]
