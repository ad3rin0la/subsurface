"""
n2bio.simulation
================
Simulation sub-package for the N2Bio framework.

Exports
-------
BiologicalState      : State vector dataclass for a single grid cell.
LifecyclePhase       : IntEnum of biological lifecycle phases (0-4).
LifecycleClassifier  : Rule-based lifecycle phase classifier.
N2BioBatchSolver     : ODE solver for well-mixed batch reactor.
simulate_reservoir_3d: 3D structured-grid reservoir simulation.
"""

from .state import BiologicalState
from .lifecycle import LifecyclePhase, LifecycleClassifier
from .solver import N2BioBatchSolver
from .reservoir_3d import simulate_reservoir_3d
from .fracture_matrix import simulate_fracture_matrix
from .compositional_3d import simulate_compositional_reservoir_3d

__all__ = [
    "BiologicalState",
    "LifecyclePhase",
    "LifecycleClassifier",
    "N2BioBatchSolver",
    "simulate_reservoir_3d",
    "simulate_compositional_reservoir_3d",
    "simulate_fracture_matrix",
]
