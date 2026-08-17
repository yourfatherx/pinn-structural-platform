"""Solvers for different analysis types."""

from .static import StaticSolver2D
from .dynamic import DynamicSolver2D
from .nonlinear import NonlinearSolver2D
from .eigenvalue import ModalAnalysis2D, BucklingAnalysis2D
from .thermal import SteadyThermalSolver2D, ThermoMechanicalSolver2D
from .seismic import SeismicSolver2D

__all__ = [
    'StaticSolver2D',
    'DynamicSolver2D',
    'NonlinearSolver2D',
    'ModalAnalysis2D',
    'BucklingAnalysis2D',
    'SteadyThermalSolver2D',
    'ThermoMechanicalSolver2D',
    'SeismicSolver2D',
]
