"""PINN Structural Analysis Platform."""

from .networks import PINN, DeepPINN
from .physics import LinearElasticity2D, LinearElasticity3D, MaterialProperties
from .geometry import (
    Rectangle, LShapedDomain, PlateWithHole, Box,
    BoundaryCondition, BCType
)
from .solvers import StaticSolver2D
from .utils import (
    plot_displacement_2d,
    plot_stress_2d,
    plot_deformed_shape_2d,
    plot_training_history
)

__version__ = "0.1.0"

__all__ = [
    'PINN',
    'DeepPINN',
    'LinearElasticity2D',
    'LinearElasticity3D',
    'MaterialProperties',
    'Rectangle',
    'LShapedDomain',
    'PlateWithHole',
    'Box',
    'BoundaryCondition',
    'BCType',
    'StaticSolver2D',
    'plot_displacement_2d',
    'plot_stress_2d',
    'plot_deformed_shape_2d',
    'plot_training_history',
]
