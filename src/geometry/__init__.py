"""Geometry and domain definitions."""

from .domain import (
    Domain2D,
    Domain3D,
    Rectangle,
    LShapedDomain,
    PlateWithHole,
    Box,
    BoundaryCondition,
    BCType
)

__all__ = [
    'Domain2D',
    'Domain3D',
    'Rectangle',
    'LShapedDomain',
    'PlateWithHole',
    'Box',
    'BoundaryCondition',
    'BCType'
]
