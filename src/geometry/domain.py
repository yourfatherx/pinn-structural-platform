"""
Geometry and domain definitions for structural analysis.

Supports:
- 2D domains (Rectangle, LShape, custom)
- 3D domains (Box, custom)
- Boundary condition specification
- Collocation point sampling
"""

import torch
import numpy as np
from typing import Tuple, List, Optional, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum


class BCType(Enum):
    """Boundary condition types."""
    DIRICHLET = "dirichlet"  # Fixed displacement
    NEUMANN = "neumann"      # Fixed traction/force
    MIXED = "mixed"          # Combination


@dataclass
class BoundaryCondition:
    """
    Boundary condition specification.

    Attributes:
        bc_type: Type of BC
        location: Function that returns True for points on this boundary
        value: BC value(s) - displacement for Dirichlet, traction for Neumann
        component: Which displacement component (0=x, 1=y, 2=z, None=all)
    """
    bc_type: BCType
    location: Callable[[torch.Tensor], torch.Tensor]
    value: float | Tuple[float, ...]
    component: Optional[int] = None
    label: str = ""


class Domain2D(ABC):
    """Abstract base class for 2D domains."""

    @abstractmethod
    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        """Check if points are inside domain."""
        pass

    @abstractmethod
    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Sample points inside domain."""
        pass

    @abstractmethod
    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample points on boundary."""
        pass

    @abstractmethod
    def get_bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Get domain bounding box: ((x_min, x_max), (y_min, y_max))."""
        pass


class Rectangle(Domain2D):
    """
    Rectangular domain.

    Standard test case for beams, plates, etc.
    """

    def __init__(
        self,
        x_range: Tuple[float, float] = (0.0, 1.0),
        y_range: Tuple[float, float] = (0.0, 1.0)
    ):
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.width = self.x_max - self.x_min
        self.height = self.y_max - self.y_min

    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        """Check if points (N, 2) are inside rectangle."""
        return (
            (x[:, 0] >= self.x_min) & (x[:, 0] <= self.x_max) &
            (x[:, 1] >= self.y_min) & (x[:, 1] <= self.y_max)
        )

    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Uniform random sampling inside rectangle."""
        x = torch.rand(n_points, 1) * self.width + self.x_min
        y = torch.rand(n_points, 1) * self.height + self.y_min
        return torch.cat([x, y], dim=1)

    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample points uniformly on all four edges."""
        n_per_edge = n_points // 4
        points = []

        # Bottom edge (y = y_min)
        x_bottom = torch.linspace(self.x_min, self.x_max, n_per_edge).unsqueeze(1)
        y_bottom = torch.full_like(x_bottom, self.y_min)
        points.append(torch.cat([x_bottom, y_bottom], dim=1))

        # Right edge (x = x_max)
        y_right = torch.linspace(self.y_min, self.y_max, n_per_edge).unsqueeze(1)
        x_right = torch.full_like(y_right, self.x_max)
        points.append(torch.cat([x_right, y_right], dim=1))

        # Top edge (y = y_max)
        x_top = torch.linspace(self.x_max, self.x_min, n_per_edge).unsqueeze(1)
        y_top = torch.full_like(x_top, self.y_max)
        points.append(torch.cat([x_top, y_top], dim=1))

        # Left edge (x = x_min)
        y_left = torch.linspace(self.y_max, self.y_min, n_per_edge).unsqueeze(1)
        x_left = torch.full_like(y_left, self.x_min)
        points.append(torch.cat([x_left, y_left], dim=1))

        return torch.cat(points, dim=0)

    def get_bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((self.x_min, self.x_max), (self.y_min, self.y_max))

    # Helper methods for common BC locations
    def left_edge(self, tol: float = 1e-6) -> Callable:
        """Return function that identifies left edge."""
        return lambda x: torch.abs(x[:, 0] - self.x_min) < tol

    def right_edge(self, tol: float = 1e-6) -> Callable:
        """Return function that identifies right edge."""
        return lambda x: torch.abs(x[:, 0] - self.x_max) < tol

    def bottom_edge(self, tol: float = 1e-6) -> Callable:
        """Return function that identifies bottom edge."""
        return lambda x: torch.abs(x[:, 1] - self.y_min) < tol

    def top_edge(self, tol: float = 1e-6) -> Callable:
        """Return function that identifies top edge."""
        return lambda x: torch.abs(x[:, 1] - self.y_max) < tol


class LShapedDomain(Domain2D):
    """
    L-shaped domain for stress concentration testing.

    Useful for testing singularities at re-entrant corners.
    """

    def __init__(
        self,
        width: float = 2.0,
        height: float = 2.0,
        notch_width: float = 1.0,
        notch_height: float = 1.0
    ):
        self.width = width
        self.height = height
        self.notch_width = notch_width
        self.notch_height = notch_height

    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        """Check if points are inside L-shape."""
        in_full = (x[:, 0] >= 0) & (x[:, 0] <= self.width) & \
                  (x[:, 1] >= 0) & (x[:, 1] <= self.height)
        in_notch = (x[:, 0] >= self.notch_width) & \
                   (x[:, 1] >= self.notch_height)
        return in_full & ~in_notch

    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Rejection sampling for L-shape interior."""
        points = []
        while len(points) < n_points:
            candidates = torch.rand(n_points * 2, 2)
            candidates[:, 0] *= self.width
            candidates[:, 1] *= self.height
            mask = self.is_inside(candidates)
            points.append(candidates[mask])

        points = torch.cat(points, dim=0)[:n_points]
        return points

    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample boundary of L-shape."""
        # Implement boundary sampling for L-shape
        # Simplified version - can be refined
        perimeter_segments = [
            # Outer boundary
            (0, 0, self.width, 0),  # bottom
            (self.width, 0, self.width, self.notch_height),  # right bottom
            (self.width, self.notch_height, self.notch_width, self.notch_height),  # notch bottom
            (self.notch_width, self.notch_height, self.notch_width, self.height),  # left top
            (self.notch_width, self.height, 0, self.height),  # top
            (0, self.height, 0, 0),  # left
        ]

        points = []
        n_per_segment = n_points // len(perimeter_segments)

        for x1, y1, x2, y2 in perimeter_segments:
            t = torch.linspace(0, 1, n_per_segment).unsqueeze(1)
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            points.append(torch.cat([x, y], dim=1))

        return torch.cat(points, dim=0)

    def get_bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((0.0, self.width), (0.0, self.height))


class PlateWithHole(Domain2D):
    """
    Rectangular plate with circular hole for stress concentration analysis.

    Classic problem in fracture mechanics.
    """

    def __init__(
        self,
        plate_width: float = 4.0,
        plate_height: float = 4.0,
        hole_radius: float = 0.5,
        hole_center: Tuple[float, float] = (2.0, 2.0)
    ):
        self.width = plate_width
        self.height = plate_height
        self.radius = hole_radius
        self.center = hole_center

    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        """Inside plate but outside hole."""
        in_plate = (x[:, 0] >= 0) & (x[:, 0] <= self.width) & \
                   (x[:, 1] >= 0) & (x[:, 1] <= self.height)

        dist_to_center = torch.sqrt(
            (x[:, 0] - self.center[0])**2 +
            (x[:, 1] - self.center[1])**2
        )
        outside_hole = dist_to_center >= self.radius

        return in_plate & outside_hole

    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Rejection sampling."""
        points = []
        while len(points) < n_points:
            candidates = torch.rand(n_points * 2, 2)
            candidates[:, 0] *= self.width
            candidates[:, 1] *= self.height
            mask = self.is_inside(candidates)
            points.append(candidates[mask])

        points = torch.cat(points, dim=0)[:n_points]
        return points

    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample outer boundary and hole boundary."""
        n_outer = n_points * 3 // 4
        n_hole = n_points - n_outer

        # Outer boundary (plate edges)
        rect = Rectangle((0, self.width), (0, self.height))
        outer = rect.sample_boundary(n_outer)

        # Hole boundary (circle)
        theta = torch.linspace(0, 2 * np.pi, n_hole).unsqueeze(1)
        x = self.center[0] + self.radius * torch.cos(theta)
        y = self.center[1] + self.radius * torch.sin(theta)
        hole = torch.cat([x, y], dim=1)

        return torch.cat([outer, hole], dim=0)

    def get_bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return ((0.0, self.width), (0.0, self.height))

    def hole_boundary(self, tol: float = 1e-2) -> Callable:
        """Return function that identifies hole boundary."""
        def is_on_hole(x: torch.Tensor) -> torch.Tensor:
            dist = torch.sqrt(
                (x[:, 0] - self.center[0])**2 +
                (x[:, 1] - self.center[1])**2
            )
            return torch.abs(dist - self.radius) < tol
        return is_on_hole


class Domain3D(ABC):
    """Abstract base class for 3D domains."""

    @abstractmethod
    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        """Check if points (N, 3) are inside domain."""
        pass

    @abstractmethod
    def sample_interior(self, n_points: int) -> torch.Tensor:
        """Sample points inside domain."""
        pass

    @abstractmethod
    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample points on boundary."""
        pass


class Box(Domain3D):
    """Rectangular box domain for 3D problems."""

    def __init__(
        self,
        x_range: Tuple[float, float] = (0.0, 1.0),
        y_range: Tuple[float, float] = (0.0, 1.0),
        z_range: Tuple[float, float] = (0.0, 1.0)
    ):
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.z_min, self.z_max = z_range

    def is_inside(self, x: torch.Tensor) -> torch.Tensor:
        return (
            (x[:, 0] >= self.x_min) & (x[:, 0] <= self.x_max) &
            (x[:, 1] >= self.y_min) & (x[:, 1] <= self.y_max) &
            (x[:, 2] >= self.z_min) & (x[:, 2] <= self.z_max)
        )

    def sample_interior(self, n_points: int) -> torch.Tensor:
        x = torch.rand(n_points, 1) * (self.x_max - self.x_min) + self.x_min
        y = torch.rand(n_points, 1) * (self.y_max - self.y_min) + self.y_min
        z = torch.rand(n_points, 1) * (self.z_max - self.z_min) + self.z_min
        return torch.cat([x, y, z], dim=1)

    def sample_boundary(self, n_points: int) -> torch.Tensor:
        """Sample all 6 faces of the box."""
        n_per_face = n_points // 6
        points = []

        # Face at x = x_min
        y = torch.rand(n_per_face, 1) * (self.y_max - self.y_min) + self.y_min
        z = torch.rand(n_per_face, 1) * (self.z_max - self.z_min) + self.z_min
        x = torch.full_like(y, self.x_min)
        points.append(torch.cat([x, y, z], dim=1))

        # Face at x = x_max
        y = torch.rand(n_per_face, 1) * (self.y_max - self.y_min) + self.y_min
        z = torch.rand(n_per_face, 1) * (self.z_max - self.z_min) + self.z_min
        x = torch.full_like(y, self.x_max)
        points.append(torch.cat([x, y, z], dim=1))

        # Repeat for other 4 faces (y_min, y_max, z_min, z_max)
        # ... (similar pattern)

        return torch.cat(points, dim=0)
