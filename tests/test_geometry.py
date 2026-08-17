"""
Unit tests for geometry and domain definitions.
"""

import pytest
import torch
import numpy as np

from src.geometry import Rectangle, LShapedDomain, PlateWithHole, Box, BoundaryCondition, BCType


class TestRectangle:
    """Test rectangular domain."""

    def test_initialization(self):
        """Test rectangle creation."""
        rect = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 1.0))

        assert rect.x_min == 0.0
        assert rect.x_max == 10.0
        assert rect.y_min == 0.0
        assert rect.y_max == 1.0
        assert rect.width == 10.0
        assert rect.height == 1.0

    def test_is_inside(self):
        """Test point inside/outside detection."""
        rect = Rectangle(x_range=(0.0, 1.0), y_range=(0.0, 1.0))

        # Points inside
        inside = torch.tensor([[0.5, 0.5], [0.1, 0.9], [0.9, 0.1]])
        assert rect.is_inside(inside).all()

        # Points outside
        outside = torch.tensor([[-0.1, 0.5], [0.5, 1.1], [1.1, 0.5]])
        assert not rect.is_inside(outside).any()

        # Points on boundary (should be inside)
        boundary = torch.tensor([[0.0, 0.5], [1.0, 0.5], [0.5, 0.0], [0.5, 1.0]])
        assert rect.is_inside(boundary).all()

    def test_sample_interior(self):
        """Test interior point sampling."""
        rect = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 5.0))
        n_points = 1000

        points = rect.sample_interior(n_points)

        assert points.shape == (n_points, 2)
        assert rect.is_inside(points).all()

        # Check distribution
        assert points[:, 0].min() >= 0.0
        assert points[:, 0].max() <= 10.0
        assert points[:, 1].min() >= 0.0
        assert points[:, 1].max() <= 5.0

    def test_sample_boundary(self):
        """Test boundary point sampling."""
        rect = Rectangle(x_range=(0.0, 1.0), y_range=(0.0, 1.0))
        n_points = 400

        points = rect.sample_boundary(n_points)

        assert points.shape[0] == n_points
        assert points.shape[1] == 2

        # All points should be on boundary
        tol = 1e-6
        on_boundary = (
            (torch.abs(points[:, 0] - 0.0) < tol) |
            (torch.abs(points[:, 0] - 1.0) < tol) |
            (torch.abs(points[:, 1] - 0.0) < tol) |
            (torch.abs(points[:, 1] - 1.0) < tol)
        )
        assert on_boundary.all()

    def test_boundary_detection(self):
        """Test boundary edge detection functions."""
        rect = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 1.0))

        # Test left edge
        left_points = torch.tensor([[0.0, 0.5], [0.0, 0.1], [0.0, 0.9]])
        assert rect.left_edge()(left_points).all()

        # Test right edge
        right_points = torch.tensor([[10.0, 0.5]])
        assert rect.right_edge()(right_points).all()

        # Test top edge
        top_points = torch.tensor([[5.0, 1.0]])
        assert rect.top_edge()(top_points).all()

        # Test bottom edge
        bottom_points = torch.tensor([[5.0, 0.0]])
        assert rect.bottom_edge()(bottom_points).all()

    def test_get_bounds(self):
        """Test bounding box retrieval."""
        rect = Rectangle(x_range=(2.0, 8.0), y_range=(-1.0, 3.0))
        bounds = rect.get_bounds()

        assert bounds == ((2.0, 8.0), (-1.0, 3.0))


class TestLShapedDomain:
    """Test L-shaped domain."""

    def test_initialization(self):
        """Test L-shape creation."""
        lshape = LShapedDomain(width=2.0, height=2.0, notch_width=1.0, notch_height=1.0)

        assert lshape.width == 2.0
        assert lshape.height == 2.0
        assert lshape.notch_width == 1.0
        assert lshape.notch_height == 1.0

    def test_is_inside(self):
        """Test L-shape interior detection."""
        lshape = LShapedDomain(width=2.0, height=2.0, notch_width=1.0, notch_height=1.0)

        # Points in L-shape
        inside = torch.tensor([
            [0.5, 0.5],   # Bottom left part
            [0.5, 1.5],   # Top left part
            [1.5, 0.5],   # Bottom right part
        ])
        assert lshape.is_inside(inside).all()

        # Points in notch (should be outside)
        in_notch = torch.tensor([[1.5, 1.5]])
        assert not lshape.is_inside(in_notch).any()

    def test_sample_interior(self):
        """Test L-shape interior sampling."""
        lshape = LShapedDomain(width=2.0, height=2.0, notch_width=1.0, notch_height=1.0)
        n_points = 1000

        points = lshape.sample_interior(n_points)

        assert points.shape == (n_points, 2)
        assert lshape.is_inside(points).all()


class TestPlateWithHole:
    """Test plate with hole domain."""

    def test_initialization(self):
        """Test plate with hole creation."""
        plate = PlateWithHole(
            plate_width=4.0,
            plate_height=4.0,
            hole_radius=0.5,
            hole_center=(2.0, 2.0)
        )

        assert plate.width == 4.0
        assert plate.height == 4.0
        assert plate.radius == 0.5
        assert plate.center == (2.0, 2.0)

    def test_is_inside(self):
        """Test inside/outside detection with hole."""
        plate = PlateWithHole(
            plate_width=4.0,
            plate_height=4.0,
            hole_radius=0.5,
            hole_center=(2.0, 2.0)
        )

        # Far from hole
        inside = torch.tensor([[0.5, 0.5], [3.5, 3.5], [0.5, 3.5]])
        assert plate.is_inside(inside).all()

        # Inside hole
        in_hole = torch.tensor([[2.0, 2.0], [2.2, 2.0]])
        assert not plate.is_inside(in_hole).any()

        # Outside plate
        outside = torch.tensor([[-0.5, 2.0], [4.5, 2.0]])
        assert not plate.is_inside(outside).any()

    def test_sample_interior(self):
        """Test interior sampling avoiding hole."""
        plate = PlateWithHole(
            plate_width=4.0,
            plate_height=4.0,
            hole_radius=0.5,
            hole_center=(2.0, 2.0)
        )
        n_points = 1000

        points = plate.sample_interior(n_points)

        assert points.shape == (n_points, 2)
        assert plate.is_inside(points).all()

        # Check no points in hole
        dist = torch.sqrt((points[:, 0] - 2.0)**2 + (points[:, 1] - 2.0)**2)
        assert (dist >= 0.5).all()

    def test_hole_boundary_detection(self):
        """Test hole boundary detection."""
        plate = PlateWithHole(
            plate_width=4.0,
            plate_height=4.0,
            hole_radius=1.0,
            hole_center=(2.0, 2.0)
        )

        # Points on hole boundary
        theta = torch.linspace(0, 2 * np.pi, 100)
        x = 2.0 + 1.0 * torch.cos(theta)
        y = 2.0 + 1.0 * torch.sin(theta)
        hole_boundary = torch.stack([x, y], dim=1)

        is_on_hole = plate.hole_boundary(tol=0.05)(hole_boundary)
        assert is_on_hole.float().mean() > 0.9  # Most should be detected


class TestBox3D:
    """Test 3D box domain."""

    def test_initialization(self):
        """Test box creation."""
        box = Box(
            x_range=(0.0, 1.0),
            y_range=(0.0, 2.0),
            z_range=(0.0, 3.0)
        )

        assert box.x_min == 0.0
        assert box.x_max == 1.0
        assert box.y_max == 2.0
        assert box.z_max == 3.0

    def test_is_inside(self):
        """Test 3D inside detection."""
        box = Box(x_range=(0.0, 1.0), y_range=(0.0, 1.0), z_range=(0.0, 1.0))

        # Inside points
        inside = torch.tensor([[0.5, 0.5, 0.5], [0.1, 0.2, 0.3]])
        assert box.is_inside(inside).all()

        # Outside points
        outside = torch.tensor([[-0.1, 0.5, 0.5], [0.5, 1.5, 0.5]])
        assert not box.is_inside(outside).any()

    def test_sample_interior_3d(self):
        """Test 3D interior sampling."""
        box = Box(x_range=(0.0, 5.0), y_range=(0.0, 3.0), z_range=(0.0, 2.0))
        n_points = 1000

        points = box.sample_interior(n_points)

        assert points.shape == (n_points, 3)
        assert box.is_inside(points).all()

        # Check bounds
        assert points[:, 0].min() >= 0.0 and points[:, 0].max() <= 5.0
        assert points[:, 1].min() >= 0.0 and points[:, 1].max() <= 3.0
        assert points[:, 2].min() >= 0.0 and points[:, 2].max() <= 2.0


class TestBoundaryConditions:
    """Test boundary condition specification."""

    def test_dirichlet_bc(self):
        """Test Dirichlet BC creation."""
        rect = Rectangle()
        bc = BoundaryCondition(
            bc_type=BCType.DIRICHLET,
            location=rect.left_edge(),
            value=(0.0, 0.0),
            label="fixed"
        )

        assert bc.bc_type == BCType.DIRICHLET
        assert bc.value == (0.0, 0.0)
        assert bc.label == "fixed"

    def test_neumann_bc(self):
        """Test Neumann BC creation."""
        rect = Rectangle()
        bc = BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=rect.right_edge(),
            value=(0.0, -1000.0),
            component=1,
            label="load"
        )

        assert bc.bc_type == BCType.NEUMANN
        assert bc.component == 1

    def test_bc_location_function(self):
        """Test BC location function."""
        rect = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 1.0))

        bc = BoundaryCondition(
            bc_type=BCType.DIRICHLET,
            location=rect.left_edge(),
            value=0.0
        )

        # Test location function
        left_points = torch.tensor([[0.0, 0.5], [0.0, 0.7]])
        right_points = torch.tensor([[10.0, 0.5]])

        assert bc.location(left_points).all()
        assert not bc.location(right_points).any()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
