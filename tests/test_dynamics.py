"""
Tests for dynamic and modal physics modules.
"""

import pytest
import torch
import numpy as np

from src.physics import MaterialProperties
from src.physics.dynamics import DynamicElasticity2D


class TestDynamicElasticity2D:
    """Tests for DynamicElasticity2D physics."""

    @pytest.fixture
    def steel_dynamic(self):
        mat = MaterialProperties(E=210e9, nu=0.3, rho=7850.0)
        return DynamicElasticity2D(mat, plane_stress=True)

    def test_initialization(self, steel_dynamic):
        assert steel_dynamic.E == 210e9
        assert steel_dynamic.nu == 0.3
        assert steel_dynamic.rho == 7850.0

    def test_dynamic_residual_shape(self, steel_dynamic):
        """Output tensors have correct shapes."""
        batch = 20
        u = torch.zeros(batch, 2)
        # space-time grads: [∂/∂x, ∂/∂y, ∂/∂t]
        u_x = torch.zeros(batch, 3)
        u_y = torch.zeros(batch, 3)
        u_tt = torch.zeros(batch, 2)

        out = steel_dynamic.dynamic_residual(u, u_x, u_y, u_tt)
        sigma_xx, sigma_yy, sigma_xy, inertia_x, inertia_y, f_x, f_y = out

        assert sigma_xx.shape == (batch, 1)
        assert sigma_yy.shape == (batch, 1)
        assert sigma_xy.shape == (batch, 1)
        assert inertia_x.shape == (batch, 1)
        assert inertia_y.shape == (batch, 1)

    def test_zero_displacement_zero_inertia(self, steel_dynamic):
        """Zero displacement and zero acceleration -> zero inertia."""
        batch = 10
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 3)
        u_y = torch.zeros(batch, 3)
        u_tt = torch.zeros(batch, 2)

        _, _, _, inertia_x, inertia_y, _, _ = steel_dynamic.dynamic_residual(
            u, u_x, u_y, u_tt
        )

        assert torch.allclose(inertia_x, torch.zeros_like(inertia_x), atol=1e-10)
        assert torch.allclose(inertia_y, torch.zeros_like(inertia_y), atol=1e-10)

    def test_inertia_scales_with_rho(self):
        """Inertia term is proportional to density."""
        mat1 = MaterialProperties(E=210e9, nu=0.3, rho=1000.0)
        mat2 = MaterialProperties(E=210e9, nu=0.3, rho=2000.0)
        phys1 = DynamicElasticity2D(mat1)
        phys2 = DynamicElasticity2D(mat2)

        batch = 5
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 3)
        u_y = torch.zeros(batch, 3)
        acc = 5.0
        u_tt = torch.full((batch, 2), acc)

        _, _, _, i_x1, _, _, _ = phys1.dynamic_residual(u, u_x, u_y, u_tt)
        _, _, _, i_x2, _, _, _ = phys2.dynamic_residual(u, u_x, u_y, u_tt)

        # Inertia2 = 2 * Inertia1
        assert torch.allclose(i_x2, 2 * i_x1, rtol=1e-5)

    def test_inertia_correct_value(self, steel_dynamic):
        """ρ * ü gives numerically correct inertia."""
        batch = 5
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 3)
        u_y = torch.zeros(batch, 3)
        acc_x = 3.0
        u_tt = torch.zeros(batch, 2)
        u_tt[:, 0] = acc_x

        _, _, _, inertia_x, inertia_y, _, _ = steel_dynamic.dynamic_residual(
            u, u_x, u_y, u_tt
        )

        expected = steel_dynamic.rho * acc_x
        assert torch.allclose(inertia_x, torch.full_like(inertia_x, expected), rtol=1e-5)
        assert torch.allclose(inertia_y, torch.zeros_like(inertia_y), atol=1e-10)

    def test_spatial_gradients_used_for_stress(self, steel_dynamic):
        """Time component of gradient is ignored for stress computation."""
        batch = 8
        u = torch.zeros(batch, 2)

        alpha = 0.001
        # Spatial extension: ∂ux/∂x = alpha, all others zero
        u_x_st = torch.zeros(batch, 3)
        u_x_st[:, 0] = alpha  # ∂ux/∂x only
        u_y_st = torch.zeros(batch, 3)

        # Add large time component (should not affect stress)
        u_x_st[:, 2] = 1000.0  # ∂ux/∂t
        u_tt = torch.zeros(batch, 2)

        sigma_xx, sigma_yy, sigma_xy, _, _, _, _ = steel_dynamic.dynamic_residual(
            u, u_x_st, u_y_st, u_tt
        )

        # Expected stress from spatial strain only
        lmbda = steel_dynamic.lmbda
        mu = steel_dynamic.mu
        expected_xx = (lmbda + 2 * mu) * alpha
        expected_yy = lmbda * alpha

        assert torch.allclose(sigma_xx, torch.full_like(sigma_xx, expected_xx), rtol=1e-4)
        assert torch.allclose(sigma_yy, torch.full_like(sigma_yy, expected_yy), rtol=1e-4)
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e-8)

    def test_modal_mass_contribution(self, steel_dynamic):
        """Modal mass matrix contrib = rho * phi."""
        batch = 10
        phi = torch.rand(batch, 2)
        mass_contrib = steel_dynamic.modal_mass_matrix_contrib(phi)

        expected = steel_dynamic.rho * phi
        assert torch.allclose(mass_contrib, expected, rtol=1e-6)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
