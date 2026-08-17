"""
Unit tests for physics modules.
"""

import pytest
import torch
import numpy as np

from src.physics import LinearElasticity2D, LinearElasticity3D, MaterialProperties


class TestMaterialProperties:
    """Test material properties."""

    def test_steel_properties(self):
        """Test typical steel properties."""
        steel = MaterialProperties(E=210e9, nu=0.3, rho=7850)

        assert steel.E == 210e9
        assert steel.nu == 0.3
        assert steel.rho == 7850

    def test_poisson_ratio_bounds(self):
        """Test valid Poisson's ratio range."""
        # Valid range: -1 < ν < 0.5
        valid = MaterialProperties(E=1e9, nu=0.3)
        assert -1 < valid.nu < 0.5

        # Most engineering materials: 0 < ν < 0.5
        assert 0 < valid.nu < 0.5


class TestLinearElasticity2D:
    """Test 2D linear elasticity."""

    def test_initialization(self):
        """Test physics initialization."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material, plane_stress=True)

        assert physics.E == 210e9
        assert physics.nu == 0.3
        assert physics.plane_stress is True

    def test_lame_parameters(self):
        """Test Lamé parameter calculation."""
        material = MaterialProperties(E=210e9, nu=0.3)

        # Plane stress
        physics_ps = LinearElasticity2D(material, plane_stress=True)
        expected_mu = material.E / (2 * (1 + material.nu))
        expected_lambda = (material.E * material.nu) / (1 - material.nu**2)

        assert np.isclose(physics_ps.mu, expected_mu)
        assert np.isclose(physics_ps.lmbda, expected_lambda)

        # Plane strain (different formulas)
        physics_pe = LinearElasticity2D(material, plane_stress=False)
        expected_lambda_pe = (material.E * material.nu) / ((1 + material.nu) * (1 - 2 * material.nu))

        assert np.isclose(physics_pe.mu, expected_mu)
        assert np.isclose(physics_pe.lmbda, expected_lambda_pe)

    def test_stress_computation(self):
        """Test stress from displacement gradients."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material, plane_stress=True)

        # Simple uniform extension: u = [α*x, 0]
        # ε_xx = α, ε_yy = 0, ε_xy = 0
        batch_size = 10
        alpha = 0.001

        u = torch.tensor([[alpha, 0.0]], dtype=torch.float32).repeat(batch_size, 1)
        u_x = torch.tensor([[alpha, 0.0]], dtype=torch.float32).repeat(batch_size, 1)
        u_y = torch.tensor([[0.0, 0.0]], dtype=torch.float32).repeat(batch_size, 1)

        sigma_xx, sigma_yy, sigma_xy = physics.compute_stress(u, u_x, u_y)

        # Expected: σ_xx = (λ + 2μ) * α, σ_yy = λ * α, σ_xy = 0
        expected_xx = (physics.lmbda + 2 * physics.mu) * alpha
        expected_yy = physics.lmbda * alpha

        assert torch.allclose(sigma_xx, torch.full_like(sigma_xx, expected_xx), rtol=1e-5)
        assert torch.allclose(sigma_yy, torch.full_like(sigma_yy, expected_yy), rtol=1e-5)
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e-10)

    def test_strain_computation(self):
        """Test strain from displacement gradients."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material)

        # Pure shear: u = [0, γ*x]
        # ε_xy = γ/2
        batch_size = 10
        gamma = 0.002

        u_x = torch.tensor([[0.0, gamma]], dtype=torch.float32).repeat(batch_size, 1)
        u_y = torch.tensor([[0.0, 0.0]], dtype=torch.float32).repeat(batch_size, 1)

        epsilon_xx, epsilon_yy, epsilon_xy = physics.compute_strain(u_x, u_y)

        assert torch.allclose(epsilon_xx, torch.zeros_like(epsilon_xx), atol=1e-10)
        assert torch.allclose(epsilon_yy, torch.zeros_like(epsilon_yy), atol=1e-10)
        assert torch.allclose(epsilon_xy, torch.full_like(epsilon_xy, gamma/2), rtol=1e-5)

    def test_von_mises_stress(self):
        """Test von Mises stress calculation."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material)

        # Uniaxial tension: σ_xx = σ, others = 0
        sigma = 100e6  # 100 MPa
        batch_size = 10

        sigma_xx = torch.full((batch_size, 1), sigma)
        sigma_yy = torch.zeros((batch_size, 1))
        sigma_xy = torch.zeros((batch_size, 1))

        von_mises = physics.von_mises_stress(sigma_xx, sigma_yy, sigma_xy)

        # For uniaxial: σ_vm = σ_xx
        assert torch.allclose(von_mises, sigma_xx, rtol=1e-5)

    def test_von_mises_pure_shear(self):
        """Test von Mises for pure shear."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material)

        # Pure shear: σ_xy = τ, others = 0
        tau = 50e6
        batch_size = 10

        sigma_xx = torch.zeros((batch_size, 1))
        sigma_yy = torch.zeros((batch_size, 1))
        sigma_xy = torch.full((batch_size, 1), tau)

        von_mises = physics.von_mises_stress(sigma_xx, sigma_yy, sigma_xy)

        # For pure shear: σ_vm = sqrt(3) * τ
        expected = np.sqrt(3) * tau
        assert torch.allclose(von_mises, torch.full_like(von_mises, expected), rtol=1e-5)


class TestLinearElasticity3D:
    """Test 3D linear elasticity."""

    def test_initialization(self):
        """Test 3D physics initialization."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity3D(material)

        assert physics.E == 210e9
        assert physics.nu == 0.3

    def test_lame_parameters_3d(self):
        """Test 3D Lamé parameters."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity3D(material)

        expected_mu = material.E / (2 * (1 + material.nu))
        expected_lambda = (material.E * material.nu) / ((1 + material.nu) * (1 - 2 * material.nu))

        assert np.isclose(physics.mu, expected_mu)
        assert np.isclose(physics.lmbda, expected_lambda)

    def test_stress_computation_3d(self):
        """Test 3D stress computation."""
        material = MaterialProperties(E=200e9, nu=0.3)
        physics = LinearElasticity3D(material)

        # Uniform extension in x
        batch_size = 10
        alpha = 0.001

        u = torch.tensor([[alpha, 0.0, 0.0]], dtype=torch.float32).repeat(batch_size, 1)
        u_x = torch.tensor([[alpha, 0.0, 0.0]], dtype=torch.float32).repeat(batch_size, 1)
        u_y = torch.zeros((batch_size, 3))
        u_z = torch.zeros((batch_size, 3))

        sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz = \
            physics.compute_stress(u, u_x, u_y, u_z)

        # Check shapes
        assert sigma_xx.shape == (batch_size, 1)
        assert sigma_xy.shape == (batch_size, 1)

        # Shear components should be zero
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e-10)
        assert torch.allclose(sigma_xz, torch.zeros_like(sigma_xz), atol=1e-10)
        assert torch.allclose(sigma_yz, torch.zeros_like(sigma_yz), atol=1e-10)

    def test_von_mises_3d(self):
        """Test 3D von Mises stress."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity3D(material)

        # Uniaxial tension in z-direction
        sigma = 100e6
        batch_size = 5

        sigma_xx = torch.zeros((batch_size, 1))
        sigma_yy = torch.zeros((batch_size, 1))
        sigma_zz = torch.full((batch_size, 1), sigma)
        sigma_xy = torch.zeros((batch_size, 1))
        sigma_xz = torch.zeros((batch_size, 1))
        sigma_yz = torch.zeros((batch_size, 1))

        von_mises = physics.von_mises_stress(
            sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz
        )

        # For uniaxial: σ_vm = σ_zz
        assert torch.allclose(von_mises, sigma_zz, rtol=1e-5)


class TestEquilibriumEquations:
    """Test equilibrium residual computation."""

    def test_equilibrium_residual_zero_stress(self):
        """Test equilibrium with zero stress."""
        material = MaterialProperties(E=210e9, nu=0.3)
        physics = LinearElasticity2D(material, body_force=(0.0, 0.0))

        batch_size = 10
        sigma_xx = torch.zeros((batch_size, 1))
        sigma_yy = torch.zeros((batch_size, 1))
        sigma_xy = torch.zeros((batch_size, 1))
        sigma_x = torch.zeros((batch_size, 2))
        sigma_y = torch.zeros((batch_size, 2))

        residual_x, residual_y = physics.equilibrium_residual(
            sigma_xx, sigma_yy, sigma_xy, sigma_x, sigma_y
        )

        # Zero stress → zero residual
        assert torch.allclose(residual_x, torch.zeros_like(residual_x), atol=1e-10)
        assert torch.allclose(residual_y, torch.zeros_like(residual_y), atol=1e-10)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
