"""
Tests for plasticity and geometric nonlinearity modules.
"""

import pytest
import torch
import numpy as np

from src.physics import MaterialProperties
from src.physics.plasticity import (
    VonMisesPlasticity2D,
    GeometricNonlinearity2D,
    PlasticityProperties,
)


class TestVonMisesPlasticity2D:
    """Tests for Von Mises plasticity model."""

    @pytest.fixture
    def steel_plastic(self):
        mat = MaterialProperties(E=210e9, nu=0.3)
        plast = PlasticityProperties(yield_stress=250e6, hardening_modulus=2e9)
        return VonMisesPlasticity2D(mat, plast, plane_stress=True)

    def test_initialization(self, steel_plastic):
        assert steel_plastic.sigma_y0 == 250e6
        assert steel_plastic.H == 2e9
        assert steel_plastic.E == 210e9

    def test_yield_stress_no_hardening(self, steel_plastic):
        """At eps_p=0, yield stress equals sigma_y0."""
        eps_p = torch.zeros(5, 1)
        sigma_y = steel_plastic.yield_stress(eps_p)
        assert torch.allclose(sigma_y, torch.full_like(sigma_y, steel_plastic.sigma_y0))

    def test_yield_stress_with_hardening(self, steel_plastic):
        """Yield stress increases with plastic strain."""
        eps_p = torch.tensor([[0.01], [0.02]])
        sigma_y = steel_plastic.yield_stress(eps_p)

        expected_0 = steel_plastic.sigma_y0 + steel_plastic.H * 0.01
        expected_1 = steel_plastic.sigma_y0 + steel_plastic.H * 0.02

        assert np.isclose(sigma_y[0, 0].item(), expected_0, rtol=1e-6)
        assert np.isclose(sigma_y[1, 0].item(), expected_1, rtol=1e-6)

    def test_yield_function_elastic_state(self, steel_plastic):
        """Elastic state: yield function f < 0."""
        # Apply small stress well below yield
        sigma = 100e6   # 100 MPa < 250 MPa yield
        batch = 5
        sigma_xx = torch.full((batch, 1), sigma)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.zeros(batch, 1)
        eps_p = torch.zeros(batch, 1)

        f = steel_plastic.yield_function(sigma_xx, sigma_yy, sigma_xy, eps_p)

        # Von Mises for uniaxial = sigma, yield = 250 MPa → f = 100 - 250 < 0
        assert (f < 0).all()

    def test_yield_function_plastic_state(self, steel_plastic):
        """Stress above yield: f > 0 with eps_p=0."""
        sigma = 300e6   # 300 MPa > 250 MPa yield
        batch = 5
        sigma_xx = torch.full((batch, 1), sigma)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.zeros(batch, 1)
        eps_p = torch.zeros(batch, 1)

        f = steel_plastic.yield_function(sigma_xx, sigma_yy, sigma_xy, eps_p)

        assert (f > 0).all()

    def test_yield_function_hardening_returns_elastic(self, steel_plastic):
        """With sufficient hardening, same stress can be elastic."""
        # sigma_vm = 300 MPa, but eps_p = 0.025 → sigma_y = 250 + 2000*0.025*1e6 = 300 MPa
        sigma = 300e6
        eps_p_val = (sigma - steel_plastic.sigma_y0) / steel_plastic.H  # exact on yield surface

        batch = 5
        sigma_xx = torch.full((batch, 1), sigma)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.zeros(batch, 1)
        eps_p = torch.full((batch, 1), eps_p_val)

        f = steel_plastic.yield_function(sigma_xx, sigma_yy, sigma_xy, eps_p)

        # f should be near 0 (on yield surface)
        assert (torch.abs(f) < 1e5).all()  # within 100 kPa of yield surface

    def test_plastic_residual_zero_in_elastic(self, steel_plastic):
        """Plastic residual = 0 when all points are elastic."""
        sigma = 100e6
        batch = 10
        sigma_xx = torch.full((batch, 1), sigma)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.zeros(batch, 1)
        eps_p = torch.zeros(batch, 1)

        loss = steel_plastic.plastic_residual(sigma_xx, sigma_yy, sigma_xy, eps_p)

        assert loss.item() == 0.0

    def test_plastic_residual_positive_when_yielded(self, steel_plastic):
        """Plastic residual > 0 when stress exceeds yield."""
        sigma = 350e6
        batch = 10
        sigma_xx = torch.full((batch, 1), sigma)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.zeros(batch, 1)
        eps_p = torch.zeros(batch, 1)

        loss = steel_plastic.plastic_residual(sigma_xx, sigma_yy, sigma_xy, eps_p)

        assert loss.item() > 0.0

    def test_elastic_trial_stress_consistency(self, steel_plastic):
        """Trial stress matches linear elastic formula."""
        batch = 8
        alpha = 0.001
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 2)
        u_x[:, 0] = alpha
        u_y = torch.zeros(batch, 2)

        sigma_xx, sigma_yy, sigma_xy = steel_plastic.elastic_trial_stress(u, u_x, u_y)

        lmbda = steel_plastic.lmbda
        mu = steel_plastic.mu
        expected_xx = (lmbda + 2 * mu) * alpha
        expected_yy = lmbda * alpha

        assert torch.allclose(sigma_xx, torch.full_like(sigma_xx, expected_xx), rtol=1e-5)
        assert torch.allclose(sigma_yy, torch.full_like(sigma_yy, expected_yy), rtol=1e-5)
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e-8)

    def test_von_mises_pure_shear(self, steel_plastic):
        """Von Mises = sqrt(3)*tau for pure shear."""
        tau = 80e6
        batch = 5
        sigma_xx = torch.zeros(batch, 1)
        sigma_yy = torch.zeros(batch, 1)
        sigma_xy = torch.full((batch, 1), tau)
        eps_p = torch.zeros(batch, 1)

        f = steel_plastic.yield_function(sigma_xx, sigma_yy, sigma_xy, eps_p)
        # f = sqrt(3)*tau - sigma_y0
        expected_vm = np.sqrt(3) * tau
        expected_f = expected_vm - steel_plastic.sigma_y0

        assert np.isclose(f[0].item(), expected_f, rtol=1e-4)


class TestGeometricNonlinearity2D:
    """Tests for Green-Lagrange strain and large deformation kinematics."""

    @pytest.fixture
    def rubber(self):
        mat = MaterialProperties(E=1e6, nu=0.45)  # rubber-like
        return GeometricNonlinearity2D(mat, plane_stress=True)

    def test_small_strain_matches_linear(self, rubber):
        """For small displacements, Green-Lagrange ≈ infinitesimal strain."""
        batch = 10
        alpha = 1e-4   # very small strain
        u_x = torch.zeros(batch, 2)
        u_x[:, 0] = alpha   # ∂ux/∂X = alpha
        u_y = torch.zeros(batch, 2)

        E_XX, E_YY, E_XY = rubber.green_lagrange_strain(u_x, u_y)

        # Linear: eps_XX = alpha; GL: E_XX = alpha + 0.5*alpha^2
        # For small alpha: E_XX ≈ alpha
        expected = alpha + 0.5 * alpha**2
        assert torch.allclose(E_XX, torch.full_like(E_XX, expected), rtol=1e-4)
        assert torch.allclose(E_YY, torch.zeros_like(E_YY), atol=1e-8)
        assert torch.allclose(E_XY, torch.zeros_like(E_XY), atol=1e-8)

    def test_rigid_rotation_zero_strain(self, rubber):
        """Pure rigid body rotation produces zero Green-Lagrange strain."""
        # Small rotation theta (linearized for test)
        theta = 0.01
        batch = 10
        # F = [[cos, -sin], [sin, cos]]
        # u_x = [cos-1, -sin], u_y = [sin, cos-1]
        u_x = torch.zeros(batch, 2)
        u_x[:, 0] = np.cos(theta) - 1   # ∂ux/∂X
        u_x[:, 1] = -np.sin(theta)       # ∂ux/∂Y
        u_y = torch.zeros(batch, 2)
        u_y[:, 0] = np.sin(theta)         # ∂uy/∂X
        u_y[:, 1] = np.cos(theta) - 1    # ∂uy/∂Y

        E_XX, E_YY, E_XY = rubber.green_lagrange_strain(u_x, u_y)

        # Green-Lagrange strain is zero for rigid rotation (by definition)
        # C = F^T F = I for orthogonal F
        assert torch.allclose(E_XX, torch.zeros_like(E_XX), atol=1e-5)
        assert torch.allclose(E_YY, torch.zeros_like(E_YY), atol=1e-5)
        assert torch.allclose(E_XY, torch.zeros_like(E_XY), atol=1e-5)

    def test_pk2_stress_zero_for_zero_strain(self, rubber):
        """Zero strain -> zero PK2 stress."""
        batch = 5
        E_XX = torch.zeros(batch, 1)
        E_YY = torch.zeros(batch, 1)
        E_XY = torch.zeros(batch, 1)

        S_XX, S_YY, S_XY = rubber.second_pk_stress(E_XX, E_YY, E_XY)

        assert torch.allclose(S_XX, torch.zeros_like(S_XX), atol=1e-8)
        assert torch.allclose(S_YY, torch.zeros_like(S_YY), atol=1e-8)
        assert torch.allclose(S_XY, torch.zeros_like(S_XY), atol=1e-8)

    def test_pk2_stress_uniaxial(self, rubber):
        """PK2 stress for uniaxial strain follows Hooke on GL strain."""
        batch = 5
        strain = 0.05
        E_XX = torch.full((batch, 1), strain)
        E_YY = torch.zeros(batch, 1)
        E_XY = torch.zeros(batch, 1)

        S_XX, S_YY, S_XY = rubber.second_pk_stress(E_XX, E_YY, E_XY)

        lmbda = rubber.lmbda
        mu = rubber.mu
        expected_xx = (lmbda + 2 * mu) * strain
        expected_yy = lmbda * strain

        assert torch.allclose(S_XX, torch.full_like(S_XX, expected_xx), rtol=1e-5)
        assert torch.allclose(S_YY, torch.full_like(S_YY, expected_yy), rtol=1e-5)
        assert torch.allclose(S_XY, torch.zeros_like(S_XY), atol=1e-8)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
