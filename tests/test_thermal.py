"""
Tests for thermal and thermo-mechanical physics modules.
"""

import pytest
import torch
import numpy as np

from src.physics import MaterialProperties
from src.physics.thermal import (
    ThermalProperties,
    SteadyHeatEquation,
    TransientHeatEquation,
    ThermoMechanical2D,
)


class TestThermalProperties:
    def test_steel_thermal(self):
        tp = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6)
        assert tp.k == 50.0
        assert tp.cp == 500.0
        assert tp.alpha == 12e-6
        assert tp.T_ref == 20.0  # default

    def test_custom_t_ref(self):
        tp = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6, T_ref=0.0)
        assert tp.T_ref == 0.0


class TestSteadyHeatEquation:
    @pytest.fixture
    def heat_eq(self):
        props = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6)
        return SteadyHeatEquation(props, heat_source=0.0)

    def test_zero_laplacian_zero_residual(self, heat_eq):
        """Linear T field has zero Laplacian -> zero residual."""
        batch = 10
        T = torch.rand(batch, 1) * 100
        T_x = torch.ones(batch, 2)   # constant gradient -> zero 2nd deriv
        T_xx = torch.zeros(batch, 1)  # ∂²T/∂x² = 0
        T_yy = torch.zeros(batch, 1)  # ∂²T/∂y² = 0

        residual = heat_eq.pde_residual(T, T_x, T_xx, T_yy)

        assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-8)

    def test_residual_with_laplacian(self, heat_eq):
        """Residual = -k * (T_xx + T_yy) for Q=0."""
        batch = 8
        T = torch.rand(batch, 1) * 100
        T_x = torch.rand(batch, 2)
        T_xx = torch.full((batch, 1), 2.0)
        T_yy = torch.full((batch, 1), 3.0)  # laplacian = 5.0

        residual = heat_eq.pde_residual(T, T_x, T_xx, T_yy)

        # -k * (T_xx + T_yy) = -50 * 5 = -250
        expected = -heat_eq.k * (T_xx + T_yy)
        assert torch.allclose(residual, expected, rtol=1e-5)

    def test_heat_source_shifts_residual(self):
        """Non-zero heat source Q shifts the residual."""
        Q = 1000.0
        props = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6)
        heat_eq_with_Q = SteadyHeatEquation(props, heat_source=Q)

        batch = 5
        T = torch.rand(batch, 1)
        T_x = torch.zeros(batch, 2)
        T_xx = torch.zeros(batch, 1)
        T_yy = torch.zeros(batch, 1)

        residual = heat_eq_with_Q.pde_residual(T, T_x, T_xx, T_yy)

        # -k * 0 - Q = -Q
        assert torch.allclose(residual, torch.full_like(residual, -Q), rtol=1e-5)


class TestTransientHeatEquation:
    @pytest.fixture
    def transient(self):
        mat = MaterialProperties(E=210e9, nu=0.3, rho=7850.0)
        props = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6)
        return TransientHeatEquation(mat, props, heat_source=0.0)

    def test_steady_state_matches_steady_equation(self, transient):
        """For dT/dt = 0, transient residual = -k*laplacian(T) = steady residual."""
        batch = 6
        T = torch.rand(batch, 1)
        T_t = torch.zeros(batch, 1)   # steady state
        T_xx = torch.full((batch, 1), 1.0)
        T_yy = torch.full((batch, 1), 0.5)

        residual = transient.pde_residual(T, T_t, T_xx, T_yy)

        expected = -transient.k * (T_xx + T_yy)
        assert torch.allclose(residual, expected, rtol=1e-5)

    def test_transient_term(self, transient):
        """rho*cp*dT/dt term is included."""
        batch = 5
        T = torch.rand(batch, 1)
        T_t = torch.full((batch, 1), 1.0)  # dT/dt = 1 K/s
        T_xx = torch.zeros(batch, 1)
        T_yy = torch.zeros(batch, 1)

        residual = transient.pde_residual(T, T_t, T_xx, T_yy)

        # rho * cp * 1.0 = 7850 * 500 = 3_925_000
        expected = transient.rho * transient.cp * 1.0
        assert torch.allclose(residual, torch.full_like(residual, expected), rtol=1e-4)


class TestThermoMechanical2D:
    @pytest.fixture
    def thermo_steel(self):
        mat = MaterialProperties(E=210e9, nu=0.3, rho=7850.0)
        props = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6, T_ref=20.0)
        return ThermoMechanical2D(mat, props, plane_stress=True)

    def test_thermal_strain_at_reference_temp(self, thermo_steel):
        """At T = T_ref, thermal strain is zero."""
        T = torch.full((10, 1), thermo_steel.T_ref)
        eps_th_xx, eps_th_yy = thermo_steel.compute_thermal_strain(T)

        assert torch.allclose(eps_th_xx, torch.zeros_like(eps_th_xx), atol=1e-12)
        assert torch.allclose(eps_th_yy, torch.zeros_like(eps_th_yy), atol=1e-12)

    def test_thermal_strain_isotropic(self, thermo_steel):
        """Thermal strain is isotropic: eps_th_xx = eps_th_yy."""
        T = torch.full((8, 1), 120.0)
        eps_th_xx, eps_th_yy = thermo_steel.compute_thermal_strain(T)

        assert torch.allclose(eps_th_xx, eps_th_yy, rtol=1e-6)

    def test_thermal_strain_magnitude(self, thermo_steel):
        """Thermal strain = alpha * delta_T."""
        delta_T = 100.0
        T = torch.full((5, 1), thermo_steel.T_ref + delta_T)
        eps_th_xx, _ = thermo_steel.compute_thermal_strain(T)

        expected = thermo_steel.alpha * delta_T
        assert torch.allclose(eps_th_xx, torch.full_like(eps_th_xx, expected), rtol=1e-6)

    def test_stress_with_thermal_free_expansion(self, thermo_steel):
        """
        Free thermal expansion: mechanical strain equals thermal strain.
        -> Elastic strain = 0 -> stress = 0.
        """
        delta_T = 50.0
        T = torch.full((8, 1), thermo_steel.T_ref + delta_T)

        eps_th = thermo_steel.alpha * delta_T

        # Mechanical strain equals thermal (free expansion)
        batch = 8
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 2)
        u_x[:, 0] = eps_th   # ∂ux/∂x = alpha*dT
        u_y = torch.zeros(batch, 2)
        u_y[:, 1] = eps_th   # ∂uy/∂y = alpha*dT

        sigma_xx, sigma_yy, sigma_xy = thermo_steel.compute_stress_with_thermal(
            u, u_x, u_y, T
        )

        # Free expansion -> zero thermal stress
        assert torch.allclose(sigma_xx, torch.zeros_like(sigma_xx), atol=1e6)  # within 1 MPa
        assert torch.allclose(sigma_yy, torch.zeros_like(sigma_yy), atol=1e6)
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e6)

    def test_stress_fully_constrained(self, thermo_steel):
        """
        Fully constrained: zero displacement, non-zero temperature.
        Stress = -C:eps_th (thermal compression).
        """
        delta_T = 100.0
        T = torch.full((5, 1), thermo_steel.T_ref + delta_T)

        # Zero displacement -> zero mechanical strain
        batch = 5
        u = torch.zeros(batch, 2)
        u_x = torch.zeros(batch, 2)
        u_y = torch.zeros(batch, 2)

        sigma_xx, sigma_yy, sigma_xy = thermo_steel.compute_stress_with_thermal(
            u, u_x, u_y, T
        )

        # Expected: sigma = C:(-eps_th) = -(lambda + 2*mu) * eps_th in xx and yy
        # Actually: trace = -2*eps_th, sigma_xx = lmbda*(-2*eps_th) + 2*mu*(-eps_th)
        eps_th = thermo_steel.alpha * delta_T
        lmbda = thermo_steel.lmbda
        mu = thermo_steel.mu
        trace = -2 * eps_th
        expected_xx = lmbda * trace + 2 * mu * (-eps_th)
        expected_yy = expected_xx  # isotropic

        assert torch.allclose(sigma_xx, torch.full_like(sigma_xx, expected_xx), rtol=1e-4)
        assert torch.allclose(sigma_yy, torch.full_like(sigma_yy, expected_yy), rtol=1e-4)
        assert torch.allclose(sigma_xy, torch.zeros_like(sigma_xy), atol=1e-8)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
