"""
Thermal and thermo-mechanical physics.

Governing equations:
- Heat equation: rho*cp*dT/dt - div(k*grad(T)) = Q
- Thermal stress: sigma = C:(epsilon - alpha*(T-T_ref)*I)
- Coupled: solve heat equation, then use T field in structural

Steady-state thermal: -div(k*grad(T)) = Q  (Poisson equation)
"""

import torch
from typing import Tuple, Optional
from dataclasses import dataclass
from .elasticity import LinearElasticity2D, MaterialProperties


@dataclass
class ThermalProperties:
    """Thermal material properties."""
    k: float        # Thermal conductivity (W/m/K)
    cp: float       # Specific heat (J/kg/K)
    alpha: float    # Thermal expansion coefficient (1/K)
    T_ref: float = 20.0  # Reference temperature (°C)


class SteadyHeatEquation:
    """
    Steady-state heat equation: -div(k*grad(T)) = Q
    Network: (x, y) -> T
    """

    def __init__(self, props: ThermalProperties, heat_source: float = 0.0):
        self.k = props.k
        self.Q = heat_source

    def pde_residual(
        self,
        T: torch.Tensor,    # (N, 1) temperature
        T_x: torch.Tensor,  # (N, 2) [∂T/∂x, ∂T/∂y]
        T_xx: torch.Tensor, # (N, 1) ∂²T/∂x²
        T_yy: torch.Tensor, # (N, 1) ∂²T/∂y²
    ) -> torch.Tensor:
        """
        Residual: -k*(∂²T/∂x² + ∂²T/∂y²) - Q = 0
        """
        Q = torch.tensor([[self.Q]], device=T.device)
        residual = -self.k * (T_xx + T_yy) - Q
        return residual


class TransientHeatEquation:
    """
    Transient heat equation: rho*cp*∂T/∂t - k*laplacian(T) = Q
    Network: (x, y, t) -> T
    """

    def __init__(self, material: MaterialProperties, props: ThermalProperties,
                 heat_source: float = 0.0):
        self.rho = material.rho
        self.cp = props.cp
        self.k = props.k
        self.Q = heat_source

    def pde_residual(
        self,
        T: torch.Tensor,    # (N, 1)
        T_t: torch.Tensor,  # (N, 1) ∂T/∂t
        T_xx: torch.Tensor, # (N, 1) ∂²T/∂x²
        T_yy: torch.Tensor, # (N, 1) ∂²T/∂y²
    ) -> torch.Tensor:
        """
        Residual: rho*cp*∂T/∂t - k*(∂²T/∂x² + ∂²T/∂y²) - Q = 0
        """
        Q = torch.tensor([[self.Q]], device=T.device)
        residual = self.rho * self.cp * T_t - self.k * (T_xx + T_yy) - Q
        return residual


class ThermoMechanical2D(LinearElasticity2D):
    """
    Coupled thermo-mechanical: elastic with thermal expansion.

    Constitutive law:
      sigma = lambda*tr(eps - eps_th)*I + 2*mu*(eps - eps_th)
      eps_th = alpha*(T - T_ref)*I
    """

    def __init__(self, material: MaterialProperties, thermal: ThermalProperties,
                 plane_stress: bool = True):
        super().__init__(material, plane_stress)
        self.alpha = thermal.alpha
        self.T_ref = thermal.T_ref

    def compute_thermal_strain(self, T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Thermal strain: eps_th = alpha*(T - T_ref)
        Returns eps_th_xx, eps_th_yy (shear thermal strain = 0)
        """
        delta_T = T - self.T_ref
        eps_th = self.alpha * delta_T
        return eps_th, eps_th   # isotropic: same in xx and yy

    def compute_stress_with_thermal(
        self,
        u: torch.Tensor,
        u_x: torch.Tensor,
        u_y: torch.Tensor,
        T: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute stress accounting for thermal expansion.

        sigma = C:(eps - eps_th)
        """
        # Mechanical strain
        epsilon_xx = u_x[:, 0:1]
        epsilon_yy = u_y[:, 1:2]
        epsilon_xy = 0.5 * (u_x[:, 1:2] + u_y[:, 0:1])

        # Thermal strain
        eps_th_xx, eps_th_yy = self.compute_thermal_strain(T)

        # Elastic strain
        e_xx = epsilon_xx - eps_th_xx
        e_yy = epsilon_yy - eps_th_yy
        e_xy = epsilon_xy  # no thermal shear

        # Stress from Hooke's law on elastic strain
        trace = e_xx + e_yy
        sigma_xx = self.lmbda * trace + 2 * self.mu * e_xx
        sigma_yy = self.lmbda * trace + 2 * self.mu * e_yy
        sigma_xy = 2 * self.mu * e_xy

        return sigma_xx, sigma_yy, sigma_xy
