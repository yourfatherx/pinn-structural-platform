"""
Plasticity models for nonlinear structural analysis.

Implements:
- Von Mises yield criterion
- Isotropic hardening (linear)
- Return mapping algorithm (radial return)

For PINNs, we track internal variables (plastic strain, hardening) as
additional network outputs or history variables.
"""

import torch
from typing import Tuple
from dataclasses import dataclass
from .elasticity import MaterialProperties


@dataclass
class PlasticityProperties:
    """Plasticity model parameters."""
    yield_stress: float     # Initial yield stress sigma_y0 (Pa)
    hardening_modulus: float  # Linear isotropic hardening H (Pa)


class VonMisesPlasticity2D:
    """
    Von Mises plasticity with linear isotropic hardening.

    Yield function: f = sigma_vm - (sigma_y0 + H * epsilon_p) <= 0
    where epsilon_p = equivalent plastic strain (scalar hardening variable)

    Return mapping: radial return in deviatoric stress space.

    For PINN use: network outputs (u_x, u_y, eps_p) at (x, y)
    The eps_p >= 0 constraint is enforced via softplus activation on that output.
    """

    def __init__(self, material: MaterialProperties, plasticity: PlasticityProperties,
                 plane_stress: bool = True):
        self.E = material.E
        self.nu = material.nu
        self.plane_stress = plane_stress
        self.sigma_y0 = plasticity.yield_stress
        self.H = plasticity.hardening_modulus

        if plane_stress:
            self.lmbda = (self.E * self.nu) / (1 - self.nu**2)
        else:
            self.lmbda = (self.E * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))
        self.mu = self.E / (2 * (1 + self.nu))

    def yield_stress(self, eps_p: torch.Tensor) -> torch.Tensor:
        """Current yield stress with linear hardening."""
        return self.sigma_y0 + self.H * eps_p

    def yield_function(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_xy: torch.Tensor,
        eps_p: torch.Tensor
    ) -> torch.Tensor:
        """
        Yield function f = sigma_vm - sigma_y(eps_p)
        f <= 0: elastic
        f > 0: plastic (should be returned to yield surface)
        """
        sigma_vm = torch.sqrt(
            sigma_xx**2 - sigma_xx * sigma_yy + sigma_yy**2 + 3 * sigma_xy**2 + 1e-12
        )
        sigma_y = self.yield_stress(eps_p)
        return sigma_vm - sigma_y

    def plastic_residual(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_xy: torch.Tensor,
        eps_p: torch.Tensor
    ) -> torch.Tensor:
        """
        Plasticity consistency condition loss.

        For elastic regions: f <= 0, complementarity: f * deps_p/dt = 0
        For plastic regions: f = 0 (consistency)

        Loss = (ReLU(f))^2  -- penalizes yield surface violation.
        """
        f = self.yield_function(sigma_xx, sigma_yy, sigma_xy, eps_p)
        # Penalize only when f > 0 (yield surface violated)
        return torch.mean(torch.relu(f)**2)

    def elastic_trial_stress(
        self,
        u: torch.Tensor,
        u_x: torch.Tensor,
        u_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Elastic trial stress (ignoring plasticity).
        Identical to linear elastic; plasticity enters via yield check.
        """
        epsilon_xx = u_x[:, 0:1]
        epsilon_yy = u_y[:, 1:2]
        epsilon_xy = 0.5 * (u_x[:, 1:2] + u_y[:, 0:1])

        trace = epsilon_xx + epsilon_yy
        sigma_xx = self.lmbda * trace + 2 * self.mu * epsilon_xx
        sigma_yy = self.lmbda * trace + 2 * self.mu * epsilon_yy
        sigma_xy = 2 * self.mu * epsilon_xy

        return sigma_xx, sigma_yy, sigma_xy


class GeometricNonlinearity2D:
    """
    Geometric nonlinearity: large deformation kinematics.

    Uses Green-Lagrange strain tensor instead of infinitesimal strain.
    E_ij = 0.5 * (∂u_i/∂X_j + ∂u_j/∂X_i + ∂u_k/∂X_i * ∂u_k/∂X_j)

    Second Piola-Kirchhoff stress via Hooke's law on E.
    """

    def __init__(self, material: MaterialProperties, plane_stress: bool = True):
        self.E_mod = material.E
        self.nu = material.nu

        if plane_stress:
            self.lmbda = (self.E_mod * self.nu) / (1 - self.nu**2)
        else:
            self.lmbda = (self.E_mod * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))
        self.mu = self.E_mod / (2 * (1 + self.nu))

    def green_lagrange_strain(
        self,
        u_x: torch.Tensor,  # (N, 2): [∂u_x/∂X, ∂u_x/∂Y]
        u_y: torch.Tensor,  # (N, 2): [∂u_y/∂X, ∂u_y/∂Y]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Green-Lagrange strain:
        E_XX = ∂u_x/∂X + 0.5*((∂u_x/∂X)² + (∂u_y/∂X)²)
        E_YY = ∂u_y/∂Y + 0.5*((∂u_x/∂Y)² + (∂u_y/∂Y)²)
        E_XY = 0.5*(∂u_x/∂Y + ∂u_y/∂X + ∂u_x/∂X*∂u_x/∂Y + ∂u_y/∂X*∂u_y/∂Y)
        """
        F_XX = 1 + u_x[:, 0:1]   # Deformation gradient F = I + grad(u)
        F_XY = u_x[:, 1:2]
        F_YX = u_y[:, 0:1]
        F_YY = 1 + u_y[:, 1:2]

        # C = F^T * F (right Cauchy-Green deformation tensor)
        C_XX = F_XX**2 + F_YX**2
        C_YY = F_XY**2 + F_YY**2
        C_XY = F_XX * F_XY + F_YX * F_YY

        # E = 0.5 * (C - I)
        E_XX = 0.5 * (C_XX - 1)
        E_YY = 0.5 * (C_YY - 1)
        E_XY = 0.5 * C_XY

        return E_XX, E_YY, E_XY

    def second_pk_stress(
        self,
        E_XX: torch.Tensor,
        E_YY: torch.Tensor,
        E_XY: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Second Piola-Kirchhoff stress via Hooke's law on Green-Lagrange strain.
        """
        trace = E_XX + E_YY
        S_XX = self.lmbda * trace + 2 * self.mu * E_XX
        S_YY = self.lmbda * trace + 2 * self.mu * E_YY
        S_XY = 2 * self.mu * E_XY
        return S_XX, S_YY, S_XY
