"""
Linear elasticity physics for 2D and 3D structural analysis.

Governing equations:
- Equilibrium: div(σ) + f = 0
- Strain-displacement: ε = 0.5 * (∇u + ∇u^T)
- Constitutive (Hooke's law): σ = C : ε

where:
    σ = stress tensor
    ε = strain tensor
    u = displacement vector
    f = body force
    C = elasticity tensor
"""

import torch
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class MaterialProperties:
    """Material properties for linear elasticity."""
    E: float  # Young's modulus (Pa)
    nu: float  # Poisson's ratio
    rho: float = 7850.0  # Density (kg/m³), default steel


class LinearElasticity2D:
    """
    2D linear elasticity equations (plane stress or plane strain).

    Plane stress: thin structures (σ_z = 0)
    Plane strain: thick structures (ε_z = 0)
    """

    def __init__(
        self,
        material: MaterialProperties,
        plane_stress: bool = True,
        body_force: Tuple[float, float] = (0.0, 0.0)
    ):
        self.E = material.E
        self.nu = material.nu
        self.rho = material.rho
        self.plane_stress = plane_stress
        self.body_force = body_force

        # Compute elastic constants
        if plane_stress:
            self.lmbda = (self.E * self.nu) / (1 - self.nu**2)
            self.mu = self.E / (2 * (1 + self.nu))
        else:  # plane strain
            self.lmbda = (self.E * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))
            self.mu = self.E / (2 * (1 + self.nu))

    def compute_stress(
        self,
        u: torch.Tensor,
        u_x: torch.Tensor,
        u_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute stress components from displacement gradients.

        Args:
            u: Displacement [u_x, u_y] (batch, 2)
            u_x: ∂u/∂x (batch, 2)
            u_y: ∂u/∂y (batch, 2)

        Returns:
            σ_xx, σ_yy, σ_xy (batch, 1) each
        """
        # Strain components
        epsilon_xx = u_x[:, 0:1]  # ∂u_x/∂x
        epsilon_yy = u_y[:, 1:2]  # ∂u_y/∂y
        epsilon_xy = 0.5 * (u_x[:, 1:2] + u_y[:, 0:1])  # 0.5 * (∂u_x/∂y + ∂u_y/∂x)

        # Stress from Hooke's law
        trace = epsilon_xx + epsilon_yy
        sigma_xx = self.lmbda * trace + 2 * self.mu * epsilon_xx
        sigma_yy = self.lmbda * trace + 2 * self.mu * epsilon_yy
        sigma_xy = 2 * self.mu * epsilon_xy

        return sigma_xx, sigma_yy, sigma_xy

    def compute_strain(
        self,
        u_x: torch.Tensor,
        u_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute strain components from displacement gradients.

        Returns:
            ε_xx, ε_yy, ε_xy
        """
        epsilon_xx = u_x[:, 0:1]
        epsilon_yy = u_y[:, 1:2]
        epsilon_xy = 0.5 * (u_x[:, 1:2] + u_y[:, 0:1])

        return epsilon_xx, epsilon_yy, epsilon_xy

    def equilibrium_residual(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_xy: torch.Tensor,
        sigma_x: torch.Tensor,  # ∂σ/∂x
        sigma_y: torch.Tensor   # ∂σ/∂y
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute equilibrium equation residual: div(σ) + f = 0

        Args:
            sigma_xx, sigma_yy, sigma_xy: Stress components
            sigma_x: [∂σ_xx/∂x, ∂σ_xy/∂x] (batch, 2)
            sigma_y: [∂σ_xy/∂y, ∂σ_yy/∂y] (batch, 2)

        Returns:
            Residual in x and y directions (batch, 1) each
        """
        f_x = torch.tensor([[self.body_force[0]]], device=sigma_xx.device)
        f_y = torch.tensor([[self.body_force[1]]], device=sigma_yy.device)

        # Equilibrium: ∂σ_xx/∂x + ∂σ_xy/∂y + f_x = 0
        #              ∂σ_xy/∂x + ∂σ_yy/∂y + f_y = 0
        residual_x = sigma_x[:, 0:1] + sigma_y[:, 0:1] + f_x
        residual_y = sigma_x[:, 1:2] + sigma_y[:, 1:2] + f_y

        return residual_x, residual_y

    def von_mises_stress(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_xy: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute von Mises equivalent stress for visualization and yield checking.

        σ_vm = sqrt(σ_xx² - σ_xx*σ_yy + σ_yy² + 3*σ_xy²)
        """
        return torch.sqrt(
            sigma_xx**2 - sigma_xx * sigma_yy + sigma_yy**2 + 3 * sigma_xy**2
        )


class LinearElasticity3D:
    """
    3D linear elasticity equations.

    Full 3D stress-strain relationships.
    """

    def __init__(
        self,
        material: MaterialProperties,
        body_force: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ):
        self.E = material.E
        self.nu = material.nu
        self.rho = material.rho
        self.body_force = body_force

        # Lamé parameters
        self.lmbda = (self.E * self.nu) / ((1 + self.nu) * (1 - 2 * self.nu))
        self.mu = self.E / (2 * (1 + self.nu))

    def compute_stress(
        self,
        u: torch.Tensor,
        u_x: torch.Tensor,
        u_y: torch.Tensor,
        u_z: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        """
        Compute all 6 stress components (σ_xx, σ_yy, σ_zz, σ_xy, σ_xz, σ_yz).

        Args:
            u: Displacement [u_x, u_y, u_z] (batch, 3)
            u_x, u_y, u_z: Displacement gradients (batch, 3) each

        Returns:
            6 stress components
        """
        # Strain components
        epsilon_xx = u_x[:, 0:1]
        epsilon_yy = u_y[:, 1:2]
        epsilon_zz = u_z[:, 2:3]
        epsilon_xy = 0.5 * (u_x[:, 1:2] + u_y[:, 0:1])
        epsilon_xz = 0.5 * (u_x[:, 2:3] + u_z[:, 0:1])
        epsilon_yz = 0.5 * (u_y[:, 2:3] + u_z[:, 1:2])

        # Stress from Hooke's law
        trace = epsilon_xx + epsilon_yy + epsilon_zz

        sigma_xx = self.lmbda * trace + 2 * self.mu * epsilon_xx
        sigma_yy = self.lmbda * trace + 2 * self.mu * epsilon_yy
        sigma_zz = self.lmbda * trace + 2 * self.mu * epsilon_zz
        sigma_xy = 2 * self.mu * epsilon_xy
        sigma_xz = 2 * self.mu * epsilon_xz
        sigma_yz = 2 * self.mu * epsilon_yz

        return sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz

    def equilibrium_residual(
        self,
        sigma_x: torch.Tensor,  # [∂σ_xx/∂x, ∂σ_xy/∂x, ∂σ_xz/∂x]
        sigma_y: torch.Tensor,  # [∂σ_xy/∂y, ∂σ_yy/∂y, ∂σ_yz/∂y]
        sigma_z: torch.Tensor   # [∂σ_xz/∂z, ∂σ_yz/∂z, ∂σ_zz/∂z]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute 3D equilibrium residual.

        Returns:
            Residual in x, y, z directions
        """
        f_x = torch.tensor([[self.body_force[0]]], device=sigma_x.device)
        f_y = torch.tensor([[self.body_force[1]]], device=sigma_y.device)
        f_z = torch.tensor([[self.body_force[2]]], device=sigma_z.device)

        residual_x = sigma_x[:, 0:1] + sigma_y[:, 0:1] + sigma_z[:, 0:1] + f_x
        residual_y = sigma_x[:, 1:2] + sigma_y[:, 1:2] + sigma_z[:, 1:2] + f_y
        residual_z = sigma_x[:, 2:3] + sigma_y[:, 2:3] + sigma_z[:, 2:3] + f_z

        return residual_x, residual_y, residual_z

    def von_mises_stress(
        self,
        sigma_xx: torch.Tensor,
        sigma_yy: torch.Tensor,
        sigma_zz: torch.Tensor,
        sigma_xy: torch.Tensor,
        sigma_xz: torch.Tensor,
        sigma_yz: torch.Tensor
    ) -> torch.Tensor:
        """Compute 3D von Mises stress."""
        return torch.sqrt(
            0.5 * (
                (sigma_xx - sigma_yy)**2 +
                (sigma_yy - sigma_zz)**2 +
                (sigma_zz - sigma_xx)**2 +
                6 * (sigma_xy**2 + sigma_xz**2 + sigma_yz**2)
            )
        )
