"""
Dynamic structural analysis physics.

Governing equations:
- Equation of motion: ρ*ü + div(σ) = f(t)
- Modal: K*φ = ω²*M*φ (free vibration)

Uses time as additional PINN input dimension: network takes (x, y, t) -> (u_x, u_y)
"""

import torch
from typing import Tuple
from .elasticity import LinearElasticity2D, MaterialProperties


class DynamicElasticity2D(LinearElasticity2D):
    """
    2D dynamic linear elasticity: ρ*ü + div(σ) = f(t)

    Extends static elasticity with inertia term.
    Network input: (x, y, t), output: (u_x, u_y)
    """

    def __init__(self, material: MaterialProperties, plane_stress: bool = True,
                 body_force: Tuple[float, float] = (0.0, 0.0)):
        super().__init__(material, plane_stress, body_force)

    def dynamic_residual(
        self,
        u: torch.Tensor,          # (N, 2) displacement
        u_x: torch.Tensor,        # (N, 3) grads wrt (x,y,t) of u_x -> use [:,:2]
        u_y: torch.Tensor,        # (N, 3) grads wrt (x,y,t) of u_y -> use [:,:2]
        u_tt: torch.Tensor,       # (N, 2) second time derivatives [ü_x, ü_y]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute dynamic residual: ρ*ü + div(σ) - f = 0

        Returns residual in x and y directions.
        """
        # Spatial gradients only (first 2 components of the space-time gradient)
        u_x_spatial = u_x[:, :2]   # (N, 2): [∂ux/∂x, ∂ux/∂y]
        u_y_spatial = u_y[:, :2]   # (N, 2): [∂uy/∂x, ∂uy/∂y]

        sigma_xx, sigma_yy, sigma_xy = self.compute_stress(u, u_x_spatial, u_y_spatial)

        # Stress divergence: ∂σ_xx/∂x + ∂σ_xy/∂y and ∂σ_xy/∂x + ∂σ_yy/∂y
        # These are passed externally from the solver (requires another autograd pass)
        f_x = torch.tensor([[self.body_force[0]]], device=u.device)
        f_y = torch.tensor([[self.body_force[1]]], device=u.device)

        # Inertia terms
        inertia_x = self.rho * u_tt[:, 0:1]
        inertia_y = self.rho * u_tt[:, 1:2]

        return sigma_xx, sigma_yy, sigma_xy, inertia_x, inertia_y, f_x, f_y

    def modal_mass_matrix_contrib(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Mass contribution for modal analysis: M_ij = rho * integral(phi_i * phi_j)
        Used in eigenvalue problem K*phi = omega^2 * M * phi
        """
        return self.rho * phi
