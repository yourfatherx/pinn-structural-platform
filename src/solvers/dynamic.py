"""
Dynamic solver for 2D structural analysis.

Treats time as an additional input dimension to the PINN.
Network: (x, y, t) -> (u_x, u_y)

PDE: rho * d²u/dt² + div(sigma) = f(t)

Training:
- Interior collocation: (x, y, t) points in space-time domain
- Boundary collocation: boundary edges at multiple time steps
- Initial conditions: u(x,y,0) = u0, du/dt(x,y,0) = v0
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Optional, Dict, Tuple
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN, DeepPINN
from ..physics.dynamics import DynamicElasticity2D
from ..physics.elasticity import MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class DynamicSolver2D:
    """
    PINN solver for 2D dynamic linear elasticity.

    Solves: rho * u_tt + div(sigma) = f(t)
    with initial and boundary conditions.

    Space-time PINN approach: treats t as 3rd input coordinate.
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        boundary_conditions: List[BoundaryCondition],
        t_end: float,
        plane_stress: bool = True,
        network_config: Optional[Dict] = None,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.material = material
        self.bcs = boundary_conditions
        self.t_end = t_end
        self.device = torch.device(device)

        self.physics = DynamicElasticity2D(material, plane_stress)

        if network_config is None:
            network_config = {
                'hidden_layers': [64, 64, 64, 64],
                'activation': 'tanh',
            }

        # input_dim=3: (x, y, t), output_dim=2: (u_x, u_y)
        self.network = PINN(
            input_dim=3,
            output_dim=2,
            **network_config
        ).to(self.device)

        self.history = {'loss': [], 'loss_pde': [], 'loss_bc': [], 'loss_ic': []}

    def _sample_spacetime_interior(self, n: int) -> torch.Tensor:
        """Sample (x, y, t) points in the space-time domain."""
        xy = self.domain.sample_interior(n)
        t = torch.rand(n, 1) * self.t_end
        return torch.cat([xy, t], dim=1)

    def _sample_spacetime_boundary(self, n: int) -> torch.Tensor:
        """Sample (x, y, t) boundary points at random times."""
        xy = self.domain.sample_boundary(n)
        t = torch.rand(n, 1) * self.t_end
        return torch.cat([xy, t], dim=1)

    def _sample_initial_conditions(self, n: int) -> torch.Tensor:
        """Sample (x, y, 0) points for initial condition."""
        xy = self.domain.sample_interior(n)
        t = torch.zeros(n, 1)
        return torch.cat([xy, t], dim=1)

    def pde_residual(self, xyt: torch.Tensor) -> torch.Tensor:
        """
        Compute PDE residual: rho * u_tt + div(sigma) - f = 0

        Uses automatic differentiation in space-time.
        """
        xyt = xyt.requires_grad_(True)
        u = self.network(xyt)  # (N, 2)

        def grad_u(comp):
            return torch.autograd.grad(
                u[:, comp].sum(), xyt,
                create_graph=True, retain_graph=True
            )[0]  # (N, 3): [∂/∂x, ∂/∂y, ∂/∂t]

        # First-order space-time gradients
        du_x = grad_u(0)  # (N, 3)
        du_y = grad_u(1)  # (N, 3)

        # Second time derivative
        du_x_t = torch.autograd.grad(
            du_x[:, 2].sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 2:3]  # ∂²u_x/∂t²

        du_y_t = torch.autograd.grad(
            du_y[:, 2].sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 2:3]  # ∂²u_y/∂t²

        # Stress (spatial gradients only: [:, :2])
        u_x_spatial = du_x[:, :2]
        u_y_spatial = du_y[:, :2]
        sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u, u_x_spatial, u_y_spatial)

        # Stress divergence
        dsxx_dx = torch.autograd.grad(
            sigma_xx.sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 0:1]

        dsxy_dy = torch.autograd.grad(
            sigma_xy.sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 1:2]

        dsxy_dx = torch.autograd.grad(
            sigma_xy.sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 0:1]

        dsyy_dy = torch.autograd.grad(
            sigma_yy.sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 1:2]

        f_x = self.physics.body_force[0]
        f_y = self.physics.body_force[1]

        res_x = self.physics.rho * du_x_t + dsxx_dx + dsxy_dy + f_x
        res_y = self.physics.rho * du_y_t + dsxy_dx + dsyy_dy + f_y

        return torch.mean(res_x**2 + res_y**2)

    def initial_condition_loss(
        self,
        xyt0: torch.Tensor,
        u0: Tuple[float, float] = (0.0, 0.0),
        v0: Tuple[float, float] = (0.0, 0.0),
    ) -> torch.Tensor:
        """
        Loss for initial conditions:
          u(x, y, 0) = u0
          du/dt(x, y, 0) = v0
        """
        xyt0 = xyt0.requires_grad_(True)
        u = self.network(xyt0)  # (N, 2)

        # Displacement IC
        u0_target = torch.tensor([[u0[0], u0[1]]], device=self.device).expand_as(u)
        loss_disp = torch.mean((u - u0_target)**2)

        # Velocity IC: du/dt at t=0
        du_x_dt = torch.autograd.grad(
            u[:, 0].sum(), xyt0, create_graph=True, retain_graph=True
        )[0][:, 2:3]

        du_y_dt = torch.autograd.grad(
            u[:, 1].sum(), xyt0, create_graph=True, retain_graph=True
        )[0][:, 2:3]

        v0_x = torch.full_like(du_x_dt, v0[0])
        v0_y = torch.full_like(du_y_dt, v0[1])

        loss_vel = torch.mean((du_x_dt - v0_x)**2 + (du_y_dt - v0_y)**2)

        return loss_disp + loss_vel

    def boundary_loss(self, xyt_bc: torch.Tensor) -> torch.Tensor:
        """Apply boundary conditions at all times (Dirichlet only for simplicity)."""
        total_loss = torch.tensor(0.0, device=self.device)
        n = 0

        for bc in self.bcs:
            mask = bc.location(xyt_bc[:, :2])
            if not mask.any():
                continue

            x_bc = xyt_bc[mask].requires_grad_(True)
            u_pred = self.network(x_bc)

            if bc.bc_type == BCType.DIRICHLET:
                if bc.component is not None:
                    val = bc.value if isinstance(bc.value, float) else bc.value[bc.component]
                    target = torch.full((x_bc.shape[0], 1), val, device=self.device)
                    total_loss += torch.mean((u_pred[:, bc.component:bc.component+1] - target)**2)
                else:
                    target = torch.tensor([[bc.value[0], bc.value[1]]], device=self.device).expand_as(u_pred)
                    total_loss += torch.mean((u_pred - target)**2)
                n += 1

        return total_loss / max(n, 1)

    def train(
        self,
        epochs: int = 5000,
        n_interior: int = 2000,
        n_boundary: int = 500,
        n_ic: int = 500,
        lr: float = 1e-3,
        u0: Tuple[float, float] = (0.0, 0.0),
        v0: Tuple[float, float] = (0.0, 0.0),
        verbose: bool = True,
    ):
        xyt_int = self._sample_spacetime_interior(n_interior).to(self.device)
        xyt_bc = self._sample_spacetime_boundary(n_boundary).to(self.device)
        xyt_ic = self._sample_initial_conditions(n_ic).to(self.device)

        opt = Adam(self.network.parameters(), lr=lr)
        iterator = tqdm(range(epochs)) if verbose else range(epochs)

        for epoch in iterator:
            opt.zero_grad()

            loss_pde = self.pde_residual(xyt_int)
            loss_bc = self.boundary_loss(xyt_bc)
            loss_ic = self.initial_condition_loss(xyt_ic, u0, v0)

            loss = loss_pde + 10.0 * loss_bc + 10.0 * loss_ic
            loss.backward()
            opt.step()

            self.history['loss'].append(loss.item())
            self.history['loss_pde'].append(loss_pde.item())
            self.history['loss_bc'].append(loss_bc.item())
            self.history['loss_ic'].append(loss_ic.item())

            if verbose and epoch % 100 == 0:
                iterator.set_postfix({
                    'loss': f"{loss.item():.2e}",
                    'pde': f"{loss_pde.item():.2e}",
                    'ic': f"{loss_ic.item():.2e}",
                })

    def predict(self, xyt: torch.Tensor) -> Dict:
        """Predict displacement at space-time points (x, y, t)."""
        self.network.eval()
        with torch.no_grad():
            xyt = xyt.to(self.device)
            u = self.network(xyt)
        return {'displacement': u.cpu()}

    def predict_time_series(self, xy: torch.Tensor, t_values: torch.Tensor) -> Dict:
        """
        Predict displacement at fixed spatial points over time.

        Args:
            xy: (N, 2) spatial points
            t_values: (T,) time values

        Returns:
            displacement: (T, N, 2) array
        """
        results = []
        for t in t_values:
            t_col = torch.full((xy.shape[0], 1), t.item())
            xyt = torch.cat([xy, t_col], dim=1)
            pred = self.predict(xyt)
            results.append(pred['displacement'])
        return {'displacement': torch.stack(results)}  # (T, N, 2)

    def save(self, path: str):
        torch.save({'network': self.network.state_dict(), 'history': self.history}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt['network'])
        self.history = ckpt['history']
