"""
Seismic response analysis using PINNs.

Approaches:
1. Response Spectrum Method: given a design spectrum Sa(T), compute max response
2. Time-history analysis: solve dynamic equation under ground motion acceleration u_g(t)

Ground motion equation of motion:
  rho * u_tt + div(sigma) = -rho * u_g_tt(t)  (relative displacement formulation)

where u_g_tt is the ground acceleration record.
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Optional, Dict, Tuple, Callable
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN
from ..physics.dynamics import DynamicElasticity2D
from ..physics.elasticity import MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class SeismicSolver2D:
    """
    PINN solver for seismic (earthquake) response analysis.

    Solves: rho * u_tt + div(sigma(u)) = -rho * a_g(t)
    where a_g(t) is the ground acceleration (2D: [a_gx(t), a_gy(t)]).

    Network: (x, y, t) -> (u_x, u_y)  [relative displacement]
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        boundary_conditions: List[BoundaryCondition],
        t_end: float,
        ground_acceleration: Callable[[torch.Tensor], torch.Tensor],
        damping_ratio: float = 0.05,
        plane_stress: bool = True,
        device: str = 'cpu',
    ):
        """
        Args:
            ground_acceleration: function t -> (a_gx, a_gy) tensors, shape (N,1) each
            damping_ratio: Rayleigh damping ratio zeta (applied as proportional damping)
        """
        self.domain = domain
        self.material = material
        self.bcs = boundary_conditions
        self.t_end = t_end
        self.ag = ground_acceleration
        self.zeta = damping_ratio
        self.device = torch.device(device)

        self.physics = DynamicElasticity2D(material, plane_stress)

        self.network = PINN(
            input_dim=3, output_dim=2,
            hidden_layers=[64, 64, 64, 64], activation='tanh'
        ).to(self.device)

        self.history = {'loss': [], 'loss_pde': [], 'loss_bc': [], 'loss_ic': []}

    def _sample_spacetime(self, n: int) -> torch.Tensor:
        xy = self.domain.sample_interior(n)
        t = torch.rand(n, 1) * self.t_end
        return torch.cat([xy, t], dim=1)

    def _sample_boundary(self, n: int) -> torch.Tensor:
        xy = self.domain.sample_boundary(n)
        t = torch.rand(n, 1) * self.t_end
        return torch.cat([xy, t], dim=1)

    def _sample_ic(self, n: int) -> torch.Tensor:
        xy = self.domain.sample_interior(n)
        t = torch.zeros(n, 1)
        return torch.cat([xy, t], dim=1)

    def pde_residual(self, xyt: torch.Tensor) -> torch.Tensor:
        """
        rho * u_tt + c * u_t + div(sigma) = -rho * a_g(t)
        c = Rayleigh damping coefficient (simplified as 2*zeta*omega_1*rho)
        """
        xyt = xyt.requires_grad_(True)
        u = self.network(xyt)

        def first_deriv(comp):
            return torch.autograd.grad(
                u[:, comp].sum(), xyt, create_graph=True, retain_graph=True
            )[0]

        du_x = first_deriv(0)   # (N, 3): d/d(x,y,t)
        du_y = first_deriv(1)

        # Second time derivatives
        du_x_t = torch.autograd.grad(
            du_x[:, 2].sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 2:3]

        du_y_t = torch.autograd.grad(
            du_y[:, 2].sum(), xyt, create_graph=True, retain_graph=True
        )[0][:, 2:3]

        # First time derivatives (for damping)
        vel_x = du_x[:, 2:3]
        vel_y = du_y[:, 2:3]

        # Spatial stress divergence
        u_x_sp = du_x[:, :2]
        u_y_sp = du_y[:, :2]
        sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u, u_x_sp, u_y_sp)

        dsxx_dx = torch.autograd.grad(sigma_xx.sum(), xyt, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsxy_dy = torch.autograd.grad(sigma_xy.sum(), xyt, create_graph=True, retain_graph=True)[0][:, 1:2]
        dsxy_dx = torch.autograd.grad(sigma_xy.sum(), xyt, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsyy_dy = torch.autograd.grad(sigma_yy.sum(), xyt, create_graph=True, retain_graph=True)[0][:, 1:2]

        # Ground acceleration at sample times
        t_col = xyt[:, 2:3]
        ag = self.ag(t_col)  # (N, 2)
        ag_x = ag[:, 0:1]
        ag_y = ag[:, 1:2]

        # Rayleigh damping: c * v  (simplified, proportional to rho)
        # omega_1 estimated as pi^2 * sqrt(E/rho) / L^2 -- user sets via damping_ratio
        # Here: use alpha*rho*u_t with alpha = 2*zeta*omega_approx
        omega_approx = np.pi  # placeholder; user should set or estimate
        c = 2.0 * self.zeta * omega_approx * self.physics.rho

        res_x = self.physics.rho * du_x_t + c * vel_x + dsxx_dx + dsxy_dy + self.physics.rho * ag_x
        res_y = self.physics.rho * du_y_t + c * vel_y + dsxy_dx + dsyy_dy + self.physics.rho * ag_y

        return torch.mean(res_x**2 + res_y**2)

    def initial_condition_loss(self, xyt0: torch.Tensor) -> torch.Tensor:
        """Zero initial displacement and velocity."""
        xyt0 = xyt0.requires_grad_(True)
        u = self.network(xyt0)
        loss_disp = torch.mean(u**2)

        vel_x = torch.autograd.grad(u[:, 0].sum(), xyt0, create_graph=True, retain_graph=True)[0][:, 2:3]
        vel_y = torch.autograd.grad(u[:, 1].sum(), xyt0, create_graph=True, retain_graph=True)[0][:, 2:3]
        loss_vel = torch.mean(vel_x**2 + vel_y**2)

        return loss_disp + loss_vel

    def boundary_loss(self, xyt_bc: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=self.device)
        n = 0
        for bc in self.bcs:
            mask = bc.location(xyt_bc[:, :2])
            if not mask.any():
                continue
            x_b = xyt_bc[mask]
            u_pred = self.network(x_b)
            if bc.bc_type == BCType.DIRICHLET:
                if bc.component is not None:
                    val = bc.value if isinstance(bc.value, float) else bc.value[bc.component]
                    target = torch.full((x_b.shape[0], 1), val, device=self.device)
                    total += torch.mean((u_pred[:, bc.component:bc.component+1] - target)**2)
                else:
                    target = torch.tensor([[bc.value[0], bc.value[1]]], device=self.device).expand_as(u_pred)
                    total += torch.mean((u_pred - target)**2)
                n += 1
        return total / max(n, 1)

    def train(
        self,
        epochs: int = 5000,
        n_interior: int = 2000,
        n_boundary: int = 500,
        n_ic: int = 500,
        lr: float = 1e-3,
        verbose: bool = True,
    ):
        xyt_int = self._sample_spacetime(n_interior).to(self.device)
        xyt_bc = self._sample_boundary(n_boundary).to(self.device)
        xyt_ic = self._sample_ic(n_ic).to(self.device)

        opt = Adam(self.network.parameters(), lr=lr)
        iterator = tqdm(range(epochs), desc="Seismic") if verbose else range(epochs)

        for epoch in iterator:
            opt.zero_grad()
            loss_pde = self.pde_residual(xyt_int)
            loss_bc = self.boundary_loss(xyt_bc)
            loss_ic = self.initial_condition_loss(xyt_ic)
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
                })

    def predict(self, xyt: torch.Tensor) -> Dict:
        self.network.eval()
        with torch.no_grad():
            u = self.network(xyt.to(self.device))
        return {'displacement': u.cpu()}

    def max_response(self, xy: torch.Tensor, n_t: int = 200) -> Dict:
        """
        Compute peak response at each spatial point over the time window.

        Returns max absolute displacement and its time.
        """
        t_vals = torch.linspace(0, self.t_end, n_t)
        max_disp = torch.zeros(xy.shape[0], 2)

        for t in t_vals:
            t_col = torch.full((xy.shape[0], 1), t.item())
            xyt = torch.cat([xy, t_col], dim=1)
            pred = self.predict(xyt)
            u = pred['displacement'].abs()
            max_disp = torch.max(max_disp, u)

        return {'max_displacement': max_disp}

    def save(self, path: str):
        torch.save({'network': self.network.state_dict(), 'history': self.history}, path)
