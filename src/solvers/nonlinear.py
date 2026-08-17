"""
Nonlinear structural solver: Von Mises plasticity + geometric nonlinearity.

Network: (x, y) -> (u_x, u_y, eps_p)
where eps_p is the equivalent plastic strain (non-negative).
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Optional, Dict
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN
from ..physics.plasticity import VonMisesPlasticity2D, GeometricNonlinearity2D, PlasticityProperties
from ..physics.elasticity import MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class NonlinearSolver2D:
    """
    PINN solver for 2D nonlinear structural mechanics.

    Supports:
    - Von Mises plasticity (output includes eps_p)
    - Geometric nonlinearity (Green-Lagrange strain)

    Network outputs: (u_x, u_y, eps_p)  -- eps_p passed through softplus >= 0
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        plasticity: PlasticityProperties,
        boundary_conditions: List[BoundaryCondition],
        geometric_nonlinear: bool = False,
        plane_stress: bool = True,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.bcs = boundary_conditions
        self.geometric_nonlinear = geometric_nonlinear
        self.device = torch.device(device)

        if geometric_nonlinear:
            self.physics = GeometricNonlinearity2D(material, plane_stress)
        else:
            self.physics = VonMisesPlasticity2D(material, plasticity, plane_stress)

        self.plasticity_physics = VonMisesPlasticity2D(material, plasticity, plane_stress)

        # output_dim=3: (u_x, u_y, eps_p)
        self.network = PINN(
            input_dim=2, output_dim=3,
            hidden_layers=[64, 64, 64, 64], activation='tanh'
        ).to(self.device)

        self.history = {'loss': [], 'loss_pde': [], 'loss_bc': [], 'loss_plastic': []}

    def _get_outputs(self, x: torch.Tensor):
        """Forward pass; eps_p non-negative via softplus."""
        raw = self.network(x)
        u = raw[:, :2]
        eps_p = torch.nn.functional.softplus(raw[:, 2:3])
        return u, eps_p

    def pde_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Equilibrium: div(sigma) + f = 0"""
        x = x.requires_grad_(True)
        u, eps_p = self._get_outputs(x)

        u_x = torch.autograd.grad(u[:, 0].sum(), x, create_graph=True, retain_graph=True)[0]
        u_y = torch.autograd.grad(u[:, 1].sum(), x, create_graph=True, retain_graph=True)[0]

        if self.geometric_nonlinear:
            E_XX, E_YY, E_XY = self.physics.green_lagrange_strain(u_x, u_y)
            sigma_xx, sigma_yy, sigma_xy = self.physics.second_pk_stress(E_XX, E_YY, E_XY)
        else:
            sigma_xx, sigma_yy, sigma_xy = self.plasticity_physics.elastic_trial_stress(u, u_x, u_y)

        dsxx_dx = torch.autograd.grad(sigma_xx.sum(), x, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsxy_dy = torch.autograd.grad(sigma_xy.sum(), x, create_graph=True, retain_graph=True)[0][:, 1:2]
        dsxy_dx = torch.autograd.grad(sigma_xy.sum(), x, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsyy_dy = torch.autograd.grad(sigma_yy.sum(), x, create_graph=True, retain_graph=True)[0][:, 1:2]

        res_x = dsxx_dx + dsxy_dy
        res_y = dsxy_dx + dsyy_dy

        return torch.mean(res_x**2 + res_y**2)

    def plasticity_loss(self, x: torch.Tensor) -> torch.Tensor:
        """Penalize yield surface violations."""
        x = x.requires_grad_(True)
        u, eps_p = self._get_outputs(x)

        u_x = torch.autograd.grad(u[:, 0].sum(), x, create_graph=True, retain_graph=True)[0]
        u_y = torch.autograd.grad(u[:, 1].sum(), x, create_graph=True, retain_graph=True)[0]

        sigma_xx, sigma_yy, sigma_xy = self.plasticity_physics.elastic_trial_stress(u, u_x, u_y)
        return self.plasticity_physics.plastic_residual(sigma_xx, sigma_yy, sigma_xy, eps_p)

    def boundary_loss(self, x_bc: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=self.device)
        n = 0
        for bc in self.bcs:
            mask = bc.location(x_bc)
            if not mask.any():
                continue
            x_b = x_bc[mask].requires_grad_(True)
            u_pred, _ = self._get_outputs(x_b)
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
        lr: float = 1e-3,
        verbose: bool = True,
    ):
        x_int = self.domain.sample_interior(n_interior).to(self.device)
        x_bc = self.domain.sample_boundary(n_boundary).to(self.device)

        opt = Adam(self.network.parameters(), lr=lr)
        iterator = tqdm(range(epochs)) if verbose else range(epochs)

        for epoch in iterator:
            opt.zero_grad()
            loss_pde = self.pde_residual(x_int)
            loss_bc = self.boundary_loss(x_bc)
            loss_plastic = self.plasticity_loss(x_int)
            loss = loss_pde + 10.0 * loss_bc + 5.0 * loss_plastic
            loss.backward()
            opt.step()

            self.history['loss'].append(loss.item())
            self.history['loss_pde'].append(loss_pde.item())
            self.history['loss_bc'].append(loss_bc.item())
            self.history['loss_plastic'].append(loss_plastic.item())

            if verbose and epoch % 100 == 0:
                iterator.set_postfix({
                    'loss': f"{loss.item():.2e}",
                    'plastic': f"{loss_plastic.item():.2e}",
                })

    def predict(self, x: torch.Tensor) -> Dict:
        self.network.eval()
        with torch.no_grad():
            x_dev = x.to(self.device)
            u, eps_p = self._get_outputs(x_dev)
        return {'displacement': u.cpu(), 'plastic_strain': eps_p.cpu()}

    def save(self, path: str):
        torch.save({'network': self.network.state_dict(), 'history': self.history}, path)
