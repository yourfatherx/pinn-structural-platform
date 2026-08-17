"""
Thermal solver for 2D heat equation and coupled thermo-mechanical analysis.

Solvers:
- SteadyThermalSolver2D: -div(k*grad(T)) = Q with Dirichlet/Neumann BCs
- ThermoMechanicalSolver2D: Coupled heat + elasticity with thermal expansion
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Optional, Dict, Tuple
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN
from ..physics.thermal import SteadyHeatEquation, ThermoMechanical2D, ThermalProperties
from ..physics.elasticity import LinearElasticity2D, MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class SteadyThermalSolver2D:
    """
    PINN solver for steady-state heat equation: -k*laplacian(T) = Q

    Network: (x, y) -> T
    """

    def __init__(
        self,
        domain: Domain2D,
        thermal: ThermalProperties,
        boundary_conditions: List[BoundaryCondition],
        heat_source: float = 0.0,
        network_config: Optional[Dict] = None,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.thermal = thermal
        self.bcs = boundary_conditions
        self.device = torch.device(device)

        self.physics = SteadyHeatEquation(thermal, heat_source)

        if network_config is None:
            network_config = {'hidden_layers': [64, 64, 64, 64], 'activation': 'tanh'}

        # Scalar output: temperature T(x,y)
        self.network = PINN(input_dim=2, output_dim=1, **network_config).to(self.device)
        self.history = {'loss': [], 'loss_pde': [], 'loss_bc': []}

    def pde_residual(self, x: torch.Tensor) -> torch.Tensor:
        """Residual of -k*(T_xx + T_yy) - Q = 0"""
        x = x.requires_grad_(True)
        T = self.network(x)  # (N, 1)

        T_grad = torch.autograd.grad(
            T.sum(), x, create_graph=True, retain_graph=True
        )[0]  # (N, 2)

        T_xx = torch.autograd.grad(
            T_grad[:, 0].sum(), x, create_graph=True, retain_graph=True
        )[0][:, 0:1]

        T_yy = torch.autograd.grad(
            T_grad[:, 1].sum(), x, create_graph=True, retain_graph=True
        )[0][:, 1:2]

        residual = self.physics.pde_residual(T, T_grad, T_xx, T_yy)
        return torch.mean(residual**2)

    def boundary_loss(self, x_bc: torch.Tensor) -> torch.Tensor:
        """
        Dirichlet: T = T_prescribed
        Neumann: k * dT/dn = q_prescribed (heat flux)
        """
        total = torch.tensor(0.0, device=self.device)
        n = 0

        for bc in self.bcs:
            mask = bc.location(x_bc)
            if not mask.any():
                continue

            x_b = x_bc[mask].requires_grad_(True)

            if bc.bc_type == BCType.DIRICHLET:
                T_pred = self.network(x_b)
                target = torch.full_like(T_pred, bc.value)
                total += torch.mean((T_pred - target)**2)
                n += 1

            elif bc.bc_type == BCType.NEUMANN:
                T_pred = self.network(x_b)
                T_grad = torch.autograd.grad(
                    T_pred.sum(), x_b, create_graph=True, retain_graph=True
                )[0]
                # Heat flux = k * dT/dn; assume normal computed from bounds
                normals = self._compute_normals(x_b)
                q_pred = self.thermal.k * torch.sum(T_grad * normals, dim=1, keepdim=True)
                q_target = torch.full_like(q_pred, bc.value)
                total += torch.mean((q_pred - q_target)**2)
                n += 1

        return total / max(n, 1)

    def _compute_normals(self, x: torch.Tensor) -> torch.Tensor:
        bounds = self.domain.get_bounds()
        tol = 1e-6
        normals = torch.zeros_like(x)
        normals[torch.abs(x[:, 0] - bounds[0][0]) < tol] = torch.tensor([-1.0, 0.0], device=self.device)
        normals[torch.abs(x[:, 0] - bounds[0][1]) < tol] = torch.tensor([1.0, 0.0], device=self.device)
        normals[torch.abs(x[:, 1] - bounds[1][0]) < tol] = torch.tensor([0.0, -1.0], device=self.device)
        normals[torch.abs(x[:, 1] - bounds[1][1]) < tol] = torch.tensor([0.0, 1.0], device=self.device)
        return normals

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
            loss = loss_pde + 10.0 * loss_bc
            loss.backward()
            opt.step()

            self.history['loss'].append(loss.item())
            self.history['loss_pde'].append(loss_pde.item())
            self.history['loss_bc'].append(loss_bc.item())

            if verbose and epoch % 100 == 0:
                iterator.set_postfix({
                    'loss': f"{loss.item():.2e}",
                    'pde': f"{loss_pde.item():.2e}",
                    'bc': f"{loss_bc.item():.2e}",
                })

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Returns temperature field T(x,y)."""
        self.network.eval()
        with torch.no_grad():
            return self.network(x.to(self.device)).cpu()

    def save(self, path: str):
        torch.save({'network': self.network.state_dict(), 'history': self.history}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.network.load_state_dict(ckpt['network'])
        self.history = ckpt['history']


class ThermoMechanicalSolver2D:
    """
    Coupled thermo-mechanical PINN solver.

    Two-network approach:
    1. Thermal network: (x,y) -> T   [trains on heat equation]
    2. Mechanical network: (x,y) -> (u_x, u_y)  [trains on elastic eq. with thermal load]

    Can be solved:
    - Sequentially: solve heat first, then use T field in mechanics (one-way coupling)
    - Jointly: train both networks simultaneously (two-way, for completeness)
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        thermal_props: ThermalProperties,
        thermal_bcs: List[BoundaryCondition],
        mechanical_bcs: List[BoundaryCondition],
        heat_source: float = 0.0,
        plane_stress: bool = True,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.device = torch.device(device)

        # Thermal solver
        self.thermal_solver = SteadyThermalSolver2D(
            domain, thermal_props, thermal_bcs, heat_source, device=device
        )

        # Thermo-mechanical physics
        self.physics = ThermoMechanical2D(material, thermal_props, plane_stress)

        # Mechanical network: (x,y) -> (u_x, u_y)
        self.mech_network = PINN(
            input_dim=2, output_dim=2,
            hidden_layers=[64, 64, 64, 64], activation='tanh'
        ).to(self.device)

        self.mechanical_bcs = mechanical_bcs
        self.history = {'loss': [], 'loss_pde': [], 'loss_bc': []}

    def train_thermal(self, epochs: int = 3000, **kwargs):
        """Step 1: Train thermal network."""
        print("Training thermal solver...")
        self.thermal_solver.train(epochs=epochs, **kwargs)

    def pde_residual(self, x: torch.Tensor) -> torch.Tensor:
        """
        Mechanical equilibrium with thermal strain:
        div(sigma_mechanical) + f = 0
        where sigma uses (eps - eps_thermal)
        """
        x = x.requires_grad_(True)
        u = self.mech_network(x)

        # Temperature from frozen thermal network
        with torch.no_grad():
            T = self.thermal_solver.network(x)  # (N, 1)

        u_x = torch.autograd.grad(
            u[:, 0].sum(), x, create_graph=True, retain_graph=True
        )[0]
        u_y = torch.autograd.grad(
            u[:, 1].sum(), x, create_graph=True, retain_graph=True
        )[0]

        sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress_with_thermal(u, u_x, u_y, T)

        # Stress divergence
        dsxx_dx = torch.autograd.grad(sigma_xx.sum(), x, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsxy_dy = torch.autograd.grad(sigma_xy.sum(), x, create_graph=True, retain_graph=True)[0][:, 1:2]
        dsxy_dx = torch.autograd.grad(sigma_xy.sum(), x, create_graph=True, retain_graph=True)[0][:, 0:1]
        dsyy_dy = torch.autograd.grad(sigma_yy.sum(), x, create_graph=True, retain_graph=True)[0][:, 1:2]

        f_x = self.physics.body_force[0]
        f_y = self.physics.body_force[1]

        res_x = dsxx_dx + dsxy_dy + f_x
        res_y = dsxy_dx + dsyy_dy + f_y

        return torch.mean(res_x**2 + res_y**2)

    def boundary_loss(self, x_bc: torch.Tensor) -> torch.Tensor:
        total = torch.tensor(0.0, device=self.device)
        n = 0
        for bc in self.mechanical_bcs:
            mask = bc.location(x_bc)
            if not mask.any():
                continue
            x_b = x_bc[mask].requires_grad_(True)
            u_pred = self.mech_network(x_b)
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

    def train_mechanical(self, epochs: int = 5000, n_interior: int = 2000,
                         n_boundary: int = 500, lr: float = 1e-3, verbose: bool = True):
        """Step 2: Train mechanical network using frozen temperature field."""
        x_int = self.domain.sample_interior(n_interior).to(self.device)
        x_bc = self.domain.sample_boundary(n_boundary).to(self.device)

        opt = Adam(self.mech_network.parameters(), lr=lr)
        iterator = tqdm(range(epochs), desc="Thermo-mechanical") if verbose else range(epochs)

        for epoch in iterator:
            opt.zero_grad()
            loss_pde = self.pde_residual(x_int)
            loss_bc = self.boundary_loss(x_bc)
            loss = loss_pde + 10.0 * loss_bc
            loss.backward()
            opt.step()

            self.history['loss'].append(loss.item())
            self.history['loss_pde'].append(loss_pde.item())
            self.history['loss_bc'].append(loss_bc.item())

            if verbose and epoch % 100 == 0:
                iterator.set_postfix({'loss': f"{loss.item():.2e}"})

    def train(self, thermal_epochs: int = 3000, mech_epochs: int = 5000, **kwargs):
        """Full sequential thermo-mechanical training."""
        self.train_thermal(epochs=thermal_epochs)
        self.train_mechanical(epochs=mech_epochs, **kwargs)

    def predict(self, x: torch.Tensor) -> Dict:
        """Predict temperature and displacement at points."""
        with torch.no_grad():
            x_dev = x.to(self.device)
            T = self.thermal_solver.network(x_dev).cpu()
            u = self.mech_network(x_dev).cpu()
        return {'temperature': T, 'displacement': u}

    def save(self, path: str):
        torch.save({
            'thermal': self.thermal_solver.network.state_dict(),
            'mechanical': self.mech_network.state_dict(),
            'history': self.history,
        }, path)
