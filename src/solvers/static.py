"""
Static solver for 2D linear elasticity.

Implements PINN training loop with:
- Physics residual loss (equilibrium equations)
- Boundary condition loss (Dirichlet and Neumann)
- Adaptive weighting
- Training monitoring
"""

import torch
import torch.nn as nn
from torch.optim import Adam, LBFGS
from typing import List, Optional, Dict, Tuple
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN
from ..physics.elasticity import LinearElasticity2D, MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class StaticSolver2D:
    """
    PINN solver for 2D static linear elasticity.

    Solves: div(σ) + f = 0
    with specified boundary conditions.
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        boundary_conditions: List[BoundaryCondition],
        network_config: Optional[Dict] = None,
        plane_stress: bool = True,
        device: str = 'cpu'
    ):
        self.domain = domain
        self.material = material
        self.bcs = boundary_conditions
        self.plane_stress = plane_stress
        self.device = torch.device(device)

        # Physics
        self.physics = LinearElasticity2D(material, plane_stress)

        # Network
        if network_config is None:
            network_config = {
                'hidden_layers': [64, 64, 64, 64],
                'activation': 'tanh'
            }

        self.network = PINN(
            input_dim=2,
            output_dim=2,  # u_x, u_y
            **network_config
        ).to(self.device)

        # Loss weights (adaptive)
        self.w_pde = nn.Parameter(torch.tensor(1.0))
        self.w_bc = nn.Parameter(torch.tensor(1.0))

        # Training history
        self.history = {
            'loss': [],
            'loss_pde': [],
            'loss_bc': [],
        }

    def pde_residual(self, x_interior: torch.Tensor) -> torch.Tensor:
        """
        Compute PDE residual at interior points.

        Returns scalar loss averaged over all interior points.
        """
        x_interior = x_interior.requires_grad_(True)

        # Forward pass
        u = self.network(x_interior)  # (N, 2)

        # First derivatives
        u_x = torch.autograd.grad(
            u[:, 0].sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0]  # (N, 2) - [∂u_x/∂x, ∂u_x/∂y]

        u_y = torch.autograd.grad(
            u[:, 1].sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0]  # (N, 2) - [∂u_y/∂x, ∂u_y/∂y]

        # Stress
        sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u, u_x, u_y)

        # Second derivatives (stress gradients)
        sigma_xx_x = torch.autograd.grad(
            sigma_xx.sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0][:, 0:1]

        sigma_xy_x = torch.autograd.grad(
            sigma_xy.sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0][:, 0:1]

        sigma_xy_y = torch.autograd.grad(
            sigma_xy.sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0][:, 1:2]

        sigma_yy_y = torch.autograd.grad(
            sigma_yy.sum(), x_interior,
            create_graph=True, retain_graph=True
        )[0][:, 1:2]

        # Equilibrium residual
        f_x = torch.tensor([[self.physics.body_force[0]]], device=self.device)
        f_y = torch.tensor([[self.physics.body_force[1]]], device=self.device)

        residual_x = sigma_xx_x + sigma_xy_y + f_x
        residual_y = sigma_xy_x + sigma_yy_y + f_y

        # MSE loss
        loss = torch.mean(residual_x**2 + residual_y**2)
        return loss

    def boundary_loss(self, x_boundary: torch.Tensor) -> torch.Tensor:
        """
        Compute boundary condition loss.

        Handles both Dirichlet and Neumann conditions.
        """
        total_loss = 0.0
        n_conditions = 0

        for bc in self.bcs:
            # Find points on this boundary
            mask = bc.location(x_boundary)
            if not mask.any():
                continue

            x_bc = x_boundary[mask]
            x_bc = x_bc.requires_grad_(True)

            if bc.bc_type == BCType.DIRICHLET:
                # Displacement BC: u = u_prescribed
                u_pred = self.network(x_bc)

                if bc.component is not None:
                    # Specific component
                    u_target = torch.full(
                        (x_bc.shape[0], 1),
                        bc.value if isinstance(bc.value, float) else bc.value[bc.component],
                        device=self.device
                    )
                    loss = torch.mean((u_pred[:, bc.component:bc.component+1] - u_target)**2)
                else:
                    # All components
                    u_target = torch.tensor(
                        [[bc.value[0], bc.value[1]]],
                        device=self.device
                    ).expand_as(u_pred)
                    loss = torch.mean((u_pred - u_target)**2)

                total_loss += loss
                n_conditions += 1

            elif bc.bc_type == BCType.NEUMANN:
                # Traction BC: σ·n = t_prescribed
                u = self.network(x_bc)

                # Compute stress
                u_x = torch.autograd.grad(
                    u[:, 0].sum(), x_bc,
                    create_graph=True, retain_graph=True
                )[0]
                u_y = torch.autograd.grad(
                    u[:, 1].sum(), x_bc,
                    create_graph=True, retain_graph=True
                )[0]

                sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u, u_x, u_y)

                # Need normal vectors for traction
                # For now, assume horizontal/vertical boundaries
                # This should be improved for general boundaries
                normals = self._compute_normals(x_bc)

                # Traction: t = σ·n
                t_x = sigma_xx * normals[:, 0:1] + sigma_xy * normals[:, 1:2]
                t_y = sigma_xy * normals[:, 0:1] + sigma_yy * normals[:, 1:2]

                # Target traction
                if isinstance(bc.value, (int, float)):
                    t_target = torch.full_like(t_x, bc.value)
                    if bc.component == 0:
                        loss = torch.mean((t_x - t_target)**2)
                    else:
                        loss = torch.mean((t_y - t_target)**2)
                else:
                    t_target = torch.tensor([[bc.value[0], bc.value[1]]], device=self.device)
                    t_target = t_target.expand(t_x.shape[0], 2)
                    loss = torch.mean((t_x - t_target[:, 0:1])**2 + (t_y - t_target[:, 1:2])**2)

                total_loss += loss
                n_conditions += 1

        return total_loss / max(n_conditions, 1)

    def _compute_normals(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute outward normal vectors at boundary points.

        Simplified for rectangular domains - should be extended.
        """
        bounds = self.domain.get_bounds()
        tol = 1e-6

        normals = torch.zeros_like(x)

        # Left boundary (x = x_min)
        mask = torch.abs(x[:, 0] - bounds[0][0]) < tol
        normals[mask] = torch.tensor([-1.0, 0.0], device=self.device)

        # Right boundary (x = x_max)
        mask = torch.abs(x[:, 0] - bounds[0][1]) < tol
        normals[mask] = torch.tensor([1.0, 0.0], device=self.device)

        # Bottom boundary (y = y_min)
        mask = torch.abs(x[:, 1] - bounds[1][0]) < tol
        normals[mask] = torch.tensor([0.0, -1.0], device=self.device)

        # Top boundary (y = y_max)
        mask = torch.abs(x[:, 1] - bounds[1][1]) < tol
        normals[mask] = torch.tensor([0.0, 1.0], device=self.device)

        return normals

    def train(
        self,
        epochs: int = 5000,
        n_interior: int = 2000,
        n_boundary: int = 500,
        optimizer: str = 'adam',
        lr: float = 1e-3,
        verbose: bool = True
    ):
        """
        Train the PINN.

        Args:
            epochs: Number of training iterations
            n_interior: Number of interior collocation points
            n_boundary: Number of boundary collocation points
            optimizer: 'adam' or 'lbfgs'
            lr: Learning rate
            verbose: Show progress bar
        """
        # Sample collocation points
        x_interior = self.domain.sample_interior(n_interior).to(self.device)
        x_boundary = self.domain.sample_boundary(n_boundary).to(self.device)

        # Optimizer
        if optimizer == 'adam':
            opt = Adam(self.network.parameters(), lr=lr)
        elif optimizer == 'lbfgs':
            opt = LBFGS(
                self.network.parameters(),
                lr=lr,
                max_iter=20,
                history_size=50,
                line_search_fn='strong_wolfe'
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")

        # Training loop
        iterator = tqdm(range(epochs)) if verbose else range(epochs)

        for epoch in iterator:
            def closure():
                opt.zero_grad()

                # Compute losses
                loss_pde = self.pde_residual(x_interior)
                loss_bc = self.boundary_loss(x_boundary)

                # Total loss
                loss = loss_pde + 10.0 * loss_bc  # Weight BC higher initially

                loss.backward()

                # Store history
                self.history['loss'].append(loss.item())
                self.history['loss_pde'].append(loss_pde.item())
                self.history['loss_bc'].append(loss_bc.item())

                return loss

            if optimizer == 'lbfgs':
                opt.step(closure)
            else:
                loss = closure()
                opt.step()

            # Update progress bar
            if verbose and epoch % 100 == 0:
                iterator.set_postfix({
                    'loss': f"{self.history['loss'][-1]:.2e}",
                    'pde': f"{self.history['loss_pde'][-1]:.2e}",
                    'bc': f"{self.history['loss_bc'][-1]:.2e}"
                })

    def predict(
        self,
        x: torch.Tensor,
        compute_stress: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Predict displacement and stress at given points.

        Args:
            x: Points (N, 2)
            compute_stress: Also compute stress components

        Returns:
            Dictionary with 'displacement' and optionally 'stress', 'strain', 'von_mises'
        """
        self.network.eval()
        with torch.no_grad():
            x = x.to(self.device)
            x = x.requires_grad_(True)

            u = self.network(x)
            result = {'displacement': u.cpu()}

            if compute_stress:
                # Compute gradients
                u_x = torch.autograd.grad(
                    u[:, 0].sum(), x,
                    create_graph=False, retain_graph=True
                )[0]
                u_y = torch.autograd.grad(
                    u[:, 1].sum(), x,
                    create_graph=False, retain_graph=False
                )[0]

                # Stress
                sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u, u_x, u_y)

                # Von Mises
                von_mises = self.physics.von_mises_stress(sigma_xx, sigma_yy, sigma_xy)

                result['stress'] = {
                    'xx': sigma_xx.cpu(),
                    'yy': sigma_yy.cpu(),
                    'xy': sigma_xy.cpu()
                }
                result['von_mises'] = von_mises.cpu()

        return result

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'network': self.network.state_dict(),
            'history': self.history,
            'material': self.material,
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        self.history = checkpoint['history']
