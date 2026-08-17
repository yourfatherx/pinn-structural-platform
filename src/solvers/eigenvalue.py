"""
Eigenvalue solver for buckling and modal analysis.

Two problems:
1. Buckling: K * phi = lambda * K_G * phi
   Critical load: P_cr = lambda * P_ref
   Uses PINN to compute stiffness and geometric stiffness matrices.

2. Modal analysis (free vibration): K * phi = omega^2 * M * phi
   Natural frequencies: omega_n
   Mode shapes: phi_n

Both solved via energy method with PINN shape functions.
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from typing import List, Optional, Dict, Tuple
import numpy as np
from tqdm import tqdm

from ..networks.base import PINN
from ..physics.elasticity import LinearElasticity2D, MaterialProperties
from ..geometry.domain import Domain2D, BoundaryCondition, BCType


class ModalAnalysis2D:
    """
    PINN-based modal analysis: find natural frequencies and mode shapes.

    Approach:
    - Train N separate networks, each as a candidate mode shape phi_n(x,y)
    - Minimize Rayleigh quotient: omega^2 = integral(phi*K*phi) / integral(rho*phi*phi)
    - Enforce orthogonality with previous modes
    - The mode with lowest Rayleigh quotient is the fundamental mode

    Simplified implementation: energy-based Rayleigh-Ritz with PINN trial functions.
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        boundary_conditions: List[BoundaryCondition],
        n_modes: int = 3,
        plane_stress: bool = True,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.material = material
        self.bcs = boundary_conditions
        self.n_modes = n_modes
        self.device = torch.device(device)

        self.physics = LinearElasticity2D(material, plane_stress)

        # One network per mode
        self.networks = nn.ModuleList([
            PINN(input_dim=2, output_dim=2, hidden_layers=[64, 64, 64], activation='tanh')
            for _ in range(n_modes)
        ]).to(self.device)

        self.natural_frequencies = []
        self.history = [{'loss': []} for _ in range(n_modes)]

    def _strain_energy(self, phi: torch.Tensor, phi_x: torch.Tensor, phi_y: torch.Tensor) -> torch.Tensor:
        """
        Strain energy density: U = 0.5 * eps : sigma
        Integrated over domain by averaging over collocation points * volume.
        """
        sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(phi, phi_x, phi_y)

        eps_xx = phi_x[:, 0:1]
        eps_yy = phi_y[:, 1:2]
        eps_xy = 0.5 * (phi_x[:, 1:2] + phi_y[:, 0:1])

        # Strain energy density
        U = 0.5 * (sigma_xx * eps_xx + sigma_yy * eps_yy + 2 * sigma_xy * eps_xy)
        return torch.mean(U)

    def _kinetic_energy_density(self, phi: torch.Tensor) -> torch.Tensor:
        """
        Kinetic energy density for Rayleigh quotient: T = 0.5 * rho * ||phi||^2
        """
        return torch.mean(0.5 * self.physics.rho * torch.sum(phi**2, dim=1, keepdim=True))

    def _rayleigh_quotient(self, x: torch.Tensor, network: nn.Module) -> torch.Tensor:
        """
        Rayleigh quotient: R = U / T = omega^2
        Minimizing R gives natural frequency squared.
        """
        x = x.requires_grad_(True)
        phi = network(x)

        phi_x = torch.autograd.grad(
            phi[:, 0].sum(), x, create_graph=True, retain_graph=True
        )[0]
        phi_y = torch.autograd.grad(
            phi[:, 1].sum(), x, create_graph=True, retain_graph=True
        )[0]

        U = self._strain_energy(phi, phi_x, phi_y)
        T = self._kinetic_energy_density(phi)

        # Rayleigh quotient (add eps for stability)
        R = U / (T + 1e-12)
        return R, phi

    def _bc_loss(self, x_bc: torch.Tensor, network: nn.Module) -> torch.Tensor:
        """Enforce zero displacement at fixed boundaries (Dirichlet homogeneous)."""
        total = torch.tensor(0.0, device=self.device)
        n = 0
        for bc in self.bcs:
            if bc.bc_type != BCType.DIRICHLET:
                continue
            mask = bc.location(x_bc)
            if not mask.any():
                continue
            phi = network(x_bc[mask])
            if bc.component is not None:
                total += torch.mean(phi[:, bc.component:bc.component+1]**2)
            else:
                total += torch.mean(phi**2)
            n += 1
        return total / max(n, 1)

    def _orthogonality_loss(
        self,
        x: torch.Tensor,
        network: nn.Module,
        prev_networks: List[nn.Module]
    ) -> torch.Tensor:
        """
        Orthogonality constraint: <phi_n, phi_m>_M = 0 for m < n
        Inner product: integral(rho * phi_n . phi_m)
        """
        if not prev_networks:
            return torch.tensor(0.0, device=self.device)

        with torch.no_grad():
            phi_n = network(x)

        total = torch.tensor(0.0, device=self.device, requires_grad=True)
        for prev in prev_networks:
            with torch.no_grad():
                phi_m = prev(x)
            # Mass-weighted inner product
            inner = torch.mean(self.physics.rho * torch.sum(phi_n * phi_m, dim=1))
            total = total + inner**2

        return total

    def solve_mode(
        self,
        mode_idx: int,
        epochs: int = 3000,
        n_interior: int = 1000,
        n_boundary: int = 300,
        lr: float = 1e-3,
        verbose: bool = True,
    ) -> float:
        """
        Solve for the mode_idx-th natural frequency and mode shape.
        Must call in order: mode 0 first, then 1, etc.
        """
        x_int = self.domain.sample_interior(n_interior).to(self.device)
        x_bc = self.domain.sample_boundary(n_boundary).to(self.device)

        network = self.networks[mode_idx]
        prev = list(self.networks[:mode_idx])
        opt = Adam(network.parameters(), lr=lr)

        iterator = tqdm(range(epochs), desc=f"Mode {mode_idx+1}") if verbose else range(epochs)

        for _ in iterator:
            opt.zero_grad()
            R, phi = self._rayleigh_quotient(x_int, network)
            bc_loss = self._bc_loss(x_bc, network)
            orth_loss = self._orthogonality_loss(x_int, network, prev)

            # Normalize mode shape to unit mass (||phi||_M = 1)
            norm = self._kinetic_energy_density(phi)
            norm_loss = (norm - 1.0)**2

            loss = R + 100.0 * bc_loss + 100.0 * orth_loss + 10.0 * norm_loss
            loss.backward()
            opt.step()

            self.history[mode_idx]['loss'].append(loss.item())

        # Compute final frequency
        with torch.no_grad():
            x_int_fresh = self.domain.sample_interior(2000).to(self.device)
            R_final, _ = self._rayleigh_quotient(x_int_fresh, network)
            omega_sq = R_final.item()
            omega = np.sqrt(max(omega_sq, 0.0))
            freq_hz = omega / (2 * np.pi)

        self.natural_frequencies.append(freq_hz)
        return freq_hz

    def solve_all(self, epochs: int = 3000, **kwargs) -> List[float]:
        """Solve for all n_modes natural frequencies."""
        freqs = []
        for i in range(self.n_modes):
            f = self.solve_mode(i, epochs=epochs, **kwargs)
            freqs.append(f)
            print(f"Mode {i+1}: f = {f:.4f} Hz")
        return freqs

    def predict_mode_shape(self, mode_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Get mode shape displacement at given points."""
        self.networks[mode_idx].eval()
        with torch.no_grad():
            return self.networks[mode_idx](x.to(self.device)).cpu()


class BucklingAnalysis2D:
    """
    PINN-based linear buckling analysis.

    Critical load multiplier lambda_cr such that:
      (K + lambda_cr * K_G) * phi = 0

    Approach:
    - Solve static problem for pre-buckling stress under reference load P_ref
    - Compute geometric stiffness K_G from pre-buckling stress
    - Find lambda_cr via Rayleigh quotient on combined stiffness

    lambda_cr = min_phi { phi^T K phi / (-phi^T K_G phi) }
    P_cr = lambda_cr * P_ref
    """

    def __init__(
        self,
        domain: Domain2D,
        material: MaterialProperties,
        boundary_conditions: List[BoundaryCondition],
        plane_stress: bool = True,
        device: str = 'cpu',
    ):
        self.domain = domain
        self.material = material
        self.bcs = boundary_conditions
        self.device = torch.device(device)
        self.physics = LinearElasticity2D(material, plane_stress)

        # Buckling mode shape network
        self.network = PINN(
            input_dim=2, output_dim=2,
            hidden_layers=[64, 64, 64], activation='tanh'
        ).to(self.device)

        self.history = {'loss': []}
        self.lambda_cr = None
        self._prebuckling_stress = None  # Set externally from static solver

    def set_prebuckling_stress(self, static_solver):
        """
        Compute and store pre-buckling stress field from a trained StaticSolver2D.
        This field is used to build the geometric stiffness.
        """
        self._static_solver = static_solver

    def _geometric_stiffness_density(
        self,
        phi: torch.Tensor,
        phi_x: torch.Tensor,
        phi_y: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Geometric stiffness density: sigma_ij * ∂phi_k/∂x_i * ∂phi_k/∂x_j
        Uses pre-buckling stress at collocation points.
        """
        with torch.no_grad():
            u_pred = self._static_solver.network(x)
            u_x = torch.autograd.grad(
                u_pred[:, 0].sum(), x, create_graph=False, retain_graph=True
            )[0]
            u_y = torch.autograd.grad(
                u_pred[:, 1].sum(), x, create_graph=False, retain_graph=False
            )[0]
            sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(u_pred, u_x, u_y)

        # Geometric stiffness: sum_ij sigma_ij * ∂phi_k/∂i * ∂phi_k/∂j
        dphi_dx = phi_x  # (N, 2)
        dphi_dy = phi_y  # (N, 2)

        # k_G = sigma_xx * (dphi_dx . dphi_dx) + 2*sigma_xy*(dphi_dx.dphi_dy) + sigma_yy*(dphi_dy.dphi_dy)
        kG = (
            sigma_xx * torch.sum(dphi_dx * dphi_dx, dim=1, keepdim=True) +
            2 * sigma_xy * torch.sum(dphi_dx * dphi_dy, dim=1, keepdim=True) +
            sigma_yy * torch.sum(dphi_dy * dphi_dy, dim=1, keepdim=True)
        )
        return torch.mean(kG)

    def solve(
        self,
        epochs: int = 3000,
        n_interior: int = 1000,
        n_boundary: int = 300,
        lr: float = 1e-3,
        verbose: bool = True,
    ) -> float:
        """
        Find critical load multiplier lambda_cr.

        Returns lambda_cr such that P_cr = lambda_cr * P_ref.
        """
        if self._static_solver is None:
            raise RuntimeError("Call set_prebuckling_stress() first.")

        x_int = self.domain.sample_interior(n_interior).to(self.device).requires_grad_(True)
        x_bc = self.domain.sample_boundary(n_boundary).to(self.device)

        opt = Adam(self.network.parameters(), lr=lr)
        iterator = tqdm(range(epochs), desc="Buckling") if verbose else range(epochs)

        for _ in iterator:
            opt.zero_grad()

            x_int_grad = x_int.detach().requires_grad_(True)
            phi = self.network(x_int_grad)

            phi_x = torch.autograd.grad(
                phi[:, 0].sum(), x_int_grad, create_graph=True, retain_graph=True
            )[0]
            phi_y = torch.autograd.grad(
                phi[:, 1].sum(), x_int_grad, create_graph=True, retain_graph=True
            )[0]

            # Elastic strain energy (K term)
            sigma_xx, sigma_yy, sigma_xy = self.physics.compute_stress(phi, phi_x, phi_y)
            eps_xx = phi_x[:, 0:1]
            eps_yy = phi_y[:, 1:2]
            eps_xy = 0.5 * (phi_x[:, 1:2] + phi_y[:, 0:1])
            U = torch.mean(0.5 * (sigma_xx*eps_xx + sigma_yy*eps_yy + 2*sigma_xy*eps_xy))

            # Geometric stiffness (K_G term)
            kG = self._geometric_stiffness_density(phi, phi_x, phi_y, x_int.detach())

            # Rayleigh quotient for critical load: minimize U / (-kG)
            # For compressive pre-buckling, kG should be negative
            lambda_est = U / (torch.abs(kG) + 1e-12)

            # BC: zero displacement at supports
            bc_loss = torch.tensor(0.0, device=self.device)
            n_bc = 0
            for bc in self.bcs:
                if bc.bc_type != BCType.DIRICHLET:
                    continue
                mask = bc.location(x_bc)
                if not mask.any():
                    continue
                phi_bc = self.network(x_bc[mask])
                if bc.component is not None:
                    bc_loss = bc_loss + torch.mean(phi_bc[:, bc.component:bc.component+1]**2)
                else:
                    bc_loss = bc_loss + torch.mean(phi_bc**2)
                n_bc += 1
            bc_loss = bc_loss / max(n_bc, 1)

            # Normalize mode shape
            norm_loss = (torch.mean(phi**2) - 1.0)**2

            loss = lambda_est + 100.0 * bc_loss + 10.0 * norm_loss
            loss.backward()
            opt.step()

            self.history['loss'].append(lambda_est.item())

            if verbose and _ % 100 == 0:
                iterator.set_postfix({'lambda_cr': f"{lambda_est.item():.4f}"})

        # Final estimate
        with torch.no_grad():
            x_eval = self.domain.sample_interior(2000).to(self.device).requires_grad_(True)
            phi_eval = self.network(x_eval)
            phi_x_e = torch.autograd.grad(phi_eval[:, 0].sum(), x_eval, create_graph=False, retain_graph=True)[0]
            phi_y_e = torch.autograd.grad(phi_eval[:, 1].sum(), x_eval, create_graph=False, retain_graph=False)[0]
            s_xx, s_yy, s_xy = self.physics.compute_stress(phi_eval, phi_x_e, phi_y_e)
            eps_xx_e = phi_x_e[:, 0:1]
            eps_yy_e = phi_y_e[:, 1:2]
            eps_xy_e = 0.5 * (phi_x_e[:, 1:2] + phi_y_e[:, 0:1])
            U_f = torch.mean(0.5 * (s_xx*eps_xx_e + s_yy*eps_yy_e + 2*s_xy*eps_xy_e))
            kG_f = self._geometric_stiffness_density(phi_eval, phi_x_e, phi_y_e, x_eval.detach())
            self.lambda_cr = (U_f / (torch.abs(kG_f) + 1e-12)).item()

        return self.lambda_cr

    def predict_mode_shape(self, x: torch.Tensor) -> torch.Tensor:
        self.network.eval()
        with torch.no_grad():
            return self.network(x.to(self.device)).cpu()
