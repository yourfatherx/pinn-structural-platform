"""
Euler column buckling (v0.3 buckling analysis example).

Analytical solution:
  P_cr = pi^2 * E * I / (K * L)^2  (Euler formula)

For pinned-pinned column: K = 1.0
For fixed-free (cantilever): K = 2.0
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.physics import MaterialProperties
from src.geometry.domain import Rectangle, BoundaryCondition, BCType
from src.solvers import StaticSolver2D, BucklingAnalysis2D


def euler_critical_load(E, I, L, K=1.0):
    """Euler critical load for column buckling."""
    return np.pi**2 * E * I / (K * L)**2


def main():
    print("=" * 60)
    print("Buckling Analysis - Euler Column")
    print("v0.3 Stability Analysis")
    print("=" * 60)

    # Material: steel
    E = 210e9
    nu = 0.3
    rho = 7850.0
    steel = MaterialProperties(E=E, nu=nu, rho=rho)

    # Geometry: slender column L=5m, h=0.1m (width), b=0.1m (depth)
    L = 5.0
    h = 0.1
    column = Rectangle(x_range=(0.0, L), y_range=(0.0, h))

    # Analytical critical load
    I = h**4 / 12  # square cross-section
    P_ref = 1000.0  # N/m reference load
    P_cr_analytical = euler_critical_load(E, I, L, K=1.0)  # pinned-pinned
    lambda_cr_analytical = P_cr_analytical / P_ref

    print(f"\nColumn geometry: L={L}m, h={h}m")
    print(f"I = {I:.4e} m^4")
    print(f"P_cr (analytical) = {P_cr_analytical:.4e} N")
    print(f"Reference load P_ref = {P_ref} N")
    print(f"Lambda_cr (analytical) = {lambda_cr_analytical:.4f}")

    # Step 1: Pre-buckling static analysis under reference compressive load
    print("\nStep 1: Computing pre-buckling stress field...")

    def left_bc(x):
        return torch.abs(x[:, 0]) < 1e-4

    def right_load(x):
        return torch.abs(x[:, 0] - L) < 1e-4

    bcs_static = [
        BoundaryCondition(BCType.DIRICHLET, left_bc, (0.0, 0.0)),
        # Compressive axial load at right end
        BoundaryCondition(BCType.NEUMANN, right_load, (-P_ref / h, 0.0)),
    ]

    static_solver = StaticSolver2D(
        domain=column,
        material=steel,
        boundary_conditions=bcs_static,
    )
    static_solver.train(epochs=2000, n_interior=800, n_boundary=200, verbose=True)

    # Step 2: Buckling analysis
    print("\nStep 2: Computing critical load multiplier...")

    def bottom_pinned(x):
        return torch.abs(x[:, 0]) < 1e-4

    def top_pinned(x):
        return torch.abs(x[:, 0] - L) < 1e-4

    bcs_buckling = [
        BoundaryCondition(BCType.DIRICHLET, bottom_pinned, (0.0, 0.0)),
        BoundaryCondition(BCType.DIRICHLET, top_pinned, (0.0, 0.0)),
    ]

    buckling = BucklingAnalysis2D(
        domain=column,
        material=steel,
        boundary_conditions=bcs_buckling,
    )
    buckling.set_prebuckling_stress(static_solver)

    lambda_cr_pinn = buckling.solve(epochs=2000, n_interior=800, n_boundary=200, verbose=True)

    P_cr_pinn = lambda_cr_pinn * P_ref
    error = abs(P_cr_pinn - P_cr_analytical) / P_cr_analytical * 100

    print("\nResults:")
    print(f"  P_cr (analytical) = {P_cr_analytical:.4e} N")
    print(f"  P_cr (PINN)       = {P_cr_pinn:.4e} N")
    print(f"  lambda_cr (analytical) = {lambda_cr_analytical:.4f}")
    print(f"  lambda_cr (PINN)       = {lambda_cr_pinn:.4f}")
    print(f"  Error = {error:.2f}%")

    # Visualize buckling mode shape
    x_grid = torch.tensor([[xi, h/2] for xi in np.linspace(0, L, 100)], dtype=torch.float32)
    phi = buckling.predict_mode_shape(x_grid)
    u_y = phi[:, 1].numpy()
    u_y = u_y / (np.max(np.abs(u_y)) + 1e-12)

    # Analytical mode shape: sin(pi*x/L)
    x_vals = np.linspace(0, L, 100)
    u_analytical = np.sin(np.pi * x_vals / L)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(x_vals, u_y, 'b-', linewidth=2, label=f'PINN (P_cr={P_cr_pinn:.2e} N)')
    ax1.plot(x_vals, u_analytical, 'r--', linewidth=2, label=f'Analytical (P_cr={P_cr_analytical:.2e} N)')
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('Normalized lateral displacement')
    ax1.set_title('Buckling Mode Shape')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(buckling.history['loss'], 'b-')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss (lambda estimate)')
    ax2.set_title('Buckling Convergence')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'Euler Column Buckling - lambda_cr = {lambda_cr_pinn:.3f} (analytical: {lambda_cr_analytical:.3f})')
    plt.tight_layout()
    plt.savefig('euler_column_buckling.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Buckling mode plot saved: euler_column_buckling.png")
    print("\nBuckling analysis complete!")


if __name__ == '__main__':
    main()
