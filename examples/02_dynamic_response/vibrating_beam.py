"""
Free vibration of a simply-supported beam (v0.2 modal analysis example).

Analytical solution (Euler-Bernoulli):
  omega_n = (n*pi/L)^2 * sqrt(EI / (rho*A))
  f_n = omega_n / (2*pi)

For steel beam: L=10m, h=0.5m, b=0.1m
  I = b*h^3/12, A = b*h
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
from src.solvers import ModalAnalysis2D


def analytical_natural_frequencies(E, rho, L, h, b, n_modes=3):
    """Euler-Bernoulli beam natural frequencies."""
    I = b * h**3 / 12
    A = b * h
    freqs = []
    for n in range(1, n_modes + 1):
        omega_n = (n * np.pi / L)**2 * np.sqrt(E * I / (rho * A))
        freqs.append(omega_n / (2 * np.pi))
    return freqs


def main():
    print("=" * 60)
    print("Modal Analysis - Simply-Supported Beam")
    print("v0.2 Dynamic Structural Analysis")
    print("=" * 60)

    # Material: steel
    E = 210e9
    nu = 0.3
    rho = 7850.0
    steel = MaterialProperties(E=E, nu=nu, rho=rho)

    # Geometry
    L = 10.0
    h = 0.5
    beam = Rectangle(x_range=(0.0, L), y_range=(0.0, h))

    # Boundary conditions: simply supported (zero vertical displacement at ends)
    def left_support(x):
        return torch.abs(x[:, 0]) < 1e-4

    def right_support(x):
        return torch.abs(x[:, 0] - L) < 1e-4

    bcs = [
        BoundaryCondition(BCType.DIRICHLET, left_support, (0.0, 0.0)),
        BoundaryCondition(BCType.DIRICHLET, right_support, (0.0, 0.0)),
    ]

    # Analytical solution
    b_width = 0.1
    analytical = analytical_natural_frequencies(E, rho, L, h, b_width, n_modes=3)
    print("\nAnalytical natural frequencies:")
    for i, f in enumerate(analytical):
        print(f"  Mode {i+1}: {f:.4f} Hz")

    # Modal analysis
    print("\nComputing PINN modal analysis...")
    modal = ModalAnalysis2D(
        domain=beam,
        material=steel,
        boundary_conditions=bcs,
        n_modes=3,
        plane_stress=True,
    )

    pinn_freqs = modal.solve_all(
        epochs=2000,
        n_interior=800,
        n_boundary=200,
        lr=1e-3,
    )

    print("\nResults comparison:")
    print(f"{'Mode':<6} {'Analytical (Hz)':<20} {'PINN (Hz)':<20} {'Error (%)':<12}")
    print("-" * 60)
    for i, (f_an, f_pinn) in enumerate(zip(analytical, pinn_freqs)):
        err = abs(f_pinn - f_an) / f_an * 100
        print(f"  {i+1:<4} {f_an:<20.4f} {f_pinn:<20.4f} {err:<12.2f}")

    # Visualize mode shapes
    x_grid = torch.tensor([[xi, h/2] for xi in np.linspace(0, L, 100)], dtype=torch.float32)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for i in range(3):
        phi = modal.predict_mode_shape(i, x_grid)
        u_y = phi[:, 1].numpy()
        # Normalize
        u_y = u_y / (np.max(np.abs(u_y)) + 1e-12)
        x_vals = np.linspace(0, L, 100)
        axes[i].plot(x_vals, u_y, 'b-', linewidth=2, label=f'PINN: {pinn_freqs[i]:.3f} Hz')
        axes[i].axhline(0, color='k', linewidth=0.5)
        axes[i].set_ylabel(f'Mode {i+1}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        axes[i].set_title(f'Mode {i+1}: f_analytical={analytical[i]:.3f} Hz, f_PINN={pinn_freqs[i]:.3f} Hz')

    axes[-1].set_xlabel('x (m)')
    plt.suptitle('Modal Analysis - Simply-Supported Beam', fontsize=14)
    plt.tight_layout()
    plt.savefig('vibrating_beam_modes.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Mode shape plot saved: vibrating_beam_modes.png")
    print("\nModal analysis complete!")


if __name__ == '__main__':
    main()
