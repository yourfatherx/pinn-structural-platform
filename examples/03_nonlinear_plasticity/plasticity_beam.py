"""
Nonlinear plasticity analysis - beam under overload (v0.2 example).

Problem: Cantilever beam loaded beyond yield point.
Shows: plastic zone development, stress redistribution, limit load.

Analytical reference:
- Elastic limit: M_y = sigma_y0 * I / c  (first yield)
- Plastic moment: M_p = sigma_y0 * Z_p  (fully plastic)
- Shape factor: f = M_p / M_y = 1.5 (rectangular cross-section)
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
from src.physics.plasticity import VonMisesPlasticity2D, PlasticityProperties
from src.geometry.domain import Rectangle, BoundaryCondition, BCType
from src.solvers.nonlinear import NonlinearSolver2D


def analytical_elastic_limit(E, sigma_y0, nu, L, h):
    """
    Elastic limit moment and tip deflection for cantilever.
    M_y = sigma_y0 * I / c,  delta_y = M_y * L^2 / (2*E*I)
    """
    I = h**3 / 12.0    # per unit width
    c = h / 2.0
    M_y = sigma_y0 * I / c
    delta_y = M_y * L**2 / (2 * E * I)
    return M_y, delta_y


def main():
    print("=" * 60)
    print("Nonlinear Plasticity Analysis - Cantilever Beam")
    print("v0.2 Nonlinear Analysis")
    print("=" * 60)

    # Steel with plasticity
    E = 210e9
    nu = 0.3
    rho = 7850.0
    sigma_y0 = 250e6   # yield stress 250 MPa
    H = 2e9            # hardening modulus 2 GPa

    material = MaterialProperties(E=E, nu=nu, rho=rho)
    plasticity = PlasticityProperties(yield_stress=sigma_y0, hardening_modulus=H)

    # Beam: 2m long, 0.1m tall
    L = 2.0
    h = 0.1
    beam = Rectangle(x_range=(0.0, L), y_range=(0.0, h))

    # Fixed left end
    def left_end(x):
        return torch.abs(x[:, 0]) < 1e-4

    # Point load at right end (distributed as traction on right face)
    # Load = 1.5 * P_yield -> drives into plastic range
    M_y, delta_y = analytical_elastic_limit(E, sigma_y0, nu, L, h)
    P_elastic = M_y / L   # Force that produces first yield at root
    P_applied = 1.4 * P_elastic  # 40% overload

    print(f"\nBeam: L={L}m, h={h}m")
    print(f"Yield stress: {sigma_y0/1e6:.0f} MPa, H={H/1e9:.1f} GPa")
    print(f"Elastic limit load: P_y = {P_elastic/1e3:.2f} kN")
    print(f"Applied load: P = {P_applied/1e3:.2f} kN ({P_applied/P_elastic*100:.0f}% of P_y)")
    print(f"Elastic tip deflection at P_y: delta_y = {delta_y*1000:.3f} mm")

    # Traction on right face: P/h (distributed)
    q_applied = P_applied / h  # Pa

    def right_end(x):
        return torch.abs(x[:, 0] - L) < 1e-4

    bcs = [
        BoundaryCondition(BCType.DIRICHLET, left_end, (0.0, 0.0)),
        BoundaryCondition(BCType.NEUMANN, right_end, (0.0, -q_applied)),
    ]

    # Nonlinear solver with plasticity
    solver = NonlinearSolver2D(
        domain=beam,
        material=material,
        plasticity_props=plasticity,
        boundary_conditions=bcs,
        plane_stress=True,
    )

    solver.train(epochs=4000, n_interior=1200, n_boundary=300, verbose=True)

    # Evaluate field
    nx, ny = 40, 15
    x_vals = np.linspace(0.02, L - 0.02, nx)
    y_vals = np.linspace(0.005, h - 0.005, ny)
    xx, yy = np.meshgrid(x_vals, y_vals)
    x_grid = torch.tensor(
        np.column_stack([xx.ravel(), yy.ravel()]),
        dtype=torch.float32
    )

    result = solver.predict(x_grid)
    u_x = result['displacement'][:, 0].numpy().reshape(ny, nx)
    u_y = result['displacement'][:, 1].numpy().reshape(ny, nx)
    eps_p = result['plastic_strain'].numpy().reshape(ny, nx)
    sigma_vm = result['von_mises'].numpy().reshape(ny, nx)

    tip_mask = x_vals > (L - 0.1)
    tip_deflection = np.mean(np.abs(u_y[:, tip_mask]))

    print(f"\nResults:")
    print(f"  Tip deflection:  {tip_deflection*1000:.4f} mm")
    print(f"  Max plastic strain: {eps_p.max():.6f}")
    print(f"  Max von Mises:  {sigma_vm.max()/1e6:.2f} MPa")
    print(f"  Yielded elements: {(eps_p > 1e-6).sum()} / {eps_p.size}")

    if eps_p.max() > 1e-6:
        print("\n[OK] Plasticity detected - beam loaded into plastic range")
    else:
        print("\n[WARN] No plasticity detected - check load level or training")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    c1 = axes[0, 0].contourf(xx, yy, u_y * 1000, levels=20, cmap='RdBu_r')
    plt.colorbar(c1, ax=axes[0, 0], label='u_y (mm)')
    axes[0, 0].set_title(f'Vertical Displacement (tip={tip_deflection*1000:.3f} mm)')
    axes[0, 0].set_aspect('equal')
    axes[0, 0].set_xlabel('x (m)'); axes[0, 0].set_ylabel('y (m)')

    c2 = axes[0, 1].contourf(xx, yy, sigma_vm / 1e6, levels=20, cmap='plasma')
    plt.colorbar(c2, ax=axes[0, 1], label='sigma_vm (MPa)')
    axes[0, 1].contour(xx, yy, sigma_vm / 1e6, levels=[sigma_y0 / 1e6], colors='w',
                       linewidths=2, linestyles='--')
    axes[0, 1].set_title(f'Von Mises Stress (dashed = yield = {sigma_y0/1e6:.0f} MPa)')
    axes[0, 1].set_aspect('equal')
    axes[0, 1].set_xlabel('x (m)'); axes[0, 1].set_ylabel('y (m)')

    c3 = axes[1, 0].contourf(xx, yy, eps_p * 1000, levels=20, cmap='Reds')
    plt.colorbar(c3, ax=axes[1, 0], label='eps_p (x1000)')
    axes[1, 0].set_title(f'Plastic Strain (max={eps_p.max()*1000:.3f} x1000)')
    axes[1, 0].set_aspect('equal')
    axes[1, 0].set_xlabel('x (m)'); axes[1, 0].set_ylabel('y (m)')

    # Stress profile at beam root
    root_idx = 0
    axes[1, 1].plot(sigma_vm[:, root_idx] / 1e6, y_vals * 100, 'b-o', ms=4, label='Von Mises')
    axes[1, 1].axvline(sigma_y0 / 1e6, color='r', linestyle='--', label=f'Yield ({sigma_y0/1e6:.0f} MPa)')
    axes[1, 1].set_xlabel('Von Mises Stress (MPa)')
    axes[1, 1].set_ylabel('y position (cm)')
    axes[1, 1].set_title('Stress Profile at Beam Root')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'Plasticity Analysis: P={P_applied/1e3:.1f} kN ({P_applied/P_elastic*100:.0f}% of P_y)',
                 fontsize=13)
    plt.tight_layout()
    plt.savefig('plasticity_beam.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Plasticity analysis plot saved: plasticity_beam.png")
    print("\nPlasticity analysis complete!")


if __name__ == '__main__':
    main()
