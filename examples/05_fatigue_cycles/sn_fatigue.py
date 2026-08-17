"""
Fatigue life prediction using PINN stress field + S-N curve (v0.3).

Workflow:
1. Solve static problem under unit load -> Von Mises stress field
2. Define cyclic load history
3. Rainflow cycle counting
4. Palmgren-Miner damage accumulation
5. Plot damage field on beam geometry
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
from src.physics.fatigue import SNProperties, FatiguePINN, rainflow_count
from src.geometry.domain import Rectangle, BoundaryCondition, BCType
from src.solvers import StaticSolver2D


def main():
    print("=" * 60)
    print("Fatigue Life Prediction - S-N Curve + Palmgren-Miner")
    print("v0.3 Fatigue Analysis")
    print("=" * 60)

    # Steel material
    E = 210e9
    nu = 0.3
    rho = 7850.0
    steel = MaterialProperties(E=E, nu=nu, rho=rho)

    # S-N properties for steel (typical structural steel)
    sn_props = SNProperties(
        S_ult=500e6,       # 500 MPa ultimate strength
        S_endurance=200e6, # 200 MPa endurance limit
        b=-0.085,
        N_ref=1e6,
    )

    # Beam geometry: simple span beam under cyclic load
    L = 6.0
    h = 0.3
    beam = Rectangle(x_range=(0.0, L), y_range=(0.0, h))

    def left_fixed(x):
        return torch.abs(x[:, 0]) < 1e-4

    def right_load(x):
        return torch.abs(x[:, 0] - L) < 1e-4

    # Reference load: 1 N/m -> get unit stress field
    bcs = [
        BoundaryCondition(BCType.DIRICHLET, left_fixed, (0.0, 0.0)),
        BoundaryCondition(BCType.NEUMANN, right_load, (0.0, -1.0)),
    ]

    print("\nSolving static problem for unit stress field...")
    solver = StaticSolver2D(domain=beam, material=steel, boundary_conditions=bcs)
    solver.train(epochs=2000, n_interior=800, n_boundary=200, verbose=True)

    # Get stress field at grid of points
    nx, ny = 30, 10
    x_vals = np.linspace(0.01, L - 0.01, nx)
    y_vals = np.linspace(0.01, h - 0.01, ny)
    xx, yy = np.meshgrid(x_vals, y_vals)
    x_grid = torch.tensor(
        np.column_stack([xx.ravel(), yy.ravel()]),
        dtype=torch.float32
    )

    result = solver.predict(x_grid, compute_stress=True)
    sigma_vm_unit = result['von_mises'].detach().numpy().ravel()

    print(f"\nUnit load von Mises: max={sigma_vm_unit.max():.2e} Pa, min={sigma_vm_unit.min():.2e} Pa")

    # Define cyclic load history (varying amplitude)
    n_cycles = 500
    t = np.linspace(0, 100, n_cycles * 10)

    # Superposition of two frequency components
    load_amplitude = 1e7  # 10 MPa reference
    load_history = load_amplitude * (
        np.sin(2 * np.pi * 1.0 * t) +
        0.5 * np.sin(2 * np.pi * 2.5 * t) +
        0.3 * np.random.randn(len(t))  # small noise
    )

    print(f"\nLoad history: {len(t)} time steps, amplitude range [{load_history.min():.2e}, {load_history.max():.2e}] N")

    # Rainflow counting example at max stress point
    max_idx = np.argmax(sigma_vm_unit)
    stress_at_max = sigma_vm_unit[max_idx] * load_history
    cycles = rainflow_count(stress_at_max)
    print(f"Rainflow cycles at max stress point: {len(cycles)} cycles found")

    # Compute damage field
    fatigue = FatiguePINN(sn_props)
    print("\nComputing fatigue damage field...")
    damage = fatigue.compute_damage_field(sigma_vm_unit, load_history)

    print(f"Max damage: {damage.max():.4f}")
    print(f"Critical (D > 0.5) fraction: {(damage > 0.5).mean()*100:.1f}% of points")

    # Plot
    damage_grid = damage.reshape(ny, nx)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Stress field
    vm_grid = sigma_vm_unit.reshape(ny, nx)
    c1 = axes[0, 0].contourf(xx, yy, vm_grid / 1e6, levels=20, cmap='hot_r')
    plt.colorbar(c1, ax=axes[0, 0], label='Von Mises (MPa) / unit load')
    axes[0, 0].set_title('Von Mises Stress Field (unit load)')
    axes[0, 0].set_xlabel('x (m)'); axes[0, 0].set_ylabel('y (m)')
    axes[0, 0].set_aspect('equal')

    # Damage field
    c2 = axes[0, 1].contourf(xx, yy, damage_grid, levels=20, cmap='RdYlGn_r')
    plt.colorbar(c2, ax=axes[0, 1], label='Damage Index D')
    axes[0, 1].set_title('Fatigue Damage Field D (Palmgren-Miner)')
    axes[0, 1].set_xlabel('x (m)'); axes[0, 1].set_ylabel('y (m)')
    axes[0, 1].set_aspect('equal')

    # Critical damage regions
    c3 = axes[1, 0].contourf(xx, yy, damage_grid > 0.5, levels=2, cmap='RdYlGn_r')
    plt.colorbar(c3, ax=axes[1, 0], label='Critical (D > 0.5)')
    axes[1, 0].set_title('Critical Damage Zones (D > 0.5)')
    axes[1, 0].set_xlabel('x (m)'); axes[1, 0].set_ylabel('y (m)')
    axes[1, 0].set_aspect('equal')

    # Load history and S-N curve
    t_plot = t[:200]
    axes[1, 1].plot(t_plot, load_history[:200] / 1e6, 'b-', linewidth=1)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Load (MN/m)')
    axes[1, 1].set_title('Cyclic Load History (first 200 steps)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'Fatigue Analysis - Max Damage: {damage.max():.3f}', fontsize=13)
    plt.tight_layout()
    plt.savefig('fatigue_analysis.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Fatigue damage plot saved: fatigue_analysis.png")
    print("\nFatigue analysis complete!")


if __name__ == '__main__':
    main()
