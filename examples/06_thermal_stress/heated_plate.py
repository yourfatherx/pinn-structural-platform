"""
Thermal stress analysis - heated plate (v0.4 example).

Problem: Square plate with temperature gradient, fixed on one side.
Analytical check: thermal stress in x-direction for 1D case:
  sigma_xx = -E * alpha * delta_T / (1 - nu)  (plane strain, fully constrained)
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
from src.physics.thermal import ThermalProperties
from src.geometry.domain import Rectangle, BoundaryCondition, BCType
from src.solvers.thermal import ThermoMechanicalSolver2D


def analytical_thermal_stress(E, nu, alpha, delta_T):
    """1D constrained thermal stress (plane strain)."""
    return -E * alpha * delta_T / (1 - nu)


def main():
    print("=" * 60)
    print("Thermal Stress Analysis - Heated Plate")
    print("v0.4 Multi-Physics Analysis")
    print("=" * 60)

    # Steel
    E = 210e9
    nu = 0.3
    rho = 7850.0
    steel = MaterialProperties(E=E, nu=nu, rho=rho)

    thermal_props = ThermalProperties(
        k=50.0,       # W/m/K (steel)
        cp=500.0,     # J/kg/K
        alpha=12e-6,  # 1/K thermal expansion
        T_ref=20.0,   # reference temperature
    )

    # 2m x 2m plate
    plate = Rectangle(x_range=(0.0, 2.0), y_range=(0.0, 2.0))

    # Thermal BCs: T=20 on left, T=120 on right -> delta_T=100 K gradient
    T_left = 20.0
    T_right = 120.0

    def left_edge(x):
        return torch.abs(x[:, 0]) < 1e-4

    def right_edge(x):
        return torch.abs(x[:, 0] - 2.0) < 1e-4

    def bottom_edge(x):
        return torch.abs(x[:, 1]) < 1e-4

    # Insulated top and bottom (Neumann: q=0, which is natural BC -- no need to enforce)
    thermal_bcs = [
        BoundaryCondition(BCType.DIRICHLET, left_edge, T_left),
        BoundaryCondition(BCType.DIRICHLET, right_edge, T_right),
    ]

    # Mechanical BCs: fixed left edge (u=0), free elsewhere
    mechanical_bcs = [
        BoundaryCondition(BCType.DIRICHLET, left_edge, (0.0, 0.0)),
    ]

    # Analytical thermal stress for constrained case
    delta_T = T_right - T_left
    sigma_analytical = analytical_thermal_stress(E, nu, thermal_props.alpha, delta_T)
    print(f"\nDelta T = {delta_T} K")
    print(f"Analytical thermal stress (fully constrained) = {sigma_analytical/1e6:.2f} MPa")
    print(f"(Note: free plate will have lower stress due to partial constraint)")

    # Coupled solver
    solver = ThermoMechanicalSolver2D(
        domain=plate,
        material=steel,
        thermal_props=thermal_props,
        thermal_bcs=thermal_bcs,
        mechanical_bcs=mechanical_bcs,
        heat_source=0.0,
        plane_stress=False,  # plane strain for thick plate
    )

    solver.train(thermal_epochs=3000, mech_epochs=3000, n_interior=1500, n_boundary=400, verbose=True)

    # Evaluate
    nx, ny = 30, 30
    x_vals = np.linspace(0.05, 1.95, nx)
    y_vals = np.linspace(0.05, 1.95, ny)
    xx, yy = np.meshgrid(x_vals, y_vals)
    x_grid = torch.tensor(
        np.column_stack([xx.ravel(), yy.ravel()]),
        dtype=torch.float32
    )

    result = solver.predict(x_grid)
    T_field = result['temperature'].numpy().reshape(ny, nx)
    u_field = result['displacement']
    u_x = u_field[:, 0].numpy().reshape(ny, nx)
    u_y = u_field[:, 1].numpy().reshape(ny, nx)
    u_mag = np.sqrt(u_x**2 + u_y**2)

    print(f"\nTemperature range: [{T_field.min():.1f}, {T_field.max():.1f}] deg C")
    print(f"Max displacement: {u_mag.max()*1000:.4f} mm")
    print(f"Thermal expansion estimate: alpha*delta_T*L = {thermal_props.alpha*delta_T*2.0*1000:.4f} mm")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    c1 = axes[0, 0].contourf(xx, yy, T_field, levels=20, cmap='hot')
    plt.colorbar(c1, ax=axes[0, 0], label='Temperature (deg C)')
    axes[0, 0].set_title('Temperature Field T(x,y)')
    axes[0, 0].set_aspect('equal')
    axes[0, 0].set_xlabel('x (m)'); axes[0, 0].set_ylabel('y (m)')

    c2 = axes[0, 1].contourf(xx, yy, u_x * 1000, levels=20, cmap='RdBu_r')
    plt.colorbar(c2, ax=axes[0, 1], label='u_x (mm)')
    axes[0, 1].set_title('Thermal Expansion u_x (mm)')
    axes[0, 1].set_aspect('equal')
    axes[0, 1].set_xlabel('x (m)'); axes[0, 1].set_ylabel('y (m)')

    c3 = axes[1, 0].contourf(xx, yy, u_y * 1000, levels=20, cmap='RdBu_r')
    plt.colorbar(c3, ax=axes[1, 0], label='u_y (mm)')
    axes[1, 0].set_title('Thermal Displacement u_y (mm)')
    axes[1, 0].set_aspect('equal')
    axes[1, 0].set_xlabel('x (m)'); axes[1, 0].set_ylabel('y (m)')

    c4 = axes[1, 1].contourf(xx, yy, u_mag * 1000, levels=20, cmap='viridis')
    plt.colorbar(c4, ax=axes[1, 1], label='|u| (mm)')
    axes[1, 1].set_title(f'Total Displacement (max={u_mag.max()*1000:.4f} mm)')
    axes[1, 1].set_aspect('equal')
    axes[1, 1].set_xlabel('x (m)'); axes[1, 1].set_ylabel('y (m)')

    plt.suptitle(f'Thermo-Mechanical Analysis: delta_T = {delta_T} K', fontsize=13)
    plt.tight_layout()
    plt.savefig('thermal_stress_plate.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Thermal stress plot saved: thermal_stress_plate.png")
    print("\nThermal stress analysis complete!")


if __name__ == '__main__':
    main()
