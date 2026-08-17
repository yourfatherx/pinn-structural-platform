"""
Example 2: Plate with Hole - Stress Concentration Analysis

Demonstrates stress concentration around a circular hole in a plate under tension.

Problem:
- Rectangular plate with circular hole at center
- Uniform tension at edges
- Material: Steel (E=210 GPa, ν=0.3)
- Dimensions: 4m × 4m plate, 0.5m hole radius

Classic problem with analytical solution (Kirsch solution).
"""

import sys
sys.path.append('../../')

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.physics import MaterialProperties
from src.geometry import PlateWithHole, BoundaryCondition, BCType
from src.solvers import StaticSolver2D
from src.utils import (
    plot_displacement_2d,
    plot_stress_2d,
    plot_training_history
)


def kirsch_solution(r, theta, a, sigma_inf):
    """
    Analytical solution for stress around circular hole (Kirsch, 1898).

    Args:
        r: Radial distance from hole center
        theta: Angle from horizontal
        a: Hole radius
        sigma_inf: Far-field stress

    Returns:
        sigma_r, sigma_theta, sigma_rtheta: Stress components in polar coordinates
    """
    # Radial stress
    sigma_r = (sigma_inf / 2) * (1 - a**2 / r**2) + \
              (sigma_inf / 2) * (1 - 4*a**2/r**2 + 3*a**4/r**4) * np.cos(2*theta)

    # Tangential stress
    sigma_theta = (sigma_inf / 2) * (1 + a**2 / r**2) - \
                  (sigma_inf / 2) * (1 + 3*a**4/r**4) * np.cos(2*theta)

    # Shear stress
    sigma_rtheta = -(sigma_inf / 2) * (1 + 2*a**2/r**2 - 3*a**4/r**4) * np.sin(2*theta)

    return sigma_r, sigma_theta, sigma_rtheta


def main():
    print("=" * 60)
    print("Plate with Hole - Stress Concentration Analysis")
    print("=" * 60)

    # Problem setup
    plate_width = 4.0
    plate_height = 4.0
    hole_radius = 0.5
    hole_center = (2.0, 2.0)
    sigma_applied = 100e6  # 100 MPa tension

    print(f"\nProblem parameters:")
    print(f"  Plate: {plate_width}m ? {plate_height}m")
    print(f"  Hole radius: {hole_radius}m")
    print(f"  Applied stress: {sigma_applied/1e6:.0f} MPa")
    print(f"  Expected max stress: {3*sigma_applied/1e6:.0f} MPa (at hole)")

    # Material (Steel)
    material = MaterialProperties(E=210e9, nu=0.3, rho=7850)

    # Domain
    domain = PlateWithHole(
        plate_width=plate_width,
        plate_height=plate_height,
        hole_radius=hole_radius,
        hole_center=hole_center
    )

    # Boundary conditions
    boundary_conditions = [
        # Left edge: fixed in x, tension in y
        BoundaryCondition(
            bc_type=BCType.DIRICHLET,
            location=lambda x: torch.abs(x[:, 0] - 0.0) < 1e-6,
            value=0.0,
            component=0,
            label="fixed_x_left"
        ),
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=lambda x: torch.abs(x[:, 0] - 0.0) < 1e-6,
            value=(0.0, sigma_applied),
            label="tension_left"
        ),
        # Right edge: tension
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=lambda x: torch.abs(x[:, 0] - plate_width) < 1e-6,
            value=(0.0, sigma_applied),
            label="tension_right"
        ),
        # Top edge: free to contract
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=lambda x: torch.abs(x[:, 1] - plate_height) < 1e-6,
            value=(0.0, 0.0),
            label="free_top"
        ),
        # Bottom: fixed point + free
        BoundaryCondition(
            bc_type=BCType.DIRICHLET,
            location=lambda x: (torch.abs(x[:, 0] - hole_center[0]) < 1e-6) &
                              (torch.abs(x[:, 1] - 0.0) < 1e-6),
            value=(0.0, 0.0),
            component=1,
            label="fixed_point"
        ),
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=lambda x: torch.abs(x[:, 1] - 0.0) < 1e-6,
            value=(0.0, 0.0),
            label="free_bottom"
        ),
        # Hole boundary: traction-free
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=domain.hole_boundary(tol=0.05),
            value=(0.0, 0.0),
            label="free_hole"
        ),
    ]

    # Create solver
    print("\nCreating PINN solver...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    solver = StaticSolver2D(
        domain=domain,
        material=material,
        boundary_conditions=boundary_conditions,
        network_config={
            'hidden_layers': [128, 128, 128, 128, 128],
            'activation': 'tanh',
            'fourier_features': True,
            'fourier_scale': 0.5
        },
        plane_stress=True,
        device=device
    )

    # Train
    print("\nTraining PINN (this may take longer due to complex geometry)...")
    solver.train(
        epochs=10000,
        n_interior=5000,
        n_boundary=2000,
        optimizer='adam',
        lr=1e-3,
        verbose=True
    )

    print("\nTraining completed!")

    # Save model
    solver.save('plate_with_hole_model.pth')
    print("Model saved")

    # Visualizations
    print("\nGenerating visualizations...")

    plot_training_history(solver.history, save_path='plate_hole_training.png')
    print("  [OK] Training history")

    plot_displacement_2d(domain, solver.network, device=device, resolution=150,
                        save_path='plate_hole_displacement.png')
    print("  [OK] Displacement field")

    plot_stress_2d(domain, solver, stress_component='von_mises', resolution=150,
                  save_path='plate_hole_stress_vm.png')
    print("  [OK] Von Mises stress")

    plot_stress_2d(domain, solver, stress_component='xx', resolution=150,
                  save_path='plate_hole_stress_xx.png')
    print("  [OK] ?_xx stress")

    # Validation: stress along hole boundary
    print("\nValidating stress concentration at hole...")

    theta = torch.linspace(0, 2*np.pi, 100)
    r_eval = hole_radius * 1.01  # Just outside hole
    x_eval = hole_center[0] + r_eval * torch.cos(theta)
    y_eval = hole_center[1] + r_eval * torch.sin(theta)
    xy_eval = torch.stack([x_eval, y_eval], dim=1)

    result = solver.predict(xy_eval, compute_stress=True)
    sigma_xx = result['stress']['xx'].numpy().flatten()
    sigma_yy = result['stress']['yy'].numpy().flatten()

    # Analytical (Kirsch solution)
    theta_np = theta.numpy()
    sigma_r_analytical, sigma_theta_analytical, _ = kirsch_solution(
        r_eval, theta_np, hole_radius, sigma_applied
    )

    # Convert polar to Cartesian for comparison
    # σ_θ at θ=π/2, 3π/2 corresponds to σ_yy
    # Maximum σ_θ = 3*σ_applied at θ=±π/2

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot tangential stress around hole
    ax.plot(theta_np * 180/np.pi, sigma_yy/1e6, 'b-',
            label='PINN σ_yy', linewidth=2)
    ax.plot(theta_np * 180/np.pi, sigma_theta_analytical/1e6, 'r--',
            label='Analytical σ_θ', linewidth=2)
    ax.axhline(3*sigma_applied/1e6, color='k', linestyle=':',
               label=f'Theoretical max = {3*sigma_applied/1e6:.0f} MPa')

    ax.set_xlabel('Angle (degrees)')
    ax.set_ylabel('Stress (MPa)')
    ax.set_title('Stress Around Hole Boundary')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('plate_hole_validation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] Validation plot")

    # Stress concentration factor
    max_stress = sigma_yy.max()
    stress_concentration = max_stress / sigma_applied

    print(f"\nStress concentration factor:")
    print(f"  Theoretical: 3.0")
    print(f"  PINN: {stress_concentration:.2f}")
    print(f"  Error: {abs(stress_concentration - 3.0)/3.0 * 100:.1f}%")

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
