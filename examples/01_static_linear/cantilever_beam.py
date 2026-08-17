"""
Example 1: Cantilever Beam - 2D Static Linear Analysis

Classic validation case with analytical solution.

Problem:
- Cantilever beam fixed at left end
- Point load or distributed load at free end
- Material: Steel (E=210 GPa, ν=0.3)
- Dimensions: 10m × 1m

Analytical solution available for validation.
"""

import sys
sys.path.append('../../')

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.physics import MaterialProperties
from src.geometry import Rectangle, BoundaryCondition, BCType
from src.solvers import StaticSolver2D
from src.utils import (
    plot_displacement_2d,
    plot_stress_2d,
    plot_deformed_shape_2d,
    plot_training_history
)


def cantilever_beam_analytical(x, y, L, h, P, E, nu):
    """
    Analytical solution for cantilever beam with end load.

    Based on Euler-Bernoulli beam theory.

    Args:
        x, y: Coordinates
        L: Length
        h: Height
        P: Load per unit width (N/m)
        E: Young's modulus
        nu: Poisson's ratio

    Returns:
        u_x, u_y: Displacement components
    """
    I = h**3 / 12  # Second moment of area per unit width

    # Displacement (simplified)
    u_x = -(P * y / (6 * E * I)) * (3 * (L - x)**2 + (2 + nu) * y**2 - 3 * h**2 / 4)
    u_y = (P / (6 * E * I)) * ((L - x)**3 + (3 * nu - 1) * (L - x) * y**2)

    return u_x, u_y


def main():
    print("=" * 60)
    print("Cantilever Beam - 2D Static Linear Analysis")
    print("=" * 60)

    # Problem setup
    L = 10.0  # Length (m)
    h = 1.0   # Height (m)
    P = -1000.0  # Load (N/m) - negative for downward

    # Material (Steel)
    material = MaterialProperties(
        E=210e9,  # Young's modulus (Pa)
        nu=0.3,   # Poisson's ratio
        rho=7850  # Density (kg/m³)
    )

    # Domain
    domain = Rectangle(x_range=(0.0, L), y_range=(0.0, h))

    # Boundary conditions
    boundary_conditions = [
        # Left edge: fixed (u_x = 0, u_y = 0)
        BoundaryCondition(
            bc_type=BCType.DIRICHLET,
            location=domain.left_edge(),
            value=(0.0, 0.0),
            label="fixed_left"
        ),
        # Right edge: traction (σ·n = P in y-direction)
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=domain.right_edge(),
            value=(0.0, P),
            label="load_right"
        ),
        # Top and bottom: traction-free (σ·n = 0)
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=domain.top_edge(),
            value=(0.0, 0.0),
            label="free_top"
        ),
        BoundaryCondition(
            bc_type=BCType.NEUMANN,
            location=domain.bottom_edge(),
            value=(0.0, 0.0),
            label="free_bottom"
        ),
    ]

    print(f"\nProblem parameters:")
    print(f"  Length: {L} m")
    print(f"  Height: {h} m")
    print(f"  Load: {P} N/m")
    print(f"  Young's modulus: {material.E/1e9:.0f} GPa")
    print(f"  Poisson's ratio: {material.nu}")

    # Create solver
    print("\nCreating PINN solver...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    solver = StaticSolver2D(
        domain=domain,
        material=material,
        boundary_conditions=boundary_conditions,
        network_config={
            'hidden_layers': [64, 64, 64, 64],
            'activation': 'tanh',
            'fourier_features': False
        },
        plane_stress=True,
        device=device
    )

    # Train
    print("\nTraining PINN...")
    solver.train(
        epochs=5000,
        n_interior=2000,
        n_boundary=800,
        optimizer='adam',
        lr=1e-3,
        verbose=True
    )

    print("\nTraining completed!")

    # Save model
    solver.save('cantilever_beam_model.pth')
    print("Model saved to: cantilever_beam_model.pth")

    # Visualize results
    print("\nGenerating visualizations...")

    # Training history
    plot_training_history(solver.history, save_path='cantilever_training_history.png')
    print("  [OK] Training history saved")

    # Displacement
    plot_displacement_2d(domain, solver.network, device=device, resolution=100,
                        save_path='cantilever_displacement.png')
    print("  [OK] Displacement plot saved")

    # Stress
    plot_stress_2d(domain, solver, stress_component='von_mises', resolution=100,
                  save_path='cantilever_stress_von_mises.png')
    print("  [OK] Von Mises stress plot saved")

    plot_stress_2d(domain, solver, stress_component='xx', resolution=100,
                  save_path='cantilever_stress_xx.png')
    print("  [OK] ?_xx stress plot saved")

    # Deformed shape
    plot_deformed_shape_2d(domain, solver.network, scale=100.0, resolution=50,
                          device=device, save_path='cantilever_deformed.png')
    print("  [OK] Deformed shape plot saved")

    # Validation against analytical solution
    print("\nValidating against analytical solution...")

    # Sample points along centerline (y = h/2)
    x_line = torch.linspace(0, L, 100).unsqueeze(1)
    y_line = torch.full_like(x_line, h/2)
    xy_line = torch.cat([x_line, y_line], dim=1)

    result = solver.predict(xy_line, compute_stress=False)
    u_pred = result['displacement'].numpy()

    # Analytical solution
    u_analytical = np.array([
        cantilever_beam_analytical(x.item(), h/2, L, h, P, material.E, material.nu)
        for x in x_line
    ])

    # Plot comparison
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].plot(x_line.numpy(), u_pred[:, 0], 'b-', label='PINN', linewidth=2)
    axes[0].plot(x_line.numpy(), u_analytical[:, 0], 'r--', label='Analytical', linewidth=2)
    axes[0].set_xlabel('x (m)')
    axes[0].set_ylabel('u_x (m)')
    axes[0].set_title('Longitudinal Displacement (y=h/2)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_line.numpy(), u_pred[:, 1], 'b-', label='PINN', linewidth=2)
    axes[1].plot(x_line.numpy(), u_analytical[:, 1], 'r--', label='Analytical', linewidth=2)
    axes[1].set_xlabel('x (m)')
    axes[1].set_ylabel('u_y (m)')
    axes[1].set_title('Transverse Displacement (y=h/2)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('cantilever_validation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  [OK] Validation plot saved")

    # Compute relative error
    error_x = np.abs(u_pred[:, 0] - u_analytical[:, 0])
    error_y = np.abs(u_pred[:, 1] - u_analytical[:, 1])
    rel_error_x = np.mean(error_x) / (np.abs(u_analytical[:, 0]).max() + 1e-10)
    rel_error_y = np.mean(error_y) / (np.abs(u_analytical[:, 1]).max() + 1e-10)

    print(f"\nRelative errors:")
    print(f"  u_x: {rel_error_x*100:.2f}%")
    print(f"  u_y: {rel_error_y*100:.2f}%")

    print("\n" + "=" * 60)
    print("Analysis complete! Check the generated PNG files.")
    print("=" * 60)


if __name__ == '__main__':
    main()
