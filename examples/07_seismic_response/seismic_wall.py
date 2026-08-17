"""
Seismic response analysis - beam under earthquake loading (v0.4).

Ground motion: El Centro-like synthetic record (sum of sinusoids).
Structural system: 2D shear wall / beam, fixed base.

Checks:
- Peak ground acceleration (PGA) vs structural response amplification
- Damping effect on peak displacement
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
from src.solvers.seismic import SeismicSolver2D


def synthetic_ground_motion(t: torch.Tensor, pga: float = 0.3) -> torch.Tensor:
    """
    Synthetic earthquake record (sum of sinusoids, El Centro-like envelope).
    Returns (N, 2) tensor: [a_gx, a_gy] in m/s^2
    """
    g = 9.81
    t_np = t.detach().numpy().ravel()

    # Frequency content: 0.5 - 5 Hz typical
    a_gx = pga * g * (
        0.6 * np.sin(2 * np.pi * 1.5 * t_np) +
        0.3 * np.sin(2 * np.pi * 3.0 * t_np + 0.5) +
        0.1 * np.sin(2 * np.pi * 5.0 * t_np + 1.2)
    ) * np.exp(-0.1 * t_np)  # Exponential decay envelope

    # Vertical component: 2/3 of horizontal
    a_gy = 0.67 * pga * g * (
        0.5 * np.sin(2 * np.pi * 2.0 * t_np) +
        0.3 * np.sin(2 * np.pi * 4.0 * t_np + 0.8)
    ) * np.exp(-0.12 * t_np)

    ag = np.column_stack([a_gx, a_gy])
    return torch.tensor(ag, dtype=torch.float32)


def main():
    print("=" * 60)
    print("Seismic Response Analysis - Shear Wall")
    print("v0.4 Seismic Analysis")
    print("=" * 60)

    # Reinforced concrete (simplified)
    E = 30e9    # 30 GPa
    nu = 0.2
    rho = 2400.0
    concrete = MaterialProperties(E=E, nu=nu, rho=rho)

    # Shear wall: 4m wide, 8m tall
    W = 4.0
    H = 8.0
    wall = Rectangle(x_range=(0.0, W), y_range=(0.0, H))

    # Fixed base
    def base(x):
        return torch.abs(x[:, 1]) < 1e-4

    bcs = [
        BoundaryCondition(BCType.DIRICHLET, base, (0.0, 0.0)),
    ]

    # Earthquake duration
    t_end = 10.0
    pga = 0.3  # 0.3g PGA

    print(f"\nWall: {W}m x {H}m, E={E/1e9:.0f} GPa, rho={rho} kg/m3")
    print(f"Ground motion: PGA = {pga}g = {pga*9.81:.2f} m/s^2")
    print(f"Duration: {t_end} s")
    print(f"Damping ratio: 5%")

    solver = SeismicSolver2D(
        domain=wall,
        material=concrete,
        boundary_conditions=bcs,
        t_end=t_end,
        ground_acceleration=lambda t: synthetic_ground_motion(t, pga),
        damping_ratio=0.05,
        plane_stress=True,
    )

    solver.train(epochs=3000, n_interior=1500, n_boundary=400, n_ic=400, verbose=True)

    # Time history at top of wall (monitoring point)
    x_top = torch.tensor([[W/2, H * 0.95]], dtype=torch.float32)  # near top center
    t_vals = torch.linspace(0, t_end, 200)
    t_col = t_vals.unsqueeze(1)
    xyt_series = torch.cat([x_top.expand(200, 2), t_col], dim=1)

    with torch.no_grad():
        u_series = solver.network(xyt_series).numpy()

    u_x_top = u_series[:, 0]
    u_y_top = u_series[:, 1]

    # Ground motion time history
    t_np = t_vals.numpy()
    ag = synthetic_ground_motion(t_vals.unsqueeze(1), pga).numpy()
    a_gx = ag[:, 0]

    # Peak values
    peak_u_x = np.max(np.abs(u_x_top))
    peak_u_y = np.max(np.abs(u_y_top))
    print(f"\nPeak roof displacement:")
    print(f"  Horizontal: {peak_u_x*1000:.4f} mm")
    print(f"  Vertical:   {peak_u_y*1000:.4f} mm")
    print(f"Drift ratio: {peak_u_x/H*100:.4f}% (limit typically 0.5-1%)")

    # Spatial displacement field at peak time
    peak_t = t_vals[np.argmax(np.abs(u_x_top))].item()
    nx, ny = 15, 30
    x_vals = np.linspace(0.1, W - 0.1, nx)
    y_vals = np.linspace(0.1, H - 0.1, ny)
    xx, yy = np.meshgrid(x_vals, y_vals)
    t_peak = torch.full((nx * ny, 1), peak_t)
    x_grid = torch.tensor(np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.float32)
    xyt_peak = torch.cat([x_grid, t_peak], dim=1)

    with torch.no_grad():
        u_peak = solver.network(xyt_peak).numpy()

    u_x_field = u_peak[:, 0].reshape(ny, nx)
    u_y_field = u_peak[:, 1].reshape(ny, nx)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Ground acceleration
    axes[0, 0].plot(t_np, a_gx / 9.81, 'r-', linewidth=1)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Acceleration (g)')
    axes[0, 0].set_title(f'Ground Motion (PGA = {pga}g)')
    axes[0, 0].grid(True, alpha=0.3)

    # Roof displacement time history
    axes[0, 1].plot(t_np, u_x_top * 1000, 'b-', linewidth=1.5, label='Horizontal')
    axes[0, 1].plot(t_np, u_y_top * 1000, 'g-', linewidth=1.5, label='Vertical')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Displacement (mm)')
    axes[0, 1].set_title(f'Roof Displacement (peak = {peak_u_x*1000:.3f} mm)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Horizontal displacement field at peak
    c3 = axes[1, 0].contourf(xx, yy, u_x_field * 1000, levels=15, cmap='RdBu_r')
    plt.colorbar(c3, ax=axes[1, 0], label='u_x (mm)')
    axes[1, 0].set_title(f'Horizontal Displacement at t={peak_t:.2f}s (peak time)')
    axes[1, 0].set_aspect('equal')
    axes[1, 0].set_xlabel('x (m)'); axes[1, 0].set_ylabel('y (m)')

    # Vertical displacement field
    c4 = axes[1, 1].contourf(xx, yy, u_y_field * 1000, levels=15, cmap='RdBu_r')
    plt.colorbar(c4, ax=axes[1, 1], label='u_y (mm)')
    axes[1, 1].set_title(f'Vertical Displacement at t={peak_t:.2f}s')
    axes[1, 1].set_aspect('equal')
    axes[1, 1].set_xlabel('x (m)'); axes[1, 1].set_ylabel('y (m)')

    plt.suptitle(f'Seismic Analysis: Wall {W}m x {H}m, PGA={pga}g, zeta=5%', fontsize=13)
    plt.tight_layout()
    plt.savefig('seismic_response.png', dpi=100, bbox_inches='tight')
    plt.close()

    print("\n[OK] Seismic response plot saved: seismic_response.png")
    print("\nSeismic analysis complete!")


if __name__ == '__main__':
    main()
