"""
Visualization utilities for structural analysis results.

Includes:
- Displacement plots
- Stress contours
- Deformed shape visualization
- Training history plots
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Optional, Tuple, Dict
from pathlib import Path


def plot_field_2d(
    x: np.ndarray,
    y: np.ndarray,
    field: np.ndarray,
    title: str = "Field",
    xlabel: str = "x",
    ylabel: str = "y",
    cmap: str = "viridis",
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    levels: int = 50
):
    """
    Plot a 2D scalar field as contour.

    Args:
        x, y: Coordinate arrays (can be 1D or 2D)
        field: Field values (2D)
        title: Plot title
        cmap: Colormap
        levels: Number of contour levels
    """
    fig, ax = plt.subplots(figsize=figsize)

    contour = ax.contourf(x, y, field, levels=levels, cmap=cmap)
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label(title)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_aspect('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def plot_displacement_2d(
    domain,
    network,
    device: str = 'cpu',
    resolution: int = 100,
    save_path: Optional[str] = None
):
    """
    Plot displacement magnitude and components.

    Args:
        domain: Domain2D object
        network: Trained PINN
        resolution: Grid resolution for visualization
    """
    bounds = domain.get_bounds()

    # Create grid
    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    # Flatten for prediction
    xy = np.stack([X.flatten(), Y.flatten()], axis=1)
    xy_tensor = torch.tensor(xy, dtype=torch.float32).to(device)

    # Predict
    network.eval()
    with torch.no_grad():
        u = network(xy_tensor).cpu().numpy()

    u_x = u[:, 0].reshape(X.shape)
    u_y = u[:, 1].reshape(X.shape)
    u_mag = np.sqrt(u_x**2 + u_y**2)

    # Mask points outside domain
    xy_check = torch.tensor(xy, dtype=torch.float32)
    inside = domain.is_inside(xy_check).numpy()
    u_x_masked = np.where(inside.reshape(X.shape), u_x, np.nan)
    u_y_masked = np.where(inside.reshape(X.shape), u_y, np.nan)
    u_mag_masked = np.where(inside.reshape(X.shape), u_mag, np.nan)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # u_x
    im1 = axes[0].contourf(X, Y, u_x_masked, levels=50, cmap='RdBu_r')
    fig.colorbar(im1, ax=axes[0])
    axes[0].set_title('Displacement u_x')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    axes[0].set_aspect('equal')

    # u_y
    im2 = axes[1].contourf(X, Y, u_y_masked, levels=50, cmap='RdBu_r')
    fig.colorbar(im2, ax=axes[1])
    axes[1].set_title('Displacement u_y')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    axes[1].set_aspect('equal')

    # Magnitude
    im3 = axes[2].contourf(X, Y, u_mag_masked, levels=50, cmap='viridis')
    fig.colorbar(im3, ax=axes[2])
    axes[2].set_title('Displacement Magnitude')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('y')
    axes[2].set_aspect('equal')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def plot_stress_2d(
    domain,
    solver,
    stress_component: str = 'von_mises',
    resolution: int = 100,
    save_path: Optional[str] = None
):
    """
    Plot stress field.

    Args:
        domain: Domain2D object
        solver: Trained StaticSolver2D
        stress_component: 'von_mises', 'xx', 'yy', or 'xy'
        resolution: Grid resolution
    """
    bounds = domain.get_bounds()

    # Create grid
    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    # Flatten for prediction
    xy = np.stack([X.flatten(), Y.flatten()], axis=1)
    xy_tensor = torch.tensor(xy, dtype=torch.float32)

    # Predict
    result = solver.predict(xy_tensor, compute_stress=True)

    if stress_component == 'von_mises':
        stress = result['von_mises'].numpy().reshape(X.shape)
        title = 'Von Mises Stress (Pa)'
        cmap = 'hot'
    else:
        stress = result['stress'][stress_component].numpy().reshape(X.shape)
        title = f'Stress σ_{stress_component} (Pa)'
        cmap = 'RdBu_r'

    # Mask outside domain
    xy_check = torch.tensor(xy, dtype=torch.float32)
    inside = domain.is_inside(xy_check).numpy()
    stress_masked = np.where(inside.reshape(X.shape), stress, np.nan)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.contourf(X, Y, stress_masked, levels=50, cmap=cmap)
    fig.colorbar(im, ax=ax, label=title)
    ax.set_title(title)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_aspect('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def plot_deformed_shape_2d(
    domain,
    network,
    scale: float = 1.0,
    resolution: int = 50,
    device: str = 'cpu',
    save_path: Optional[str] = None
):
    """
    Plot deformed shape overlaid on original geometry.

    Args:
        domain: Domain2D object
        network: Trained PINN
        scale: Displacement scaling factor for visualization
        resolution: Grid resolution
    """
    bounds = domain.get_bounds()

    # Create grid
    x = np.linspace(bounds[0][0], bounds[0][1], resolution)
    y = np.linspace(bounds[1][0], bounds[1][1], resolution)
    X, Y = np.meshgrid(x, y)

    xy = np.stack([X.flatten(), Y.flatten()], axis=1)
    xy_tensor = torch.tensor(xy, dtype=torch.float32).to(device)

    # Predict displacement
    network.eval()
    with torch.no_grad():
        u = network(xy_tensor).cpu().numpy()

    u_x = u[:, 0].reshape(X.shape)
    u_y = u[:, 1].reshape(X.shape)

    # Deformed coordinates
    X_def = X + scale * u_x
    Y_def = Y + scale * u_y

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Original shape (boundary)
    xy_boundary = domain.sample_boundary(200).numpy()
    ax.plot(xy_boundary[:, 0], xy_boundary[:, 1], 'b--', label='Original', linewidth=2)

    # Deformed boundary
    xy_boundary_tensor = torch.tensor(xy_boundary, dtype=torch.float32).to(device)
    with torch.no_grad():
        u_boundary = network(xy_boundary_tensor).cpu().numpy()
    xy_def_boundary = xy_boundary + scale * u_boundary
    ax.plot(xy_def_boundary[:, 0], xy_def_boundary[:, 1], 'r-', label=f'Deformed (scale={scale})', linewidth=2)

    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title('Deformed Shape')
    ax.legend()
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def plot_training_history(
    history: Dict,
    save_path: Optional[str] = None
):
    """
    Plot training loss history.

    Args:
        history: Dictionary with 'loss', 'loss_pde', 'loss_bc'
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Total loss
    axes[0].semilogy(history['loss'], label='Total Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Component losses
    axes[1].semilogy(history['loss_pde'], label='PDE Loss')
    axes[1].semilogy(history['loss_bc'], label='BC Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Components')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()

    plt.close()


def create_animation_frames(
    domain,
    network,
    output_dir: str,
    n_frames: int = 50,
    max_scale: float = 100.0,
    resolution: int = 100
):
    """
    Create frames for deformation animation.

    Args:
        domain: Domain2D object
        network: Trained PINN
        output_dir: Directory to save frames
        n_frames: Number of frames
        max_scale: Maximum displacement scale
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    scales = np.linspace(0, max_scale, n_frames)

    for i, scale in enumerate(scales):
        save_path = output_path / f"frame_{i:04d}.png"
        plot_deformed_shape_2d(
            domain, network,
            scale=scale,
            resolution=resolution,
            save_path=str(save_path)
        )

    print(f"Created {n_frames} frames in {output_dir}")
    print("Create animation with: ffmpeg -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p animation.mp4")
