"""
Flask web application for PINN Structural Analysis Platform.

Provides interactive web interface for:
- Problem setup (geometry, materials, BCs)
- Training monitoring (live loss plots)
- Results visualization (displacement, stress)
- Analytical comparison
"""

from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime

from src.physics import MaterialProperties
from src.geometry import Rectangle, PlateWithHole, BoundaryCondition, BCType
from src.solvers import StaticSolver2D
from src.utils import plot_displacement_2d, plot_stress_2d

app = Flask(__name__)
CORS(app)

# Global solver storage (in production, use Redis or database)
active_solvers = {}


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/materials', methods=['GET'])
def get_materials():
    """Get predefined materials."""
    materials = {
        'steel': {'E': 210e9, 'nu': 0.3, 'rho': 7850, 'name': 'Steel'},
        'aluminum': {'E': 70e9, 'nu': 0.33, 'rho': 2700, 'name': 'Aluminum'},
        'concrete': {'E': 30e9, 'nu': 0.2, 'rho': 2400, 'name': 'Concrete'},
        'titanium': {'E': 110e9, 'nu': 0.34, 'rho': 4500, 'name': 'Titanium'},
    }
    return jsonify(materials)


@app.route('/api/problems', methods=['GET'])
def get_problems():
    """Get predefined problem templates."""
    problems = {
        'cantilever': {
            'name': 'Cantilever Beam',
            'description': 'Fixed-free beam with end load',
            'geometry': 'rectangle',
            'params': {'length': 10.0, 'height': 1.0},
            'load': -1000.0
        },
        'plate_hole': {
            'name': 'Plate with Hole',
            'description': 'Stress concentration analysis',
            'geometry': 'plate_with_hole',
            'params': {'width': 4.0, 'height': 4.0, 'hole_radius': 0.5},
            'load': 100e6
        },
        'simply_supported': {
            'name': 'Simply Supported Beam',
            'description': 'Beam supported at both ends',
            'geometry': 'rectangle',
            'params': {'length': 8.0, 'height': 0.5},
            'load': -5000.0
        }
    }
    return jsonify(problems)


@app.route('/api/solve', methods=['POST'])
def solve_problem():
    """
    Solve structural analysis problem.

    Expected JSON:
    {
        "problem_type": "cantilever",
        "material": "steel",
        "geometry": {...},
        "load": -1000.0,
        "training": {
            "epochs": 2000,
            "n_interior": 1000,
            "n_boundary": 400
        }
    }
    """
    try:
        data = request.json

        # Create material
        material_name = data['material']
        materials_db = {
            'steel': MaterialProperties(E=210e9, nu=0.3, rho=7850),
            'aluminum': MaterialProperties(E=70e9, nu=0.33, rho=2700),
            'concrete': MaterialProperties(E=30e9, nu=0.2, rho=2400),
            'titanium': MaterialProperties(E=110e9, nu=0.34, rho=4500),
        }
        material = materials_db.get(material_name, materials_db['steel'])

        # Create geometry
        geom_params = data['geometry']
        if data['problem_type'] == 'cantilever':
            domain = Rectangle(
                x_range=(0.0, geom_params['length']),
                y_range=(0.0, geom_params['height'])
            )

            # Boundary conditions
            boundary_conditions = [
                BoundaryCondition(
                    bc_type=BCType.DIRICHLET,
                    location=domain.left_edge(),
                    value=(0.0, 0.0),
                    label="fixed"
                ),
                BoundaryCondition(
                    bc_type=BCType.NEUMANN,
                    location=domain.right_edge(),
                    value=(0.0, data['load']),
                    label="load"
                ),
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

        elif data['problem_type'] == 'plate_hole':
            domain = PlateWithHole(
                plate_width=geom_params['width'],
                plate_height=geom_params['height'],
                hole_radius=geom_params['hole_radius'],
                hole_center=(geom_params['width']/2, geom_params['height']/2)
            )

            # Simplified BCs for plate with hole
            boundary_conditions = [
                BoundaryCondition(
                    bc_type=BCType.DIRICHLET,
                    location=domain.left_edge(),
                    value=0.0,
                    component=0,
                    label="fixed_x"
                ),
                BoundaryCondition(
                    bc_type=BCType.NEUMANN,
                    location=domain.left_edge(),
                    value=(0.0, data['load']),
                    label="load_left"
                ),
                BoundaryCondition(
                    bc_type=BCType.NEUMANN,
                    location=domain.right_edge(),
                    value=(0.0, data['load']),
                    label="load_right"
                ),
                BoundaryCondition(
                    bc_type=BCType.NEUMANN,
                    location=domain.hole_boundary(),
                    value=(0.0, 0.0),
                    label="free_hole"
                ),
            ]

        else:
            return jsonify({'error': 'Unknown problem type'}), 400

        # Create solver
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        solver = StaticSolver2D(
            domain=domain,
            material=material,
            boundary_conditions=boundary_conditions,
            device=device
        )

        # Train
        training_params = data.get('training', {})
        epochs = training_params.get('epochs', 2000)
        n_interior = training_params.get('n_interior', 1000)
        n_boundary = training_params.get('n_boundary', 400)

        solver.train(
            epochs=epochs,
            n_interior=n_interior,
            n_boundary=n_boundary,
            optimizer='adam',
            lr=1e-3,
            verbose=False
        )

        # Store solver
        solver_id = f"solver_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        active_solvers[solver_id] = {
            'solver': solver,
            'domain': domain,
            'material': material,
            'problem_type': data['problem_type']
        }

        # Return training history
        return jsonify({
            'solver_id': solver_id,
            'success': True,
            'history': {
                'loss': solver.history['loss'],
                'loss_pde': solver.history['loss_pde'],
                'loss_bc': solver.history['loss_bc']
            },
            'device': device,
            'epochs': epochs
        })

    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/visualize/<solver_id>/<plot_type>', methods=['GET'])
def visualize(solver_id, plot_type):
    """
    Generate visualization plots.

    plot_type: 'displacement', 'stress_vm', 'stress_xx', 'stress_yy'
    """
    try:
        if solver_id not in active_solvers:
            return jsonify({'error': 'Solver not found'}), 404

        solver_data = active_solvers[solver_id]
        solver = solver_data['solver']
        domain = solver_data['domain']

        # Generate plot
        fig, ax = plt.subplots(figsize=(10, 8))

        # Create grid for visualization
        bounds = domain.get_bounds()
        resolution = 100
        x = np.linspace(bounds[0][0], bounds[0][1], resolution)
        y = np.linspace(bounds[1][0], bounds[1][1], resolution)
        X, Y = np.meshgrid(x, y)

        xy = np.stack([X.flatten(), Y.flatten()], axis=1)
        xy_tensor = torch.tensor(xy, dtype=torch.float32)

        # Predict
        result = solver.predict(xy_tensor, compute_stress=True)

        # Mask outside domain
        inside = domain.is_inside(xy_tensor).numpy()

        if plot_type == 'displacement':
            u_mag = torch.sqrt(result['displacement'][:, 0]**2 +
                              result['displacement'][:, 1]**2).numpy()
            field = np.where(inside.reshape(X.shape),
                           u_mag.reshape(X.shape), np.nan)
            title = 'Displacement Magnitude (m)'
            cmap = 'viridis'

        elif plot_type == 'stress_vm':
            field = np.where(inside.reshape(X.shape),
                           result['von_mises'].numpy().reshape(X.shape), np.nan)
            title = 'Von Mises Stress (Pa)'
            cmap = 'hot'

        elif plot_type.startswith('stress_'):
            component = plot_type.split('_')[1]
            field = np.where(inside.reshape(X.shape),
                           result['stress'][component].numpy().reshape(X.shape), np.nan)
            title = f'Stress σ_{component} (Pa)'
            cmap = 'RdBu_r'

        else:
            return jsonify({'error': 'Unknown plot type'}), 400

        # Plot
        im = ax.contourf(X, Y, field, levels=50, cmap=cmap)
        plt.colorbar(im, ax=ax, label=title)
        ax.set_title(title)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_aspect('equal')

        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()

        return jsonify({
            'image': img_base64,
            'title': title
        })

    except Exception as e:
        import traceback
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/probe/<solver_id>', methods=['POST'])
def probe_point(solver_id):
    """
    Get displacement and stress at a specific point.

    Expected JSON: {"x": 5.0, "y": 0.5}
    """
    try:
        if solver_id not in active_solvers:
            return jsonify({'error': 'Solver not found'}), 404

        data = request.json
        x = torch.tensor([[data['x'], data['y']]], dtype=torch.float32)

        solver = active_solvers[solver_id]['solver']
        result = solver.predict(x, compute_stress=True)

        return jsonify({
            'displacement': {
                'x': float(result['displacement'][0, 0]),
                'y': float(result['displacement'][0, 1]),
                'magnitude': float(torch.sqrt(result['displacement'][0, 0]**2 +
                                             result['displacement'][0, 1]**2))
            },
            'stress': {
                'xx': float(result['stress']['xx'][0]),
                'yy': float(result['stress']['yy'][0]),
                'xy': float(result['stress']['xy'][0]),
                'von_mises': float(result['von_mises'][0])
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/solvers', methods=['GET'])
def list_solvers():
    """List active solvers."""
    solvers_info = {}
    for solver_id, data in active_solvers.items():
        solvers_info[solver_id] = {
            'problem_type': data['problem_type'],
            'material': data['material'].__class__.__name__,
            'final_loss': data['solver'].history['loss'][-1] if data['solver'].history['loss'] else None
        }
    return jsonify(solvers_info)


if __name__ == '__main__':
    print("=" * 70)
    print("PINN Structural Analysis Platform - Web Interface")
    print("=" * 70)
    print(f"Starting server...")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"\nOpen your browser to: http://localhost:5000")
    print("=" * 70)

    app.run(debug=True, host='0.0.0.0', port=5000)
