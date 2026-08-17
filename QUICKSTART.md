# PINN Structural Platform - Quick Reference

## Installation

```bash
cd pinn-structural-platform
pip install -e .
```

## Run Examples

```bash
# Cantilever beam (2D static linear)
cd examples/01_static_linear
python cantilever_beam.py

# Plate with hole (stress concentration)
python plate_with_hole.py
```

## Run Tests

```bash
# All tests
pytest

# Fast tests only
pytest -m "not slow"

# With coverage
pytest --cov=src tests/
```

## Basic Usage

```python
from src.physics import MaterialProperties
from src.geometry import Rectangle, BoundaryCondition, BCType
from src.solvers import StaticSolver2D

# Material
steel = MaterialProperties(E=210e9, nu=0.3, rho=7850)

# Domain
beam = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 1.0))

# Boundary conditions
bcs = [
    BoundaryCondition(
        bc_type=BCType.DIRICHLET,
        location=beam.left_edge(),
        value=(0.0, 0.0),
        label="fixed"
    ),
    BoundaryCondition(
        bc_type=BCType.NEUMANN,
        location=beam.right_edge(),
        value=(0.0, -1000.0),
        label="load"
    ),
]

# Solve
solver = StaticSolver2D(domain=beam, material=steel, boundary_conditions=bcs)
solver.train(epochs=5000, n_interior=2000, n_boundary=800)

# Predict
import torch
result = solver.predict(torch.tensor([[5.0, 0.5]]), compute_stress=True)
```

## Project Structure

```
pinn-structural-platform/
├── src/
│   ├── physics/         # Governing equations
│   ├── networks/        # Neural architectures
│   ├── solvers/         # Training loops
│   ├── geometry/        # Domains & BCs
│   ├── materials/       # Constitutive models [TODO]
│   ├── validation/      # Analytical solutions [TODO]
│   └── utils/           # Visualization
├── examples/            # Runnable examples
├── tests/              # Unit & integration tests
├── configs/            # YAML configurations
├── docs/               # Documentation
└── benchmarks/         # Performance tests [TODO]
```

## Analysis Types

| Type | Status | Module |
|------|--------|--------|
| Static Linear | ✅ Implemented | `solvers.static` |
| Dynamic | 🚧 Planned v0.2 | - |
| Nonlinear | 🚧 Planned v0.2 | - |
| Buckling | 🚧 Planned v0.3 | - |
| Fatigue | 🚧 Planned v0.3 | - |
| Thermal Stress | 🚧 Planned v0.4 | - |
| Seismic | 🚧 Planned v0.4 | - |
| Hybrid PINN-FEA | 🚧 Planned v0.5 | - |

## Common Commands

```bash
# Format code
black src/ tests/

# Lint
flake8 src/ tests/

# Type check
mypy src/

# Run single test file
pytest tests/test_physics.py -v

# Generate coverage report
pytest --cov=src --cov-report=html tests/
```

## Key Classes

- **MaterialProperties**: E, nu, rho
- **Rectangle, LShapedDomain, PlateWithHole, Box**: Geometry
- **BoundaryCondition**: BC specification
- **PINN, DeepPINN**: Neural networks
- **LinearElasticity2D, LinearElasticity3D**: Physics
- **StaticSolver2D**: Training & prediction

## Visualization

```python
from src.utils import (
    plot_displacement_2d,
    plot_stress_2d,
    plot_deformed_shape_2d,
    plot_training_history
)

plot_displacement_2d(domain, network, device='cpu', resolution=100)
plot_stress_2d(domain, solver, stress_component='von_mises', resolution=100)
plot_deformed_shape_2d(domain, network, scale=100.0)
plot_training_history(solver.history)
```

## Help & Resources

- **Documentation**: `docs/DOCUMENTATION.md`
- **Contributing**: `CONTRIBUTING.md`
- **Examples**: `examples/*/README.md`
- **Issues**: GitHub issues

## Version

Current: v0.1.0 - Foundation (2D Static Linear Elasticity)
