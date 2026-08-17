# PINN Structural Analysis Platform

Production-grade Physics-Informed Neural Networks for comprehensive structural analysis.
No labeled dataset required — physical equations provide supervision via automatic differentiation.

## Features

### Analysis Types

| Analysis | Status | Version | Module |
|---|---|---|---|
| Static Linear 2D | [DONE] | v0.1 | `StaticSolver2D` |
| Dynamic (space-time PINN) | [DONE] | v0.2 | `DynamicSolver2D` |
| Modal Analysis | [DONE] | v0.2 | `ModalAnalysis2D` |
| Von Mises Plasticity | [DONE] | v0.2 | `NonlinearSolver2D` |
| Geometric Nonlinearity | [DONE] | v0.2 | `NonlinearSolver2D` |
| Buckling (Euler, eigenvalue) | [DONE] | v0.3 | `BucklingAnalysis2D` |
| Fatigue (S-N + Miner + Rainflow) | [DONE] | v0.3 | `FatiguePINN` |
| Steady Thermal | [DONE] | v0.4 | `SteadyThermalSolver2D` |
| Thermo-Mechanical Coupling | [DONE] | v0.4 | `ThermoMechanicalSolver2D` |
| Seismic Response | [DONE] | v0.4 | `SeismicSolver2D` |
| Hybrid PINN-FEA | planned | v0.5 | — |

## Installation

```bash
pip install -e .
```

Requirements: Python 3.8+, PyTorch 2.0+, NumPy, Matplotlib.

## Quick Start

### Static linear analysis

```python
from src.physics import MaterialProperties
from src.geometry.domain import Rectangle, BoundaryCondition, BCType
from src.solvers.static import StaticSolver2D
import torch

material = MaterialProperties(E=210e9, nu=0.3, rho=7850)
domain = Rectangle(x_range=(0.0, 10.0), y_range=(0.0, 1.0))

def left(x): return torch.abs(x[:, 0]) < 1e-4

bcs = [BoundaryCondition(BCType.DIRICHLET, left, (0.0, 0.0))]
solver = StaticSolver2D(domain, material, bcs, body_force=(0.0, -9810.0))
solver.train(epochs=5000)
```

### Thermo-mechanical coupling (v0.4)

```python
from src.physics.thermal import ThermalProperties
from src.solvers.thermal import ThermoMechanicalSolver2D

thermal = ThermalProperties(k=50.0, cp=500.0, alpha=12e-6, T_ref=20.0)
solver = ThermoMechanicalSolver2D(domain, material, thermal, thermal_bcs, mech_bcs)
solver.train(thermal_epochs=3000, mech_epochs=3000)
result = solver.predict(x_grid)  # keys: 'temperature', 'displacement'
```

### Seismic analysis (v0.4)

```python
from src.solvers.seismic import SeismicSolver2D

def ground_acc(t): return torch.stack([0.3*9.81*torch.sin(6.28*t), torch.zeros_like(t)], dim=1)

solver = SeismicSolver2D(domain, material, bcs, t_end=10.0,
                         ground_acceleration=ground_acc, damping_ratio=0.05)
solver.train(epochs=3000)
```

## Architecture

```
src/
├── physics/
│   ├── elasticity.py       — LinearElasticity2D/3D, MaterialProperties
│   ├── dynamics.py         — DynamicElasticity2D (v0.2)
│   ├── plasticity.py       — VonMisesPlasticity2D, GeometricNonlinearity2D (v0.2)
│   ├── fatigue.py          — SNFatigue, FatiguePINN, rainflow_count (v0.3)
│   └── thermal.py          — SteadyHeatEquation, ThermoMechanical2D (v0.4)
├── networks/
│   └── pinn.py             — PINN, FourierPINN, MultiScalePINN
├── solvers/
│   ├── static.py           — StaticSolver2D (v0.1)
│   ├── dynamic.py          — DynamicSolver2D (v0.2)
│   ├── nonlinear.py        — NonlinearSolver2D (v0.2)
│   ├── eigenvalue.py       — ModalAnalysis2D, BucklingAnalysis2D (v0.3)
│   ├── thermal.py          — SteadyThermalSolver2D, ThermoMechanicalSolver2D (v0.4)
│   └── seismic.py          — SeismicSolver2D (v0.4)
├── geometry/
│   └── domain.py           — Rectangle, BoundaryCondition, BCType
└── utils/                  — visualization, checkpointing
```

## Examples

| Directory | Problem | Analysis Type |
|---|---|---|
| `examples/01_static_linear/` | Cantilever beam, plate with hole | Static linear |
| `examples/02_dynamic_response/` | Vibrating beam (modal) | Modal, dynamic |
| `examples/03_nonlinear_plasticity/` | Overloaded cantilever | Von Mises plasticity |
| `examples/04_buckling_column/` | Euler column | Buckling eigenvalue |
| `examples/05_fatigue_cycles/` | Cyclic beam loading | S-N + Palmgren-Miner |
| `examples/06_thermal_stress/` | Heated plate with gradient | Thermo-mechanical |
| `examples/07_seismic_response/` | Shear wall, synthetic earthquake | Seismic response |

## Tests

```bash
pytest tests/                    # 97 tests, all pass
pytest tests/test_physics.py     # linear elasticity
pytest tests/test_dynamics.py    # dynamic physics (v0.2)
pytest tests/test_plasticity.py  # plasticity + geometric NL (v0.2)
pytest tests/test_fatigue.py     # S-N, Miner, rainflow (v0.3)
pytest tests/test_thermal.py     # heat equation, thermo-mechanical (v0.4)
```

## Key Concepts

**Space-time PINN (dynamics/seismic):** network input is `(x, y, t)` → `(u_x, u_y)`.
Time derivatives `∂²u/∂t²` and `∂u/∂t` are computed via autograd, enabling PDE enforcement
for `ρü + c·u̇ + div(σ) = f(t)` without any time-stepping scheme.

**Rayleigh quotient (modal/buckling):** modes and critical loads are found by minimizing
`R = U/T` (strain/kinetic energy ratio) or `λ = U/|K_G|`. Each mode uses its own network;
orthogonality is enforced as a soft constraint.

**Plasticity:** the network outputs a third field `ε_p ≥ 0` (softplus) alongside displacements.
The yield function `f = σ_vm − (σ_y0 + H·ε_p) ≤ 0` enters as a penalty via `ReLU(f)²`.

**Sequential thermal coupling:** the thermal network is trained first, then frozen. The
mechanical network is trained using the fixed temperature field to compute thermal strains.

## References

- Raissi et al. (2019) — Physics-informed neural networks
- Haghighat et al. (2021) — PINNs for solid mechanics
- Samaniego et al. (2020) — Energy formulation for PINNs

## License

MIT
