# Project Status

## v0.4.0 — Multi-physics (2026-08-17)

**Status: COMPLETE**

All planned analysis types through v0.4 are implemented and tested.

---

## What is implemented

### v0.1 — Linear Static (complete)
- `StaticSolver2D`: 2D plane stress/strain PINN
- `LinearElasticity2D/3D`: constitutive model
- Cantilever beam example with Euler-Bernoulli validation
- 46 unit tests

### v0.2 — Dynamic & Nonlinear (complete)
- `DynamicSolver2D`: space-time PINN for `ρü + div(σ) = f(t)`
- `ModalAnalysis2D`: Rayleigh quotient minimization, multi-mode with orthogonality
- `NonlinearSolver2D`: Von Mises plasticity + geometric nonlinearity
- `VonMisesPlasticity2D`: yield criterion, linear isotropic hardening, consistency loss
- `GeometricNonlinearity2D`: Green-Lagrange strain, 2nd Piola-Kirchhoff stress
- `DynamicElasticity2D`: inertia term, modal mass contribution
- Examples: `vibrating_beam.py` (modal), `plasticity_beam.py` (overloaded cantilever)

### v0.3 — Stability & Fatigue (complete)
- `BucklingAnalysis2D`: Rayleigh quotient on elastic/geometric stiffness, P_cr prediction
- `SNFatigue`: Basquin S-N curve, `cycles_to_failure`, Palmgren-Miner damage
- `FatiguePINN`: damage field from unit-load stress field + load history
- `rainflow_count`: simplified ASTM E1049 turning-point algorithm
- Examples: `euler_column.py` (Euler buckling), `sn_fatigue.py` (cyclic beam)

### v0.4 — Multi-physics (complete)
- `SteadyHeatEquation`: `-div(k·grad(T)) = Q` residual
- `TransientHeatEquation`: `ρ·cp·∂T/∂t - k·∇²T = Q` residual
- `ThermoMechanical2D`: `σ = C:(ε − α(T−T_ref)I)`, inherits LinearElasticity2D
- `SteadyThermalSolver2D`: heat equation PINN
- `ThermoMechanicalSolver2D`: two-network sequential coupling (thermal frozen first)
- `SeismicSolver2D`: `ρü + c·u̇ + div(σ) = −ρ·a_g(t)`, Rayleigh damping
- Examples: `heated_plate.py` (thermal gradient), `seismic_wall.py` (synthetic earthquake)

---

## Test coverage

| Module | Tests | File |
|---|---|---|
| LinearElasticity2D/3D | 14 | `test_physics.py` |
| Networks (PINN variants) | 16 | `test_networks.py` |
| Geometry / domain | 16 | `test_geometry.py` |
| DynamicElasticity2D | 7 | `test_dynamics.py` |
| VonMisesPlasticity2D, GeometricNonlinearity2D | 14 | `test_plasticity.py` |
| SNFatigue, rainflow, FatiguePINN | 13 | `test_fatigue.py` |
| SteadyHeatEquation, TransientHeat, ThermoMechanical2D | 13 | `test_thermal.py` |
| **Total** | **97** | — |

All 97 tests pass.

---

## File tree (new files since v0.1)

```
src/physics/
    dynamics.py       DynamicElasticity2D
    plasticity.py     VonMisesPlasticity2D, GeometricNonlinearity2D, PlasticityProperties
    fatigue.py        SNFatigue, FatiguePINN, rainflow_count, SNProperties
    thermal.py        SteadyHeatEquation, TransientHeatEquation, ThermoMechanical2D, ThermalProperties

src/solvers/
    dynamic.py        DynamicSolver2D
    nonlinear.py      NonlinearSolver2D
    eigenvalue.py     ModalAnalysis2D, BucklingAnalysis2D
    thermal.py        SteadyThermalSolver2D, ThermoMechanicalSolver2D
    seismic.py        SeismicSolver2D

examples/
    02_dynamic_response/vibrating_beam.py
    03_nonlinear_plasticity/plasticity_beam.py
    04_buckling_column/euler_column.py
    05_fatigue_cycles/sn_fatigue.py
    06_thermal_stress/heated_plate.py
    07_seismic_response/seismic_wall.py

tests/
    test_dynamics.py
    test_plasticity.py
    test_fatigue.py
    test_thermal.py
```

---

## Next: v0.5 — Hybrid PINN-FEA

Planned: combine PINN physics enforcement with FEA mesh data for improved accuracy
in complex geometries and high-stress regions.
