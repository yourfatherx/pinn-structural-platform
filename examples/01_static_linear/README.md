# Cantilever Beam Example

Classic validation case for 2D static linear elasticity.

## Problem Description

- **Geometry**: 10m × 1m rectangular beam
- **Material**: Steel (E=210 GPa, ν=0.3)
- **Boundary Conditions**:
  - Left edge: Fixed (u_x = u_y = 0)
  - Right edge: Vertical load P = -1000 N/m
  - Top/bottom: Traction-free

## Running

```bash
cd examples/01_static_linear
python cantilever_beam.py
```

## Expected Output

- Training history plot
- Displacement field (u_x, u_y, magnitude)
- Stress field (Von Mises, σ_xx)
- Deformed shape visualization
- Validation against analytical solution

## Validation

The PINN solution is compared against the Euler-Bernoulli beam theory analytical solution along the centerline. Typical relative errors should be < 5%.

## Customization

Edit the script to modify:
- Beam dimensions (L, h)
- Load magnitude (P)
- Material properties
- Network architecture
- Training parameters
