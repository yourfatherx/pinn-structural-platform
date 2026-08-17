# Contributing to PINN Structural Platform

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone <your-fork-url>`
3. Create a branch: `git checkout -b feature/your-feature-name`
4. Install dev dependencies: `pip install -e .[dev]`

## Development Workflow

### Code Style

We follow PEP 8 with some modifications:

- Line length: 100 characters (not 79)
- Use type hints for function signatures
- Docstrings: Google style

**Format code before committing:**

```bash
black src/ tests/ examples/
flake8 src/ tests/
mypy src/
```

### Testing

All new code must include tests:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_physics.py -v

# Run with coverage
pytest --cov=src tests/

# Check coverage report
coverage report
coverage html  # Open htmlcov/index.html
```

**Test guidelines:**
- Unit tests for each module
- Integration tests for complete workflows
- Mark slow tests: `@pytest.mark.slow`
- Mark GPU tests: `@pytest.mark.gpu`

### Documentation

- Add docstrings to all public functions/classes
- Update `docs/DOCUMENTATION.md` for new features
- Add example if introducing new analysis type
- Include references to papers/books

**Docstring example:**

```python
def compute_stress(
    self,
    u: torch.Tensor,
    u_x: torch.Tensor,
    u_y: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute stress components from displacement gradients.

    Args:
        u: Displacement [u_x, u_y] (batch, 2)
        u_x: ∂u/∂x (batch, 2)
        u_y: ∂u/∂y (batch, 2)

    Returns:
        Tuple of (σ_xx, σ_yy, σ_xy), each (batch, 1)

    Example:
        >>> u = torch.tensor([[0.001, 0.0]])
        >>> u_x = torch.tensor([[0.001, 0.0]])
        >>> u_y = torch.tensor([[0.0, 0.0]])
        >>> sigma_xx, sigma_yy, sigma_xy = physics.compute_stress(u, u_x, u_y)
    """
```

## Adding New Features

### New Analysis Type

**Steps:**

1. **Physics module** (`src/physics/<name>.py`):
   ```python
   class NewPhysics:
       """Governing equations for new analysis type."""
       
       def __init__(self, material, ...):
           pass
       
       def compute_residual(self, ...):
           """PDE residual."""
           pass
   ```

2. **Solver** (`src/solvers/<name>.py`):
   ```python
   class NewSolver:
       """Training loop for new analysis."""
       
       def train(self, ...):
           pass
       
       def predict(self, ...):
           pass
   ```

3. **Example** (`examples/<number>_<name>/<example>.py`):
   - Complete working example
   - Validation against analytical/FEA
   - Visualization

4. **Tests** (`tests/test_<name>.py`):
   - Unit tests for physics
   - Integration test for solver
   - Known solutions validation

5. **Config** (`configs/analysis_types/<name>.yaml`):
   - Default parameters
   - Documentation

6. **Documentation**:
   - Update `README.md`
   - Update `docs/DOCUMENTATION.md`
   - Add theory/equations

### New Material Model

1. Create class in `src/materials/<name>.py`
2. Implement constitutive law
3. Add tests with known stress-strain curves
4. Update documentation

### New Domain Type

1. Extend `Domain2D` or `Domain3D` in `src/geometry/domain.py`
2. Implement:
   - `is_inside()`
   - `sample_interior()`
   - `sample_boundary()`
3. Add tests for sampling coverage
4. Add example using the domain

## Code Review Process

1. All changes require pull request
2. CI must pass (tests, linting, coverage)
3. At least one approval required
4. Squash and merge

## Commit Messages

Follow conventional commits:

```
type(scope): brief description

Longer description if needed.

Fixes #123
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Formatting, no code change
- `refactor`: Code restructuring
- `test`: Adding tests
- `perf`: Performance improvement
- `chore`: Build, CI, dependencies

**Examples:**
```
feat(physics): add nonlinear elasticity module

Implements Neo-Hookean and Mooney-Rivlin models for large deformation
analysis. Includes validation against analytical solutions.

Closes #45

test(geometry): add tests for L-shaped domain

refactor(solvers): extract adaptive sampling to separate module

docs(readme): update installation instructions for Windows
```

## Issue Guidelines

### Bug Reports

Include:
- Minimal reproducible example
- Expected vs actual behavior
- System info (OS, Python version, PyTorch version)
- Error traceback

### Feature Requests

Include:
- Use case / motivation
- Proposed API
- Related work / references
- Willing to contribute?

## Questions?

- Open a discussion on GitHub
- Check existing issues
- Read documentation

Thank you for contributing! 🎉
