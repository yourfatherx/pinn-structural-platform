"""
Project verification script.

Checks project structure and file completeness without requiring dependencies.
"""

import os
from pathlib import Path

def check_file_exists(path, description):
    """Check if file exists and report."""
    exists = Path(path).exists()
    status = "[OK]" if exists else "[MISSING]"
    print(f"  {status} {description}: {path}")
    return exists

def main():
    print("=" * 70)
    print("PINN Structural Platform - Project Verification")
    print("=" * 70)

    all_good = True

    # Core source files
    print("\n[Core Source Files]")
    core_files = [
        ("src/__init__.py", "Main package init"),
        ("src/networks/base.py", "Neural networks"),
        ("src/physics/elasticity.py", "Physics equations"),
        ("src/geometry/domain.py", "Geometry & domains"),
        ("src/solvers/static.py", "Static solver"),
        ("src/utils/visualization.py", "Visualization"),
    ]

    for path, desc in core_files:
        all_good &= check_file_exists(path, desc)

    # Examples
    print("\n[Examples]")
    example_files = [
        ("examples/01_static_linear/cantilever_beam.py", "Cantilever beam"),
        ("examples/01_static_linear/plate_with_hole.py", "Plate with hole"),
        ("examples/01_static_linear/README.md", "Example docs"),
    ]

    for path, desc in example_files:
        all_good &= check_file_exists(path, desc)

    # Tests
    print("\n[Tests]")
    test_files = [
        ("tests/test_networks.py", "Network tests"),
        ("tests/test_physics.py", "Physics tests"),
        ("tests/test_geometry.py", "Geometry tests"),
        ("tests/conftest.py", "Test configuration"),
        ("pytest.ini", "Pytest config"),
    ]

    for path, desc in test_files:
        all_good &= check_file_exists(path, desc)

    # Configs
    print("\n[Configuration Files]")
    config_files = [
        ("configs/examples/cantilever_beam.yaml", "Cantilever config"),
        ("configs/analysis_types/dynamic.yaml", "Dynamic analysis"),
        ("configs/analysis_types/buckling.yaml", "Buckling analysis"),
        ("configs/analysis_types/thermal_stress.yaml", "Thermal stress"),
    ]

    for path, desc in config_files:
        all_good &= check_file_exists(path, desc)

    # Documentation
    print("\n[Documentation]")
    doc_files = [
        ("README.md", "Main README"),
        ("QUICKSTART.md", "Quick start guide"),
        ("PROJECT_SUMMARY.md", "Project summary"),
        ("docs/DOCUMENTATION.md", "Full documentation"),
        ("CONTRIBUTING.md", "Contributing guide"),
        ("LICENSE", "MIT License"),
    ]

    for path, desc in doc_files:
        all_good &= check_file_exists(path, desc)

    # Project files
    print("\n[Project Files]")
    project_files = [
        ("setup.py", "Package setup"),
        ("requirements.txt", "Dependencies"),
        (".gitignore", "Git ignore"),
        ("run_tests.py", "Test runner"),
    ]

    for path, desc in project_files:
        all_good &= check_file_exists(path, desc)

    # Count files
    print("\n[Project Statistics]")
    py_files = list(Path('.').rglob('*.py'))
    src_files = [f for f in py_files if 'src/' in str(f)]
    test_files = [f for f in py_files if 'tests/' in str(f)]
    example_files = [f for f in py_files if 'examples/' in str(f)]

    print(f"  ? Total Python files: {len(py_files)}")
    print(f"  ? Source files: {len(src_files)}")
    print(f"  ? Test files: {len(test_files)}")
    print(f"  ? Example files: {len(example_files)}")

    yaml_files = list(Path('.').rglob('*.yaml'))
    print(f"  ? Config files: {len(yaml_files)}")

    md_files = list(Path('.').rglob('*.md'))
    print(f"  ? Documentation files: {len(md_files)}")

    # Final status
    print("\n" + "=" * 70)
    if all_good:
        print("[PASSED] Project structure verification: PASSED")
        print("\nNext Steps:")
        print("  1. Install dependencies: pip install -e .")
        print("  2. Run tests: pytest")
        print("  3. Try example: python examples/01_static_linear/cantilever_beam.py")
    else:
        print("[FAILED] Project structure verification: FAILED")
        print("Some files are missing. Check the output above.")
    print("=" * 70)

if __name__ == '__main__':
    main()
