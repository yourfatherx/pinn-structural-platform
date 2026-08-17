#!/usr/bin/env python
"""
Quick start script for PINN Web Interface.

Checks dependencies and launches the Flask server.
"""

import sys
import subprocess
from pathlib import Path

def check_dependency(module_name, package_name=None):
    """Check if a Python module is installed."""
    if package_name is None:
        package_name = module_name

    try:
        __import__(module_name)
        return True
    except ImportError:
        print(f"[MISSING] {package_name}")
        return False

def main():
    print("=" * 70)
    print("PINN Structural Analysis Platform - Web Interface Launcher")
    print("=" * 70)

    # Check dependencies
    print("\nChecking dependencies...")

    all_ok = True
    dependencies = [
        ('torch', 'torch'),
        ('flask', 'flask'),
        ('flask_cors', 'flask-cors'),
        ('numpy', 'numpy'),
        ('matplotlib', 'matplotlib'),
    ]

    for module, package in dependencies:
        if check_dependency(module, package):
            print(f"  [OK] {package}")
        else:
            all_ok = False

    if not all_ok:
        print("\n[ERROR] Missing dependencies!")
        print("\nInstall with:")
        print("  pip install torch flask flask-cors numpy matplotlib")
        print("\nOr install the full package:")
        print("  cd ..")
        print("  pip install -e .")
        sys.exit(1)

    print("\n[OK] All dependencies found!")

    # Check source code is available
    src_path = Path(__file__).parent.parent / 'src'
    if not src_path.exists():
        print("\n[ERROR] Source code not found!")
        print(f"Expected location: {src_path}")
        sys.exit(1)

    print(f"[OK] Source code found at {src_path}")

    # Check if app.py exists
    app_path = Path(__file__).parent / 'app.py'
    if not app_path.exists():
        print(f"\n[ERROR] app.py not found at {app_path}")
        sys.exit(1)

    print(f"[OK] Flask app found")

    # Launch server
    print("\n" + "=" * 70)
    print("Starting PINN Web Interface...")
    print("=" * 70)
    print("\nOpen your browser to: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 70 + "\n")

    try:
        subprocess.run([sys.executable, str(app_path)])
    except KeyboardInterrupt:
        print("\n\n[INFO] Server stopped by user")
        print("=" * 70)

if __name__ == '__main__':
    main()
