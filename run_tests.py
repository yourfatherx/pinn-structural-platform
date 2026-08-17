"""Test runner script."""

import sys
import pytest

def main():
    """Run test suite with default options."""
    args = [
        'tests/',
        '-v',
        '--tb=short',
        '--color=yes',
    ]

    # Add coverage if requested
    if '--cov' in sys.argv:
        args.extend(['--cov=src', '--cov-report=html', '--cov-report=term'])

    # Add marker filters
    if '--fast' in sys.argv:
        args.extend(['-m', 'not slow'])

    exit_code = pytest.main(args)
    sys.exit(exit_code)

if __name__ == '__main__':
    main()
