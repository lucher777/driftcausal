# Contributing to driftcausal

Thank you for your interest in contributing to `driftcausal`.

## Development Setup

1. Clone the repository and create a Python 3.10+ virtual environment.
2. Install dependencies (`numpy`, `scipy`, `pytest`).
3. Run the test suite:
   ```bash
   PYTHONPATH=src pytest -v
   ```

## Standards

- All public functions, methods, and classes must include complete Google-style docstrings and type annotations.
- Numerical changes to Wilson spectral factorization must maintain `< 1e-10` parity against analytical MVAR(p) spectra (`verify_wilson_mvar_parity`).
- Pull requests must pass all unit tests and CI checks with zero warnings.
