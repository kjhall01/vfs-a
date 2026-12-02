# Contributing

## Run the tests

Use Python 3.12. From the repository root, install the test environment and the PyAM2.1 revision used by the coupled tests.

```bash
python -m pip install -e '.[test,plotting]' gsw==3.6.23
python -m pip install --no-deps -r workflows/pyam21/requirements.txt
python -m pytest tests topography/test_editor.py --fixture-mode=portable -q
```

CI builds the wheel, installs it in a clean environment and runs the tests outside the checkout. It also exercises the compiled coupled step and restart with Inductor. See the [workflow](.github/workflows/ci.yml) for the exact environment and commands.

## Numerical changes

Preserve documented [state conventions](docs/STATE_OWNERSHIP.md). Compare states, stage ledgers, work and gradients where relevant. Keep regression fixtures and tolerances stable when refactoring. The [portable regression policy](docs/PORTABLE_REGRESSION.md) describes the comparisons.

Use Git for code history. Put diagnostics, benchmark outputs, timings and experiment reports in your run directory or attach them to the PR. Track the model, user guides, regression inputs and maintained workflows.
