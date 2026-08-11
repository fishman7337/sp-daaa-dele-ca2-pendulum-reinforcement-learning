# Reproducibility

## Environment

Use Python 3.10 or 3.11 for full TensorFlow training. Python 3.12 is supported
for core package tests, but TensorFlow availability can vary by platform.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip "setuptools>=83"
python -m pip install -e ".[dev,rl]"
```

If a deeply nested Windows checkout causes TensorFlow installation to fail with
a long-path error, enable Windows long-path support or place the virtual
environment at a short location such as `C:\venvs\pendulum-dqn`.

## Seeds

The config seed is applied to:

- Python `random`
- NumPy
- TensorFlow when installed
- environment reset
- action space sampling where supported

RL training can still be nondeterministic because of backend kernels and
environment implementation details.

## Config-First Runs

Use checked-in configs:

```powershell
python scripts/train.py --config configs/quick.yaml
python scripts/train.py --config configs/default.yaml
```

For experiments, copy a config and change values there instead of editing code.

## Recording Results

For each meaningful experiment, record:

- git commit hash
- config path and diff
- Python version
- dependency lock or environment export
- seed
- final-k mean reward
- notes on hardware and runtime
