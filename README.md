# Pendulum DQN MLOps Lab

Production-minded reinforcement learning project for solving `Pendulum-v1` with
Deep Q-Network variants. The original Singapore Polytechnic coursework notebook
is preserved unchanged, and the repo now includes a reusable Python package, split
notebooks, tests, CI, security checks, and MLOps documentation.

## Academic Context

This project was completed under Singapore Polytechnic, School of Computing,
Diploma in Applied AI and Analytics, module ST1504 Deep Learning, CA2 Part B.

- Student: Goh Kun Ming, DAAA Student
- Academic year: AY25/26, Year 2 Semester 1
- Lecturer: Gerald Chua Deng Xiang

## What Changed

- Preserved the original notebook at
  `notebooks/original/dele_ca2_part_b_original.ipynb`.
- Split the notebook into smaller section notebooks under `notebooks/sections/`.
- Added a package under `src/pendulum_dqn/` for environment handling, action
  discretisation, replay buffers, DQN agents, training, evaluation, and plotting.
- Added `pytest`, `ruff`, Bandit, pip-audit, CodeQL, Dependabot, pre-commit, and
  notebook validation workflows.
- Added documentation for MLOps, model governance, reproducibility, data usage,
  security, contributing, support, and academic attribution.
- Updated the project presentation from a raw notebook upload to
  **Pendulum DQN MLOps Lab**.

## Repository Layout

```text
.
|-- .github/              # CI, security, Dependabot, and templates
|-- configs/              # Training and experiment YAML configs
|-- data/                 # Ignored local data folders
|-- docs/                 # MLOps, architecture, model card, data card, guides
|-- models/               # Ignored local model outputs
|-- notebooks/
|   |-- original/         # Original submitted notebook, retained
|   `-- sections/         # Smaller notebooks generated from the original
|-- reports/figures/      # Ignored generated plots
|-- scripts/              # CLI entry points and notebook utilities
|-- src/pendulum_dqn/     # Reusable project package
`-- tests/                # Fast unit tests for core non-training logic
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,security]"
pytest
```

Install the RL and notebook dependencies only when you want to train, evaluate,
or open notebooks:

```powershell
python -m pip install -e ".[rl,notebooks]"
python scripts/train.py --config configs/quick.yaml --dry-run
python scripts/train.py --config configs/quick.yaml
```

The `quick.yaml` config is intentionally small for smoke tests. Use
`configs/default.yaml` for the coursework-scale setup.

## Notebook Workflow

The original notebook is intentionally retained as the source of truth. Split
notebooks are generated from the original with:

```powershell
python scripts/split_notebook.py
python scripts/validate_notebooks.py
```

The split notebooks preserve the original cells exactly. The validation script
reconstructs all 317 original cells from the split notebooks and compares them
to the retained notebook.

## Environment Note

The original notebook used legacy Gym `Pendulum-v0`. Modern Gym/Gymnasium uses
`Pendulum-v1`, so the package, configs, and CI default to `Pendulum-v1` while
keeping the original notebook content traceable.

## Quality Gates

Local checks:

```powershell
ruff check .
ruff format --check .
pytest --cov=pendulum_dqn --cov-report=term-missing
bandit -c pyproject.toml -r src scripts
pip-audit --skip-editable
python scripts/split_notebook.py --check
python scripts/validate_notebooks.py
```

GitHub Actions runs linting, unit tests, notebook validation, Bandit, pip-audit,
and CodeQL. See `.github/workflows/`.

## MLOps Notes

- Runtime settings live in `configs/`.
- Secrets and local paths belong in `.env`; use `.env.example` as the template.
- Generated checkpoints, videos, tuner outputs, logs, and experiment runs are
  ignored by Git.
- Model behaviour, limitations, and expected use are documented in
  `docs/MODEL_CARD.md`.
- Reproducibility and experiment tracking guidance is in
  `docs/REPRODUCIBILITY.md` and `docs/MLOPS.md`.

## License

No open-source license has been granted yet. See `LICENSE` for the current
rights statement.
