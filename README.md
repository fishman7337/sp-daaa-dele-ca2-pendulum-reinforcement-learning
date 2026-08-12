# Pendulum DQN MLOps Lab

Production-minded reinforcement learning project for solving `Pendulum-v1` with
Deep Q-Network variants. The original Singapore Polytechnic coursework notebook
is preserved unchanged, and the repo now includes a reusable Python package, split
notebooks, tests, CI, security checks, and MLOps documentation.

## Evidence and interpretation

| Evidence-backed measure | Current repository evidence |
| --- | --- |
| Algorithm variants | **4 DQN variants** are implemented and documented for Pendulum-v1. |
| Action representation | Continuous torque is mapped into explicit discrete action bins for DQN compatibility. |
| Verification | **25 tests** pass with **84.91%** measured coverage on Python 3.11; the previously published matrix also passed on Python 3.10–3.12, and seven notebooks contain zero stored errors. |

The qualitative outcome is a testable reinforcement-learning comparison with environment wrappers, replay, agents, and notebook validation. Reward superiority, optimisation gains, and generalisation remain experiment claims until seeded result artifacts are pinned.

## Academic Context

This project was completed under Singapore Polytechnic, School of Computing,
Diploma in Applied AI and Analytics, module ST1504 Deep Learning, CA2 Part B.

- Students: Goh Kun Ming and Goh Jenson, DAAA Students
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
python -m pip install --upgrade pip "setuptools>=83"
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

On Windows, TensorFlow's bundled headers can exceed the legacy path limit when
the repository is nested deeply. Enable Windows long-path support or create the
training virtual environment at a short location such as
`C:\venvs\pendulum-dqn`, while continuing to run commands from this repository.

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

This project is licensed under the MIT License. See `LICENSE` for details.
