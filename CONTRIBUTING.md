# Contributing

Thank you for improving this project. The repo is structured as a small but
serious MLOps project, so contributions should keep experiments reproducible and
easy to review.

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install RL dependencies only when needed:

```powershell
python -m pip install -e ".[rl]"
```

## Checks Before Pushing

```powershell
ruff check .
ruff format --check .
pytest --cov=pendulum_dqn --cov-report=term-missing
python scripts/validate_notebooks.py notebooks
```

Security checks:

```powershell
bandit -q -r src scripts
pip-audit --skip-editable
```

## Contribution Rules

- Keep generated artifacts out of git unless they are intentionally small docs.
- Do not edit the original notebook in `notebooks/original/`.
- Update split notebooks with `scripts/split_notebook.py` when the source
  notebook intentionally changes.
- Add or update tests for package behaviour.
- Keep experiment settings in `configs/` instead of hard-coding them.
- Keep secrets in `.env` and document required keys in `.env.example`.

## Commit Style

Use concise imperative commits, for example:

```text
Add notebook validation workflow
```
