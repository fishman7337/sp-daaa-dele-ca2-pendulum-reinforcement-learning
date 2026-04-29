.PHONY: install install-rl test lint format security notebooks train-quick

install:
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev,security]"

install-rl:
	python -m pip install -e ".[dev,security,rl,notebooks]"

test:
	pytest --cov=pendulum_dqn --cov-report=term-missing --cov-fail-under=75

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

security:
	bandit -c pyproject.toml -q -r src scripts
	pip-audit --skip-editable

notebooks:
	python scripts/split_notebook.py --check
	python scripts/validate_notebooks.py

train-quick:
	python scripts/train.py --config configs/quick.yaml
