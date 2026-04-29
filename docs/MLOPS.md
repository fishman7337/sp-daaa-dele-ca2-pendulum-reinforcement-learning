# MLOps Guide

## Experiment Lifecycle

1. Select or create a config in `configs/`.
2. Run a smoke test with `configs/quick.yaml`.
3. Run full training with `configs/default.yaml` or a variant-specific config.
4. Store generated checkpoints, histories, and plots under ignored artifact
   folders.
5. Promote only reviewed source code, configs, docs, and small reference files.

## Reproducibility Controls

- Use `seed` in the config for Python, NumPy, TensorFlow, and environment seeds.
- Keep hyperparameters in YAML.
- Record the git commit hash with experiment notes.
- Keep local secrets in `.env`, based on `.env.example`.

## Artifact Policy

Ignored by default:

- model checkpoints: `*.h5`, `*.keras`, `models/`
- videos: `*.mp4`, `*.gif`
- tuner outputs: `tuner_dir/`
- local experiment stores: `mlruns/`, `wandb/`, `artifacts/`, `logs/`
- generated data in `data/`

Commit only lightweight metadata, curated reports, or small deterministic files.

## CI Gates

The CI and security workflows run:

- Ruff linting and formatting checks
- Pytest with coverage
- notebook JSON validation
- Bandit static analysis
- pip-audit dependency vulnerability checks
- CodeQL static analysis
- Dependabot update checks

## Promotion Checklist

- Config is reviewed and committed.
- Unit tests pass.
- Notebook structure validates.
- Security checks are clean or documented.
- Model card and experiment notes are updated for meaningful changes.
