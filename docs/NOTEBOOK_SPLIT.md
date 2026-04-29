# Notebook Split Guide

The original notebook is stored at `notebooks/original/dele_ca2_part_b_original.ipynb`.
It remains the source of truth for the submitted academic work.

`scripts/split_notebook.py` creates smaller notebooks under `notebooks/sections/`.
The split is cell-range based and preserves the original cells exactly.

## Section Map

| File | Source Cells | Purpose |
| --- | ---: | --- |
| `00_project_setup_and_eda.ipynb` | 0-39 | Setup, environment inspection, EDA, action discretisation |
| `01_standard_dqn.ipynb` | 40-105 | Standard DQN training, tuning, evaluation, and plots |
| `02_double_dqn.ipynb` | 106-171 | Double DQN training, tuning, evaluation, and plots |
| `03_dueling_dqn.ipynb` | 172-237 | Dueling DQN training, tuning, evaluation, and plots |
| `04_rainbow_dqn.ipynb` | 238-311 | Rainbow-style DQN training, tuning, evaluation, and plots |
| `05_final_comparison_and_references.ipynb` | 312-316 | Final comparison and references |

## Regeneration

```bash
python scripts/split_notebook.py
python scripts/validate_notebooks.py
```

Use `python scripts/split_notebook.py --check` in CI to confirm the generated
notebooks still match the original notebook.
