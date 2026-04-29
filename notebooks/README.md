# Notebooks

The original CA2 notebook is retained unchanged in:

- `notebooks/original/dele_ca2_part_b_original.ipynb`

For easier review, the same notebook has been split into smaller notebooks under
`notebooks/sections/`:

- `00_project_setup_and_eda.ipynb`
- `01_standard_dqn.ipynb`
- `02_double_dqn.ipynb`
- `03_dueling_dqn.ipynb`
- `04_rainbow_dqn.ipynb`
- `05_final_comparison_and_references.ipynb`

Regenerate the split notebooks with:

```bash
python scripts/split_notebook.py
```

The split notebooks preserve the original cells exactly. The original notebook
remains the canonical submitted artifact.
