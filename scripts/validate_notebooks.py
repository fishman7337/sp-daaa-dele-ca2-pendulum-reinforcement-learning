"""Validate that split notebooks reconstruct the original notebook cells."""

from __future__ import annotations

import argparse
from pathlib import Path

from split_notebook import DEFAULT_OUTPUT, DEFAULT_SOURCE, SECTIONS, load_notebook


def collect_split_cells(output_dir: Path) -> list[dict]:
    """Collect cells from every configured section notebook in order.

    Args:
        output_dir: Directory containing section notebooks.

    Returns:
        Reconstructed notebook cells.
    """
    cells: list[dict] = []
    for name, _start, _end in SECTIONS:
        notebook = load_notebook(output_dir / f"{name}.ipynb")
        cells.extend(notebook.get("cells", []))
    return cells


def parse_args() -> argparse.Namespace:
    """Parse notebook reconstruction-validation arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional notebook paths retained for compatibility; reconstruction is always checked.",
    )
    return parser.parse_args()


def main() -> None:
    """Verify that split notebooks reconstruct the original cell sequence."""
    args = parse_args()
    source_cells = load_notebook(args.source).get("cells", [])
    split_cells = collect_split_cells(args.output_dir)

    if source_cells != split_cells:
        msg = (
            "Split notebooks do not reconstruct the original notebook. "
            f"source_cells={len(source_cells)} split_cells={len(split_cells)}"
        )
        raise SystemExit(msg)

    print(f"Notebook validation passed: {len(split_cells)} cells reconstructed.")


if __name__ == "__main__":
    main()
