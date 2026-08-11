"""Split the original CA2 notebook into smaller, reviewable notebooks.

The split is intentionally cell-range based so the original notebook content is
preserved exactly in the generated section notebooks.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_SOURCE = Path("notebooks/original/dele_ca2_part_b_original.ipynb")
DEFAULT_OUTPUT = Path("notebooks/sections")

SECTIONS: tuple[tuple[str, int, int], ...] = (
    ("00_project_setup_and_eda", 0, 40),
    ("01_standard_dqn", 40, 106),
    ("02_double_dqn", 106, 172),
    ("03_dueling_dqn", 172, 238),
    ("04_rainbow_dqn", 238, 312),
    ("05_final_comparison_and_references", 312, 317),
)


def load_notebook(path: Path) -> dict[str, Any]:
    """Load a notebook JSON document.

    Args:
        path: Notebook path.

    Returns:
        Parsed notebook mapping.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def build_section_notebooks(source_notebook: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Split the source notebook into configured cell ranges.

    Args:
        source_notebook: Parsed source notebook.

    Returns:
        Section names mapped to standalone notebook documents.

    Raises:
        ValueError: If the source cell count differs from the recorded split plan.
    """
    cells = source_notebook.get("cells", [])
    expected_cells = SECTIONS[-1][2]
    if len(cells) != expected_cells:
        msg = f"Expected {expected_cells} cells in source notebook, found {len(cells)}."
        raise ValueError(msg)

    notebooks: dict[str, dict[str, Any]] = {}
    for name, start, end in SECTIONS:
        notebooks[name] = {
            "cells": copy.deepcopy(cells[start:end]),
            "metadata": copy.deepcopy(source_notebook.get("metadata", {})),
            "nbformat": source_notebook.get("nbformat", 4),
            "nbformat_minor": source_notebook.get("nbformat_minor", 5),
        }
    return notebooks


def write_section_notebooks(notebooks: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Write generated section notebooks to disk.

    Args:
        notebooks: Section names mapped to notebook documents.
        output_dir: Destination directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, notebook in notebooks.items():
        path = output_dir / f"{name}.ipynb"
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def check_section_notebooks(notebooks: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Verify generated section notebooks against expected source cells.

    Args:
        notebooks: Expected section notebooks.
        output_dir: Directory containing committed section notebooks.

    Raises:
        SystemExit: If a section is missing or its cells differ.
    """
    missing: list[Path] = []
    mismatched: list[Path] = []

    for name, expected in notebooks.items():
        path = output_dir / f"{name}.ipynb"
        if not path.exists():
            missing.append(path)
            continue
        actual = load_notebook(path)
        if actual.get("cells") != expected.get("cells"):
            mismatched.append(path)

    if missing or mismatched:
        details = []
        if missing:
            details.append("missing: " + ", ".join(str(path) for path in missing))
        if mismatched:
            details.append("mismatched cells: " + ", ".join(str(path) for path in mismatched))
        raise SystemExit("; ".join(details))


def parse_args() -> argparse.Namespace:
    """Parse notebook splitting and verification arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated notebooks match the source split without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    """Generate or verify the configured section notebooks."""
    args = parse_args()
    source_notebook = load_notebook(args.source)
    notebooks = build_section_notebooks(source_notebook)

    if args.check:
        check_section_notebooks(notebooks, args.output_dir)
    else:
        write_section_notebooks(notebooks, args.output_dir)


if __name__ == "__main__":
    main()
