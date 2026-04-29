from __future__ import annotations

from pathlib import Path

from scripts.split_notebook import SECTIONS, build_section_notebooks, load_notebook


def test_split_sections_cover_original_notebook_cells() -> None:
    source = load_notebook(Path("notebooks/original/dele_ca2_part_b_original.ipynb"))
    sections = build_section_notebooks(source)

    split_cells = []
    for name, _start, _end in SECTIONS:
        split_cells.extend(sections[name]["cells"])

    assert split_cells == source["cells"]
    assert len(split_cells) == 317
