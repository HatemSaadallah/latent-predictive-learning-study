"""Helpers the notebooks call: project root, Markdown tables and scaled-down images."""

import io
from pathlib import Path

import pytest
from PIL import Image

from neuroscience_project.lpl.notebook import (
    find_project_root,
    markdown_table,
    png_for_notebook,
    records_table,
    verdict_table,
)
from neuroscience_project.lpl.swap_results import Verdict


def test_project_root_is_found_from_a_nested_folder(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    nested = tmp_path / "notebooks" / "deeper"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == tmp_path.resolve()


def test_a_folder_outside_any_project_is_refused(tmp_path: Path) -> None:
    root_of_drive = Path(tmp_path.anchor)
    if any((folder / "pyproject.toml").is_file() for folder in (tmp_path, *tmp_path.parents)):
        pytest.skip(f"a pyproject.toml lies between {tmp_path} and {root_of_drive}")
    with pytest.raises(FileNotFoundError):
        find_project_root(tmp_path)


def test_table_writes_nan_as_undefined_and_rounds_floats() -> None:
    table = markdown_table(["name", "value", "n"], [["a", float("nan"), 0], ["b", 1.23456, 4]])
    assert table.splitlines()[2] == "| a | undefined | 0 |"
    assert table.splitlines()[3] == "| b | 1.235 | 4 |"


def test_records_table_keeps_only_the_requested_columns() -> None:
    table = records_table([{"rule": "lpl", "mean": 1.0, "n": 4.0}], ["rule", "mean"], digits=1)
    assert table.splitlines() == ["| rule | mean |", "|---|---|", "| lpl | 1.0 |"]


def test_a_failed_criterion_is_marked_as_falsified() -> None:
    table = verdict_table([Verdict("W1", False, "S 1.1"), Verdict("W2", True, "S 1.2")])
    assert "| W1 | **FALSIFIED** | S 1.1 |" in table
    assert "| W2 | supported | S 1.2 |" in table


def test_a_wide_png_is_scaled_down_to_the_notebook_width(tmp_path: Path) -> None:
    path = tmp_path / "wide.png"
    Image.new("RGB", (2000, 500), "white").save(path)
    with Image.open(io.BytesIO(png_for_notebook(path, max_width=400))) as scaled:
        assert scaled.size == (400, 100)
