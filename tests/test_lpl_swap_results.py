import json
from pathlib import Path

import pytest

from neuroscience_project.lpl.swap_config import CurveName, Rule
from neuroscience_project.lpl.swap_figures import draw_figure, figure_title
from neuroscience_project.lpl.swap_results import load_swap_results, per_seed_rows, verdicts


def _write_rows(path: Path, swap_end: dict[int, float], logged_twice: bool = False) -> Path:
    """Two exposures per series: P − N goes from 1 to `swap_end` at the swap position only."""
    rows = []
    for seed, end in swap_end.items():
        rows.append({"step": 0, "seed": seed, "stage": "invariance", "invariance/cosine_x1": 0.9})
        for rule in Rule:
            for step, fraction in ((0, 0.0), (400, 1.0)):
                row: dict[str, object] = {"step": step, "seed": seed, "stage": "swap", "rule": rule}
                for curve in CurveName:
                    gap = 1.0 + (end - 1.0) * fraction if curve == "swap" else 1.0
                    row[f"{curve}/p"] = 0.5 - (1.0 - gap) / 2
                    row[f"{curve}/n"] = -0.5 + (1.0 - gap) / 2
                rows.append(row)
    if logged_twice:
        rows.append(rows[-1])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_w1_is_falsified_when_one_seed_keeps_its_swap_selectivity(tmp_path: Path) -> None:
    metrics = _write_rows(tmp_path / "metrics.jsonl", {0: 0.3, 1: 0.85})
    judged = {v.criterion: v.supported for v in verdicts(load_swap_results([metrics]))}
    assert judged == {"W1": False, "W2": True, "W3": True, "W4": True}


def test_an_exposure_logged_twice_is_refused(tmp_path: Path) -> None:
    metrics = _write_rows(tmp_path / "metrics.jsonl", {0: 0.3}, logged_twice=True)
    with pytest.raises(ValueError, match="logged twice"):
        load_swap_results([metrics])


def test_figure_is_written_as_svg_and_png(tmp_path: Path) -> None:
    metrics = _write_rows(tmp_path / "metrics.jsonl", {0: 0.3, 1: 0.4})
    written = draw_figure(load_swap_results([metrics]), tmp_path / "figures")
    assert sorted(path.suffix for path in written) == [".png", ".svg"]


def test_figure_title_names_the_pretraining_data() -> None:
    assert "STL-10 network" in figure_title("STL-10")


def test_per_seed_rows_give_each_seed_its_own_final_selectivity(tmp_path: Path) -> None:
    metrics = _write_rows(tmp_path / "metrics.jsonl", {0: 0.3, 1: 0.85})
    rows = per_seed_rows(load_swap_results([metrics]))
    swap_ends = {row["seed"]: row["lpl/swap"] for row in rows}
    assert swap_ends == {"0": pytest.approx(0.3), "1": pytest.approx(0.85)}
