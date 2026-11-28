"""Seed statistics, paper curves and the npz/metrics consistency check of the toy figures."""

import json
import math
from pathlib import Path

import numpy
import pytest

from neuroscience_project.lpl.toy_figure_data import (
    Band,
    ToyTrajectories,
    check_against_metrics,
    load_paper_curve,
    seed_spread,
)


def test_seed_spread_uses_unbiased_sd_and_sem_over_finite_seeds() -> None:
    per_seed = numpy.array([[1.0, 2.0], [3.0, numpy.nan], [5.0, 4.0]])
    spread = seed_spread(numpy.array([0.0, 1.0]), per_seed)
    assert spread.count.tolist() == [3, 2]
    assert spread.mean.tolist() == [3.0, 3.0]
    assert spread.sd[0] == pytest.approx(2.0)
    assert spread.sd[1] == pytest.approx(math.sqrt(2.0))
    assert spread.sem[0] == pytest.approx(2.0 / math.sqrt(3.0))
    low, high = spread.band(Band.SEM)
    assert high[1] - low[1] == pytest.approx(2.0)


def test_paper_curve_drops_occluded_and_low_x_readings(tmp_path: Path) -> None:
    readings = [
        {"x": 0.1, "curve": 0.37, "band_low": None, "band_high": None},
        {"x": 1.0, "curve": None, "band_low": None, "band_high": None},
        {"x": 2.0, "curve": 0.01, "band_low": 0.0, "band_high": 0.02},
    ]
    path = tmp_path / "curve.json"
    path.write_text(json.dumps(readings))
    curve = load_paper_curve(path, "Paper Pred. off", min_x=0.75)
    assert curve.x.tolist() == [2.0]
    assert curve.curve.tolist() == [0.01]


def two_seed_trajectories(final_chi: float) -> ToyTrajectories:
    selectivity = numpy.zeros((2, 2, 1))
    selectivity[:, -1, 0] = final_chi
    return ToyTrajectories(
        seeds=numpy.array([0, 1]),
        steps=numpy.array([0, 10]),
        panel=numpy.array(["fig2b"]),
        rule=numpy.array(["lpl"]),
        grid_index=numpy.array([3]),
        sigma_y=numpy.array([1.0]),
        crossover_probability=numpy.array([0.0]),
        selectivity=selectivity,
        activity=numpy.zeros((2, 2, 1)),
    )


def write_final_rows(path: Path, chi: float) -> None:
    rows = [{"step": 10, "seed": seed, "final/fig2b/lpl/03/selectivity": chi} for seed in (0, 1)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_check_against_metrics_counts_matching_final_rows(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    write_final_rows(metrics, 0.73)
    assert check_against_metrics(two_seed_trajectories(0.73), metrics) == 2


def test_check_against_metrics_rejects_a_mismatch(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics.jsonl"
    write_final_rows(metrics, 0.5)
    with pytest.raises(ValueError, match="npz"):
        check_against_metrics(two_seed_trajectories(0.73), metrics)
