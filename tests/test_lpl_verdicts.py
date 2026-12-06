"""Pre-registered criteria judged from the recorded runs, as the notebooks show them."""

import dataclasses
import warnings
from pathlib import Path

import numpy
import pytest

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_results import ConditionRuns, load_results
from neuroscience_project.lpl.convnet_verdicts import (
    DIMENSIONALITY,
    convnet_verdicts,
    last_block_records,
)
from neuroscience_project.lpl.swap_results import load_control_records
from neuroscience_project.lpl.toy_config import Rule, load_toy_config
from neuroscience_project.lpl.toy_figure_data import Panel, ToyTrajectories
from neuroscience_project.lpl.toy_live import fig2c_only, simulate
from neuroscience_project.lpl.toy_verdicts import toy_verdicts

EXPERIMENTS = Path("research/experiments")
TOY_RUN = EXPERIMENTS / "r0011-toy-runs-lpl-hebbian-only" / "runs" / "r4"
CONVNET_RUNS = EXPERIMENTS / "convnet" / "runs"
CONTROL = EXPERIMENTS / "swap" / "controls" / "positive-control-seed0" / "controls.json"


@pytest.fixture(scope="module")
def toy_trajectories() -> ToyTrajectories:
    return ToyTrajectories.load(TOY_RUN / "trajectories.npz")


@pytest.fixture(scope="module")
def convnet_runs() -> dict[Condition, ConditionRuns]:
    run_dirs = [*sorted(CONVNET_RUNS.glob("e800-*")), *sorted(CONVNET_RUNS.glob("baseline-*"))]
    records = ["test-eval", "test-eval-s3", "test-representation"]
    return load_results(run_dirs, [CONVNET_RUNS / name / "metrics.jsonl" for name in records])


def test_every_toy_criterion_holds_on_the_recorded_run(toy_trajectories: ToyTrajectories) -> None:
    judged = toy_verdicts(toy_trajectories, TOY_RUN / "metrics.jsonl")
    assert [verdict.criterion[:3].strip() for verdict in judged] == [
        "T1",
        "T2",
        "T3",
        "T4",
        "T4b",
        "T5",
    ]
    assert all(verdict.supported for verdict in judged)


def test_t1_fails_when_lpl_loses_selectivity_at_one_noise_level(
    toy_trajectories: ToyTrajectories,
) -> None:
    selectivity = toy_trajectories.selectivity.copy()
    one_grid_point = toy_trajectories.run_indices(Panel.FIG2B, Rule.LPL)[30]
    selectivity[:, -1, one_grid_point] = 0.1
    changed = dataclasses.replace(toy_trajectories, selectivity=selectivity)
    judged = {v.criterion: v.supported for v in toy_verdicts(changed, TOY_RUN / "metrics.jsonl")}
    assert judged["T1"] is False
    assert judged["T2"] is True


def test_only_c3_and_c5_fail_on_the_recorded_conv_net_runs(
    convnet_runs: dict[Condition, ConditionRuns],
) -> None:
    failed = [v.criterion for v in convnet_verdicts(convnet_runs) if not v.supported]
    assert failed == ["C3", "C5"]


def test_hebb_off_dimensionality_is_reported_as_undefined_without_a_warning(
    convnet_runs: dict[Condition, ConditionRuns],
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        records = {r["condition"]: r for r in last_block_records(convnet_runs, DIMENSIONALITY)}
    assert records["hebb_off"]["n"] == 0
    assert numpy.isnan(records["hebb_off"]["mean"])
    assert records["lpl"]["n"] == 4


def test_control_records_give_the_final_selectivity_of_each_variant() -> None:
    records = {str(record["variant"]): record for record in load_control_records(CONTROL)}
    assert sorted(records) == ["tied_lpl", "tied_pred_off", "trained_lpl"]
    tied_lpl = float(records["tied_lpl"]["selectivity_end/swap"])
    tied_pred_off = float(records["tied_pred_off"]["selectivity_end/swap"])
    assert tied_lpl < tied_pred_off


def test_a_live_fig2c_run_has_one_run_per_rule_and_a_collapsed_hebb_off() -> None:
    frozen = load_toy_config(EXPERIMENTS / "toy" / "config.yaml")
    live = simulate(fig2c_only(frozen, seeds=[0], steps=2000))
    assert live.activity.shape == (1, 21, 3)
    hebb_off = int(live.run_indices(Panel.FIG2C, Rule.HEBB_OFF)[0])
    lpl = int(live.run_indices(Panel.FIG2C, Rule.LPL)[0])
    assert live.activity[0, -1, hebb_off] < 0.05
    assert live.activity[0, -1, lpl] > 2.9
