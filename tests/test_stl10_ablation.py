import csv
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from neuroscience_project.lpl.stl10_ablation_config import AblationCondition, EvalBatch, load_config
from neuroscience_project.lpl.stl10_ablation_figures import (
    BLOCKS,
    Status,
    judge_claims,
    read_final_rows,
    render_report,
)
from neuroscience_project.lpl.stl10_ablation_run import run_experiment, synthetic_loaders

CONFIG = Path("research/experiments/stl10/config.yaml")
CONDITIONS = tuple(AblationCondition)


@pytest.fixture(scope="module", autouse=True)
def limit_threads_for_smoke() -> Iterator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


def test_stl10_array_selects_seed_before_condition() -> None:
    config = load_config(CONFIG)
    assert config.conditions == CONDITIONS
    assert [config.task(index) for index in range(21)] == [
        (condition, seed) for condition in config.conditions for seed in (0, 1, 2)
    ]


@pytest.mark.parametrize("condition", CONDITIONS)
def test_stl10_smoke_records_one_final_test_and_checkpoint(
    condition: AblationCondition, tmp_path: Path
) -> None:
    config = load_config(CONFIG)
    checkpoint_path = tmp_path / "checkpoints" / "final.pt"
    metrics_path = tmp_path / "metrics.jsonl"
    run_experiment(
        config,
        condition=condition,
        seed=0,
        save_dir=tmp_path,
        smoke=True,
        metrics_path=metrics_path,
    )

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["phase"] == "setup"
    assert rows[0]["step"] == 0
    assert all(row["smoke"] is True and row["condition"] == condition for row in rows)
    train_rows = [row for row in rows if row["phase"] == "train"]
    if condition in (AblationCondition.RANDOM_INIT, AblationCondition.PIXELS):
        assert not train_rows
    else:
        assert len(train_rows) == 1
        training = train_rows[0]
        assert training["step"] == 1
        identifier = "ce" if condition == AblationCondition.SUPERVISED_LL else "loss"
        assert all(math.isfinite(training[f"train/{identifier}_l{block}"]) for block in BLOCKS)
    assert any(row["phase"] == "val" for row in rows)
    (test,) = [row for row in rows if row["phase"] == "test"]
    _assert_test_metrics(test, condition)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["condition"] == condition
    assert checkpoint["seed"] == 0
    assert (checkpoint["blocks"] is None) == (condition == AblationCondition.PIXELS)
    assert checkpoint["probes"]


def _assert_test_metrics(test: dict[str, float | None], condition: AblationCondition) -> None:
    suffixes = (
        ("pixels",) if condition == AblationCondition.PIXELS else tuple(f"l{n}" for n in BLOCKS)
    )
    for suffix in suffixes:
        accuracy = test[f"test/probe_acc_{suffix}"]
        assert accuracy is not None and 0.0 <= accuracy <= 1.0
        pr = test[f"test/dim_pr_{suffix}"]
        assert pr is None or pr >= 1.0 - 1e-6
        activity = test[f"test/mean_act_{suffix}"]
        assert activity is not None and math.isfinite(activity)


def test_stl10_consumes_holdout_once_after_final_validation(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    condition = AblationCondition.LPL
    loaders = synthetic_loaders(config.for_smoke(), condition, 0)
    holdout_loads = 0
    metrics_path = tmp_path / "metrics.jsonl"

    def read_holdout() -> Iterable[EvalBatch]:
        nonlocal holdout_loads
        holdout_loads += 1
        rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
        assert [(row["step"], row["phase"]) for row in rows][-1] == (1, "val")
        assert (tmp_path / "checkpoints" / "final.pt").is_file()
        return loaders.test()

    run_experiment(
        config,
        condition=condition,
        seed=0,
        save_dir=tmp_path,
        smoke=True,
        loaders=replace(loaders, test=read_holdout),
        metrics_path=metrics_path,
    )
    assert holdout_loads == 1


def _record(condition: AblationCondition, seed: int, *, smoke: bool = False) -> dict[str, object]:
    accuracy, pr, activity = {
        AblationCondition.LPL: (0.64, 15.0, 1.2),
        AblationCondition.PRED_OFF: (0.27, 47.0, 0.5),
        AblationCondition.HEBB_OFF: (0.10, None, 0.001),
        AblationCondition.DECORR_OFF: (0.22, 1.0, 1.1),
        AblationCondition.SUPERVISED_LL: (0.72, 20.0, 1.4),
        AblationCondition.RANDOM_INIT: (0.35, 10.0, 0.1),
        AblationCondition.PIXELS: (0.32, 13.0, 0.0),
    }[condition]
    record: dict[str, object] = {
        "condition": condition,
        "seed": seed,
        "smoke": smoke,
        "phase": "test",
        "step": 800,
    }
    blocks = (
        ("pixels",) if condition == AblationCondition.PIXELS else tuple(f"l{n}" for n in BLOCKS)
    )
    for block in blocks:
        score = 0.32 if condition == AblationCondition.LPL and block == "l1" else accuracy
        record[f"test/probe_acc_{block}"] = score + 0.001 * seed
        record[f"test/dim_pr_{block}"] = pr
        record[f"test/mean_act_{block}"] = activity
    return record


def _write_rows(path: Path, rows: list[dict[str, object]]) -> Path:
    data = "".join(json.dumps(row) + "\n" for row in rows)
    path.write_text(data, encoding="utf-8")
    return path


def test_stl10_report_aggregates_final_non_synthetic_metrics(tmp_path: Path) -> None:
    records = [_record(condition, seed) for condition in CONDITIONS for seed in range(3)]
    records.append(_record(AblationCondition.LPL, 0, smoke=True))
    path = _write_rows(tmp_path / "metrics.jsonl", records)
    metrics = read_final_rows([path])
    assert len(metrics) == 21

    output = tmp_path / "figures"
    verdicts = render_report(metrics, output)
    assert [verdict.claim for verdict in verdicts] == ["L1", "L2", "L3a", "L3b", "L4"]
    assert all(verdict.status == Status.SUPPORTED for verdict in verdicts)
    with (output / "summary.csv").open(encoding="utf-8", newline="") as stream:
        summaries = list(csv.DictReader(stream))
    [lpl] = [
        row
        for row in summaries
        if (row["condition"], row["block"], row["metric"]) == ("lpl", "8", "probe_acc")
    ]
    assert lpl["n"] == "3"
    assert float(lpl["mean"]) == pytest.approx(0.641)
    assert float(lpl["sem"]) == pytest.approx(0.001 / math.sqrt(3))
    assert (output / "stl10_summary.png").stat().st_size > 0
    assert (output / "stl10_summary.svg").stat().st_size > 0
    report = json.loads((output / "verdicts.json").read_text(encoding="utf-8"))
    assert report["sources"] == [str(path.resolve())]


def test_stl10_claims_are_incomplete_with_one_seed(tmp_path: Path) -> None:
    records = [_record(condition, 0) for condition in CONDITIONS]
    path = _write_rows(tmp_path / "metrics.jsonl", records)
    verdicts = judge_claims(read_final_rows([path]))
    assert all(verdict.status == Status.INCOMPLETE for verdict in verdicts)


def test_stl10_claims_apply_thresholds_to_every_seed(tmp_path: Path) -> None:
    records = [_record(condition, seed) for condition in CONDITIONS for seed in range(3)]
    for row in records:
        if row["seed"] != 0:
            continue
        if row["condition"] == AblationCondition.HEBB_OFF:
            row["test/probe_acc_l8"] = 0.60
            row["test/mean_act_l8"] = 0.2
        if row["condition"] in (AblationCondition.PRED_OFF, AblationCondition.DECORR_OFF):
            row["test/probe_acc_l8"] = 0.62
    path = _write_rows(tmp_path / "metrics.jsonl", records)
    _, prediction, hebbian, decorrelation, _ = judge_claims(read_final_rows([path]))
    assert prediction.status == Status.CONTRADICTED
    assert hebbian.status == Status.CONTRADICTED
    assert decorrelation.status == Status.SUPPORTED


def test_stl10_claims_include_exact_accuracy_margins(tmp_path: Path) -> None:
    conditions = (
        AblationCondition.LPL,
        AblationCondition.PRED_OFF,
        AblationCondition.SUPERVISED_LL,
    )
    records = [_record(condition, seed) for condition in conditions for seed in range(3)]
    for row in records:
        row["test/probe_acc_l8"] = {"lpl": 0.6, "pred_off": 0.45, "supervised_ll": 0.706}[
            str(row["condition"])
        ]
    path = _write_rows(tmp_path / "metrics.jsonl", records)
    _, prediction, _, _, supervised = judge_claims(read_final_rows([path]))
    assert prediction.status == Status.SUPPORTED
    assert supervised.status == Status.SUPPORTED
