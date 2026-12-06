import json
from pathlib import Path

import numpy
import pytest

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_results import BLOCKS, load_results


def write_jsonl(path: Path, rows: list[dict[str, float | str]]) -> None:
    lines = [json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def block_metrics(prefix: str, value: float) -> dict[str, float]:
    return {f"{prefix}_l{block}": value + 0.01 * block for block in BLOCKS}


def make_training_run(root: Path, name: str, condition: str, seeds: list[int]) -> Path:
    run_dir = root / name
    run_dir.mkdir()
    (run_dir / "config.resolved.json").write_text(json.dumps({"condition": condition}))
    rows: list[dict[str, float | str]] = []
    for seed in seeds:
        for epoch in (25, 50):
            rows.append(
                {"step": epoch, "seed": seed, "epoch": epoch, "val/probe_acc_l8": 0.1 * seed}
            )
        rows.append({"step": 50, "seed": seed, **block_metrics("final/dim_pr", 10.0 * (seed + 1))})
    write_jsonl(run_dir / "metrics.jsonl", rows)
    return run_dir


def test_final_metrics_are_averaged_over_seeds_from_separate_run_folders(tmp_path: Path) -> None:
    first = make_training_run(tmp_path, "s0", "lpl", [0])
    second = make_training_run(tmp_path, "s1", "lpl", [1])
    runs = load_results([first, second], [])
    spread = runs[Condition.LPL].final_by_block("dim_pr")
    assert spread.seeds == [0, 1]
    assert spread.mean[0] == pytest.approx(15.01)


def test_monitoring_curve_returns_epochs_and_one_row_per_seed(tmp_path: Path) -> None:
    run_dir = make_training_run(tmp_path, "run", "pred_off", [0, 1])
    epochs, spread = load_results([run_dir], [])[Condition.PRED_OFF].monitoring_curve(
        "probe_acc_l8"
    )
    numpy.testing.assert_array_equal(epochs, [25, 50])
    assert spread.values.shape == (2, 2)


def test_a_seed_with_two_final_rows_is_rejected(tmp_path: Path) -> None:
    first = make_training_run(tmp_path, "a", "lpl", [0])
    second = make_training_run(tmp_path, "b", "lpl", [0])
    with pytest.raises(ValueError, match="two final rows"):
        load_results([first, second], [])


def test_test_scores_are_read_per_condition_and_block(tmp_path: Path) -> None:
    metrics = tmp_path / "test.jsonl"
    rows: list[dict[str, float | str]] = [
        {"step": 0, "condition": "lpl", "seed": seed, **block_metrics("test/probe_acc", 0.5)}
        for seed in (0, 1, 2)
    ]
    rows.append({"step": 0, "condition": "pixels", "seed": 0, "test/probe_acc_pixels": 0.36})
    write_jsonl(metrics, rows)
    runs = load_results([], [metrics])
    assert runs[Condition.LPL].test_by_block().mean[-1] == pytest.approx(0.58)
    assert runs[Condition.PIXELS].test_pixels().mean[0] == pytest.approx(0.36)


def test_a_condition_scored_twice_on_the_test_set_is_rejected(tmp_path: Path) -> None:
    metrics = tmp_path / "test.jsonl"
    row: dict[str, float | str] = {
        "step": 0,
        "condition": "lpl",
        "seed": 0,
        "test/probe_acc_l1": 0.3,
    }
    write_jsonl(metrics, [row, row])
    with pytest.raises(ValueError, match="twice"):
        load_results([], [metrics])


def test_readout_and_representation_records_merge_for_one_seed(tmp_path: Path) -> None:
    readout = tmp_path / "readout.jsonl"
    measures = tmp_path / "representation.jsonl"
    write_jsonl(readout, [{"step": 0, "condition": "lpl", "seed": 3, "test/probe_acc_l1": 0.3}])
    write_jsonl(measures, [{"step": 0, "condition": "lpl", "seed": 3, "test/mean_act_l1": 0.7}])
    record = load_results([], [readout, measures])[Condition.LPL]
    assert record.test[3] == {"probe_acc_l1": 0.3, "mean_act_l1": 0.7}
