import csv
import json
from pathlib import Path

import pytest

from neuroscience_project.lpl.table_s2_figures import (
    BLOCKS,
    CSV_NAME,
    FIGURE_STEM,
    VICREG,
    VICREG_PROBE_FIT_SPLIT,
    VICREG_TEST_METRICS,
    load_results,
    main,
)


def _row(condition: str, seed: int, accuracy: float, **metadata: str) -> dict[str, object]:
    row: dict[str, object] = {"condition": condition, "seed": seed}
    row.update(metadata)
    blocks = ("pixels",) if condition == "pixels" else BLOCKS
    for block in blocks:
        row[f"test/probe_acc_{block.lower()}"] = accuracy
    return row


def _write_metrics(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def experiments(tmp_path: Path) -> Path:
    convnet = tmp_path / "convnet" / "runs"
    local = [
        _row(condition, 0, 0.6) for condition in ("lpl", "supervised", "random_init", "pixels")
    ]
    local.append(_row("pred_off", 0, 0.4))
    _write_metrics(convnet / "test-eval" / "metrics.jsonl", local)
    _write_metrics(convnet / "test-eval-s3" / "metrics.jsonl", [_row("lpl", 3, 0.5)])
    end_to_end = [_row("lpl_e2e", 0, 0.7), _row("supervised_e2e", 0, 0.9)]
    _write_metrics(convnet / "test-eval-e2e" / "metrics.jsonl", end_to_end)
    _write_metrics(
        convnet / "test-eval-contrastive" / "metrics.jsonl", [_row("contrastive", 0, 0.65)]
    )
    canonical = tmp_path / VICREG_TEST_METRICS
    vicreg = [
        _row(VICREG, 0, 0.5, probe_fit_split=VICREG_PROBE_FIT_SPLIT),
        _row(VICREG, 1, 0.55, probe_fit_split=VICREG_PROBE_FIT_SPLIT),
        _row(VICREG, 2, 0.9, probe_fit_split="train_40k"),
        _row(VICREG, 2, 0.9, phase="val", probe_fit_split=VICREG_PROBE_FIT_SPLIT),
    ]
    _write_metrics(canonical, vicreg)
    other_run = canonical.parent.parent / "other" / canonical.name
    _write_metrics(other_run, [_row(VICREG, 2, 0.9, probe_fit_split=VICREG_PROBE_FIT_SPLIT)])
    return tmp_path


def test_vicreg_uses_only_canonical_validation_fit_test_probes(experiments: Path) -> None:
    results = load_results(experiments)
    vicreg_l8 = results[VICREG]["L8"]
    assert vicreg_l8.values_by_seed == pytest.approx({0: 50, 1: 55})
    assert vicreg_l8.mean_pct == pytest.approx(52.5)
    assert vicreg_l8.sem_pct == pytest.approx(2.5)


def test_local_lpl_uses_the_fourth_seed_evaluation(experiments: Path) -> None:
    lpl_l8 = load_results(experiments)["lpl"]["L8"]
    assert lpl_l8.values_by_seed == pytest.approx({0: 60, 3: 50})


def test_duplicate_condition_seed_cannot_be_averaged_twice(experiments: Path) -> None:
    metrics = experiments / VICREG_TEST_METRICS
    duplicate = _row(VICREG, 0, 0.55, probe_fit_split=VICREG_PROBE_FIT_SPLIT)
    with metrics.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(duplicate) + "\n")
    with pytest.raises(ValueError, match="expected unique test seeds"):
        load_results(experiments)


def test_cli_exports_all_conditions_and_probe_blocks(experiments: Path) -> None:
    main(["--experiments-dir", str(experiments)])
    out_dir = experiments / "table_s2" / "figures"
    with (out_dir / CSV_NAME).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    conditions = {
        "lpl",
        "supervised_ll",
        "random_init",
        "lpl_e2e",
        "supervised_e2e",
        "contrastive",
        VICREG,
    }
    expected = {(condition, block) for condition in conditions for block in BLOCKS}
    expected.add(("pixels", "pixels"))
    assert len(rows) == len(expected)
    assert {(row["condition"], row["block"]) for row in rows} == expected


def test_cli_exports_seed_columns_and_sample_sem(experiments: Path) -> None:
    out_dir = experiments / "custom-figures"
    main(["--experiments-dir", str(experiments), "--out-dir", str(out_dir)])
    with (out_dir / CSV_NAME).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(row for row in rows if row["condition"] == "lpl" and row["block"] == "L8")
    assert row["n_seeds"] == "2"
    assert float(row["mean_pct"]) == pytest.approx(55)
    assert float(row["sem_pct"]) == pytest.approx(5)
    assert float(row["seed_0_pct"]) == pytest.approx(60)
    assert row["seed_1_pct"] == ""
    assert float(row["seed_3_pct"]) == pytest.approx(50)


def test_cli_writes_both_figure_formats(experiments: Path) -> None:
    out_dir = experiments / "custom-figures"
    main(["--experiments-dir", str(experiments), "--out-dir", str(out_dir)])
    png = out_dir / f"{FIGURE_STEM}.png"
    svg = out_dir / f"{FIGURE_STEM}.svg"
    assert png.read_bytes().startswith(b"\x89PNG")
    assert "<svg " in svg.read_text(encoding="utf-8")
