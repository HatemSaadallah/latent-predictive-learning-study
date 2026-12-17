import csv
import json
import math
from pathlib import Path

from neuroscience_project.lpl.stdp_phase import (
    CSV_NAME,
    FIGURE_STEM,
    SLICE_FIGURE_STEM,
    main,
    write_outputs,
)
from neuroscience_project.lpl.stdp_regimes import (
    PhaseCell,
    Regime,
    aggregate_cells,
    classify,
    load_long_rows,
)

TOLERANCE = 0.01
# (initial mean, initial σ², causal band, anti-causal band): one cell per regime, and a
# σ² = 0.1 slice whose causal band changes sign between 15 and 20 Hz.
SYNTHETIC_CELLS = [
    (0.0, 0.1, 0.9, 0.2),
    (12.0, 0.1, 0.29, -0.32),
    (15.0, 0.1, 0.16, -0.42),
    (20.0, 0.1, -0.03, -0.57),
    (20.0, 100.0, -0.046, 0.016),
    (0.0, 100.0, 0.0, 0.0),
]


def _row(
    mean: float, sigma2: float, causal: float, anticausal: float, seed: int = 123
) -> dict[str, str | float]:
    return {
        "step": 0,
        "time": 0.0,
        "grid": "long",
        "seed": seed,
        "frequency_hz": 10.0,
        "interval_ms": 50.0,
        "initial_mean": mean,
        "initial_sigma2": sigma2,
        "dw_causal_band": causal,
        "dw_anticausal_band": anticausal,
        "dw_plus_offset": causal,
        "dw_minus_offset": anticausal,
        "peak_delta_t_ms": 13.6,
        "dw_window_mean": 0.0,
    }


def _write_metrics(path: Path, records: list[dict[str, str | float]]) -> Path:
    lines = [json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n")
    return path


def _synthetic_metrics(path: Path) -> Path:
    records = [_row(*cell) for cell in SYNTHETIC_CELLS]
    return _write_metrics(path, records)


def _synthetic_cells(tmp_path: Path) -> list[PhaseCell]:
    rows = load_long_rows(_synthetic_metrics(tmp_path / "metrics.jsonl"))
    return aggregate_cells(rows, TOLERANCE)


def test_causal_ltp_with_anticausal_ltd_is_classic_hebbian() -> None:
    assert classify(0.2913, -0.3167) == Regime.CLASSIC_HEBBIAN


def test_potentiation_at_both_timings_is_all_ltp() -> None:
    assert classify(0.999, 0.262) == Regime.ALL_LTP


def test_anticausal_change_inside_tolerance_counts_as_all_ltp() -> None:
    assert classify(0.076, 0.0036) == Regime.ALL_LTP


def test_depression_at_both_timings_is_all_ltd() -> None:
    assert classify(-0.0337, -0.5673) == Regime.ALL_LTD


def test_reversed_sign_window_is_anti_hebbian() -> None:
    assert classify(-0.046, 0.016) == Regime.ANTI_HEBBIAN


def test_changes_inside_tolerance_are_flat() -> None:
    assert classify(0.005, -0.005) == Regime.FLAT


def test_loader_keeps_only_long_grid_rows(tmp_path: Path) -> None:
    frequency_row = _row(20.0, 0.1, 0.1, math.nan) | {"grid": "frequency"}
    verdict_row: dict[str, str | float] = {"step": 1, "criterion": "S1", "seed": "all"}
    records = [_row(12.0, 0.1, 0.29, -0.32), frequency_row, verdict_row]
    rows = load_long_rows(_write_metrics(tmp_path / "metrics.jsonl", records))
    assert [row.initial_mean for row in rows] == [12.0]


def test_cells_average_band_means_over_seeds(tmp_path: Path) -> None:
    records = [_row(12.0, 0.1, 0.2, -0.3, seed=123), _row(12.0, 0.1, 0.4, -0.5, seed=124)]
    rows = load_long_rows(_write_metrics(tmp_path / "metrics.jsonl", records))
    [cell] = aggregate_cells(rows, TOLERANCE)
    assert cell.seeds == 2
    assert math.isclose(cell.causal, 0.3)
    assert math.isclose(cell.anticausal, -0.4)


def test_saturated_band_is_flagged(tmp_path: Path) -> None:
    records = [_row(20.0, 0.01, 0.0856, -0.99998)]
    rows = load_long_rows(_write_metrics(tmp_path / "metrics.jsonl", records))
    [cell] = aggregate_cells(rows, TOLERANCE)
    assert cell.saturated


def test_csv_has_one_row_per_cell_with_its_regime(tmp_path: Path) -> None:
    write_outputs(_synthetic_cells(tmp_path), tmp_path / "out")
    with (tmp_path / "out" / CSV_NAME).open() as handle:
        written = list(csv.DictReader(handle))
    regimes = {(row["initial_mean"], row["initial_sigma2"]): row["regime"] for row in written}
    assert len(written) == len(SYNTHETIC_CELLS)
    assert regimes[("20.0", "0.1")] == Regime.ALL_LTD
    assert regimes[("20.0", "100.0")] == Regime.ANTI_HEBBIAN


def test_figure_is_written_as_png_and_svg(tmp_path: Path) -> None:
    write_outputs(_synthetic_cells(tmp_path), tmp_path / "out")
    for suffix in (".png", ".svg"):
        figure = tmp_path / "out" / f"{FIGURE_STEM}{suffix}"
        assert figure.stat().st_size > 0


def test_slice_figure_is_written_next_to_the_phase_map(tmp_path: Path) -> None:
    write_outputs(_synthetic_cells(tmp_path), tmp_path / "out")
    for suffix in (".png", ".svg"):
        figure = tmp_path / "out" / f"{SLICE_FIGURE_STEM}{suffix}"
        assert figure.stat().st_size > 0


def test_cli_writes_csv_and_figure(tmp_path: Path) -> None:
    metrics = _synthetic_metrics(tmp_path / "metrics.jsonl")
    out_dir = tmp_path / "out"
    main(["--metrics", str(metrics), "--out-dir", str(out_dir)])
    assert (out_dir / CSV_NAME).exists()
    assert (out_dir / f"{FIGURE_STEM}.png").exists()
