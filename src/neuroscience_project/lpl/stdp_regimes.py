"""Plasticity regimes of the STDP `long` grid (plan §1.12, Extension #1; D-P6).

Reads the `long`-grid rows of an STDP run's `metrics.jsonl`, averages the causal and
anti-causal band means over seeds for each (initial mean, initial σ²) cell and labels every
cell with a regime. Post hoc and descriptive: no pre-registered criterion is judged here.
"""

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from neuroscience_project.lpl.stdp_config import StdpGrid

# The no-change band of plan §1.7 (`no_change_tolerance` in stdp/config.yaml).
NO_CHANGE_TOLERANCE = 0.01
# Δw = +1 is the weight ceiling (wmax = 2 · wext) and −1 is zero weight: sizes there are bounds.
SATURATION_LEVEL = 0.99


class Regime(StrEnum):
    CLASSIC_HEBBIAN = "CLASSIC_HEBBIAN"
    ALL_LTP = "ALL_LTP"
    ALL_LTD = "ALL_LTD"
    ANTI_HEBBIAN = "ANTI_HEBBIAN"
    FLAT = "FLAT"


class LongGridRow(BaseModel):
    """One `long`-grid simulation row of the STDP metrics file, as stdp/run.sh writes it."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    step: int
    time: float
    grid: StdpGrid
    seed: int
    frequency_hz: float
    interval_ms: float
    initial_mean: float
    initial_sigma2: float
    dw_causal_band: float
    dw_anticausal_band: float
    dw_plus_offset: float
    dw_minus_offset: float
    peak_delta_t_ms: float
    dw_window_mean: float


@dataclass(frozen=True)
class PhaseCell:
    initial_mean: float
    initial_sigma2: float
    seeds: int
    causal: float
    anticausal: float
    peak_delta_t_ms: float
    regime: Regime
    threshold_margin: float
    saturated: bool


def classify(causal: float, anticausal: float, tolerance: float = NO_CHANGE_TOLERANCE) -> Regime:
    """First match wins, so the five regimes partition the (causal, anti-causal) plane."""
    potentiates_causal = causal > tolerance
    depresses_anticausal = anticausal < -tolerance
    if potentiates_causal and depresses_anticausal:
        return Regime.CLASSIC_HEBBIAN
    if potentiates_causal:
        return Regime.ALL_LTP
    if depresses_anticausal:
        return Regime.ALL_LTD
    if causal < -tolerance and anticausal > tolerance:
        return Regime.ANTI_HEBBIAN
    return Regime.FLAT


def threshold_margin(causal: float, anticausal: float, tolerance: float) -> float:
    """Distance from either band mean to the nearest ±tolerance edge."""
    edges = (-tolerance, tolerance)
    return min(abs(value - edge) for value in (causal, anticausal) for edge in edges)


def load_long_rows(path: Path) -> list[LongGridRow]:
    rows: list[LongGridRow] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("grid") == StdpGrid.LONG:
                rows.append(LongGridRow.model_validate(record))
    if not rows:
        raise ValueError(f"no `long`-grid rows in {path}")
    return rows


def summarise_cell(members: list[LongGridRow], tolerance: float) -> PhaseCell:
    causal = statistics.fmean(row.dw_causal_band for row in members)
    anticausal = statistics.fmean(row.dw_anticausal_band for row in members)
    return PhaseCell(
        initial_mean=members[0].initial_mean,
        initial_sigma2=members[0].initial_sigma2,
        seeds=len(members),
        causal=causal,
        anticausal=anticausal,
        peak_delta_t_ms=statistics.fmean(row.peak_delta_t_ms for row in members),
        regime=classify(causal, anticausal, tolerance),
        threshold_margin=threshold_margin(causal, anticausal, tolerance),
        saturated=max(abs(causal), abs(anticausal)) >= SATURATION_LEVEL,
    )


def aggregate_cells(rows: list[LongGridRow], tolerance: float) -> list[PhaseCell]:
    groups: dict[tuple[float, float], list[LongGridRow]] = defaultdict(list)
    for row in rows:
        groups[(row.initial_mean, row.initial_sigma2)].append(row)
    return [summarise_cell(groups[key], tolerance) for key in sorted(groups)]


def cell_rows(cells: list[PhaseCell]) -> list[dict[str, str | float]]:
    return [
        {
            "initial_mean": cell.initial_mean,
            "initial_sigma2": cell.initial_sigma2,
            "seeds": cell.seeds,
            "dw_causal_band": cell.causal,
            "dw_anticausal_band": cell.anticausal,
            "peak_delta_t_ms": cell.peak_delta_t_ms,
            "regime": cell.regime.value,
            "threshold_margin": cell.threshold_margin,
            "saturated": str(cell.saturated),
        }
        for cell in cells
    ]
