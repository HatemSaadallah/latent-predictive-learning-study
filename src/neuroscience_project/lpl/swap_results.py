"""Swap-experiment results: per-seed curves from the metrics files, aggregates and W1–W4.

Selectivity is normalised per seed by its value at exposure 0, so every curve starts at 1.
Fig. 4c's responses are shown the same way, centred on the initial midpoint (P0 + N0) / 2, so
they start at +0.5 and −0.5 as in the paper.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy
from pydantic import BaseModel

from neuroscience_project.lpl.convnet_results import read_rows
from neuroscience_project.lpl.swap_config import CurveName, Rule, Stage
from neuroscience_project.lpl.toy_figure_data import seed_spread

MetricsRow = dict[str, float | str]
# Plan §2.3, frozen before any swap run.
SWAP_CEILING = 0.8
PRESERVED_FLOOR = 0.9


@dataclass(frozen=True)
class SeedCurve:
    """Mean P and N responses of one curve, one seed and one rule, at each measured exposure."""

    exposures: numpy.ndarray
    preferred: numpy.ndarray
    not_preferred: numpy.ndarray

    def initial_gap(self) -> float:
        return float(self.preferred[0] - self.not_preferred[0])

    def selectivity(self) -> numpy.ndarray:
        return (self.preferred - self.not_preferred) / self.initial_gap()

    def centred(self) -> tuple[numpy.ndarray, numpy.ndarray]:
        midpoint = (self.preferred[0] + self.not_preferred[0]) / 2
        gap = self.initial_gap()
        return (self.preferred - midpoint) / gap, (self.not_preferred - midpoint) / gap


@dataclass(frozen=True)
class SwapResults:
    curves: dict[tuple[Rule, CurveName, int], SeedCurve]
    invariance: dict[int, dict[str, float]]

    def seeds(self) -> list[int]:
        return sorted({seed for _, _, seed in self.curves})

    def seed_curves(self, rule: Rule, curve: CurveName) -> list[SeedCurve]:
        return [self.curves[(rule, curve, seed)] for seed in self.seeds()]

    def final_selectivity(self, rule: Rule, curve: CurveName) -> numpy.ndarray:
        return numpy.array([c.selectivity()[-1] for c in self.seed_curves(rule, curve)])


def swap_curves(rows: list[MetricsRow]) -> dict[tuple[Rule, CurveName, int], SeedCurve]:
    """Every (rule, curve, seed) series; raises if an exposure is logged twice."""
    points: dict[tuple[Rule, CurveName, int], dict[int, tuple[float, float]]] = {}
    for row in rows:
        if row["stage"] != Stage.SWAP:
            continue
        rule = Rule(row["rule"])
        seed = int(row["seed"])
        step = int(row["step"])
        for curve in CurveName:
            series = points.setdefault((rule, curve, seed), {})
            if step in series:
                raise ValueError(f"{rule} {curve} seed {seed}: exposure {step} logged twice")
            series[step] = (float(row[f"{curve}/p"]), float(row[f"{curve}/n"]))
    curves = {}
    for key, series in points.items():
        exposures = numpy.array(sorted(series))
        values = numpy.array([series[step] for step in exposures])
        curves[key] = SeedCurve(exposures, values[:, 0], values[:, 1])
    return curves


def load_swap_results(metrics_files: list[Path]) -> SwapResults:
    rows = [row for path in metrics_files for row in read_rows(path)]
    invariance = {
        int(row["seed"]): {key: float(value) for key, value in row.items() if "/" in key}
        for row in rows
        if row["stage"] == Stage.INVARIANCE
    }
    return SwapResults(swap_curves(rows), invariance)


@dataclass(frozen=True)
class Verdict:
    criterion: str
    supported: bool
    detail: str


def response_moves(results: SwapResults) -> tuple[list[float], list[float]]:
    """Per seed, the change of mean P and of mean N at the swap position (full LPL)."""
    curves = results.seed_curves(Rule.LPL, CurveName.SWAP)
    p_changes = [float(c.preferred[-1] - c.preferred[0]) for c in curves]
    n_changes = [float(c.not_preferred[-1] - c.not_preferred[0]) for c in curves]
    return p_changes, n_changes


def verdicts(results: SwapResults) -> list[Verdict]:
    """W1–W4 of plan §2.3, judged on the full-LPL rule at the last exposure, every seed."""
    swap = results.final_selectivity(Rule.LPL, CurveName.SWAP)
    nonswap = results.final_selectivity(Rule.LPL, CurveName.NONSWAP)
    control = results.final_selectivity(Rule.LPL, CurveName.CONTROL)
    p_changes, n_changes = response_moves(results)
    return [
        Verdict("W1", bool(swap.max() <= SWAP_CEILING), f"S swap per seed {numpy.round(swap, 3)}"),
        Verdict(
            "W2", bool(nonswap.min() >= PRESERVED_FLOOR), f"S non-swap {numpy.round(nonswap, 3)}"
        ),
        Verdict(
            "W3", bool(control.min() >= PRESERVED_FLOOR), f"S control {numpy.round(control, 3)}"
        ),
        Verdict(
            "W4",
            all(p < 0 for p in p_changes) and all(n > 0 for n in n_changes),
            f"dP {numpy.round(p_changes, 4)}, dN {numpy.round(n_changes, 4)}",
        ),
    ]


def per_seed_rows(results: SwapResults) -> list[dict[str, str | float]]:
    """One row per seed: selectivity at the last exposure and the P and N moves behind W4."""
    p_changes, n_changes = response_moves(results)
    rows: list[dict[str, str | float]] = []
    for index, seed in enumerate(results.seeds()):
        row: dict[str, str | float] = {"seed": str(seed)}
        for rule in Rule:
            for curve in CurveName:
                row[f"{rule}/{curve}"] = float(results.final_selectivity(rule, curve)[index])
        row["lpl/dP"] = p_changes[index]
        row["lpl/dN"] = n_changes[index]
        rows.append(row)
    return rows


def summary(values: numpy.ndarray) -> dict[str, float]:
    """Mean, s.d. and s.e.m. (n − 1), min and max over seeds, as the other experiments' tables."""
    spread = seed_spread(numpy.zeros(1), values[:, None])
    return {
        "mean": float(spread.mean[0]),
        "sd": float(spread.sd[0]),
        "sem": float(spread.sem[0]),
        "min": float(spread.minimum[0]),
        "max": float(spread.maximum[0]),
        "n": float(spread.count[0]),
    }


class ControlVariantRecord(BaseModel):
    """One variant of the positive control (`controls.json` of swap_control)."""

    invariance: dict[str, float]
    selectivity: dict[CurveName, list[float]]


def load_control_records(path: Path) -> list[dict[str, str | float]]:
    """Per control variant: position invariance and the normalised selectivity at the end."""
    raw = json.loads(path.read_text())
    records: list[dict[str, str | float]] = []
    for name, value in raw.items():
        if not isinstance(value, dict):
            continue
        variant = ControlVariantRecord.model_validate(value)
        record: dict[str, str | float] = {"variant": name}
        for metric, measured in variant.invariance.items():
            record[metric] = measured
        for curve in CurveName:
            record[f"selectivity_end/{curve}"] = variant.selectivity[curve][-1]
        records.append(record)
    return records
