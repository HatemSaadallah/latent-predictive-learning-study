"""Export per-seed Shapes3D metrics and threshold results from final JSONL records."""

import argparse
import csv
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import mean
from typing import Literal

import numpy as np
from scipy.stats import spearmanr

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.shapes3d_data import FACTOR_CARDINALITIES, FACTOR_NAMES, HUE_FACTORS
from neuroscience_project.lpl.shapes3d_figures import (
    CosineMatrix,
    EvaluationRow,
    Split,
    read_final_rows,
)

SPLITS: tuple[Split, ...] = ("validation", "test")
EXPECTED_SEEDS = (0, 1, 2, 3)
SUMMARY_FILE = "shapes3d_summary.csv"
VERDICTS_FILE = "shapes3d_verdicts.json"
HUE_LEVELS = FACTOR_CARDINALITIES[0]
HUE_NAMES = tuple(FACTOR_NAMES[index] for index in HUE_FACTORS)


@dataclass(frozen=True)
class Shapes3DSummaryRow:
    split: Split
    condition: Condition
    seed: int
    step: int
    metrics_path: str
    shape_linear_probe_accuracy: float
    disentanglement_score: float | None
    floor_hue_rho: float | None
    wall_hue_rho: float | None
    object_hue_rho: float | None
    mean_hue_rho: float | None


@dataclass(frozen=True)
class CriterionResult:
    criterion: str
    status: Literal["supported", "falsified", "not_judged", "descriptive"]
    threshold: str
    detail: str


@dataclass(frozen=True)
class SplitResults:
    verdicts: list[CriterionResult]
    evidence: list[Shapes3DSummaryRow]


def hue_topology_rho(matrix: CosineMatrix) -> float | None:
    """Correlate available off-diagonal cosine similarities with negative circular distance."""
    similarities = np.asarray(matrix, dtype=np.float64)
    if similarities.shape != (HUE_LEVELS, HUE_LEVELS):
        raise ValueError(f"Expected a {HUE_LEVELS} by {HUE_LEVELS} hue RSM")
    # Each off-diagonal pair in these symmetric matrices needs one observation.
    first, second = np.triu_indices(HUE_LEVELS, k=1)
    separation = second - first
    topology = -np.minimum(separation, HUE_LEVELS - separation)
    entries = similarities[first, second]
    valid = np.isfinite(entries)
    entries = entries[valid]
    topology = topology[valid]
    if np.unique(entries).size < 2 or np.unique(topology).size < 2:
        return None
    statistic, _ = spearmanr(entries, topology)
    rho = float(statistic)
    return rho if math.isfinite(rho) else None


def _summary_row(row: EvaluationRow, split: Split, repo_root: Path) -> Shapes3DSummaryRow:
    if row.metrics_path is None:
        raise ValueError(f"Missing source metrics for {split}/{row.condition}/{row.seed}")
    path = row.metrics_path.resolve().relative_to(repo_root).as_posix()
    floor, wall, object_hue = (hue_topology_rho(row.cosine_rsms[name]) for name in HUE_NAMES)
    hue_mean = None
    if floor is not None and wall is not None and object_hue is not None:
        hue_mean = mean((floor, wall, object_hue))
    return Shapes3DSummaryRow(
        split=split,
        condition=row.condition,
        seed=row.seed,
        step=row.step,
        metrics_path=path,
        shape_linear_probe_accuracy=row.shape_linear_probe_accuracy,
        disentanglement_score=row.disentanglement_score,
        floor_hue_rho=floor,
        wall_hue_rho=wall,
        object_hue_rho=object_hue,
        mean_hue_rho=hue_mean,
    )


def summarise_runs(paths: list[Path], repo_root: Path) -> list[Shapes3DSummaryRow]:
    """Summarise the final evaluation for each condition and seed on both splits."""
    root = repo_root.resolve()
    return [
        _summary_row(row, split, root) for split in SPLITS for row in read_final_rows(paths, split)
    ]


def write_summary_csv(rows: list[Shapes3DSummaryRow], output: Path) -> None:
    """Write all recorded values, leaving undefined correlations and scores blank."""
    column_names = [field.name for field in fields(Shapes3DSummaryRow)]
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=column_names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def _scores(
    rows: list[Shapes3DSummaryRow],
    condition: Condition,
    metric: Callable[[Shapes3DSummaryRow], float | None],
) -> list[float]:
    scores: dict[int, float] = {}
    for row in rows:
        if row.condition == condition and row.seed in EXPECTED_SEEDS:
            score = metric(row)
            if score is not None and math.isfinite(score):
                scores[row.seed] = score
    if len(scores) != len(EXPECTED_SEEDS):
        return []
    return [scores[seed] for seed in EXPECTED_SEEDS]


def _result(
    criterion: str,
    threshold: str,
    detail: str,
    supported: bool | None,
) -> CriterionResult:
    if supported is None:
        return CriterionResult(
            criterion, "not_judged", threshold, f"{detail} Requires defined scores for seeds 0–3."
        )
    return CriterionResult(criterion, "supported" if supported else "falsified", threshold, detail)


def _shape_verdict(rows: list[Shapes3DSummaryRow]) -> CriterionResult:
    def metric(row: Shapes3DSummaryRow) -> float:
        return row.shape_linear_probe_accuracy

    lpl = _scores(rows, Condition.LPL, metric)
    random = _scores(rows, Condition.RANDOM_INIT, metric)
    supported = None
    if lpl and random:
        supported = all(
            lpl_score >= 0.95 and lpl_score >= random_score + 0.05
            for lpl_score, random_score in zip(lpl, random, strict=True)
        )
    return _result(
        "D1",
        "LPL accuracy ≥ 0.95 and ≥ paired Random accuracy + 0.05 in every seed.",
        "Frozen cutoffs applied to the recorded train-fit, held-out shape probe. "
        "The plan specifies 10-fold CV.",
        supported,
    )


def _disentanglement_verdicts(rows: list[Shapes3DSummaryRow]) -> list[CriterionResult]:
    def metric(row: Shapes3DSummaryRow) -> float | None:
        return row.disentanglement_score

    lpl = _scores(rows, Condition.LPL, metric)
    pixels = _scores(rows, Condition.PIXELS, metric)
    pred_off = _scores(rows, Condition.PRED_OFF, metric)
    random = _scores(rows, Condition.RANDOM_INIT, metric)
    supported = None
    if lpl and pixels and pred_off and random:
        supported = min(lpl) > max(mean(pixels) + 0.01, max(pred_off), max(random))
    detail = (
        "Frozen cutoffs applied to the recorded held-out Kim & Mnih-style voting score. "
        "The strict Kim & Mnih score was unavailable in the recorded metrics."
    )
    difference = _result(
        "D2",
        "Min LPL > mean Pixels + 0.01, max Pred. off, and max Random.",
        detail,
        supported,
    )
    bands = "LPL mean within 0.95 ± 0.03 and Pixels mean within 0.93 ± 0.03."
    if not lpl or not pixels:
        match = _result("D2q", bands, detail, None)
    else:
        lpl_mean, pixels_mean = mean(lpl), mean(pixels)
        lpl_band = "inside" if 0.92 <= lpl_mean <= 0.98 else "outside"
        pixels_band = "inside" if 0.90 <= pixels_mean <= 0.96 else "outside"
        match = CriterionResult(
            "D2q",
            "descriptive",
            bands,
            f"LPL mean {lpl_mean:.6f} is {lpl_band} its band. "
            f"Pixels mean {pixels_mean:.6f} is {pixels_band} its band.",
        )
    return [difference, match]


def _topology_verdicts(rows: list[Shapes3DSummaryRow]) -> list[CriterionResult]:
    def metric(row: Shapes3DSummaryRow) -> float | None:
        return row.mean_hue_rho

    lpl = _scores(rows, Condition.LPL, metric)
    pred_off = _scores(rows, Condition.PRED_OFF, metric)
    supported = None
    if lpl and pred_off:
        supported = all(
            lpl_rho >= 0.5 and lpl_rho > pred_off_rho
            for lpl_rho, pred_off_rho in zip(lpl, pred_off, strict=True)
        )
    threshold = "LPL mean ρ ≥ 0.5 and > paired Pred. off mean ρ in every seed."
    frozen = CriterionResult(
        "D3",
        "not_judged",
        threshold,
        "Frozen D3 requires all six factors and the empirical symmetrised transition matrices.",
    )
    hue = _result(
        "D3_hues",
        threshold,
        "Requested three-hue operationalization. Spearman ρ pairs finite off-diagonal RSM "
        "entries with negative circular index distance in the recorded trajectory order. "
        "The mean requires defined ρ for all three hues.",
        supported,
    )
    return [frozen, hue]


def write_verdicts(rows: list[Shapes3DSummaryRow], output: Path, repo_root: Path) -> None:
    """Write threshold results independently for each held-out split."""
    splits: dict[Split, SplitResults] = {}
    for split in SPLITS:
        split_rows = [row for row in rows if row.split == split]
        results = [_shape_verdict(split_rows)]
        results.extend(_disentanglement_verdicts(split_rows))
        results.extend(_topology_verdicts(split_rows))
        splits[split] = SplitResults(results, split_rows)
    summary_path = output.with_name(SUMMARY_FILE).resolve().relative_to(repo_root.resolve())
    report = {
        "criteria_source": "research/experiments/reproduction-plan.md",
        "criteria_section": "2.7",
        "source_table": summary_path.as_posix(),
        "splits": {split: asdict(result) for split, result in splits.items()},
    }
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    rows = summarise_runs(args.metrics, args.repo_root)
    args.out.mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows, args.out / SUMMARY_FILE)
    write_verdicts(rows, args.out / VERDICTS_FILE, args.repo_root)


if __name__ == "__main__":
    main()
