"""Summarize final STL-10 ablation test metrics and evaluate claims L1–L4."""

import argparse
import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from neuroscience_project.lpl.stl10_ablation_config import AblationCondition
from neuroscience_project.slides import style as slide_style

BLOCKS = tuple(range(1, 9))
EXPECTED_SEEDS = (0, 1, 2)
ABLATION_MARGIN = 0.15
SILENT_ACTIVITY_RATIO = 0.01
COLLAPSED_PR = 3.0
SUPERVISED_MAX_GAP = 0.106
Block = int | Literal["pixels"]
PLOT_STYLES = {
    AblationCondition.LPL: ("LPL", slide_style.PREDICTIVE, "o"),
    AblationCondition.SUPERVISED_LL: ("Supervised (LL)", slide_style.NEUTRAL, "s"),
    AblationCondition.PRED_OFF: ("Pred. off", "#E69F00", "^"),
    AblationCondition.HEBB_OFF: ("Hebb. off", slide_style.HEBBIAN, "v"),
    AblationCondition.DECORR_OFF: ("Decorr. off", slide_style.DECORRELATION, "D"),
    AblationCondition.RANDOM_INIT: ("Random init", slide_style.MUTED, "x"),
    AblationCondition.PIXELS: ("Pixels", slide_style.MUTED, ""),
}


class Measure(StrEnum):
    ACCURACY = "probe_acc"
    PARTICIPATION_RATIO = "dim_pr"
    ACTIVITY = "mean_act"


@dataclass(frozen=True)
class FinalRow:
    condition: AblationCondition
    seed: int
    blocks: Mapping[Block, Mapping[Measure, float | None]]
    source: Path

    def value(self, block: Block, measure: Measure) -> float | None:
        return self.blocks[block][measure]


def _number(entry: Mapping[str, object], measure: Measure, block: Block) -> float | None:
    suffix = "pixels" if block == "pixels" else f"l{block}"
    key = f"test/{measure}_{suffix}"
    value = entry[key]
    if value is None and measure == Measure.PARTICIPATION_RATIO:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number or an undefined participation ratio")
    return float(value)


def _parse_row(entry: object, source: Path) -> FinalRow | None:
    if not isinstance(entry, dict):
        raise ValueError("A metrics row must be a JSON object")
    if entry.get("phase") != "test" or entry.get("dataset", "stl10") != "stl10":
        return None
    smoke = entry["smoke"]
    if not isinstance(smoke, bool):
        raise ValueError("smoke must be a boolean")
    if smoke:
        return None
    condition = AblationCondition(entry["condition"])
    seed = entry["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    blocks: Sequence[Block] = ("pixels",) if condition == AblationCondition.PIXELS else BLOCKS
    scores: dict[Block, Mapping[Measure, float | None]] = {
        block: {measure: _number(entry, measure, block) for measure in Measure} for block in blocks
    }
    return FinalRow(condition, seed, scores, source)


def read_final_rows(paths: Iterable[Path]) -> list[FinalRow]:
    """Load one final, non-synthetic test record per condition and seed."""
    rows: dict[tuple[AblationCondition, int], FinalRow] = {}
    for path in sorted({path.resolve() for path in paths}):
        with path.open(encoding="utf-8") as metrics:
            for line_number, line in enumerate(metrics, start=1):
                try:
                    row = _parse_row(json.loads(line), path)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                if row is None:
                    continue
                key = row.condition, row.seed
                if key in rows:
                    raise ValueError(
                        f"Duplicate final test row for {key} in {rows[key].source} and {path}"
                    )
                rows[key] = row
    if not rows:
        raise ValueError("No final, non-synthetic STL-10 test metrics found")
    return sorted(rows.values(), key=lambda row: (row.condition, row.seed))


@dataclass(frozen=True)
class SummaryRow:
    condition: AblationCondition
    block: Block
    metric: Measure
    seeds: tuple[int, ...]
    mean: float | None
    sem: float | None


def summarize(rows: Sequence[FinalRow]) -> list[SummaryRow]:
    summaries: list[SummaryRow] = []
    for condition in AblationCondition:
        group = [row for row in rows if row.condition == condition]
        if not group:
            continue
        for block in group[0].blocks:
            for measure in Measure:
                scored = [(row.seed, row.value(block, measure)) for row in group]
                seeds = tuple(seed for seed, value in scored if value is not None)
                values = [value for _, value in scored if value is not None]
                average = mean(values) if values else None
                sem = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
                summaries.append(SummaryRow(condition, block, measure, seeds, average, sem))
    return summaries


class Status(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class SeedEvidence:
    seed: int
    accuracy_gap: float | None
    secondary_measure: float | None
    passes: bool | None


@dataclass(frozen=True)
class Verdict:
    claim: str
    description: str
    status: Status
    seeds: tuple[SeedEvidence, ...]
    aggregate: float | None


def _verdict(
    claim: str,
    description: str,
    evidence: tuple[SeedEvidence, ...],
    aggregate: float | None = None,
    aggregate_passes: bool | None = True,
) -> Verdict:
    checks = [seed.passes for seed in evidence]
    checks.append(aggregate_passes)
    if False in checks:
        status = Status.CONTRADICTED
    elif None in checks:
        status = Status.INCOMPLETE
    else:
        status = Status.SUPPORTED
    return Verdict(claim, description, status, evidence, aggregate)


@dataclass(frozen=True)
class Scores:
    rows: Mapping[tuple[AblationCondition, int], FinalRow]

    def measure(self, seed: int, condition: AblationCondition, metric: Measure) -> float | None:
        row = self.rows.get((condition, seed))
        block = "pixels" if condition == AblationCondition.PIXELS else BLOCKS[-1]
        return None if row is None else row.value(block, metric)

    def accuracy(self, seed: int, condition: AblationCondition) -> float | None:
        return self.measure(seed, condition, Measure.ACCURACY)

    def activity_ratio(self, seed: int, condition: AblationCondition) -> float | None:
        ablation = self.measure(seed, condition, Measure.ACTIVITY)
        lpl = self.measure(seed, AblationCondition.LPL, Measure.ACTIVITY)
        if ablation is None or lpl is None or lpl <= 0:
            return None
        return ablation / lpl


def _difference(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else left - right


def _at_most(value: float | None, limit: float) -> bool | None:
    if value is None:
        return None
    return value <= limit or math.isclose(value, limit, rel_tol=0, abs_tol=1e-12)


def _and(left: bool | None, right: bool | None) -> bool | None:
    if left is False or right is False:
        return False
    return None if left is None or right is None else True


def _or(left: bool | None, right: bool | None) -> bool | None:
    if left is True or right is True:
        return True
    return None if left is None or right is None else False


def _l1(scores: Scores, seeds: Sequence[int]) -> Verdict:
    lpl = [scores.accuracy(seed, AblationCondition.LPL) for seed in seeds]
    pixels = [scores.accuracy(seed, AblationCondition.PIXELS) for seed in seeds]
    random = [scores.accuracy(seed, AblationCondition.RANDOM_INIT) for seed in seeds]
    evidence: list[SeedEvidence] = []
    for seed, full, pixel, init in zip(seeds, lpl, pixels, random, strict=True):
        random_gap = _difference(full, init)
        pixel_gap = _difference(full, pixel)
        above_random = None if random_gap is None else random_gap > 0
        above_pixels = None if pixel_gap is None else pixel_gap > 0
        evidence.append(SeedEvidence(seed, random_gap, pixel_gap, _and(above_random, above_pixels)))
    worst_gap = None
    if all(value is not None for value in lpl + pixels + random):
        minimum = min(value for value in lpl if value is not None)
        maximum = max(value for value in pixels + random if value is not None)
        worst_gap = minimum - maximum
    return _verdict(
        "L1",
        "LPL exceeds random initialization and pixels in every seed, with disjoint seed ranges",
        tuple(evidence),
        worst_gap,
        None if worst_gap is None else worst_gap > 0,
    )


def _ablation(scores: Scores, condition: AblationCondition, claim: str) -> Verdict:
    evidence: list[SeedEvidence] = []
    for seed in EXPECTED_SEEDS:
        lpl = scores.accuracy(seed, AblationCondition.LPL)
        gap = _difference(lpl, scores.accuracy(seed, condition))
        signed_drop = None if gap is None else -gap
        drops = _at_most(signed_drop, -ABLATION_MARGIN)
        secondary = None
        collapse = False
        if condition == AblationCondition.HEBB_OFF:
            secondary = scores.activity_ratio(seed, condition)
            collapse = None if secondary is None else secondary < SILENT_ACTIVITY_RATIO
        elif condition == AblationCondition.DECORR_OFF:
            secondary = scores.measure(seed, condition, Measure.PARTICIPATION_RATIO)
            collapse = _at_most(secondary, COLLAPSED_PR)
        evidence.append(SeedEvidence(seed, gap, secondary, _or(drops, collapse)))
    descriptions = {
        "L2": "LPL accuracy exceeds prediction off by at least 15 percentage points",
        "L3a": "Hebbian off accuracy falls by at least 15 points or activity is below 1% of LPL",
        "L3b": "Decorrelation off accuracy falls by at least 15 points or PR is at most 3",
    }
    return _verdict(claim, descriptions[claim], tuple(evidence))


def _l4(scores: Scores, seeds: Sequence[int]) -> Verdict:
    evidence: list[SeedEvidence] = []
    for seed in seeds:
        supervised = scores.accuracy(seed, AblationCondition.SUPERVISED_LL)
        lpl = scores.accuracy(seed, AblationCondition.LPL)
        gap = _difference(supervised, lpl)
        evidence.append(SeedEvidence(seed, gap, None, None if gap is None else gap > 0))
    gaps = [item.accuracy_gap for item in evidence if item.accuracy_gap is not None]
    average = mean(gaps) if len(gaps) == len(seeds) else None
    return _verdict(
        "L4",
        "Supervised accuracy is higher in every seed and at most 10.6 points higher on average",
        tuple(evidence),
        average,
        _at_most(average, SUPERVISED_MAX_GAP),
    )


def judge_claims(rows: Sequence[FinalRow]) -> tuple[Verdict, ...]:
    scores = Scores({(row.condition, row.seed): row for row in rows})
    return (
        _l1(scores, EXPECTED_SEEDS),
        _ablation(scores, AblationCondition.PRED_OFF, "L2"),
        _ablation(scores, AblationCondition.HEBB_OFF, "L3a"),
        _ablation(scores, AblationCondition.DECORR_OFF, "L3b"),
        _l4(scores, EXPECTED_SEEDS),
    )


def _descriptive(rows: Sequence[FinalRow]) -> dict[str, object]:
    scores = Scores({(row.condition, row.seed): row for row in rows})
    results: dict[str, object] = {}
    for claim, condition, target in (
        ("L1q", AblationCondition.LPL, 0.632),
        ("L4q", AblationCondition.SUPERVISED_LL, 0.708),
    ):
        observed = [scores.accuracy(seed, condition) for seed in EXPECTED_SEEDS]
        values = [value for value in observed if value is not None]
        average = mean(values) if len(values) == len(EXPECTED_SEEDS) else None
        results[claim] = {"mean_accuracy": average, "target": target, "margin": 0.03}
    results["L2b"] = {
        seed: _difference(
            scores.accuracy(seed, AblationCondition.PRED_OFF),
            scores.accuracy(seed, AblationCondition.PIXELS),
        )
        for seed in EXPECTED_SEEDS
    }
    return results


def _write_summary(summaries: Sequence[SummaryRow], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("condition", "block", "metric", "seeds", "n", "mean", "sem"))
        for row in summaries:
            seeds = " ".join(str(seed) for seed in row.seeds)
            writer.writerow(
                (row.condition, row.block, row.metric, seeds, len(row.seeds), row.mean, row.sem)
            )


def _depth(axis: Axes, summaries: Sequence[SummaryRow], metric: Measure) -> None:
    for condition, (label, colour, marker) in PLOT_STYLES.items():
        defined = [
            (row.block, score, row.sem or 0.0)
            for row in summaries
            if row.condition == condition and row.metric == metric
            if (score := row.mean) is not None
        ]
        if not defined:
            continue
        blocks, scores, errors = zip(*defined, strict=True)
        if condition == AblationCondition.PIXELS:
            if metric == Measure.ACCURACY:
                axis.axhline(scores[0], color=colour, linestyle="--", label=label)
            continue
        primary = condition == AblationCondition.LPL
        axis.errorbar(
            blocks,
            scores,
            yerr=errors,
            color=colour,
            marker=marker,
            capsize=2,
            label=label,
            linewidth=2.8 if primary else 1.6,
            markersize=6 if primary else 4,
            zorder=4 if primary else 3,
        )
    axis.set(xlabel="VGG-11 block", xticks=BLOCKS)
    axis.grid(axis="y", color=slide_style.LIGHT_FILL)
    axis.set_axisbelow(True)


def _save_figure(summaries: Sequence[SummaryRow], output: Path) -> None:
    slide_style.apply_style()
    figure = Figure(figsize=(13, 5), layout="constrained")
    FigureCanvasAgg(figure)
    readout = figure.add_subplot(1, 3, 1)
    pr = figure.add_subplot(1, 3, 2)
    activity = figure.add_subplot(1, 3, 3)
    _depth(readout, summaries, Measure.ACCURACY)
    _depth(pr, summaries, Measure.PARTICIPATION_RATIO)
    _depth(activity, summaries, Measure.ACTIVITY)
    handles, labels = readout.get_legend_handles_labels()
    legend_by_label = dict(zip(labels, handles, strict=True))
    ordered_labels = [label for label, _, _ in PLOT_STYLES.values() if label in legend_by_label]
    ordered_handles = [legend_by_label[label] for label in ordered_labels]
    figure.legend(
        ordered_handles,
        ordered_labels,
        loc="outside lower center",
        ncol=7,
        fontsize=13,
        columnspacing=1.2,
        handlelength=1.6,
        frameon=False,
    )
    readout.set(ylabel="Linear probe accuracy")
    readout.yaxis.set_major_formatter(PercentFormatter(1))
    pr.set(ylabel="Participation ratio")
    activity.set(ylabel="Mean activity")
    figure.suptitle("STL-10 test results · seed mean ± SEM")
    slide_style.save_figure(figure, output, "stl10_summary")


def _source_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[3]
    if path.is_relative_to(repo_root):
        return path.relative_to(repo_root).as_posix()
    return str(path)


def render_report(rows: Sequence[FinalRow], output: Path) -> tuple[Verdict, ...]:
    summaries = summarize(rows)
    verdicts = judge_claims(rows)
    output.mkdir(parents=True, exist_ok=True)
    _write_summary(summaries, output / "summary.csv")
    _save_figure(summaries, output)
    report = {
        "expected_seeds": EXPECTED_SEEDS,
        "descriptive": _descriptive(rows),
        "sources": sorted({_source_path(row.source) for row in rows}),
        "verdicts": [asdict(verdict) for verdict in verdicts],
    }
    (output / "verdicts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return verdicts


def _completed_logs(root: Path) -> Iterable[Path]:
    for path in root.rglob("metrics.jsonl"):
        status = path.with_name("exit_code")
        if not status.exists() or status.read_text(encoding="utf-8").strip() == "0":
            yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metrics", type=Path, nargs="+", help="JSONL metrics files")
    source.add_argument(
        "--runs-dir", type=Path, help="Find metrics.jsonl files under this directory"
    )
    parser.add_argument("--out-dir", "--out", required=True, type=Path)
    args = parser.parse_args()
    paths = args.metrics if args.metrics else _completed_logs(args.runs_dir)
    render_report(read_final_rows(paths), args.out_dir)


if __name__ == "__main__":
    main()
