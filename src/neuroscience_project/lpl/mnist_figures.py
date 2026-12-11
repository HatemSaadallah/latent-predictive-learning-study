"""Figures and the M1-M2 verdicts (plan §2.8) of the MNIST toy-digits run, from `results.npz`.

Writes into `--out`: `selectivity` (the notebook's `MNIST_selectivity_full`: location and digit
selectivity per rule and sequence, plus random weights; seed mean ± s.e.m. with every seed
drawn) and `weights` (the first seed's 56 × 56 weight maps, diverging around 0 as the
notebook). Writes `verdicts.json` next to `results.npz` and one `verdict/<id>` row to
`$RLAB_METRICS` (1 supported, 0 falsified; criteria that cannot be judged are left out).
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

from neuroscience_project.lpl.mnist_config import (
    RANDOM_KEY,
    AnalysisSettings,
    Condition,
    Sequence,
    load_mnist_config,
)
from neuroscience_project.lpl.mnist_run import RESULTS_FILE_NAME, ResultTable, load_result_table
from neuroscience_project.lpl.toy_figures import style_axes
from neuroscience_project.slides.style import (
    HEBBIAN,
    NEUTRAL,
    PREDICTIVE,
    apply_style,
    save_figure,
)
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

VERDICTS_FILE_NAME = "verdicts.json"
BAR_WIDTH = 0.35
WEIGHT_MAP = "RdBu"
CONDITION_LABELS = {
    Condition.LPL: "LPL",
    Condition.PRED_OFF: "Pred. off",
    Condition.OJA: "Oja",
}
SEQUENCE_LABELS = {
    Sequence.LOCATION: "Slow location",
    Sequence.DIGIT: "Slow digit",
}
# M2 is judged for the two rules that cannot see the order of frames.
ORDER_BLIND_CONDITIONS = (Condition.PRED_OFF, Condition.OJA)


class Verdict(StrEnum):
    SUPPORTED = "supported"
    FALSIFIED = "falsified"
    NOT_JUDGED = "not_judged"


@dataclass(frozen=True)
class CriterionResult:
    criterion: str
    verdict: Verdict
    detail: str


def _both_sequences(table: ResultTable) -> bool:
    return set(table.sequences) == set(Sequence)


def lpl_follows_slow_feature(table: ResultTable, analysis: AnalysisSettings) -> CriterionResult:
    """M1: in every seed and sequence, LPL prefers the slow feature, by the ratio and margin."""
    if Condition.LPL not in table.conditions or not _both_sequences(table):
        return CriterionResult("M1", Verdict.NOT_JUDGED, "needs LPL and both sequences")
    lpl = table.conditions.index(Condition.LPL)
    failures: list[str] = []
    for seed_index, seed in enumerate(table.seeds):
        for sequence_index, sequence in enumerate(table.sequences):
            location = table.location[seed_index, sequence_index, lpl]
            digit = table.digit[seed_index, sequence_index, lpl]
            random_location = table.random_location[seed_index]
            random_digit = table.random_digit[seed_index]
            if sequence is Sequence.LOCATION:
                slow, fast, random_slow = location, digit, random_location
            else:
                slow, fast, random_slow = digit, location, random_digit
            preferred = slow >= analysis.preference_ratio * fast
            above_random = slow >= random_slow + analysis.random_margin
            if not (preferred and above_random):
                failures.append(f"seed {seed} {sequence}: slow {slow:.3f}, fast {fast:.3f}")
    verdict = Verdict.FALSIFIED if failures else Verdict.SUPPORTED
    return CriterionResult("M1", verdict, "; ".join(failures) or "every seed and sequence")


def order_blind_rule_ignores_sequence(
    table: ResultTable, analysis: AnalysisSettings, condition: Condition, criterion: str
) -> CriterionResult:
    """M2: a rule without prediction learns the same feature under both sequences."""
    if condition not in table.conditions or not _both_sequences(table):
        return CriterionResult(criterion, Verdict.NOT_JUDGED, f"needs {condition}, both sequences")
    column = table.conditions.index(condition)
    by_location = table.sequences.index(Sequence.LOCATION)
    by_digit = table.sequences.index(Sequence.DIGIT)
    location_means = table.location[:, :, column].mean(axis=0)
    digit_means = table.digit[:, :, column].mean(axis=0)
    location_shift = abs(location_means[by_location] - location_means[by_digit])
    digit_shift = abs(digit_means[by_location] - digit_means[by_digit])
    prefers_location = location_means > digit_means
    same_preference = bool(prefers_location[by_location] == prefers_location[by_digit])
    tolerance = analysis.sequence_tolerance
    holds = location_shift <= tolerance and digit_shift <= tolerance and same_preference
    detail = (
        f"location shift {location_shift:.3f}, digit shift {digit_shift:.3f}, "
        f"same preferred feature: {same_preference}"
    )
    verdict = Verdict.SUPPORTED if holds else Verdict.FALSIFIED
    return CriterionResult(criterion, verdict, detail)


def judge(table: ResultTable, analysis: AnalysisSettings) -> list[CriterionResult]:
    results = [lpl_follows_slow_feature(table, analysis)]
    for suffix, condition in zip("ab", ORDER_BLIND_CONDITIONS, strict=True):
        results.append(order_blind_rule_ignores_sequence(table, analysis, condition, f"M2{suffix}"))
    return results


def _draw_bars(ax: Axes, offsets: numpy.ndarray, values: numpy.ndarray, colour: str) -> None:
    for offset, seeds in zip(offsets, values.T, strict=True):
        count = len(seeds)
        sem = seeds.std(ddof=1) / numpy.sqrt(count) if count > 1 else 0.0
        ax.bar(offset, seeds.mean(), BAR_WIDTH, yerr=sem, color=colour, capsize=3)
        spread = numpy.linspace(-0.09, 0.09, count) if count > 1 else 0.0
        ax.scatter(
            offset + spread, seeds, s=25, color=NEUTRAL, edgecolor="white", clip_on=False, zorder=3
        )


def _plot_sequence(ax: Axes, table: ResultTable, sequence_index: int) -> None:
    labels = [CONDITION_LABELS[condition] for condition in table.conditions] + ["Random"]
    positions = numpy.arange(len(labels))
    locations = numpy.column_stack((table.location[:, sequence_index, :], table.random_location))
    digits = numpy.column_stack((table.digit[:, sequence_index, :], table.random_digit))
    _draw_bars(ax, positions - BAR_WIDTH / 2, locations, PREDICTIVE)
    _draw_bars(ax, positions + BAR_WIDTH / 2, digits, HEBBIAN)
    ax.set_xticks(positions, labels)
    ax.set_title(SEQUENCE_LABELS[table.sequences[sequence_index]], weight="bold", pad=10)
    ax.tick_params(axis="x", length=0, pad=5)
    style_axes(ax, "", "")


def plot_selectivity(table: ResultTable, out_dir: Path) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(
        1, len(table.sequences), figsize=(8.5, 4.8), sharey=True, squeeze=False
    )
    panels = axes[0]
    for index, ax in enumerate(panels):
        _plot_sequence(ax, table, index)
    panels[0].set_ylabel("Selectivity")
    handles = [
        Patch(color=PREDICTIVE, label="Location"),
        Patch(color=HEBBIAN, label="Digit"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=2, frameon=False
    )
    note = f"Mean ± SEM across {len(table.seeds)} seeds · Dots show individual seeds"
    fig.text(0.5, 0.05, note, ha="center", color=NEUTRAL, fontsize=12)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.23, wspace=0.15)
    return save_figure(fig, out_dir, "selectivity")


def _draw_weights(ax: Axes, weights: numpy.ndarray, title: str) -> None:
    # TwoSlopeNorm needs vmin < 0 < vmax, which an all-positive map would break.
    lowest = min(float(weights.min()), -1e-12)
    highest = max(float(weights.max()), 1e-12)
    norm = TwoSlopeNorm(vmin=lowest, vcenter=0.0, vmax=highest)
    ax.imshow(weights, cmap=WEIGHT_MAP, norm=norm, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def plot_weights(table: ResultTable, out_dir: Path) -> list[Path]:
    rows = len(table.sequences)
    columns = len(table.conditions) + 1
    fig, axes = plt.subplots(rows, columns, figsize=(2.2 * columns, 2.4 * rows), squeeze=False)
    for sequence_index, sequence in enumerate(table.sequences):
        for condition_index, condition in enumerate(table.conditions):
            weights = table.weights[0, sequence_index, condition_index]
            title = f"{condition}, {sequence}"
            _draw_weights(axes[sequence_index, condition_index], weights, title)
        random_title = f"{RANDOM_KEY} (initial)"
        _draw_weights(axes[sequence_index, -1], table.random_weights[0], random_title)
    fig.suptitle(f"weights of seed {table.seeds[0]}", fontsize=10)
    return save_figure(fig, out_dir, "weights")


def record_verdicts(results: list[CriterionResult], run_dir: Path, step: int) -> None:
    rows = [asdict(result) for result in results]
    (run_dir / VERDICTS_FILE_NAME).write_text(json.dumps(rows, indent=2) + "\n")
    judged: dict[str, float] = {}
    for result in results:
        if result.verdict is not Verdict.NOT_JUDGED:
            judged[f"verdict/{result.criterion}"] = float(result.verdict is Verdict.SUPPORTED)
    with MetricsWriter() as writer:
        writer.log(step, **judged)
    for result in results:
        log.info("%s %s: %s", result.criterion, result.verdict, result.detail)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST toy-digits figures and verdicts.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_mnist_config(args.config)
    table = load_result_table(args.run_dir / RESULTS_FILE_NAME)
    steps = table.activities.shape[-1]
    record_verdicts(judge(table, config.analysis), args.run_dir, steps)
    apply_style()
    args.out.mkdir(parents=True, exist_ok=True)
    written = plot_selectivity(table, args.out) + plot_weights(table, args.out)
    log.info("figures: %s", ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
