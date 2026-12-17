"""Conv-net figures and tables (ED Fig. 9a–d equivalents, card r0016) from the recorded runs.

- `readout_by_layer`: test-set linear readout of every block per condition (ED Fig. 9b), the
  mean over seeds as a line and every seed as a dot, with the pixel and chance lines and the
  paper's digitized LPL curve.
- `collapse_diagnostics`: last-block participation ratio (ED 9c), mean activity by block
  (ED 9d) and the dead-unit fraction by block (not in the paper), all on the validation split.
- `training_curves`: block-8 validation-probe accuracy at each monitoring epoch.
- CSV tables of every plotted aggregate, so each number on a slide can be traced to its file.

Usage: uv run python -m neuroscience_project.lpl.convnet_figures --runs RUN [RUN ...] \
    --test-metrics TEST_METRICS --out DIR
"""

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.typing import LineStyleType

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_results import (
    BLOCKS,
    ConditionRuns,
    SeedSpread,
    load_results,
)
from neuroscience_project.lpl.toy_figure_data import load_paper_curve
from neuroscience_project.lpl.toy_figures import (
    PAPER_INK,
    PRIMARY_INK,
    SECONDARY_INK,
    style_axes,
    title_block,
)
from neuroscience_project.slides.style import (
    DECORRELATION,
    HEBBIAN,
    PREDICTIVE,
    apply_style,
    save_figure,
)

log = logging.getLogger(__name__)

DEFAULT_DIGITIZED = Path("research/papers/halvagal-zenke-2023-sources/digitized")
PAPER_LPL_READOUT_FILE = "edfig9b-lpl.json"
CHANCE = 0.10
PAPER_PIXELS = 0.359
LINE_WIDTH = 2.0
SEED_DOT_SIZE = 14
SEED_JITTER = 0.08


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    colour: str
    dash: LineStyleType


# Pred. off keeps the Hebbian term and Hebb. off the predictive one, so each takes the deck's
# colour of the term it keeps, and LPL keeps its toy-figure pink. Baselines are gray and dashed.
STYLE = {
    Condition.LPL: SeriesStyle("LPL", "#CC79A7", "-"),
    Condition.PRED_OFF: SeriesStyle("Pred. off", HEBBIAN, "-"),
    Condition.HEBB_OFF: SeriesStyle("Hebb. off", PREDICTIVE, "-"),
    Condition.DECORR_OFF: SeriesStyle("Decorr. off", DECORRELATION, "-"),
    Condition.LPL_SHUFFLED: SeriesStyle("LPL shuffled", "#7A4E8C", "--"),
    Condition.SUPERVISED: SeriesStyle("Supervised (layer-local)", "#666666", "--"),
    Condition.RANDOM_INIT: SeriesStyle("Random init", "#999999", ":"),
}
PLOTTED = tuple(STYLE)


def present(runs: dict[Condition, ConditionRuns], need_test: bool) -> list[Condition]:
    if need_test:
        return [condition for condition in PLOTTED if condition in runs and runs[condition].test]
    return [condition for condition in PLOTTED if condition in runs and runs[condition].final]


def draw_block_series(ax: Axes, spread: SeedSpread, style: SeriesStyle, offset: float) -> None:
    """The seed mean as a line over blocks, every seed as a dot slightly offset in x."""
    x = BLOCKS + offset
    for seed_values in spread.values:
        ax.scatter(x, seed_values, s=SEED_DOT_SIZE, color=style.colour, alpha=0.5, linewidths=0)
    ax.plot(x, spread.mean, color=style.colour, linestyle=style.dash, linewidth=LINE_WIDTH)


PIXEL_DASH: LineStyleType = (0, (5, 3))
CHANCE_DASH: LineStyleType = (0, (1, 3))


def reference_line(ax: Axes, level: float, dash: LineStyleType) -> None:
    ax.axhline(level, color=SECONDARY_INK, linewidth=1.2, linestyle=dash)


def legend_entries(conditions: list[Condition]) -> list[Line2D]:
    entries = [
        Line2D([], [], color=STYLE[c].colour, linestyle=STYLE[c].dash, linewidth=LINE_WIDTH)
        for c in conditions
    ]
    for entry, condition in zip(entries, conditions, strict=True):
        entry.set_label(STYLE[condition].label)
    return entries


def readout_legend(conditions: list[Condition], pixels: float | None) -> list[Line2D]:
    """Our conditions, the paper's curve, the seed dots and the two reference lines."""
    handles = legend_entries(conditions)
    marker = {"linestyle": "none", "marker": "o", "markersize": 6}
    paper_label = "Paper LPL (digitized)"
    handles.append(
        Line2D(
            [], [], markerfacecolor="none", markeredgecolor=PAPER_INK, label=paper_label, **marker
        )
    )
    handles.append(Line2D([], [], color=SECONDARY_INK, alpha=0.5, label="single seeds", **marker))
    if pixels is not None:
        pixel_label = f"pixels ({pixels:.3f})"
        handles.append(Line2D([], [], color=SECONDARY_INK, linestyle=PIXEL_DASH, label=pixel_label))
    handles.append(Line2D([], [], color=SECONDARY_INK, linestyle=CHANCE_DASH, label="chance"))
    return handles


def draw_readout(runs: dict[Condition, ConditionRuns], digitized: Path, out_dir: Path) -> None:
    conditions = present(runs, need_test=True)
    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.subplots_adjust(left=0.08, right=0.70, top=0.80, bottom=0.11)
    offsets = numpy.linspace(-SEED_JITTER, SEED_JITTER, len(conditions))
    for condition, offset in zip(conditions, offsets, strict=True):
        draw_block_series(ax, runs[condition].test_by_block(), STYLE[condition], offset)
    paper = load_paper_curve(digitized / PAPER_LPL_READOUT_FILE, "Paper LPL", -numpy.inf)
    ax.plot(
        paper.x,
        paper.curve,
        linestyle="none",
        marker="o",
        markersize=6,
        markerfacecolor="none",
        markeredgecolor=PAPER_INK,
    )
    pixels = None
    if Condition.PIXELS in runs:
        pixels = float(runs[Condition.PIXELS].test_pixels().mean[0])
        reference_line(ax, pixels, PIXEL_DASH)
    reference_line(ax, CHANCE, CHANCE_DASH)
    ax.set_xticks(BLOCKS)
    ax.set_ylim(0, 1)
    style_axes(ax, "block (layer)", "test linear-readout accuracy")
    handles = readout_legend(conditions, pixels)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.71, 0.45), frameon=False)
    seeds = max(len(runs[c].test) for c in conditions)
    subtitle = (
        f"layer-local VGG-11, 800 epochs; line = mean of {seeds} seeds, dots = seeds; "
        "probe fitted on the 10k validation split"
    )
    title_block(fig, "Linear readout by layer, CIFAR-10 test set", subtitle)
    save_figure(fig, out_dir, "readout_by_layer")


def representation(record: ConditionRuns, metric: str, on_test: bool) -> SeedSpread:
    """A representation measure per block, from the test record or the end-of-training rows."""
    if on_test:
        return record.test_by_block(metric)
    return record.final_by_block(metric)


def draw_dimensionality_bars(
    axis: Axes, runs: dict[Condition, ConditionRuns], conditions: list[Condition], on_test: bool
) -> None:
    for position, condition in enumerate(conditions):
        last = representation(runs[condition], "dim_pr", on_test).values[:, -1]
        style = STYLE[condition]
        defined = last[numpy.isfinite(last)]
        if defined.size:
            axis.bar(position, defined.mean(), color=style.colour, alpha=0.35)
            axis.scatter(numpy.full(defined.size, position), defined, color=style.colour, s=18)
        else:
            axis.text(
                position,
                0.5,
                "undefined\n(no variance)",
                ha="center",
                va="bottom",
                fontsize=9,
                color=SECONDARY_INK,
                rotation=90,
            )
    labels = [STYLE[c].label.split(" (")[0] for c in conditions]
    axis.set_xticks(range(len(conditions)), labels, rotation=35, ha="right")
    style_axes(axis, "", "participation ratio, block 8")
    axis.set_title("dimensionality (ED 9c)", color=PRIMARY_INK, fontsize=13)


def draw_block_panel(
    axis: Axes,
    runs: dict[Condition, ConditionRuns],
    conditions: list[Condition],
    metric: str,
    labels: tuple[str, str],
    on_test: bool,
) -> None:
    offsets = numpy.linspace(-SEED_JITTER, SEED_JITTER, len(conditions))
    for condition, offset in zip(conditions, offsets, strict=True):
        spread = representation(runs[condition], metric, on_test)
        draw_block_series(axis, spread, STYLE[condition], offset)
    axis.set_xticks(BLOCKS)
    style_axes(axis, "block (layer)", labels[0])
    axis.set_title(labels[1], color=PRIMARY_INK, fontsize=13)


def draw_collapse(runs: dict[Condition, ConditionRuns], out_dir: Path) -> None:
    conditions = [c for c in present(runs, need_test=False) if c is not Condition.SUPERVISED]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.25, wspace=0.28)
    pr_axis, activity_axis, dead_axis = axes
    # The paper's ED 9c-d come from eval.py on the test images; use them when recorded.
    on_test = all(runs[c].has_test("mean_act") for c in conditions)
    draw_dimensionality_bars(pr_axis, runs, conditions, on_test)
    activity_labels = ("mean activity", "activity by block (ED 9d)")
    draw_block_panel(activity_axis, runs, conditions, "mean_act", activity_labels, on_test)
    dead_labels = ("fraction of dead units", "dead units (not in paper)")
    draw_block_panel(dead_axis, runs, conditions, "dead_frac", dead_labels, on_test)
    # Activities are ReLU means, never negative; an exact 0 is clipped off the log axis.
    activity_axis.set_yscale("log", nonpositive="clip")
    dead_axis.set_ylim(-0.02, 1.02)
    legend = legend_entries(conditions)
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=len(conditions),
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    split = "test set, as the paper's eval.py" if on_test else "validation split after training"
    subtitle = f"{split}; PR per batch of 256; bars and lines = seed mean, dots = seeds"
    title_block(fig, "Two kinds of collapse", subtitle)
    save_figure(fig, out_dir, "collapse_diagnostics")


def draw_training(runs: dict[Condition, ConditionRuns], out_dir: Path) -> None:
    conditions = present(runs, need_test=False)
    conditions = [c for c in conditions if runs[c].monitoring and c is not Condition.RANDOM_INIT]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.subplots_adjust(left=0.08, right=0.64, top=0.80, bottom=0.12)
    for condition in conditions:
        epochs, spread = runs[condition].monitoring_curve("probe_acc_l8")
        style = STYLE[condition]
        for seed_values in spread.values:
            ax.plot(epochs, seed_values, color=style.colour, linewidth=0.7, alpha=0.35)
        ax.plot(epochs, spread.mean, color=style.colour, linestyle=style.dash, linewidth=2)
    style_axes(ax, "epoch", "block-8 probe accuracy (val 8k/2k)")
    ax.set_ylim(0, 1)
    fig.legend(
        handles=legend_entries(conditions),
        loc="center left",
        bbox_to_anchor=(0.66, 0.45),
        frameon=False,
    )
    title_block(
        fig,
        "Block-8 readout during training",
        "monitoring probe on the validation split only; thin lines = seeds",
    )
    save_figure(fig, out_dir, "training_curves")


def spread_rows(name: str, condition: Condition, spread: SeedSpread) -> list[list[object]]:
    rows: list[list[object]] = []
    for index, block in enumerate(BLOCKS[: spread.values.shape[1]]):
        column = spread.values[:, index]
        rows.append(
            [
                name,
                str(condition),
                int(block),
                len(column),
                *(
                    f"{statistic:.4f}"
                    for statistic in (
                        numpy.nanmean(column),
                        spread.sd[index],
                        spread.sem[index],
                        numpy.nanmin(column),
                        numpy.nanmax(column),
                    )
                ),
            ]
        )
    return rows


def write_tables(runs: dict[Condition, ConditionRuns], out_dir: Path) -> Path:
    path = out_dir / "convnet_aggregates.csv"
    header = ["metric", "condition", "block", "n_seeds", "mean", "sd", "sem", "min", "max"]
    rows: list[list[object]] = []
    for condition, record in sorted(runs.items()):
        if record.test and condition is Condition.PIXELS:
            rows += spread_rows("test/probe_acc_pixels", condition, record.test_pixels())
        elif record.test:
            rows += spread_rows("test/probe_acc", condition, record.test_by_block())
        for metric in ("dim_pr", "mean_act", "dead_frac"):
            if record.has_test(metric):
                rows += spread_rows(f"test/{metric}", condition, record.test_by_block(metric))
        if record.final and condition is not Condition.PIXELS:
            for metric in ("probe_acc", "dim_pr", "mean_act", "dead_frac", "invariance"):
                rows += spread_rows(f"final/{metric}", condition, record.final_by_block(metric))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the conv-net figures and tables.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--test-metrics", type=Path, nargs="*", default=[])
    parser.add_argument("--digitized", type=Path, default=DEFAULT_DIGITIZED)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    apply_style()
    runs = load_results(args.runs, args.test_metrics)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.test_metrics:
        draw_readout(runs, args.digitized, args.out)
    draw_collapse(runs, args.out)
    draw_training(runs, args.out)
    log.info("wrote %s", write_tables(runs, args.out))


if __name__ == "__main__":
    main()
