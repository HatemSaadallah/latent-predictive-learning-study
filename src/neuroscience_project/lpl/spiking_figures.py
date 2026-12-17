"""Fig. 5d–h of the spiking network, its aggregates and the K1–K7 verdicts.

    uv run python -m neuroscience_project.lpl.spiking_figures \\
        --runs research/experiments/spiking/runs/*-s* \\
        --out research/experiments/spiking/figures
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from neuroscience_project.lpl.convnet_results import read_rows
from neuroscience_project.lpl.spiking_config import SpikingCondition
from neuroscience_project.lpl.spiking_measure import SpikingRecording, relative_selectivity
from neuroscience_project.lpl.spiking_results import (
    PARTICIPATION_RATIO,
    PER_SEED_METRICS,
    RATE,
    SELECTIVITY_P1,
    SELECTIVITY_P2,
    SpikingResults,
    load_spiking_results,
    per_seed_rows,
    verdicts,
)
from neuroscience_project.lpl.spiking_run import RECORDING_FILE_NAME
from neuroscience_project.lpl.swap_figures import write_csv
from neuroscience_project.lpl.swap_results import summary
from neuroscience_project.lpl.toy_figures import style_axes, title_block
from neuroscience_project.slides.style import (
    DECORRELATION,
    HEBBIAN,
    MUTED,
    NEUTRAL,
    PREDICTIVE,
    apply_style,
    save_figure,
)

log = logging.getLogger(__name__)

METRICS_FILE_NAME = "metrics.jsonl"
TALK_FIGURE_STEM = "spiking_talk"
LABELS = {
    SpikingCondition.LPL: "LPL",
    SpikingCondition.PRED_OFF: "Pred. off",
    SpikingCondition.HEBB_OFF: "Hebb. off",
    SpikingCondition.INHIB_OFF: "Inhib. off",
    SpikingCondition.INHIB_FIXED: "Inhib. fixed",
}
COLOURS = {
    SpikingCondition.LPL: NEUTRAL,
    SpikingCondition.PRED_OFF: PREDICTIVE,
    SpikingCondition.HEBB_OFF: HEBBIAN,
    SpikingCondition.INHIB_OFF: MUTED,
    SpikingCondition.INHIB_FIXED: DECORRELATION,
}
READOUT_LABELS = {
    "r2/p0": "P0",
    "r2/p1": "P1",
    "r2/p1_control": "P1 ctl",
    "r2/p2": "P2",
    "r2/p2_control": "P2 ctl",
}
SELECTIVITY_BINS = numpy.linspace(-1.0, 1.0, 21).tolist()
BAR_WIDTH = 0.38
RATE_DISPLAY_FLOOR_HZ = 1e-3


def draw_seed_bars(
    ax: Axes,
    positions: numpy.ndarray,
    per_seed: numpy.ndarray,
    colour: str,
    *,
    hatch: str = "",
    zero_floor: float | None = None,
) -> None:
    """One bar per column at the seed mean, with every seed's value as a dot on it."""
    defined = ~numpy.isnan(per_seed).all(axis=0)
    for position in positions[~defined]:
        ax.text(position, 0.04, "undef.", transform=ax.get_xaxis_transform(), ha="center")
    if not defined.any():
        return

    positions = positions[defined]
    per_seed = per_seed[:, defined]
    means = numpy.nanmean(per_seed, axis=0)
    if zero_floor is not None:
        for position in positions[(per_seed == 0.0).any(axis=0)]:
            ax.annotate(
                "0 Hz",
                (position, zero_floor),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
            )
        means = numpy.where(means == 0.0, zero_floor, means)
        per_seed = numpy.where(per_seed == 0.0, zero_floor, per_seed)
    ax.bar(
        positions, means, width=BAR_WIDTH, color=colour, edgecolor=colour, alpha=0.45, hatch=hatch
    )
    for seed_values in per_seed:
        ax.plot(positions, seed_values, "o", color=colour, markersize=4)


def draw_condition_metric(ax: Axes, results: SpikingResults, metrics: list[str]) -> None:
    """Each condition's metric(s) side by side; two metrics give two bars per condition."""
    offsets = (numpy.arange(len(metrics)) - (len(metrics) - 1) / 2) * BAR_WIDTH
    for index, condition in enumerate(SpikingCondition):
        for metric, offset in zip(metrics, offsets, strict=True):
            per_seed = results.values(condition, metric)[:, None]
            draw_seed_bars(
                ax,
                numpy.array([index + offset]),
                per_seed,
                COLOURS[condition],
                hatch="//" if metric == SELECTIVITY_P2 else "",
                zero_floor=RATE_DISPLAY_FLOOR_HZ if metric == RATE else None,
            )
    ax.set_xticks(range(len(SpikingCondition)), [LABELS[c] for c in SpikingCondition], rotation=30)


def draw_readout(ax: Axes, results: SpikingResults) -> None:
    names = list(READOUT_LABELS)
    per_seed = numpy.column_stack([results.values(SpikingCondition.LPL, name) for name in names])
    draw_seed_bars(ax, numpy.arange(len(names)), per_seed, COLOURS[SpikingCondition.LPL])
    ax.set_xticks(range(len(names)), list(READOUT_LABELS.values()), rotation=30)


def pooled_relative_selectivity(run_dirs: list[Path], condition: SpikingCondition) -> numpy.ndarray:
    """Every neuron's P2-against-P1 selectivity, pooled over the condition's seeds."""
    pooled: list[numpy.ndarray] = []
    for run_dir in run_dirs:
        recording_path = run_dir / RECORDING_FILE_NAME
        if not recording_path.is_file():
            continue
        rows = read_rows(run_dir / METRICS_FILE_NAME)
        if any(row["condition"] == condition for row in rows):
            recording = SpikingRecording.load(recording_path)
            pooled.append(relative_selectivity(recording.group_weights))
    return numpy.concatenate(pooled) if pooled else numpy.array([], dtype=float)


def draw_relative_selectivity(ax: Axes, run_dirs: list[Path]) -> None:
    for condition in (SpikingCondition.LPL, SpikingCondition.INHIB_OFF):
        pooled = pooled_relative_selectivity(run_dirs, condition)
        if not pooled.size:
            continue
        ax.hist(
            pooled,
            bins=SELECTIVITY_BINS,
            histtype="step",
            linewidth=2,
            color=COLOURS[condition],
            label=LABELS[condition],
        )
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, loc="upper center")


def build_figure(results: SpikingResults, run_dirs: list[Path]) -> Figure:
    apply_style()
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.2))
    draw_condition_metric(axes[0], results, [SELECTIVITY_P1, SELECTIVITY_P2])
    axes[0].axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(axes[0], "", "Selectivity vs control\n(P1 solid, P2 hatched)")
    axes[1].set_yscale("log")
    draw_condition_metric(axes[1], results, [RATE])
    style_axes(axes[1], "", "Excitatory firing rate (Hz)")
    draw_condition_metric(axes[2], results, [PARTICIPATION_RATIO])
    style_axes(axes[2], "", "Dimensionality (participation ratio)")
    draw_readout(axes[3], results)
    axes[3].axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(axes[3], "", "Linear readout R² (LPL)")
    draw_relative_selectivity(axes[4], run_dirs)
    style_axes(axes[4], "Relative selectivity\n(−1 = P1, +1 = P2)", "Neurons")
    seeds = len(results.seeds())
    title_block(
        fig,
        "Spiking network (Fig. 5d–h), the authors' simulator",
        f"last 100 s of 100 000 s; bars are means, dots the {seeds} seeds",
    )
    fig.subplots_adjust(top=0.8, bottom=0.24, left=0.07, right=0.99, wspace=0.34)
    return fig


def build_talk_figure(results: SpikingResults) -> Figure:
    """The talk's three-panel version: selectivity, firing rate and dimensionality only."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    draw_condition_metric(axes[0], results, [SELECTIVITY_P1, SELECTIVITY_P2])
    axes[0].axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(axes[0], "", "Selectivity\n(P1 solid, P2 hatched)")
    axes[1].set_yscale("log")
    draw_condition_metric(axes[1], results, [RATE])
    style_axes(axes[1], "", "Excitatory firing rate (Hz)")
    draw_condition_metric(axes[2], results, [PARTICIPATION_RATIO])
    style_axes(axes[2], "", "Dimensionality\n(participation ratio)")
    seeds = len(results.seeds())
    title_block(
        fig,
        "Spiking LPL network (Fig. 5), the authors' simulator",
        f"bars are means, dots the {seeds} seeds",
    )
    fig.subplots_adjust(top=0.8, bottom=0.26, left=0.1, right=0.96, wspace=0.42)
    return fig


def aggregate_rows(results: SpikingResults) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    metrics = sorted(set(results.metric_names()).union(PER_SEED_METRICS))
    for condition in SpikingCondition:
        for metric in metrics:
            values = results.values(condition, metric)
            defined = values[~numpy.isnan(values)]
            if defined.size > 1:
                stats = summary(defined)
            else:
                mean = float(defined[0]) if defined.size else float("nan")
                stats = dict(mean=mean, sd=numpy.nan, sem=numpy.nan, min=mean, max=mean)
                stats["n"] = defined.size
            rows.append({"condition": condition, "metric": metric, **stats})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Spiking-network figure, aggregates, verdicts.")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    results = load_spiking_results([run_dir / METRICS_FILE_NAME for run_dir in args.runs])
    judged = verdicts(results)
    for path in save_figure(build_figure(results, args.runs), args.out, "spiking_summary"):
        log.info("wrote %s", path)
    for path in save_figure(build_talk_figure(results), args.out, TALK_FIGURE_STEM):
        log.info("wrote %s", path)
    write_csv(args.out / "spiking_aggregates.csv", aggregate_rows(results))
    seed_rows: list[dict[str, str | float]] = [
        {name: str(value) for name, value in row.items()} for row in per_seed_rows(results)
    ]
    write_csv(args.out / "spiking_per_seed.csv", seed_rows)
    verdict_rows: list[dict[str, str | float]] = [
        {"criterion": v.criterion, "supported": str(v.supported), "detail": v.detail}
        for v in judged
    ]
    write_csv(args.out / "spiking_verdicts.csv", verdict_rows)
    for verdict in judged:
        outcome = "supported" if verdict.supported else "FALSIFIED"
        print(f"{verdict.criterion}: {outcome} ({verdict.detail})")


if __name__ == "__main__":
    main()
