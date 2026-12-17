"""Single-neuron figures (Fig. 2b, 2c, ED Fig. 8a, 8b) from a toy run, with the seed spread.

Each panel shows the mean over seeds as a 2 px line, every seed as a thin line under it, and
a shaded band whose type follows the paper's plotting code (s.d. for χ, SEM for activity;
notes §2.3). The paper's digitized curves are hollow gray markers, for a qualitative comparison.
Every figure also gets its table view as CSV.

Usage: uv run python -m neuroscience_project.lpl.toy_figures --run-dir RUN --out DIR
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.typing import LineStyleType

from neuroscience_project.lpl.toy_config import Rule
from neuroscience_project.lpl.toy_figure_data import (
    Band,
    Panel,
    PaperCurve,
    SeedSpread,
    ToyTrajectories,
    check_against_metrics,
    final_selectivity_sweep,
    load_paper_curve,
    time_course,
    write_paper_table,
    write_spread_table,
)
from neuroscience_project.lpl.toy_run import TRAJECTORIES_FILE_NAME
from neuroscience_project.slides.style import apply_style, save_figure

log = logging.getLogger(__name__)

DEFAULT_DIGITIZED = Path("research/papers/halvagal-zenke-2023-sources/digitized")
METRICS_FILE_NAME = "metrics.jsonl"

# Colours checked with the dataviz skill's validate_palette.py (light surface, all pairs) for
# each panel's three series. Hebbian-only and predictive-only reuse the talk's Hebbian and
# predictive colours (slides/style.py), so a rule keeps its colour across the deck.
RULE_COLOUR = {
    Rule.LPL: "#CC79A7",
    Rule.PRED_OFF: "#D55E00",
    Rule.HEBB_OFF: "#0072B2",
    Rule.OJA: "#F2A600",
}
RULE_LABEL = {
    Rule.LPL: "LPL",
    Rule.PRED_OFF: "Pred. off (Hebbian only)",
    Rule.HEBB_OFF: "Hebb. off (predictive only)",
    Rule.OJA: "Oja",
}
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRIDLINE = "#E7E7E7"
AXIS_LINE = "#C2C2C2"
UNJUDGED_FILL = "#F2F2F2"
PAPER_INK = "#333333"
BAND_ALPHA = 0.15
SEED_ALPHA = 0.3
SEED_WIDTH = 0.7
LINE_WIDTH = 2.0
# Line styles echo the paper's (dashed Oja, dotted Hebb. off) and keep lines that coincide
# visible; they are also the second channel next to colour.
RULE_DASH: dict[Rule, LineStyleType] = {
    Rule.LPL: "solid",
    Rule.PRED_OFF: "solid",
    Rule.HEBB_OFF: (0, (1.0, 1.5)),
    Rule.OJA: (0, (4.0, 2.5)),
}
# Paper readings are hollow gray markers, so they never pass for one of our lines.
PAPER_MARKER = {"LPL": "o", "Pred. off": "s"}
PAPER_MARKER_SIZE = 5.0
# Up to 1.0 so that a wide s.d. band (ED Fig. 8a, high noise) is not clipped.
SELECTIVITY_LIMITS = (-0.03, 1.0)

# Pred. off readings below σ_y = 0.754 trace legend text or lie under the LPL line
# (EVIDENCE.md §6), so only the readings from 0.754 up are drawn.
PAPER_PRED_OFF_MIN_SIGMA = 0.75
# The grid points the plan leaves unjudged (plan §2: σ_y 0.910 and 1.099; P 0.449-0.551),
# shaded out to halfway (geometric for σ_y) to the nearest judged points.
SIGMA_UNJUDGED = (0.829, 1.207)
CROSSOVER_UNJUDGED = (0.439, 0.561)
NOISE_AXIS_LABEL = "fast-feature noise $\\sigma_y$"
OVERLAP_NOTE = "$\\sigma_y$ < 0.9: the three rules coincide (LPL lies under them)"


@dataclass(frozen=True)
class SweepFigure:
    """One χ-vs-sweep panel: which runs, which axis, which paper curves."""

    panel: Panel
    stem: str
    title: str
    rules: tuple[Rule, ...]
    x_name: str
    x_label: str
    log_x: bool
    unjudged: tuple[float, float]
    paper_files: tuple[tuple[str, str], ...]
    note: str = ""


SWEEP_FIGURES = (
    SweepFigure(
        Panel.FIG2B,
        "fig2b_selectivity_vs_noise",
        "Fig. 2b: x-selectivity after training, P = 0",
        (Rule.PRED_OFF, Rule.LPL, Rule.OJA),
        "sigma_y",
        NOISE_AXIS_LABEL,
        True,
        SIGMA_UNJUDGED,
        (("LPL", "fig2b-lpl.json"), ("Pred. off", "fig2b-predoff-gray.json")),
        OVERLAP_NOTE,
    ),
    SweepFigure(
        Panel.ED8A,
        "ed8a_selectivity_vs_noise_crossover",
        "ED Fig. 8a: x-selectivity with 20% crossovers, P = 0.2",
        (Rule.PRED_OFF, Rule.LPL, Rule.OJA),
        "sigma_y",
        NOISE_AXIS_LABEL,
        True,
        SIGMA_UNJUDGED,
        (("LPL", "edfig8a-lpl.json"), ("Pred. off", "edfig8a-predoff-gray.json")),
        OVERLAP_NOTE,
    ),
    SweepFigure(
        Panel.ED8B,
        "ed8b_selectivity_vs_crossover",
        "ED Fig. 8b: LPL x-selectivity vs crossover probability, $\\sigma_y$ = 1",
        (Rule.LPL,),
        "crossover_probability",
        "crossover probability P",
        False,
        CROSSOVER_UNJUDGED,
        (("LPL", "edfig8b-lpl.json"),),
    ),
)


def style_axes(ax: Axes, x_label: str, y_label: str) -> None:
    """Recessive chrome: hairline gray grid and axes, secondary-ink ticks and titles."""
    ax.grid(axis="y", color=GRIDLINE, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_LINE)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=SECONDARY_INK, labelcolor=SECONDARY_INK)
    ax.set_xlabel(x_label, color=SECONDARY_INK)
    ax.set_ylabel(y_label, color=SECONDARY_INK)


def draw_spread(ax: Axes, spread: SeedSpread, rule: Rule, band: Band) -> None:
    """Every seed thin, the band as a wash, the mean as a 2 px line on top."""
    colour = RULE_COLOUR[rule]
    dash = RULE_DASH[rule]
    for seed_values in spread.per_seed:
        ax.plot(spread.x, seed_values, color=colour, linewidth=SEED_WIDTH, alpha=SEED_ALPHA)
    low, high = spread.band(band)
    ax.fill_between(spread.x, low, high, color=colour, alpha=BAND_ALPHA, linewidth=0)
    ax.plot(spread.x, spread.mean, color=colour, linewidth=LINE_WIDTH, linestyle=dash)


def draw_paper(ax: Axes, curve: PaperCurve, every: int = 1) -> None:
    ax.plot(
        curve.x,
        curve.curve,
        linestyle="none",
        marker=PAPER_MARKER[curve.label.removeprefix("Paper ")],
        markersize=PAPER_MARKER_SIZE,
        markerfacecolor="none",
        markeredgecolor=PAPER_INK,
        markeredgewidth=1.0,
        markevery=every,
    )


def legend_handles(rules: tuple[Rule, ...], paper: list[PaperCurve], band: Band) -> list:
    """Legend entries: our rules, the band and seed-line keys, then the paper's curves."""
    handles: list = [
        Line2D(
            [],
            [],
            color=RULE_COLOUR[rule],
            linewidth=LINE_WIDTH,
            linestyle=RULE_DASH[rule],
            label=RULE_LABEL[rule],
        )
        for rule in sorted(rules, key=list(Rule).index)
    ]
    handles.append(Patch(color=SECONDARY_INK, alpha=BAND_ALPHA * 2, label=f"mean ± {band}"))
    handles.append(Line2D([], [], color=SECONDARY_INK, linewidth=SEED_WIDTH, label="single seeds"))
    for curve in paper:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=PAPER_MARKER[curve.label.removeprefix("Paper ")],
                markersize=PAPER_MARKER_SIZE,
                markerfacecolor="none",
                markeredgecolor=PAPER_INK,
                label=f"{curve.label} (digitized)",
            )
        )
    return handles


def title_block(fig: Figure, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.97, title, color=PRIMARY_INK, fontsize=16, va="top", fontweight="bold")
    fig.text(0.01, 0.90, subtitle, color=SECONDARY_INK, fontsize=12, va="top")


def sweep_x_axis(trajectories: ToyTrajectories, spec: SweepFigure) -> numpy.ndarray:
    if spec.x_name == "sigma_y":
        return trajectories.sigma_y
    return trajectories.crossover_probability


def paper_curves(spec: SweepFigure, digitized: Path) -> list[PaperCurve]:
    curves: list[PaperCurve] = []
    for name, file_name in spec.paper_files:
        min_x = PAPER_PRED_OFF_MIN_SIGMA if name == "Pred. off" else -numpy.inf
        curves.append(load_paper_curve(digitized / file_name, f"Paper {name}", min_x))
    return curves


def draw_sweep(
    spec: SweepFigure, trajectories: ToyTrajectories, digitized: Path, out_dir: Path
) -> list[Path]:
    """Draw one χ sweep panel and write its tables; returns the written paths."""
    x_axis = sweep_x_axis(trajectories, spec)
    spreads = {
        rule.value: final_selectivity_sweep(trajectories, spec.panel, rule, x_axis)
        for rule in spec.rules
    }
    curves = paper_curves(spec, digitized)
    fig = Figure(figsize=(11.0, 5.2))
    ax = fig.add_axes((0.08, 0.14, 0.58, 0.70))
    ax.axvspan(*spec.unjudged, color=UNJUDGED_FILL, linewidth=0)
    for rule in spec.rules:
        draw_spread(ax, spreads[rule.value], rule, Band.SD)
    for curve in curves:
        draw_paper(ax, curve)
    if spec.log_x:
        ax.set_xscale("log")
    ax.set_ylim(*SELECTIVITY_LIMITS)
    style_axes(ax, spec.x_label, "x-selectivity χ")
    ax.text(0.02, 0.9, spec.note, transform=ax.transAxes, color=SECONDARY_INK, fontsize=12)
    handles = legend_handles(spec.rules, curves, Band.SD)
    handles.append(Patch(color=UNJUDGED_FILL, label="transition, not judged"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.68, 0.5), frameon=False)
    seeds = trajectories.seeds.size
    subtitle = f"mean ± 1 s.d. over {seeds} seeds (run r4); hollow markers: paper, digitized"
    title_block(fig, spec.title, subtitle)
    written = save_figure(fig, out_dir, spec.stem)
    table = out_dir / f"{spec.stem}.csv"
    write_spread_table(table, spec.x_name, spreads)
    paper_table = out_dir / f"{spec.stem}_paper.csv"
    write_paper_table(paper_table, spec.x_name, curves)
    return [*written, table, paper_table]


# Drawn in this order, so the dotted Hebb. off line lies on top of LPL where they coincide.
FIG2C_RULES = (Rule.PRED_OFF, Rule.LPL, Rule.HEBB_OFF)


def fig2c_spreads(trajectories: ToyTrajectories, values: numpy.ndarray) -> dict[str, SeedSpread]:
    spreads: dict[str, SeedSpread] = {}
    for rule in FIG2C_RULES:
        run = int(trajectories.run_indices(Panel.FIG2C, rule)[0])
        spreads[rule.value] = time_course(values, trajectories, run)
    return spreads


def draw_fig2c(trajectories: ToyTrajectories, digitized: Path, out_dir: Path) -> list[Path]:
    """Activity (the paper's panel, ± SEM) and χ (± s.d.) over training at σ_y = 1."""
    activity = fig2c_spreads(trajectories, trajectories.activity)
    selectivity = fig2c_spreads(trajectories, trajectories.selectivity)
    paper = load_paper_curve(digitized / "fig2c-lpl.json", "Paper LPL")
    fig = Figure(figsize=(16.0, 5.8))
    activity_ax = fig.add_axes((0.05, 0.13, 0.3, 0.64))
    selectivity_ax = fig.add_axes((0.41, 0.13, 0.3, 0.64))
    for rule in FIG2C_RULES:
        draw_spread(activity_ax, activity[rule.value], rule, Band.SEM)
        draw_spread(selectivity_ax, selectivity[rule.value], rule, Band.SD)
    draw_paper(activity_ax, paper, every=4)
    style_axes(activity_ax, "training step", "activity mean |z|")
    activity_ax.set_title("activity (paper's Fig. 2c), ± SEM", color=SECONDARY_INK, fontsize=13)
    style_axes(selectivity_ax, "training step", "x-selectivity χ")
    selectivity_ax.set_ylim(*SELECTIVITY_LIMITS)
    selectivity_ax.set_title(
        "χ over training (not in paper), ± s.d.", color=SECONDARY_INK, fontsize=13
    )
    handles = legend_handles(FIG2C_RULES, [paper], Band.SEM)
    handles[len(FIG2C_RULES)] = Patch(
        color=SECONDARY_INK, alpha=BAND_ALPHA * 2, label="mean ± SEM / ± s.d."
    )
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.73, 0.5), frameon=False)
    subtitle = (
        f"$\\sigma_y$ = 1, P = 0, {trajectories.seeds.size} seeds (run r4); "
        "χ ignores the scale of w, so it stays high after Hebb. off collapses"
    )
    title_block(fig, "Fig. 2c: activity and selectivity over training", subtitle)
    written = save_figure(fig, out_dir, "fig2c_activity_over_training")
    activity_table = out_dir / "fig2c_activity_over_training.csv"
    write_spread_table(activity_table, "step", activity)
    selectivity_table = out_dir / "fig2c_selectivity_over_training.csv"
    write_spread_table(selectivity_table, "step", selectivity)
    paper_table = out_dir / "fig2c_activity_over_training_paper.csv"
    write_paper_table(paper_table, "step", [paper])
    return [*written, activity_table, selectivity_table, paper_table]


def build_figures(run_dir: Path, digitized: Path, out_dir: Path) -> list[Path]:
    """Every single-neuron figure of one run; checks the npz against metrics.jsonl first."""
    trajectories = ToyTrajectories.load(run_dir / TRAJECTORIES_FILE_NAME)
    compared = check_against_metrics(trajectories, run_dir / METRICS_FILE_NAME)
    log.info("npz final χ matches metrics.jsonl for %d (seed, run) pairs", compared)
    apply_style()
    written = draw_fig2c(trajectories, digitized, out_dir)
    for spec in SWEEP_FIGURES:
        written.extend(draw_sweep(spec, trajectories, digitized, out_dir))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the single-neuron figures of a toy run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--digitized", type=Path, default=DEFAULT_DIGITIZED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for path in build_figures(args.run_dir, args.digitized, args.out):
        print(path)


if __name__ == "__main__":
    main()
