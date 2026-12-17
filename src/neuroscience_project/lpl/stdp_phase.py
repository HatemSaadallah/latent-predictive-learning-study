"""Post-hoc STDP phase diagram of the `long` grid (plan §1.12, Extension #1; D-P6).

Labels every (initial mean, initial σ²) cell with a plasticity regime (`stdp_regimes`) and
writes `stdp_phase_diagram.csv` and the two-panel figure `stdp_phase_diagram.{png,svg}`:
A, the regime map with the pre-registered S1 point marked; B, the σ² = 0.1 slice. Panel B is
also written on its own, larger, as `stdp_phase_slice.{png,svg}` for the main talk.
Descriptive only: no pre-registered criterion is judged here.

    python -m neuroscience_project.lpl.stdp_phase --metrics <metrics.jsonl> --out-dir <dir>
"""

import argparse
import logging
import math
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from neuroscience_project.lpl.stdp_figures import CHANGE_LABEL
from neuroscience_project.lpl.stdp_regimes import (
    NO_CHANGE_TOLERANCE,
    PhaseCell,
    Regime,
    aggregate_cells,
    cell_rows,
    load_long_rows,
)
from neuroscience_project.lpl.swap_figures import write_csv
from neuroscience_project.lpl.toy_figures import style_axes
from neuroscience_project.slides.style import LIGHT_FILL, MUTED, NEUTRAL, apply_style, save_figure

log = logging.getLogger(__name__)

S1_CELL = (20.0, 0.1)
HEBBIAN_REFERENCE_CELL = (12.0, 0.1)
SLICE_SIGMA2 = 0.1
SLICE_PAD_HZ = 1.0
BRACKET_HEIGHT = 0.86
CSV_NAME = "stdp_phase_diagram.csv"
FIGURE_STEM = "stdp_phase_diagram"
SLICE_FIGURE_STEM = "stdp_phase_slice"
MEAN_LABEL = "initial mean rate estimate (Hz)"
CAUSAL_LABEL = "causal band, Δt ∈ [+5, +20] ms"
ANTICAUSAL_LABEL = "anti-causal band, Δt ∈ [−40, −20] ms"
FIGURE_NOTE = "Post hoc, descriptive (plan §1.12). ρ = 10 Hz, I = 50 ms. Italic: a band at ±1."

# Okabe-Ito hues: warm for potentiation, blue for depression, light gray for no change.
REGIME_COLOURS: dict[Regime, str] = {
    Regime.CLASSIC_HEBBIAN: "#009E73",
    Regime.ALL_LTP: "#E69F00",
    Regime.ALL_LTD: "#56B4E9",
    Regime.ANTI_HEBBIAN: "#CC79A7",
    Regime.FLAT: LIGHT_FILL,
}
# Plain-English legend names; the CSV keeps the enum values, which other code reads.
REGIME_NAMES: dict[Regime, str] = {
    Regime.CLASSIC_HEBBIAN: "classic Hebbian",
    Regime.ALL_LTP: "all LTP",
    Regime.ALL_LTD: "all LTD",
    Regime.ANTI_HEBBIAN: "anti-Hebbian",
    Regime.FLAT: "no change",
}


def mark_cell(ax: Axes, position: tuple[int, int], label: str, line_style: str) -> None:
    column, row = position
    frame = Rectangle(
        (column - 0.5, row - 0.5),
        1,
        1,
        fill=False,
        linewidth=2.5,
        linestyle=line_style,
        edgecolor=NEUTRAL,
    )
    ax.add_patch(frame)
    # Keep both the callout and its leader in the gap between the cell text rows.
    ax.annotate(
        label,
        xy=(column, row + 0.5),
        xytext=(-12, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": NEUTRAL, "linewidth": 1.0},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": MUTED},
    )


def draw_cells(ax: Axes, cells: list[PhaseCell], means: list[float], sigmas: list[float]) -> None:
    regimes = list(Regime)
    codes = numpy.full((len(sigmas), len(means)), numpy.nan)
    for cell in cells:
        row = sigmas.index(cell.initial_sigma2)
        column = means.index(cell.initial_mean)
        codes[row, column] = regimes.index(cell.regime)
        text = f"{cell.causal:+.2f}\n{cell.anticausal:+.2f}"
        font_style = "italic" if cell.saturated else "normal"
        ax.text(column, row, text, ha="center", va="center", fontsize=7, fontstyle=font_style)
    colour_map = ListedColormap([REGIME_COLOURS[regime] for regime in regimes])
    masked = numpy.ma.masked_invalid(codes)
    top_code = len(regimes) - 0.5
    ax.imshow(masked, cmap=colour_map, vmin=-0.5, vmax=top_code, origin="lower", aspect="auto")


def plot_regime_map(ax: Axes, cells: list[PhaseCell]) -> None:
    means = sorted({cell.initial_mean for cell in cells})
    sigmas = sorted({cell.initial_sigma2 for cell in cells})
    draw_cells(ax, cells, means, sigmas)
    ax.set_xticks(range(len(means)), [f"{mean:g}" for mean in means])
    ax.set_yticks(range(len(sigmas)), [f"{sigma2:g}" for sigma2 in sigmas])
    ax.set_xlabel(MEAN_LABEL)
    ax.set_ylabel("initial variance estimate σ²")
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    marks = [
        (S1_CELL, "S1 (pre-registered): falsified", "solid"),
        (HEBBIAN_REFERENCE_CELL, "Fig. 6a-like", "dashed"),
    ]
    for (mean, sigma2), label, line_style in marks:
        if mean in means and sigma2 in sigmas:
            mark_cell(ax, (means.index(mean), sigmas.index(sigma2)), label, line_style)
    ax.set_title("A  Regime map (cell: causal / anti-causal Δw)", loc="left", fontsize=13)


def shade_regimes(ax: Axes, cells: list[PhaseCell]) -> None:
    centres = [cell.initial_mean for cell in cells]
    midpoints = [(left + right) / 2 for left, right in pairwise(centres)]
    lefts = [centres[0] - SLICE_PAD_HZ, *midpoints]
    rights = [*midpoints, centres[-1] + SLICE_PAD_HZ]
    for cell, left, right in zip(cells, lefts, rights, strict=True):
        ax.axvspan(left, right, color=REGIME_COLOURS[cell.regime], alpha=0.3, linewidth=0)
    ax.set_xlim(lefts[0], rights[-1])


def mark_sign_change(ax: Axes, cells: list[PhaseCell], font_size: float = 9) -> None:
    """Bracket the grid interval where the causal band changes sign; no interpolation."""
    axis_transform = ax.get_xaxis_transform()
    for left, right in pairwise(cells):
        if (left.causal > 0) == (right.causal > 0):
            continue
        ax.annotate(
            "",
            xy=(left.initial_mean, BRACKET_HEIGHT),
            xytext=(right.initial_mean, BRACKET_HEIGHT),
            xycoords=axis_transform,
            arrowprops={"arrowstyle": "<->", "color": NEUTRAL, "linewidth": 1.5},
        )
        interval = f"between {left.initial_mean:g} and {right.initial_mean:g} Hz"
        middle = (left.initial_mean + right.initial_mean) / 2
        label_height = BRACKET_HEIGHT + 0.03
        label = f"causal Δw changes sign\n{interval}"
        ax.text(
            middle, label_height, label, transform=axis_transform, ha="center", fontsize=font_size
        )


def plot_slice(ax: Axes, cells: list[PhaseCell], font_size: float = 10) -> None:
    slice_cells = [cell for cell in cells if math.isclose(cell.initial_sigma2, SLICE_SIGMA2)]
    if not slice_cells:
        raise ValueError(f"no cells at initial σ² = {SLICE_SIGMA2}")
    shade_regimes(ax, slice_cells)
    means = [cell.initial_mean for cell in slice_cells]
    causal = [cell.causal for cell in slice_cells]
    anticausal = [cell.anticausal for cell in slice_cells]
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    ax.plot(means, causal, "-o", color=NEUTRAL, label=CAUSAL_LABEL)
    ax.plot(means, anticausal, "--s", color=NEUTRAL, label=ANTICAUSAL_LABEL)
    mark_sign_change(ax, slice_cells, font_size=font_size - 1)
    style_axes(ax, MEAN_LABEL, f"{CHANGE_LABEL} (seed mean)")
    ax.legend(frameon=False, fontsize=font_size, loc="lower left")
    ax.set_title(f"B  Slice at σ² = {SLICE_SIGMA2:g}", loc="left", fontsize=13)


def render_figure(cells: list[PhaseCell], out_dir: Path) -> list[Path]:
    layout = {"width_ratios": [1.2, 1.0]}
    fig, (map_ax, slice_ax) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw=layout)
    plot_regime_map(map_ax, cells)
    plot_slice(slice_ax, cells)
    present_regimes = {cell.regime for cell in cells}
    regimes = [regime for regime in Regime if regime in present_regimes]
    handles = [Patch(facecolor=REGIME_COLOURS[regime], edgecolor=MUTED) for regime in regimes]
    names = [REGIME_NAMES[regime] for regime in regimes]
    fig.legend(
        handles,
        names,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=len(names),
        frameon=False,
        fontsize=11,
    )
    fig.text(0.99, 0.01, FIGURE_NOTE, ha="right", va="bottom", fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.2, wspace=0.25)
    return save_figure(fig, out_dir, FIGURE_STEM)


def mark_default(ax: Axes) -> None:
    """Point at the paper's default setting, the one our pre-registered S1 window failed at."""
    default_mean = S1_CELL[0]
    ax.axvline(default_mean, color=NEUTRAL, linewidth=1.2, linestyle=":")
    ax.text(
        default_mean + 0.4,
        0.5,
        f"default\n({default_mean:g} Hz)",
        transform=ax.get_xaxis_transform(),
        fontsize=12,
        color=NEUTRAL,
    )


def render_slice_figure(cells: list[PhaseCell], out_dir: Path) -> list[Path]:
    """Panel B alone, at slide size: the simplest view of the sign change."""
    fig, ax = plt.subplots(figsize=(11, 5.6))
    plot_slice(ax, cells, font_size=13)
    mark_default(ax)
    slice_regimes = [
        cell.regime for cell in cells if math.isclose(cell.initial_sigma2, SLICE_SIGMA2)
    ]
    shown = [regime for regime in Regime if regime in slice_regimes]
    shading = [Patch(facecolor=REGIME_COLOURS[regime], alpha=0.3) for regime in shown]
    fig.legend(
        shading,
        [REGIME_NAMES[regime] for regime in shown],
        loc="lower left",
        bbox_to_anchor=(0.1, 0.0),
        ncol=len(shown),
        frameon=False,
        fontsize=12,
    )
    ax.set_title(f"Initial variance estimate σ² = {SLICE_SIGMA2:g}", loc="left", fontsize=15)
    slice_count = sum(math.isclose(cell.initial_sigma2, SLICE_SIGMA2) for cell in cells)
    note = (
        f"Post hoc, descriptive: {slice_count} initial means from the {len(cells)}-setting "
        "sweep. ρ = 10 Hz."
    )
    fig.text(0.98, 0.93, note, ha="right", va="bottom", fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.9, bottom=0.22)
    return save_figure(fig, out_dir, SLICE_FIGURE_STEM)


def write_outputs(cells: list[PhaseCell], out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / CSV_NAME
    write_csv(csv_path, cell_rows(cells))
    return [csv_path, *render_figure(cells, out_dir), *render_slice_figure(cells, out_dir)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Post-hoc STDP regime map of the `long` grid.")
    parser.add_argument("--metrics", type=Path, required=True, help="an STDP run's metrics.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=NO_CHANGE_TOLERANCE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    cells = aggregate_cells(load_long_rows(args.metrics), args.tolerance)
    counts = {regime.value: sum(cell.regime is regime for cell in cells) for regime in Regime}
    log.info("%d cells; regimes %s", len(cells), counts)
    for path in write_outputs(cells, args.out_dir):
        log.info("wrote %s", path)


if __name__ == "__main__":
    main()
