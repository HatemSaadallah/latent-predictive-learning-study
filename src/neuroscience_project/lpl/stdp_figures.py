"""Figures and tables of the STDP experiment, from `stdp_curves.json` (stdp_measure).

Writes into the output folder:
- `fig6a_stdp_window`: the window of criterion S1 (Fig. 6a), one line per seed;
- `fig6_frequency`: Δw at Δt = ±offset against the pairing frequency (S2, erratum Fig. d);
- `fig6_initial_mean`: window-mean Δw against frequency for each initial mean (S3);
- `ed7_sigma2_windows`: the `long` grid's windows, one panel per initial σ², one line per
  initial mean, averaged over seeds (S3b, descriptive);
- `stdp_curves.csv` (one row per input of every simulation) and `stdp_verdicts.csv`.
"""

import argparse
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes

from neuroscience_project.lpl.stdp_config import StdpConfig, StdpGrid, load_stdp_config
from neuroscience_project.lpl.stdp_measure import (
    ALL_SEEDS,
    CURVES_FILE_NAME,
    StdpCurves,
    StdpWindow,
    change_near,
    find_window,
    window_mean,
)
from neuroscience_project.lpl.swap_figures import write_csv
from neuroscience_project.lpl.toy_figures import style_axes
from neuroscience_project.slides.style import (
    MUTED,
    NEUTRAL,
    PREDICTIVE,
    apply_style,
    save_figure,
)

log = logging.getLogger(__name__)

CURVES_CSV_NAME = "stdp_curves.csv"
VERDICTS_CSV_NAME = "stdp_verdicts.csv"
DELTA_T_LABEL = "Δt = t_post − t_pre (ms)"
CHANGE_LABEL = "Δw / w_init"
# The paper shades potentiation gray and depression purple-blue; the blue is the project's.
POTENTIATION_FILL = MUTED
DEPRESSION_FILL = PREDICTIVE
# Single-hue sequential ramp for ordered magnitudes (initial mean), light to dark.
SEQUENTIAL_MAP = "Blues"
SEQUENTIAL_RANGE = (0.35, 1.0)


def load_curves(path: Path) -> StdpCurves:
    return StdpCurves.model_validate_json(path.read_text())


def curve_rows(curves: StdpCurves) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for window in curves.windows:
        run = window.run
        absolute = window.absolute_change()
        relative = window.relative_change()
        for index, delta_t in enumerate(window.delta_t_ms):
            row: dict[str, str | float] = {
                "grid": run.grid.value,
                "seed": run.seed,
                "frequency_hz": run.frequency_hz,
                "interval_ms": run.interval_seconds * 1e3,
                "initial_mean": run.initial_mean,
                "initial_sigma2": run.initial_sigma2,
                "input": index,
                "delta_t_ms": delta_t,
                "w_final": window.final_weights[index],
                "dw_absolute": float(absolute[index]),
                "dw_relative": float(relative[index]),
            }
            rows.append(row)
    return rows


def verdict_rows(curves: StdpCurves) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for result in curves.results:
        seed = ALL_SEEDS if result.seed is None else result.seed
        row: dict[str, str | float] = {
            "criterion": result.criterion.value,
            "seed": seed,
            "verdict": result.verdict.value,
            "detail": result.detail,
        }
        rows.append(row)
    return rows


def sequential_colours(count: int) -> list[tuple[float, float, float, float]]:
    colour_map = plt.get_cmap(SEQUENTIAL_MAP)
    low, high = SEQUENTIAL_RANGE
    return [colour_map(level) for level in numpy.linspace(low, high, count)]


def shade_window(ax: Axes, window: StdpWindow) -> None:
    """Fill potentiation and depression between the curve and zero, as the paper does."""
    offsets = numpy.asarray(window.delta_t_ms)
    change = window.relative_change()
    ax.fill_between(offsets, change, 0, where=change >= 0, color=POTENTIATION_FILL, alpha=0.5)
    ax.fill_between(offsets, change, 0, where=change < 0, color=DEPRESSION_FILL, alpha=0.35)


def plot_window(curves: StdpCurves, config: StdpConfig, out_dir: Path) -> list[Path]:
    """Fig. 6a: the S1 window in every seed (expected to overlap)."""
    selection = config.analysis.s1
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for index, seed in enumerate(config.seeds):
        window = find_window(
            curves.windows,
            selection.grid,
            seed,
            selection.frequency_hz,
            selection.initial_mean,
            selection.initial_sigma2,
        )
        if index == 0:
            shade_window(ax, window)
        ax.plot(window.delta_t_ms, window.relative_change(), color=NEUTRAL, linewidth=2)
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(ax, DELTA_T_LABEL, CHANGE_LABEL)
    seeds = ", ".join(str(seed) for seed in config.seeds)
    ax.set_title(
        f"STDP window, {selection.frequency_hz:g} Hz, σ² = {selection.initial_sigma2:g}, "
        f"mean {selection.initial_mean:g} (seeds {seeds})",
        fontsize=12,
    )
    return save_figure(fig, out_dir, "fig6a_stdp_window")


def offset_change_by_rate(
    curves: StdpCurves, config: StdpConfig, signed_offset_ms: float
) -> numpy.ndarray:
    """Δw of the input nearest the offset, seeds × frequencies, on the S2 grid."""
    selection = config.analysis.s2
    rates = config.grids[selection.grid].frequencies_hz
    rows = []
    for seed in config.seeds:
        row = []
        for rate in rates:
            window = find_window(
                curves.windows,
                selection.grid,
                seed,
                rate,
                selection.initial_mean,
                selection.initial_sigma2,
            )
            row.append(change_near(window, signed_offset_ms))
        rows.append(row)
    return numpy.asarray(rows)


def plot_frequency(curves: StdpCurves, config: StdpConfig, out_dir: Path) -> list[Path]:
    """S2: Δw of the inputs nearest ±offset against the pairing frequency."""
    selection = config.analysis.s2
    offset = config.analysis.pair_offset_ms
    rates = config.grids[selection.grid].frequencies_hz
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for signed_offset, colour in ((offset, MUTED), (-offset, NEUTRAL)):
        values = offset_change_by_rate(curves, config, signed_offset)
        label = f"Δt = {signed_offset:+g} ms"
        ax.plot(rates, values.mean(axis=0), "-o", color=colour, linewidth=2, label=label)
        ax.text(rates[-1], values[:, -1].mean(), f"  {label}", color=NEUTRAL, va="center")
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(ax, "pairing frequency ρ (Hz)", CHANGE_LABEL)
    ax.legend(frameon=False, fontsize=11)
    ax.set_title(f"Frequency dependence, mean {selection.initial_mean:g}", fontsize=12)
    return save_figure(fig, out_dir, "fig6_frequency")


def mean_change_by_rate(
    curves: StdpCurves, config: StdpConfig, initial_mean: float
) -> numpy.ndarray:
    """Window-mean Δw, seeds × frequencies, for one initial mean of the S3 grid."""
    selection = config.analysis.s3
    rates = config.grids[selection.grid].frequencies_hz
    rows = []
    for seed in config.seeds:
        row = []
        for rate in rates:
            window = find_window(
                curves.windows, selection.grid, seed, rate, initial_mean, selection.initial_sigma2
            )
            row.append(window_mean(window))
        rows.append(row)
    return numpy.asarray(rows)


def plot_initial_mean(curves: StdpCurves, config: StdpConfig, out_dir: Path) -> list[Path]:
    """S3: window-mean Δw against frequency, one line per initial mean (light = low)."""
    selection = config.analysis.s3
    grid = config.grids[selection.grid]
    means = sorted(grid.initial_means)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for initial_mean, colour in zip(means, sequential_colours(len(means)), strict=True):
        values = mean_change_by_rate(curves, config, initial_mean)
        label = f"initial mean {initial_mean:g}"
        ax.plot(grid.frequencies_hz, values.mean(axis=0), "-o", color=colour, label=label)
    ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
    style_axes(ax, "pairing frequency ρ (Hz)", f"window-mean {CHANGE_LABEL}")
    ax.legend(frameon=False, fontsize=11)
    ax.set_title(f"Initial-mean dependence, σ² = {selection.initial_sigma2:g}", fontsize=12)
    return save_figure(fig, out_dir, "fig6_initial_mean")


def seed_mean_window(windows: list[StdpWindow]) -> numpy.ndarray:
    return numpy.mean([window.relative_change() for window in windows], axis=0)


def plot_sigma2_windows(curves: StdpCurves, config: StdpConfig, out_dir: Path) -> list[Path]:
    """ED Fig. 7-style: one panel per initial σ², one line per initial mean (seed mean)."""
    grid = config.grids[StdpGrid.LONG]
    rate = grid.frequencies_hz[0]
    means = sorted(grid.initial_means)
    columns = 4
    rows = math.ceil(len(grid.initial_sigma2s) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(16, 4 * rows), sharex=True, squeeze=False, layout="constrained"
    )
    for ax, sigma2 in zip(axes.flat, grid.initial_sigma2s, strict=False):
        for initial_mean, colour in zip(means, sequential_colours(len(means)), strict=True):
            windows = [
                find_window(curves.windows, StdpGrid.LONG, seed, rate, initial_mean, sigma2)
                for seed in config.seeds
            ]
            label = f"mean {initial_mean:g}"
            ax.plot(windows[0].delta_t_ms, seed_mean_window(windows), color=colour, label=label)
        ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
        style_axes(ax, DELTA_T_LABEL, CHANGE_LABEL)
        ax.set_title(f"σ² = {sigma2:g}", fontsize=12)
    for ax in axes.flat[len(grid.initial_sigma2s) :]:
        ax.set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    return save_figure(fig, out_dir, "ed7_sigma2_windows")


def write_outputs(curves: StdpCurves, config: StdpConfig, out_dir: Path) -> list[Path]:
    apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / CURVES_CSV_NAME, curve_rows(curves))
    write_csv(out_dir / VERDICTS_CSV_NAME, verdict_rows(curves))
    written = [out_dir / CURVES_CSV_NAME, out_dir / VERDICTS_CSV_NAME]
    written += plot_window(curves, config, out_dir)
    written += plot_frequency(curves, config, out_dir)
    written += plot_initial_mean(curves, config, out_dir)
    written += plot_sigma2_windows(curves, config, out_dir)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="STDP figures, curves and verdict tables.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help=f"holds {CURVES_FILE_NAME}")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_stdp_config(args.config)
    curves = load_curves(args.run_dir / CURVES_FILE_NAME)
    for path in write_outputs(curves, config, args.out):
        log.info("wrote %s", path)


if __name__ == "__main__":
    main()
