"""Shared colours, fonts and drawing helpers for the talk schematics."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Okabe-Ito colours, chosen so the three LPL terms stay distinguishable for colour-blind
# viewers and after Zoom's video compression. One colour per term across every slide.
PREDICTIVE = "#0072B2"
HEBBIAN = "#D55E00"
DECORRELATION = "#009E73"
# LPL itself, in every results plot of ours (the paper draws it orange).
LPL_PINK = "#CC79A7"
NEUTRAL = "#333333"
MUTED = "#999999"
LIGHT_FILL = "#F2F2F2"

# Large type: the deck is read from a shared screen at reduced resolution.
BASE_FONT_SIZE = 15
EXPORT_DPI = 200
SVG_SUFFIX = ".svg"
PNG_SUFFIX = ".png"


@dataclass(frozen=True)
class TextSegment:
    """One piece of a multi-coloured line of text."""

    text: str
    colour: str = NEUTRAL


def apply_style() -> None:
    """Set the matplotlib defaults used by every schematic."""
    plt.rcParams.update(
        {
            "font.size": BASE_FONT_SIZE,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "path",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def blank_canvas(width: float, height: float) -> tuple[Figure, Axes]:
    """Return a figure with one axis spanning it, in data units 0..width x 0..height."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    return fig, ax


def save_figure(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    """Write the figure as SVG and PNG and close it; return the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for suffix in (SVG_SUFFIX, PNG_SUFFIX):
        path = out_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=EXPORT_DPI, facecolor="white")
        written.append(path)
    plt.close(fig)
    return written


def arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    colour: str = NEUTRAL,
    width: float = 2.0,
    style: str = "-|>",
    linestyle: str = "-",
    curve: float = 0.0,
) -> None:
    """Draw an arrow between two points in data coordinates."""
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=18,
        color=colour,
        linewidth=width,
        linestyle=linestyle,
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(patch)


def rounded_box(
    ax: Axes,
    corner: tuple[float, float],
    size: tuple[float, float],
    edge: str,
    fill: str = "white",
    linewidth: float = 2.0,
) -> None:
    """Draw a rounded rectangle with its lower-left corner at `corner`."""
    patch = FancyBboxPatch(
        corner,
        size[0],
        size[1],
        boxstyle="round,pad=0.02,rounding_size=0.12",
        edgecolor=edge,
        facecolor=fill,
        linewidth=linewidth,
    )
    ax.add_patch(patch)


def coloured_line(
    fig: Figure,
    ax: Axes,
    start: tuple[float, float],
    segments: Sequence[TextSegment],
    size: float = BASE_FONT_SIZE,
) -> None:
    """Write text segments left to right on one baseline, each in its own colour.

    Mathtext has no colour command, so each segment is placed after measuring the
    rendered width of the previous one.
    """
    renderer = fig.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    to_data = ax.transData.inverted()
    x_cursor, y_baseline = start
    for segment in segments:
        text = ax.text(
            x_cursor,
            y_baseline,
            segment.text,
            color=segment.colour,
            fontsize=size,
            va="baseline",
            ha="left",
        )
        extent = text.get_window_extent(renderer=renderer)
        right_edge = to_data.transform((extent.x1, extent.y0))
        x_cursor = float(right_edge[0])
