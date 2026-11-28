"""Schematics for slide 7: layer-local training of the deep net and the SFA/VICReg/LPL mapping."""

from dataclasses import dataclass
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from neuroscience_project.slides.style import (
    DECORRELATION,
    HEBBIAN,
    LIGHT_FILL,
    MUTED,
    NEUTRAL,
    PREDICTIVE,
    TextSegment,
    arrow,
    blank_canvas,
    coloured_line,
    rounded_box,
    save_figure,
)

# The VGG-11 conv stack has eight conv blocks; the paper reads out after each of them.
BLOCK_LABELS = ("block 1", "block 2", "block 8")
GRADIENT = "#CC79A7"
BLOCK_WIDTH = 1.5
BLOCK_HEIGHT = 1.0


@dataclass(frozen=True)
class NetworkRow:
    """Geometry of one row of blocks in the layer-local / end-to-end diagram."""

    y_centre: float
    block_xs: tuple[float, ...]
    dots_x: float


def _draw_input_pair(ax: Axes, y_centre: float) -> None:
    for offset, label in ((0.3, "$x(t-\\Delta t)$"), (-0.3, "$x(t)$")):
        ax.add_patch(
            Rectangle((0.35, y_centre + offset - 0.22), 0.44, 0.44, fc=LIGHT_FILL, ec=NEUTRAL)
        )
        ax.text(0.9, y_centre + offset, label, va="center", fontsize=12)


def _draw_blocks(ax: Axes, row: NetworkRow) -> None:
    bottom = row.y_centre - BLOCK_HEIGHT / 2
    for x_left, label in zip(row.block_xs, BLOCK_LABELS, strict=True):
        ax.add_patch(
            Rectangle((x_left, bottom), BLOCK_WIDTH, BLOCK_HEIGHT, fc="white", ec=NEUTRAL, lw=2)
        )
        ax.text(
            x_left + BLOCK_WIDTH / 2,
            row.y_centre,
            "conv+ReLU",
            ha="center",
            va="center",
            fontsize=12,
        )
        ax.text(
            x_left + BLOCK_WIDTH / 2, bottom - 0.25, label, ha="center", fontsize=12, color=MUTED
        )
    ax.text(row.dots_x, row.y_centre, "···", ha="center", va="center", fontsize=22)


def _forward_arrows(ax: Axes, row: NetworkRow, detached: bool) -> None:
    starts = [2.0] + [x + BLOCK_WIDTH for x in row.block_xs]
    ends = [*row.block_xs]
    middle = len(ends) - 1
    ends.insert(middle, row.dots_x - 0.35)
    starts.insert(middle + 1, row.dots_x + 0.35)
    for index, (start, end) in enumerate(zip(starts, ends, strict=False)):
        arrow(ax, (start + 0.05, row.y_centre), (end - 0.05, row.y_centre), width=1.8)
        if detached and index > 0:
            mid = (start + end) / 2
            ax.plot([mid, mid], [row.y_centre - 0.22, row.y_centre + 0.22], color=GRADIENT, lw=3)
            ax.text(
                mid,
                row.y_centre - 0.45,
                "stop\ngrad",
                ha="center",
                va="top",
                fontsize=10,
                color=GRADIENT,
            )


def _draw_layer_local_row(ax: Axes, row: NetworkRow) -> None:
    _draw_input_pair(ax, row.y_centre)
    _draw_blocks(ax, row)
    _forward_arrows(ax, row, detached=True)
    for x_left in row.block_xs:
        centre_x = x_left + BLOCK_WIDTH / 2
        top = row.y_centre + BLOCK_HEIGHT / 2
        arrow(ax, (centre_x, top + 0.05), (centre_x, top + 0.55), width=1.4)
        ax.text(centre_x + 0.08, top + 0.25, "GAP", fontsize=10, color=MUTED)
        rounded_box(ax, (x_left + 0.1, top + 0.6), (BLOCK_WIDTH - 0.2, 0.55), edge=NEUTRAL)
        ax.text(
            centre_x,
            top + 0.87,
            "$\\mathcal{L}^{(l)}_{LPL}(z^{(l)})$",
            ha="center",
            va="center",
            fontsize=13,
        )
        arrow(
            ax,
            (x_left + BLOCK_WIDTH - 0.05, top + 0.75),
            (x_left + BLOCK_WIDTH - 0.05, top - 0.15),
            colour=GRADIENT,
            linestyle="--",
            width=1.6,
            curve=-0.6,
        )


def _draw_end_to_end_row(ax: Axes, row: NetworkRow) -> None:
    _draw_input_pair(ax, row.y_centre)
    _draw_blocks(ax, row)
    _forward_arrows(ax, row, detached=False)
    last_right = row.block_xs[-1] + BLOCK_WIDTH
    arrow(ax, (last_right + 0.05, row.y_centre), (last_right + 0.5, row.y_centre), width=1.8)
    rounded_box(ax, (last_right + 0.55, row.y_centre - 0.28), (1.25, 0.56), edge=NEUTRAL)
    ax.text(last_right + 1.18, row.y_centre, "$\\mathcal{L}_{LPL}$", ha="center", va="center")
    arrow(
        ax,
        (last_right + 1.18, row.y_centre + 0.33),
        (row.block_xs[0] + 0.3, row.y_centre + BLOCK_HEIGHT / 2 + 0.05),
        colour=GRADIENT,
        linestyle="--",
        width=1.6,
        curve=0.06,
    )


def draw_layer_local(out_dir: Path) -> list[Path]:
    """Layer-local LPL (a loss at every block, no gradient between blocks) vs end-to-end."""
    fig, ax = blank_canvas(13.2, 7.2)
    ax.text(
        0.3,
        6.75,
        "Layer-local LPL (the paper's biologically plausible setting)",
        fontsize=17,
        fontweight="bold",
    )
    _draw_layer_local_row(ax, NetworkRow(4.5, (2.4, 5.0, 8.9), 7.6))
    ax.text(
        0.3,
        3.0,
        "End-to-end LPL (comparison only: needs backprop through all layers)",
        fontsize=15,
        color=MUTED,
        fontweight="bold",
    )
    _draw_end_to_end_row(ax, NetworkRow(1.6, (2.4, 5.0, 8.9), 7.6))
    ax.plot([], [], color=GRADIENT, ls="--", lw=1.6, label="gradient of the loss")
    ax.legend(loc="upper right", frameon=False, fontsize=12, bbox_to_anchor=(0.99, 0.99))
    ax.text(
        0.3,
        0.2,
        "$z^{(l)}$: global-average-pooled output of block $l$ (VGG-11 conv stack: 8 blocks, "
        "some with max-pool). Two augmentations of one image stand in for consecutive inputs.",
        fontsize=11,
        color=NEUTRAL,
    )
    return save_figure(fig, out_dir, "layer_local")


def _draw_threshold_equation(fig: Figure, ax: Axes) -> None:
    ax.text(0.3, 5.35, "LPL as a BCM-like rule (Eq. 2)", fontsize=14, color=MUTED)
    coloured_line(
        fig,
        ax,
        (0.3, 4.75),
        [
            TextSegment(
                "$\\frac{dW_j}{dt} = \\frac{\\eta\\lambda}{\\sigma_z^2}\\, x_j f'(a)\\,"
                "(z - \\Theta(t)),\\qquad \\Theta(t) = \\bar z$"
            ),
            TextSegment("$\\ +\\ \\frac{\\sigma_z^2}{\\lambda}\\frac{dz}{dt}$", PREDICTIVE),
        ],
        size=18,
    )
    ax.text(
        0.3,
        4.2,
        "Threshold: linear in the running mean $\\bar z$, shifted by the "
        "prediction term $dz/dt$; $1/\\sigma_z^2$ scales the learning rate.",
        fontsize=12,
        color=NEUTRAL,
    )


def _draw_mapping_rows(ax: Axes) -> None:
    columns = (0.3, 4.2, 8.1)
    headers = ("SFA (Wiskott & Sejnowski 2002)", "VICReg (Bardes et al. 2022)", "LPL")
    rows = (
        (PREDICTIVE, ("slowness", "invariance", "predictive term")),
        (HEBBIAN, ("unit variance", "variance", "Hebbian term")),
        (DECORRELATION, ("decorrelation", "covariance", "decorrelation term")),
    )
    for x_left, header in zip(columns, headers, strict=True):
        ax.text(x_left, 3.4, header, fontsize=14, fontweight="bold")
    ax.plot([0.3, 11.7], [3.25, 3.25], color=NEUTRAL, lw=1.2)
    for row_index, (colour, cells) in enumerate(rows):
        y_pos = 2.65 - 0.85 * row_index
        ax.add_patch(Rectangle((0.2, y_pos - 0.3), 11.6, 0.65, fc=colour, alpha=0.1, ec="none"))
        for x_left, cell in zip(columns, cells, strict=True):
            ax.text(x_left, y_pos, cell, fontsize=16, color=colour, va="center")


def draw_lpl_mapping(out_dir: Path) -> list[Path]:
    """Eq. 2 (BCM-like threshold) and the term-by-term match with SFA and VICReg."""
    fig, ax = blank_canvas(12.0, 5.8)
    _draw_threshold_equation(fig, ax)
    _draw_mapping_rows(ax)
    ax.text(
        0.3,
        0.2,
        "SFA: slowness objective with unit-variance and decorrelation "
        "constraints. VICReg: three loss terms on two views' embeddings.",
        fontsize=11,
        color=MUTED,
    )
    return save_figure(fig, out_dir, "lpl_mapping")
