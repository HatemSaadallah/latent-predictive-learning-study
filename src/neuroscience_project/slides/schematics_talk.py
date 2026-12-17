"""Schematics for the 16-slide talk: why Hebbian learning and view agreement fail on their own
(slide 4), how our reproduction measures a representation (slide 8), and the swap exposure
in one row (slide 12)."""

from pathlib import Path

from matplotlib.axes import Axes

from neuroscience_project.slides.schematics_background import (
    NON_PREFERRED,
    OBJECT_B,
    PREFERRED,
    ScreenObject,
    draw_exposure_row,
)
from neuroscience_project.slides.schematics_plasticity import embedding_panel, oja_panel
from neuroscience_project.slides.style import (
    HEBBIAN,
    LPL_PINK,
    MUTED,
    NEUTRAL,
    PREDICTIVE,
    arrow,
    blank_canvas,
    rounded_box,
    save_figure,
)

PIPELINE_BOX_WIDTH = 2.3
PIPELINE_BOX_HEIGHT = 1.3
PIPELINE_GAP = 0.55
PIPELINE_BOTTOM = 1.0
# Label, sub-label, edge colour: the one box that sees labels is drawn in the probe colour.
PIPELINE_STEPS: tuple[tuple[str, str, str], ...] = (
    ("two views\nof one image", "augmentations\nstand in for time", NEUTRAL),
    ("VGG-11 trained\nwith LPL", "one loss per block,\nno labels", LPL_PINK),
    ("frozen\nfeatures", "the network\nstops learning", NEUTRAL),
    ("linear probe", "labels used\nonly here", PREDICTIVE),
    ("readout\naccuracy", "test set,\nscored once", NEUTRAL),
)


def draw_why_fail(out_dir: Path) -> list[Path]:
    """Slide 4: Oja follows the largest variance; "make two views agree" collapses."""
    fig, ax = blank_canvas(13.0, 5.6)
    oja_panel(fig, (0.05, 0.16, 0.36, 0.6))
    ax.text(
        0.3,
        5.15,
        "Hebbian alone follows the largest variance",
        fontsize=17,
        fontweight="bold",
        color=HEBBIAN,
    )
    ax.text(0.3, 0.3, "PC1 may be noise, lighting or background, not identity", fontsize=14)
    embedding_panel(fig, (0.56, 0.24, 0.17, 0.46), "healthy", "spread")
    embedding_panel(fig, (0.79, 0.24, 0.17, 0.46), "collapsed", "collapsed")
    ax.text(
        7.0,
        5.15,
        '"Make two views agree" alone collapses',
        fontsize=17,
        fontweight="bold",
        color=PREDICTIVE,
    )
    ax.text(9.9, 4.35, "embeddings of many images", ha="center", fontsize=13, color=MUTED)
    ax.text(7.0, 0.3, "every image maps to one point: the views agree perfectly", fontsize=14)
    ax.plot([6.6, 6.6], [0.4, 5.4], color=MUTED, linewidth=1)
    return save_figure(fig, out_dir, "why_fail")


def _pipeline_step(ax: Axes, left: float, step: tuple[str, str, str]) -> None:
    label, sublabel, colour = step
    rounded_box(
        ax,
        (left, PIPELINE_BOTTOM),
        (PIPELINE_BOX_WIDTH, PIPELINE_BOX_HEIGHT),
        edge=colour,
        linewidth=3,
    )
    centre = left + PIPELINE_BOX_WIDTH / 2
    middle = PIPELINE_BOTTOM + PIPELINE_BOX_HEIGHT / 2
    ax.text(centre, middle, label, ha="center", va="center", fontsize=16, color=NEUTRAL)
    ax.text(
        centre, PIPELINE_BOTTOM - 0.15, sublabel, ha="center", va="top", fontsize=13, color=colour
    )


def draw_methods_pipeline(out_dir: Path) -> list[Path]:
    """Slide 8: self-supervised training, then a linear probe that alone sees the labels."""
    step_count = len(PIPELINE_STEPS)
    width = step_count * PIPELINE_BOX_WIDTH + (step_count - 1) * PIPELINE_GAP + 0.4
    fig, ax = blank_canvas(width, 2.55)
    for index, step in enumerate(PIPELINE_STEPS):
        left = 0.2 + index * (PIPELINE_BOX_WIDTH + PIPELINE_GAP)
        _pipeline_step(ax, left, step)
        if index < step_count - 1:
            arrow_y = PIPELINE_BOTTOM + PIPELINE_BOX_HEIGHT / 2
            start = (left + PIPELINE_BOX_WIDTH + 0.05, arrow_y)
            end = (left + PIPELINE_BOX_WIDTH + PIPELINE_GAP - 0.05, arrow_y)
            arrow(ax, start, end, width=2)
    return save_figure(fig, out_dir, "methods_pipeline")


def draw_swap_compact(out_dir: Path) -> list[Path]:
    """Slide 12: the swap exposure alone, small enough to sit beside our swap result."""
    fig, ax = blank_canvas(6.4, 2.75)
    swap_side = ScreenObject(0.65, -0.3, PREFERRED.marker, PREFERRED.colour)
    draw_exposure_row(ax, 0.55, "At the swap position", swap_side, NON_PREFERRED)
    ax.text(
        4.8,
        0.45,
        "object swapped during the saccade",
        ha="center",
        va="top",
        fontsize=12,
        color=OBJECT_B,
    )
    return save_figure(fig, out_dir, "swap_compact")
