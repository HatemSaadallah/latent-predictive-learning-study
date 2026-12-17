"""Background schematics for slides 2-3: ventral stream, temporal slowness, the swap protocol."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from neuroscience_project.slides.style import (
    LIGHT_FILL,
    MUTED,
    NEUTRAL,
    arrow,
    blank_canvas,
    rounded_box,
    save_figure,
)

# Two object identities used across the background figures (not LPL-term colours).
OBJECT_A = "#444444"
OBJECT_B = "#E69F00"
AREAS = ("V1", "V2", "V4", "IT")
ILLUSTRATION_SEED = 3


def _draw_hierarchy(ax: Axes) -> None:
    box_width = 1.15
    for index, area in enumerate(AREAS):
        x_left = 0.4 + 1.55 * index
        rounded_box(ax, (x_left, 3.6), (box_width, 0.8), edge=NEUTRAL, fill=LIGHT_FILL)
        ax.text(x_left + box_width / 2, 4.0, area, ha="center", va="center", fontsize=18)
        radius = 0.1 + 0.13 * index
        ax.add_patch(Circle((x_left + box_width / 2, 2.5), radius, fc="none", ec=MUTED, lw=1.5))
        if index < len(AREAS) - 1:
            arrow(ax, (x_left + box_width + 0.05, 4.0), (x_left + 1.5, 4.0), width=2)
    ax.text(3.1, 1.75, "receptive-field size grows", ha="center", fontsize=12, color=MUTED)
    arrow(ax, (0.5, 5.0), (6.1, 5.0), width=2.5)
    ax.text(3.3, 5.2, "selectivity and tolerance both increase", ha="center", fontsize=14)
    ax.text(3.3, 5.75, "Ventral visual stream", ha="center", fontsize=17, fontweight="bold")


def _manifold_panel(fig: Figure, rect: tuple[float, float, float, float], tangled: bool) -> None:
    panel = fig.add_axes(rect)
    phase = np.linspace(0, 2 * np.pi, 200)
    if tangled:
        curve_a = (np.cos(phase) + 0.6 * np.cos(3 * phase), np.sin(2 * phase))
        curve_b = (np.cos(phase + 0.9) + 0.6 * np.cos(3 * phase), np.sin(2 * phase + 1.3))
    else:
        curve_a = (-1.1 + 0.25 * np.cos(phase), 0.8 * np.sin(phase))
        curve_b = (1.1 + 0.25 * np.cos(phase), 0.8 * np.sin(phase))
        panel.plot([0, 0], [-1.3, 1.3], color=MUTED, ls="--", lw=1.5)
    panel.plot(*curve_a, color=OBJECT_A, lw=2.5, label="object A, all views")
    panel.plot(*curve_b, color=OBJECT_B, lw=2.5, label="object B, all views")
    panel.set_xlim(-1.9, 1.9)
    panel.set_ylim(-1.4, 1.4)
    panel.set_xticks([])
    panel.set_yticks([])
    panel.set_title("pixels / early areas: tangled" if tangled else "IT: untangled", fontsize=14)
    if not tangled:
        panel.text(0.08, -1.25, "linear\nreadout", color=MUTED, fontsize=11)
        panel.legend(
            loc="upper center", bbox_to_anchor=(-0.1, -0.05), ncol=2, frameon=False, fontsize=11
        )


def draw_ventral_stream(out_dir: Path) -> list[Path]:
    """Slide 2: V1 -> IT hierarchy and tangled vs untangled object manifolds."""
    fig, ax = blank_canvas(13.0, 6.3)
    _draw_hierarchy(ax)
    _manifold_panel(fig, (0.53, 0.3, 0.2, 0.55), tangled=True)
    _manifold_panel(fig, (0.77, 0.3, 0.2, 0.55), tangled=False)
    arrow(ax, (9.55, 3.5), (9.95, 3.5), width=2)
    ax.text(
        0.3,
        0.25,
        "DiCarlo & Cox 2007 (untangling); Rust & DiCarlo 2010 (selectivity and "
        "tolerance); Hung et al. 2005 (IT readout)",
        fontsize=11,
        color=MUTED,
    )
    return save_figure(fig, out_dir, "ventral_stream")


def _draw_frame(ax: Axes, x_left: float, y_bottom: float, step: int, is_object_a: bool) -> None:
    ax.add_patch(Rectangle((x_left, y_bottom), 1.2, 1.2, fc=LIGHT_FILL, ec=NEUTRAL, lw=1.5))
    centre = (x_left + 0.35 + 0.17 * (step % 3), y_bottom + 0.45 + 0.12 * (step % 2))
    marker = "^" if is_object_a else "o"
    colour = OBJECT_A if is_object_a else OBJECT_B
    size = 22 + 6 * (step % 3)
    ax.plot(*centre, marker=marker, color=colour, markersize=size, ls="none")


def draw_slowness(out_dir: Path) -> list[Path]:
    """Slide 3: pixels change fast, object identity changes slowly."""
    fig, ax = blank_canvas(12.0, 5.2)
    frame_count = 8
    switch_frame = 5
    for step in range(frame_count):
        _draw_frame(ax, 1.6 + 1.3 * step, 3.6, step, step < switch_frame)
    ax.text(0.2, 4.2, "frames", fontsize=14)
    rng = np.random.default_rng(ILLUSTRATION_SEED)
    times = 2.2 + 1.3 * np.arange(frame_count)
    pixel = 2.5 + 0.3 * np.clip(rng.standard_normal(frame_count), -2, 2)
    identity = np.where(np.arange(frame_count) < switch_frame, 1.4, 0.5)
    ax.plot(times, pixel, color=MUTED, marker="o", lw=2)
    ax.text(0.2, 2.5, "one pixel", fontsize=14, color=MUTED, va="center")
    ax.step(times, identity, where="mid", color=OBJECT_A, lw=3)
    ax.text(0.2, 0.95, "object identity", fontsize=14, color=OBJECT_A, va="center")
    arrow(ax, (times[0], 0.05), (times[-1] + 0.2, 0.05), colour=MUTED, width=1.2)
    ax.text(times[-1] + 0.2, 0.15, "time", fontsize=12, color=MUTED)
    ax.text(
        0.2,
        5.0,
        "Identity changes slowly, pixels change fast: slowness is a free "
        "teaching signal (Földiák 1991; Wiskott & Sejnowski 2002)",
        fontsize=12,
    )
    return save_figure(fig, out_dir, "slowness")


@dataclass(frozen=True)
class ScreenObject:
    """An object on the display, offset from the fixation point."""

    dx: float
    dy: float
    marker: str
    colour: str


PREFERRED = ScreenObject(0.0, 0.0, "^", OBJECT_A)
NON_PREFERRED = ScreenObject(0.0, 0.0, "o", OBJECT_B)


def _draw_screen(ax: Axes, corner: tuple[float, float], shown: ScreenObject) -> None:
    """A display with a fixation cross and one object."""
    x_left, y_bottom = corner
    ax.add_patch(Rectangle((x_left, y_bottom), 2.0, 1.4, fc="white", ec=NEUTRAL, lw=1.5))
    ax.plot(x_left + 1.0, y_bottom + 0.7, marker="+", color=MUTED, markersize=12, mew=2)
    position = (x_left + 1.0 + shown.dx, y_bottom + 0.7 + shown.dy)
    ax.plot(*position, marker=shown.marker, color=shown.colour, markersize=22, ls="none")


def draw_exposure_row(
    ax: Axes, y_bottom: float, title: str, before: ScreenObject, after: ScreenObject
) -> None:
    """One titled row: the display before a saccade, an arrow, the display after it."""
    ax.text(0.2, y_bottom + 1.65, title, fontsize=15, fontweight="bold")
    _draw_screen(ax, (0.3, y_bottom), before)
    arrow(ax, (2.45, y_bottom + 0.7), (3.65, y_bottom + 0.7), width=2)
    ax.text(3.05, y_bottom + 0.85, "saccade", ha="center", fontsize=12)
    _draw_screen(ax, (3.8, y_bottom), after)


def _draw_swap_result(fig: Figure) -> None:
    panel = fig.add_axes((0.62, 0.2, 0.33, 0.55))
    exposure = np.linspace(0, 1, 50)
    panel.plot(exposure, np.ones_like(exposure), color=MUTED, lw=3, label="non-swap position")
    panel.plot(exposure, 1 - 0.7 * exposure, color=OBJECT_B, lw=3, label="swap position")
    panel.set_ylim(0, 1.3)
    panel.set_xticks([])
    panel.set_yticks([])
    panel.set_xlabel("swap exposure (about 1 h)")
    panel.set_ylabel("IT selectivity  P − N")
    panel.set_title("Result (sketch, not data)", fontsize=14)
    panel.legend(frameon=False, fontsize=12, loc="lower left")


def draw_swap_protocol(out_dir: Path) -> list[Path]:
    """Slide 3: Li & DiCarlo's (2008) swap protocol and the qualitative result."""
    fig, ax = blank_canvas(13.0, 6.0)
    swap_side = ScreenObject(0.65, -0.3, PREFERRED.marker, PREFERRED.colour)
    normal_side = ScreenObject(-0.65, 0.3, PREFERRED.marker, PREFERRED.colour)
    draw_exposure_row(ax, 3.4, "Normal exposure (non-swap position)", normal_side, PREFERRED)
    draw_exposure_row(ax, 0.9, "Swap exposure (swap position)", swap_side, NON_PREFERRED)
    ax.text(
        4.8,
        0.55,
        "identity swapped\nduring the saccade",
        ha="center",
        va="top",
        fontsize=11,
        color=OBJECT_B,
    )
    ax.plot([], [], marker="^", color=OBJECT_A, ls="none", ms=12, label="P (preferred)")
    ax.plot([], [], marker="o", color=OBJECT_B, ls="none", ms=12, label="N (non-preferred)")
    ax.legend(loc="upper right", frameon=False, fontsize=12, bbox_to_anchor=(0.97, 0.99))
    ax.text(
        6.3,
        0.15,
        "After Li & DiCarlo 2008 (Science): no reward, no labels.",
        fontsize=11,
        color=MUTED,
    )
    _draw_swap_result(fig)
    return save_figure(fig, out_dir, "swap_protocol")
