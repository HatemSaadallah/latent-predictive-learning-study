"""Background schematics: Oja and BCM, and representational collapse in SSL."""

from pathlib import Path

import numpy as np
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

ILLUSTRATION_SEED = 7
POINT_COUNT = 300
LTP_FILL = "#56B4E9"
LTD_FILL = "#BBBBBB"


OJA_RECT = (0.06, 0.14, 0.36, 0.66)


def oja_panel(fig: Figure, rect: tuple[float, float, float, float] = OJA_RECT) -> Axes:
    """Elongated input cloud; Oja's weight vector converges to its first principal axis."""
    panel = fig.add_axes(rect)
    rng = np.random.default_rng(ILLUSTRATION_SEED)
    angle = np.deg2rad(30)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    raw_points = rng.standard_normal((POINT_COUNT, 2)) * np.array([1.0, 0.3])
    points = raw_points @ rotation.T
    panel.scatter(points[:, 0], points[:, 1], s=8, color=MUTED, alpha=0.6)
    direction = rotation @ np.array([1.6, 0.0])
    panel.annotate(
        "",
        xy=(direction[0], direction[1]),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "-|>", "color": HEBBIAN, "lw": 3},
    )
    panel.text(
        direction[0] + 0.1, direction[1] + 0.1, "$w \\rightarrow$ PC1", color=HEBBIAN, fontsize=15
    )
    panel.set_xlim(-3, 3)
    panel.set_ylim(-2.2, 2.2)
    panel.set_aspect("equal")
    panel.set_xticks([])
    panel.set_yticks([])
    panel.set_xlabel("input $x_1$")
    panel.set_ylabel("input $x_2$")
    panel.set_title("Oja: $\\Delta w = \\eta\\, z\\,(x - z\\, w)$", fontsize=15)
    return panel


def _bcm_panel(fig: Figure) -> None:
    """phi(z, theta) = z (z - theta) for a low and a high sliding threshold."""
    panel = fig.add_axes((0.55, 0.14, 0.4, 0.66))
    activity = np.linspace(0, 3.2, 200)
    low_threshold = 1.2
    high_threshold = 2.0
    panel.axhline(0, color=NEUTRAL, lw=1)
    panel.plot(
        activity,
        activity * (activity - high_threshold),
        color=MUTED,
        lw=2.5,
        ls="--",
        label=f"after high activity ($\\theta_M$ = {high_threshold})",
    )
    phi_low = activity * (activity - low_threshold)
    panel.plot(activity, phi_low, color=NEUTRAL, lw=3, label=f"$\\theta_M$ = {low_threshold}")
    panel.fill_between(
        activity, 0, phi_low, where=activity > low_threshold, color=LTP_FILL, alpha=0.35
    )
    panel.fill_between(
        activity, 0, phi_low, where=activity < low_threshold, color=LTD_FILL, alpha=0.6
    )
    panel.text(2.45, 1.3, "LTP", fontsize=15, color="#0B5E8C", fontweight="bold")
    panel.text(0.35, -0.75, "LTD", fontsize=15, color=NEUTRAL, fontweight="bold")
    panel.annotate(
        "",
        xy=(high_threshold, 0.15),
        xytext=(low_threshold, 0.15),
        arrowprops={"arrowstyle": "-|>", "color": HEBBIAN, "lw": 2.5},
    )
    panel.text(1.6, 0.35, "threshold slides up", color=HEBBIAN, fontsize=12, ha="center")
    panel.set_xlabel("postsynaptic activity $z$")
    panel.set_ylabel("$\\phi(z, \\theta_M)$")
    panel.set_yticks([0])
    panel.set_xticks([])
    panel.set_ylim(-1.3, 3.3)
    panel.legend(frameon=False, fontsize=11, loc="upper left")
    panel.set_title("BCM: $\\Delta w_j = \\eta\\, x_j\\, \\phi(z, \\theta_M)$", fontsize=15)


def draw_hebbian_bcm(out_dir: Path) -> list[Path]:
    """Slide 4: Oja's rule finds PC1; BCM's sliding threshold separates LTD from LTP."""
    fig, ax = blank_canvas(13.0, 5.6)
    oja_panel(fig)
    _bcm_panel(fig)
    ax.text(
        0.3,
        5.25,
        "Plain Hebb ($\\Delta w = \\eta\\, x\\, z$) is unstable; Oja and BCM "
        "stabilise it in two different ways",
        fontsize=14,
    )
    ax.text(
        0.3,
        0.15,
        "Oja 1982; Bienenstock, Cooper & Munro 1982. Illustration with "
        "synthetic points, not data. $\\theta_M$ tracks recent activity, e.g. "
        "$E[z^2]$.",
        fontsize=11,
        color=MUTED,
    )
    return save_figure(fig, out_dir, "hebbian_bcm")


def _draw_views_pipeline(fig: Figure, ax: Axes) -> None:
    """Image -> two augmented views -> shared encoder -> two embeddings pulled together."""
    ax.add_patch(Rectangle((0.3, 2.6), 1.0, 1.0, fc=LIGHT_FILL, ec=NEUTRAL, lw=1.5))
    ax.plot(0.8, 3.1, marker="^", color=NEUTRAL, markersize=26)
    ax.text(0.8, 2.35, "image", ha="center", fontsize=12)
    for y_bottom, marker_size, label in ((3.7, 34, "view 1"), (1.5, 18, "view 2")):
        arrow(ax, (1.35, 3.1), (2.05, y_bottom + 0.45), width=1.5)
        ax.add_patch(Rectangle((2.1, y_bottom), 0.9, 0.9, fc=LIGHT_FILL, ec=NEUTRAL, lw=1.5))
        ax.plot(2.55, y_bottom + 0.45, marker="^", color=NEUTRAL, markersize=marker_size * 0.7)
        ax.text(2.55, y_bottom - 0.3, label, ha="center", fontsize=11)
        arrow(ax, (3.05, y_bottom + 0.45), (3.55, y_bottom + 0.45), width=1.5)
        rounded_box(ax, (3.6, y_bottom + 0.1), (0.9, 0.7), edge=NEUTRAL)
        ax.text(4.05, y_bottom + 0.45, "$f$", ha="center", va="center", fontsize=16)
        arrow(ax, (4.55, y_bottom + 0.45), (5.05, y_bottom + 0.45), width=1.5)
    ax.text(5.25, 4.15, "$z$", fontsize=17, va="center")
    ax.text(5.25, 1.95, "$z'$", fontsize=17, va="center")
    ax.text(4.05, 3.05, "shared\nweights", ha="center", va="center", fontsize=10, color=MUTED)
    arrow(ax, (5.4, 3.85), (5.4, 2.3), colour=PREDICTIVE, style="<|-|>", width=2.2)
    ax.text(5.55, 3.05, "make them\nagree", color=PREDICTIVE, fontsize=12, va="center")


def embedding_panel(
    fig: Figure, rect: tuple[float, float, float, float], title: str, kind: str
) -> None:
    """Synthetic embeddings of many images: a spread cloud, a point, or a line."""
    panel = fig.add_axes(rect)
    rng = np.random.default_rng(ILLUSTRATION_SEED)
    cloud = rng.standard_normal((120, 2))
    if kind == "collapsed":
        cloud = 0.03 * cloud
    elif kind == "line":
        cloud = np.column_stack([cloud[:, 0], 0.6 * cloud[:, 0] + 0.03 * cloud[:, 1]])
    panel.scatter(cloud[:, 0], cloud[:, 1], s=10, color=NEUTRAL, alpha=0.7)
    panel.set_xlim(-3, 3)
    panel.set_ylim(-3, 3)
    panel.set_xticks([])
    panel.set_yticks([])
    panel.set_aspect("equal")
    panel.set_title(title, fontsize=13)


def draw_ssl_collapse(out_dir: Path) -> list[Path]:
    """Slide 5: two-view SSL, its two collapse modes, and VICReg's three terms."""
    fig, ax = blank_canvas(13.0, 6.0)
    _draw_views_pipeline(fig, ax)
    embedding_panel(fig, (0.535, 0.3, 0.13, 0.42), "healthy", "spread")
    embedding_panel(fig, (0.69, 0.3, 0.13, 0.42), "complete\ncollapse", "collapsed")
    embedding_panel(fig, (0.845, 0.3, 0.13, 0.42), "dimensional\ncollapse", "line")
    ax.text(9.3, 5.4, "embeddings of many images", ha="center", fontsize=13, color=MUTED)
    ax.text(
        0.3,
        5.5,
        "Agreement alone has a trivial solution: a constant output.",
        fontsize=14,
        fontweight="bold",
    )
    coloured_line(
        fig,
        ax,
        (0.3, 0.55),
        [
            TextSegment("VICReg avoids it with three terms:  "),
            TextSegment("invariance", PREDICTIVE),
            TextSegment("  +  "),
            TextSegment("variance", HEBBIAN),
            TextSegment("  +  "),
            TextSegment("covariance", DECORRELATION),
            TextSegment("    (contrastive methods use negatives instead)", MUTED),
        ],
        size=14,
    )
    ax.text(
        0.3,
        0.12,
        "Chen et al. 2020 (SimCLR); Bardes et al. 2022 (VICReg); Jing et al. "
        "2022 (dimensional collapse). Synthetic points, not data.",
        fontsize=11,
        color=MUTED,
    )
    return save_figure(fig, out_dir, "ssl_collapse")
