"""Schematics of the LPL rule: the three terms, the layer-local deep net and the term mapping."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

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

TERM_BOX_WIDTH = 6.9
TERM_BOX_HEIGHT = 1.55
# The drawing below Eq. 1 spans 0..7.6; the equation band sits above it.
EQUATION_BAND_BOTTOM = 6.75
CANVAS_HEIGHT = 8.6


def _draw_neuron(ax: Axes) -> None:
    """Inputs x_j converging on neuron i, with a neighbour k in the same layer."""
    input_ys = [2.3, 3.1, 3.9, 4.7]
    neuron_centre = (3.0, 3.55)
    neighbour_centre = (3.0, 1.45)
    for index, y_pos in enumerate(input_ys):
        ax.add_patch(Circle((0.8, y_pos), 0.2, facecolor=LIGHT_FILL, edgecolor=NEUTRAL, lw=1.5))
        arrow(ax, (1.0, y_pos), (2.45, neuron_centre[1] + 0.12 * (index - 1.5)), width=1.4)
        arrow(ax, (1.0, y_pos), (2.55, neighbour_centre[1]), colour=MUTED, width=0.8)
    ax.text(0.8, 5.15, "inputs $x_j$", ha="center")
    ax.text(1.75, 4.55, "$W_{ij}$", ha="center", fontsize=14)
    ax.add_patch(Circle(neuron_centre, 0.55, facecolor="white", edgecolor=NEUTRAL, lw=2.5))
    ax.text(*neuron_centre, "$z_i$", ha="center", va="center", fontsize=18)
    ax.add_patch(Circle(neighbour_centre, 0.42, facecolor="white", edgecolor=MUTED, lw=2))
    ax.text(*neighbour_centre, "$z_k$", ha="center", va="center", color=MUTED)
    ax.text(3.55, 1.2, "other neuron,\nsame layer", fontsize=12, color=MUTED, va="center")
    arrow(ax, (3.45, 1.85), (3.45, 3.02), colour=DECORRELATION, style="<|-|>", linestyle="--")
    ax.text(3.6, 2.2, "decorrelate", color=DECORRELATION, fontsize=12, va="center")
    ax.text(3.0, 4.35, "$z_i = f(\\sum_j W_{ij} x_j)$", ha="center", fontsize=13)


def _draw_trace(ax: Axes) -> None:
    """Activity of neuron i at consecutive time steps, and its running statistics."""
    left, base = 4.05, 3.0
    times = [left + 0.21 * step for step in range(7)]
    values = [0.25, 0.55, 0.35, 0.7, 0.45, 0.9, 1.05]
    ax.plot(times, [base + v for v in values], color=NEUTRAL, lw=1.5, marker="o", ms=4)
    ax.plot([times[0], times[-1]], [base + 0.6, base + 0.6], color=HEBBIAN, ls=":", lw=1.5)
    ax.text(times[-1] + 0.05, base + 0.5, "$\\bar z_i,\\ \\sigma_i^2$", color=HEBBIAN, fontsize=13)
    arrow(ax, (times[-2], base + values[-2]), (times[-1], base + values[-1]), PREDICTIVE)
    ax.text(
        times[3],
        base + 1.35,
        "$z(t-\\Delta t) \\rightarrow z(t)$",
        fontsize=12,
        color=PREDICTIVE,
        ha="center",
    )
    arrow(ax, (3.57, 3.55), (left - 0.08, 3.4), colour=NEUTRAL, width=1.2)


def _term_box(ax: Axes, y_pos: float, colour: str, lines: tuple[str, str, str]) -> None:
    """One coloured box: term name, what it does, and its loss."""
    rounded_box(ax, (6.0, y_pos), (TERM_BOX_WIDTH, TERM_BOX_HEIGHT), edge=colour, linewidth=2.5)
    ax.text(6.2, y_pos + 1.15, lines[0], color=colour, fontsize=16, fontweight="bold")
    ax.text(6.2, y_pos + 0.75, lines[1], fontsize=13)
    ax.text(6.2, y_pos + 0.2, lines[2], fontsize=15)


def _draw_terms(ax: Axes, failure_tags: bool) -> None:
    pred_tag = "  → learns invariant features" if failure_tags else ""
    hebb_tag = "  → prevents complete collapse" if failure_tags else ""
    decorr_tag = "  → prevents dimensional collapse" if failure_tags else ""
    _term_box(
        ax,
        5.0,
        PREDICTIVE,
        (
            "Predictive" + pred_tag,
            "pull the current output towards the previous one",
            "$\\mathcal{L}_{pred} \\propto \\sum_i\\, (z_i(t) - \\mathrm{SG}[z_i(t-\\Delta t)])^2$",
        ),
    )
    _term_box(
        ax,
        3.2,
        HEBBIAN,
        (
            "Hebbian" + hebb_tag,
            "keep each neuron's output variance up",
            "$\\mathcal{L}_{Hebb} = -\\frac{1}{M}\\sum_i\\, \\log \\sigma_i^2$",
        ),
    )
    _term_box(
        ax,
        1.4,
        DECORRELATION,
        (
            "Decorrelation" + decorr_tag,
            "neurons in a layer code different things (networks only)",
            "$\\mathcal{L}_{decorr} = \\frac{1}{M^2-M}\\sum_{i \\neq k} C_{ik}^2$",
        ),
    )


def _draw_objective(fig: Figure, ax: Axes) -> None:
    coloured_line(
        fig,
        ax,
        (6.2, 0.8),
        [
            TextSegment("$\\mathcal{L}_{LPL} = $"),
            TextSegment("$\\mathcal{L}_{pred}$", PREDICTIVE),
            TextSegment("$\\ +\\ \\lambda_1$"),
            TextSegment("$\\mathcal{L}_{Hebb}$", HEBBIAN),
            TextSegment("$\\ +\\ \\lambda_2$"),
            TextSegment("$\\mathcal{L}_{decorr}$", DECORRELATION),
            TextSegment("$\\quad (\\lambda_1 = 1,\\ \\lambda_2 = 10)$", MUTED),
        ],
        size=16,
    )
    ax.text(
        6.2,
        0.3,
        "SG = stop-gradient: no gradient flows into the past output.",
        fontsize=11,
        color=MUTED,
    )


def _draw_single_neuron_rule(fig: Figure, ax: Axes) -> None:
    # Eq. 1 is the talk's central equation, so it gets its own band across the top at a size
    # that stays legible over a shared screen.
    ax.text(
        0.3, EQUATION_BAND_BOTTOM + 1.0, "Single-neuron form (Eq. 1)", fontsize=15, color=NEUTRAL
    )
    coloured_line(
        fig,
        ax,
        (0.3, EQUATION_BAND_BOTTOM + 0.35),
        [
            TextSegment("$\\frac{dW_j}{dt} = \\eta\\, x_j\\, f'(a)\\, [$"),
            TextSegment("$-\\frac{dz}{dt}$", PREDICTIVE),
            TextSegment("$\\ +\\ $"),
            TextSegment("$\\frac{\\lambda}{\\sigma_z^2}(z - \\bar z)$", HEBBIAN),
            TextSegment("$]$"),
        ],
        size=32,
    )


def draw_lpl_rule(out_dir: Path, failure_tags: bool = False) -> list[Path]:
    """The LPL rule on one neuron, one colour per term.

    With `failure_tags`, each term is labelled with the failure it prevents (takeaway slide).
    """
    fig, ax = blank_canvas(13.2, CANVAS_HEIGHT)
    _draw_neuron(ax)
    _draw_trace(ax)
    _draw_terms(ax, failure_tags)
    _draw_objective(fig, ax)
    _draw_single_neuron_rule(fig, ax)
    ax.text(
        0.3,
        0.2,
        "Every quantity is local to the neuron or its layer:\n"
        "$x_j$, $z_i$, $z_i(t-\\Delta t)$, $\\bar z_i$, $\\sigma_i^2$, and neighbours' $z_k$.",
        fontsize=12,
        color=NEUTRAL,
    )
    stem = "lpl_rule_takeaways" if failure_tags else "lpl_rule"
    return save_figure(fig, out_dir, stem)
