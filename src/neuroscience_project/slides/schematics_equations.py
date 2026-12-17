"""Equation images for the talk's math boxes, cropped tight so the deck can place them.

Mathtext has no colour command, so a coloured equation is a row of `TextSegment`s laid out by
`coloured_line`. Every equation follows the paper's notation
(research/papers/halvagal-zenke-2023-notes.md): z output, x input, z̄ and σ_z² the running mean
and variance, λ1 = 1 and λ2 = 10.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from neuroscience_project.slides.style import (
    DECORRELATION,
    EXPORT_DPI,
    HEBBIAN,
    NEUTRAL,
    PNG_SUFFIX,
    PREDICTIVE,
    SVG_SUFFIX,
    TextSegment,
    blank_canvas,
    coloured_line,
)

EQUATION_FONT_SIZE = 30
LINE_SPACING = 1.25
CROP_PAD_INCHES = 0.06


@dataclass(frozen=True)
class Equation:
    """One equation image: lines of coloured segments, top to bottom."""

    stem: str
    lines: tuple[tuple[TextSegment, ...], ...]
    size: float = EQUATION_FONT_SIZE


def _ink(text: str) -> TextSegment:
    return TextSegment(text, NEUTRAL)


SINGLE_NEURON = (
    _ink(r"$\frac{dW_j}{dt} = \eta\, x_j\, f'(a)\, [$"),
    TextSegment(r"$-\frac{dz}{dt}$", PREDICTIVE),
    _ink(r"$\ +\ $"),
    TextSegment(r"$\frac{\lambda}{\sigma_z^2}\,(z - \bar{z})$", HEBBIAN),
    _ink(r"$]$"),
)
BCM_RULE = (
    _ink(r"$\frac{dW_j}{dt} = \frac{\eta\lambda}{\sigma_z^2}\, x_j\, f'(a)\,(z - \Theta)$"),
)
THRESHOLD = (
    _ink(r"$\Theta(t) = $"),
    TextSegment(r"$\bar{z}$", HEBBIAN),
    _ink(r"$\ +\ $"),
    TextSegment(r"$\frac{\sigma_z^2}{\lambda}\,\frac{dz}{dt}$", PREDICTIVE),
)

# The single neuron's loss in expectation (stop-gradient: the predictive gradient is that of
# half the mean squared change), and its minimiser: a direction u and a length.
WHY_OBJECTIVE = (
    _ink(r"$\mathcal{L}(w) = $"),
    TextSegment(r"$\frac{1}{2}\langle(\Delta z)^2\rangle$", PREDICTIVE),
    TextSegment(r"$\ -\ \log\,\mathrm{Var}\,z$", HEBBIAN),
    _ink(r"$\ +\ \frac{\eta_w}{2}\,\|w\|^2$"),
)
WHY_DIRECTION = (
    _ink(r"$\Rightarrow\ w$ points along the $u$ with the least $($"),
    TextSegment(r"$c_u$", PREDICTIVE),
    _ink(r"$\ +\ \eta_w/2)\ /\ $"),
    TextSegment(r"$v_u$", HEBBIAN),
)
WHY_LENGTH = (
    _ink(r"$\Rightarrow\ \|w\|^2 = 1\ /\ ($"),
    TextSegment(r"$c_u$", PREDICTIVE),
    _ink(r"$\ +\ \eta_w/2)$"),
)

EQUATIONS: tuple[Equation, ...] = (
    Equation(
        "eq_lpl_objective",
        (
            (
                _ink(r"$\mathcal{L}_{\mathrm{LPL}} = $"),
                TextSegment(r"$\mathcal{L}_{\mathrm{pred}}$", PREDICTIVE),
                _ink(r"$\ +\ \lambda_1$"),
                TextSegment(r"$\mathcal{L}_{\mathrm{Hebb}}$", HEBBIAN),
                _ink(r"$\ +\ \lambda_2$"),
                TextSegment(r"$\mathcal{L}_{\mathrm{decorr}}$", DECORRELATION),
                _ink(r"$\ +\ \frac{\eta_w}{2}\,\|W\|^2$"),
            ),
        ),
        size=40,
    ),
    Equation("eq_why_works", (WHY_OBJECTIVE, WHY_DIRECTION, WHY_LENGTH)),
    Equation(
        "eq_term_pred",
        (
            (
                TextSegment(
                    r"$\mathcal{L}_{\mathrm{pred}} \propto "
                    r"\sum_i\, (z_i(t) - \mathrm{SG}[z_i(t-\Delta t)])^2$",
                    PREDICTIVE,
                ),
            ),
        ),
    ),
    Equation(
        "eq_term_hebb",
        (
            (
                TextSegment(
                    r"$\mathcal{L}_{\mathrm{Hebb}} = -\frac{1}{M}\sum_i\, \log \sigma_i^2$", HEBBIAN
                ),
            ),
        ),
    ),
    Equation(
        "eq_term_decorr",
        (
            (
                TextSegment(
                    r"$\mathcal{L}_{\mathrm{decorr}} = \frac{1}{M^2 - M}\sum_{i \neq k} C_{ik}^2$",
                    DECORRELATION,
                ),
            ),
        ),
    ),
    Equation("eq_bcm_threshold", (BCM_RULE, THRESHOLD)),
    Equation(
        "eq_derivation",
        (
            SINGLE_NEURON,
            (
                _ink(
                    r"$\quad = \frac{\eta\lambda}{\sigma_z^2}\, x_j\, f'(a)\,"
                    r"\left[ z - \bar{z} - \frac{\sigma_z^2}{\lambda}\frac{dz}{dt} \right]$"
                ),
            ),
            (_ink(r"$\quad = \frac{\eta\lambda}{\sigma_z^2}\, x_j\, f'(a)\,(z - \Theta)$"),),
            THRESHOLD,
        ),
        size=26,
    ),
    Equation(
        "eq_participation_ratio",
        ((_ink(r"$\mathrm{PR} = \frac{(\sum_k \mu_k)^2}{\sum_k \mu_k^2}$"),),),
    ),
)


def _save_cropped(fig: Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    # "tight" would keep the full-width (hidden) axes, so crop to the text's own extents.
    renderer = fig.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    extents = [text.get_window_extent(renderer=renderer) for text in fig.axes[0].texts]
    ink_inches = Bbox.union(extents).transformed(fig.dpi_scale_trans.inverted())
    crop = ink_inches.padded(CROP_PAD_INCHES)
    for suffix in (SVG_SUFFIX, PNG_SUFFIX):
        path = out_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=EXPORT_DPI, facecolor="white", bbox_inches=crop)
        written.append(path)
    plt.close(fig)
    return written


def draw_equation(equation: Equation, out_dir: Path) -> list[Path]:
    """Render one equation, line by line, and crop the image to its ink."""
    line_height = equation.size / 72 * 2.0 * LINE_SPACING
    height = line_height * len(equation.lines) + 0.4
    fig, ax = blank_canvas(16.0, height)
    for index, segments in enumerate(equation.lines):
        baseline = height - 0.2 - line_height * (index + 0.7)
        coloured_line(fig, ax, (0.1, baseline), segments, size=equation.size)
    return _save_cropped(fig, out_dir, equation.stem)


def draw_equations(out_dir: Path, equations: Sequence[Equation] = EQUATIONS) -> list[Path]:
    """Every math-box equation, as SVG and PNG."""
    written: list[Path] = []
    for equation in equations:
        written.extend(draw_equation(equation, out_dir))
    return written
