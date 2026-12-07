"""Fig. 4b–c of the swap experiment, its aggregates and the W1–W4 verdicts.

    uv run python -m neuroscience_project.lpl.swap_figures \\
        --metrics research/experiments/swap/runs/swap-exposure/metrics.jsonl \\
        --out research/experiments/swap/figures

`--network STL-10` names the pretraining data in the figure title (default CIFAR-10).
"""

import argparse
import csv
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.typing import LineStyleType

from neuroscience_project.lpl.convnet_figures import SeriesStyle
from neuroscience_project.lpl.swap_config import CurveName, Rule
from neuroscience_project.lpl.swap_results import (
    SeedCurve,
    SwapResults,
    load_swap_results,
    summary,
    verdicts,
)
from neuroscience_project.lpl.toy_figure_data import Band, seed_spread
from neuroscience_project.lpl.toy_figures import PRIMARY_INK, SECONDARY_INK, style_axes, title_block
from neuroscience_project.slides.style import HEBBIAN, apply_style, save_figure

log = logging.getLogger(__name__)

LPL_COLOUR = "#CC79A7"
P_COLOUR = "#C0504D"
N_COLOUR = "#1F5A99"
RULE_STYLE = {
    Rule.LPL: SeriesStyle("LPL (paper's rule)", LPL_COLOUR, "-"),
    Rule.PRED_OFF: SeriesStyle("Pred. off (not in paper)", HEBBIAN, "--"),
}
PANEL_TITLES = {
    CurveName.SWAP: "Swap objects, swap position",
    CurveName.NONSWAP: "Swap objects, non-swap position",
    CurveName.CONTROL: "Control objects, swap position",
}
DEFAULT_NETWORK = "CIFAR-10"


def figure_title(network: str) -> str:
    """The figure's title, naming the data the stage-1 network was pretrained on."""
    return f"Swap exposure (Fig. 4b–c), {network} network"


def draw_band(
    ax: Axes,
    exposures: numpy.ndarray,
    per_seed: numpy.ndarray,
    colour: str,
    dash: LineStyleType,
) -> None:
    """Seed mean with a ± s.e.m. band (seeds are rows)."""
    spread = seed_spread(exposures, per_seed)
    low, high = spread.band(Band.SEM)
    ax.fill_between(exposures, low, high, color=colour, alpha=0.2, linewidth=0)
    ax.plot(exposures, spread.mean, color=colour, linestyle=dash, linewidth=2)


def draw_selectivity(ax: Axes, results: SwapResults, curve: CurveName) -> None:
    for rule in Rule:
        style = RULE_STYLE[rule]
        seed_curves = results.seed_curves(rule, curve)
        per_seed = numpy.stack([c.selectivity() for c in seed_curves])
        draw_band(ax, seed_curves[0].exposures, per_seed, style.colour, style.dash)
    ax.axhline(1.0, color=SECONDARY_INK, linewidth=1, linestyle=":")
    ax.set_ylim(0, 1.25)
    ax.set_title(PANEL_TITLES[curve], color=PRIMARY_INK, fontsize=12)
    style_axes(ax, "swap exposures", "object selectivity P − N (rel.)")


def draw_responses(ax: Axes, seed_curves: list[SeedCurve]) -> None:
    """Fig. 4c: P and N at the swap position, centred on their initial midpoint."""
    centred = [c.centred() for c in seed_curves]
    exposures = seed_curves[0].exposures
    draw_band(ax, exposures, numpy.stack([p for p, _ in centred]), P_COLOUR, "-")
    draw_band(ax, exposures, numpy.stack([n for _, n in centred]), N_COLOUR, "-")
    ax.axhline(0.0, color=SECONDARY_INK, linewidth=1, linestyle=":")
    # P starts at +0.5 and N at -0.5, so the band around 0 stays free for the key.
    handles = [
        Line2D([], [], color=P_COLOUR, linewidth=2, label="P, preferred"),
        Line2D([], [], color=N_COLOUR, linewidth=2, label="N, non-preferred"),
    ]
    ax.legend(handles=handles, loc="center right", frameon=False, fontsize=10)
    ax.set_title("Responses at the swap position (4c)", color=PRIMARY_INK, fontsize=12)
    style_axes(ax, "swap exposures", "response (rel. to initial P − N)")


def draw_figure(results: SwapResults, out_dir: Path, network: str = DEFAULT_NETWORK) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    for ax, curve in zip(axes[:3], CurveName, strict=True):
        draw_selectivity(ax, results, curve)
    draw_responses(axes[3], results.seed_curves(Rule.LPL, CurveName.SWAP))
    handles = [
        Line2D([], [], color=style.colour, linestyle=style.dash, linewidth=2, label=style.label)
        for style in RULE_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, ncol=2)
    seeds = len(results.seeds())
    title_block(
        fig,
        figure_title(network),
        f"dense outputs (512 units); mean ± s.e.m. over {seeds} seeds",
    )
    fig.subplots_adjust(top=0.78, bottom=0.13, left=0.05, right=0.99, wspace=0.3)
    return save_figure(fig, out_dir, "swap_selectivity")


def aggregate_rows(results: SwapResults) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    for rule in Rule:
        for curve in CurveName:
            stats = summary(results.final_selectivity(rule, curve))
            rows.append({"rule": rule, "metric": f"selectivity_end/{curve}", **stats})
    for name in sorted(next(iter(results.invariance.values()))):
        values = numpy.array([seed_metrics[name] for seed_metrics in results.invariance.values()])
        rows.append({"rule": "dense_stage", "metric": name, **summary(values)})
    return rows


def write_csv(path: Path, rows: list[dict[str, str | float]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Swap-experiment figure, aggregates, verdicts.")
    parser.add_argument("--metrics", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--network", default=DEFAULT_NETWORK, help="pretraining data, for the title"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    results = load_swap_results(args.metrics)
    for path in draw_figure(results, args.out, args.network):
        log.info("wrote %s", path)
    write_csv(args.out / "swap_aggregates.csv", aggregate_rows(results))
    judged = verdicts(results)
    verdict_rows: list[dict[str, str | float]] = [
        {"criterion": v.criterion, "supported": str(v.supported), "detail": v.detail}
        for v in judged
    ]
    write_csv(args.out / "swap_verdicts.csv", verdict_rows)
    for verdict in judged:
        outcome = "supported" if verdict.supported else "FALSIFIED"
        print(f"{verdict.criterion}: {outcome} ({verdict.detail})")


if __name__ == "__main__":
    main()
