"""Export and plot recorded CIFAR-10 test probes for the Table S2 comparison."""

import argparse
import csv
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import MultipleLocator

from neuroscience_project.lpl.toy_figures import style_axes
from neuroscience_project.slides import style as slide_style

log = logging.getLogger(__name__)
EXPERIMENTS = Path("research/experiments")
CSV_NAME = "cifar10_comparison.csv"
FIGURE_STEM = "vicreg_vs_lpl"
BLOCKS = tuple(f"L{block}" for block in range(1, 9))
PIXELS = "pixels"
LOCAL_EVAL = ("lpl", "supervised", "random_init", PIXELS)
END_TO_END_EVAL = ("lpl_e2e", "supervised_e2e")
VICREG = "vgg11_vicreg_ll"
VICREG_TEST_METRICS = Path("table_s2/runs/test-eval-vicreg-val10k/metrics.jsonl")
VICREG_PROBE_FIT_SPLIT = "val_10k"
CONDITIONS = (*LOCAL_EVAL, *END_TO_END_EVAL, "contrastive", VICREG)
BAR_ORDER = ("supervised_e2e", "lpl_e2e", "contrastive", "lpl", VICREG)
VICREG_BROWN = "#8C564B"


@dataclass(frozen=True)
class PlotStyle:
    label: str
    colour: str
    marker: str
    paper_mean: float | None = None


# Halvagal & Zenke (2023), Table 1, CIFAR-10 LPL linear classification means.
STYLES = {
    "lpl": PlotStyle("LPL (local)", slide_style.LPL_PINK, "o", 59.4),
    # Brown: a colour no other condition has on the results slides.
    VICREG: PlotStyle("VICReg (local)", VICREG_BROWN, "s"),
    "contrastive": PlotStyle("Contrastive (local)", "#00866A", "^"),
    "lpl_e2e": PlotStyle("LPL (end-to-end)", "#8752A3", "D", 70.4),
    "supervised_e2e": PlotStyle("Supervised (end-to-end)", "#56616B", "P"),
}


@dataclass(frozen=True)
class TestProbe:
    condition: str
    seed: int
    accuracies_pct: tuple[float, ...]


@dataclass(frozen=True)
class Summary:
    values_by_seed: dict[int, float]
    mean_pct: float
    sem_pct: float | None


def read_probes(
    path: Path, conditions: tuple[str, ...], *, probe_fit_split: str | None = None
) -> list[TestProbe]:
    probes: list[TestProbe] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a metric object")
            condition = record.get("condition")
            if condition not in conditions or record.get("phase") is not None:
                continue
            if probe_fit_split is not None and record.get("probe_fit_split") != probe_fit_split:
                continue
            seed = record.get("seed")
            if type(seed) is not int or seed < 0:
                raise ValueError(f"{path}:{line_number}: invalid seed {seed!r}")
            blocks = (PIXELS,) if condition == PIXELS else BLOCKS
            accuracies: list[float] = []
            for block in blocks:
                key = f"test/probe_acc_{block.lower()}"
                accuracy = record.get(key)
                if (
                    not isinstance(accuracy, int | float)
                    or isinstance(accuracy, bool)
                    or not 0 <= accuracy <= 1
                ):
                    raise ValueError(f"{path}:{line_number}: invalid or missing {key}")
                accuracies.append(100 * accuracy)
            probes.append(TestProbe(condition, seed, tuple(accuracies)))
    return probes


def load_results(experiments: Path) -> dict[str, dict[str, Summary]]:
    convnet = experiments / "convnet" / "runs"
    probes = read_probes(convnet / "test-eval" / "metrics.jsonl", LOCAL_EVAL)
    probes += read_probes(convnet / "test-eval-s3" / "metrics.jsonl", LOCAL_EVAL)
    probes += read_probes(convnet / "test-eval-e2e" / "metrics.jsonl", END_TO_END_EVAL)
    contrastive = convnet / "test-eval-contrastive" / "metrics.jsonl"
    probes += read_probes(contrastive, ("contrastive",))
    probes += read_probes(
        experiments / VICREG_TEST_METRICS, (VICREG,), probe_fit_split=VICREG_PROBE_FIT_SPLIT
    )
    return {condition: summarize_condition(condition, probes) for condition in CONDITIONS}


def summarize_condition(condition: str, probes: list[TestProbe]) -> dict[str, Summary]:
    blocks = (PIXELS,) if condition == PIXELS else BLOCKS
    selected = sorted(
        (probe for probe in probes if probe.condition == condition), key=lambda p: p.seed
    )
    seeds = [probe.seed for probe in selected]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"expected unique test seeds for {condition}, got {seeds}")
    summaries: dict[str, Summary] = {}
    for index, block in enumerate(blocks):
        values = [probe.accuracies_pct[index] for probe in selected]
        sem = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        summaries[block] = Summary(dict(zip(seeds, values, strict=True)), mean(values), sem)
    return summaries


def write_csv(path: Path, results: dict[str, dict[str, Summary]]) -> None:
    rows = [row for blocks in results.values() for row in blocks.values()]
    all_seeds = sorted({seed for row in rows for seed in row.values_by_seed})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        seed_headers = [f"seed_{seed}_pct" for seed in all_seeds]
        writer.writerow(["condition", "block", "n_seeds", "mean_pct", "sem_pct", *seed_headers])
        for condition, blocks in results.items():
            label = "supervised_ll" if condition == "supervised" else condition
            for block, row in blocks.items():
                seed_values = [row.values_by_seed.get(seed) for seed in all_seeds]
                writer.writerow(
                    [label, block, len(row.values_by_seed), row.mean_pct, row.sem_pct, *seed_values]
                )


def plot_layers(ax: Axes, results: dict[str, dict[str, Summary]]) -> None:
    for condition, style in STYLES.items():
        rows = results[condition]
        means = [row.mean_pct for row in rows.values()]
        errors = [row.sem_pct or 0 for row in rows.values()]
        ax.errorbar(
            BLOCKS,
            means,
            yerr=errors,
            color=style.colour,
            marker=style.marker,
            label=style.label,
            linewidth=2.2,
            markersize=5,
            capsize=2,
        )
    style_axes(ax, "Convolutional block", "Test accuracy (%)")
    ax.set_ylim(25, 94)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_title("A   Layer-by-layer linear probes", loc="left", weight="bold", pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=11, borderaxespad=0.8)
    add_layer_notes(ax, results)


def add_layer_notes(ax: Axes, results: dict[str, dict[str, Summary]]) -> None:
    vicreg = results[VICREG]
    peak = max(vicreg, key=lambda block: vicreg[block].mean_pct)
    final = BLOCKS[-1]
    lpl = results["lpl"][final]
    note = f"VICReg peak {peak} {vicreg[peak].mean_pct:.1f}% → L8 {vicreg[final].mean_pct:.1f}%"
    vicreg_colour = STYLES[VICREG].colour
    lpl_colour = STYLES["lpl"].colour
    coords = ax.transAxes
    ax.text(0.98, 0.13, note, ha="right", transform=coords, color=vicreg_colour, fontsize=11)
    note = f"LPL L8 {lpl.mean_pct:.1f}% (n={len(lpl.values_by_seed)})"
    if {0, 1, 2} <= lpl.values_by_seed.keys():
        matched = mean(lpl.values_by_seed[seed] for seed in range(3))
        note += f"  ·  {matched:.1f}% (seeds 0–2)"
    ax.text(0.98, 0.07, note, ha="right", transform=coords, color=lpl_colour, fontsize=11)


def plot_final(ax: Axes, results: dict[str, dict[str, Summary]]) -> None:
    ink = slide_style.NEUTRAL
    for index, condition in enumerate(BAR_ORDER):
        row = results[condition][BLOCKS[-1]]
        style = STYLES[condition]
        ax.bar(index, row.mean_pct, width=0.68, color=style.colour, alpha=0.28)
        ax.errorbar(index, row.mean_pct, yerr=row.sem_pct, color=style.colour, capsize=4)
        count = len(row.values_by_seed)
        offsets = [index + 0.09 * (i - (count - 1) / 2) for i in range(count)]
        values = list(row.values_by_seed.values())
        ax.scatter(offsets, values, s=29, color=ink, zorder=4)
        ax.text(index, max(values) + 3, f"{row.mean_pct:.1f}%", ha="center", color=ink, fontsize=12)
        if style.paper_mean is not None:
            ax.plot(index + 0.25, style.paper_mean, "D", mfc="white", mec=ink, zorder=5)
    labels = [STYLES[condition].label.replace(" (", "\n(") for condition in BAR_ORDER]
    ax.set_xticks(range(len(labels)), labels, fontsize=10)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    style_axes(ax, "", "Test accuracy (%)")
    ax.set_title("B   Final block (L8)", loc="left", weight="bold", pad=12)


def render_figure(results: dict[str, dict[str, Summary]], out_dir: Path) -> list[Path]:
    slide_style.apply_style()
    fig, (layers, final) = plt.subplots(1, 2, figsize=(14.5, 6), width_ratios=(1.1, 1))
    plot_layers(layers, results)
    plot_final(final, results)
    fig.suptitle("CIFAR-10 linear classification", weight="bold", y=0.97, fontsize=19)
    note = (
        "Mean ± SEM across seeds.   ● Individual seed (B)   ◇ Halvagal & Zenke (2023), Table 1 (B)"
    )
    fig.text(0.5, 0.045, note, ha="center", color=slide_style.NEUTRAL, fontsize=11)
    fig.subplots_adjust(left=0.068, right=0.98, top=0.82, bottom=0.20, wspace=0.27)
    return slide_style.save_figure(fig, out_dir, FIGURE_STEM)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = load_results(args.experiments_dir)
    out_dir = args.out_dir or args.experiments_dir / "table_s2" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / CSV_NAME
    write_csv(csv_path, results)
    for path in [csv_path, *render_figure(results, out_dir)]:
        log.info("wrote %s", path)


if __name__ == "__main__":
    main()
