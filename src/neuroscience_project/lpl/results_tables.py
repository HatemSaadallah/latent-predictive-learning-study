"""Reproduce the recorded-data aggregates that were transcribed into the results."""

import argparse
import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from pydantic import BaseModel, Field

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.shapes3d_figures import CONDITION_LABELS, Split, read_final_rows
from neuroscience_project.lpl.table_s2_figures import (
    BLOCKS,
    EXPERIMENTS,
    VICREG,
    Summary,
    load_results,
)

PROBE_CONDITIONS = (
    Condition.LPL_E2E,
    Condition.SUPERVISED_E2E,
    Condition.CONTRASTIVE,
    Condition.LPL,
    Condition.SUPERVISED,
)
PAPER_BLOCK_8 = ("70.4", "87.1 ± 0.2", "67.4", "59.4 ± 0.4", "81.7 ± 0.2")
SHAPES_SPLITS: tuple[Split, ...] = ("validation", "test")


class SpikingSeed(BaseModel):
    seed: int
    p1_selectivity: float = Field(alias="selectivity/p1_median")
    p2_selectivity: float = Field(alias="selectivity/p2_median")
    exc_rate: float = Field(alias="rate/exc_mean")
    participation_ratio: float
    p1_r2: float = Field(alias="r2/p1")
    p2_r2: float = Field(alias="r2/p2")
    p1_control: float = Field(alias="r2/p1_control")
    p2_control: float = Field(alias="r2/p2_control")
    selective_fraction: float


@dataclass(frozen=True)
class Check:
    criterion: str
    measure: str
    operator: str
    cutoff: float


@dataclass(frozen=True)
class Observation:
    seed: int
    observed: float
    reference: float | None
    value: float


def write_rows(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def sem(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    return stdev(values) / sqrt(len(values))


def decimals(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def e2e_summary(results: dict[str, dict[str, Summary]], path: Path) -> None:
    seed_columns = [f"seed_{seed}_pct" for seed in range(4)]
    header = ["condition", "block", "n_seeds", *seed_columns]
    header += ["mean_pct", "sem_pct", "sd_pct", "min_pct", "max_pct", "paper_table_1_pct"]
    rows = []
    for condition, paper in zip(PROBE_CONDITIONS, PAPER_BLOCK_8, strict=True):
        summary = results[condition]["L8"]
        values = [summary.values_by_seed[seed] for seed in range(4)]
        aggregate = [summary.mean_pct, summary.sem_pct, stdev(values), min(values), max(values)]
        rows.append([condition, "L8", len(values), *map(decimals, values + aggregate), paper])
    write_rows(path, header, rows)


def spiking_observations(lpl: SpikingSeed, inhib_off: SpikingSeed) -> dict[Check, Observation]:
    seed = lpl.seed
    return {
        Check("K1", "P1 selectivity", ">=", 0.2): Observation(
            seed, lpl.p1_selectivity, None, lpl.p1_selectivity
        ),
        Check("K1", "P2 selectivity", ">=", 0.2): Observation(
            seed, lpl.p2_selectivity, None, lpl.p2_selectivity
        ),
        Check("K4", "Inhib. off / LPL excitatory firing rate", ">=", 3): Observation(
            seed, inhib_off.exc_rate, lpl.exc_rate, inhib_off.exc_rate / lpl.exc_rate
        ),
        Check("K5", "Inhib. off / LPL participation ratio", "<=", 0.5): Observation(
            seed,
            inhib_off.participation_ratio,
            lpl.participation_ratio,
            inhib_off.participation_ratio / lpl.participation_ratio,
        ),
        Check("K6", "P1 R² minus shuffled control", ">=", 0.2): Observation(
            seed, lpl.p1_r2, lpl.p1_control, lpl.p1_r2 - lpl.p1_control
        ),
        Check("K6", "P2 R² minus shuffled control", ">=", 0.2): Observation(
            seed, lpl.p2_r2, lpl.p2_control, lpl.p2_r2 - lpl.p2_control
        ),
        Check("K7", "LPL minus Inhib. off selective fraction", ">", 0): Observation(
            seed,
            lpl.selective_fraction,
            inhib_off.selective_fraction,
            lpl.selective_fraction - inhib_off.selective_fraction,
        ),
    }


def read_spiking_checks(source: Path) -> dict[Check, list[Observation]]:
    lpl: dict[int, SpikingSeed] = {}
    inhib_off: dict[int, SpikingSeed] = {}
    with source.open(encoding="utf-8", newline="") as handle:
        for entry in csv.DictReader(handle):
            condition = entry["condition"]
            if condition in (Condition.LPL, "inhib_off"):
                row = SpikingSeed.model_validate(entry)
                group = lpl if condition == Condition.LPL else inhib_off
                if row.seed in group:
                    raise ValueError(f"{source}: duplicate {condition} seed {row.seed}")
                group[row.seed] = row
    if not lpl or lpl.keys() != inhib_off.keys():
        raise ValueError(f"{source}: LPL and Inhib. off need matching seeds")
    checks: dict[Check, list[Observation]] = {}
    for seed in sorted(lpl):
        for check, observation in spiking_observations(lpl[seed], inhib_off[seed]).items():
            checks.setdefault(check, []).append(observation)
    return checks


def spiking_margins(source: Path, output: Path) -> None:
    header = ["criterion", "measure", "operator", "cutoff", "min", "min_seed", "max", "max_seed"]
    header += ["closest_seed", "observed_at_closest", "reference_at_closest", "margin"]
    rows = []
    for check, observations in read_spiking_checks(source).items():
        low = min(observations, key=lambda observation: observation.value)
        high = max(observations, key=lambda observation: observation.value)
        closest = high if check.operator == "<=" else low
        margin = closest.value - check.cutoff
        if check.operator == "<=":
            margin = -margin
        criterion = [check.criterion, check.measure, check.operator, check.cutoff]
        spread = [decimals(low.value), low.seed, decimals(high.value), high.seed]
        evidence = [closest.seed, decimals(closest.observed), decimals(closest.reference)]
        rows.append([*criterion, *spread, *evidence, decimals(margin)])
    write_rows(output, header, rows)


def shapes3d_val_test(sources: list[Path], output: Path) -> None:
    seeds = range(4)
    header = [
        "split",
        "condition",
        "n_seeds",
        *(f"shape_s{seed}" for seed in seeds),
        "shape_mean",
        "shape_sem",
        *(f"km_s{seed}" for seed in seeds),
        "km_mean",
    ]
    rows = []
    for split in SHAPES_SPLITS:
        final_rows = read_final_rows(sources, split)
        for condition in CONDITION_LABELS:
            group = {row.seed: row for row in final_rows if row.condition == condition}
            if group.keys() != set(seeds):
                raise ValueError(f"{split} {condition}: expected Shapes3D seeds 0–3")
            accuracy = [group[seed].shape_linear_probe_accuracy for seed in seeds]
            disentanglement = [group[seed].disentanglement_score for seed in seeds]
            km_scores = [score for score in disentanglement if score is not None]
            shape = [*accuracy, mean(accuracy), sem(accuracy)]
            km = [*disentanglement, mean(km_scores) if km_scores else None]
            rows.append([split, condition, len(group), *map(decimals, shape + km)])
    write_rows(output, header, rows)


def vicreg_comparison(results: dict[str, dict[str, Summary]], output: Path) -> None:
    paired_seeds = range(3)
    header = [
        "block",
        *(f"vicreg_s{seed}_pct" for seed in paired_seeds),
        "vicreg_mean_n3_pct",
        "vicreg_sem_n3_pct",
        "vicreg_sd_n3_pct",
        *(f"lpl_s{seed}_pct" for seed in range(4)),
        "lpl_mean_n3_pct",
        "lpl_sem_n3_pct",
        "lpl_mean_n4_pct",
        "lpl_sem_n4_pct",
        *(f"lpl_minus_vicreg_s{seed}_pp" for seed in paired_seeds),
        "lpl_minus_vicreg_mean_pp",
        "lpl_minus_vicreg_sem_pp",
    ]
    rows = []
    for block in BLOCKS:
        vicreg = results[VICREG][block]
        lpl = results[Condition.LPL][block]
        vicreg_paired = [vicreg.values_by_seed[seed] for seed in paired_seeds]
        lpl_paired = [lpl.values_by_seed[seed] for seed in paired_seeds]
        gaps = [left - right for left, right in zip(lpl_paired, vicreg_paired, strict=True)]
        vicreg_stats = [vicreg.mean_pct, vicreg.sem_pct, stdev(vicreg_paired)]
        lpl_stats = [mean(lpl_paired), sem(lpl_paired), lpl.mean_pct, lpl.sem_pct]
        gap_stats = [*gaps, mean(gaps), sem(gaps)]
        lpl_values = [*lpl_paired, lpl.values_by_seed[3]]
        series = [*vicreg_paired, *vicreg_stats, *lpl_values, *lpl_stats, *gap_stats]
        rows.append([block, *map(decimals, series)])
    write_rows(output, header, rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=EXPERIMENTS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    experiments: Path = args.experiments
    output = args.out or experiments / "summary_tables"
    results = load_results(experiments)
    spiking = experiments / "spiking" / "figures" / "spiking_per_seed.csv"
    shapes = sorted((experiments / "shapes3d" / "runs").glob("*/metrics.jsonl"))
    output.mkdir(parents=True, exist_ok=True)
    e2e_summary(results, output / "e2e_contrastive_summary.csv")
    spiking_margins(spiking, output / "spiking_margins.csv")
    shapes3d_val_test(shapes, output / "shapes3d_val_test.csv")
    vicreg_comparison(results, output / "vicreg_val10k_vs_lpl.csv")


if __name__ == "__main__":
    main()
