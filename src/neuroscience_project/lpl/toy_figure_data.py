"""Seed statistics and paper reference curves for the single-neuron figures (card r0015).

Reads the `trajectories.npz` written by `toy_run` (seed × snapshot × run) and the digitized
paper curves under `research/papers/halvagal-zenke-2023-sources/digitized/`.
"""

import csv
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy
from pydantic import BaseModel, TypeAdapter

from neuroscience_project.lpl.toy_config import Rule
from neuroscience_project.lpl.toy_run import FINAL_PREFIX


class Panel(StrEnum):
    """Panel names as they appear in the toy config and the run table."""

    FIG2B = "fig2b"
    FIG2C = "fig2c"
    ED8A = "ed8a"
    ED8B = "ed8b"


class Band(StrEnum):
    """The spread a shaded band shows; the paper's plotting code uses s.d. or SEM per panel."""

    SD = "s.d."
    SEM = "SEM"


@dataclass(frozen=True)
class ToyTrajectories:
    """The arrays of one toy run's `trajectories.npz` that the figures use."""

    seeds: numpy.ndarray
    steps: numpy.ndarray
    panel: numpy.ndarray
    rule: numpy.ndarray
    grid_index: numpy.ndarray
    sigma_y: numpy.ndarray
    crossover_probability: numpy.ndarray
    # seed × snapshot × run
    selectivity: numpy.ndarray
    activity: numpy.ndarray

    @classmethod
    def load(cls, path: Path) -> "ToyTrajectories":
        with numpy.load(path) as archive:
            return cls(
                seeds=archive["seeds"],
                steps=archive["steps"],
                panel=archive["panel"],
                rule=archive["rule"],
                grid_index=archive["grid_index"],
                sigma_y=archive["sigma_y"],
                crossover_probability=archive["crossover_probability"],
                selectivity=archive["selectivity"],
                activity=archive["activity"],
            )

    def run_indices(self, panel: Panel, rule: Rule) -> numpy.ndarray:
        """Indices of one rule's runs in one panel, in grid order; raises if there are none."""
        selected = numpy.flatnonzero((self.panel == panel.value) & (self.rule == rule.value))
        if selected.size == 0:
            raise ValueError(f"no runs for {panel}/{rule} in the trajectories")
        return selected[numpy.argsort(self.grid_index[selected])]


@dataclass(frozen=True)
class SeedSpread:
    """Per-x statistics over seeds of one rule: one entry per grid point or snapshot.

    s.d. is the unbiased one (ddof = 1), as torch's `std` in the paper's notebook.
    Undefined values (NaN, a fully collapsed neuron's χ) are left out of each column's count.
    """

    x: numpy.ndarray
    per_seed: numpy.ndarray
    count: numpy.ndarray
    mean: numpy.ndarray
    sd: numpy.ndarray
    sem: numpy.ndarray
    minimum: numpy.ndarray
    maximum: numpy.ndarray

    def band(self, kind: Band) -> tuple[numpy.ndarray, numpy.ndarray]:
        half_width = self.sd if kind is Band.SD else self.sem
        return self.mean - half_width, self.mean + half_width


def seed_spread(x: numpy.ndarray, per_seed: numpy.ndarray) -> SeedSpread:
    """Statistics over axis 0 (seeds) of `per_seed` (seed × len(x))."""
    count = numpy.sum(numpy.isfinite(per_seed), axis=0)
    sd = numpy.nanstd(per_seed, axis=0, ddof=1)
    return SeedSpread(
        x=x,
        per_seed=per_seed,
        count=count,
        mean=numpy.nanmean(per_seed, axis=0),
        sd=sd,
        sem=sd / numpy.sqrt(count),
        minimum=numpy.nanmin(per_seed, axis=0),
        maximum=numpy.nanmax(per_seed, axis=0),
    )


def final_selectivity_sweep(
    trajectories: ToyTrajectories, panel: Panel, rule: Rule, x_axis: numpy.ndarray
) -> SeedSpread:
    """χ after training at every grid point of a sweep panel; `x_axis` is σ_y or P per run."""
    indices = trajectories.run_indices(panel, rule)
    per_seed = trajectories.selectivity[:, -1, indices]
    return seed_spread(x_axis[indices], per_seed)


def time_course(values: numpy.ndarray, trajectories: ToyTrajectories, run: int) -> SeedSpread:
    """One run's snapshot series (`values` is seed × snapshot × run) over training steps."""
    return seed_spread(trajectories.steps, values[:, :, run])


class DigitizedPoint(BaseModel):
    """One reading of `tools/digitize_panel.py`; None where the curve was occluded."""

    x: float
    curve: float | None
    band_low: float | None
    band_high: float | None


@dataclass(frozen=True)
class PaperCurve:
    """A digitized paper curve, restricted to readings that trace the plotted line."""

    label: str
    x: numpy.ndarray
    curve: numpy.ndarray


def load_paper_curve(path: Path, label: str, min_x: float = -math.inf) -> PaperCurve:
    """Readings with a value and x ≥ `min_x` (below it the mask caught other ink)."""
    points = TypeAdapter(list[DigitizedPoint]).validate_json(path.read_text())
    kept = [point for point in points if point.curve is not None and point.x >= min_x]
    x = numpy.array([point.x for point in kept])
    curve = numpy.array([point.curve for point in kept])
    return PaperCurve(label=label, x=x, curve=curve)


def final_selectivity_rows(metrics_path: Path) -> list[dict[str, float]]:
    """The per-seed final rows of a toy run's metrics.jsonl (one per seed)."""
    rows: list[dict[str, float]] = []
    with metrics_path.open() as metrics_file:
        for line in metrics_file:
            row = json.loads(line)
            if any(key.startswith(f"{FINAL_PREFIX}/") for key in row):
                rows.append(row)
    return rows


def check_against_metrics(trajectories: ToyTrajectories, metrics_path: Path) -> int:
    """Assert that the npz's final χ equals the metrics.jsonl final rows; return the count.

    The figures read the npz, the claims read metrics.jsonl: this ties the two together.
    """
    rows = final_selectivity_rows(metrics_path)
    seed_position = {int(seed): position for position, seed in enumerate(trajectories.seeds)}
    compared = 0
    for row in rows:
        position = seed_position[int(row["seed"])]
        for run in range(trajectories.panel.size):
            key = (
                f"{FINAL_PREFIX}/{trajectories.panel[run]}/{trajectories.rule[run]}/"
                f"{int(trajectories.grid_index[run]):02d}/selectivity"
            )
            if key not in row:
                continue
            from_npz = float(trajectories.selectivity[position, -1, run])
            if not math.isclose(from_npz, row[key], rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f"{key} seed {row['seed']}: npz {from_npz} != metrics {row[key]}")
            compared += 1
    if compared == 0:
        raise ValueError(f"no final selectivity rows matched in {metrics_path}")
    return compared


def write_spread_table(path: Path, x_name: str, spreads: dict[str, SeedSpread]) -> None:
    """The table view of a figure: one row per (series, x) with every seed statistic."""
    header = [
        "series",
        x_name,
        "n_seeds",
        "mean",
        "sd",
        "sem",
        "min",
        "max",
    ]
    with path.open("w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(header)
        for series, spread in spreads.items():
            for column in range(spread.x.size):
                writer.writerow(
                    [
                        series,
                        f"{spread.x[column]:.6g}",
                        int(spread.count[column]),
                        f"{spread.mean[column]:.6g}",
                        f"{spread.sd[column]:.6g}",
                        f"{spread.sem[column]:.6g}",
                        f"{spread.minimum[column]:.6g}",
                        f"{spread.maximum[column]:.6g}",
                    ]
                )


def write_paper_table(path: Path, x_name: str, curves: list[PaperCurve]) -> None:
    """The digitized paper readings drawn on the figures, as a table."""
    with path.open("w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(["series", x_name, "paper_value"])
        for curve in curves:
            for x_value, reading in zip(curve.x, curve.curve, strict=True):
                writer.writerow([curve.label, f"{x_value:.6g}", f"{reading:.6g}"])
