"""Reading the conv-net runs back: final validation metrics, monitoring curves and test scores.

A training run's `metrics.jsonl` (convnet_run) holds one `final/` row per seed; the test
record (convnet_test) holds one `test/` row per (condition, seed). This module turns both into
per-condition seed arrays, so figures and tables aggregate the same numbers the files hold.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy

from neuroscience_project.lpl.convnet import VGG11_CHANNELS, Condition

METRICS_FILE_NAME = "metrics.jsonl"
NUM_BLOCKS = len(VGG11_CHANNELS)
BLOCKS = numpy.arange(1, NUM_BLOCKS + 1)
FINAL_PREFIX = "final/"
VAL_PREFIX = "val/"
TEST_PREFIX = "test/"
PIXEL_METRIC = "probe_acc_pixels"


def read_rows(path: Path) -> Iterator[dict[str, float | str]]:
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class SeedSpread:
    """One metric's values over seeds (seeds × points), with the usual aggregates."""

    seeds: list[int]
    values: numpy.ndarray

    @property
    def mean(self) -> numpy.ndarray:
        return numpy.nanmean(self.values, axis=0)

    @property
    def sd(self) -> numpy.ndarray:
        if self.values.shape[0] < 2:
            return numpy.zeros(self.values.shape[1:])
        return numpy.nanstd(self.values, axis=0, ddof=1)

    @property
    def sem(self) -> numpy.ndarray:
        return self.sd / numpy.sqrt(self.values.shape[0])


@dataclass
class ConditionRuns:
    """Every seed of one condition: final rows, monitoring curves and test rows."""

    condition: Condition
    final: dict[int, dict[str, float]] = field(default_factory=dict)
    monitoring: dict[int, list[dict[str, float]]] = field(default_factory=dict)
    test: dict[int, dict[str, float]] = field(default_factory=dict)

    def _spread(self, rows: dict[int, dict[str, float]], names: list[str]) -> SeedSpread:
        seeds = sorted(rows)
        values = [[rows[seed].get(name, numpy.nan) for name in names] for seed in seeds]
        return SeedSpread(seeds, numpy.array(values, dtype=float))

    def final_by_block(self, metric: str) -> SeedSpread:
        """A validation metric at the end of training, per block (`metric` without `_l`)."""
        names = [f"{metric}_l{block}" for block in BLOCKS]
        return self._spread(self.final, names)

    def test_by_block(self) -> SeedSpread:
        names = [f"probe_acc_l{block}" for block in BLOCKS]
        return self._spread(self.test, names)

    def test_pixels(self) -> SeedSpread:
        return self._spread(self.test, [PIXEL_METRIC])

    def monitoring_curve(self, metric: str) -> tuple[numpy.ndarray, SeedSpread]:
        """A validation metric at every monitoring epoch (shared by all seeds)."""
        seeds = sorted(self.monitoring)
        epochs = numpy.array([row["epoch"] for row in self.monitoring[seeds[0]]])
        values = [[row[metric] for row in self.monitoring[seed]] for seed in seeds]
        return epochs, SeedSpread(seeds, numpy.array(values, dtype=float))


def _stripped(row: dict[str, float | str], prefix: str) -> dict[str, float]:
    return {
        name.removeprefix(prefix): float(value)
        for name, value in row.items()
        if name.startswith(prefix)
    }


def add_training_run(runs: dict[Condition, ConditionRuns], run_dir: Path) -> None:
    """Add every seed of one training run folder (its condition is in config.resolved.json)."""
    resolved = json.loads((run_dir / "config.resolved.json").read_text())
    condition = Condition(resolved["condition"])
    record = runs.setdefault(condition, ConditionRuns(condition))
    for row in read_rows(run_dir / METRICS_FILE_NAME):
        seed = int(row["seed"])
        if any(name.startswith(VAL_PREFIX) for name in row):
            monitored = _stripped(row, VAL_PREFIX)
            monitored["epoch"] = float(row["epoch"])
            record.monitoring.setdefault(seed, []).append(monitored)
        if any(name.startswith(FINAL_PREFIX) for name in row):
            if seed in record.final:
                raise ValueError(f"{condition} seed {seed} has two final rows ({run_dir})")
            record.final[seed] = _stripped(row, FINAL_PREFIX)


def add_test_record(runs: dict[Condition, ConditionRuns], metrics_path: Path) -> None:
    for row in read_rows(metrics_path):
        condition = Condition(str(row["condition"]))
        record = runs.setdefault(condition, ConditionRuns(condition))
        seed = int(row["seed"])
        if seed in record.test:
            raise ValueError(f"{condition} seed {seed} was scored on the test set twice")
        record.test[seed] = _stripped(row, TEST_PREFIX)


def load_results(run_dirs: list[Path], test_metrics: Path | None) -> dict[Condition, ConditionRuns]:
    runs: dict[Condition, ConditionRuns] = {}
    for run_dir in run_dirs:
        add_training_run(runs, run_dir)
    if test_metrics is not None:
        add_test_record(runs, test_metrics)
    return runs
