"""Entry point of the single-neuron experiment, started by research/experiments/toy/run.sh.

Writes into the run folder (`$RLAB_RUN_DIR`):
- `$RLAB_METRICS` (JSON lines). For panels with a single grid point (Fig. 2c), each run's
  weights, selectivity, activity and output variance every `log_every` steps, under
  `train/<panel>/<rule>/<grid>/<metric>`. Then one row per seed with every run's final values
  under `final/<panel>/<rule>/<grid>/<metric>`, so `agg: mean` over those rows is the seed mean.
- `trajectories.npz`: every run's snapshots over time (seed × snapshot × run) and the run
  table, for the figures.
- `config.resolved.json` (the config actually run, after the smoke cut) and `env.json`.
"""

import argparse
import json
import logging
import math
import os
import random
from collections.abc import Callable
from pathlib import Path

import numpy
import torch

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, write_env_info
from neuroscience_project.lpl.toy import (
    RunSpec,
    SeedResult,
    Snapshot,
    build_run_specs,
    simulate_seed,
)
from neuroscience_project.lpl.toy_config import ToyConfig, load_toy_config
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

TRAJECTORIES_FILE_NAME = "trajectories.npz"
RESOLVED_CONFIG_FILE_NAME = "config.resolved.json"
TRAIN_PREFIX = "train"
FINAL_PREFIX = "final"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch; the simulation itself draws from its own generators."""
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)


def run_metrics(prefix: str, spec: RunSpec, snapshot: Snapshot, index: int) -> dict[str, float]:
    """One run's weights, cos(w, x-axis), χ, activity and output variance at a snapshot.

    A fully collapsed neuron (w = 0) has no direction and no output range, so its cos_x and
    χ are undefined and left out of the row, rather than written as 0 or as NaN.
    """
    weights = snapshot.weights[index]
    weight_x = weights[0].item()
    norm = weights.norm().item()
    chi = snapshot.selectivity[index].item()
    key = f"{prefix}/{spec.key}"
    metrics = {
        f"{key}/w_x": weight_x,
        f"{key}/w_y": weights[1].item(),
        f"{key}/activity": snapshot.activity[index].item(),
        f"{key}/output_variance": snapshot.output_variance[index].item(),
    }
    if norm > 0:
        metrics[f"{key}/cos_x"] = weight_x / norm
    if math.isfinite(chi):
        metrics[f"{key}/selectivity"] = chi
    return metrics


def traced_runs(config: ToyConfig, specs: list[RunSpec]) -> list[int]:
    """Indices of the runs in single-point panels, whose time course goes to the metrics."""
    single_point = {name for name, panel in config.panels.items() if len(panel.grid_points()) == 1}
    return [index for index, spec in enumerate(specs) if spec.panel in single_point]


def final_row(result: SeedResult) -> dict[str, float]:
    """Every run's final values for one seed, plus the seed's wall time."""
    last = result.snapshots[-1]
    row: dict[str, float] = {"seed": result.seed, "seed_seconds": result.seconds}
    for index, spec in enumerate(result.specs):
        row.update(run_metrics(FINAL_PREFIX, spec, last, index))
        row[f"{FINAL_PREFIX}/{spec.key}/window_activity"] = result.window_activity[index].item()
    return row


def stacked(results: list[SeedResult], field: Callable[[Snapshot], torch.Tensor]) -> numpy.ndarray:
    """One snapshot field of every seed as an array (seed × snapshot × run [× 2])."""
    per_seed = [
        torch.stack([field(snapshot) for snapshot in result.snapshots]) for result in results
    ]
    return torch.stack(per_seed).cpu().numpy()


def save_trajectories(results: list[SeedResult], path: Path) -> None:
    specs = results[0].specs
    numpy.savez_compressed(
        path,
        seeds=numpy.array([result.seed for result in results]),
        steps=numpy.array([snapshot.step for snapshot in results[0].snapshots]),
        panel=numpy.array([spec.panel for spec in specs]),
        rule=numpy.array([str(spec.rule) for spec in specs]),
        grid_index=numpy.array([spec.grid_index for spec in specs]),
        sigma_y=numpy.array([spec.sigma_y for spec in specs]),
        crossover_probability=numpy.array([spec.crossover_probability for spec in specs]),
        weights=stacked(results, lambda snapshot: snapshot.weights),
        selectivity=stacked(results, lambda snapshot: snapshot.selectivity),
        activity=stacked(results, lambda snapshot: snapshot.activity),
        output_variance=stacked(results, lambda snapshot: snapshot.output_variance),
        window_activity=torch.stack([result.window_activity for result in results]).cpu().numpy(),
    )


def run_experiment(config: ToyConfig, run_dir: Path, writer: MetricsWriter) -> list[SeedResult]:
    """Train every seed in turn, logging as it goes; returns the results of all seeds."""
    results: list[SeedResult] = []
    for seed in config.seeds:
        seed_everything(seed)
        results.append(_run_seed(config, seed, writer))
    save_trajectories(results, run_dir / TRAJECTORIES_FILE_NAME)
    return results


def _run_seed(config: ToyConfig, seed: int, writer: MetricsWriter) -> SeedResult:
    specs = build_run_specs(config)
    traced = traced_runs(config, specs)

    def log_traced(snapshot: Snapshot) -> None:
        row: dict[str, float] = {"seed": seed}
        for index in traced:
            row.update(run_metrics(TRAIN_PREFIX, specs[index], snapshot, index))
        writer.log(snapshot.step, **row)

    result = simulate_seed(config, seed, log_traced)
    writer.log(config.training.steps, **final_row(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the single-neuron LPL experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="the config's smoke seeds/steps")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_toy_config(args.config)
    if args.smoke:
        config = config.for_smoke()
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_info(run_dir)
    resolved = json.dumps(config.model_dump(mode="json"), indent=2)
    (run_dir / RESOLVED_CONFIG_FILE_NAME).write_text(resolved + "\n")
    with MetricsWriter() as writer:
        results = run_experiment(config, run_dir, writer)
    total_seconds = sum(result.seconds for result in results)
    log.info("%d seeds done in %.1f s; outputs in %s", len(results), total_seconds, run_dir)


if __name__ == "__main__":
    main()
