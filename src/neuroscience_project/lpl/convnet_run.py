"""Entry point of the conv-net experiment, started by research/experiments/convnet/run.sh.

One process trains one condition (the config's `condition`, or `--condition`) for every seed
in turn, and writes into the run folder (`$RLAB_RUN_DIR`):
- `$RLAB_METRICS` (JSON lines), one row per epoch and seed: the epoch means of every block's
  loss terms under `train/...`, the learning rate, timings and peak GPU memory. Every
  `monitor_every_epochs` epochs, at epoch 0 and at the end, the row also holds the
  validation metrics under `val/<metric>_l<block>`. The last row of each seed repeats them
  under `final/...`, so `agg: mean` over the `final/` rows is the seed mean. Conditions
  without training (random init, pixels) write that final row only, at step 0.
- `checkpoints/<condition>-seed<seed>.pt`: the final weights, for the test evaluation (r0016).
- `config.resolved.json` (the config actually run), `env.json`, and `inputs.sha256.json`:
  the hashes of the config file, the experiment's run.sh, the reproduction plan, uv.lock and
  every module of the package, taken before training starts.
With `training.checkpoint_every_epochs` set (the STL-10 swap pretraining) the run is resumable:
see convnet_resume.py. Starting it again in the same run folder skips finished seeds and
continues an unfinished one, logging a row with `resumed_from_epoch`; an epoch whose row is
already in the metrics file is trained again but not logged twice.
"""

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from neuroscience_project.lpl.convnet import Condition, set_learning_rate
from neuroscience_project.lpl.convnet_config import ConvNetConfig, load_convnet_config
from neuroscience_project.lpl.convnet_eval import (
    FINAL_PREFIX,
    VAL_PREFIX,
    Monitor,
    load_validation_data,
    prefixed,
)
from neuroscience_project.lpl.convnet_resume import (
    TrainingProgress,
    epoch_loader_seed,
    load_training_state,
    logged_epochs,
    save_training_state,
    training_state_path,
)
from neuroscience_project.lpl.convnet_train import (
    EpochData,
    Network,
    build_network,
    build_optimizer,
    pretrain_data,
    save_checkpoint,
    train_epoch,
)
from neuroscience_project.lpl.run_setup import (
    CHECKPOINT_DIR_NAME,
    resolve_device,
    seed_everything,
    start_run,
)
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

MEBIBYTE = 2**20


def peak_gpu_mebibytes(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {"gpu_peak_mib": torch.cuda.max_memory_allocated(device) / MEBIBYTE}


def timed_metrics(monitor: Monitor, network: Network | None) -> dict[str, float]:
    """The validation metrics of the network (or the pixels), plus how long they took."""
    start = time.perf_counter()
    if network is None:
        metrics = monitor.pixel_metrics()
    else:
        metrics = monitor.network_metrics(network.blocks)
    row = prefixed(VAL_PREFIX, metrics)
    row["monitor_seconds"] = time.perf_counter() - start
    return row


def final_row(validation_row: dict[str, float]) -> dict[str, float]:
    """The last validation metrics, repeated under `final/` for seed aggregation."""
    final_metrics = {
        name.removeprefix(f"{VAL_PREFIX}/"): metric
        for name, metric in validation_row.items()
        if name.startswith(f"{VAL_PREFIX}/")
    }
    return {**validation_row, **prefixed(FINAL_PREFIX, final_metrics)}


@dataclass(frozen=True)
class SeedRun:
    """What training one seed needs besides the network: its data, records and state file."""

    config: ConvNetConfig
    monitor: Monitor
    writer: MetricsWriter
    data: EpochData
    state_path: Path


def start_or_resume(
    run: SeedRun, network: Network, optimizer: torch.optim.Optimizer
) -> TrainingProgress:
    """Continue from the run folder's training state if it has one; else log epoch 0."""
    seed = run.monitor.seed
    training = run.config.training
    if not (training.resumable and run.state_path.is_file()):
        run.writer.log(0, seed=seed, epoch=0, **timed_metrics(run.monitor, network))
        return TrainingProgress()
    progress = load_training_state(run.state_path, network, optimizer, run.config, seed)
    done = progress.epochs_done
    log.info("seed %d: resumed from %s at epoch %d/%d", seed, run.state_path, done, training.epochs)
    run.writer.log(progress.global_step, seed=seed, epoch=done, resumed_from_epoch=done)
    return progress


def train_one_epoch(
    run: SeedRun, network: Network, optimizer: torch.optim.Optimizer, epoch: int
) -> tuple[int, dict[str, float]]:
    """Train epoch `epoch` (counted from 0); returns its steps and its row before monitoring."""
    seed = run.monitor.seed
    device = run.monitor.device
    training = run.config.training
    learning_rate = training.schedule().at_epoch(epoch)
    set_learning_rate(optimizer, learning_rate)
    if training.resumable:
        run.data.generator.manual_seed(epoch_loader_seed(seed, epoch))
    start = time.perf_counter()
    epoch_means = train_epoch(network, optimizer, run.data.loader, run.config, device)
    epoch_seconds = time.perf_counter() - start
    row = {"seed": seed, "epoch": epoch + 1, "lr": learning_rate, "epoch_seconds": epoch_seconds}
    row.update(epoch_means.means())
    row.update(peak_gpu_mebibytes(device))
    log.info("seed %d epoch %d/%d: %.1f s", seed, epoch + 1, training.epochs, epoch_seconds)
    return epoch_means.steps, row


def train_seed(run: SeedRun, network: Network) -> torch.optim.Optimizer:
    """Train one seed to the last epoch, logging each epoch and monitoring on schedule."""
    seed = run.monitor.seed
    training = run.config.training
    every = run.config.evaluation.monitor_every_epochs
    optimizer = build_optimizer(network, training)
    progress = start_or_resume(run, network, optimizer)
    # Rows a killed job wrote after its last saved state; the file only grows, so they stay.
    already_logged = logged_epochs(run.writer.path, seed) if progress.epochs_done else set()
    for epoch in range(progress.epochs_done, training.epochs):
        steps, row = train_one_epoch(run, network, optimizer, epoch)
        finished = epoch + 1
        progress = TrainingProgress(finished, progress.global_step + steps)
        is_last = finished == training.epochs
        if finished not in already_logged:
            if is_last or finished % every == 0:
                row.update(timed_metrics(run.monitor, network))
            if is_last:
                row = final_row(row)
            run.writer.log(progress.global_step, **row)
        if training.checkpoint_due(finished):
            save_training_state(run.state_path, network, optimizer, progress, run.config, seed)
    return optimizer


def run_seed(config: ConvNetConfig, monitor: Monitor, writer: MetricsWriter, run_dir: Path) -> None:
    seed = monitor.seed
    condition = config.condition
    checkpoint_dir = run_dir / CHECKPOINT_DIR_NAME
    checkpoint = checkpoint_dir / f"{condition}-seed{seed}.pt"
    if config.training.resumable and checkpoint.is_file():
        log.info("seed %d: already finished (%s), skipped", seed, checkpoint)
        return
    seed_everything(seed)
    if not condition.uses_network:
        writer.log(0, seed=seed, epoch=0, **final_row(timed_metrics(monitor, None)))
        return
    network = build_network(condition, monitor.device, config.network.conv_bias)
    optimizer = None
    if condition.trains_network:
        state_path = training_state_path(checkpoint_dir, condition, seed)
        run = SeedRun(config, monitor, writer, pretrain_data(config, seed), state_path)
        optimizer = train_seed(run, network)
    else:
        writer.log(0, seed=seed, epoch=0, **final_row(timed_metrics(monitor, network)))
    saved_optimizer = optimizer if config.network.save_optimizer_state else None
    save_checkpoint(network, checkpoint, condition, seed, saved_optimizer)


def run_experiment(config: ConvNetConfig, run_dir: Path) -> None:
    device = resolve_device(config.device)
    validation_data = load_validation_data(config.data.root, config.data.dataset)
    with MetricsWriter() as writer:
        for seed in config.seeds:
            monitor = Monitor(
                validation_data, config.evaluation, config.data.num_workers, device, seed
            )
            start = time.perf_counter()
            run_seed(config, monitor, writer, run_dir)
            log.info("seed %d done in %.1f s", seed, time.perf_counter() - start)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and monitor the layer-local conv net.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", type=Condition, choices=list(Condition), default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="data-loader workers")
    short_runs = parser.add_mutually_exclusive_group()
    short_runs.add_argument("--smoke", action="store_true", help="the config's smoke cut")
    short_runs.add_argument("--timing", action="store_true", help="the config's timing cut")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_convnet_config(args.config).with_overrides(
        args.condition, args.seeds, args.num_workers
    )
    if args.smoke:
        config = config.for_smoke()
    if args.timing:
        config = config.for_timing()
    run_dir = start_run(args.config, config)
    log.info(
        "condition %s on %s, seeds %s, %d epochs",
        config.condition,
        config.data.dataset,
        config.seeds,
        config.training.epochs,
    )
    run_experiment(config, run_dir)


if __name__ == "__main__":
    main()
