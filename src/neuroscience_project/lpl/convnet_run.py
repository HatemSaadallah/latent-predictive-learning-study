"""Entry point of the CIFAR-10 conv-net experiment, started by research/experiments/convnet/run.sh.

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
"""

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy
import torch

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, find_uv_lock, write_env_info
from neuroscience_project.lpl.convnet import Condition, set_learning_rate
from neuroscience_project.lpl.convnet_config import ConvNetConfig, load_convnet_config
from neuroscience_project.lpl.convnet_eval import (
    FINAL_PREFIX,
    VAL_PREFIX,
    Monitor,
    load_validation_data,
    prefixed,
)
from neuroscience_project.lpl.convnet_train import (
    Network,
    build_network,
    build_optimizer,
    pretrain_loader,
    save_checkpoint,
    train_epoch,
)
from neuroscience_project.run_manifest import write_input_manifest
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

RESOLVED_CONFIG_FILE_NAME = "config.resolved.json"
CHECKPOINT_DIR_NAME = "checkpoints"
MEBIBYTE = 2**20
EXPERIMENT_SCRIPT_NAME = "run.sh"
PLAN_FILE_NAME = "reproduction-plan.md"
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def experiment_inputs(config_path: Path) -> tuple[list[Path], Path]:
    """The files a conv-net run depends on, and the project root they live under."""
    experiment_dir = config_path.parent
    lock_path = find_uv_lock(experiment_dir)
    files = [
        config_path,
        experiment_dir / EXPERIMENT_SCRIPT_NAME,
        experiment_dir.parent / PLAN_FILE_NAME,
        lock_path,
        *PACKAGE_DIR.rglob("*.py"),
    ]
    return files, lock_path.parent


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and every CUDA device)."""
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"the config asks for {name}, but torch sees no CUDA device")
    return device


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


def train_seed(
    config: ConvNetConfig,
    network: Network,
    monitor: Monitor,
    writer: MetricsWriter,
    seed: int,
) -> torch.optim.Optimizer:
    """Train one seed for every epoch, logging each epoch and monitoring on schedule."""
    device = monitor.device
    training = config.training
    schedule = training.schedule()
    optimizer = build_optimizer(network, training)
    loader = pretrain_loader(config, seed)
    every = config.evaluation.monitor_every_epochs
    global_step = 0
    writer.log(global_step, seed=seed, epoch=0, **timed_metrics(monitor, network))
    for epoch in range(training.epochs):
        learning_rate = schedule.at_epoch(epoch)
        set_learning_rate(optimizer, learning_rate)
        start = time.perf_counter()
        epoch_means = train_epoch(network, optimizer, loader, config, device)
        epoch_seconds = time.perf_counter() - start
        global_step += epoch_means.steps
        finished = epoch + 1
        row = {"seed": seed, "epoch": finished, "lr": learning_rate, "epoch_seconds": epoch_seconds}
        row.update(epoch_means.means())
        row.update(peak_gpu_mebibytes(device))
        is_last = finished == training.epochs
        if is_last or finished % every == 0:
            row.update(timed_metrics(monitor, network))
        if is_last:
            row = final_row(row)
        writer.log(global_step, **row)
        log.info("seed %d epoch %d/%d: %.1f s", seed, finished, training.epochs, epoch_seconds)
    return optimizer


def run_seed(config: ConvNetConfig, monitor: Monitor, writer: MetricsWriter, run_dir: Path) -> None:
    seed = monitor.seed
    seed_everything(seed)
    condition = config.condition
    if not condition.uses_network:
        writer.log(0, seed=seed, epoch=0, **final_row(timed_metrics(monitor, None)))
        return
    network = build_network(condition, monitor.device, config.network.conv_bias)
    optimizer = None
    if condition.trains_network:
        optimizer = train_seed(config, network, monitor, writer, seed)
    else:
        writer.log(0, seed=seed, epoch=0, **final_row(timed_metrics(monitor, network)))
    saved_optimizer = optimizer if config.network.save_optimizer_state else None
    checkpoint = run_dir / CHECKPOINT_DIR_NAME / f"{condition}-seed{seed}.pt"
    save_checkpoint(network, checkpoint, condition, seed, saved_optimizer)


def run_experiment(config: ConvNetConfig, run_dir: Path) -> None:
    device = resolve_device(config.device)
    validation_data = load_validation_data(config.data.root)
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
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_info(run_dir)
    input_files, project_root = experiment_inputs(args.config)
    write_input_manifest(run_dir, input_files, project_root)
    resolved = json.dumps(config.model_dump(mode="json"), indent=2)
    (run_dir / RESOLVED_CONFIG_FILE_NAME).write_text(resolved + "\n")
    log.info(
        "condition %s, seeds %s, %d epochs", config.condition, config.seeds, config.training.epochs
    )
    run_experiment(config, run_dir)


if __name__ == "__main__":
    main()
