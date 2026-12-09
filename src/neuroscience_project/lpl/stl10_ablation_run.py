"""Layer-local STL-10 ablations with a single final evaluation on the official test set."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TextIO

import torch
from torch import Tensor, nn

from neuroscience_project.envinfo import RUN_DIR_VARIABLE
from neuroscience_project.lpl.convnet import (
    lpl_step,
    set_learning_rate,
    supervised_step,
)
from neuroscience_project.lpl.convnet_train import (
    EpochMeans,
    Network,
    PairBatch,
    build_network,
    build_optimizer,
    lpl_values,
    supervised_values,
)
from neuroscience_project.lpl.image_data import DatasetName
from neuroscience_project.lpl.probe import (
    PARTICIPATION_RATIO_BATCH_SIZE,
    FeatureSet,
    ProbeSettings,
    encoder_features,
    fit_linear_probe,
    pixel_features,
    probe_accuracy,
)
from neuroscience_project.lpl.rule import LPLConfig
from neuroscience_project.lpl.run_setup import (
    CHECKPOINT_DIR_NAME,
    atomic_torch_save,
    resolve_device,
    seed_everything,
)
from neuroscience_project.lpl.stl10_ablation_config import (
    CHECKPOINT_POLICY,
    DEFAULT_CONFIG,
    AblationCondition,
    AblationConfig,
    AblationLoaders,
    EvalBatch,
    load_config,
    record_ablation_run,
    stl10_loaders,
    synthetic_loaders,
)

log = logging.getLogger(__name__)
CHECKPOINT_NAME = "final.pt"
Metric = float | int | str | bool | None


def fit_probes(features: FeatureSet, settings: ProbeSettings, seed: int) -> list[nn.Linear]:
    return [fit_linear_probe(block, features.labels, settings, seed) for block in features.blocks]


def _gram_pr(features: Tensor, batch_size: int) -> tuple[float | None, float]:
    # The Gram trace and squared Frobenius norm avoid an SVD on wide activations.
    ratios = []
    batches = features.split(batch_size)
    for batch in batches:
        double_batch = batch.double()
        centered = double_batch - double_batch.mean(dim=0)
        gram = centered @ centered.T
        squared_trace = gram.trace().square().item()
        squared_norm = gram.square().sum().item()
        if squared_norm > 0:
            ratios.append(squared_trace / squared_norm)
    return (sum(ratios) / len(ratios) if ratios else None), len(ratios) / len(batches)


def score_probes(
    probes: list[nn.Linear],
    data: FeatureSet,
    *,
    prefix: str,
    pixels: bool = False,
    pr_batch_size: int = PARTICIPATION_RATIO_BATCH_SIZE,
    include_pr: bool = True,
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    for block, (probe, features) in enumerate(zip(probes, data.blocks, strict=True), start=1):
        suffix = "pixels" if pixels else f"l{block}"
        metrics[f"{prefix}/probe_acc_{suffix}"] = probe_accuracy(probe, features, data.labels)
        metrics[f"{prefix}/mean_act_{suffix}"] = features.mean().item()
        if include_pr:
            ratio, defined_fraction = _gram_pr(features, pr_batch_size)
            metrics[f"{prefix}/dim_pr_{suffix}"] = ratio
            metrics[f"{prefix}/dim_pr_defined_frac_{suffix}"] = defined_fraction
            if prefix == "test":
                metrics[f"dim_pr_{suffix}"] = ratio
    return metrics


def write_metric(
    handle: TextIO,
    *,
    step: int,
    phase: str,
    condition: str,
    seed: int,
    metrics: Mapping[str, Metric],
) -> None:
    row = {"step": step, "time": time.time(), "phase": phase, "condition": condition, "seed": seed}
    row.update(metrics)
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()


def _train_epoch(
    network: Network,
    optimizer: torch.optim.Optimizer,
    pairs: Iterable[PairBatch],
    lpl: LPLConfig | None,
    device: torch.device,
) -> dict[str, float]:
    summary = EpochMeans()
    for (first, second), labels in pairs:
        views = (first.to(device, non_blocking=True), second.to(device, non_blocking=True))
        if lpl is not None:
            values = lpl_values(lpl_step(network.blocks, optimizer, views, lpl, False))
        else:
            if network.heads is None:
                raise ValueError("Layer-local supervision requires classifier heads")
            losses = supervised_step(
                network.blocks, network.heads, optimizer, views, labels.to(device)
            )
            values = supervised_values(losses)
        summary.add(values, labels.shape[0])
    if not summary.steps:
        raise ValueError("Training loader contained no batches")
    metrics = summary.means()
    metrics["train/steps"] = summary.steps
    metrics["train/samples"] = summary.samples
    return metrics


def _extract(
    network: Network | None,
    loader: Iterable[EvalBatch],
    device: torch.device,
) -> FeatureSet:
    if network is None:
        return pixel_features(loader, device)
    network.blocks.eval()
    return encoder_features(network.blocks, loader, device)


def _score_split(
    network: Network | None,
    probes: list[nn.Linear],
    loader: Iterable[EvalBatch],
    device: torch.device,
    prefix: str,
    batch_size: int,
) -> dict[str, float | None]:
    features = _extract(network, loader, device)
    return score_probes(
        probes, features, prefix=prefix, pixels=network is None, pr_batch_size=batch_size
    )


def _fit_final_probes(
    config: AblationConfig,
    network: Network | None,
    loaders: AblationLoaders,
    condition: AblationCondition,
    device: torch.device,
    seed: int,
    emit: Callable[[int, str, Mapping[str, Metric]], None],
) -> tuple[int, list[nn.Linear]]:
    epochs = config.epochs if condition.network_condition.trains_network else 0
    training = config.training_settings()
    ablation = condition.network_condition.ablation()
    lpl = None
    if ablation is not None:
        lpl = LPLConfig(
            coefficients=ablation.coefficients(), variance_epsilon=config.variance_epsilon
        )
    optimizer = build_optimizer(network, training) if network is not None and epochs else None
    schedule = training.schedule()
    for epoch in range(epochs + 1):
        if epoch > 0:
            if network is None or optimizer is None or loaders.pairs is None:
                raise ValueError(f"{condition} requires a network and training pairs")
            rate = schedule.at_epoch(epoch - 1)
            set_learning_rate(optimizer, rate)
            network.blocks.train()
            train_metrics = _train_epoch(network, optimizer, loaders.pairs, lpl, device)
            train_metrics["train/lr"] = rate
            emit(epoch, "train", train_metrics)
        if epoch == epochs or epoch % config.eval_every_epochs == 0:
            features = _extract(network, loaders.train, device)
            probes = fit_probes(features, config.probe_settings(), seed)
            del features
            metrics = _score_split(
                network, probes, loaders.val, device, "val", config.eval_batch_size
            )
            emit(epoch, "val", metrics)
            if epoch == epochs:
                return epoch, probes
    raise RuntimeError("The fixed evaluation schedule did not produce final probes")


def _save_final(
    path: Path,
    condition: AblationCondition,
    seed: int,
    epoch: int,
    network: Network | None,
    probes: list[nn.Linear],
) -> None:
    checkpoint: dict[str, object] = {
        "condition": str(condition),
        "seed": seed,
        "epoch": epoch,
        "blocks": network.blocks.state_dict() if network is not None else None,
        "probes": [probe.state_dict() for probe in probes],
        "checkpoint_policy": CHECKPOINT_POLICY,
    }
    if network is not None and network.heads is not None:
        checkpoint["heads"] = network.heads.state_dict()
    atomic_torch_save(checkpoint, path)


def _run_with_metrics(
    config: AblationConfig,
    condition: AblationCondition,
    seed: int,
    save_dir: Path,
    smoke: bool,
    loaders: AblationLoaders | None,
    metrics_path: Path,
) -> None:
    device = resolve_device(config.device)
    seed_everything(seed)
    with metrics_path.open("a", encoding="utf-8") as handle:

        def emit(step: int, phase: str, metrics: Mapping[str, Metric]) -> None:
            write_metric(
                handle,
                step=step,
                phase=phase,
                condition=condition,
                seed=seed,
                metrics={"smoke": smoke, "dataset": config.dataset, **metrics},
            )

        emit(0, "setup", {"checkpoint_policy": CHECKPOINT_POLICY, "loader_seed": seed})
        if loaders is None:
            loaders = (
                synthetic_loaders(config, condition, seed)
                if smoke
                else stl10_loaders(config, condition, seed)
            )
        network = None
        if condition.network_condition.uses_network:
            network = build_network(condition.network_condition, device, config.conv_bias)
        epoch, probes = _fit_final_probes(config, network, loaders, condition, device, seed, emit)
        path = save_dir / CHECKPOINT_DIR_NAME / CHECKPOINT_NAME
        _save_final(path, condition, seed, epoch, network, probes)
        test = _score_split(network, probes, loaders.test(), device, "test", config.eval_batch_size)
        emit(epoch, "test", test)


def run_experiment(
    config: AblationConfig,
    *,
    condition: AblationCondition,
    seed: int,
    save_dir: Path,
    smoke: bool = False,
    loaders: AblationLoaders | None = None,
    metrics_path: Path | None = None,
) -> None:
    """Run one condition and seed, optionally injecting loaders for an isolated test."""
    metrics_path = metrics_path or save_dir / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if config.dataset is not DatasetName.STL10 and loaders is None and not smoke:
        raise ValueError("A non-STL-10 dataset requires explicit loaders")
    if not smoke:
        _run_with_metrics(config, condition, seed, save_dir, smoke, loaders, metrics_path)
        return
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run_with_metrics(
            config.for_smoke(), condition, seed, save_dir, smoke, loaders, metrics_path
        )
    finally:
        torch.set_num_threads(previous_threads)


def run_configured_tasks(
    config_path: Path,
    config: AblationConfig,
    *,
    task_index: int | None,
    smoke: bool,
) -> None:
    if task_index is not None:
        condition, seed = config.task(task_index)
        config = config.model_copy(update={"conditions": (condition,), "seeds": (seed,)})
    effective = config.for_smoke() if smoke else config
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    metrics_path = Path(os.environ.get("RLAB_METRICS", str(run_dir / "metrics.jsonl")))
    if metrics_path.exists() and metrics_path.stat().st_size:
        raise FileExistsError(f"Metrics already exist in {metrics_path}")
    record_ablation_run(run_dir, config_path, effective, DEFAULT_CONFIG, smoke=smoke)
    single = len(config.conditions) * len(config.seeds) == 1
    for condition in config.conditions:
        for seed in config.seeds:
            log.info("Starting %s seed %s", condition, seed)
            save_dir = run_dir if single else run_dir / f"{condition}-s{seed}"
            run_experiment(
                config,
                condition=condition,
                seed=seed,
                save_dir=save_dir,
                smoke=smoke,
                metrics_path=metrics_path,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--condition", type=AblationCondition, choices=tuple(AblationCondition))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_config(args.config)
    if args.task_index is not None and (args.condition is not None or args.seeds is not None):
        parser.error("--task-index cannot be combined with --condition or --seeds")
    overrides = config.model_dump()
    if args.condition is not None:
        overrides["conditions"] = (args.condition,)
    if args.seeds is not None:
        overrides["seeds"] = args.seeds
    elif args.smoke and args.task_index is None:
        overrides["seeds"] = config.seeds[:1]
    config = AblationConfig.model_validate(overrides)
    run_configured_tasks(args.config, config, task_index=args.task_index, smoke=args.smoke)


if __name__ == "__main__":
    main()
