"""Run the Batch D CIFAR-10 architecture and loss comparisons from frozen YAML.

The final encoder is fixed by the epoch budget. Fit probes on the pretraining split,
score those frozen probes on validation, then load the official test split once.
The unprefixed dim_pr_final reports the final block's test participation ratio.
"""

import argparse
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from torch import Tensor
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

from neuroscience_project.envinfo import RUN_DIR_VARIABLE
from neuroscience_project.lpl.convnet import (
    IMAGE_CHANNELS,
    NUM_CLASSES,
    parameter_groups,
    set_learning_rate,
)
from neuroscience_project.lpl.convnet_train import EpochMeans, PairBatch
from neuroscience_project.lpl.data import (
    IMAGE_SIZE,
    TEST_SET_SIZE,
    Cifar10Images,
    SplitName,
    TwoViewTransform,
    eval_transform,
    load_split,
    loader_generator,
    view_transform,
)
from neuroscience_project.lpl.probe import encoder_features
from neuroscience_project.lpl.run_setup import (
    CHECKPOINT_DIR_NAME,
    atomic_torch_save,
    resolve_device,
    seed_everything,
)
from neuroscience_project.lpl.stl10_ablation_config import make_loader, record_ablation_run
from neuroscience_project.lpl.stl10_ablation_run import (
    AblationLoaders,
    EvalBatch,
    fit_probes,
    score_probes,
    write_metric,
)
from neuroscience_project.lpl.table_s2_config import TableS2Condition, TableS2Config, load_config
from neuroscience_project.lpl.table_s2_models import LayerLocalEncoder, build_encoder, train_step

log = logging.getLogger(__name__)

SOURCE_CONFIG = Path("research/experiments/table_s2/config.yaml")


class Cifar10Source(CIFAR10):
    def _check_integrity(self) -> bool:
        # torchvision checks both train and test files even when loading only train.
        split_files = self.train_list if self.train else self.test_list
        folder = Path(self.root) / self.base_folder
        return all(check_integrity(str(folder / name), md5) for name, md5 in split_files)


def cifar10_loaders(config: TableS2Config, seed: int) -> AblationLoaders:
    root = config.data.root
    workers = config.data.num_workers
    pin_memory = torch.device(config.device).type == "cuda"
    source = Cifar10Source(root, train=True)
    split = load_split()
    pair_transform = TwoViewTransform(view_transform())
    pair_images = Cifar10Images(source, split.pretrain, pair_transform)
    pairs = make_loader(
        pair_images,
        batch_size=config.batch_size,
        num_workers=workers,
        seed=seed,
        shuffle=True,
        pin_memory=pin_memory,
    )
    transform = eval_transform()

    def evaluation_loader(dataset: Cifar10Images[Tensor]) -> Iterable[EvalBatch]:
        return make_loader(
            dataset,
            batch_size=config.eval_batch_size,
            num_workers=workers,
            seed=seed,
            pin_memory=pin_memory,
        )

    def load_test() -> Iterable[EvalBatch]:
        test_source = Cifar10Source(root, train=False)
        test = Cifar10Images(test_source, np.arange(TEST_SET_SIZE), transform)
        return evaluation_loader(test)

    train = Cifar10Images(source, split.indices(SplitName.PRETRAIN), transform)
    validation = Cifar10Images(source, split.indices(SplitName.VAL), transform)
    return AblationLoaders(
        pairs=pairs,
        train=evaluation_loader(train),
        val=evaluation_loader(validation),
        test=load_test,
    )


def synthetic_loaders(config: TableS2Config, seed: int) -> AblationLoaders:
    shape = (config.batch_size, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    generator = loader_generator(seed)
    labels = torch.arange(config.batch_size) % NUM_CLASSES

    def images() -> Tensor:
        return torch.randn(shape, generator=generator)

    train_images = images()
    perturbed = train_images + 0.1 * images()
    validation = images()

    def load_test() -> Iterable[EvalBatch]:
        return [(images(), labels)]

    return AblationLoaders(
        pairs=[((train_images, perturbed), labels)],
        train=[(train_images, labels)],
        val=[(validation, labels)],
        test=load_test,
    )


def train_epoch(
    encoder: LayerLocalEncoder,
    optimizer: torch.optim.Optimizer,
    pairs: Iterable[PairBatch],
    condition: TableS2Condition,
    device: torch.device,
) -> dict[str, float]:
    summary = EpochMeans()
    for (first, second), labels in pairs:
        views = (first.to(device, non_blocking=True), second.to(device, non_blocking=True))
        losses = train_step(encoder, optimizer, views, condition)
        summary.add(losses, batch_size=labels.shape[0])
    if not summary.steps:
        raise ValueError("the Table S2 training loader contained no batches")
    metrics = summary.means()
    metrics["train/steps"] = summary.steps
    metrics["train/samples"] = summary.samples
    return metrics


def train_encoder(
    encoder: LayerLocalEncoder,
    pairs: Iterable[PairBatch],
    config: TableS2Config,
    condition: TableS2Condition,
    seed: int,
    device: torch.device,
    handle: TextIO,
) -> None:
    optimizer = torch.optim.Adam(
        parameter_groups([encoder]),
        lr=config.learning_rate,
        betas=config.adam_betas,
        weight_decay=config.weight_decay,
    )
    schedule = config.schedule()
    for epoch in range(config.epochs):
        learning_rate = schedule.at_epoch(epoch)
        set_learning_rate(optimizer, learning_rate)
        summary = train_epoch(encoder, optimizer, pairs, condition, device)
        summary["train/lr"] = learning_rate
        write_metric(
            handle, step=epoch + 1, phase="train", condition=condition, seed=seed, metrics=summary
        )


def evaluate(
    encoder: LayerLocalEncoder,
    loaders: AblationLoaders,
    config: TableS2Config,
    condition: TableS2Condition,
    seed: int,
    device: torch.device,
    handle: TextIO,
) -> None:
    encoder.eval()
    fit_features = encoder_features(encoder.blocks, loaders.train, device)
    probes = fit_probes(fit_features, config.readout.settings(), seed)
    del fit_features

    val_features = encoder_features(encoder.blocks, loaders.val, device)
    val_metrics = score_probes(probes, val_features, prefix="val", include_pr=False)
    del val_features
    final = len(encoder.blocks)
    val_metrics["val/probe_acc_final"] = val_metrics[f"val/probe_acc_l{final}"]
    write_metric(
        handle, step=config.epochs, phase="val", condition=condition, seed=seed, metrics=val_metrics
    )

    test_features = encoder_features(encoder.blocks, loaders.test(), device)
    test_metrics = score_probes(
        probes, test_features, prefix="test", pr_batch_size=config.eval_batch_size
    )
    test_metrics["test/probe_acc_final"] = test_metrics[f"test/probe_acc_l{final}"]
    test_metrics["dim_pr_final"] = test_metrics[f"test/dim_pr_l{final}"]
    write_metric(
        handle,
        step=config.epochs,
        phase="test",
        condition=condition,
        seed=seed,
        metrics=test_metrics,
    )


def run_experiment(
    config: TableS2Config,
    *,
    condition: TableS2Condition,
    seed: int,
    save_dir: Path,
    smoke: bool = False,
    loaders: AblationLoaders | None = None,
    metrics_path: Path | None = None,
    task_index: int | None = None,
) -> None:
    config = config.for_smoke() if smoke else config
    device = resolve_device(config.device)
    seed_everything(seed)
    encoder = build_encoder(condition, config.width_multiplier).to(device)
    metrics_path = metrics_path or save_dir / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as handle:
        metadata = {
            "smoke": smoke,
            "dataset": str(config.data.dataset),
            "task_index": task_index,
            "dim_pr_final_split": "test",
        }
        write_metric(
            handle, step=0, phase="start", condition=condition, seed=seed, metrics=metadata
        )
        if loaders is None:
            loaders = synthetic_loaders(config, seed) if smoke else cifar10_loaders(config, seed)
        if loaders.pairs is None:
            raise ValueError(f"{condition} requires training pairs")
        train_encoder(encoder, loaders.pairs, config, condition, seed, device, handle)
        checkpoint = save_dir / CHECKPOINT_DIR_NAME / f"{condition}-seed{seed}.pt"
        state = {"condition": str(condition), "seed": seed, "blocks": encoder.blocks.state_dict()}
        atomic_torch_save(state, checkpoint)
        evaluate(encoder, loaders, config, condition, seed, device, handle)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--condition", type=TableS2Condition, choices=tuple(TableS2Condition))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.task_index is not None and (args.condition is not None or args.seeds is not None):
        parser.error("--task-index cannot be combined with --condition or --seeds")
    return args


def selected_config(config: TableS2Config, args: argparse.Namespace) -> TableS2Config:
    if args.task_index is not None:
        condition, seed = config.task(args.task_index)
        conditions = (condition,)
        seeds = (seed,)
    else:
        conditions = (args.condition,) if args.condition is not None else config.conditions
        seeds = args.seeds if args.seeds is not None else config.seeds
    values = config.model_dump()
    values["conditions"] = conditions
    values["seeds"] = seeds
    return TableS2Config.model_validate(values)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    args = parse_arguments()
    config = selected_config(load_config(args.config), args)
    save_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    metrics_path = Path(os.environ.get("RLAB_METRICS", str(save_dir / "metrics.jsonl")))
    if metrics_path.exists() and metrics_path.stat().st_size:
        raise FileExistsError(f"metrics already recorded in {metrics_path}")
    effective = config.for_smoke() if args.smoke else config
    record_ablation_run(save_dir, args.config, effective, SOURCE_CONFIG, smoke=args.smoke)
    if args.smoke:
        torch.set_num_threads(1)
    for condition in config.conditions:
        for seed in config.seeds:
            log.info("running %s with seed %d", condition, seed)
            run_experiment(
                config,
                condition=condition,
                seed=seed,
                save_dir=save_dir,
                smoke=args.smoke,
                metrics_path=metrics_path,
                task_index=args.task_index,
            )


if __name__ == "__main__":
    main()
