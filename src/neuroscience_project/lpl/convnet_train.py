"""One training epoch of the layer-local conv net, for any trained condition."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from neuroscience_project.lpl.convnet import (
    Condition,
    classifier_heads,
    lpl_step,
    parameter_groups,
    supervised_step,
    vgg11_blocks,
)
from neuroscience_project.lpl.convnet_config import ConvNetConfig, TrainingSettings
from neuroscience_project.lpl.data import loader_generator, seed_data_loader_worker
from neuroscience_project.lpl.image_data import pretrain_pairs
from neuroscience_project.lpl.rule import LayerLossValues
from neuroscience_project.lpl.run_setup import atomic_torch_save

TRAIN_PREFIX = "train"
# A dataset item is ((view, view), int label); the default collate stacks the labels.
PairItem = tuple[tuple[Tensor, Tensor], int]
PairBatch = tuple[tuple[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class Network:
    """The conv blocks and, for the supervised baseline only, their linear heads."""

    blocks: nn.ModuleList
    heads: nn.ModuleList | None

    def modules(self) -> list[nn.Module]:
        if self.heads is None:
            return [self.blocks]
        return [self.blocks, self.heads]


def build_network(condition: Condition, device: torch.device, conv_bias: bool = True) -> Network:
    """A freshly initialised network for a condition, from the current global seed."""
    blocks = vgg11_blocks(conv_bias).to(device)
    heads = classifier_heads().to(device) if condition is Condition.SUPERVISED else None
    return Network(blocks, heads)


def build_optimizer(network: Network, training: TrainingSettings) -> torch.optim.Adam:
    """Adam with coupled L2 on weights only; the epoch loop sets the learning rate."""
    groups = parameter_groups(network.modules())
    return torch.optim.Adam(
        groups,
        lr=training.learning_rate,
        betas=training.adam_betas,
        weight_decay=training.weight_decay,
    )


@dataclass(frozen=True)
class EpochData:
    """The pretraining batches and the generator that fixes their order and augmentations."""

    loader: Iterable[PairBatch]
    generator: torch.Generator


def pretrain_data(config: ConvNetConfig, seed: int) -> EpochData:
    """Shuffled batches of view pairs of the configured dataset.

    A resumable run reseeds the generator before every epoch (convnet_resume.py); its workers
    must then start anew each epoch to take their seeds from it, so they do not persist.
    """
    num_workers = config.data.num_workers
    generator = loader_generator(seed)
    loader: DataLoader[PairItem] = DataLoader(
        pretrain_pairs(config.data.dataset, config.data.root),
        batch_size=config.training.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0 and not config.training.resumable,
        worker_init_fn=seed_data_loader_worker,
        generator=generator,
    )
    return EpochData(loader, generator)


class EpochMeans:
    """Batch-size-weighted means of per-step values over one epoch."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.samples = 0
        self.steps = 0

    def add(self, values: dict[str, float], batch_size: int) -> None:
        for name, step_value in values.items():
            if not math.isfinite(step_value):
                raise FloatingPointError(f"{name} is {step_value} at epoch step {self.steps}")
            self.sums[name] = self.sums.get(name, 0.0) + step_value * batch_size
        self.samples += batch_size
        self.steps += 1

    def means(self) -> dict[str, float]:
        return {name: total / self.samples for name, total in self.sums.items()}


def lpl_values(layer_losses: list[LayerLossValues]) -> dict[str, float]:
    values: dict[str, float] = {}
    for block, losses in enumerate(layer_losses, start=1):
        values[f"{TRAIN_PREFIX}/pred_l{block}"] = losses.predictive
        values[f"{TRAIN_PREFIX}/hebb_l{block}"] = losses.hebbian
        values[f"{TRAIN_PREFIX}/decorr_l{block}"] = losses.decorrelation
        values[f"{TRAIN_PREFIX}/loss_l{block}"] = losses.total
    return values


def supervised_values(block_losses: list[float]) -> dict[str, float]:
    return {f"{TRAIN_PREFIX}/ce_l{block}": loss for block, loss in enumerate(block_losses, start=1)}


def train_step(
    network: Network,
    optimizer: torch.optim.Optimizer,
    batch: PairBatch,
    config: ConvNetConfig,
    device: torch.device,
) -> dict[str, float]:
    """One optimiser step of the configured condition; returns its named losses."""
    (first_view, second_view), labels = batch
    views = (first_view.to(device, non_blocking=True), second_view.to(device, non_blocking=True))
    if network.heads is not None:
        labels_on_device = labels.to(device, non_blocking=True)
        block_losses = supervised_step(
            network.blocks, network.heads, optimizer, views, labels_on_device
        )
        return supervised_values(block_losses)
    lpl_config = config.lpl_config()
    if lpl_config is None:
        raise ValueError(f"condition {config.condition} has no training step")
    shuffle = config.condition.shuffles_positives
    layer_losses = lpl_step(network.blocks, optimizer, views, lpl_config, shuffle)
    return lpl_values(layer_losses)


def train_epoch(
    network: Network,
    optimizer: torch.optim.Optimizer,
    loader: Iterable[PairBatch],
    config: ConvNetConfig,
    device: torch.device,
) -> EpochMeans:
    """Train on the loader once, or for `max_steps_per_epoch` batches in a smoke run."""
    epoch_means = EpochMeans()
    max_steps = config.training.max_steps_per_epoch
    for batch in loader:
        step_values = train_step(network, optimizer, batch, config, device)
        epoch_means.add(step_values, batch_size=batch[1].shape[0])
        if max_steps is not None and epoch_means.steps >= max_steps:
            break
    return epoch_means


def save_checkpoint(
    network: Network,
    path: Path,
    condition: Condition,
    seed: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """The final weights (and optionally Adam's state), for the test evaluation and the swap."""
    state: dict[str, object] = {
        "condition": str(condition),
        "seed": seed,
        "blocks": network.blocks.state_dict(),
    }
    if network.heads is not None:
        state["heads"] = network.heads.state_dict()
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    atomic_torch_save(state, path)
