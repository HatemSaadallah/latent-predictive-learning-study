"""The swap network and its two training stages (Methods; Supp. Note S5).

Stage 2 trains a dense layer on the frozen conv blocks' 13 × 1 × 512 canvas map with the LPL
loss, on "true" transitions: one augmented image at X1 or X2, then the same image at Xc.
At 32 px the last block gives that map directly; at 96 px it gives 39 × 3 and each slot's
3 × 3 cells are averaged, as the authors' notebook does with `AdaptiveAvgPool2d((13, 1))`.
Stage 3 runs the swap exposures: the conv blocks keep learning layer-locally with Adam restored
from pretraining, the dense layer with SGD, both on the LPL loss.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import DataLoader

from neuroscience_project.lpl.convnet import VGG11_CHANNELS, set_learning_rate, vgg11_blocks
from neuroscience_project.lpl.convnet_train import EpochMeans, Network, build_optimizer
from neuroscience_project.lpl.data import (
    SplitName,
    loader_generator,
    seed_data_loader_worker,
    view_transform,
)
from neuroscience_project.lpl.image_data import image_format, split_images
from neuroscience_project.lpl.rule import LPLConfig, layer_local_step, lpl_layer_loss
from neuroscience_project.lpl.swap_canvas import Position, place_at, place_on_canvas
from neuroscience_project.lpl.swap_config import Rule, SwapConfig

DENSE_PREFIX = "dense"
SWAP_PREFIX = "exposure"


@dataclass(frozen=True)
class SwapNetwork:
    """The pretrained bias-free conv blocks, their restored Adam, and the dense output layer."""

    blocks: nn.ModuleList
    conv_optimizer: torch.optim.Optimizer
    dense: nn.Linear


def slot_pooled(feature_map: Tensor) -> Tensor:
    """One vector per canvas slot (B × C × slots × 1) from the last block's map.

    The canvas is one image wide, so a slot covers as many map rows as the map has columns:
    one at 32 px (nothing to pool), three at 96 px (the mean of the slot's 3 × 3 cells).
    """
    width = feature_map.shape[-1]
    if width == 1:
        return feature_map
    return functional.avg_pool2d(feature_map, kernel_size=width)


def conv_map(blocks: nn.ModuleList, canvases: Tensor) -> Tensor:
    """The last block's slot-pooled feature map, flattened (B × 512·13); no gradient."""
    hidden = canvases
    with torch.no_grad():
        for block in blocks:
            hidden = block(hidden)
    return slot_pooled(hidden).flatten(start_dim=1)


def conv_map_in_chunks(blocks: nn.ModuleList, canvases: Tensor, chunk_size: int | None) -> Tensor:
    """`conv_map`, `chunk_size` canvases at a time; None passes the whole batch at once.

    The frozen blocks treat every canvas alone, so only the memory changes.
    """
    if chunk_size is None:
        return conv_map(blocks, canvases)
    return torch.cat([conv_map(blocks, chunk) for chunk in canvases.split(chunk_size)])


@torch.no_grad()
def responses(network: SwapNetwork, canvases: Tensor, batch_size: int) -> Tensor:
    """The dense layer's outputs (B × units) for a stack of canvases, in batches."""
    outputs = [
        network.dense(conv_map(network.blocks, chunk)) for chunk in canvases.split(batch_size)
    ]
    return torch.cat(outputs)


def load_swap_network(config: SwapConfig, seed: int, device: torch.device) -> SwapNetwork:
    """Stage-1 weights and Adam state of a seed, plus a fresh dense layer from the global seed."""
    pretraining = config.pretraining()
    state = torch.load(config.checkpoint_path(seed), map_location=device, weights_only=True)
    blocks = vgg11_blocks(pretraining.network.conv_bias).to(device)
    blocks.load_state_dict(state["blocks"])
    conv_optimizer = build_optimizer(Network(blocks, None), pretraining.training)
    conv_optimizer.load_state_dict(state["optimizer"])
    set_learning_rate(conv_optimizer, config.swap.conv_learning_rate)
    map_units = VGG11_CHANNELS[-1] * config.canvas.slots
    bias = config.protocol.dense_has_bias
    dense = nn.Linear(map_units, config.dense.output_units, bias=bias).to(device)
    return SwapNetwork(blocks, conv_optimizer, dense)


def dense_step(
    dense: nn.Linear,
    optimizer: torch.optim.Optimizer,
    maps: tuple[Tensor, Tensor],
    lpl: LPLConfig,
    prefix: str,
) -> dict[str, float]:
    """One SGD step of the dense layer on the LPL loss of its outputs before and after."""
    before, after = maps
    layer_loss = lpl_layer_loss(dense(before), dense(after), lpl)
    optimizer.zero_grad()
    layer_loss.total.backward()
    optimizer.step()
    return {
        f"{prefix}/pred": layer_loss.predictive.item(),
        f"{prefix}/hebb": layer_loss.hebbian.item(),
        f"{prefix}/decorr": layer_loss.decorrelation.item(),
        f"{prefix}/loss": layer_loss.total.item(),
    }


def dense_loader(config: SwapConfig, seed: int, num_workers: int) -> DataLoader[tuple[Tensor, int]]:
    """Shuffled single augmented views of the pretraining images (40k CIFAR-10, 95k STL-10)."""
    dataset = config.data.dataset
    transform = view_transform(image_format(dataset))
    images = split_images(dataset, SplitName.PRETRAIN, transform, config.data.root)
    return DataLoader(
        images,
        batch_size=config.dense.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_data_loader_worker,
        generator=loader_generator(seed),
    )


def saccade_canvases(
    images: Tensor, config: SwapConfig, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Each image at X1 or X2 (equally likely), then the same image at the centre."""
    canvas = config.canvas
    at_x1 = torch.rand(images.shape[0], generator=generator) < 0.5
    slots = torch.where(at_x1, canvas.x1_slot, canvas.x2_slot)
    return place_on_canvas(images, slots, canvas), place_at(images, Position.CENTRE, canvas)


def train_dense_epoch(
    network: SwapNetwork,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[tuple[Tensor, int]],
    config: SwapConfig,
    generator: torch.Generator,
) -> EpochMeans:
    """One stage-2 epoch (or `max_steps_per_epoch` batches in a smoke run)."""
    device = next(network.dense.parameters()).device
    lpl = config.lpl_config(Rule.LPL)
    epoch_means = EpochMeans()
    for images, _ in loader:
        before, after = saccade_canvases(images.to(device, non_blocking=True), config, generator)
        chunk_size = config.dense.conv_batch_size
        maps = (
            conv_map_in_chunks(network.blocks, before, chunk_size),
            conv_map_in_chunks(network.blocks, after, chunk_size),
        )
        step_values = dense_step(network.dense, optimizer, maps, lpl, DENSE_PREFIX)
        epoch_means.add(step_values, batch_size=images.shape[0])
        if epoch_means.steps == config.dense.max_steps_per_epoch:
            break
    return epoch_means


def exposure_step(
    network: SwapNetwork,
    dense_optimizer: torch.optim.Optimizer,
    transitions: tuple[Tensor, Tensor],
    lpl: LPLConfig,
) -> dict[str, float]:
    """One swap exposure: both layers learn from the same (pre-update) activity."""
    before, after = transitions
    maps = (conv_map(network.blocks, before), conv_map(network.blocks, after))
    layer_losses = layer_local_step(network.blocks, network.conv_optimizer, before, after, lpl)
    values = dense_step(network.dense, dense_optimizer, maps, lpl, SWAP_PREFIX)
    values[f"{SWAP_PREFIX}/conv_loss_l8"] = layer_losses[-1].total
    return values
