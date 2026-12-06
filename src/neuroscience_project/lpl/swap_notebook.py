"""Swap stages 2 and 3 as the authors' notebook runs them (`protocol: notebook`).

A port of `notebooks/4 - Comparison to experimental data.ipynb` of the official code
(`0210f55`); names in backticks are the notebook's.

Stage 2 (cell 30): a dense layer WITH bias on the detached, slot-pooled last feature map
(`get_conv_embedding`). Two different augmented views of every image, each placed at X1, Xc or
X2 chosen independently (`embedding_transform_random`). Loss on the dense outputs z1, z2:
    pull · mse(z1, z2) + push · hebbian(cat(z1, z2)) + decorr · decorr(cat(z1, z2)),
Adam at the pretraining learning rate with weight decay on the weights only.

Stage 3 (`dicarlo_protocol`, cell 43): one fixed set of image pairs (a, b). Every step passes
each image at the centre, its non-swap and its swap position. For the eight conv blocks
(global average pool, gradient kept inside each block) and the dense layer alike:
    pull = mean of mse(a_c.detach(), a_nonswap), mse(a_c.detach(), b_swap),
                   mse(b_c.detach(), b_nonswap), mse(b_c.detach(), a_swap)
    loss = pull · pull + push · hebbian(all outputs) + decorr · decorr(all outputs),
summed over the nine layers; the dense layer steps with SGD (weight decay on the weights), the
conv blocks with the Adam restored from pretraining. The notebook's eight separate terms over
pair sets 1 and 2 (divided by 8) equal this mean over both sets, which are the same size.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from neuroscience_project.lpl.convnet import parameter_groups
from neuroscience_project.lpl.data import LabelledImages
from neuroscience_project.lpl.rule import (
    LayerLoss,
    LPLConfig,
    decorrelation_loss,
    hebbian_variance_loss,
    pooled_activity,
)
from neuroscience_project.lpl.swap_canvas import (
    ImagePairs,
    PairSets,
    Position,
    alternating_positions,
    place_at,
    place_on_canvas,
    slots_at,
)
from neuroscience_project.lpl.swap_config import CanvasSettings, SwapConfig
from neuroscience_project.lpl.swap_train import SwapNetwork, slot_pooled

# Image a and image b of every pair, at the centre, the non-swap and the swap position.
GROUPS_PER_EXPOSURE = 6


def random_position_canvases(
    images: Tensor, canvas: CanvasSettings, generator: torch.Generator
) -> Tensor:
    """`embedding_transform_random`: every image at X1, Xc or X2, each equally likely."""
    slots = torch.tensor([canvas.x1_slot, canvas.centre_slot, canvas.x2_slot])
    picks = torch.randint(len(slots), (images.shape[0],), generator=generator)
    return place_on_canvas(images, slots[picks], canvas)


def regularised_loss(pull: Tensor, outputs: Tensor, lpl: LPLConfig) -> LayerLoss:
    """A pull term plus the Hebbian and decorrelation terms of all `outputs` taken together."""
    coefficients = lpl.coefficients
    hebbian = hebbian_variance_loss(outputs, lpl.variance_epsilon)
    decorrelation = decorrelation_loss(outputs)
    total = (
        coefficients.predictive * pull
        + coefficients.hebbian * hebbian
        + coefficients.decorrelation * decorrelation
    )
    return LayerLoss(pull, hebbian, decorrelation, total)


def two_view_loss(first: Tensor, second: Tensor, lpl: LPLConfig) -> LayerLoss:
    """Stage 2: prediction between the two views, the other terms on both views at once."""
    pull = functional.mse_loss(first, second)
    return regularised_loss(pull, torch.cat([first, second]), lpl)


def dense_adam(dense: nn.Linear, config: SwapConfig) -> torch.optim.Adam:
    """Stage 2: `Adam(lr=hparams.learning_rate, weight_decay=hparams.weight_decay)`."""
    groups = parameter_groups([dense])
    return torch.optim.Adam(
        groups, lr=config.dense.learning_rate, weight_decay=config.notebook.weight_decay
    )


def dense_sgd(dense: nn.Linear, config: SwapConfig) -> torch.optim.SGD:
    """Stage 3: `SGD(lr=learning_rate_dense, weight_decay=weight_decay)`."""
    groups = parameter_groups([dense])
    return torch.optim.SGD(
        groups, lr=config.swap.dense_learning_rate, weight_decay=config.notebook.weight_decay
    )


def notebook_pairs(
    images: LabelledImages[Tensor], config: SwapConfig, device: torch.device
) -> PairSets:
    """Consecutive images as the notebook cuts its batch: P1, N1, P2, N2, PC, NC.

    Set 1 swaps at X1 and set 2 at X2. Pairs are whatever images sit next to each other; unlike
    the methods protocol, nothing makes their classes differ.
    """
    per_set = config.swap.swap_pairs // 2
    controls = config.swap.control_pairs
    start = config.notebook.first_image
    swap_count = 4 * per_set
    stop = start + swap_count + 2 * controls
    if stop > len(images):
        raise ValueError(f"images {start}-{stop - 1} asked of a split of {len(images)}")
    stacked = torch.stack([images[index][0] for index in range(start, stop)]).to(device)
    first_one, second_one, first_two, second_two = stacked[:swap_count].split(per_set)
    first_control, second_control = stacked[swap_count:].split(controls)
    swap = ImagePairs(
        torch.cat([first_one, first_two]),
        torch.cat([second_one, second_two]),
        alternating_positions(2 * per_set),
    )
    control = ImagePairs(first_control, second_control, alternating_positions(controls))
    return PairSets(swap, control)


@dataclass(frozen=True)
class SwapOutputs:
    """One layer's outputs (pairs × units each) for image a and b of every swap pair."""

    centre_first: Tensor
    centre_second: Tensor
    nonswap_first: Tensor
    nonswap_second: Tensor
    swap_first: Tensor
    swap_second: Tensor

    @staticmethod
    def split(stacked: Tensor) -> "SwapOutputs":
        """Undo the stacking of `swap_canvases` on a layer's output."""
        groups = stacked.chunk(GROUPS_PER_EXPOSURE)
        return SwapOutputs(*groups)


def swap_canvases(pairs: ImagePairs, canvas: CanvasSettings) -> Tensor:
    """Every swap pair's six canvases, stacked in the order of `SwapOutputs`' fields."""
    swap_slots = slots_at(pairs.swap_positions, canvas)
    nonswap_slots = slots_at(pairs.nonswap_positions(), canvas)
    groups = [
        place_at(pairs.first, Position.CENTRE, canvas),
        place_at(pairs.second, Position.CENTRE, canvas),
        place_on_canvas(pairs.first, nonswap_slots, canvas),
        place_on_canvas(pairs.second, nonswap_slots, canvas),
        place_on_canvas(pairs.first, swap_slots, canvas),
        place_on_canvas(pairs.second, swap_slots, canvas),
    ]
    return torch.cat(groups)


def layer_outputs(network: SwapNetwork, canvases: Tensor) -> list[Tensor]:
    """`get_conv_embedding(train_conv=True)`: every block's pooled output, then the dense layer.

    Each block's output is detached before the next block, and the dense layer reads the
    detached, slot-pooled last map, so every layer's loss stays in that layer.
    """
    outputs: list[Tensor] = []
    hidden = canvases
    for block in network.blocks:
        block_output = block(hidden)
        outputs.append(pooled_activity(block_output))
        hidden = block_output.detach()
    last_map = slot_pooled(hidden).flatten(start_dim=1)
    outputs.append(network.dense(last_map))
    return outputs


def swap_pull_loss(outputs: SwapOutputs) -> Tensor:
    """The centre response, detached, as target of what came before the saccade.

    From the non-swap position the same image came before; from the swap position the other.
    """
    target_first = outputs.centre_first.detach()
    target_second = outputs.centre_second.detach()
    terms = [
        functional.mse_loss(target_first, outputs.nonswap_first),
        functional.mse_loss(target_first, outputs.swap_second),
        functional.mse_loss(target_second, outputs.nonswap_second),
        functional.mse_loss(target_second, outputs.swap_first),
    ]
    return torch.stack(terms).mean()


def exposure_losses(layers: list[Tensor], lpl: LPLConfig) -> list[LayerLoss]:
    """The loss of every layer for one exposure, from its stacked outputs."""
    return [
        regularised_loss(swap_pull_loss(SwapOutputs.split(stacked)), stacked, lpl)
        for stacked in layers
    ]


def exposure_update(
    network: SwapNetwork, dense_optimizer: torch.optim.Optimizer, losses: list[LayerLoss]
) -> None:
    """One step of both optimisers on the sum of all layers' losses."""
    total = torch.stack([layer_loss.total for layer_loss in losses]).sum()
    dense_optimizer.zero_grad()
    network.conv_optimizer.zero_grad()
    total.backward()
    dense_optimizer.step()
    network.conv_optimizer.step()
