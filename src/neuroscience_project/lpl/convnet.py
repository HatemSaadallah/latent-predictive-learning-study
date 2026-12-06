"""The layer-local VGG-11 conv net of Halvagal & Zenke (2023) and its training conditions.

The network is the official `VGG11Encoder` in its layer-local form (Supp. Note S5,
`models/encoders.py`): the eight VGG-11 conv blocks `Conv3x3 -> ReLU -> [MaxPool 2x2]`, no
batch norm, no dropout, no fully connected layers, default PyTorch init. Every block is
trained in parallel on its own loss at its pooled output z^(l); `rule.layer_local_forward`
detaches each block's output before the next block sees it.

The conditions are the paper's ablations (ED Fig. 9) plus the baselines of plan §1.2. The
supervised baseline is the code's `SupervisedBaseline`: one linear head per block on z^(l),
cross-entropy averaged over the two views, with the same detaching between blocks.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn import functional

from neuroscience_project.lpl.rule import (
    Ablation,
    LayerLossValues,
    LPLConfig,
    layer_local_forward,
    layer_local_step,
)

IMAGE_CHANNELS = 3
NUM_CLASSES = 10
VGG11_CHANNELS = (64, 128, 256, 256, 512, 512, 512, 512)
VGG11_POOLING = (True, True, False, True, False, True, False, True)
# The code's optimiser param groups skip weight decay for names containing these.
NO_WEIGHT_DECAY_NAMES = ("bias", "bn", "norm")


class Condition(StrEnum):
    """What a run trains, selected by the `condition` flag of the config."""

    LPL = "lpl"
    PRED_OFF = "pred_off"
    HEBB_OFF = "hebb_off"
    DECORR_OFF = "decorr_off"
    # Full LPL, but view 2 is permuted within the batch in the predictive term.
    LPL_SHUFFLED = "lpl_shuffled"
    SUPERVISED = "supervised"
    # The network at its seeded initialisation, never trained (not in the paper).
    RANDOM_INIT = "random_init"
    # No network: the probe reads the normalised pixels.
    PIXELS = "pixels"

    @property
    def uses_network(self) -> bool:
        return self is not Condition.PIXELS

    @property
    def trains_network(self) -> bool:
        return self not in (Condition.RANDOM_INIT, Condition.PIXELS)

    @property
    def shuffles_positives(self) -> bool:
        return self is Condition.LPL_SHUFFLED

    def ablation(self) -> Ablation | None:
        """The LPL coefficient setting of an LPL condition; None for the others."""
        by_condition = {
            Condition.LPL: Ablation.LPL,
            Condition.PRED_OFF: Ablation.PRED_OFF,
            Condition.HEBB_OFF: Ablation.HEBB_OFF,
            Condition.DECORR_OFF: Ablation.DECORR_OFF,
            Condition.LPL_SHUFFLED: Ablation.LPL,
        }
        return by_condition.get(self)


def conv_block(in_channels: int, out_channels: int, pooling: bool, bias: bool) -> nn.Sequential:
    """One VGG block: 3x3 conv (padding 1), ReLU, then 2x2 max pooling or nothing."""
    pool: nn.Module = nn.MaxPool2d(kernel_size=2, stride=2) if pooling else nn.Identity()
    convolution = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=bias)
    return nn.Sequential(convolution, nn.ReLU(inplace=True), pool)


def vgg11_blocks(conv_bias: bool = True) -> nn.ModuleList:
    """The eight VGG-11 conv blocks with PyTorch's default init (from the global seed).

    The swap experiment (Fig. 4) removes the biases, so that the empty canvas around an image
    gives exactly zero activity and no boundary effects.
    """
    in_channels = (IMAGE_CHANNELS, *VGG11_CHANNELS[:-1])
    layout = zip(in_channels, VGG11_CHANNELS, VGG11_POOLING, strict=True)
    blocks = [conv_block(inputs, outputs, pool, conv_bias) for inputs, outputs, pool in layout]
    return nn.ModuleList(blocks)


def classifier_heads() -> nn.ModuleList:
    """The supervised baseline's linear read-out of every block's z^(l)."""
    return nn.ModuleList([nn.Linear(channels, NUM_CLASSES) for channels in VGG11_CHANNELS])


def parameter_groups(modules: Iterable[nn.Module]) -> list[dict[str, list[nn.Parameter] | float]]:
    """Adam param groups: weights get the optimiser's weight decay, biases get none."""
    decayed: list[nn.Parameter] = []
    not_decayed: list[nn.Parameter] = []
    for module in modules:
        for name, parameter in module.named_parameters():
            if any(skipped in name for skipped in NO_WEIGHT_DECAY_NAMES):
                not_decayed.append(parameter)
            else:
                decayed.append(parameter)
    return [{"params": decayed}, {"params": not_decayed, "weight_decay": 0.0}]


@dataclass(frozen=True)
class LearningRateSchedule:
    """pl_bolts 0.5.0 `LinearWarmupCosineAnnealingLR` in its closed form, stepped per epoch.

    Epoch e < W: start + e (base − start) / (W − 1), so epoch 0 trains at `warmup_start`.
    Epoch e ≥ W: final + (base − final)(1 + cos(π (e − W) / (E − W))) / 2.
    """

    base: float
    warmup_start: float
    final: float
    warmup_epochs: int
    max_epochs: int

    def __post_init__(self) -> None:
        # pl_bolts divides by W − 1, so a one-epoch warmup is undefined there too.
        if self.warmup_epochs == 1:
            raise ValueError("warmup_epochs must be 0 or at least 2")

    def at_epoch(self, epoch: int) -> float:
        if not 0 <= epoch < self.max_epochs:
            raise ValueError(f"epoch {epoch} is outside 0..{self.max_epochs - 1}")
        if epoch < self.warmup_epochs:
            warmup_slope = (self.base - self.warmup_start) / (self.warmup_epochs - 1)
            return self.warmup_start + epoch * warmup_slope
        progress = (epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
        cosine = (1 + math.cos(math.pi * progress)) / 2
        return self.final + (self.base - self.final) * cosine


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def lpl_step(
    blocks: nn.ModuleList,
    optimizer: torch.optim.Optimizer,
    views: tuple[Tensor, Tensor],
    config: LPLConfig,
    shuffle_positives: bool,
) -> list[LayerLossValues]:
    """One layer-local LPL step on a batch of view pairs; returns every block's losses."""
    first_view, second_view = views
    permutation = None
    if shuffle_positives:
        # As in the code: one permutation per step, shared by all blocks.
        permutation = torch.randperm(second_view.shape[0], device=second_view.device)
    return layer_local_step(blocks, optimizer, first_view, second_view, config, permutation)


def supervised_step(
    blocks: nn.ModuleList,
    heads: nn.ModuleList,
    optimizer: torch.optim.Optimizer,
    views: tuple[Tensor, Tensor],
    labels: Tensor,
) -> list[float]:
    """One layer-local supervised step; returns every block's cross-entropy."""
    first_activities = layer_local_forward(blocks, views[0])
    second_activities = layer_local_forward(blocks, views[1])
    block_losses = []
    for head, first, second in zip(heads, first_activities, second_activities, strict=True):
        first_loss = functional.cross_entropy(head(first), labels)
        second_loss = functional.cross_entropy(head(second), labels)
        block_losses.append(0.5 * (first_loss + second_loss))
    stacked_losses = torch.stack(block_losses)
    optimizer.zero_grad()
    stacked_losses.sum().backward()
    optimizer.step()
    return stacked_losses.detach().tolist()


@torch.no_grad()
def block_activities(blocks: nn.ModuleList, images: Tensor) -> list[Tensor]:
    """Every block's z^(l) for a batch of images, without gradients."""
    return layer_local_forward(blocks, images)
