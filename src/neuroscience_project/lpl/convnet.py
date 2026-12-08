"""The VGG-11 conv net of Halvagal & Zenke (2023) and its training conditions.

The official `VGG11Encoder` uses eight `Conv3x3 -> ReLU -> [MaxPool 2x2]` blocks with
default PyTorch init. Layer-local training applies a loss at each pooled output z^(l) and
detaches the input to each subsequent block. End-to-end training backpropagates the loss
at z^(8) through the entire encoder.

Supervised training uses a linear classifier at each trained output and averages the
cross-entropy over both views. The layer-local contrastive baseline uses a projector at
each block.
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
    final_block_activity,
    layer_local_forward,
    layer_local_step,
    lpl_layer_loss,
    step_layer_losses,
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
    LPL_E2E = "lpl_e2e"
    SUPERVISED_E2E = "supervised_e2e"
    CONTRASTIVE = "contrastive"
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

    @property
    def end_to_end(self) -> bool:
        return self in (Condition.LPL_E2E, Condition.SUPERVISED_E2E)

    @property
    def uses_labels(self) -> bool:
        return self in (Condition.SUPERVISED, Condition.SUPERVISED_E2E)

    def ablation(self) -> Ablation | None:
        """The LPL coefficient setting of an LPL condition; None for the others."""
        by_condition = {
            Condition.LPL: Ablation.LPL,
            Condition.LPL_E2E: Ablation.LPL,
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


def classifier_heads(*, end_to_end: bool = False) -> nn.ModuleList:
    """Linear read-outs for the blocks that receive a supervised objective."""
    channels = VGG11_CHANNELS[-1:] if end_to_end else VGG11_CHANNELS
    return nn.ModuleList([nn.Linear(count, NUM_CLASSES) for count in channels])


def contrastive_projectors(bias: bool) -> nn.ModuleList:
    """The official VGG projectors, with hidden width 2048 and output width 256."""
    return nn.ModuleList(
        [
            nn.Sequential(
                nn.Linear(channels, 2048, bias=bias),
                nn.ReLU(inplace=True),
                nn.Linear(2048, 256, bias=bias),
                nn.ReLU(inplace=True),
            )
            for channels in VGG11_CHANNELS
        ]
    )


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
    *,
    end_to_end: bool = False,
) -> list[LayerLossValues]:
    """One LPL step on a batch of view pairs."""
    first_view, second_view = views
    if end_to_end:
        first = final_block_activity(blocks, first_view)
        second = final_block_activity(blocks, second_view)
        loss = lpl_layer_loss(first, second, config)
        return step_layer_losses(optimizer, [loss])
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
    *,
    end_to_end: bool = False,
) -> list[float]:
    """One supervised step, returning cross-entropy for the trained blocks."""
    if end_to_end:
        first_activities = [final_block_activity(blocks, views[0])]
        second_activities = [final_block_activity(blocks, views[1])]
    else:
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
