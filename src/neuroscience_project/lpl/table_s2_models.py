"""Block-local ResNet-18, AlexNet and VGG-11 for the Batch D CIFAR-10 extensions."""

from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional
from torchvision.models.resnet import BasicBlock

from neuroscience_project.lpl.convnet import (
    IMAGE_CHANNELS,
    VGG11_CHANNELS,
    VGG11_POOLING,
    conv_block,
    vgg11_blocks,
)
from neuroscience_project.lpl.rule import (
    LPLConfig,
    layer_local_forward,
    lpl_layer_loss,
    pooled_activity,
)
from neuroscience_project.lpl.table_s2_config import TableS2Condition


def _scaled_channels(channels: tuple[int, ...], multiplier: float) -> tuple[int, ...]:
    # LPL decorrelation needs at least two channels, including in the smoke run.
    return tuple(max(2, round(count * multiplier)) for count in channels)


class LayerLocalEncoder(nn.Module):
    """A representation per block and a stop-gradient boundary between blocks."""

    def __init__(self, blocks: list[nn.Module] | nn.ModuleList) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, images: Tensor) -> list[Tensor]:
        return layer_local_forward(self.blocks, images)


def _residual_block(inputs: int, outputs: int, stride: int) -> BasicBlock:
    downsample = None
    if stride != 1 or inputs != outputs:
        downsample = nn.Sequential(
            OrderedDict(
                [
                    ("conv", nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False)),
                    ("bn", nn.BatchNorm2d(outputs)),
                ]
            )
        )
    return BasicBlock(inputs, outputs, stride=stride, downsample=downsample)


class LayerLocalResNet(LayerLocalEncoder):
    """CIFAR ResNet-18 with local losses after each of its eight residual blocks.

    The released LPL module explicitly disallows local ResNet training. Here the CIFAR
    stem (3x3 with stride 1 and no max pooling) shares the first block's objective.
    Each residual block's main and skip paths receive gradient within that block.
    """

    def __init__(self, width_multiplier: float = 1.0) -> None:
        widths = _scaled_channels((64, 128, 256, 512), width_multiplier)
        stem = nn.Sequential(
            OrderedDict(
                [
                    ("conv", nn.Conv2d(IMAGE_CHANNELS, widths[0], 3, padding=1, bias=False)),
                    ("bn", nn.BatchNorm2d(widths[0])),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )
        blocks: list[nn.Module] = []
        inputs = widths[0]
        for stage, outputs in enumerate(widths):
            stride = 1 if stage == 0 else 2
            first = _residual_block(inputs, outputs, stride)
            blocks.append(nn.Sequential(stem, first) if stage == 0 else first)
            blocks.append(_residual_block(outputs, outputs, stride=1))
            inputs = outputs
        super().__init__(blocks)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")


def _alex_block(
    inputs: int, outputs: int, kernel: int, *, padding: int, pool: bool = False
) -> nn.Sequential:
    conv = nn.Conv2d(inputs, outputs, kernel, padding=padding)
    pooling = nn.MaxPool2d(3, stride=2) if pool else nn.Identity()
    return nn.Sequential(conv, nn.ReLU(inplace=True), pooling)


class LayerLocalAlexNet(LayerLocalEncoder):
    """Seven convolutional blocks with global average pooling at each local output.

    The official encoder starts with stride 4. Stride 1 leaves a 3x3 grid for the
    adaptive 6x6 pool on 32x32 inputs and preserves the 4096-wide convolutional tails.
    """

    def __init__(self, width_multiplier: float = 1.0) -> None:
        first, second, third, fourth, fifth, tail, final = _scaled_channels(
            (64, 192, 384, 256, 256, 4096, 4096), width_multiplier
        )
        super().__init__(
            [
                _alex_block(IMAGE_CHANNELS, first, 11, padding=2, pool=True),
                _alex_block(first, second, 5, padding=2, pool=True),
                _alex_block(second, third, 3, padding=1),
                _alex_block(third, fourth, 3, padding=1),
                _alex_block(fourth, fifth, 3, padding=2, pool=True),
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(6),
                    nn.Dropout(0.5),
                    nn.Conv2d(fifth, tail, 6),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(nn.Dropout(0.5), nn.Conv2d(tail, final, 1), nn.ReLU(inplace=True)),
            ]
        )


def build_encoder(condition: TableS2Condition, width_multiplier: float = 1.0) -> LayerLocalEncoder:
    if condition is TableS2Condition.RESNET_LPL:
        return LayerLocalResNet(width_multiplier)
    if condition is TableS2Condition.ALEXNET_LPL:
        return LayerLocalAlexNet(width_multiplier)
    if width_multiplier == 1.0:
        return LayerLocalEncoder(vgg11_blocks())
    widths = _scaled_channels(VGG11_CHANNELS, width_multiplier)
    inputs = (IMAGE_CHANNELS, *widths[:-1])
    layout = zip(inputs, widths, VGG11_POOLING, strict=True)
    return LayerLocalEncoder(
        [conv_block(before, after, pool, bias=True) for before, after, pool in layout]
    )


def _vicreg_regularizers(z: Tensor) -> tuple[Tensor, Tensor]:
    centered = z - z.mean(dim=0)
    degrees_of_freedom = centered.shape[0] - 1
    variance = centered.square().sum(dim=0) / degrees_of_freedom
    std_penalty = functional.relu(1.0 - (variance + 1e-4).sqrt()).mean()
    covariance = centered.T @ centered / degrees_of_freedom
    off_diagonal = covariance - covariance.diagonal().diag()
    covariance_penalty = off_diagonal.square().sum() / z.shape[1]
    return std_penalty, covariance_penalty


def vicreg_loss(
    z1: Tensor, z2: Tensor, sim_coeff: float = 25.0, std_coeff: float = 25.0, cov_coeff: float = 1.0
) -> Tensor:
    """Bardes et al. (2022), using unbiased batch statistics and an epsilon of 1e-4."""
    if z1.ndim != 2 or z1.shape != z2.shape or z1.shape[0] < 2 or z1.shape[1] < 1:
        raise ValueError("VICReg requires matching (batch, features) inputs with batch >= 2")
    # Half precision can overflow in covariance even when its normalized result is finite.
    if z1.dtype in (torch.float16, torch.bfloat16):
        z1 = z1.float()
    if z2.dtype in (torch.float16, torch.bfloat16):
        z2 = z2.float()
    invariance = functional.mse_loss(z1, z2)
    first_std, first_cov = _vicreg_regularizers(z1)
    second_std, second_cov = _vicreg_regularizers(z2)
    std_penalty = (first_std + second_std) / 2
    cov_penalty = first_cov + second_cov
    return sim_coeff * invariance + std_coeff * std_penalty + cov_coeff * cov_penalty


def train_step(
    encoder: LayerLocalEncoder,
    optimizer: torch.optim.Optimizer,
    views: tuple[Tensor, Tensor],
    condition: TableS2Condition,
) -> dict[str, float]:
    """Train each block on its own objective and update all parameters after the pair."""
    first, second = views
    optimizer.zero_grad()
    lpl_config = LPLConfig()
    losses = []
    for block in encoder.blocks:
        first_hidden = block(first)
        second_hidden = block(second)
        first_features = pooled_activity(first_hidden)
        second_features = pooled_activity(second_hidden)
        if condition is TableS2Condition.VGG11_VICREG:
            loss = vicreg_loss(first_features, second_features)
        else:
            loss = lpl_layer_loss(first_features, second_features, lpl_config).total
        # Backpropagate now so a full batch can release this block's saved activations.
        loss.backward()
        losses.append(loss.detach())
        first, second = first_hidden.detach(), second_hidden.detach()
    detached = torch.stack(losses)
    if not torch.isfinite(detached).all():
        raise FloatingPointError(f"non-finite block loss for {condition}")
    optimizer.step()
    return {f"train/loss_l{index}": value for index, value in enumerate(detached.tolist(), 1)}
