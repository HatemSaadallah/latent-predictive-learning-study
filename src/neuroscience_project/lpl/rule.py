"""Training objectives and block activities for Halvagal & Zenke (2023).

Each layer minimises its own loss on its pooled output z (batch B × units M):

    L = λ_pred · L_pred + λ_Hebb · L_Hebb + λ_decorr · L_decorr

- L_pred is the mean squared difference between z at two consecutive "time points". For the
  conv net these are two augmented views of one image and, as in the official code
  (`models/module.py`), the gradient goes into both views (plan deviation D-C1). For the
  single neuron the past is a constant target, as in Eq. 4 and the toy notebook.
- L_Hebb = mean_i −log(σ_i² + ε), the within-batch variance of each unit. Its gradient
  scales with 1/(σ_i² + ε), so units with small variance are pushed up hardest.
- L_decorr is the mean squared off-diagonal entry of the within-batch covariance matrix, the
  form of the official erratum (plan D-C3).

Layer locality comes from detaching every block's output before it enters the next block, so
each block's parameters only ever see the gradient of their own loss.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum

import torch
from torch import Tensor, nn
from torch.nn import functional

# Official code values: conv net `hebbian_loss` and toy notebook `hebbian_loss` (plan D-C5).
CONV_NET_VARIANCE_EPSILON = 1e-4
TOY_VARIANCE_EPSILON = 1e-8


class TemporalTarget(StrEnum):
    """How the two time points of the predictive term are treated."""

    # Conv net, official code: views are exchangeable, gradient into both, and the Hebbian
    # and decorrelation terms are averaged over the two views.
    SYMMETRIC_VIEWS = "symmetric_views"
    # Eq. 4 and the toy notebook: z(t−Δt) is a constant target and only z(t) is regularised.
    STOP_GRADIENT_PAST = "stop_gradient_past"


@dataclass(frozen=True)
class LPLCoefficients:
    """Weights of the three loss terms. A zero weight switches its term off entirely."""

    predictive: float = 1.0
    hebbian: float = 1.0
    decorrelation: float = 10.0

    def __post_init__(self) -> None:
        weights = (self.predictive, self.hebbian, self.decorrelation)
        if any(weight < 0 for weight in weights):
            raise ValueError(f"LPL coefficients must be non-negative, got {self}")

    @property
    def all_off(self) -> bool:
        """True when every term is switched off, so the loss has nothing to train on."""
        return self.predictive == 0 and self.hebbian == 0 and self.decorrelation == 0


class Ablation(StrEnum):
    """The coefficient settings of the paper's conv-net conditions (plan §1.2)."""

    LPL = "lpl"
    PRED_OFF = "pred_off"
    HEBB_OFF = "hebb_off"
    DECORR_OFF = "decorr_off"

    def coefficients(self) -> LPLCoefficients:
        full = LPLCoefficients()
        by_ablation = {
            Ablation.LPL: full,
            Ablation.PRED_OFF: LPLCoefficients(0.0, full.hebbian, full.decorrelation),
            Ablation.HEBB_OFF: LPLCoefficients(full.predictive, 0.0, full.decorrelation),
            Ablation.DECORR_OFF: LPLCoefficients(full.predictive, full.hebbian, 0.0),
        }
        return by_ablation[self]


@dataclass(frozen=True)
class LPLConfig:
    """Everything the per-layer LPL loss depends on."""

    coefficients: LPLCoefficients = field(default_factory=LPLCoefficients)
    target: TemporalTarget = TemporalTarget.SYMMETRIC_VIEWS
    variance_epsilon: float = CONV_NET_VARIANCE_EPSILON


@dataclass(frozen=True)
class LayerLoss:
    """One layer's unweighted loss terms and their weighted sum, all still in the graph."""

    predictive: Tensor
    hebbian: Tensor
    decorrelation: Tensor
    total: Tensor


@dataclass(frozen=True)
class LayerLossValues:
    """One layer's losses as plain numbers, for logging."""

    predictive: float
    hebbian: float
    decorrelation: float
    total: float


def predictive_loss(z_past: Tensor, z_now: Tensor, target: TemporalTarget) -> Tensor:
    """Mean squared prediction error between two time points, averaged over B·M."""
    if target is TemporalTarget.STOP_GRADIENT_PAST:
        return functional.mse_loss(z_now, z_past.detach())
    return functional.mse_loss(z_past, z_now)


def hebbian_variance_loss(z: Tensor, epsilon: float) -> Tensor:
    """mean_i −log(σ_i² + ε) with the unbiased within-batch variance of each unit."""
    batch_size = z.shape[0]
    if batch_size < 2:
        raise ValueError(f"the variance needs a batch of at least 2, got {batch_size}")
    # The mean is detached as in the official code; the gradient through it is zero anyway.
    unit_means = z.mean(dim=0).detach()
    variances = ((z - unit_means) ** 2).sum(dim=0) / (batch_size - 1)
    return -torch.log(variances + epsilon).mean()


def decorrelation_loss(z: Tensor) -> Tensor:
    """Mean squared off-diagonal entry of the within-batch covariance (erratum form)."""
    batch_size, num_units = z.shape
    if batch_size < 2 or num_units < 2:
        raise ValueError(f"decorrelation needs B ≥ 2 and M ≥ 2, got B={batch_size}, M={num_units}")
    centred = z - z.mean(dim=0).detach()
    covariance = centred.T @ centred / (batch_size - 1)
    off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
    num_off_diagonal = num_units * num_units - num_units
    return (off_diagonal**2).sum() / num_off_diagonal


def _regularised_views(z_past: Tensor, z_now: Tensor, target: TemporalTarget) -> list[Tensor]:
    if target is TemporalTarget.STOP_GRADIENT_PAST:
        return [z_now]
    return [z_past, z_now]


def _view_mean(term: Callable[[Tensor], Tensor], views: list[Tensor]) -> Tensor:
    per_view = torch.stack([term(view) for view in views])
    return per_view.mean()


def lpl_layer_loss(
    z_past: Tensor,
    z_now: Tensor,
    config: LPLConfig,
    positive_permutation: Tensor | None = None,
) -> LayerLoss:
    """The LPL loss of one layer from its outputs at two time points (B × M each).

    A term whose coefficient is 0 is not computed and is reported as an exact zero: 0 times an
    undefined term (decorrelation of a single neuron) would otherwise be NaN.
    `positive_permutation` reorders z_now in the predictive term only, which is the paper's
    "LPL shuffled" control (`--shuffle_positives`).
    """
    coefficients = config.coefficients
    views = _regularised_views(z_past, z_now, config.target)
    zero = z_now.new_zeros(())
    predictive = zero
    hebbian = zero
    decorrelation = zero
    if coefficients.predictive > 0:
        prediction_target = z_now if positive_permutation is None else z_now[positive_permutation]
        predictive = predictive_loss(z_past, prediction_target, config.target)
    if coefficients.hebbian > 0:
        epsilon = config.variance_epsilon
        hebbian = _view_mean(lambda view: hebbian_variance_loss(view, epsilon), views)
    if coefficients.decorrelation > 0:
        decorrelation = _view_mean(decorrelation_loss, views)
    total = (
        coefficients.predictive * predictive
        + coefficients.hebbian * hebbian
        + coefficients.decorrelation * decorrelation
    )
    return LayerLoss(predictive, hebbian, decorrelation, total)


def pooled_activity(block_output: Tensor) -> Tensor:
    """z of a block: spatial average of a feature map (B × C × H × W), or the output as is."""
    if block_output.dim() == 4:
        return functional.adaptive_avg_pool2d(block_output, 1).flatten(start_dim=1)
    return block_output


def final_block_activity(blocks: Iterable[nn.Module], inputs: Tensor) -> Tensor:
    """Pool only the final block, keeping gradients connected across the encoder."""
    hidden = inputs
    for block in blocks:
        hidden = block(hidden)
    return pooled_activity(hidden)


def layer_local_forward(blocks: Iterable[nn.Module], inputs: Tensor) -> list[Tensor]:
    """Every block's z, with each block's output detached before it feeds the next block."""
    activities: list[Tensor] = []
    hidden = inputs
    for block in blocks:
        block_output = block(hidden)
        activities.append(pooled_activity(block_output))
        hidden = block_output.detach()
    return activities


def layer_local_losses(
    blocks: Iterable[nn.Module],
    inputs_past: Tensor,
    inputs_now: Tensor,
    config: LPLConfig,
    positive_permutation: Tensor | None = None,
) -> list[LayerLoss]:
    """The LPL loss of every block for a batch of input pairs (one permutation for all)."""
    # Both views must pass through the same blocks, so a one-shot iterator is read only once.
    block_sequence = tuple(blocks)
    activities_past = layer_local_forward(block_sequence, inputs_past)
    activities_now = layer_local_forward(block_sequence, inputs_now)
    return [
        lpl_layer_loss(z_past, z_now, config, positive_permutation)
        for z_past, z_now in zip(activities_past, activities_now, strict=True)
    ]


def contrastive_layer_loss(first: Tensor, second: Tensor) -> LayerLoss:
    """The authors' negative-sample objective for one layer's projected views."""
    first = functional.normalize(first, dim=-1)
    second = functional.normalize(second, dim=-1)
    pull = -(first * second).sum(dim=-1).mean()
    push = 0.5 * (_cosine_push(first) + _cosine_push(second))
    # NegSampleBaseline uses unit pull and push weights and disables decorrelation.
    return LayerLoss(pull, push, pull.new_zeros(()), pull + push)


def _cosine_push(normalized: Tensor) -> Tensor:
    batch_size = normalized.shape[0]
    if batch_size < 2:
        raise ValueError(f"contrastive push needs a batch of at least 2, got {batch_size}")
    squared_similarities = (normalized @ normalized.T).square()
    same_sample = torch.eye(batch_size, dtype=torch.bool, device=normalized.device)
    negatives = squared_similarities.masked_fill(same_sample, 0)
    return negatives.sum() / (batch_size * (batch_size - 1))


def contrastive_layer_losses(
    blocks: nn.ModuleList, projectors: nn.ModuleList, views: tuple[Tensor, Tensor]
) -> list[LayerLoss]:
    """Compare projected pairs independently at each block."""
    first = layer_local_forward(blocks, views[0])
    second = layer_local_forward(blocks, views[1])
    return [
        contrastive_layer_loss(projector(a), projector(b))
        for projector, a, b in zip(projectors, first, second, strict=True)
    ]


def _loss_values(layer_loss: LayerLoss) -> LayerLossValues:
    return LayerLossValues(
        predictive=layer_loss.predictive.item(),
        hebbian=layer_loss.hebbian.item(),
        decorrelation=layer_loss.decorrelation.item(),
        total=layer_loss.total.item(),
    )


def layer_local_step(
    blocks: Iterable[nn.Module],
    optimizer: torch.optim.Optimizer,
    inputs_past: Tensor,
    inputs_now: Tensor,
    config: LPLConfig,
    positive_permutation: Tensor | None = None,
) -> list[LayerLossValues]:
    """One optimiser step on the summed per-block losses; returns each block's losses.

    Summing is equivalent to training every block on its own loss, because the detach in
    `layer_local_forward` keeps each loss's gradient inside its own block. All-zero
    coefficients are rejected: such a loss is a constant with no gradient to step on.
    """
    if config.coefficients.all_off:
        raise ValueError("cannot train with every LPL coefficient set to 0")
    layer_losses = layer_local_losses(blocks, inputs_past, inputs_now, config, positive_permutation)
    return step_layer_losses(optimizer, layer_losses)


def step_layer_losses(
    optimizer: torch.optim.Optimizer, layer_losses: list[LayerLoss]
) -> list[LayerLossValues]:
    """Backpropagate the objective terms and return their values for monitoring."""
    summed_loss = torch.stack([layer_loss.total for layer_loss in layer_losses]).sum()
    optimizer.zero_grad()
    summed_loss.backward()
    optimizer.step()
    return [_loss_values(layer_loss) for layer_loss in layer_losses]
