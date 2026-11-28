"""Frozen-encoder read-outs and representation metrics of each block (plan §1.2, N§3.4).

- Linear probe: pl_bolts 0.5.0 `LogisticRegression` as `eval.py` trains it: one `nn.Linear`,
  Adam lr 1e-3, 20 epochs, batches of 512 in a fixed order (eval.py's DataLoader does not
  shuffle), mean cross-entropy, no L1/L2, raw (unstandardised) features.
- Participation ratio (Eq. 11): (Σλ)²/Σλ² of the centred Gram matrix, per batch of 256 in
  loader order, averaged over batches, as `eval.py` computes it.
- Mean activity: the mean of z^(l) over all images and units.
- Dead-unit fraction: units whose z^(l) is 0 on every image (card r0009; not in the paper).
- Augmentation invariance (card r0009; not in the paper): with z1, z2 the responses to two
  augmentations of the same images,
      1 − Σ_i mean_n (z1_ni − z2_ni)² / (2 Σ_i Var(z_i)),
  where Var pools both views. It is 1 when the two views give the same response and about 0
  when they are no more alike than two unrelated images.

A metric that divides by a variance is undefined for a silent block and returned as None.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from neuroscience_project.lpl.convnet import NUM_CLASSES, block_activities

# eval.py's test batch size, which bounds every batch's participation ratio.
PARTICIPATION_RATIO_BATCH_SIZE = 256


@dataclass(frozen=True)
class ProbeSettings:
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3


@dataclass(frozen=True)
class FeatureSet:
    """Every block's z^(l) (N × C_l each) for a fixed list of images, with their labels."""

    blocks: list[Tensor]
    labels: Tensor


@dataclass(frozen=True)
class BlockMetrics:
    """One block's label-free representation metrics on a set of images."""

    participation_ratio: float | None
    # Fraction of PR batches with non-zero variance; the PR averages over those only.
    participation_ratio_defined_fraction: float
    mean_activity: float
    dead_fraction: float


def _seeded_linear(input_dim: int, seed: int, device: torch.device) -> nn.Linear:
    """nn.Linear's default init, drawn from a private generator seeded with `seed`.

    No global generator (CPU or CUDA) is read or reseeded, so fitting a probe mid-run cannot
    change the training run's random numbers (e.g. the shuffled-positive permutations).
    """
    generator = torch.Generator().manual_seed(seed)
    # Built on the meta device so that construction draws no random numbers at all.
    probe = nn.Linear(input_dim, NUM_CLASSES, device="meta").to_empty(device="cpu")
    # The same draws, in the same order, as nn.Linear.reset_parameters.
    nn.init.kaiming_uniform_(probe.weight, a=math.sqrt(5), generator=generator)
    bound = 1 / math.sqrt(input_dim)
    nn.init.uniform_(probe.bias, -bound, bound, generator=generator)
    return probe.to(device)


def fit_linear_probe(
    features: Tensor, labels: Tensor, settings: ProbeSettings, seed: int
) -> nn.Linear:
    """Train a logistic-regression probe on frozen features (N × D)."""
    probe = _seeded_linear(features.shape[1], seed, features.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=settings.learning_rate)
    num_samples = features.shape[0]
    for _ in range(settings.epochs):
        for start in range(0, num_samples, settings.batch_size):
            batch = slice(start, start + settings.batch_size)
            loss = functional.cross_entropy(probe(features[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return probe


@torch.no_grad()
def probe_accuracy(probe: nn.Linear, features: Tensor, labels: Tensor) -> float:
    predictions = probe(features).argmax(dim=1)
    return (predictions == labels).float().mean().item()


def probe_score(
    fit: tuple[Tensor, Tensor], scored: tuple[Tensor, Tensor], settings: ProbeSettings, seed: int
) -> float:
    """Accuracy on `scored` of a probe fitted on `fit`, each given as (features, labels)."""
    probe = fit_linear_probe(fit[0], fit[1], settings, seed)
    return probe_accuracy(probe, scored[0], scored[1])


def participation_ratio(features: Tensor) -> float | None:
    """(Σλ)²/Σλ² of the centred Gram matrix of one batch (B × D); None if it has no variance."""
    centred = features.double() - features.double().mean(dim=0)
    # The Gram matrix's eigenvalues are the squared singular values of the centred features.
    eigenvalues = torch.linalg.svdvals(centred) ** 2
    eigenvalue_sum = eigenvalues.sum()
    if eigenvalue_sum == 0:
        return None
    return (eigenvalue_sum**2 / (eigenvalues**2).sum()).item()


def batched_participation_ratio(
    features: Tensor, batch_size: int = PARTICIPATION_RATIO_BATCH_SIZE
) -> tuple[float | None, float]:
    """Mean PR over consecutive batches, and the fraction of batches where it is defined."""
    ratios = [participation_ratio(batch) for batch in torch.split(features, batch_size)]
    defined = [ratio for ratio in ratios if ratio is not None]
    defined_fraction = len(defined) / len(ratios)
    if not defined:
        return None, defined_fraction
    return sum(defined) / len(defined), defined_fraction


def dead_unit_fraction(features: Tensor) -> float:
    """Fraction of units that are 0 on every image (ReLU outputs are never negative)."""
    silent_units = (features <= 0).all(dim=0)
    return silent_units.float().mean().item()


def block_metrics(features: Tensor) -> BlockMetrics:
    ratio, defined_fraction = batched_participation_ratio(features)
    return BlockMetrics(
        participation_ratio=ratio,
        participation_ratio_defined_fraction=defined_fraction,
        mean_activity=features.mean().item(),
        dead_fraction=dead_unit_fraction(features),
    )


def augmentation_invariance(first_view: Tensor, second_view: Tensor) -> float | None:
    """1 − mean squared view difference / twice the pooled variance, summed over units."""
    both_views = torch.cat([first_view, second_view]).double()
    total_variance = both_views.var(dim=0, unbiased=False).sum()
    if total_variance == 0:
        return None
    view_difference = (first_view.double() - second_view.double()) ** 2
    within_pair = view_difference.mean(dim=0).sum()
    return (1 - within_pair / (2 * total_variance)).item()


def _concatenated(per_batch: list[list[Tensor]]) -> list[Tensor]:
    return [torch.cat(block_batches) for block_batches in zip(*per_batch, strict=True)]


def encoder_features(
    blocks: nn.ModuleList, loader: Iterable[tuple[Tensor, Tensor]], device: torch.device
) -> FeatureSet:
    """Every block's z^(l) for every image of an eval-transform loader, kept on `device`."""
    per_batch: list[list[Tensor]] = []
    labels: list[Tensor] = []
    for images, batch_labels in loader:
        per_batch.append(block_activities(blocks, images.to(device, non_blocking=True)))
        labels.append(batch_labels.to(device))
    return FeatureSet(_concatenated(per_batch), torch.cat(labels))


def view_pair_features(
    blocks: nn.ModuleList,
    loader: Iterable[tuple[tuple[Tensor, Tensor], Tensor]],
    device: torch.device,
) -> tuple[list[Tensor], list[Tensor]]:
    """Every block's z^(l) for both views of every image of a two-view loader."""
    first_batches: list[list[Tensor]] = []
    second_batches: list[list[Tensor]] = []
    for (first_view, second_view), _ in loader:
        first_batches.append(block_activities(blocks, first_view.to(device, non_blocking=True)))
        second_batches.append(block_activities(blocks, second_view.to(device, non_blocking=True)))
    return _concatenated(first_batches), _concatenated(second_batches)


def pixel_features(loader: Iterable[tuple[Tensor, Tensor]], device: torch.device) -> FeatureSet:
    """Flattened normalised pixels of an eval-transform loader, as a one-entry feature set."""
    pixels: list[Tensor] = []
    labels: list[Tensor] = []
    for images, batch_labels in loader:
        pixels.append(images.flatten(start_dim=1).to(device))
        labels.append(batch_labels.to(device))
    return FeatureSet([torch.cat(pixels)], torch.cat(labels))
