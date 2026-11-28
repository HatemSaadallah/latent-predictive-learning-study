import numpy as np
import pytest
import torch

from neuroscience_project.lpl.convnet import vgg11_blocks
from neuroscience_project.lpl.convnet_eval import subset_positions
from neuroscience_project.lpl.probe import (
    ProbeSettings,
    augmentation_invariance,
    batched_participation_ratio,
    dead_unit_fraction,
    encoder_features,
    fit_linear_probe,
    participation_ratio,
    probe_accuracy,
    probe_score,
)


def _hadamard_features(dimensions: int) -> torch.Tensor:
    """Rows of ±1 whose columns are orthogonal, zero-mean and of equal norm."""
    hadamard = torch.ones(1, 1)
    while hadamard.shape[0] < 2 * dimensions:
        hadamard = torch.cat(
            [torch.cat([hadamard, hadamard], 1), torch.cat([hadamard, -hadamard], 1)]
        )
    return hadamard[:, 1 : dimensions + 1]


def _separable_data(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 10, (2000,), generator=generator)
    centres = 5.0 * torch.eye(10, 16)
    features = centres[labels] + 0.5 * torch.randn(2000, 16, generator=generator)
    return features, labels


def test_participation_ratio_counts_equal_orthogonal_dimensions() -> None:
    assert participation_ratio(_hadamard_features(8)) == pytest.approx(8.0)


def test_participation_ratio_of_a_rank_one_batch_is_one() -> None:
    direction = torch.randn(1, 20)
    amplitudes = torch.randn(64, 1)
    assert participation_ratio(amplitudes * direction) == pytest.approx(1.0)


def test_participation_ratio_of_a_silent_batch_is_undefined() -> None:
    assert participation_ratio(torch.zeros(32, 8)) is None


def test_batched_participation_ratio_averages_only_defined_batches() -> None:
    features = torch.cat([_hadamard_features(4), torch.zeros(16, 4)])
    ratio, defined_fraction = batched_participation_ratio(features, batch_size=16)
    assert ratio == pytest.approx(4.0)
    assert defined_fraction == 0.5


def test_dead_unit_fraction_counts_units_silent_on_every_image() -> None:
    features = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]])
    assert dead_unit_fraction(features) == 0.5


def test_identical_views_are_fully_invariant() -> None:
    responses = torch.rand(100, 8)
    assert augmentation_invariance(responses, responses) == pytest.approx(1.0)


def test_unrelated_views_have_near_zero_invariance() -> None:
    generator = torch.Generator().manual_seed(0)
    first = torch.rand(20_000, 8, generator=generator)
    second = torch.rand(20_000, 8, generator=generator)
    invariance = augmentation_invariance(first, second)
    assert invariance is not None
    assert abs(invariance) < 0.02


def test_invariance_of_a_silent_block_is_undefined() -> None:
    assert augmentation_invariance(torch.zeros(10, 4), torch.zeros(10, 4)) is None


def test_probe_reads_out_linearly_separable_classes() -> None:
    features, labels = _separable_data(seed=0)
    # More and larger steps than the paper's probe, so the toy problem is fitted in a test.
    settings = ProbeSettings(epochs=50, learning_rate=1e-2)
    accuracy = probe_score((features, labels), _separable_data(seed=1), settings, seed=0)
    assert accuracy > 0.95


def test_probe_is_reproducible_from_its_seed() -> None:
    features, labels = _separable_data(seed=0)
    settings = ProbeSettings(epochs=2)
    first = fit_linear_probe(features, labels, settings, seed=3)
    second = fit_linear_probe(features, labels, settings, seed=3)
    assert torch.equal(first.weight, second.weight)
    assert probe_accuracy(first, features, labels) == probe_accuracy(second, features, labels)


def test_probe_leaves_the_global_random_stream_alone() -> None:
    features, labels = _separable_data(seed=0)
    torch.manual_seed(5)
    expected = torch.rand(1)
    torch.manual_seed(5)
    fit_linear_probe(features, labels, ProbeSettings(epochs=1), seed=0)
    assert torch.equal(torch.rand(1), expected)


def test_encoder_features_give_one_pooled_matrix_per_block() -> None:
    torch.manual_seed(0)
    images = torch.randn(6, 3, 32, 32)
    labels = torch.arange(6)
    loader = [(images[:4], labels[:4]), (images[4:], labels[4:])]
    feature_set = encoder_features(vgg11_blocks(), loader, torch.device("cpu"))
    widths = [features.shape for features in feature_set.blocks]
    assert widths == [(6, channels) for channels in (64, 128, 256, 256, 512, 512, 512, 512)]
    assert torch.equal(feature_set.labels, labels)


def test_subset_positions_locate_each_subset_index() -> None:
    superset = np.array([40, 10, 30, 20])
    positions = subset_positions(superset, np.array([20, 40]))
    assert positions.tolist() == [3, 0]
