"""Monitoring and probe fitting must not change the training run's random numbers."""

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from neuroscience_project.lpl.convnet import vgg11_blocks
from neuroscience_project.lpl.convnet_config import EvaluationSettings, ProbeConfig
from neuroscience_project.lpl.convnet_eval import Monitor, ValidationData
from neuroscience_project.lpl.probe import ProbeSettings, fit_linear_probe

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
NUM_IMAGES = 40
BATCH_SIZE = 8


def _fixed_images() -> Tensor:
    return torch.randn(NUM_IMAGES, 3, 32, 32, generator=torch.Generator().manual_seed(0))


class FixedImages(Dataset[tuple[Tensor, int]]):
    def __init__(self) -> None:
        self.images = _fixed_images()

    def __len__(self) -> int:
        return NUM_IMAGES

    def __getitem__(self, position: int) -> tuple[Tensor, int]:
        return self.images[position], position % 10


class NoisyViewPairs(Dataset[tuple[tuple[Tensor, Tensor], int]]):
    """Two views drawn from the global CPU stream, like torchvision's random transforms."""

    def __init__(self) -> None:
        self.images = _fixed_images()

    def __len__(self) -> int:
        return NUM_IMAGES

    def __getitem__(self, position: int) -> tuple[tuple[Tensor, Tensor], int]:
        image = self.images[position]
        first = image + 0.1 * torch.randn(image.shape)
        second = image + 0.1 * torch.randn(image.shape)
        return (first, second), position % 10


def _monitor(device: torch.device) -> Monitor:
    data = ValidationData(
        eval_images=FixedImages(),
        pair_images=NoisyViewPairs(),
        fit_positions=torch.arange(30),
        scored_positions=torch.arange(30, NUM_IMAGES),
    )
    probe = ProbeConfig(epochs=1, batch_size=BATCH_SIZE, learning_rate=1e-3)
    settings = EvaluationSettings(
        monitor_every_epochs=1, batch_size=BATCH_SIZE, invariance_seed_offset=2000, probe=probe
    )
    return Monitor(data, settings, num_workers=0, device=device, seed=0)


def _cuda_permutations(device: torch.device) -> list[list[int]]:
    """What the shuffled-positive condition draws on the GPU for three steps."""
    return [torch.randperm(16, device=device).tolist() for _ in range(3)]


def test_probe_init_matches_the_default_linear_init_under_its_seed() -> None:
    features = torch.zeros(4, 12)
    labels = torch.zeros(4, dtype=torch.long)
    probe = fit_linear_probe(features, labels, ProbeSettings(epochs=1, learning_rate=0.0), seed=7)
    torch.manual_seed(7)
    reference = nn.Linear(12, 10)
    assert torch.equal(probe.weight, reference.weight)
    assert torch.equal(probe.bias, reference.bias)


def test_monitoring_leaves_the_cpu_stream_alone_without_workers() -> None:
    blocks = vgg11_blocks()
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    _monitor(torch.device("cpu")).network_metrics(blocks)
    assert torch.equal(torch.rand(3), expected)


def test_monitoring_draws_the_same_views_every_time() -> None:
    blocks = vgg11_blocks()
    monitor = _monitor(torch.device("cpu"))
    first = monitor.network_metrics(blocks)
    torch.rand(10)
    second = monitor.network_metrics(blocks)
    assert first == second


@needs_cuda
def test_probe_fitting_leaves_the_cuda_stream_alone() -> None:
    device = torch.device("cuda")
    features = torch.randn(64, 16, device=device)
    labels = torch.randint(0, 10, (64,), device=device)
    torch.cuda.manual_seed(5)
    expected = _cuda_permutations(device)
    torch.cuda.manual_seed(5)
    fit_linear_probe(features, labels, ProbeSettings(epochs=1), seed=0)
    assert _cuda_permutations(device) == expected


@needs_cuda
def test_monitoring_leaves_shuffled_positive_permutations_unchanged() -> None:
    device = torch.device("cuda")
    blocks = vgg11_blocks().to(device)
    monitor = _monitor(device)
    torch.manual_seed(5)
    expected_before = _cuda_permutations(device)
    expected_after = _cuda_permutations(device)
    torch.manual_seed(5)
    assert _cuda_permutations(device) == expected_before
    monitor.network_metrics(blocks)
    assert _cuda_permutations(device) == expected_after
