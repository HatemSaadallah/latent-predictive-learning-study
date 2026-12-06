import json
from pathlib import Path

import numpy as np
import pytest
import torch

from neuroscience_project.lpl.convnet import Condition, vgg11_blocks
from neuroscience_project.lpl.convnet_config import load_convnet_config
from neuroscience_project.lpl.convnet_train import Network, build_optimizer, save_checkpoint
from neuroscience_project.lpl.data import DEFAULT_DATA_ROOT
from neuroscience_project.lpl.swap_canvas import (
    ImagePairs,
    Position,
    different_class_pairs,
    exposure_transitions,
    place_at,
)
from neuroscience_project.lpl.swap_config import CanvasSettings, SwapConfig, load_swap_config
from neuroscience_project.lpl.swap_measure import PairResponses, Preference
from neuroscience_project.lpl.swap_run import run_seed
from neuroscience_project.tracking import MetricsWriter

CONFIG_PATH = Path("research/experiments/swap/config.yaml")
SMALL_CANVAS = CanvasSettings(slots=3, x1_slot=0, centre_slot=1, x2_slot=2)
needs_cifar10 = pytest.mark.skipif(
    not (DEFAULT_DATA_ROOT / "cifar-10-batches-py" / "data_batch_5").exists(),
    reason="CIFAR-10 not downloaded",
)


def _images(count: int, seed: int) -> torch.Tensor:
    return torch.randn(count, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def test_image_sits_in_its_slot_on_an_otherwise_empty_canvas() -> None:
    images = _images(2, seed=0)
    canvases = place_at(images, Position.X2, SMALL_CANVAS)
    assert canvases.shape == (2, 3, 96, 32)
    assert torch.equal(canvases[:, :, 64:, :], images)
    assert torch.count_nonzero(canvases[:, :, :64, :]) == 0


def test_identity_changes_only_on_saccades_from_the_swap_position() -> None:
    first = _images(1, seed=1)
    second = _images(1, seed=2)
    pairs = ImagePairs(first, second, [Position.X1])
    before, after = exposure_transitions(pairs, SMALL_CANVAS)
    at = {position: place_at(first, position, SMALL_CANVAS)[0] for position in Position}
    other_at = {position: place_at(second, position, SMALL_CANVAS)[0] for position in Position}
    assert torch.equal(before[0], at[Position.X1])
    assert torch.equal(after[0], other_at[Position.CENTRE])
    assert torch.equal(before[2], at[Position.X2])
    assert torch.equal(after[2], at[Position.CENTRE])


def test_pairs_are_disjoint_and_from_different_classes() -> None:
    labels = np.repeat(np.arange(10), 20)
    pairs = different_class_pairs(labels, count=40, seed=0)
    used = [index for pair in pairs for index in pair]
    assert len(set(used)) == len(used) == 80
    assert all(labels[first] != labels[second] for first, second in pairs)


def test_preferred_image_stays_fixed_when_responses_reverse() -> None:
    responses = {position: torch.tensor([[2.0, 0.0]]) for position in Position}
    others = {position: torch.tensor([[1.0, 3.0]]) for position in Position}
    initial = PairResponses(responses, others)
    preference = Preference.initial(initial, [Position.X1])
    reversed_responses = PairResponses(others, responses)
    preferred, not_preferred = preference.preferred_and_not(reversed_responses, [Position.X1])
    assert preferred < not_preferred


def test_experiment_config_matches_the_papers_stated_settings() -> None:
    config = load_swap_config(CONFIG_PATH)
    assert config.canvas.slots == 13
    assert (config.dense.epochs, config.dense.output_units) == (10, 512)
    assert config.swap.exposures == 400
    assert (config.swap.conv_learning_rate, config.swap.dense_learning_rate) == (1e-7, 0.02)
    assert config.pretraining().network.conv_bias is False


def _tiny_config(tmp_path: Path) -> SwapConfig:
    torch.manual_seed(0)
    pretraining = load_convnet_config(Path("research/experiments/swap/pretrain.yaml"))
    network = Network(vgg11_blocks(conv_bias=False), heads=None)
    optimizer = build_optimizer(network, pretraining.training)
    checkpoint_dir = tmp_path / "checkpoints"
    save_checkpoint(network, checkpoint_dir / "lpl-seed0.pt", Condition.LPL, 0, optimizer)
    raw = load_swap_config(CONFIG_PATH).model_dump()
    raw.update(device="cpu", checkpoint_dirs=[checkpoint_dir])
    raw["data"]["num_workers"] = 0
    raw["canvas"] = SMALL_CANVAS.model_dump()
    raw["dense"].update(epochs=1, batch_size=8, max_steps_per_epoch=2, invariance_images=4)
    raw["swap"].update(swap_pairs=2, control_pairs=2, exposures=3, measure_every=2)
    return SwapConfig.model_validate(raw)


@needs_cifar10
def test_smoke_run_measures_both_rules_at_zero_every_interval_and_the_end(
    tmp_path: Path,
) -> None:
    config = _tiny_config(tmp_path)
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricsWriter(metrics_path) as writer:
        run_seed(config, 0, tmp_path, writer, workers=0)
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    swap_rows = [row for row in rows if row["stage"] == "swap"]
    measured = {(row["rule"], row["step"]) for row in swap_rows}
    assert measured == {(rule, step) for rule in ("lpl", "pred_off") for step in (0, 2, 3)}
    initial = [row for row in swap_rows if row["step"] == 0]
    assert all(
        row[f"{curve}/p"] >= row[f"{curve}/n"]
        for row in initial
        for curve in ("swap", "nonswap", "control")
    )
