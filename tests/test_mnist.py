"""MNIST toy digits (plan §1.9): canvases, sequences, the notebook's rules, selectivity, verdicts.

The digits here are synthetic 28 × 28 images whose pixel value encodes the class, so every test
runs without the MNIST download; the real data goes through the same `split_digit_pools`.
"""

from pathlib import Path

import numpy
import pytest
import torch
from torch import nn

from neuroscience_project.lpl.mnist_config import (
    Condition,
    MnistConfig,
    Sequence,
    TrainingSettings,
    load_mnist_config,
)
from neuroscience_project.lpl.mnist_figures import Verdict, judge
from neuroscience_project.lpl.mnist_run import (
    CANVAS_SIDE,
    DIGIT_SIDE,
    DigitPools,
    DigitStream,
    build_test_canvases,
    load_result_table,
    place_on_canvas,
    run_seed,
    selectivity_index,
    split_digit_pools,
    stack_results,
    train_gradient_rule,
    train_oja,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "research/experiments/mnist/config.yaml"
CLASS_PIXEL = (0.25, 0.75)
PER_DIGIT = 50


def synthetic_pools() -> DigitPools:
    """60 images of each class; every pixel of a class-k image is CLASS_PIXEL[k] plus noise."""
    generator = torch.Generator().manual_seed(0)
    images = []
    targets = []
    for digit, pixel in zip((5, 6), CLASS_PIXEL, strict=True):
        noise = 0.05 * torch.rand(2 * PER_DIGIT + 10, DIGIT_SIDE, DIGIT_SIDE, generator=generator)
        images.append(pixel + noise)
        targets.append(torch.full((2 * PER_DIGIT + 10,), digit))
    return split_digit_pools(torch.cat(images), torch.cat(targets), (5, 6), PER_DIGIT)


def small_config(steps: int = 5) -> MnistConfig:
    config = load_mnist_config(CONFIG_PATH)
    training_update = {"steps": steps, "batch_size": 20, "log_every": 1}
    training = config.training.model_copy(update=training_update)
    data = config.data.model_copy(update={"images_per_digit": PER_DIGIT, "centre_batch": 40})
    return config.model_copy(update={"seeds": [0, 1], "training": training, "data": data})


def chain_quadrants(canvases: torch.Tensor) -> torch.Tensor:
    """0 where a canvas's digit is top-left, 1 where it is bottom-right."""
    grid = canvases.reshape(-1, CANVAS_SIDE, CANVAS_SIDE)
    return (grid[:, DIGIT_SIDE:, DIGIT_SIDE:].sum(dim=(1, 2)) > 0).long()


def chain_classes(canvases: torch.Tensor) -> torch.Tensor:
    """The class encoded in a canvas's non-zero pixels."""
    grid = canvases.reshape(-1, CANVAS_SIDE, CANVAS_SIDE)
    brightest = grid.flatten(start_dim=1).max(dim=1).values
    return (brightest > 0.5).long()


def test_frozen_config_loads_with_four_seeds() -> None:
    config = load_mnist_config(CONFIG_PATH)
    assert config.seeds == [0, 1, 2, 3]
    assert set(config.sequences) == set(Sequence)


def test_canvas_places_digit_in_its_diagonal_quadrant_only() -> None:
    digits = torch.ones(2, DIGIT_SIDE, DIGIT_SIDE)
    canvases = place_on_canvas(digits, torch.tensor([0, 1])).reshape(2, CANVAS_SIDE, CANVAS_SIDE)
    assert canvases[0, :DIGIT_SIDE, :DIGIT_SIDE].min() == 1
    assert canvases[1, DIGIT_SIDE:, DIGIT_SIDE:].min() == 1
    assert canvases.sum() == 2 * DIGIT_SIDE * DIGIT_SIDE


def test_train_and_test_digits_do_not_overlap() -> None:
    pools = synthetic_pools()
    train = {tuple(image.flatten().tolist()) for image in pools.train_images}
    test = {tuple(image.flatten().tolist()) for image in pools.test_images}
    assert len(pools.train_images) == len(pools.test_images) == 2 * PER_DIGIT
    assert not train & test


def test_too_few_images_of_a_class_is_an_error() -> None:
    images = torch.zeros(30, DIGIT_SIDE, DIGIT_SIDE)
    targets = torch.tensor([5] * 15 + [6] * 15)
    with pytest.raises(ValueError, match="need"):
        split_digit_pools(images, targets, (5, 6), 10)


def test_location_sequence_keeps_each_chains_quadrant() -> None:
    stream = DigitStream(synthetic_pools(), Sequence.LOCATION, 20, torch.Generator().manual_seed(1))
    first = chain_quadrants(stream.first_batch())
    later = [chain_quadrants(stream.next_batch()) for _ in range(5)]
    assert all(torch.equal(first, quadrants) for quadrants in later)


def test_digit_sequence_keeps_each_chains_class() -> None:
    stream = DigitStream(synthetic_pools(), Sequence.DIGIT, 20, torch.Generator().manual_seed(1))
    first = chain_classes(stream.first_batch())
    later = [chain_classes(stream.next_batch()) for _ in range(5)]
    assert all(torch.equal(first, classes) for classes in later)


def test_digit_sequence_moves_digits_between_quadrants() -> None:
    stream = DigitStream(synthetic_pools(), Sequence.DIGIT, 20, torch.Generator().manual_seed(1))
    first = chain_quadrants(stream.first_batch())
    later = [chain_quadrants(stream.next_batch()) for _ in range(5)]
    assert any(not torch.equal(first, quadrants) for quadrants in later)


def test_selectivity_is_mean_difference_over_range() -> None:
    first = torch.tensor([0.0, 2.0])
    second = torch.tensor([3.0, 3.0])
    assert selectivity_index(first, second) == pytest.approx(2.0 / 3.0)


def test_constant_output_has_undefined_selectivity() -> None:
    with pytest.raises(ValueError, match="constant"):
        selectivity_index(torch.ones(3), torch.ones(3))


def notebook_trainer(net: nn.Linear, stream: DigitStream, settings: TrainingSettings) -> None:
    """The notebook's `trainer` with pred_learning=True, as written there."""
    optimizer = torch.optim.SGD(
        net.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    y_past = net(stream.first_batch())
    for _ in range(settings.steps):
        y = net(stream.next_batch())
        a_center = y.mean(dim=0).detach()
        variance = ((y - a_center) ** 2).sum(dim=0) / (y.shape[0] - 1) + 1e-8
        loss = (-torch.log(variance)).mean() + nn.MSELoss()(y, y_past.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        y_past = y.clone()


def notebook_oja(
    net: nn.Linear, stream: DigitStream, centre: torch.Tensor, settings: TrainingSettings
) -> None:
    """The notebook's `trainer` with ojas_rule=True, as written there."""
    lr = settings.learning_rate
    stream.first_batch()
    for _ in range(settings.steps):
        new_batch = stream.next_batch() - centre
        y = net(new_batch)
        net.weight.data += (lr * y * (new_batch - y * net.weight.data)).mean(dim=0)


def paired_nets_and_streams(sequence: Sequence) -> tuple[list[nn.Linear], list[DigitStream]]:
    pools = synthetic_pools()
    torch.manual_seed(3)
    net = nn.Linear(CANVAS_SIDE * CANVAS_SIDE, 1, bias=False)
    twin = nn.Linear(CANVAS_SIDE * CANVAS_SIDE, 1, bias=False)
    twin.load_state_dict(net.state_dict())
    streams = [DigitStream(pools, sequence, 20, torch.Generator().manual_seed(4)) for _ in "ab"]
    return [net, twin], streams


def test_lpl_training_matches_the_notebook_trainer() -> None:
    (ours, theirs), (our_stream, their_stream) = paired_nets_and_streams(Sequence.DIGIT)
    settings = small_config().training
    coefficients = Condition.LPL.coefficients()
    assert coefficients is not None
    train_gradient_rule(ours, our_stream, coefficients, settings)
    notebook_trainer(theirs, their_stream, settings)
    torch.testing.assert_close(ours.weight, theirs.weight)


def test_oja_update_matches_the_notebook() -> None:
    (ours, theirs), (our_stream, their_stream) = paired_nets_and_streams(Sequence.LOCATION)
    centre = torch.full((CANVAS_SIDE * CANVAS_SIDE,), 0.1)
    settings = small_config().training
    train_oja(ours, our_stream, centre, settings)
    notebook_oja(theirs, their_stream, centre, settings)
    torch.testing.assert_close(ours.weight, theirs.weight)


def test_results_survive_a_save_and_load(tmp_path: Path) -> None:
    config = small_config()
    pools = synthetic_pools()
    data = (pools, build_test_canvases(pools))
    table = stack_results(config, [run_seed(config, seed, data) for seed in config.seeds])
    path = tmp_path / "results.npz"
    table.save(path)
    loaded = load_result_table(path)
    assert loaded.conditions == table.conditions
    numpy.testing.assert_array_equal(loaded.location, table.location)


def test_every_criterion_gets_a_verdict_on_a_full_table() -> None:
    config = small_config()
    pools = synthetic_pools()
    data = (pools, build_test_canvases(pools))
    table = stack_results(config, [run_seed(config, seed, data) for seed in config.seeds])
    results = judge(table, config.analysis)
    assert [result.criterion for result in results] == ["M1", "M2a", "M2b"]
    assert all(result.verdict is not Verdict.NOT_JUDGED for result in results)


def test_m1_is_not_judged_without_both_sequences() -> None:
    config = small_config().model_copy(update={"seeds": [0], "sequences": [Sequence.LOCATION]})
    pools = synthetic_pools()
    data = (pools, build_test_canvases(pools))
    table = stack_results(config, [run_seed(config, 0, data)])
    assert judge(table, config.analysis)[0].verdict is Verdict.NOT_JUDGED
