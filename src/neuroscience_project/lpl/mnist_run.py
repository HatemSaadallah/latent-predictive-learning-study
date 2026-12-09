"""MNIST toy digits (notebook `S2 - Toy digits.ipynb`), started by experiments/mnist/run.sh.

One linear neuron sees 200 chains of 56×56 canvases, each a 5 or a 6 in the top-left or
bottom-right quadrant; one sequence keeps each chain's quadrant, the other its class (plan §1.9).
Writes `env.json`, `inputs.sha256.json`, `config.resolved.json` and `results.npz` into
`$RLAB_RUN_DIR`, and to `$RLAB_METRICS` `train/<sequence>/<condition>/activity` every `log_every`
steps, then per seed `final/<sequence>/<condition>/{location,digit}_selectivity`, `final/random/…`.
"""

import argparse
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from torch import Tensor, nn
from torchvision.datasets import MNIST

from neuroscience_project.lpl.mnist_config import (
    RANDOM_KEY,
    Condition,
    DataSettings,
    MnistConfig,
    Sequence,
    TrainingSettings,
    load_mnist_config,
)
from neuroscience_project.lpl.rule import (
    LPLCoefficients,
    LPLConfig,
    TemporalTarget,
    lpl_layer_loss,
    step_layer_losses,
)
from neuroscience_project.lpl.run_setup import seed_everything, start_run
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

RESULTS_FILE_NAME = "results.npz"
DIGIT_SIDE = 28
CANVAS_SIDE = 2 * DIGIT_SIDE
NUM_POSITIONS = 2
NUM_CLASSES = 2


@dataclass(frozen=True)
class DigitPools:
    """Digit images (N × 28 × 28, in [0, 1]) and labels (0: first digit, 1: second)."""

    train_images: Tensor
    train_labels: Tensor
    test_images: Tensor
    test_labels: Tensor


def split_digit_pools(
    images: Tensor, targets: Tensor, digits: tuple[int, int], per_digit: int
) -> DigitPools:
    """The first `per_digit` images of each class to train on, the last `per_digit` to test."""
    train_images: list[Tensor] = []
    test_images: list[Tensor] = []
    labels: list[Tensor] = []
    for label, digit in enumerate(digits):
        indices = (targets == digit).nonzero().flatten()
        if len(indices) < 2 * per_digit:
            raise ValueError(f"digit {digit} has {len(indices)} images, need {2 * per_digit}")
        train_images.append(images[indices[:per_digit]])
        test_images.append(images[indices[-per_digit:]])
        labels.append(torch.full((per_digit,), label, dtype=torch.long))
    all_labels = torch.cat(labels)
    return DigitPools(torch.cat(train_images), all_labels, torch.cat(test_images), all_labels)


def load_digit_pools(settings: DataSettings) -> DigitPools:
    """MNIST's training file, scaled to [0, 1] as `ToTensor` does (no normalisation)."""
    mnist = MNIST(str(settings.root), train=True, download=False)
    images = mnist.data.float() / 255.0
    return split_digit_pools(images, mnist.targets, settings.digits, settings.images_per_digit)


def place_on_canvas(images: Tensor, positions: Tensor) -> Tensor:
    """Digits into the top-left (0) or bottom-right (1) quadrant of a blank canvas, flattened."""
    canvas = images.new_zeros(images.shape[0], CANVAS_SIDE, CANVAS_SIDE)
    for position in range(NUM_POSITIONS):
        chosen = positions == position
        window = slice(position * DIGIT_SIDE, (position + 1) * DIGIT_SIDE)
        canvas[chosen, window, window] = images[chosen]
    return canvas.flatten(start_dim=1)


def random_canvases(pools: DigitPools, count: int, generator: torch.Generator) -> Tensor:
    """`get_init_batch`: distinct random training digits at random quadrants."""
    indices = torch.randperm(len(pools.train_images), generator=generator)[:count]
    positions = torch.randint(NUM_POSITIONS, (count,), generator=generator)
    return place_on_canvas(pools.train_images[indices], positions)


class DigitStream:
    """The chains of one sequence: `first_batch`, then `next_batch` once per training step."""

    def __init__(
        self, pools: DigitPools, sequence: Sequence, batch_size: int, generator: torch.Generator
    ) -> None:
        self.pools = pools
        self.sequence = sequence
        self.batch_size = batch_size
        self.generator = generator
        self.classes = torch.zeros(batch_size, dtype=torch.long)
        self.positions = torch.zeros(batch_size, dtype=torch.long)

    def first_batch(self) -> Tensor:
        indices = torch.randperm(len(self.pools.train_images), generator=self.generator)
        chosen = indices[: self.batch_size]
        self.classes = self.pools.train_labels[chosen]
        self.positions = torch.randint(NUM_POSITIONS, (self.batch_size,), generator=self.generator)
        return place_on_canvas(self.pools.train_images[chosen], self.positions)

    def next_batch(self) -> Tensor:
        if self.sequence is Sequence.LOCATION:
            indices = torch.randperm(len(self.pools.train_images), generator=self.generator)
            images = self.pools.train_images[indices[: self.batch_size]]
            return place_on_canvas(images, self.positions)
        positions = torch.randint(NUM_POSITIONS, (self.batch_size,), generator=self.generator)
        return place_on_canvas(self._same_class_exemplars(), positions)

    def _same_class_exemplars(self) -> Tensor:
        """A fresh exemplar of each chain's class, distinct within the batch (notebook)."""
        images = self.pools.train_images.new_zeros(self.batch_size, DIGIT_SIDE, DIGIT_SIDE)
        for label in range(NUM_CLASSES):
            pool = (self.pools.train_labels == label).nonzero().flatten()
            wanted = self.classes == label
            order = torch.randperm(len(pool), generator=self.generator)
            images[wanted] = self.pools.train_images[pool[order[: int(wanted.sum())]]]
        return images


@dataclass(frozen=True)
class TestCanvases:
    """The notebook's test sets: all test digits at each quadrant; each class at both."""

    location: tuple[Tensor, Tensor]
    digit: tuple[Tensor, Tensor]


def build_test_canvases(pools: DigitPools) -> TestCanvases:
    count = len(pools.test_images)
    at_first = place_on_canvas(pools.test_images, torch.zeros(count, dtype=torch.long))
    at_second = place_on_canvas(pools.test_images, torch.ones(count, dtype=torch.long))
    first_class = pools.test_labels == 0
    digit_first = torch.cat((at_first[first_class], at_second[first_class]))
    digit_second = torch.cat((at_first[~first_class], at_second[~first_class]))
    return TestCanvases((at_first, at_second), (digit_first, digit_second))


def selectivity_index(first: Tensor, second: Tensor) -> float:
    """|⟨y⟩_A − ⟨y⟩_B| / (max − min of y over both sets): the notebook's `*_sensitivity`."""
    both = torch.cat((first, second))
    spread = both.max() - both.min()
    if spread <= 0:
        raise ValueError("the neuron's output is constant, so its selectivity is undefined")
    difference = (first.mean() - second.mean()).abs()
    return (difference / spread).item()


@dataclass(frozen=True)
class Selectivity:
    location: float
    digit: float


def measure_selectivity(net: nn.Linear, tests: TestCanvases) -> Selectivity:
    with torch.no_grad():
        location = selectivity_index(net(tests.location[0]), net(tests.location[1]))
        digit = selectivity_index(net(tests.digit[0]), net(tests.digit[1]))
    return Selectivity(location, digit)


def train_gradient_rule(
    net: nn.Linear, stream: DigitStream, coefficients: LPLCoefficients, training: TrainingSettings
) -> Tensor:
    """The notebook's `trainer` for LPL / Pred. off; returns |mean_b y| at every step."""
    config = LPLConfig(
        coefficients=coefficients,
        target=TemporalTarget.STOP_GRADIENT_PAST,
        variance_epsilon=training.variance_epsilon,
    )
    optimizer = torch.optim.SGD(
        net.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    activities = torch.zeros(training.steps)
    y_past = net(stream.first_batch()).detach()
    for step in range(training.steps):
        y_now = net(stream.next_batch())
        step_layer_losses(optimizer, [lpl_layer_loss(y_past, y_now, config)])
        activities[step] = y_now.detach().mean().abs()
        y_past = y_now.detach()
    return activities


def train_oja(
    net: nn.Linear, stream: DigitStream, centre: Tensor, training: TrainingSettings
) -> Tensor:
    """Oja's rule on centred canvases, without weight decay (notebook `ojas_rule=True`)."""
    activities = torch.zeros(training.steps)
    weight = net.weight.data
    # Drawn and discarded so the stream matches the gradient rules' frame for frame.
    stream.first_batch()
    for step in range(training.steps):
        inputs = stream.next_batch() - centre
        with torch.no_grad():
            y_now = net(inputs)
            update = (y_now * (inputs - y_now * weight)).mean(dim=0)
            weight += training.learning_rate * update
        activities[step] = y_now.mean().abs()
    return activities


@dataclass(frozen=True)
class RunResult:
    weights: Tensor
    selectivity: Selectivity
    activities: Tensor


# One seed: the trained runs by (sequence, condition), and the random-weight neuron.
SeedResults = tuple[dict[tuple[Sequence, Condition], RunResult], RunResult]


def run_condition(
    config: MnistConfig,
    seed: int,
    run: tuple[Sequence, Condition | None],
    data: tuple[DigitPools, TestCanvases],
) -> RunResult:
    """One (seed, sequence, condition); condition None is the untrained random-weight neuron.

    Every condition of a seed starts from the same weights and sees the same frames, because
    the seed is reset before the weights are drawn and the stream has its own generator.
    """
    sequence, condition = run
    pools, tests = data
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    centre = random_canvases(pools, config.data.centre_batch, generator).mean(dim=0)
    net = nn.Linear(CANVAS_SIDE * CANVAS_SIDE, 1, bias=False)
    stream = DigitStream(pools, sequence, config.training.batch_size, generator)
    if condition is None:
        with torch.no_grad():
            activities = net(stream.first_batch()).mean().abs().reshape(1)
    elif condition is Condition.OJA:
        activities = train_oja(net, stream, centre, config.training)
    else:
        coefficients = condition.coefficients()
        if coefficients is None:
            raise ValueError(f"{condition} has no LPL coefficients")
        activities = train_gradient_rule(net, stream, coefficients, config.training)
    weights = net.weight.detach().reshape(CANVAS_SIDE, CANVAS_SIDE).clone()
    return RunResult(weights, measure_selectivity(net, tests), activities)


@dataclass(frozen=True)
class ResultTable:
    """Every seed's results; arrays are indexed [seed, sequence, condition, ...]."""

    seeds: list[int]
    sequences: list[Sequence]
    conditions: list[Condition]
    location: numpy.ndarray
    digit: numpy.ndarray
    weights: numpy.ndarray
    activities: numpy.ndarray
    random_location: numpy.ndarray
    random_digit: numpy.ndarray
    random_weights: numpy.ndarray

    def save(self, path: Path) -> None:
        numpy.savez_compressed(
            path,
            seeds=numpy.array(self.seeds),
            sequences=numpy.array([str(sequence) for sequence in self.sequences]),
            conditions=numpy.array([str(condition) for condition in self.conditions]),
            location=self.location,
            digit=self.digit,
            weights=self.weights,
            activities=self.activities,
            random_location=self.random_location,
            random_digit=self.random_digit,
            random_weights=self.random_weights,
        )


def load_result_table(path: Path) -> ResultTable:
    with numpy.load(path) as saved:
        return ResultTable(
            seeds=[int(seed) for seed in saved["seeds"]],
            sequences=[Sequence(name) for name in saved["sequences"]],
            conditions=[Condition(name) for name in saved["conditions"]],
            location=saved["location"],
            digit=saved["digit"],
            weights=saved["weights"],
            activities=saved["activities"],
            random_location=saved["random_location"],
            random_digit=saved["random_digit"],
            random_weights=saved["random_weights"],
        )


def log_seed(
    writer: MetricsWriter, seed: int, results: SeedResults, training: TrainingSettings
) -> None:
    """The activity traces of one seed's runs, then its final row."""
    trained, random_result = results
    for (sequence, condition), result in trained.items():
        key = f"train/{sequence}/{condition}/activity"
        for step in range(training.log_every - 1, training.steps, training.log_every):
            writer.log(step + 1, seed=seed, **{key: result.activities[step].item()})
    final: dict[str, float] = {"seed": seed}
    for (sequence, condition), result in trained.items():
        prefix = f"final/{sequence}/{condition}"
        final[f"{prefix}/location_selectivity"] = result.selectivity.location
        final[f"{prefix}/digit_selectivity"] = result.selectivity.digit
        final[f"{prefix}/final_activity"] = result.activities[-1].item()
    final[f"final/{RANDOM_KEY}/location_selectivity"] = random_result.selectivity.location
    final[f"final/{RANDOM_KEY}/digit_selectivity"] = random_result.selectivity.digit
    final[f"final/{RANDOM_KEY}/initial_activity"] = random_result.activities[0].item()
    writer.log(training.steps, **final)


def run_seed(config: MnistConfig, seed: int, data: tuple[DigitPools, TestCanvases]) -> SeedResults:
    trained: dict[tuple[Sequence, Condition], RunResult] = {}
    for sequence in config.sequences:
        for condition in config.conditions:
            run = (sequence, condition)
            trained[run] = run_condition(config, seed, run, data)
    # The random neuron's weights are the trained runs' initial weights (same seed reset).
    random_result = run_condition(config, seed, (config.sequences[0], None), data)
    return trained, random_result


def stack_results(config: MnistConfig, per_seed: list[SeedResults]) -> ResultTable:
    def grid(value: Callable[[RunResult], float | numpy.ndarray]) -> numpy.ndarray:
        rows = [
            [
                [value(trained[(sequence, condition)]) for condition in config.conditions]
                for sequence in config.sequences
            ]
            for trained, _ in per_seed
        ]
        return numpy.array(rows)

    randoms = [random_result for _, random_result in per_seed]
    return ResultTable(
        seeds=list(config.seeds),
        sequences=list(config.sequences),
        conditions=list(config.conditions),
        location=grid(lambda result: result.selectivity.location),
        digit=grid(lambda result: result.selectivity.digit),
        weights=grid(lambda result: result.weights.numpy()),
        activities=grid(lambda result: result.activities.numpy()),
        random_location=numpy.array([result.selectivity.location for result in randoms]),
        random_digit=numpy.array([result.selectivity.digit for result in randoms]),
        random_weights=numpy.stack([result.weights.numpy() for result in randoms]),
    )


def run_experiment(config: MnistConfig, writer: MetricsWriter) -> ResultTable:
    pools = load_digit_pools(config.data)
    data = (pools, build_test_canvases(pools))
    per_seed: list[SeedResults] = []
    for seed in config.seeds:
        results = run_seed(config, seed, data)
        log_seed(writer, seed, results, config.training)
        per_seed.append(results)
        log.info("seed %d done", seed)
    return stack_results(config, per_seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the MNIST toy-digits experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="the config's smoke seeds/steps")
    parser.add_argument("--download", action="store_true", help="fetch MNIST, then exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_mnist_config(args.config)
    if args.download:
        MNIST(str(config.data.root), train=True, download=True)
        print(f"MNIST present and checked in {config.data.root}")
        return
    if args.smoke:
        config = config.for_smoke()
    run_dir = start_run(args.config, config)
    with MetricsWriter() as writer:
        table = run_experiment(config, writer)
    table.save(run_dir / RESULTS_FILE_NAME)
    log.info("results in %s", run_dir / RESULTS_FILE_NAME)


if __name__ == "__main__":
    main()
