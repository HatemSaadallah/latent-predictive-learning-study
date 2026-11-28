"""The single-neuron synthetic experiment (Fig. 2, ED Fig. 8): input stream and training loop.

Input (notebook `2 - Toy 2D.ipynb`): B parallel chains of 2-D points. The slow feature x is
the cluster, ±c with Gaussian jitter σ_x; the fast feature y ~ N(0, σ_y²) is redrawn at every
step. A chain stays in its cluster except that with probability P it crosses to the other.

Neuron: linear z = w·(x, y), no bias. The gradient rules minimise the LPL loss of
`rule.lpl_layer_loss` with a stop-gradient on z(t−1) and the Hebbian term on z(t) only, plus
torch-SGD weight decay. Oja's rule is the notebook's manual update with the same decay.

Every run (one rule at one grid point) is independent, but all runs of a seed are simulated
together: weights are an (R, 2) tensor and inputs (R, B, 2), so one step advances all runs.

The rules at one grid point of a panel form a data group: every random draw (initial
weights, chains, crossovers, noise, validation set) is made once per group and copied to
its runs, so the rules are compared on identical inputs and differ only in the update.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from neuroscience_project.lpl.rule import LPLConfig, TemporalTarget, lpl_layer_loss
from neuroscience_project.lpl.toy_config import DataConfig, Rule, ToyConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSpec:
    """One independent neuron: a rule at one grid point of one panel."""

    panel: str
    rule: Rule
    grid_index: int
    sigma_y: float
    crossover_probability: float

    @property
    def key(self) -> str:
        return f"{self.panel}/{self.rule}/{self.grid_index:02d}"


def build_run_specs(config: ToyConfig) -> list[RunSpec]:
    """All runs of one seed, grouped by rule so that each rule is one contiguous block."""
    specs: list[RunSpec] = []
    for panel_name, panel in config.panels.items():
        for rule in panel.rules:
            for index, (sigma, p) in enumerate(panel.grid_points()):
                specs.append(RunSpec(panel_name, rule, index, sigma, p))
    rule_order = list(Rule)
    return sorted(specs, key=lambda spec: rule_order.index(spec.rule))


def rule_blocks(specs: list[RunSpec]) -> dict[Rule, slice]:
    """The contiguous slice of runs that use each rule (specs from `build_run_specs`)."""
    blocks: dict[Rule, slice] = {}
    for rule in Rule:
        indices = [index for index, spec in enumerate(specs) if spec.rule is rule]
        if indices:
            blocks[rule] = slice(indices[0], indices[-1] + 1)
    return blocks


@dataclass(frozen=True)
class DataGroups:
    """Runs that share their random draws: the rules at one grid point of one panel."""

    # Group index of every run (R,), into the per-group tensors below.
    run_group: Tensor
    sigma_y: Tensor
    crossover_probability: Tensor

    @property
    def count(self) -> int:
        return self.sigma_y.shape[0]


def build_data_groups(specs: list[RunSpec], device: str) -> DataGroups:
    """One group per (panel, grid point), in order of first appearance in `specs`."""
    group_of_key: dict[tuple[str, int], int] = {}
    group_specs: list[RunSpec] = []
    run_group: list[int] = []
    for spec in specs:
        key = (spec.panel, spec.grid_index)
        if key not in group_of_key:
            group_of_key[key] = len(group_specs)
            group_specs.append(spec)
        run_group.append(group_of_key[key])
    sigma_y = [spec.sigma_y for spec in group_specs]
    probabilities = [spec.crossover_probability for spec in group_specs]
    return DataGroups(
        run_group=torch.tensor(run_group, device=device),
        sigma_y=torch.tensor(sigma_y, device=device),
        crossover_probability=torch.tensor(probabilities, device=device),
    )


def sample_balanced_points(
    sigma_y: Tensor, num_points: int, data: DataConfig, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """Notebook `sample_data` for every run: first half at x = +c, second half at x = −c.

    Returns points (R × N × 2) and cluster signs (R × N, ±1).
    """
    num_runs = sigma_y.shape[0]
    half = num_points // 2
    signs = torch.ones(num_runs, num_points, device=sigma_y.device)
    signs[:, half:] = -1.0
    return points_in_clusters(signs, sigma_y, data, generator), signs


def points_in_clusters(
    signs: Tensor, sigma_y: Tensor, data: DataConfig, generator: torch.Generator
) -> Tensor:
    """Fresh points in the clusters given by `signs` (R × N): x = ±c + σ_x ε, y = σ_y ε'."""
    shape = signs.shape
    device = signs.device
    x_jitter = torch.randn(shape, generator=generator, device=device)
    y_noise = torch.randn(shape, generator=generator, device=device)
    slow = data.cluster_centre * signs + data.sigma_x * x_jitter
    fast = sigma_y[:, None] * y_noise
    return torch.stack([slow, fast], dim=-1)


def next_cluster_signs(
    signs: Tensor, crossover_probability: Tensor, generator: torch.Generator
) -> Tensor:
    """Each chain keeps its cluster, or crosses to the other with probability P of its run."""
    draws = torch.rand(signs.shape, generator=generator, device=signs.device)
    crosses = draws < crossover_probability[:, None]
    return torch.where(crosses, -signs, signs)


def neuron_output(weights: Tensor, points: Tensor) -> Tensor:
    """z = w·p for every run: weights R × 2, points R × N × 2 → R × N."""
    return torch.einsum("rni,ri->rn", points, weights)


def selectivity(weights: Tensor, points: Tensor, signs: Tensor) -> Tensor:
    """Eq. 9, χ = |⟨z⟩_{+c} − ⟨z⟩_{−c}| / (z_max − z_min), per run on its validation set."""
    outputs = neuron_output(weights, points)
    positive = signs > 0
    positive_mean = (outputs * positive).sum(dim=1) / positive.sum(dim=1)
    negative_mean = (outputs * ~positive).sum(dim=1) / (~positive).sum(dim=1)
    output_range = outputs.amax(dim=1) - outputs.amin(dim=1)
    return (positive_mean - negative_mean).abs() / output_range


def default_linear_init(num_runs: int, generator: torch.Generator, device: str) -> Tensor:
    """nn.Linear(2, 1)'s default init, U(−1/√2, 1/√2) per weight, drawn from `generator`."""
    bound = 2.0**-0.5
    uniform = torch.rand(num_runs, 2, generator=generator, device=device)
    return (2.0 * uniform - 1.0) * bound


def learning_rates(specs: list[RunSpec], base_rate: float, device: str) -> Tensor:
    """The notebook's lr = min(base, base / σ_y) for every run."""
    rates = [min(base_rate, base_rate / spec.sigma_y) for spec in specs]
    return torch.tensor(rates, device=device)


def lpl_run_losses(z_past: Tensor, z_now: Tensor, config: LPLConfig) -> Tensor:
    """The LPL loss of every run (R,) from its outputs at t−1 and t (R × B each)."""

    def one_run_loss(run_past: Tensor, run_now: Tensor) -> Tensor:
        return lpl_layer_loss(run_past[:, None], run_now[:, None], config).total

    return torch.vmap(one_run_loss)(z_past, z_now)


def oja_descent_direction(weights: Tensor, points: Tensor, outputs: Tensor) -> Tensor:
    """−mean_b[z (p − z w)], so that w ← w − lr·(this + decay·w) is the notebook's Oja step."""
    residual = points - outputs[..., None] * weights[:, None, :]
    return -(outputs[..., None] * residual).mean(dim=1)


@dataclass(frozen=True)
class Snapshot:
    """The state of every run after `step` updates (step 0 is the initial state)."""

    step: int
    weights: Tensor
    selectivity: Tensor
    # mean_b |z(t)| and the unbiased var_b z(t) of the training step that ended here.
    activity: Tensor
    output_variance: Tensor


@dataclass(frozen=True)
class SeedResult:
    """Every run of one seed: its snapshots over time and its activity at the end."""

    seed: int
    specs: list[RunSpec]
    snapshots: list[Snapshot]
    # mean over the last `activity_window` steps of mean_b |z(t)| (Fig. 2c, T3).
    window_activity: Tensor
    seconds: float


SnapshotCallback = Callable[[Snapshot], None]


class SingleNeuronSimulation:
    """All runs of one seed, advanced together one SGD (or Oja) step at a time."""

    def __init__(self, config: ToyConfig, specs: list[RunSpec], seed: int) -> None:
        device = config.device
        self.config = config
        self.specs = specs
        self.blocks = rule_blocks(specs)
        self.groups = build_data_groups(specs, device)
        run_group = self.groups.run_group
        self.generator = torch.Generator(device).manual_seed(seed)
        validation_generator = torch.Generator(device)
        validation_generator.manual_seed(seed + config.validation_seed_offset)
        self.learning_rates = learning_rates(specs, config.training.base_learning_rate, device)
        group_weights = default_linear_init(self.groups.count, self.generator, device)
        self.weights = group_weights[run_group]
        data = config.data
        group_points, self.group_signs = sample_balanced_points(
            self.groups.sigma_y, data.chains, data, self.generator
        )
        self.points = group_points[run_group]
        validation_points, validation_signs = sample_balanced_points(
            self.groups.sigma_y, data.validation_points, data, validation_generator
        )
        self.validation_points = validation_points[run_group]
        self.validation_signs = validation_signs[run_group]

    def loss_config(self, rule: Rule) -> LPLConfig:
        coefficients = rule.coefficients()
        if coefficients is None:
            raise ValueError(f"{rule} has no LPL loss")
        epsilon = self.config.training.variance_epsilon
        return LPLConfig(coefficients, TemporalTarget.STOP_GRADIENT_PAST, epsilon)

    def descent_direction(
        self, weights: Tensor, z_past: Tensor, z_now: Tensor, points_now: Tensor
    ) -> Tensor:
        """Per-run loss gradient (gradient rules) or negated Oja update, before decay."""
        direction = torch.zeros_like(weights)
        run_losses = [
            lpl_run_losses(z_past[block], z_now[block], self.loss_config(rule)).sum()
            for rule, block in self.blocks.items()
            if rule is not Rule.OJA
        ]
        if run_losses:
            # Runs share no weights, so the gradient of the summed loss is each run's own.
            summed_loss = torch.stack(run_losses).sum()
            (direction,) = torch.autograd.grad(summed_loss, weights)
        if Rule.OJA in self.blocks:
            block = self.blocks[Rule.OJA]
            oja_weights = weights[block].detach()
            oja_outputs = z_now[block].detach()
            direction[block] = oja_descent_direction(oja_weights, points_now[block], oja_outputs)
        return direction

    def step(self) -> Tensor:
        """One step of every run; returns z(t) (R × B) computed before the update."""
        data = self.config.data
        groups = self.groups
        signs_now = next_cluster_signs(
            self.group_signs, groups.crossover_probability, self.generator
        )
        group_points_now = points_in_clusters(signs_now, groups.sigma_y, data, self.generator)
        points_now = group_points_now[groups.run_group]
        weights = self.weights.clone().requires_grad_(True)
        z_past = neuron_output(weights, self.points)
        z_now = neuron_output(weights, points_now)
        direction = self.descent_direction(weights, z_past, z_now, points_now)
        decay = self.config.training.weight_decay
        old_weights = weights.detach()
        self.weights = old_weights - self.learning_rates[:, None] * (
            direction + decay * old_weights
        )
        self.points = points_now
        self.group_signs = signs_now
        return z_now.detach()

    def snapshot(self, step: int, z_now: Tensor) -> Snapshot:
        chi = selectivity(self.weights, self.validation_points, self.validation_signs)
        return Snapshot(
            step=step,
            weights=self.weights.clone(),
            selectivity=chi,
            activity=z_now.abs().mean(dim=1),
            output_variance=z_now.var(dim=1),
        )


def simulate_seed(
    config: ToyConfig, seed: int, on_snapshot: SnapshotCallback | None = None
) -> SeedResult:
    """Train every run of the config for one seed, taking a snapshot every `log_every` steps."""
    started = time.perf_counter()
    specs = build_run_specs(config)
    simulation = SingleNeuronSimulation(config, specs, seed)
    training = config.training
    initial_outputs = neuron_output(simulation.weights, simulation.points)
    snapshots = [simulation.snapshot(0, initial_outputs)]
    if on_snapshot is not None:
        on_snapshot(snapshots[0])
    window_start = training.steps - training.activity_window
    window_sum = torch.zeros(len(specs), device=config.device)
    for step in range(1, training.steps + 1):
        z_now = simulation.step()
        if step > window_start:
            window_sum += z_now.abs().mean(dim=1)
        if step % training.log_every == 0:
            snapshots.append(simulation.snapshot(step, z_now))
            if on_snapshot is not None:
                on_snapshot(snapshots[-1])
    seconds = time.perf_counter() - started
    log.info("seed %d: %d runs × %d steps in %.1f s", seed, len(specs), training.steps, seconds)
    window_activity = window_sum / training.activity_window
    return SeedResult(seed, specs, snapshots, window_activity, seconds)
