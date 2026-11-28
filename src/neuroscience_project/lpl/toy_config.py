"""Configuration of the single-neuron experiment (Fig. 2b, 2c, ED Fig. 8a, 8b).

Every value comes from the official notebook `2 - Toy 2D.ipynb` unless its field says
otherwise. The YAML file is validated here, at the edge, and trusted inside the simulator.
"""

from enum import StrEnum
from pathlib import Path

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroscience_project.lpl.rule import TOY_VARIANCE_EPSILON, LPLCoefficients


class Rule(StrEnum):
    """The learning rules compared on the single neuron."""

    LPL = "lpl"
    # Hebbian term and weight decay only.
    PRED_OFF = "pred_off"
    # Predictive term and weight decay only.
    HEBB_OFF = "hebb_off"
    OJA = "oja"

    def coefficients(self) -> LPLCoefficients | None:
        """The LPL loss weights of a gradient rule; None for Oja's manual update."""
        # A single neuron has no pairs of units, so decorrelation is always off.
        by_rule = {
            Rule.LPL: LPLCoefficients(predictive=1.0, hebbian=1.0, decorrelation=0.0),
            Rule.PRED_OFF: LPLCoefficients(predictive=0.0, hebbian=1.0, decorrelation=0.0),
            Rule.HEBB_OFF: LPLCoefficients(predictive=1.0, hebbian=0.0, decorrelation=0.0),
            Rule.OJA: None,
        }
        return by_rule[self]


class Spacing(StrEnum):
    LINEAR = "linear"
    LOG10 = "log10"


class Grid(BaseModel):
    """`num` points from `start` to `stop`, as torch.linspace or torch.logspace (base 10)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: float
    stop: float
    num: int = Field(ge=1)
    spacing: Spacing

    def values(self) -> list[float]:
        # The notebook builds its grids as float32 tensors, so the grid points (and the
        # learning rates derived from them) are those float32 values.
        if self.spacing is Spacing.LOG10:
            points = torch.logspace(self.start, self.stop, self.num)
        else:
            points = torch.linspace(self.start, self.stop, self.num)
        return points.tolist()


def grid_values(axis: float | Grid) -> list[float]:
    if isinstance(axis, Grid):
        return axis.values()
    return [axis]


class PanelConfig(BaseModel):
    """One figure panel: every rule is run at every (σ_y, P) grid point."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: list[Rule] = Field(min_length=1)
    sigma_y: float | Grid
    crossover_probability: float | Grid

    def grid_points(self) -> list[tuple[float, float]]:
        """(σ_y, P) at every grid point of the panel, σ_y-major."""
        sigmas = grid_values(self.sigma_y)
        probabilities = grid_values(self.crossover_probability)
        return [(sigma, p) for sigma in sigmas for p in probabilities]

    @model_validator(mode="after")
    def _check_ranges(self) -> "PanelConfig":
        if min(grid_values(self.sigma_y)) <= 0:
            raise ValueError("sigma_y must be positive")
        probabilities = grid_values(self.crossover_probability)
        if min(probabilities) < 0 or max(probabilities) > 1:
            raise ValueError("crossover_probability must lie in [0, 1]")
        if len(set(self.rules)) != len(self.rules):
            raise ValueError(f"a rule is listed twice: {self.rules}")
        return self


class DataConfig(BaseModel):
    """The two-cluster input stream (notebook `sample_data`, `next_sequence_element`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cluster_centre: float = Field(gt=0)
    sigma_x: float = Field(ge=0)
    chains: int = Field(ge=2)
    validation_points: int = Field(ge=2)

    @model_validator(mode="after")
    def _check_even(self) -> "DataConfig":
        # Both sets start with exactly half of their points in each cluster.
        if self.chains % 2 or self.validation_points % 2:
            raise ValueError("chains and validation_points must be even")
        return self


class TrainingConfig(BaseModel):
    """Plain SGD on every run; lr = min(base, base / σ_y) as in the notebook."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: int = Field(ge=1)
    base_learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    variance_epsilon: float = Field(gt=0, default=TOY_VARIANCE_EPSILON)
    log_every: int = Field(ge=1)
    activity_window: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_schedule(self) -> "TrainingConfig":
        if self.steps % self.log_every:
            raise ValueError("steps must be a multiple of log_every")
        if self.activity_window > self.steps:
            raise ValueError("activity_window cannot be longer than the run")
        return self


class SmokeConfig(BaseModel):
    """What a smoke run (`RLAB_SMOKE=1`) changes: fewer seeds and steps, nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds: list[int] = Field(min_length=1)
    steps: int = Field(ge=1)
    activity_window: int = Field(ge=1)


class ToyConfig(BaseModel):
    """Every setting of the single-neuron experiment. Unknown keys are an error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds: list[int] = Field(min_length=1)
    # Seed s draws its validation sets from a generator seeded s + validation_seed_offset.
    validation_seed_offset: int
    device: str
    data: DataConfig
    training: TrainingConfig
    panels: dict[str, PanelConfig] = Field(min_length=1)
    smoke: SmokeConfig

    @model_validator(mode="after")
    def _check_seeds(self) -> "ToyConfig":
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"a seed is listed twice: {self.seeds}")
        return self

    @model_validator(mode="after")
    def _check_notebook_step_rule(self) -> "ToyConfig":
        # The notebook trains for max(10 000, int(100 σ_y)) steps; one shared step count
        # reproduces that only if it covers the largest σ_y of every panel.
        largest_sigma = max(max(grid_values(panel.sigma_y)) for panel in self.panels.values())
        if self.training.steps < int(100 * largest_sigma):
            raise ValueError(f"steps must be at least 100 · max σ_y = {int(100 * largest_sigma)}")
        return self

    def for_smoke(self) -> "ToyConfig":
        """The same experiment cut down to the smoke seeds and steps."""
        smoke = self.smoke
        training = self.training.model_copy(
            update={"steps": smoke.steps, "activity_window": smoke.activity_window}
        )
        TrainingConfig.model_validate(training.model_dump())
        # model_copy skips validation, so the step rule is deliberately not applied to smoke.
        return self.model_copy(update={"seeds": smoke.seeds, "training": training})


def load_toy_config(path: Path) -> ToyConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return ToyConfig.model_validate(raw)
