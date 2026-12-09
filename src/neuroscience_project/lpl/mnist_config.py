"""The MNIST toy-digits experiment's config (research/experiments/mnist/config.yaml), validated.

Every value comes from the official notebook `S2 - Toy digits.ipynb` (commit `0210f55`) unless
its field says otherwise; plan §1.9 and criteria M1-M2 in §2.8. The YAML is validated here, at
the edge, and trusted inside the training loop.
"""

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroscience_project.lpl.rule import TOY_VARIANCE_EPSILON, LPLCoefficients

FROZEN = ConfigDict(extra="forbid", frozen=True)
# The notebook's random-weight baseline; measured once per seed, never trained.
RANDOM_KEY = "random"


class Condition(StrEnum):
    """The trained rules of the notebook (`algos`)."""

    LPL = "lpl"
    # Hebbian term and weight decay only.
    PRED_OFF = "pred_off"
    OJA = "oja"

    def coefficients(self) -> LPLCoefficients | None:
        """The LPL loss weights of a gradient rule; None for Oja's manual update."""
        # A single neuron has no pairs of units, so decorrelation is always off.
        by_condition = {
            Condition.LPL: LPLCoefficients(predictive=1.0, hebbian=1.0, decorrelation=0.0),
            Condition.PRED_OFF: LPLCoefficients(predictive=0.0, hebbian=1.0, decorrelation=0.0),
            Condition.OJA: None,
        }
        return by_condition[self]


class Sequence(StrEnum):
    """Which feature stays constant along each chain (the notebook's `sequences`)."""

    # 'Loc. seq.': a chain keeps its quadrant; every frame is a fresh random digit.
    LOCATION = "location"
    # 'Dig. seq.': a chain keeps its digit class; every frame is a fresh exemplar at a
    # random quadrant.
    DIGIT = "digit"


class DataSettings(BaseModel):
    model_config = FROZEN

    root: Path
    # The two classes; the first is label 0 ("fives"), the second label 1 ("sixes").
    digits: tuple[int, int]
    # The first this-many images of each class in MNIST's training file are trained on and
    # the last this-many are the test images, as in the notebook. They must not overlap.
    images_per_digit: int = Field(gt=0)
    # Oja's input centre is the mean of one random batch of this many canvases
    # (notebook: `get_init_batch(2000)[0].mean(dim=0)`).
    centre_batch: int = Field(gt=1)

    @model_validator(mode="after")
    def digits_differ(self) -> "DataSettings":
        first, second = self.digits
        if first == second or not (0 <= first <= 9 and 0 <= second <= 9):
            raise ValueError(f"digits must be two different classes 0-9, got {self.digits}")
        return self


class TrainingSettings(BaseModel):
    """Plain SGD, as the notebook's `trainer`; Oja is a manual update without weight decay."""

    model_config = FROZEN

    batch_size: int = Field(ge=2)
    steps: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    variance_epsilon: float = Field(gt=0, default=TOY_VARIANCE_EPSILON)
    log_every: int = Field(ge=1)


class AnalysisSettings(BaseModel):
    """Cutoffs of criteria M1-M2 (plan §2.8)."""

    model_config = FROZEN

    # M1: the slow feature's selectivity must be at least this multiple of the other's.
    preference_ratio: float = Field(gt=1)
    # M1: and exceed the random-weight neuron's selectivity to that feature by this much.
    random_margin: float = Field(ge=0)
    # M2: largest allowed change of a seed-mean selectivity between the two sequences.
    sequence_tolerance: float = Field(gt=0)


class SmokeSettings(BaseModel):
    """What a smoke run (`RLAB_SMOKE=1`) changes: fewer seeds and steps, nothing else."""

    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    steps: int = Field(ge=1)


class MnistConfig(BaseModel):
    """Every setting of the toy-digits experiment. Unknown keys are an error."""

    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    data: DataSettings
    training: TrainingSettings
    conditions: list[Condition] = Field(min_length=1)
    sequences: list[Sequence] = Field(min_length=1)
    analysis: AnalysisSettings
    smoke: SmokeSettings

    @model_validator(mode="after")
    def nothing_listed_twice(self) -> "MnistConfig":
        for name, values in (
            ("seed", self.seeds),
            ("condition", self.conditions),
            ("sequence", self.sequences),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"a {name} is listed twice: {values}")
        return self

    @model_validator(mode="after")
    def batch_fits_one_class(self) -> "MnistConfig":
        # Frames are drawn without replacement, so a larger batch would silently shrink.
        if self.training.batch_size > self.data.images_per_digit:
            raise ValueError("batch_size cannot exceed images_per_digit")
        return self

    def for_smoke(self) -> "MnistConfig":
        """The same experiment cut down to the smoke seeds and steps."""
        training = self.training.model_copy(update={"steps": self.smoke.steps})
        return self.model_copy(update={"seeds": self.smoke.seeds, "training": training})


def load_mnist_config(path: Path) -> MnistConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return MnistConfig.model_validate(raw)
