"""Configuration of the IT swap experiment (Fig. 4; plan §1.4).

The file is validated here, at the edge, and trusted inside. Stage 1 (pretraining) is an
ordinary conv-net run with `swap/pretrain.yaml`; this config covers stages 2 and 3.
"""

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroscience_project.lpl.convnet_config import ConvNetConfig, DataSettings, load_convnet_config
from neuroscience_project.lpl.rule import CONV_NET_VARIANCE_EPSILON, LPLCoefficients, LPLConfig

FROZEN = ConfigDict(extra="forbid", frozen=True)


class Rule(StrEnum):
    """The learning rule of stage 3: the paper's LPL, or the exploratory E-W1 without prediction."""

    LPL = "lpl"
    PRED_OFF = "pred_off"

    @property
    def predictive(self) -> bool:
        return self is Rule.LPL


class Protocol(StrEnum):
    """How stages 2 and 3 are run.

    METHODS is the protocol written from the paper's Methods before the CIFAR-10 run (plan
    D-W2). NOTEBOOK is the authors' `notebooks/4 - Comparison to experimental data.ipynb`,
    ported in swap_notebook.py.
    """

    METHODS = "methods"
    NOTEBOOK = "notebook"

    @property
    def dense_has_bias(self) -> bool:
        """The notebook's `nn.Linear(13 * z_dim, z_dim)` keeps its bias; ours has none."""
        return self is Protocol.NOTEBOOK


class CurveName(StrEnum):
    """The three panels of Fig. 4b."""

    SWAP = "swap"
    NONSWAP = "nonswap"
    CONTROL = "control"


class Stage(StrEnum):
    """What a metrics row of a swap run records."""

    DENSE = "dense"
    INVARIANCE = "invariance"
    SWAP = "swap"


class CanvasSettings(BaseModel):
    """A canvas `slots` images tall and one image wide; positions are slot indices."""

    model_config = FROZEN

    slots: int = Field(ge=3)
    x1_slot: int = Field(ge=0)
    centre_slot: int = Field(ge=0)
    x2_slot: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_slots(self) -> "CanvasSettings":
        positions = (self.x1_slot, self.centre_slot, self.x2_slot)
        if len(set(positions)) != len(positions):
            raise ValueError(f"X1, Xc and X2 need different slots, got {positions}")
        if max(positions) >= self.slots:
            raise ValueError(f"a position is outside the {self.slots}-slot canvas")
        return self


class DenseStageSettings(BaseModel):
    """Stage 2: the dense layer trained with LPL on the canvas, conv blocks frozen."""

    model_config = FROZEN

    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    output_units: int = Field(ge=2)
    # Only smoke runs cut epochs short; None trains on every batch.
    max_steps_per_epoch: int | None = Field(default=None, ge=1)
    # Images per position for the position-invariance check (W5), from the validation split.
    invariance_images: int = Field(ge=2)
    # Diagnostic only: also measure W5 at epoch 0 and every this many epochs; None: at the end.
    invariance_every_epochs: int | None = Field(default=None, ge=1)
    # Canvases per forward pass of the frozen conv blocks; the dense step still sees the whole
    # batch. None passes the batch at once (CIFAR-10); 96-px canvases need less at a time.
    conv_batch_size: int | None = Field(default=None, ge=1)


class SwapStageSettings(BaseModel):
    """Stage 3: swap exposures, conv blocks on restored Adam, dense layer on SGD."""

    model_config = FROZEN

    swap_pairs: int = Field(ge=2)
    control_pairs: int = Field(ge=2)
    exposures: int = Field(ge=1)
    measure_every: int = Field(ge=1)
    conv_learning_rate: float = Field(gt=0)
    dense_learning_rate: float = Field(gt=0)
    # Seed s draws its pairs with seed s + this offset, apart from the training streams.
    pair_seed_offset: int

    @model_validator(mode="after")
    def _check_pairs(self) -> "SwapStageSettings":
        if self.swap_pairs % 2 or self.control_pairs % 2:
            raise ValueError("pair counts must be even: half use X1 as swap position, half X2")
        return self


class NotebookSettings(BaseModel):
    """What only the notebook protocol needs; the defaults are the notebook's values."""

    model_config = FROZEN

    # `weight_decay` of the notebook's stage-2 Adam and stage-3 SGD, on weights only.
    weight_decay: float = Field(default=1.5e-6, ge=0)
    # The notebook takes the first 48 images of evaluation batch 1 of 192, i.e. images
    # 192-239 of its test split. We take the same positions of our validation split.
    first_image: int = Field(default=192, ge=0)


class SwapSmokeSettings(BaseModel):
    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    dense_epochs: int = Field(ge=1)
    dense_max_steps_per_epoch: int = Field(ge=1)
    exposures: int = Field(ge=1)
    measure_every: int = Field(ge=1)


class SwapConfig(BaseModel):
    """Every setting of stages 2 and 3. Unknown keys are an error."""

    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    device: str
    protocol: Protocol = Protocol.METHODS
    notebook: NotebookSettings = Field(default_factory=NotebookSettings)
    data: DataSettings
    # The stage-1 config: its optimiser settings rebuild Adam before its state is restored.
    pretrain_config: Path
    # Folders holding the stage-1 checkpoints `lpl-seed<s>.pt`.
    checkpoint_dirs: list[Path] = Field(min_length=1)
    variance_epsilon: float = Field(gt=0, default=CONV_NET_VARIANCE_EPSILON)
    canvas: CanvasSettings
    dense: DenseStageSettings
    swap: SwapStageSettings
    smoke: SwapSmokeSettings

    def pretraining(self) -> ConvNetConfig:
        """The stage-1 config; it must have trained on the dataset the canvas is built from."""
        pretraining = load_convnet_config(self.pretrain_config)
        if pretraining.data.dataset is not self.data.dataset:
            raise ValueError(
                f"{self.pretrain_config} pretrains on {pretraining.data.dataset}, "
                f"but this swap config uses {self.data.dataset}"
            )
        return pretraining

    def lpl_config(self, rule: Rule) -> LPLConfig:
        """The LPL loss of both optimisers; the exploratory run E-W1 turns prediction off."""
        full = LPLCoefficients()
        coefficients = (
            full if rule.predictive else LPLCoefficients(0.0, full.hebbian, full.decorrelation)
        )
        return LPLConfig(coefficients=coefficients, variance_epsilon=self.variance_epsilon)

    def checkpoint_path(self, seed: int) -> Path:
        """The one stage-1 checkpoint of a seed; raises unless exactly one folder has it."""
        name = f"lpl-seed{seed}.pt"
        found = [folder / name for folder in self.checkpoint_dirs if (folder / name).is_file()]
        if len(found) != 1:
            raise FileNotFoundError(f"{name}: found {len(found)} in {self.checkpoint_dirs}")
        return found[0]

    def for_smoke(self) -> "SwapConfig":
        """Fewer seeds, a few dense steps and a few exposures; exercises every code path."""
        smoke = self.smoke
        dense = self.dense.model_copy(
            update={
                "epochs": smoke.dense_epochs,
                "max_steps_per_epoch": smoke.dense_max_steps_per_epoch,
            }
        )
        swap = self.swap.model_copy(
            update={"exposures": smoke.exposures, "measure_every": smoke.measure_every}
        )
        return self.model_copy(update={"seeds": smoke.seeds, "dense": dense, "swap": swap})


def load_swap_config(path: Path) -> SwapConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return SwapConfig.model_validate(raw)
