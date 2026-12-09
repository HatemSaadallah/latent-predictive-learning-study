"""Frozen run settings for the 3D Shapes experiment."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.shapes3d_data import DEFAULT_BATCH_SIZE, TRAIN_STEPS_PER_EPOCH

SHAPES3D_CONDITIONS = (Condition.LPL, Condition.PRED_OFF, Condition.RANDOM_INIT, Condition.PIXELS)
MAX_NUMPY_SEED = 2**32 - 1


class Shapes3DConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    conditions: tuple[Condition, ...] = Field(default=SHAPES3D_CONDITIONS, min_length=1)
    seeds: tuple[int, ...] = Field(default=(0, 1, 2, 3), min_length=1)
    data_path: Path = Path("data/shapes3d/3dshapes.h5")
    trajectory_seed: int = Field(default=0, ge=0)
    batch_size: int = Field(default=DEFAULT_BATCH_SIZE, ge=2)
    epochs: int = Field(default=78, ge=1)
    steps_per_epoch: int = Field(default=TRAIN_STEPS_PER_EPOCH, ge=1)
    learning_rate: float = Field(default=1e-5, gt=0)
    weight_decay: float = Field(default=1.5e-6, ge=0)
    warmup_epochs: int = Field(default=10, ge=0)
    final_lr: float = Field(default=1e-6, ge=0)
    eval_every_epochs: int = Field(default=13, ge=1)
    eval_batch_size: int = Field(default=256, ge=1)
    eval_max_images: int = Field(default=8192, ge=2)
    probe_epochs: int = Field(default=20, ge=1)
    vote_repeats: int = Field(default=64, ge=1)
    vote_batch_size: int = Field(default=64, ge=2)
    rsm_contexts: int = Field(default=100, ge=1)

    @model_validator(mode="after")
    def validate_settings(self) -> Shapes3DConfig:
        if not set(self.conditions).issubset(SHAPES3D_CONDITIONS):
            raise ValueError(f"3D Shapes conditions must be drawn from {SHAPES3D_CONDITIONS}")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Conditions must be unique")
        if min(self.seeds) < 0 or max(self.seeds) > MAX_NUMPY_SEED:
            raise ValueError(f"Run seeds must be between 0 and {MAX_NUMPY_SEED}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Run seeds must be unique")
        if self.warmup_epochs == 1 or self.warmup_epochs >= self.epochs:
            raise ValueError("Warmup must be zero or at least two epochs and shorter than training")
        if self.final_lr > self.learning_rate:
            raise ValueError("Final learning rate must be at most the base learning rate")
        return self


def load_config(path: Path) -> Shapes3DConfig:
    with path.open(encoding="utf-8") as file:
        return Shapes3DConfig.model_validate(yaml.safe_load(file))
