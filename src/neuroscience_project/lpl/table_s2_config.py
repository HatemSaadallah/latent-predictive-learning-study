"""Batch D CIFAR-10 extensions using the table_s2 experiment name.

The published Supplementary Table S2 instead lists modifications of VGG-11.
"""

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from neuroscience_project.lpl.convnet import LearningRateSchedule
from neuroscience_project.lpl.convnet_config import FROZEN, DataSettings, ProbeConfig
from neuroscience_project.lpl.data import DEFAULT_DATA_ROOT, PRETRAIN_SIZE
from neuroscience_project.lpl.image_data import DatasetName
from neuroscience_project.lpl.probe import PARTICIPATION_RATIO_BATCH_SIZE


class TableS2Condition(StrEnum):
    RESNET_LPL = "resnet_lpl_ll"
    ALEXNET_LPL = "alexnet_lpl_ll"
    VGG11_VICREG = "vgg11_vicreg_ll"


class TableS2Config(BaseModel):
    model_config = FROZEN

    name: str = "table_s2"
    conditions: tuple[TableS2Condition, ...] = Field(default=tuple(TableS2Condition), min_length=1)
    seeds: tuple[int, ...] = Field(default=(0, 1, 2), min_length=1)
    device: str = "cuda"
    data: DataSettings = DataSettings(root=DEFAULT_DATA_ROOT, num_workers=4)
    epochs: int = Field(default=800, ge=1)
    batch_size: int = Field(default=1024, ge=2)
    learning_rate: float = Field(default=1e-3, gt=0, allow_inf_nan=False)
    warmup_epochs: int = Field(default=10, ge=0)
    warmup_start_learning_rate: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    final_learning_rate: float = Field(default=1e-6, ge=0, allow_inf_nan=False)
    weight_decay: float = Field(default=1.5e-6, ge=0, allow_inf_nan=False)
    adam_betas: tuple[float, float] = (0.9, 0.999)
    eval_batch_size: int = Field(default=PARTICIPATION_RATIO_BATCH_SIZE, ge=2)
    readout: ProbeConfig = ProbeConfig(epochs=20, batch_size=512, learning_rate=1e-3)
    width_multiplier: float = Field(default=1.0, gt=0, le=1)

    @model_validator(mode="after")
    def check_run_settings(self) -> "TableS2Config":
        if self.data.dataset is not DatasetName.CIFAR10:
            raise ValueError("the Table S2 extensions use CIFAR-10")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if any(not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError("seeds must be unsigned 32-bit integers")
        if self.warmup_epochs == 1 or self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be zero or at least two, and below epochs")
        if any(not 0 <= beta < 1 for beta in self.adam_betas):
            raise ValueError("Adam betas must be in [0, 1)")
        if PRETRAIN_SIZE % self.batch_size == 1:
            raise ValueError("batch_size would leave a singleton pretraining batch")
        return self

    def task(self, task_index: int) -> tuple[TableS2Condition, int]:
        if not 0 <= task_index < len(self.conditions) * len(self.seeds):
            raise ValueError(f"task index {task_index} is out of range")
        condition_index, seed_index = divmod(task_index, len(self.seeds))
        return self.conditions[condition_index], self.seeds[seed_index]

    def schedule(self) -> LearningRateSchedule:
        return LearningRateSchedule(
            base=self.learning_rate,
            warmup_start=self.warmup_start_learning_rate,
            final=self.final_learning_rate,
            warmup_epochs=self.warmup_epochs,
            max_epochs=self.epochs,
        )

    def for_smoke(self) -> "TableS2Config":
        return self.model_copy(
            update={
                "device": "cpu",
                "data": self.data.model_copy(update={"num_workers": 0}),
                "epochs": 1,
                "batch_size": 4,
                "warmup_epochs": 0,
                "eval_batch_size": 4,
                "readout": self.readout.model_copy(update={"epochs": 1, "batch_size": 4}),
                "width_multiplier": 1 / 64,
            }
        )


def load_config(path: Path) -> TableS2Config:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return TableS2Config.model_validate(raw)
