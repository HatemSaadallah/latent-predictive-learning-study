"""Settings, run provenance and split configuration for the STL-10 ablation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import STL10
from torchvision.datasets.utils import check_integrity

from neuroscience_project.envinfo import sha256_file, write_env_info
from neuroscience_project.lpl.convnet import NUM_CLASSES, Condition
from neuroscience_project.lpl.convnet_config import TrainingSettings
from neuroscience_project.lpl.convnet_train import PairBatch
from neuroscience_project.lpl.data import (
    SplitMismatchError,
    SplitName,
    TwoViewTransform,
    eval_transform,
    loader_generator,
    seed_data_loader_worker,
    view_transform,
)
from neuroscience_project.lpl.image_data import DatasetName
from neuroscience_project.lpl.probe import PARTICIPATION_RATIO_BATCH_SIZE, ProbeSettings
from neuroscience_project.lpl.rule import CONV_NET_VARIANCE_EPSILON
from neuroscience_project.lpl.run_setup import RESOLVED_CONFIG_FILE_NAME, experiment_inputs
from neuroscience_project.lpl.stl10 import (
    DEFAULT_STL10_ROOT,
    LABELLED_TRAIN_SIZE,
    STL10_FORMAT,
    STL10_TEST_SIZE,
    UNLABELED_SIZE,
    Stl10Images,
    load_stl10_split,
)
from neuroscience_project.run_manifest import write_input_manifest

CHECKPOINT_POLICY = "last_scheduled_epoch"
DEFAULT_CONFIG = Path("research/experiments/stl10/config.yaml")
SMOKE_BATCH_SIZE = 4
MAX_NUMPY_SEED = 2**32 - 1
STL10_ABLATION_TRAIN_SIZE = 4_000
EvalBatch = tuple[Tensor, Tensor]
LoaderItem = TypeVar("LoaderItem")


class AblationCondition(StrEnum):
    LPL = Condition.LPL
    PRED_OFF = Condition.PRED_OFF
    HEBB_OFF = Condition.HEBB_OFF
    DECORR_OFF = Condition.DECORR_OFF
    SUPERVISED_LL = "supervised_ll"
    RANDOM_INIT = Condition.RANDOM_INIT
    PIXELS = Condition.PIXELS

    @property
    def network_condition(self) -> Condition:
        if self is AblationCondition.SUPERVISED_LL:
            return Condition.SUPERVISED
        return Condition(self.value)


class AblationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    conditions: tuple[AblationCondition, ...] = Field(
        default=tuple(AblationCondition), min_length=1
    )
    seeds: tuple[int, ...] = Field(default=(0, 1, 2), min_length=1)
    dataset: DatasetName = DatasetName.STL10
    data_root: Path = DEFAULT_STL10_ROOT
    device: str = "cuda"
    num_workers: int = Field(default=6, ge=0)
    epochs: int = Field(default=200, ge=1)
    batch_size: int = Field(default=256, ge=2)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1.5e-6, ge=0)
    warmup_epochs: int = Field(default=10, ge=0)
    warmup_start_learning_rate: float = Field(default=0.0, ge=0)
    final_learning_rate: float = Field(default=1e-6, ge=0)
    adam_betas: tuple[float, float] = (0.9, 0.999)
    variance_epsilon: float = Field(default=CONV_NET_VARIANCE_EPSILON, gt=0)
    eval_every_epochs: int = Field(default=20, ge=1)
    eval_batch_size: int = Field(default=PARTICIPATION_RATIO_BATCH_SIZE, ge=2)
    probe_epochs: int = Field(default=20, ge=1)
    probe_batch_size: int = Field(default=512, ge=1)
    probe_learning_rate: float = Field(default=1e-3, gt=0)
    conv_bias: bool = True

    @model_validator(mode="after")
    def validate_settings(self) -> AblationConfig:
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Conditions must be unique")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Seeds must be unique")
        if not all(0 <= seed <= MAX_NUMPY_SEED for seed in self.seeds):
            raise ValueError(f"Seeds must be between 0 and {MAX_NUMPY_SEED}")
        if not all(0 <= beta < 1 for beta in self.adam_betas):
            raise ValueError("Adam beta values must be in [0, 1)")
        self.training_settings()
        return self

    def task(self, task_index: int) -> tuple[AblationCondition, int]:
        task_count = len(self.conditions) * len(self.seeds)
        if not 0 <= task_index < task_count:
            raise ValueError(f"--task-index must be between 0 and {task_count - 1}")
        condition_index, seed_index = divmod(task_index, len(self.seeds))
        return self.conditions[condition_index], self.seeds[seed_index]

    def training_settings(self) -> TrainingSettings:
        return TrainingSettings(
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            warmup_epochs=self.warmup_epochs,
            warmup_start_learning_rate=self.warmup_start_learning_rate,
            final_learning_rate=self.final_learning_rate,
            weight_decay=self.weight_decay,
            adam_betas=self.adam_betas,
            variance_epsilon=self.variance_epsilon,
        )

    def probe_settings(self) -> ProbeSettings:
        return ProbeSettings(self.probe_epochs, self.probe_batch_size, self.probe_learning_rate)

    def for_smoke(self) -> AblationConfig:
        return self.model_copy(
            update={
                "device": "cpu",
                "num_workers": 0,
                "epochs": 1,
                "batch_size": SMOKE_BATCH_SIZE,
                "warmup_epochs": 0,
                "eval_every_epochs": 1,
                "eval_batch_size": SMOKE_BATCH_SIZE,
                "probe_epochs": 1,
                "probe_batch_size": SMOKE_BATCH_SIZE,
            }
        )


def load_config(path: Path) -> AblationConfig:
    with path.open(encoding="utf-8") as file:
        return AblationConfig.model_validate(yaml.safe_load(file))


def record_ablation_run(
    run_dir: Path, config_path: Path, config: BaseModel, source_config: Path, *, smoke: bool
) -> None:
    """Record the exact frozen config even for runs outside the project tree."""
    write_env_info(run_dir)
    files, project_root = experiment_inputs(source_config)
    if config_path.resolve().is_relative_to(project_root.resolve()):
        files.append(config_path)
    write_input_manifest(run_dir, files, project_root)
    resolved = config.model_dump(mode="json")
    resolved["frozen_config_sha256"] = sha256_file(config_path)
    resolved["smoke"] = smoke
    path = run_dir / RESOLVED_CONFIG_FILE_NAME
    path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class AblationLoaders:
    pairs: Iterable[PairBatch] | None
    train: Iterable[EvalBatch]
    val: Iterable[EvalBatch]
    test: Callable[[], Iterable[EvalBatch]]


def make_loader(
    dataset: Dataset[LoaderItem],
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool = False,
    pin_memory: bool = False,
) -> DataLoader[LoaderItem]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
        worker_init_fn=seed_data_loader_worker,
        generator=loader_generator(seed),
        persistent_workers=shuffle and num_workers > 0,
    )


class _SplitOnlySTL10(STL10):
    def _check_integrity(self) -> bool:
        # Torchvision checks all binary files by default, including the unopened test split.
        files = {
            "train": self.train_list[:2],
            "unlabeled": self.train_list[2:],
            "test": self.test_list,
        }
        folder = Path(self.root) / self.base_folder
        return all(check_integrity(str(folder / name), md5) for name, md5 in files[self.split])


def load_source(root: Path, source_split: str, expected_size: int) -> STL10:
    if not (root / STL10.base_folder).is_dir():
        raise FileNotFoundError(
            f"STL-10 is not in {root}. Download it with "
            f"uv run python -m neuroscience_project.lpl.stl10 --data-root {root}"
        )
    source = _SplitOnlySTL10(root, split=source_split, download=False)
    if len(source.data) != expected_size:
        raise SplitMismatchError(f"Expected {expected_size} images in STL-10 {source_split}")
    return source


def _training_pairs(
    config: AblationConfig,
    condition: Condition,
    seed: int,
    source: STL10,
    indices: np.ndarray,
) -> Iterable[PairBatch] | None:
    if not condition.trains_network:
        return None
    if not condition.uses_labels:
        source = load_source(config.data_root, "unlabeled", UNLABELED_SIZE)
        indices = np.arange(UNLABELED_SIZE)
    if source.labels is None:
        raise ValueError(f"Expected a label array for STL-10 {source.split}")
    pair_transform = TwoViewTransform(view_transform(STL10_FORMAT))
    pairs = Stl10Images(source.data, source.labels, indices, pair_transform)
    return make_loader(
        pairs,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=seed,
        shuffle=True,
        pin_memory=torch.device(config.device).type == "cuda",
    )


def stl10_loaders(
    config: AblationConfig, condition: AblationCondition, seed: int
) -> AblationLoaders:
    """Keep torchvision's source arrays shared by the fit, validation and supervised views."""
    split = load_stl10_split()
    train_indices = split.val[:STL10_ABLATION_TRAIN_SIZE]
    val_indices = split.val[STL10_ABLATION_TRAIN_SIZE:]
    labelled = load_source(config.data_root, "train", LABELLED_TRAIN_SIZE)
    if labelled.labels is None:
        raise ValueError("STL-10 train split requires labels")
    transform = eval_transform(STL10_FORMAT)
    train = Stl10Images(labelled.data, labelled.labels, train_indices, transform)
    val = Stl10Images(labelled.data, labelled.labels, val_indices, transform)
    pin_memory = torch.device(config.device).type == "cuda"
    pair_loader = _training_pairs(
        config, condition.network_condition, seed, labelled, train_indices
    )

    def evaluation_loader(dataset: Stl10Images[Tensor]) -> DataLoader[tuple[Tensor, int]]:
        return make_loader(
            dataset,
            batch_size=config.eval_batch_size,
            num_workers=config.num_workers,
            seed=seed,
            pin_memory=pin_memory,
        )

    def load_test() -> Iterable[EvalBatch]:
        source = load_source(config.data_root, SplitName.TEST, STL10_TEST_SIZE)
        if source.labels is None:
            raise ValueError("STL-10 test split requires labels")
        dataset = Stl10Images(source.data, source.labels, np.arange(STL10_TEST_SIZE), transform)
        return evaluation_loader(dataset)

    return AblationLoaders(pair_loader, evaluation_loader(train), evaluation_loader(val), load_test)


def synthetic_loaders(
    config: AblationConfig,
    condition: AblationCondition,
    seed: int,
) -> AblationLoaders:
    """Tiny synthetic batches with separate draws for training, validation and test."""
    generator = loader_generator(seed)
    labels = torch.arange(config.batch_size) % NUM_CLASSES
    shape = (config.batch_size, 3, 32, 32)
    train = torch.randn(shape, generator=generator)
    val = torch.randn(shape, generator=generator)
    pairs = None
    if condition.network_condition.trains_network:
        source = (
            train
            if condition.network_condition.uses_labels
            else torch.randn(shape, generator=generator)
        )
        perturbed = source + 0.1 * torch.randn(shape, generator=generator)
        pair_labels = (
            labels if condition.network_condition.uses_labels else torch.full_like(labels, -1)
        )
        pairs = [((source, perturbed), pair_labels)]

    def load_test() -> Iterable[EvalBatch]:
        return [(torch.randn(shape, generator=generator), labels)]

    return AblationLoaders(pairs, [(train, labels)], [(val, labels)], load_test)
