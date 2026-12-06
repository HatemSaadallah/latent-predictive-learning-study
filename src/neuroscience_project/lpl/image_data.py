"""The image dataset a run is configured for: CIFAR-10 (`data`) or STL-10 (`stl10`).

Both give the same split names, the same SimCLR views and the same evaluation transform at
their own image size, so the training, monitoring and swap code only ever asks this module.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neuroscience_project.lpl.data import (
    CIFAR10_FORMAT,
    ImageFormat,
    LabelledImages,
    SplitName,
    TransformedImage,
    TwoViewTransform,
    cifar10_dataset,
    load_split,
    view_transform,
)
from neuroscience_project.lpl.stl10 import STL10_FORMAT, load_stl10_split, stl10_dataset


class DatasetName(StrEnum):
    CIFAR10 = "cifar10"
    STL10 = "stl10"

    @property
    def pretraining_has_labels(self) -> bool:
        """STL-10 pretrains on its unlabeled split, so nothing supervised can train on it."""
        return self is DatasetName.CIFAR10


def image_format(dataset: DatasetName) -> ImageFormat:
    by_dataset = {DatasetName.CIFAR10: CIFAR10_FORMAT, DatasetName.STL10: STL10_FORMAT}
    return by_dataset[dataset]


def split_images(
    dataset: DatasetName,
    name: SplitName,
    transform: Callable[[Image.Image], TransformedImage],
    root: Path,
) -> LabelledImages[TransformedImage]:
    """One split of the dataset under a transform; the data must already be on disk."""
    if dataset is DatasetName.STL10:
        return stl10_dataset(name, transform, root)
    return cifar10_dataset(name, transform, root)


def pretrain_pairs(
    dataset: DatasetName, root: Path
) -> LabelledImages[tuple[torch.Tensor, torch.Tensor]]:
    """The pretraining images, each returned as ((view 1, view 2), label)."""
    two_views = TwoViewTransform(view_transform(image_format(dataset)))
    return split_images(dataset, SplitName.PRETRAIN, two_views, root)


@dataclass(frozen=True)
class ValidationIndices:
    """The validation split and the probe's two parts of it, as indices into their source."""

    val: np.ndarray
    val_fit: np.ndarray
    val_eval: np.ndarray


def validation_indices(dataset: DatasetName) -> ValidationIndices:
    if dataset is DatasetName.STL10:
        stl10_split = load_stl10_split()
        return ValidationIndices(stl10_split.val, stl10_split.val_fit, stl10_split.val_eval)
    cifar10_split = load_split()
    return ValidationIndices(cifar10_split.val, cifar10_split.val_fit, cifar10_split.val_eval)
