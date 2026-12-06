"""CIFAR-10 splits and the two-view augmentation pipeline of Halvagal & Zenke (2023).

The paper stands in for temporal transitions with two independent SimCLR augmentations of
the same image. Everything here follows the official code (`lpl_main.py`,
`datasets/simclr_transforms.py`) and pl_bolts 0.5.0, which it builds on:

- split: pl_bolts' `random_split` of the 50 000 training images with seed 42 into 40 000
  pretraining and 10 000 validation images (the researcher's choice, see the decision log);
- views: RandomResizedCrop(32), flip, colour jitter (p 0.8), grayscale (p 0.2), Gaussian blur
  (p 0.5, kernel 3, sigma ~ U(0.1, 2)), then the pl_bolts CIFAR-10 normalisation;
- evaluation: Resize(35), CenterCrop(32), normalisation.

The official test set is only ever loaded through `SplitName.TEST`, for the final evaluation.
"""

import argparse
import hashlib
import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

DEFAULT_DATA_ROOT = Path("data/cifar10")
IMAGE_SIZE = 32
TRAIN_SET_SIZE = 50_000
TEST_SET_SIZE = 10_000
PRETRAIN_SIZE = 40_000
VAL_SIZE = TRAIN_SET_SIZE - PRETRAIN_SIZE
VAL_FIT_SIZE = 8_000
VAL_EVAL_SIZE = VAL_SIZE - VAL_FIT_SIZE
# pl_bolts' VisionDataModule default seed, which the paper's runs used.
SPLIT_SEED = 42
MONITOR_SPLIT_SEED = 42

# pl_bolts 0.5.0 `cifar10_normalization`.
CIFAR10_MEAN = (125.3 / 255.0, 123.0 / 255.0, 113.9 / 255.0)
CIFAR10_STD = (63.0 / 255.0, 62.1 / 255.0, 66.7 / 255.0)

# SimCLR settings from `simclr_transforms.py` with jitter_strength = 1.
JITTER_STRENGTH = 0.8
JITTER_HUE = 0.2
JITTER_PROBABILITY = 0.8
GRAYSCALE_PROBABILITY = 0.2
FLIP_PROBABILITY = 0.5
BLUR_PROBABILITY = 0.5
BLUR_SIGMA_RANGE = (0.1, 2.0)
# 10% of the image height, forced odd: int(3.2) = 3.
BLUR_KERNEL_SIZE = 3
EVAL_RESIZE = int(IMAGE_SIZE + 0.1 * IMAGE_SIZE)

# sha256 of each split's int64 index array, fixed when the split was first built. A change in
# torch's random stream would move images between splits; this makes it fail loudly instead.
FROZEN_SPLIT_SHA256 = {
    "pretrain": "42d267ac1bab4a2cb6b1657f1c85503a0a1850d7504ae9531105d991e5cae7d9",
    "val": "3c9200f47d6266c8dac9045e41b44f26bbd7138b7009bf8d90a0b5757e5533bd",
    "val_fit": "37b59de6ad23efcee25f7bde209a4a482731f903ed6a1569731a1e6732d80586",
    "val_eval": "c59a0f720d9d082dee122ac984695a89c4f17e0850d5c067a84c6a91dd4711b0",
}

TransformedImage = TypeVar("TransformedImage")


@dataclass(frozen=True)
class ImageFormat:
    """A dataset's image side and normalisation; the SimCLR sizes follow from the side."""

    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @property
    def blur_kernel_size(self) -> int:
        """10% of the side, made odd as in `simclr_transforms.py`: 3 at 32 px, 9 at 96 px."""
        kernel_size = int(0.1 * self.size)
        if kernel_size % 2 == 0:
            kernel_size += 1
        return kernel_size

    @property
    def eval_resize(self) -> int:
        return int(self.size + 0.1 * self.size)


CIFAR10_FORMAT = ImageFormat(IMAGE_SIZE, CIFAR10_MEAN, CIFAR10_STD)


class SplitName(StrEnum):
    """The data splits. PRETRAIN to VAL_EVAL index the official train set; TEST is the test set."""

    PRETRAIN = "pretrain"
    VAL = "val"
    VAL_FIT = "val_fit"
    VAL_EVAL = "val_eval"
    TEST = "test"


class SplitMismatchError(RuntimeError):
    """The rebuilt split does not match the frozen one."""


@dataclass(frozen=True)
class Cifar10Split:
    """Indices into the official 50 000-image CIFAR-10 training set."""

    pretrain: np.ndarray
    val: np.ndarray
    val_fit: np.ndarray
    val_eval: np.ndarray

    def indices(self, name: SplitName) -> np.ndarray:
        by_name = {
            SplitName.PRETRAIN: self.pretrain,
            SplitName.VAL: self.val,
            SplitName.VAL_FIT: self.val_fit,
            SplitName.VAL_EVAL: self.val_eval,
        }
        if name not in by_name:
            raise ValueError(f"{name} is not a split of the training set")
        return by_name[name]

    def sha256(self) -> dict[str, str]:
        return {
            name.value: index_sha256(self.indices(name))
            for name in SplitName
            if name is not SplitName.TEST
        }


def index_sha256(indices: np.ndarray) -> str:
    little_endian = indices.astype("<i8")
    return hashlib.sha256(little_endian.tobytes()).hexdigest()


def seeded_permutation(size: int, seed: int) -> np.ndarray:
    """The permutation `torch.utils.data.random_split` draws with this seed."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(size, generator=generator).numpy().astype(np.int64)


def build_split() -> Cifar10Split:
    """Rebuild the split from its seeds, without checking it against the frozen hashes."""
    permutation = seeded_permutation(TRAIN_SET_SIZE, SPLIT_SEED)
    val = permutation[PRETRAIN_SIZE:]
    monitor_permutation = seeded_permutation(VAL_SIZE, MONITOR_SPLIT_SEED)
    return Cifar10Split(
        pretrain=permutation[:PRETRAIN_SIZE],
        val=val,
        val_fit=val[monitor_permutation[:VAL_FIT_SIZE]],
        val_eval=val[monitor_permutation[VAL_FIT_SIZE:]],
    )


def load_split() -> Cifar10Split:
    """The fixed split every run uses. Raises if it differs from the frozen one."""
    split = build_split()
    rebuilt = split.sha256()
    if rebuilt != FROZEN_SPLIT_SHA256:
        raise SplitMismatchError(f"split hashes {rebuilt} != frozen {FROZEN_SPLIT_SHA256}")
    return split


def normalization(image_format: ImageFormat = CIFAR10_FORMAT) -> transforms.Normalize:
    return transforms.Normalize(mean=image_format.mean, std=image_format.std)


class TensorTransform:
    """A torchvision pipeline that takes a PIL image and is checked to return a tensor."""

    def __init__(self, steps: list[Callable[..., object]]) -> None:
        self.pipeline = transforms.Compose(steps)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        transformed = self.pipeline(image)
        if not isinstance(transformed, torch.Tensor):
            raise TypeError(f"transform returned {type(transformed)}, not a tensor")
        return transformed


def view_transform(image_format: ImageFormat = CIFAR10_FORMAT) -> TensorTransform:
    """One random SimCLR view of a PIL image, as a normalised tensor (3x32x32 for CIFAR-10)."""
    color_jitter = transforms.ColorJitter(
        brightness=JITTER_STRENGTH,
        contrast=JITTER_STRENGTH,
        saturation=JITTER_STRENGTH,
        hue=JITTER_HUE,
    )
    # torchvision's blur replaces the code's cv2 blur: same kernel and sigma law (D-E3).
    kernel_size = image_format.blur_kernel_size
    blur = transforms.GaussianBlur(kernel_size=kernel_size, sigma=BLUR_SIGMA_RANGE)
    return TensorTransform(
        [
            transforms.RandomResizedCrop(size=image_format.size),
            transforms.RandomHorizontalFlip(p=FLIP_PROBABILITY),
            transforms.RandomApply([color_jitter], p=JITTER_PROBABILITY),
            transforms.RandomGrayscale(p=GRAYSCALE_PROBABILITY),
            transforms.RandomApply([blur], p=BLUR_PROBABILITY),
            transforms.ToTensor(),
            normalization(image_format),
        ]
    )


def eval_transform(image_format: ImageFormat = CIFAR10_FORMAT) -> TensorTransform:
    """The deterministic transform for probes and activity metrics."""
    return TensorTransform(
        [
            transforms.Resize(image_format.eval_resize),
            transforms.CenterCrop(image_format.size),
            transforms.ToTensor(),
            normalization(image_format),
        ]
    )


class TwoViewTransform:
    """Two independent draws of a view transform: the paper's 'consecutive' inputs."""

    def __init__(self, view: Callable[[Image.Image], torch.Tensor]) -> None:
        self.view = view

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        first_view = self.view(image)
        second_view = self.view(image)
        return first_view, second_view


def download_cifar10(root: Path = DEFAULT_DATA_ROOT) -> None:
    """Fetch the official archive (MD5-checked by torchvision); a no-op if already present."""
    CIFAR10(str(root), train=True, download=True)
    CIFAR10(str(root), train=False, download=True)


class LabelledImages(Dataset[tuple[TransformedImage, int]]):
    """Images of one split as (transformed image, label), with every label known up front."""

    labels: list[int]

    def __len__(self) -> int:
        return len(self.labels)


class Cifar10Images(LabelledImages[TransformedImage]):
    """Some CIFAR-10 images as (transformed image, label), in the order of `indices`."""

    def __init__(
        self,
        source: CIFAR10,
        indices: np.ndarray,
        transform: Callable[[Image.Image], TransformedImage],
    ) -> None:
        self.images = source.data[indices]
        self.labels = [source.targets[index] for index in indices.tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, position: int) -> tuple[TransformedImage, int]:
        image = Image.fromarray(self.images[position])
        return self.transform(image), self.labels[position]


def cifar10_dataset(
    name: SplitName,
    transform: Callable[[Image.Image], TransformedImage],
    root: Path = DEFAULT_DATA_ROOT,
) -> Cifar10Images[TransformedImage]:
    """One split. Needs `download_cifar10` first; torchvision checks the files' MD5."""
    if name is SplitName.TEST:
        test_set = CIFAR10(str(root), train=False)
        return Cifar10Images(test_set, np.arange(TEST_SET_SIZE), transform)
    train_set = CIFAR10(str(root), train=True)
    split_indices = load_split().indices(name)
    return Cifar10Images(train_set, split_indices, transform)


def pretrain_pairs(
    root: Path = DEFAULT_DATA_ROOT,
) -> Cifar10Images[tuple[torch.Tensor, torch.Tensor]]:
    """The 40 000 pretraining images, each returned as ((view 1, view 2), label)."""
    two_views = TwoViewTransform(view_transform())
    return cifar10_dataset(SplitName.PRETRAIN, two_views, root)


def seed_data_loader_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn`: seed Python and NumPy from the worker's torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loader_generator(seed: int) -> torch.Generator:
    """The DataLoader `generator`: fixes shuffling and every worker's augmentation stream."""
    return torch.Generator().manual_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CIFAR-10 (MD5-checked) into data/.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    download_cifar10(args.data_root)
    print(f"CIFAR-10 present and checked in {args.data_root}")


if __name__ == "__main__":
    main()
