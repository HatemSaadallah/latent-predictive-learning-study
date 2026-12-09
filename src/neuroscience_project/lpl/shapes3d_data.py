"""Memory-bounded access to 3D Shapes and its procedurally generated videos.

The generator implements the walks described in ED Fig. 5. The seed fixes a
single video bank shared by all conditions. Experiment seeds control which
training blocks are drawn from that bank.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

FACTOR_NAMES = ("floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation")
FACTOR_CARDINALITIES = (10, 10, 10, 8, 4, 15)
SHAPE_FACTOR = FACTOR_NAMES.index("shape")
HUE_FACTORS = range(3)
CLIP_FRAMES = 17
DEFAULT_BATCH_SIZE = 1024
TRAIN_STEPS_PER_EPOCH = 999
VALIDATION_BLOCKS = 20
TEST_BLOCKS = 10
DEFAULT_TOTAL_BLOCKS = 1000
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64
IMAGE_CHANNELS = 3

IntArray = NDArray[np.int64]
ImageArray = NDArray[np.uint8]


@dataclass(frozen=True)
class TrajectoryBlocks:
    train: IntArray
    val: IntArray
    test: IntArray


def _factor_grid(factors: np.ndarray) -> tuple[IntArray, tuple[int, ...], IntArray]:
    if factors.ndim != 2 or factors.shape[1] != len(FACTOR_NAMES) or not len(factors):
        raise ValueError(f"Expected nonempty labels with {len(FACTOR_NAMES)} factor columns")
    if not np.issubdtype(factors.dtype, np.number) or not np.isfinite(factors).all():
        raise ValueError("Factor labels must be finite numbers")
    levels: list[int] = []
    encoded = np.empty(factors.shape, dtype=np.int64)
    for column in range(factors.shape[1]):
        values, inverse = np.unique(factors[:, column], return_inverse=True)
        levels.append(len(values))
        encoded[:, column] = inverse
    cardinalities = tuple(levels)
    if np.prod(cardinalities) != len(factors):
        raise ValueError("Factor labels must contain a complete Cartesian grid")
    canonical = np.ravel_multi_index(tuple(encoded.T), cardinalities)
    rows = np.argsort(canonical)
    if not np.array_equal(canonical.take(rows), np.arange(len(factors))):
        raise ValueError("Each combination of factors must identify exactly one image")
    return encoded, cardinalities, rows


def _make_clips(
    cardinalities: tuple[int, ...], num_clips: int, rng: np.random.Generator
) -> IntArray:
    """Generate fixed-direction walks, with hue wraparound and reflected scale and view."""
    starts = rng.integers(0, cardinalities, size=(num_clips, len(cardinalities)))
    clips = np.repeat(starts[:, None, :], CLIP_FRAMES, axis=1)
    varying = [
        factor for factor, count in enumerate(cardinalities) if factor != SHAPE_FACTOR and count > 1
    ]
    if not varying:
        return clips
    active_factors = rng.choice(varying, size=num_clips)
    # A two-level hop is rarer than an adjacent transition.
    steps = rng.choice((0, 1, 2), size=(num_clips, CLIP_FRAMES - 1), p=(0.2, 0.7, 0.1))
    offsets = np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0)))
    directions = rng.choice((-1, 1), size=(num_clips, 1))
    for factor in varying:
        active = active_factors == factor
        count = cardinalities[factor]
        position = starts[active, factor, None] + directions[active] * offsets[active]
        if factor in HUE_FACTORS:
            clips[active, :, factor] = position % count
        else:
            bound = count - 1
            clips[active, :, factor] = bound - np.abs(position % (2 * bound) - bound)
    return clips


def generate_trajectories(
    cardinalities: tuple[int, ...], *, num_clips: int, seed: int
) -> tuple[IntArray, tuple[IntArray, ...]]:
    """Return clips in dataset factor coordinates plus their temporal hue ordering."""
    if len(cardinalities) != len(FACTOR_NAMES) or min(cardinalities) < 1 or num_clips < 1:
        raise ValueError("Expected positive clip and factor counts for all six factors")
    rng = np.random.default_rng(seed)
    permutations = tuple(
        rng.permutation(count) if factor in HUE_FACTORS else np.arange(count, dtype=np.int64)
        for factor, count in enumerate(cardinalities)
    )
    clips = _make_clips(cardinalities, num_clips, rng)
    for factor in HUE_FACTORS:
        clips[..., factor] = permutations[factor][clips[..., factor]]
    return clips, permutations


def split_trajectories(
    rows: IntArray, batch_size: int, val_blocks: int, test_blocks: int
) -> TrajectoryBlocks:
    """Split contiguous batches as the authors' datamodule, including its omitted blocks."""
    if batch_size < 2 or min(val_blocks, test_blocks) < 2:
        raise ValueError("Need at least two pairs per batch and two blocks per held-out split")
    width = batch_size + 1
    block_count = rows.size // width
    train_end = block_count - val_blocks - test_blocks
    if train_end < 2:
        raise ValueError("Need at least two training trajectory blocks")
    blocks = rows.reshape(-1)[: block_count * width].reshape(-1, width)
    val_end = train_end + val_blocks
    return TrajectoryBlocks(
        train=blocks[: train_end - 1],
        val=blocks[train_end : val_end - 1],
        test=blocks[val_end:-1],
    )


def _training_pixel_moments(images: ImageArray, training_rows: IntArray) -> tuple[Tensor, Tensor]:
    # Histograms accumulate exact moments without converting the whole image bank to floats.
    histograms = np.zeros((IMAGE_CHANNELS, 256), dtype=np.int64)
    rows = np.unique(training_rows)
    for start in range(0, len(rows), 256):
        pixels = images[rows[start : start + 256]]
        for channel in range(IMAGE_CHANNELS):
            values = pixels[..., channel].ravel()
            histograms[channel] += np.bincount(values, minlength=256)
    probabilities = histograms / histograms.sum(axis=1, keepdims=True)
    levels = np.arange(256, dtype=np.float64) / 255
    mean = probabilities @ levels
    variance = probabilities @ levels**2 - mean**2
    std = np.sqrt(np.maximum(variance, 0))
    std[std < 1e-8] = 1
    return torch.as_tensor(mean, dtype=torch.float32), torch.as_tensor(std, dtype=torch.float32)


@dataclass(frozen=True)
class Shapes3DData:
    images: ImageArray
    factors: IntArray
    factor_values: tuple[int, ...]
    permutations: tuple[IntArray, ...]
    train_blocks: IntArray
    val_blocks: IntArray
    test_blocks: IntArray
    mean: Tensor
    std: Tensor
    _canonical_rows: IntArray

    @classmethod
    def from_hdf5(
        cls, path: Path, *, batch_size: int = DEFAULT_BATCH_SIZE, trajectory_seed: int = 0
    ) -> Shapes3DData:
        if not path.is_file():
            raise FileNotFoundError(f"3D Shapes HDF5 dataset not found at {path}")
        h5py = import_module("h5py")
        with h5py.File(path, "r") as dataset:
            images = dataset["images"]
            expected = (480_000, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
            if images.shape != expected or images.dtype != np.uint8:
                raise ValueError(f"Expected uint8 images of shape {expected}")
            labels = np.asarray(dataset["labels"])
            if labels.shape != (expected[0], len(FACTOR_NAMES)):
                raise ValueError("Expected 480,000 rows of six factor labels")
            return cls.from_arrays(
                images[:],
                labels,
                batch_size=batch_size,
                trajectory_seed=trajectory_seed,
                expected_cardinalities=FACTOR_CARDINALITIES,
            )

    @classmethod
    def from_arrays(
        cls,
        images: ImageArray,
        factors: np.ndarray,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        trajectory_seed: int = 0,
        val_blocks: int = VALIDATION_BLOCKS,
        test_blocks: int = TEST_BLOCKS,
        total_blocks: int = DEFAULT_TOTAL_BLOCKS,
        expected_cardinalities: tuple[int, ...] | None = None,
    ) -> Shapes3DData:
        if images.ndim != 4 or images.shape[-1] != IMAGE_CHANNELS or images.dtype != np.uint8:
            raise ValueError("Expected uint8 images in NHWC order with three channels")
        if not images.size or len(images) != len(factors):
            raise ValueError("Expected one factor row per nonempty image")
        if batch_size < 2 or min(val_blocks, test_blocks) < 2:
            raise ValueError("Need at least two pairs per batch and two blocks per held-out split")
        if total_blocks < val_blocks + test_blocks + 2:
            raise ValueError("Insufficient trajectory frames or blocks for the requested split")
        encoded, cardinalities, rows = _factor_grid(factors)
        if expected_cardinalities is not None and cardinalities != expected_cardinalities:
            raise ValueError(f"Expected factor cardinalities {expected_cardinalities}")
        total_frames = total_blocks * (batch_size + 1)
        num_clips = (total_frames + CLIP_FRAMES - 1) // CLIP_FRAMES
        clips, permutations = generate_trajectories(
            cardinalities, num_clips=num_clips, seed=trajectory_seed
        )
        flattened = clips.reshape(-1, len(FACTOR_NAMES))[:total_frames]
        canonical = np.ravel_multi_index(tuple(flattened.T), cardinalities)
        blocks = split_trajectories(rows[canonical], batch_size, val_blocks, test_blocks)
        mean, std = _training_pixel_moments(images, blocks.train)
        return cls(
            images=images,
            factors=encoded,
            factor_values=cardinalities,
            permutations=permutations,
            train_blocks=blocks.train,
            val_blocks=blocks.val,
            test_blocks=blocks.test,
            mean=mean,
            std=std,
            _canonical_rows=rows,
        )

    def rows_for_factors(self, factors: IntArray) -> IntArray:
        canonical = np.ravel_multi_index(tuple(factors.T), self.factor_values)
        return self._canonical_rows[canonical]

    def frames(self, indices: IntArray) -> Tensor:
        images = torch.from_numpy(self.images[indices]).permute(0, 3, 1, 2)
        scaled = images.to(torch.float32).div_(255)
        return scaled.sub_(self.mean[:, None, None]).div_(self.std[:, None, None])

    def train_epoch(self, seed: int, steps: int = TRAIN_STEPS_PER_EPOCH) -> Iterator[Tensor]:
        rng = np.random.default_rng(seed)
        selected = rng.integers(len(self.train_blocks), size=steps)
        for block in selected:
            yield self.frames(self.train_blocks[block])
