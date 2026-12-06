"""The swap experiment's canvas, its image pairs and the transitions of one exposure (Fig. 4a).

A canvas is `slots` images stacked vertically (416 × 32 for 13 CIFAR-10 slots, 1248 × 96 for
STL-10), zero everywhere except the slot holding the image. Zero in normalised units is the
dataset-mean grey, so with a bias-free network the empty slots give exactly zero activity.
The slot height is the height of the images given, so nothing here knows the image size.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from torch import Tensor

from neuroscience_project.lpl.data import LabelledImages, SplitName, eval_transform
from neuroscience_project.lpl.image_data import image_format, split_images
from neuroscience_project.lpl.swap_config import (
    CanvasSettings,
    CurveName,
    SwapConfig,
    SwapStageSettings,
)


class Position(StrEnum):
    X1 = "x1"
    CENTRE = "xc"
    X2 = "x2"


def slot_of(position: Position, canvas: CanvasSettings) -> int:
    by_position = {
        Position.X1: canvas.x1_slot,
        Position.CENTRE: canvas.centre_slot,
        Position.X2: canvas.x2_slot,
    }
    return by_position[position]


def place_on_canvas(images: Tensor, slots: Tensor, canvas: CanvasSettings) -> Tensor:
    """Each image (B × C × H × W) in its own slot of an otherwise empty canvas."""
    batch_size, channels, height, width = images.shape
    if slots.shape != (batch_size,):
        raise ValueError(f"need one slot per image, got {tuple(slots.shape)} for {batch_size}")
    canvases = images.new_zeros(batch_size, channels, canvas.slots * height, width)
    rows = torch.arange(height, device=images.device)
    row_indices = slots.to(images.device)[:, None] * height + rows[None, :]
    batch_indices = torch.arange(batch_size, device=images.device)[:, None]
    canvases[batch_indices, :, row_indices, :] = images.permute(0, 2, 1, 3)
    return canvases


def place_at(images: Tensor, position: Position, canvas: CanvasSettings) -> Tensor:
    """Every image at the same position."""
    slot = slot_of(position, canvas)
    slots = torch.full((images.shape[0],), slot, dtype=torch.long)
    return place_on_canvas(images, slots, canvas)


@dataclass(frozen=True)
class ImagePairs:
    """Pairs of images from different classes; image `a` and `b` of pair k, and its positions.

    `swap_positions[k]` is the pair's swap position (for control pairs: the position they are
    measured at); the other peripheral position is its non-swap position.
    """

    first: Tensor
    second: Tensor
    swap_positions: list[Position]

    def __len__(self) -> int:
        return self.first.shape[0]

    def nonswap_positions(self) -> list[Position]:
        return [Position.X2 if p is Position.X1 else Position.X1 for p in self.swap_positions]


@dataclass(frozen=True)
class Curve:
    """One panel of Fig. 4b: some pairs, each measured at one position."""

    name: CurveName
    pairs: ImagePairs
    positions: list[Position]


@dataclass(frozen=True)
class PairSets:
    swap: ImagePairs
    control: ImagePairs

    def curves(self) -> list[Curve]:
        return [
            Curve(CurveName.SWAP, self.swap, self.swap.swap_positions),
            Curve(CurveName.NONSWAP, self.swap, self.swap.nonswap_positions()),
            Curve(CurveName.CONTROL, self.control, self.control.swap_positions),
        ]


def different_class_pairs(labels: np.ndarray, count: int, seed: int) -> list[tuple[int, int]]:
    """`count` disjoint index pairs, each from two classes, drawn in a seeded random order."""
    order = np.random.default_rng(seed).permutation(len(labels)).tolist()
    pairs: list[tuple[int, int]] = []
    while len(pairs) < count and order:
        first = order.pop(0)
        partner = next((index for index in order if labels[index] != labels[first]), None)
        if partner is None:
            break
        order.remove(partner)
        pairs.append((first, partner))
    if len(pairs) < count:
        raise ValueError(f"cannot form {count} pairs of different classes")
    return pairs


def alternating_positions(count: int) -> list[Position]:
    """X1 for the first half of the pairs, X2 for the second (Methods)."""
    half = count // 2
    return [Position.X1] * half + [Position.X2] * (count - half)


def slots_at(positions: list[Position], canvas: CanvasSettings) -> Tensor:
    return torch.tensor([slot_of(position, canvas) for position in positions])


def exposure_transitions(pairs: ImagePairs, canvas: CanvasSettings) -> tuple[Tensor, Tensor]:
    """One exposure: every swap pair's four saccades, as (canvases before, canvases after).

    At the swap position the identity changes during the saccade (a → b, b → a); at the
    non-swap position it does not (a → a, b → b). Every saccade ends at the centre.
    """
    swap_slots = slots_at(pairs.swap_positions, canvas)
    nonswap_slots = slots_at(pairs.nonswap_positions(), canvas)
    first_at_centre = place_at(pairs.first, Position.CENTRE, canvas)
    second_at_centre = place_at(pairs.second, Position.CENTRE, canvas)
    before = [
        place_on_canvas(pairs.first, swap_slots, canvas),
        place_on_canvas(pairs.second, swap_slots, canvas),
        place_on_canvas(pairs.first, nonswap_slots, canvas),
        place_on_canvas(pairs.second, nonswap_slots, canvas),
    ]
    after = [second_at_centre, first_at_centre, first_at_centre, second_at_centre]
    return torch.cat(before), torch.cat(after)


def validation_images(config: SwapConfig) -> LabelledImages[Tensor]:
    """The validation images (10k CIFAR-10, 5k STL-10) under the deterministic eval transform."""
    dataset = config.data.dataset
    transform = eval_transform(image_format(dataset))
    return split_images(dataset, SplitName.VAL, transform, config.data.root)


def first_images(images: LabelledImages[Tensor], count: int, device: torch.device) -> Tensor:
    return torch.stack([images[index][0] for index in range(count)]).to(device)


def load_pairs(
    images: LabelledImages[Tensor], settings: SwapStageSettings, seed: int, device: torch.device
) -> PairSets:
    """Swap and control pairs from the validation images, drawn with the seed."""
    count = settings.swap_pairs + settings.control_pairs
    labels = np.asarray(images.labels)
    index_pairs = different_class_pairs(labels, count, seed + settings.pair_seed_offset)
    first = torch.stack([images[a][0] for a, _ in index_pairs]).to(device)
    second = torch.stack([images[b][0] for _, b in index_pairs]).to(device)
    swap = slice(0, settings.swap_pairs)
    control = slice(settings.swap_pairs, count)
    swap_positions = alternating_positions(settings.swap_pairs)
    control_positions = alternating_positions(settings.control_pairs)
    return PairSets(
        swap=ImagePairs(first[swap], second[swap], swap_positions),
        control=ImagePairs(first[control], second[control], control_positions),
    )
