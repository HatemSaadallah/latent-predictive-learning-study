"""The swap experiment's canvas, its image pairs and the transitions of one exposure (Fig. 4a).

A canvas is `slots` CIFAR images stacked vertically (416 × 32 for 13 slots), zero everywhere
except the slot holding the image. Zero in normalised units is the dataset-mean grey, so with a
bias-free network the empty slots give exactly zero activity.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import torch
from torch import Tensor

from neuroscience_project.lpl.swap_config import CanvasSettings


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


def different_class_pairs(labels: np.ndarray, count: int, seed: int) -> list[tuple[int, int]]:
    """`count` disjoint index pairs, each from two classes, drawn in a seeded random order."""
    order = np.random.default_rng(seed).permutation(len(labels)).tolist()
    pairs: list[tuple[int, int]] = []
    while len(pairs) < count:
        if not order:
            raise ValueError(f"cannot form {count} pairs of different classes")
        first = order.pop(0)
        partner = next((index for index in order if labels[index] != labels[first]), None)
        if partner is None:
            raise ValueError(f"cannot form {count} pairs of different classes")
        order.remove(partner)
        pairs.append((first, partner))
    return pairs


def alternating_positions(count: int) -> list[Position]:
    """X1 for the first half of the pairs, X2 for the second (Methods)."""
    half = count // 2
    return [Position.X1] * half + [Position.X2] * (count - half)


def exposure_transitions(pairs: ImagePairs, canvas: CanvasSettings) -> tuple[Tensor, Tensor]:
    """One exposure: every swap pair's four saccades, as (canvases before, canvases after).

    At the swap position the identity changes during the saccade (a → b, b → a); at the
    non-swap position it does not (a → a, b → b). Every saccade ends at the centre.
    """
    before = []
    after = []
    for index, (swap, nonswap) in enumerate(
        zip(pairs.swap_positions, pairs.nonswap_positions(), strict=True)
    ):
        first = pairs.first[index : index + 1]
        second = pairs.second[index : index + 1]
        before += [place_at(first, swap, canvas), place_at(second, swap, canvas)]
        after += [
            place_at(second, Position.CENTRE, canvas),
            place_at(first, Position.CENTRE, canvas),
        ]
        before += [place_at(first, nonswap, canvas), place_at(second, nonswap, canvas)]
        after += [
            place_at(first, Position.CENTRE, canvas),
            place_at(second, Position.CENTRE, canvas),
        ]
    return torch.cat(before), torch.cat(after)
