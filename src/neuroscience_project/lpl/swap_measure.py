"""Object selectivity P − N of the dense units during swap exposure (Methods; Fig. 4b–c).

For unit i and pair k, P and N are fixed before any exposure as the pair's image with the larger
and smaller response *at the measured position*, so every initial selectivity is positive.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

from neuroscience_project.lpl.swap_canvas import ImagePairs, Position, place_at
from neuroscience_project.lpl.swap_config import CanvasSettings
from neuroscience_project.lpl.swap_train import SwapNetwork, responses

MEASURE_BATCH_SIZE = 256


@dataclass(frozen=True)
class PairResponses:
    """Responses (units) to image a and b of every pair, at each position: pairs × units."""

    first: dict[Position, Tensor]
    second: dict[Position, Tensor]


def pair_responses(
    network: SwapNetwork, pairs: ImagePairs, canvas: CanvasSettings
) -> PairResponses:
    first = {}
    second = {}
    for position in Position:
        first_canvases = place_at(pairs.first, position, canvas)
        second_canvases = place_at(pairs.second, position, canvas)
        first[position] = responses(network, first_canvases, MEASURE_BATCH_SIZE)
        second[position] = responses(network, second_canvases, MEASURE_BATCH_SIZE)
    return PairResponses(first, second)


def at_positions(by_position: dict[Position, Tensor], positions: list[Position]) -> Tensor:
    """Row k from the map of position `positions[k]` (pairs × units)."""
    rows = [by_position[position][index] for index, position in enumerate(positions)]
    return torch.stack(rows)


@dataclass(frozen=True)
class Preference:
    """Which image of each pair each unit prefers at a set of positions (pairs × units)."""

    first_is_preferred: Tensor

    @staticmethod
    def initial(current: PairResponses, positions: list[Position]) -> "Preference":
        first = at_positions(current.first, positions)
        second = at_positions(current.second, positions)
        return Preference(first >= second)

    def preferred_and_not(
        self, current: PairResponses, positions: list[Position]
    ) -> tuple[Tensor, Tensor]:
        """The mean response to P and to N over pairs and units."""
        first = at_positions(current.first, positions)
        second = at_positions(current.second, positions)
        preferred = torch.where(self.first_is_preferred, first, second)
        not_preferred = torch.where(self.first_is_preferred, second, first)
        return preferred.mean(), not_preferred.mean()


@torch.no_grad()
def position_invariance(
    network: SwapNetwork, images: Tensor, canvas: CanvasSettings
) -> dict[str, float]:
    """W5: cosine similarity and norm ratio of the outputs at X1 and X2 against the centre."""
    centre = responses(network, place_at(images, Position.CENTRE, canvas), MEASURE_BATCH_SIZE)
    metrics = {}
    for position in (Position.X1, Position.X2):
        peripheral = responses(network, place_at(images, position, canvas), MEASURE_BATCH_SIZE)
        cosine = functional.cosine_similarity(peripheral, centre, dim=1).mean()
        norm_ratio = peripheral.norm(dim=1).mean() / centre.norm(dim=1).mean()
        metrics[f"invariance/cosine_{position}"] = cosine.item()
        metrics[f"invariance/norm_ratio_{position}"] = norm_ratio.item()
    return metrics
