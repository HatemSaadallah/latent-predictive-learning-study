"""Object selectivity P − N of the dense units during swap exposure (Methods; Fig. 4b–c).

For unit i and pair k, P and N are fixed before any exposure as the pair's image with the larger
and smaller response *at the measured position*, so every initial selectivity is positive.
Everything here takes a `respond` function from canvases to outputs, so the real run and the
positive control (cached conv maps) share one measurement path.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

from neuroscience_project.lpl.swap_canvas import Curve, ImagePairs, Position, place_at
from neuroscience_project.lpl.swap_config import CanvasSettings, CurveName
from neuroscience_project.lpl.swap_train import SwapNetwork, responses

MEASURE_BATCH_SIZE = 256
Respond = Callable[[Tensor], Tensor]


def network_respond(network: SwapNetwork) -> Respond:
    return lambda canvases: responses(network, canvases, MEASURE_BATCH_SIZE)


@dataclass(frozen=True)
class PairResponses:
    """Responses (units) to image a and b of every pair, at each position: pairs × units."""

    first: dict[Position, Tensor]
    second: dict[Position, Tensor]

    def mapped(self, respond: Respond) -> "PairResponses":
        """The same pairs passed through `respond` (e.g. a dense layer on cached maps)."""
        with torch.no_grad():
            first = {position: respond(value) for position, value in self.first.items()}
            second = {position: respond(value) for position, value in self.second.items()}
        return PairResponses(first, second)


def pair_responses(respond: Respond, pairs: ImagePairs, canvas: CanvasSettings) -> PairResponses:
    first = {p: respond(place_at(pairs.first, p, canvas)) for p in Position}
    second = {p: respond(place_at(pairs.second, p, canvas)) for p in Position}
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


def curve_metrics(
    curves: list[Curve],
    current: dict[CurveName, PairResponses],
    preferences: dict[CurveName, Preference],
) -> dict[str, float]:
    """`<curve>/p` and `<curve>/n`: the mean P and N responses of every curve."""
    metrics = {}
    for curve in curves:
        preference = preferences[curve.name]
        preferred, not_preferred = preference.preferred_and_not(
            current[curve.name], curve.positions
        )
        metrics[f"{curve.name}/p"] = preferred.item()
        metrics[f"{curve.name}/n"] = not_preferred.item()
    return metrics


def position_outputs(
    respond: Respond, images: Tensor, canvas: CanvasSettings
) -> dict[Position, Tensor]:
    with torch.no_grad():
        return {position: respond(place_at(images, position, canvas)) for position in Position}


def invariance_metrics(outputs: dict[Position, Tensor]) -> dict[str, float]:
    """W5: cosine similarity and norm ratio of the outputs at X1 and X2 against the centre."""
    centre = outputs[Position.CENTRE]
    metrics = {}
    for position in (Position.X1, Position.X2):
        peripheral = outputs[position]
        cosine = functional.cosine_similarity(peripheral, centre, dim=1).mean()
        norm_ratio = peripheral.norm(dim=1).mean() / centre.norm(dim=1).mean()
        metrics[f"invariance/cosine_{position}"] = cosine.item()
        metrics[f"invariance/norm_ratio_{position}"] = norm_ratio.item()
    return metrics


def position_invariance(
    network: SwapNetwork, images: Tensor, canvas: CanvasSettings
) -> dict[str, float]:
    return invariance_metrics(position_outputs(network_respond(network), images, canvas))
