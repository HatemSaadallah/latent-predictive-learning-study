"""Near-duplicate candidates between two sets of CIFAR-10 images.

Images are compared by the Pearson correlation of their raw pixels, which ignores brightness
and contrast changes, and the query is also tried horizontally flipped. Shifted, cropped or
re-rendered copies are not found, so the counts are unreviewed candidates, not a full census.
"""

from dataclasses import dataclass

import numpy as np
import torch

CORRELATION_THRESHOLDS = (0.95, 0.98, 0.99)
CLOSEST_PAIRS_KEPT = 24
QUERY_CHUNK = 500


@dataclass(frozen=True)
class CandidatePair:
    """Indices are positions in the query and reference arrays given to `best_matches`."""

    query_position: int
    reference_position: int
    correlation: float
    query_flipped: bool


@dataclass(frozen=True)
class BestMatches:
    """For each query image: its most correlated reference image and how it was matched."""

    reference_positions: np.ndarray
    correlations: np.ndarray
    query_flipped: np.ndarray

    def counts(self) -> dict[str, int]:
        return {
            f"corr>={threshold:g}": int((self.correlations >= threshold).sum())
            for threshold in CORRELATION_THRESHOLDS
        }

    def closest(self) -> list[CandidatePair]:
        order = np.argsort(-self.correlations)[:CLOSEST_PAIRS_KEPT]
        return [
            CandidatePair(
                query_position=int(position),
                reference_position=int(self.reference_positions[position]),
                correlation=round(float(self.correlations[position]), 4),
                query_flipped=bool(self.query_flipped[position]),
            )
            for position in order
        ]


def correlation_vectors(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """Each image flattened, centred and scaled to unit length, so dot products are correlations."""
    flat = torch.from_numpy(images.reshape(len(images), -1)).to(device).float()
    centred = flat - flat.mean(dim=1, keepdim=True)
    return centred / centred.norm(dim=1, keepdim=True).clamp_min(1e-6)


def best_matches(
    queries: np.ndarray, references: np.ndarray, device: torch.device, same_set: bool
) -> BestMatches:
    """Most correlated reference for each query (N, H, W, C uint8 arrays).

    With `same_set`, queries and references are the same images and an image is never
    matched with itself (flipped or not).
    """
    reference_vectors = correlation_vectors(references, device)
    best_correlation = torch.full((len(queries),), -2.0)
    best_position = torch.zeros(len(queries), dtype=torch.long)
    best_flipped = torch.zeros(len(queries), dtype=torch.bool)
    for flipped in (False, True):
        oriented = np.ascontiguousarray(queries[:, :, ::-1]) if flipped else queries
        query_vectors = correlation_vectors(oriented, device)
        for start in range(0, len(queries), QUERY_CHUNK):
            correlation = query_vectors[start : start + QUERY_CHUNK] @ reference_vectors.T
            if same_set:
                rows = torch.arange(len(correlation), device=device)
                correlation[rows, rows + start] = -2.0
            value, position = correlation.max(dim=1)
            chunk = slice(start, start + len(correlation))
            improved = value.cpu() > best_correlation[chunk]
            best_correlation[chunk] = torch.where(improved, value.cpu(), best_correlation[chunk])
            best_position[chunk] = torch.where(improved, position.cpu(), best_position[chunk])
            best_flipped[chunk] = best_flipped[chunk] | (improved & flipped)
    return BestMatches(
        best_position.numpy(), best_correlation.double().numpy(), best_flipped.numpy()
    )
