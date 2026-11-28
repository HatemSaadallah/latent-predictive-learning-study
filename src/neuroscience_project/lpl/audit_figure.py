"""Picture near-duplicate candidates from a split-audit report, to judge them by eye.

`--overview`: one row per comparison, its 8 closest (query, reference) pairs, closest first.
`--review QUERY REFERENCE`: every kept candidate of one comparison with correlation at or above
`--min-correlation`, 8 pairs per row. The query image is shown flipped when it matched flipped.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from pydantic import TypeAdapter
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from neuroscience_project.lpl.data import DEFAULT_DATA_ROOT, SplitName
from neuroscience_project.lpl.split_audit import (
    CandidatePairReport,
    NearDuplicateReport,
    SplitAuditReport,
)

PAIRS_PER_ROW = 8


class CifarImages:
    def __init__(self, root: Path) -> None:
        self.test = CIFAR10(str(root), train=False).data
        self.train = CIFAR10(str(root), train=True).data

    def of(self, split: str, index: int) -> np.ndarray:
        return self.test[index] if split == SplitName.TEST.value else self.train[index]


def pair_tiles(
    comparison: NearDuplicateReport, pairs: list[CandidatePairReport], images: CifarImages
) -> list[np.ndarray]:
    tiles = []
    for pair in pairs:
        query = images.of(comparison.query, pair.query_index)
        tiles.append(query[:, ::-1] if pair.query_flipped else query)
        tiles.append(images.of(comparison.reference, pair.reference_index))
    return tiles


def save_tiles(tiles: list[np.ndarray], out: Path) -> None:
    stacked = torch.from_numpy(np.stack(tiles).copy()).permute(0, 3, 1, 2).float() / 255.0
    out.parent.mkdir(parents=True, exist_ok=True)
    save_image(stacked, out, nrow=2 * PAIRS_PER_ROW, padding=2, pad_value=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", nargs=2, metavar=("QUERY", "REFERENCE"))
    parser.add_argument("--min-correlation", type=float, default=0.95)
    args = parser.parse_args()
    report = TypeAdapter(SplitAuditReport).validate_json(args.report.read_text())
    images = CifarImages(args.data_root)
    tiles = []
    for comparison in report.near_duplicates:
        if args.review is None:
            tiles.extend(pair_tiles(comparison, comparison.closest_pairs[:PAIRS_PER_ROW], images))
        elif [comparison.query, comparison.reference] == args.review:
            kept = [p for p in comparison.closest_pairs if p.correlation >= args.min_correlation]
            tiles.extend(pair_tiles(comparison, kept, images))
    if not tiles:
        raise SystemExit(f"no pairs to draw for {args.review}")
    save_tiles(tiles, args.out)
    print(f"wrote {args.out} ({len(tiles) // 2} pairs)")


if __name__ == "__main__":
    main()
