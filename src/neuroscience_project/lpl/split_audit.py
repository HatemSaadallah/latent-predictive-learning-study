"""Audit the CIFAR-10 splits for overlap: shared indices, identical images and near-duplicates.

Needs CIFAR-10 in `--data-root` (see `python -m neuroscience_project.lpl.data`). Writes a JSON
report and one sha256-per-image text file per split (for `rlab data split-check`).
"""

import argparse
import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from neuroscience_project.lpl.data import (
    DEFAULT_DATA_ROOT,
    FROZEN_SPLIT_SHA256,
    SplitName,
    load_split,
)
from neuroscience_project.lpl.near_duplicates import best_matches

log = logging.getLogger(__name__)

HASHED_SPLITS = (SplitName.PRETRAIN, SplitName.VAL, SplitName.TEST)
INDEX_OVERLAP_PAIRS = (
    (SplitName.PRETRAIN, SplitName.VAL),
    (SplitName.PRETRAIN, SplitName.VAL_FIT),
    (SplitName.PRETRAIN, SplitName.VAL_EVAL),
    (SplitName.VAL_FIT, SplitName.VAL_EVAL),
)
# (query, reference); a split against itself searches for duplicates inside it.
NEAR_DUPLICATE_COMPARISONS = (
    (SplitName.VAL, SplitName.PRETRAIN),
    (SplitName.TEST, SplitName.PRETRAIN),
    (SplitName.TEST, SplitName.VAL),
    (SplitName.VAL_EVAL, SplitName.VAL_FIT),
    (SplitName.PRETRAIN, SplitName.PRETRAIN),
    (SplitName.VAL, SplitName.VAL),
    (SplitName.TEST, SplitName.TEST),
)


@dataclass(frozen=True)
class SplitImages:
    name: SplitName
    source_indices: np.ndarray
    images: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class SplitSummary:
    name: str
    size: int
    class_counts: list[int]
    distinct_images: int


@dataclass(frozen=True)
class IndexOverlap:
    first: str
    second: str
    # None when the two splits index different sets (train set vs test set).
    shared_indices: int | None
    shared_images: int


@dataclass(frozen=True)
class CandidatePairReport:
    """Indices are into the official train set, or the test set for the `test` split."""

    query_index: int
    reference_index: int
    correlation: float
    query_flipped: bool
    same_label: bool


@dataclass(frozen=True)
class NearDuplicateReport:
    query: str
    reference: str
    candidate_counts: dict[str, int]
    closest_pairs: list[CandidatePairReport]


@dataclass(frozen=True)
class SplitAuditReport:
    torch_version: str
    device: str
    frozen_split_sha256: dict[str, str]
    train_indices_covered: int
    splits: list[SplitSummary]
    index_overlaps: list[IndexOverlap]
    near_duplicates: list[NearDuplicateReport]


def load_split_images(root: Path) -> dict[SplitName, SplitImages]:
    train_set = CIFAR10(str(root), train=True)
    test_set = CIFAR10(str(root), train=False)
    split = load_split()
    train_labels = np.asarray(train_set.targets)
    loaded = {}
    for name in (SplitName.PRETRAIN, SplitName.VAL, SplitName.VAL_FIT, SplitName.VAL_EVAL):
        indices = split.indices(name)
        loaded[name] = SplitImages(name, indices, train_set.data[indices], train_labels[indices])
    test_indices = np.arange(len(test_set.data))
    test_labels = np.asarray(test_set.targets)
    loaded[SplitName.TEST] = SplitImages(SplitName.TEST, test_indices, test_set.data, test_labels)
    return loaded


def image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.sha256(image.tobytes()).hexdigest() for image in images]


def summarise(split_images: SplitImages) -> SplitSummary:
    class_counts = np.bincount(split_images.labels, minlength=10)
    distinct = len(set(image_hashes(split_images.images)))
    return SplitSummary(
        name=split_images.name.value,
        size=len(split_images.images),
        class_counts=class_counts.tolist(),
        distinct_images=distinct,
    )


def index_overlap(first: SplitImages, second: SplitImages) -> IndexOverlap:
    shared_indices = np.intersect1d(first.source_indices, second.source_indices)
    shared_images = set(image_hashes(first.images)) & set(image_hashes(second.images))
    return IndexOverlap(
        first.name.value, second.name.value, int(shared_indices.size), len(shared_images)
    )


def exact_test_overlaps(loaded: dict[SplitName, SplitImages]) -> list[IndexOverlap]:
    """Test against each train-set split by content only: test indices are a separate space."""
    test_hashes = set(image_hashes(loaded[SplitName.TEST].images))
    overlaps = []
    for name in (SplitName.PRETRAIN, SplitName.VAL):
        shared = test_hashes & set(image_hashes(loaded[name].images))
        overlaps.append(IndexOverlap(name.value, SplitName.TEST.value, None, len(shared)))
    return overlaps


def near_duplicate_report(
    query: SplitImages, reference: SplitImages, device: torch.device
) -> NearDuplicateReport:
    same_set = query.name is reference.name
    matches = best_matches(query.images, reference.images, device, same_set)
    pairs = [
        CandidatePairReport(
            query_index=int(query.source_indices[pair.query_position]),
            reference_index=int(reference.source_indices[pair.reference_position]),
            correlation=pair.correlation,
            query_flipped=pair.query_flipped,
            same_label=bool(
                query.labels[pair.query_position] == reference.labels[pair.reference_position]
            ),
        )
        for pair in matches.closest()
    ]
    return NearDuplicateReport(query.name.value, reference.name.value, matches.counts(), pairs)


def audit(loaded: dict[SplitName, SplitImages], device: torch.device) -> SplitAuditReport:
    covered = np.union1d(
        loaded[SplitName.PRETRAIN].source_indices, loaded[SplitName.VAL].source_indices
    )
    overlaps = [
        index_overlap(loaded[first], loaded[second]) for first, second in INDEX_OVERLAP_PAIRS
    ]
    overlaps.extend(exact_test_overlaps(loaded))
    near_duplicates = []
    for query_name, reference_name in NEAR_DUPLICATE_COMPARISONS:
        log.info("near-duplicate search: %s against %s", query_name, reference_name)
        near_duplicates.append(
            near_duplicate_report(loaded[query_name], loaded[reference_name], device)
        )
    return SplitAuditReport(
        torch_version=torch.__version__,
        device=str(device),
        frozen_split_sha256=FROZEN_SPLIT_SHA256,
        train_indices_covered=int(covered.size),
        splits=[summarise(loaded[name]) for name in SplitName],
        index_overlaps=overlaps,
        near_duplicates=near_duplicates,
    )


def write_hash_files(loaded: dict[SplitName, SplitImages], hash_dir: Path) -> list[Path]:
    hash_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in HASHED_SPLITS:
        path = hash_dir / f"{name.value}.sha256.txt"
        path.write_text("\n".join(image_hashes(loaded[name].images)) + "\n")
        paths.append(path)
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True, help="JSON report path")
    parser.add_argument("--hash-dir", type=Path, required=True, help="per-split sha256 lists")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_split_images(args.data_root)
    report = audit(loaded, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataclasses.asdict(report), indent=2) + "\n")
    hash_paths = write_hash_files(loaded, args.hash_dir)
    print(f"wrote {args.out} and {len(hash_paths)} hash files in {args.hash_dir}")


if __name__ == "__main__":
    main()
