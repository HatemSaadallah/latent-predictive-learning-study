"""STL-10 splits at 96 x 96, as the official code uses them through pl_bolts 0.5.0.

`lpl_main.py --dataset stl10` trains on `STL10DataModule.train_dataloader()`: the 100 000
unlabeled images minus 5 000 that pl_bolts sets aside (`random_split`, seed 42), so 95 000
images, never the labelled ones. Its probes are fitted on `train_dataloader_labeled()`: 4 500
of the 5 000 labelled training images (`random_split`, seed 42, 500 set aside).

The splits here follow the same two seeded rules:
- pretrain: those 95 000 unlabeled images (label -1);
- val: the 5 000 labelled training images, which pretraining never sees, in the order of the
  seed-42 permutation; val_fit is pl_bolts' 4 500 and val_eval the 500 it sets aside;
- test: the official 8 000 test images, loaded only through `SplitName.TEST`.
The 5 000 unlabeled images pl_bolts sets aside are used by nothing, as in the official code.

Views and evaluation use `data.view_transform` and `data.eval_transform` with `STL10_FORMAT`:
crops of 96, blur kernel 9, Resize(105) + CenterCrop(96), pl_bolts' STL-10 normalisation.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import STL10

from neuroscience_project.lpl.data import (
    ImageFormat,
    LabelledImages,
    SplitMismatchError,
    SplitName,
    TransformedImage,
    index_sha256,
    seeded_permutation,
)

DEFAULT_STL10_ROOT = Path("data/stl10")
# torchvision extracts the archive into this folder under the data root.
STL10_FOLDER_NAME = "stl10_binary"
STL10_IMAGE_SIZE = 96
UNLABELED_SIZE = 100_000
LABELLED_TRAIN_SIZE = 5_000
STL10_TEST_SIZE = 8_000
# pl_bolts 0.5.0 `STL10DataModule` defaults: unlabeled_val_split, train_val_split, seed.
UNLABELED_HELD_OUT_SIZE = 5_000
STL10_PRETRAIN_SIZE = UNLABELED_SIZE - UNLABELED_HELD_OUT_SIZE
STL10_VAL_SIZE = LABELLED_TRAIN_SIZE
STL10_VAL_EVAL_SIZE = 500
STL10_VAL_FIT_SIZE = STL10_VAL_SIZE - STL10_VAL_EVAL_SIZE
STL10_SPLIT_SEED = 42
UNLABELED = -1

# pl_bolts 0.5.0 `stl10_normalization`.
STL10_MEAN = (0.43, 0.42, 0.39)
STL10_STD = (0.27, 0.26, 0.27)
STL10_FORMAT = ImageFormat(STL10_IMAGE_SIZE, STL10_MEAN, STL10_STD)

# sha256 of each split's int64 index array, fixed when the split was first built (torch 2.15).
# A change in torch's random stream would move images between splits; this fails loudly instead.
FROZEN_STL10_SPLIT_SHA256 = {
    "pretrain": "cbd452f1828034eaf50bdc4b77e7e36eb07946b8aca02efab9be0581087a2004",
    "unlabeled_held_out": "e0a500e182118bb2f07df256f9edc40c68f29ecbb64e9b3bbec7e11a4d332cbd",
    "val": "b6dc687a96f49032689fdcdc7b886c4b8291540aece92e9cb87f7a1faca4802d",
    "val_fit": "bf4a2b364ab39f6d84fed9732e21192cd7db71939e5655f458bc6b315a586557",
    "val_eval": "324405dbb1e3687c6f9a32471be6134aca3c49d1e76e927b6477ee36d04faacc",
}

# The torchvision split each of ours is cut from, and how many images that split must hold.
SOURCE_OF_SPLIT = {
    SplitName.PRETRAIN: ("unlabeled", UNLABELED_SIZE),
    SplitName.VAL: ("train", LABELLED_TRAIN_SIZE),
    SplitName.VAL_FIT: ("train", LABELLED_TRAIN_SIZE),
    SplitName.VAL_EVAL: ("train", LABELLED_TRAIN_SIZE),
    SplitName.TEST: ("test", STL10_TEST_SIZE),
}


@dataclass(frozen=True)
class Stl10Split:
    """`pretrain` and `unlabeled_held_out` index the unlabeled split; the rest the labelled one."""

    pretrain: np.ndarray
    unlabeled_held_out: np.ndarray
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
            raise ValueError(f"{name} is not cut from a training split")
        return by_name[name]

    def sha256(self) -> dict[str, str]:
        return {
            "pretrain": index_sha256(self.pretrain),
            "unlabeled_held_out": index_sha256(self.unlabeled_held_out),
            "val": index_sha256(self.val),
            "val_fit": index_sha256(self.val_fit),
            "val_eval": index_sha256(self.val_eval),
        }


def build_stl10_split() -> Stl10Split:
    """Rebuild the split from its seed, without checking it against the frozen hashes."""
    unlabeled_order = seeded_permutation(UNLABELED_SIZE, STL10_SPLIT_SEED)
    labelled_order = seeded_permutation(LABELLED_TRAIN_SIZE, STL10_SPLIT_SEED)
    return Stl10Split(
        pretrain=unlabeled_order[:STL10_PRETRAIN_SIZE],
        unlabeled_held_out=unlabeled_order[STL10_PRETRAIN_SIZE:],
        val=labelled_order,
        val_fit=labelled_order[:STL10_VAL_FIT_SIZE],
        val_eval=labelled_order[STL10_VAL_FIT_SIZE:],
    )


def load_stl10_split() -> Stl10Split:
    """The fixed split every run uses. Raises if it differs from the frozen one."""
    split = build_stl10_split()
    rebuilt = split.sha256()
    if rebuilt != FROZEN_STL10_SPLIT_SHA256:
        raise SplitMismatchError(f"split hashes {rebuilt} != frozen {FROZEN_STL10_SPLIT_SHA256}")
    return split


class Stl10Images(LabelledImages[TransformedImage]):
    """Some STL-10 images as (transformed image, label), in the order of `indices`.

    `source_images` is torchvision's N x 3 x 96 x 96 uint8 array. It is indexed per item and
    not copied: the unlabeled split alone is 2.8 GB.
    """

    def __init__(
        self,
        source_images: np.ndarray,
        source_labels: np.ndarray,
        indices: np.ndarray,
        transform: Callable[[Image.Image], TransformedImage],
    ) -> None:
        self.source_images = source_images
        self.indices = indices
        self.labels = [int(label) for label in source_labels[indices]]
        self.transform = transform

    def __getitem__(self, position: int) -> tuple[TransformedImage, int]:
        channels_first = self.source_images[self.indices[position]]
        image = Image.fromarray(np.transpose(channels_first, (1, 2, 0)))
        return self.transform(image), self.labels[position]


def load_source(root: Path, source_split: str, expected_size: int) -> STL10:
    """One torchvision split from disk (never downloaded here); torchvision checks the MD5s."""
    folder = root / STL10_FOLDER_NAME
    if not folder.is_dir():
        raise FileNotFoundError(
            f"STL-10 is not in {root} (no {STL10_FOLDER_NAME}/ folder). Download it once with: "
            f"uv run python -m neuroscience_project.lpl.stl10 --data-root {root}"
        )
    source = STL10(str(root), split=source_split, download=False)
    if len(source.data) != expected_size:
        raise SplitMismatchError(
            f"STL-10 {source_split} split has {len(source.data)} images, not {expected_size}"
        )
    return source


def stl10_dataset(
    name: SplitName,
    transform: Callable[[Image.Image], TransformedImage],
    root: Path = DEFAULT_STL10_ROOT,
) -> Stl10Images[TransformedImage]:
    """One split. Needs the dataset on disk; see `load_source`."""
    source_split, expected_size = SOURCE_OF_SPLIT[name]
    source = load_source(root, source_split, expected_size)
    if source.labels is None:
        raise ValueError(f"torchvision gave no labels for the STL-10 {source_split} split")
    if name is SplitName.TEST:
        indices = np.arange(STL10_TEST_SIZE)
    else:
        indices = load_stl10_split().indices(name)
    return Stl10Images(source.data, source.labels, indices, transform)


def download_stl10(root: Path = DEFAULT_STL10_ROOT) -> None:
    """Fetch the official 2.6 GB archive (MD5-checked by torchvision); a no-op if present."""
    STL10(str(root), split="unlabeled", download=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download STL-10 (MD5-checked) into data/.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_STL10_ROOT)
    args = parser.parse_args()
    download_stl10(args.data_root)
    print(f"STL-10 present and checked in {args.data_root}")


if __name__ == "__main__":
    main()
