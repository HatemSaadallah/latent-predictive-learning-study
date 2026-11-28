"""Save a picture of augmented pairs: each row is a pretraining image and its two views."""

import argparse
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image

from neuroscience_project.lpl.data import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    DEFAULT_DATA_ROOT,
    SplitName,
    TwoViewTransform,
    eval_transform,
    load_split,
    view_transform,
)

SAMPLE_SEED = 0
SAMPLE_ROWS = 8


def unnormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def sample_rows(root: Path) -> torch.Tensor:
    train_set = CIFAR10(str(root), train=True)
    pretrain_indices = load_split().indices(SplitName.PRETRAIN)[:SAMPLE_ROWS]
    pair_maker = TwoViewTransform(view_transform())
    original_maker = eval_transform()
    torch.manual_seed(SAMPLE_SEED)
    tiles = []
    for index in pretrain_indices.tolist():
        image, _ = train_set[index]
        first_view, second_view = pair_maker(image)
        tiles.extend([original_maker(image), first_view, second_view])
    return unnormalize(torch.stack(tiles))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tiles = sample_rows(args.data_root)
    save_image(tiles, args.out, nrow=3, padding=2, pad_value=1.0)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
