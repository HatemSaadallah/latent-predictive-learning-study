from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from torch.utils.data import TensorDataset, random_split
from torchvision import transforms

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import load_convnet_config
from neuroscience_project.lpl.data import (
    CIFAR10_FORMAT,
    SplitName,
    TensorTransform,
    TwoViewTransform,
    eval_transform,
    view_transform,
)
from neuroscience_project.lpl.image_data import (
    DatasetName,
    image_format,
    pretrain_pairs,
    split_images,
)
from neuroscience_project.lpl.stl10 import (
    DEFAULT_STL10_ROOT,
    LABELLED_TRAIN_SIZE,
    STL10_FOLDER_NAME,
    STL10_FORMAT,
    STL10_PRETRAIN_SIZE,
    STL10_SPLIT_SEED,
    STL10_VAL_EVAL_SIZE,
    STL10_VAL_FIT_SIZE,
    UNLABELED,
    UNLABELED_SIZE,
    Stl10Images,
    build_stl10_split,
    load_stl10_split,
    stl10_dataset,
)

CIFAR_PRETRAIN_CONFIG = Path("research/experiments/swap/pretrain.yaml")
STL10_PRETRAIN_CONFIG = Path("research/experiments/swap/pretrain-stl10.yaml")
needs_stl10 = pytest.mark.skipif(
    not (DEFAULT_STL10_ROOT / STL10_FOLDER_NAME / "unlabeled_X.bin").exists(),
    reason="STL-10 not downloaded",
)


def _stl10_sized_image(seed: int = 0) -> Image.Image:
    pixels = np.random.default_rng(seed).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_pretraining_uses_95_000_unlabeled_images_and_sets_5_000_aside() -> None:
    split = build_stl10_split()
    assert len(split.pretrain) == STL10_PRETRAIN_SIZE == 95_000
    combined = np.concatenate([split.pretrain, split.unlabeled_held_out])
    assert np.array_equal(np.sort(combined), np.arange(UNLABELED_SIZE))


def test_pretrain_split_is_pl_bolts_seeded_split_of_the_unlabeled_images() -> None:
    generator = torch.Generator().manual_seed(STL10_SPLIT_SEED)
    lengths = [STL10_PRETRAIN_SIZE, UNLABELED_SIZE - STL10_PRETRAIN_SIZE]
    kept, _ = random_split(
        TensorDataset(torch.arange(UNLABELED_SIZE)), lengths, generator=generator
    )
    assert list(kept.indices) == build_stl10_split().pretrain.tolist()


def test_probe_fit_and_scored_images_partition_the_labelled_validation_images() -> None:
    split = build_stl10_split()
    assert (len(split.val_fit), len(split.val_eval)) == (STL10_VAL_FIT_SIZE, STL10_VAL_EVAL_SIZE)
    combined = np.concatenate([split.val_fit, split.val_eval])
    assert np.array_equal(np.sort(combined), np.arange(LABELLED_TRAIN_SIZE))
    assert np.array_equal(np.sort(split.val), np.arange(LABELLED_TRAIN_SIZE))


def test_probe_fit_images_are_pl_bolts_labelled_training_part() -> None:
    generator = torch.Generator().manual_seed(STL10_SPLIT_SEED)
    lengths = [STL10_VAL_FIT_SIZE, STL10_VAL_EVAL_SIZE]
    labelled = TensorDataset(torch.arange(LABELLED_TRAIN_SIZE))
    kept, _ = random_split(labelled, lengths, generator=generator)
    assert list(kept.indices) == build_stl10_split().val_fit.tolist()


def test_stl10_split_matches_its_frozen_hashes() -> None:
    assert np.array_equal(load_stl10_split().pretrain, build_stl10_split().pretrain)


def test_stl10_split_refuses_test_set_indices() -> None:
    with pytest.raises(ValueError):
        build_stl10_split().indices(SplitName.TEST)


def test_blur_kernel_and_eval_resize_follow_the_image_size() -> None:
    assert (STL10_FORMAT.blur_kernel_size, STL10_FORMAT.eval_resize) == (9, 105)
    assert (CIFAR10_FORMAT.blur_kernel_size, CIFAR10_FORMAT.eval_resize) == (3, 35)


def test_stl10_views_are_96_pixel_crops_blurred_with_kernel_9() -> None:
    transform = view_transform(STL10_FORMAT)
    crop, _, _, _, blur, _, normalize = transform.pipeline.transforms
    first_view, second_view = TwoViewTransform(transform)(_stl10_sized_image())
    assert first_view.shape == second_view.shape == (3, 96, 96)
    assert isinstance(crop, transforms.RandomResizedCrop)
    assert crop.size == (96, 96)
    assert isinstance(blur, transforms.RandomApply)
    gaussian = blur.transforms[0]
    assert isinstance(gaussian, transforms.GaussianBlur)
    assert tuple(gaussian.kernel_size) == (9, 9)
    assert isinstance(normalize, transforms.Normalize)
    assert (tuple(normalize.mean), tuple(normalize.std)) == (STL10_FORMAT.mean, STL10_FORMAT.std)


def test_stl10_eval_transform_keeps_the_96_pixel_size() -> None:
    assert eval_transform(STL10_FORMAT)(_stl10_sized_image()).shape == (3, 96, 96)


def test_stl10_images_follow_the_index_order_and_torchvisions_channel_layout() -> None:
    rng = np.random.default_rng(0)
    channels_first = rng.integers(0, 256, size=(5, 3, 96, 96), dtype=np.uint8)
    labels = np.array([4, UNLABELED, 7, 0, 9])
    to_tensor = TensorTransform([transforms.ToTensor()])
    images = Stl10Images(channels_first, labels, np.array([3, 0]), to_tensor)
    image, label = images[1]
    assert len(images) == 2
    assert images.labels == [0, 4]
    assert label == 4
    assert torch.equal(image, torch.from_numpy(channels_first[0]) / 255)


def test_missing_stl10_folder_says_how_to_download_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Download it once"):
        stl10_dataset(SplitName.VAL, eval_transform(STL10_FORMAT), tmp_path)


def test_incomplete_stl10_folder_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / STL10_FOLDER_NAME
    folder.mkdir()
    (folder / "train_X.bin").write_bytes(bytes(3 * 96 * 96))
    with pytest.raises(RuntimeError, match="corrupted"):
        split_images(DatasetName.STL10, SplitName.VAL, eval_transform(STL10_FORMAT), tmp_path)


def test_dataset_name_selects_the_image_format() -> None:
    assert image_format(DatasetName.STL10).size == 96
    assert image_format(DatasetName.CIFAR10) is CIFAR10_FORMAT


def test_configs_without_a_dataset_key_stay_on_cifar10() -> None:
    assert load_convnet_config(CIFAR_PRETRAIN_CONFIG).data.dataset is DatasetName.CIFAR10


def test_supervised_baseline_is_refused_on_the_unlabeled_stl10_images() -> None:
    config = load_convnet_config(STL10_PRETRAIN_CONFIG)
    with pytest.raises(ValidationError, match="unlabeled"):
        config.with_overrides(Condition.SUPERVISED, seeds=None)


@needs_stl10
def test_stl10_pretrain_pairs_are_unlabeled_96_pixel_views() -> None:
    dataset = pretrain_pairs(DatasetName.STL10, DEFAULT_STL10_ROOT)
    (first_view, second_view), label = dataset[0]
    assert len(dataset) == STL10_PRETRAIN_SIZE
    assert first_view.shape == second_view.shape == (3, 96, 96)
    assert label == UNLABELED


@needs_stl10
def test_stl10_validation_images_are_the_labelled_training_images() -> None:
    dataset = stl10_dataset(SplitName.VAL, eval_transform(STL10_FORMAT))
    assert len(dataset) == LABELLED_TRAIN_SIZE
    assert set(dataset.labels) == set(range(10))
