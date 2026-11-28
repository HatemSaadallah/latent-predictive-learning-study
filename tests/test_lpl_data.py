import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import TensorDataset, random_split
from torchvision import transforms

from neuroscience_project.lpl.data import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    DEFAULT_DATA_ROOT,
    GRAYSCALE_PROBABILITY,
    IMAGE_SIZE,
    PRETRAIN_SIZE,
    SPLIT_SEED,
    TEST_SET_SIZE,
    TRAIN_SET_SIZE,
    VAL_EVAL_SIZE,
    VAL_FIT_SIZE,
    VAL_SIZE,
    SplitName,
    TwoViewTransform,
    build_split,
    cifar10_dataset,
    eval_transform,
    load_split,
    pretrain_pairs,
    view_transform,
)


def colourful_image(seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def unnormalize(view: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return view * std + mean


def test_split_has_paper_sizes() -> None:
    split = build_split()
    sizes = [len(split.pretrain), len(split.val), len(split.val_fit), len(split.val_eval)]
    assert sizes == [PRETRAIN_SIZE, VAL_SIZE, VAL_FIT_SIZE, VAL_EVAL_SIZE]


def test_pretrain_and_val_partition_the_train_set() -> None:
    split = build_split()
    combined = np.concatenate([split.pretrain, split.val])
    assert np.array_equal(np.sort(combined), np.arange(TRAIN_SET_SIZE))


def test_monitor_splits_partition_val() -> None:
    split = build_split()
    combined = np.concatenate([split.val_fit, split.val_eval])
    assert np.array_equal(np.sort(combined), np.sort(split.val))


def test_split_matches_pl_bolts_random_split() -> None:
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    lengths = [PRETRAIN_SIZE, VAL_SIZE]
    pretrain, val = random_split(
        TensorDataset(torch.arange(TRAIN_SET_SIZE)), lengths, generator=generator
    )
    split = build_split()
    assert list(pretrain.indices) == split.pretrain.tolist()
    assert list(val.indices) == split.val.tolist()


def test_load_split_matches_frozen_hashes() -> None:
    split = load_split()
    assert np.array_equal(split.pretrain, build_split().pretrain)


def test_split_refuses_test_set_indices() -> None:
    with pytest.raises(ValueError):
        build_split().indices(SplitName.TEST)


def test_two_views_of_one_image_differ() -> None:
    first_view, second_view = TwoViewTransform(view_transform())(colourful_image())
    assert first_view.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert second_view.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert not torch.equal(first_view, second_view)


def test_views_repeat_under_the_same_torch_seed() -> None:
    pair_maker = TwoViewTransform(view_transform())
    torch.manual_seed(5)
    first_pair = pair_maker(colourful_image())
    torch.manual_seed(5)
    second_pair = pair_maker(colourful_image())
    assert torch.equal(first_pair[0], second_pair[0])
    assert torch.equal(first_pair[1], second_pair[1])


def test_grayscale_rate_matches_paper_probability() -> None:
    transform = view_transform()
    image = colourful_image()
    torch.manual_seed(0)
    draws = 2000
    grayscale_count = 0
    for _ in range(draws):
        pixels = unnormalize(transform(image))
        channel_spread = (pixels.max(dim=0).values - pixels.min(dim=0).values).max()
        grayscale_count += int(channel_spread < 1e-4)
    assert abs(grayscale_count / draws - GRAYSCALE_PROBABILITY) < 0.03


def test_eval_transform_is_deterministic_and_normalised() -> None:
    image = colourful_image()
    first = eval_transform()(image)
    second = eval_transform()(image)
    assert first.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.equal(first, second)
    assert torch.allclose(unnormalize(first).clamp(0, 1), unnormalize(first), atol=1e-5)


def cifar10_on_disk() -> bool:
    batches = DEFAULT_DATA_ROOT / "cifar-10-batches-py"
    return (batches / "data_batch_5").exists() and (batches / "test_batch").exists()


needs_cifar10 = pytest.mark.skipif(not cifar10_on_disk(), reason="CIFAR-10 not downloaded")


@needs_cifar10
def test_pretrain_pairs_yield_two_views_and_a_label() -> None:
    dataset = pretrain_pairs()
    (first_view, second_view), label = dataset[0]
    assert len(dataset) == PRETRAIN_SIZE
    assert first_view.shape == second_view.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert 0 <= label < 10


@needs_cifar10
def test_test_split_is_the_official_test_set() -> None:
    dataset = cifar10_dataset(SplitName.TEST, eval_transform())
    assert len(dataset) == TEST_SET_SIZE


def test_view_transform_follows_the_paper_code_order_and_settings() -> None:
    steps = view_transform().pipeline.transforms
    crop, flip, jitter, grayscale, blur, to_tensor, normalize = steps
    assert isinstance(crop, transforms.RandomResizedCrop)
    assert crop.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert crop.scale == (0.08, 1.0)
    assert isinstance(flip, transforms.RandomHorizontalFlip)
    assert flip.p == 0.5
    assert isinstance(jitter, transforms.RandomApply)
    assert jitter.p == 0.8
    color_jitter = jitter.transforms[0]
    assert isinstance(color_jitter, transforms.ColorJitter)
    assert color_jitter.brightness == color_jitter.contrast == color_jitter.saturation
    assert color_jitter.saturation == pytest.approx((0.2, 1.8))
    assert color_jitter.hue == (-0.2, 0.2)
    assert isinstance(grayscale, transforms.RandomGrayscale)
    assert grayscale.p == 0.2
    assert isinstance(blur, transforms.RandomApply)
    assert blur.p == 0.5
    gaussian = blur.transforms[0]
    assert isinstance(gaussian, transforms.GaussianBlur)
    assert tuple(gaussian.kernel_size) == (3, 3)
    assert tuple(gaussian.sigma) == (0.1, 2.0)
    assert isinstance(to_tensor, transforms.ToTensor)
    assert isinstance(normalize, transforms.Normalize)
