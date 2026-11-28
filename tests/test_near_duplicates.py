import numpy as np
import torch

from neuroscience_project.lpl.near_duplicates import best_matches

CPU = torch.device("cpu")


def random_images(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(count, 32, 32, 3), dtype=np.uint8)


def test_finds_a_brightness_and_contrast_changed_copy() -> None:
    references = random_images(50, seed=0)
    copy = (references[17].astype(np.float64) * 0.5 + 40).astype(np.uint8)
    matches = best_matches(copy[None], references, CPU, same_set=False)
    assert matches.reference_positions[0] == 17
    assert matches.correlations[0] > 0.99


def test_finds_a_mirrored_copy_and_marks_it_flipped() -> None:
    references = random_images(50, seed=1)
    mirrored = np.ascontiguousarray(references[3][:, ::-1])
    matches = best_matches(mirrored[None], references, CPU, same_set=False)
    assert matches.reference_positions[0] == 3
    assert bool(matches.query_flipped[0])


def test_same_set_search_never_matches_an_image_with_itself() -> None:
    images = random_images(40, seed=2)
    matches = best_matches(images, images, CPU, same_set=True)
    assert not np.any(matches.reference_positions == np.arange(40))
    assert matches.correlations.max() < 0.5


def test_unrelated_random_images_are_not_candidates() -> None:
    matches = best_matches(
        random_images(30, seed=3), random_images(60, seed=4), CPU, same_set=False
    )
    assert matches.counts()["corr>=0.95"] == 0
