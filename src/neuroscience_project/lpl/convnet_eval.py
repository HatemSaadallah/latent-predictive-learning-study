"""Monitoring on the validation split: per-block probes and representation metrics.

The probe is fitted on the 8 000 val_fit images and scored on the 2 000 val_eval images
(plan D-E4, D-C10). Participation ratio, mean activity, dead units and invariance use all
10 000 validation images (plan D-C9). On STL-10 these are 4 500, 500 and 5 000 labelled images
(stl10.py). Nothing here loads the test split.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from neuroscience_project.lpl.convnet_config import EvaluationSettings
from neuroscience_project.lpl.data import (
    SplitName,
    TwoViewTransform,
    eval_transform,
    loader_generator,
    seed_data_loader_worker,
    view_transform,
)
from neuroscience_project.lpl.image_data import (
    DatasetName,
    image_format,
    split_images,
    validation_indices,
)
from neuroscience_project.lpl.probe import (
    FeatureSet,
    augmentation_invariance,
    block_metrics,
    encoder_features,
    pixel_features,
    probe_score,
    view_pair_features,
)

LoaderItem = TypeVar("LoaderItem")

VAL_PREFIX = "val"
FINAL_PREFIX = "final"
# Deterministic eval loaders still draw worker seeds; a fixed generator keeps them off the
# global stream, so monitoring never shifts the training run's random numbers.
EVAL_LOADER_SEED = 0


def subset_positions(superset: np.ndarray, subset: np.ndarray) -> Tensor:
    """Where each index of `subset` sits in `superset` (every one must be there)."""
    position_of = {index: position for position, index in enumerate(superset.tolist())}
    return torch.tensor([position_of[index] for index in subset.tolist()])


def prefixed(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}/{name}": metric for name, metric in metrics.items()}


@dataclass(frozen=True)
class ValidationData:
    """The validation images under both transforms, and the probe's fit/scored positions."""

    eval_images: Dataset[tuple[Tensor, int]]
    pair_images: Dataset[tuple[tuple[Tensor, Tensor], int]]
    fit_positions: Tensor
    scored_positions: Tensor


def load_validation_data(root: Path, dataset: DatasetName = DatasetName.CIFAR10) -> ValidationData:
    indices = validation_indices(dataset)
    images = image_format(dataset)
    two_views = TwoViewTransform(view_transform(images))
    return ValidationData(
        eval_images=split_images(dataset, SplitName.VAL, eval_transform(images), root),
        pair_images=split_images(dataset, SplitName.VAL, two_views, root),
        fit_positions=subset_positions(indices.val, indices.val_fit),
        scored_positions=subset_positions(indices.val, indices.val_eval),
    )


class Monitor:
    """Scores a frozen network (or the pixels) on the validation split for one seed."""

    def __init__(
        self,
        data: ValidationData,
        settings: EvaluationSettings,
        num_workers: int,
        device: torch.device,
        seed: int,
    ) -> None:
        self.data = data
        self.settings = settings
        self.num_workers = num_workers
        self.device = device
        self.seed = seed

    def _loader(self, dataset: Dataset[LoaderItem], generator_seed: int) -> DataLoader[LoaderItem]:
        return DataLoader(
            dataset,
            batch_size=self.settings.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            worker_init_fn=seed_data_loader_worker,
            generator=loader_generator(generator_seed),
        )

    def _probe_accuracy(self, features: Tensor, labels: Tensor) -> float:
        fit = (features[self.fit_positions], labels[self.fit_positions])
        scored = (features[self.scored_positions], labels[self.scored_positions])
        return probe_score(fit, scored, self.settings.probe.settings(), self.seed)

    @property
    def fit_positions(self) -> Tensor:
        return self.data.fit_positions.to(self.device)

    @property
    def scored_positions(self) -> Tensor:
        return self.data.scored_positions.to(self.device)

    def _view_pairs(self, blocks: nn.ModuleList) -> tuple[list[Tensor], list[Tensor]]:
        # The same augmentations at every monitoring point and in every condition of a seed.
        invariance_seed = self.seed + self.settings.invariance_seed_offset
        loader = self._loader(self.data.pair_images, invariance_seed)
        # Without workers the views come from the main process's CPU stream. Only that
        # generator is reseeded (torch.manual_seed would also reseed CUDA), and the fork
        # restores it afterwards; workers draw from the loader's own generator instead.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(invariance_seed)
            return view_pair_features(blocks, loader, self.device)

    def network_metrics(self, blocks: nn.ModuleList) -> dict[str, float]:
        """Every block's probe accuracy and representation metrics."""
        eval_loader = self._loader(self.data.eval_images, EVAL_LOADER_SEED)
        features = encoder_features(blocks, eval_loader, self.device)
        first_views, second_views = self._view_pairs(blocks)
        metrics: dict[str, float] = {}
        for block, block_features in enumerate(features.blocks, start=1):
            metrics.update(
                self._block_row(
                    block, block_features, features, first_views[block - 1], second_views[block - 1]
                )
            )
        return metrics

    def _block_row(
        self,
        block: int,
        block_features: Tensor,
        features: FeatureSet,
        first_view: Tensor,
        second_view: Tensor,
    ) -> dict[str, float]:
        """One block's metrics; undefined ones (silent block) are left out of the row."""
        summary = block_metrics(block_features)
        row = {
            f"probe_acc_l{block}": self._probe_accuracy(block_features, features.labels),
            f"mean_act_l{block}": summary.mean_activity,
            f"dead_frac_l{block}": summary.dead_fraction,
            f"dim_pr_defined_frac_l{block}": summary.participation_ratio_defined_fraction,
        }
        if summary.participation_ratio is not None:
            row[f"dim_pr_l{block}"] = summary.participation_ratio
        invariance = augmentation_invariance(first_view, second_view)
        if invariance is not None:
            row[f"invariance_l{block}"] = invariance
        return row

    def pixel_metrics(self) -> dict[str, float]:
        """The probe on flattened normalised pixels (the paper's pixel line)."""
        eval_loader = self._loader(self.data.eval_images, EVAL_LOADER_SEED)
        pixels = pixel_features(eval_loader, self.device)
        return {"probe_acc_pixels": self._probe_accuracy(pixels.blocks[0], pixels.labels)}
