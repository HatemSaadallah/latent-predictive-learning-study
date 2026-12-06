"""The one-time test evaluation of the conv-net runs (plan §1.2, card r0016).

For every final checkpoint, the linear probe of each block is fitted on all 10 000 validation
images and scored once on the official 10 000-image test set, with the eval transform and the
run's seed as the probe seed. The pixel baseline is scored the same way, once per seed. This is
the only module that loads the test split; nothing it produces is used to choose anything.

With `--measure representation` it instead records what the official `eval.py` plots in ED
Fig. 9c-d: mean activity, dead units and the participation ratio (per test batch of 256) of
each block on the test images. No probe is fitted in that mode.

Every row goes to `$RLAB_METRICS` (JSON lines, `step` 0) under `test/probe_acc_l<block>` (or
`test/probe_acc_pixels`, `test/mean_act_l<block>`, ...), with the condition and seed. The
output file must not exist yet, so the test set cannot be scored twice into the same record by
accident.

Usage: uv run python -m neuroscience_project.lpl.convnet_test --config CONFIG \
    --checkpoints DIR [DIR ...] --pixel-seeds 0 1 2 [--measure readout|representation]
"""

import argparse
import logging
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, write_env_info
from neuroscience_project.lpl.convnet import Condition, vgg11_blocks
from neuroscience_project.lpl.convnet_config import ConvNetConfig, load_convnet_config
from neuroscience_project.lpl.data import (
    SplitName,
    cifar10_dataset,
    eval_transform,
    loader_generator,
    seed_data_loader_worker,
)
from neuroscience_project.lpl.probe import (
    FeatureSet,
    block_metrics,
    encoder_features,
    pixel_features,
    probe_score,
)
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

TEST_PREFIX = "test"
CHECKPOINT_GLOB = "*.pt"
# Eval loaders are deterministic; a fixed generator only fixes the worker seeds they draw.
EVAL_LOADER_SEED = 0


class Measure(StrEnum):
    """What one test record holds: probe readouts, or the representation measures of ED 9c-d."""

    READOUT = "readout"
    REPRESENTATION = "representation"


@dataclass(frozen=True)
class Checkpoint:
    """A trained (or random-init) network's final blocks, as convnet_train saved them."""

    condition: Condition
    seed: int
    blocks: dict[str, Tensor]
    path: Path


def load_checkpoint(path: Path) -> Checkpoint:
    state = torch.load(path, map_location="cpu", weights_only=True)
    return Checkpoint(Condition(state["condition"]), int(state["seed"]), state["blocks"], path)


def find_checkpoints(directories: list[Path]) -> list[Path]:
    """Every checkpoint under the given folders, sorted so the order is reproducible."""
    found = sorted({path for directory in directories for path in directory.rglob(CHECKPOINT_GLOB)})
    if not found:
        raise FileNotFoundError(f"no checkpoint under {directories}")
    return found


class TestScorer:
    """Fits probes on the validation split and scores them on the test split."""

    def __init__(self, config: ConvNetConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        root = config.data.root
        self.validation = cifar10_dataset(SplitName.VAL, eval_transform(), root)
        self.test = cifar10_dataset(SplitName.TEST, eval_transform(), root)

    def _loader(self, dataset: Dataset[tuple[Tensor, int]]) -> DataLoader[tuple[Tensor, int]]:
        return DataLoader(
            dataset,
            batch_size=self.config.evaluation.batch_size,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=self.device.type == "cuda",
            worker_init_fn=seed_data_loader_worker,
            generator=loader_generator(EVAL_LOADER_SEED),
        )

    def _scores(self, fit: FeatureSet, scored: FeatureSet, seed: int) -> list[float]:
        settings = self.config.evaluation.probe.settings()
        pairs = zip(fit.blocks, scored.blocks, strict=True)
        return [
            probe_score((fit_block, fit.labels), (scored_block, scored.labels), settings, seed)
            for fit_block, scored_block in pairs
        ]

    @torch.no_grad()
    def _network_features(self, checkpoint: Checkpoint) -> tuple[FeatureSet, FeatureSet]:
        blocks = vgg11_blocks()
        blocks.load_state_dict(checkpoint.blocks)
        blocks = blocks.to(self.device).eval()
        fit = encoder_features(blocks, self._loader(self.validation), self.device)
        scored = encoder_features(blocks, self._loader(self.test), self.device)
        return fit, scored

    def network_row(self, checkpoint: Checkpoint) -> dict[str, float]:
        fit, scored = self._network_features(checkpoint)
        # Probe fitting needs gradients, so it runs outside the no_grad feature pass.
        accuracies = self._scores(fit, scored, checkpoint.seed)
        return {
            f"{TEST_PREFIX}/probe_acc_l{block}": accuracy
            for block, accuracy in enumerate(accuracies, start=1)
        }

    @torch.no_grad()
    def representation_row(self, checkpoint: Checkpoint) -> dict[str, float]:
        """Activity, dead units and participation ratio per block on the test images."""
        blocks = vgg11_blocks()
        blocks.load_state_dict(checkpoint.blocks)
        blocks = blocks.to(self.device).eval()
        features = encoder_features(blocks, self._loader(self.test), self.device)
        row: dict[str, float] = {}
        for block, block_features in enumerate(features.blocks, start=1):
            summary = block_metrics(block_features)
            row[f"{TEST_PREFIX}/mean_act_l{block}"] = summary.mean_activity
            row[f"{TEST_PREFIX}/dead_frac_l{block}"] = summary.dead_fraction
            defined = summary.participation_ratio_defined_fraction
            row[f"{TEST_PREFIX}/dim_pr_defined_frac_l{block}"] = defined
            if summary.participation_ratio is not None:
                row[f"{TEST_PREFIX}/dim_pr_l{block}"] = summary.participation_ratio
        return row

    def pixel_row(self, seed: int) -> dict[str, float]:
        fit = pixel_features(self._loader(self.validation), self.device)
        scored = pixel_features(self._loader(self.test), self.device)
        accuracy = self._scores(fit, scored, seed)[0]
        return {f"{TEST_PREFIX}/probe_acc_pixels": accuracy}


def evaluate(
    scorer: TestScorer, checkpoints: list[Path], pixel_seeds: list[int], measure: Measure
) -> None:
    with MetricsWriter() as writer:
        for path in checkpoints:
            checkpoint = load_checkpoint(path)
            if measure is Measure.READOUT:
                row = scorer.network_row(checkpoint)
            else:
                row = scorer.representation_row(checkpoint)
            writer.log(0, condition=str(checkpoint.condition), seed=checkpoint.seed, **row)
            log.info("%s seed %d: %s", checkpoint.condition, checkpoint.seed, row)
        for seed in pixel_seeds:
            row = scorer.pixel_row(seed)
            writer.log(0, condition=str(Condition.PIXELS), seed=seed, **row)
            log.info("pixels seed %d: %s", seed, row)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score every final checkpoint on the test set.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--pixel-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--measure", type=Measure, choices=list(Measure), default=Measure.READOUT)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    metrics_path = Path(os.environ.get("RLAB_METRICS", "metrics.jsonl"))
    if metrics_path.exists():
        raise FileExistsError(f"{metrics_path} exists: the test set is scored once per record")
    config = load_convnet_config(args.config).with_overrides(None, None, args.num_workers)
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_info(run_dir)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    # Collapsed networks (Hebb. off) produce subnormal floats, which CPUs process orders of
    # magnitude slower; flushing them to zero changes no score at probe precision.
    torch.set_flush_denormal(True)
    checkpoints = find_checkpoints(args.checkpoints)
    log.info(
        "scoring %d checkpoints and %d pixel seeds on %s",
        len(checkpoints),
        len(args.pixel_seeds),
        device,
    )
    if args.measure is Measure.REPRESENTATION and args.pixel_seeds:
        raise ValueError("representation measures are per network; drop --pixel-seeds")
    evaluate(TestScorer(config, device), checkpoints, args.pixel_seeds, args.measure)


if __name__ == "__main__":
    main()
