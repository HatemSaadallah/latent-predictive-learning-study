"""Fit VGG-11 VICReg probes on CIFAR-10's 10k validation images and score on test.

Usage: uv run python -m neuroscience_project.lpl.table_s2_test \
    --config research/experiments/convnet/config.yaml --checkpoints DIR [DIR ...]
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import TextIO

import torch

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, write_env_info
from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import load_convnet_config
from neuroscience_project.lpl.convnet_test import Checkpoint, TestScorer, find_checkpoints
from neuroscience_project.lpl.data import VAL_SIZE, SplitName
from neuroscience_project.lpl.table_s2_config import TableS2Condition

log = logging.getLogger(__name__)
VICREG = TableS2Condition.VGG11_VICREG
PROBE_FIT_SPLIT = f"{SplitName.VAL}_{VAL_SIZE // 1000}k"
METRICS_FILENAME = "metrics.jsonl"


def load_vicreg_checkpoint(path: Path) -> Checkpoint:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["condition"] != VICREG:
        raise ValueError(
            f"{path}: expected checkpoint condition {VICREG}, got {state['condition']}"
        )
    # TestScorer uses the checkpoint's VGG-11 blocks and probe seed. The row below labels VICReg.
    return Checkpoint(Condition.LPL, int(state["seed"]), state["blocks"], path)


def evaluate(scorer: TestScorer, checkpoints: list[Checkpoint], metrics: TextIO) -> None:
    for checkpoint in checkpoints:
        log.info("scoring %s seed %d from %s", VICREG, checkpoint.seed, checkpoint.path)
        scores = scorer.network_row(checkpoint)
        record = {
            "step": 0,
            "time": time.time(),
            "condition": str(VICREG),
            "seed": checkpoint.seed,
            "probe_fit_split": PROBE_FIT_SPLIT,
            **scores,
        }
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()
        log.info("%s seed %d: %s", VICREG, checkpoint.seed, scores)


def output_paths(out_dir: Path | None) -> tuple[Path, Path]:
    if out_dir is not None:
        return out_dir, out_dir / METRICS_FILENAME
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    metrics_path = Path(os.environ.get("RLAB_METRICS", str(run_dir / METRICS_FILENAME)))
    return run_dir, metrics_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score VGG-11 VICReg probes on CIFAR-10 test.")
    parser.add_argument("--config", type=Path, required=True, help="frozen convnet config")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, help="override RLAB_RUN_DIR and RLAB_METRICS")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    run_dir, metrics_path = output_paths(args.out_dir)
    if metrics_path.exists():
        raise FileExistsError(f"{metrics_path} exists: the test set is scored once per record")

    config = load_convnet_config(args.config)
    paths = find_checkpoints(args.checkpoints)
    checkpoints = [load_vicreg_checkpoint(path) for path in paths]
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    # Match the convnet test scorer's handling of subnormal floats.
    torch.set_flush_denormal(True)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("x", encoding="utf-8", newline="\n") as metrics:
        write_env_info(run_dir)
        log.info("scoring %d checkpoints on %s", len(checkpoints), device)
        evaluate(TestScorer(config, device), checkpoints, metrics)


if __name__ == "__main__":
    main()
