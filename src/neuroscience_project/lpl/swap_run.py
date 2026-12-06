"""Entry point of the swap experiment's stages 2 and 3, started by research/experiments/swap/run.sh.

For every seed: load the stage-1 network and its Adam state, train the dense layer on the canvas
(stage 2), check position invariance (W5), then run the swap exposures twice from that same
state: with the full LPL rule (Fig. 4) and with the predictive term off (E-W1, not in the
paper). Writes into the run folder (`$RLAB_RUN_DIR`):
- `$RLAB_METRICS` (JSON lines): stage-2 epoch losses (`stage: dense`), the invariance row, and
  at exposure 0 and every `measure_every` exposures the mean P and N responses of every curve
  (`stage: swap`, `rule: lpl | pred_off`, `<curve>/p`, `<curve>/n`);
- `checkpoints/dense-seed<s>.pt`: the stage-2 dense layer;
- `config.resolved.json`, `env.json`, `inputs.sha256.json`, as the conv-net runs.
"""

import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, write_env_info
from neuroscience_project.lpl.convnet_run import (
    CHECKPOINT_DIR_NAME,
    RESOLVED_CONFIG_FILE_NAME,
    experiment_inputs,
    resolve_device,
    seed_everything,
)
from neuroscience_project.lpl.data import SplitName, cifar10_dataset, eval_transform
from neuroscience_project.lpl.swap_canvas import (
    ImagePairs,
    Position,
    alternating_positions,
    different_class_pairs,
    exposure_transitions,
)
from neuroscience_project.lpl.swap_config import SwapConfig, load_swap_config
from neuroscience_project.lpl.swap_measure import (
    PairResponses,
    Preference,
    pair_responses,
    position_invariance,
)
from neuroscience_project.lpl.swap_train import (
    SwapNetwork,
    dense_loader,
    exposure_step,
    load_swap_network,
    train_dense_epoch,
)
from neuroscience_project.run_manifest import write_input_manifest
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

RULES = {"lpl": True, "pred_off": False}


@dataclass(frozen=True)
class Curve:
    """One panel of Fig. 4b: some pairs measured at one position each."""

    name: str
    pairs: ImagePairs
    positions: list[Position]


@dataclass(frozen=True)
class PairSets:
    swap: ImagePairs
    control: ImagePairs

    def curves(self) -> list[Curve]:
        return [
            Curve("swap", self.swap, self.swap.swap_positions),
            Curve("nonswap", self.swap, self.swap.nonswap_positions()),
            Curve("control", self.control, self.control.swap_positions),
        ]


def load_pairs(config: SwapConfig, seed: int, device: torch.device) -> PairSets:
    """Swap and control pairs from the validation split (eval transform), drawn with the seed."""
    images = cifar10_dataset(SplitName.VAL, eval_transform(), config.data.root)
    settings = config.swap
    count = settings.swap_pairs + settings.control_pairs
    labels = torch.tensor(images.labels).numpy()
    index_pairs = different_class_pairs(labels, count, seed + settings.pair_seed_offset)
    first = torch.stack([images[a][0] for a, _ in index_pairs]).to(device)
    second = torch.stack([images[b][0] for _, b in index_pairs]).to(device)
    swap = slice(0, settings.swap_pairs)
    control = slice(settings.swap_pairs, count)
    return PairSets(
        swap=ImagePairs(first[swap], second[swap], alternating_positions(settings.swap_pairs)),
        control=ImagePairs(
            first[control], second[control], alternating_positions(settings.control_pairs)
        ),
    )


def invariance_images(config: SwapConfig, device: torch.device) -> Tensor:
    images = cifar10_dataset(SplitName.VAL, eval_transform(), config.data.root)
    first_images = [images[index][0] for index in range(config.dense.invariance_images)]
    return torch.stack(first_images).to(device)


def train_dense(
    network: SwapNetwork, config: SwapConfig, seed: int, writer: MetricsWriter, workers: int
) -> None:
    """Stage 2: the dense layer on saccade pairs, conv blocks frozen."""
    optimizer = torch.optim.SGD(network.dense.parameters(), lr=config.dense.learning_rate)
    loader = dense_loader(config, seed, workers)
    generator = torch.Generator().manual_seed(seed)
    steps = 0
    for epoch in range(config.dense.epochs):
        epoch_means = train_dense_epoch(network, optimizer, loader, config, generator)
        steps += epoch_means.steps
        writer.log(steps, seed=seed, stage="dense", epoch=epoch + 1, **epoch_means.means())
        log.info("seed %d dense epoch %d/%d", seed, epoch + 1, config.dense.epochs)


def curve_metrics(
    curves: list[Curve], current: dict[str, PairResponses], preferences: dict[str, Preference]
) -> dict[str, float]:
    metrics = {}
    for curve in curves:
        preferred, not_preferred = preferences[curve.name].preferred_and_not(
            current[curve.name], curve.positions
        )
        metrics[f"{curve.name}/p"] = preferred.item()
        metrics[f"{curve.name}/n"] = not_preferred.item()
    return metrics


def measure(
    network: SwapNetwork, curves: list[Curve], config: SwapConfig
) -> dict[str, PairResponses]:
    return {curve.name: pair_responses(network, curve.pairs, config.canvas) for curve in curves}


def run_exposures(
    network: SwapNetwork,
    pairs: PairSets,
    config: SwapConfig,
    rule: str,
    writer: MetricsWriter,
    seed: int,
) -> None:
    """Stage 3 for one rule, logging P and N of every curve on the measurement schedule."""
    settings = config.swap
    lpl = config.lpl_config(predictive=RULES[rule])
    dense_optimizer = torch.optim.SGD(network.dense.parameters(), lr=settings.dense_learning_rate)
    transitions = exposure_transitions(pairs.swap, config.canvas)
    curves = pairs.curves()
    initial = measure(network, curves, config)
    preferences = {c.name: Preference.initial(initial[c.name], c.positions) for c in curves}
    initial_metrics = curve_metrics(curves, initial, preferences)
    writer.log(0, seed=seed, stage="swap", rule=rule, **initial_metrics)
    for exposure in range(1, settings.exposures + 1):
        step_values = exposure_step(network, dense_optimizer, transitions, lpl)
        if exposure % settings.measure_every == 0 or exposure == settings.exposures:
            current = measure(network, curves, config)
            metrics = curve_metrics(curves, current, preferences)
            writer.log(exposure, seed=seed, stage="swap", rule=rule, **metrics, **step_values)


def run_seed(
    config: SwapConfig, seed: int, run_dir: Path, writer: MetricsWriter, workers: int
) -> None:
    device = resolve_device(config.device)
    seed_everything(seed)
    network = load_swap_network(config, seed, device)
    train_dense(network, config, seed, writer, workers)
    dense_state = network.dense.state_dict()
    dense_path = run_dir / CHECKPOINT_DIR_NAME / f"dense-seed{seed}.pt"
    dense_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dense_state, dense_path)
    images = invariance_images(config, device)
    invariance = position_invariance(network, images, config.canvas)
    writer.log(0, seed=seed, stage="invariance", **invariance)
    pairs = load_pairs(config, seed, device)
    for rule in RULES:
        # Each rule starts from the stage-2 state: stage-1 conv blocks and Adam, trained dense.
        fresh = load_swap_network(config, seed, device)
        fresh.dense.load_state_dict(dense_state)
        run_exposures(fresh, pairs, config, rule, writer, seed)
        log.info("seed %d rule %s done", seed, rule)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Swap experiment, stages 2 and 3 (Fig. 4).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-workers", type=int, default=None, help="data-loader workers")
    parser.add_argument("--smoke", action="store_true", help="the config's smoke cut")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_swap_config(args.config)
    if args.smoke:
        config = config.for_smoke()
    if args.seeds is not None:
        config = config.model_copy(update={"seeds": args.seeds})
    workers = config.data.num_workers if args.num_workers is None else args.num_workers
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_info(run_dir)
    input_files, project_root = experiment_inputs(args.config)
    write_input_manifest(run_dir, [*input_files, config.pretrain_config], project_root)
    resolved = json.dumps(config.model_dump(mode="json"), indent=2)
    (run_dir / RESOLVED_CONFIG_FILE_NAME).write_text(resolved + "\n")
    with MetricsWriter() as writer:
        for seed in config.seeds:
            run_seed(config, seed, run_dir, writer, workers)


if __name__ == "__main__":
    main()
