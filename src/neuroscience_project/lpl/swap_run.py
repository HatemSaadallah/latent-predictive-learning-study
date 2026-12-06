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
`protocol: notebook` runs both stages as the authors' notebook does instead (swap_notebook.py,
swap_notebook_stages.py); its swap rows hold the same `<curve>/p|n` keys and more.
"""

import argparse
import logging
from pathlib import Path

import torch
from torch import Tensor

from neuroscience_project.lpl.run_setup import (
    CHECKPOINT_DIR_NAME,
    resolve_device,
    seed_everything,
    start_run,
)
from neuroscience_project.lpl.swap_canvas import (
    Curve,
    PairSets,
    exposure_transitions,
    first_images,
    load_pairs,
    validation_images,
)
from neuroscience_project.lpl.swap_config import (
    CurveName,
    Protocol,
    Rule,
    Stage,
    SwapConfig,
    load_swap_config,
)
from neuroscience_project.lpl.swap_measure import (
    PairResponses,
    Preference,
    curve_metrics,
    network_respond,
    pair_responses,
    position_invariance,
)
from neuroscience_project.lpl.swap_notebook import notebook_pairs
from neuroscience_project.lpl.swap_notebook_stages import (
    run_notebook_exposures,
    train_notebook_dense,
)
from neuroscience_project.lpl.swap_train import (
    SwapNetwork,
    dense_loader,
    exposure_step,
    load_swap_network,
    train_dense_epoch,
)
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)


def train_dense(
    network: SwapNetwork,
    config: SwapConfig,
    seed: int,
    writer: MetricsWriter,
    workers: int,
    images: Tensor,
) -> None:
    """Stage 2: the dense layer on saccade pairs, conv blocks frozen."""
    optimizer = torch.optim.SGD(network.dense.parameters(), lr=config.dense.learning_rate)
    loader = dense_loader(config, seed, workers)
    generator = torch.Generator().manual_seed(seed)
    every = config.dense.invariance_every_epochs
    if every is not None:
        writer.log(
            0,
            seed=seed,
            stage=Stage.DENSE,
            epoch=0,
            **position_invariance(network, images, config.canvas),
        )
    steps = 0
    for epoch in range(config.dense.epochs):
        epoch_means = train_dense_epoch(network, optimizer, loader, config, generator)
        steps += epoch_means.steps
        row = epoch_means.means()
        if every is not None and (epoch + 1) % every == 0:
            row.update(position_invariance(network, images, config.canvas))
        writer.log(steps, seed=seed, stage=Stage.DENSE, epoch=epoch + 1, **row)
        log.info("seed %d dense epoch %d/%d", seed, epoch + 1, config.dense.epochs)


def measure(
    network: SwapNetwork, curves: list[Curve], config: SwapConfig
) -> dict[CurveName, PairResponses]:
    respond = network_respond(network)
    return {curve.name: pair_responses(respond, curve.pairs, config.canvas) for curve in curves}


def run_exposures(
    network: SwapNetwork,
    pairs: PairSets,
    config: SwapConfig,
    rule: Rule,
    writer: MetricsWriter,
    seed: int,
) -> None:
    """Stage 3 for one rule, logging P and N of every curve on the measurement schedule."""
    settings = config.swap
    lpl = config.lpl_config(rule)
    dense_optimizer = torch.optim.SGD(network.dense.parameters(), lr=settings.dense_learning_rate)
    transitions = exposure_transitions(pairs.swap, config.canvas)
    curves = pairs.curves()
    initial = measure(network, curves, config)
    preferences = {c.name: Preference.initial(initial[c.name], c.positions) for c in curves}
    initial_metrics = curve_metrics(curves, initial, preferences)
    writer.log(0, seed=seed, stage=Stage.SWAP, rule=rule, **initial_metrics)
    for exposure in range(1, settings.exposures + 1):
        step_values = exposure_step(network, dense_optimizer, transitions, lpl)
        if exposure % settings.measure_every == 0 or exposure == settings.exposures:
            current = measure(network, curves, config)
            metrics = curve_metrics(curves, current, preferences)
            writer.log(exposure, seed=seed, stage=Stage.SWAP, rule=rule, **metrics, **step_values)


def run_seed(
    config: SwapConfig, seed: int, run_dir: Path, writer: MetricsWriter, workers: int
) -> None:
    device = resolve_device(config.device)
    seed_everything(seed)
    network = load_swap_network(config, seed, device)
    validation = validation_images(config)
    images = first_images(validation, config.dense.invariance_images, device)
    notebook = config.protocol is Protocol.NOTEBOOK
    train_stage_two = train_notebook_dense if notebook else train_dense
    train_stage_two(network, config, seed, writer, workers, images)
    dense_state = network.dense.state_dict()
    dense_path = run_dir / CHECKPOINT_DIR_NAME / f"dense-seed{seed}.pt"
    dense_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dense_state, dense_path)
    invariance = position_invariance(network, images, config.canvas)
    writer.log(0, seed=seed, stage=Stage.INVARIANCE, **invariance)
    if notebook:
        pairs = notebook_pairs(validation, config, device)
    else:
        pairs = load_pairs(validation, config.swap, seed, device)
    expose = run_notebook_exposures if notebook else run_exposures
    for rule in Rule:
        # Each rule starts from the stage-2 state: stage-1 conv blocks and Adam, trained dense.
        fresh = load_swap_network(config, seed, device)
        fresh.dense.load_state_dict(dense_state)
        expose(fresh, pairs, config, rule, writer, seed)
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
    run_dir = start_run(args.config, config, (config.pretrain_config,))
    with MetricsWriter() as writer:
        for seed in config.seeds:
            run_seed(config, seed, run_dir, writer, workers)


if __name__ == "__main__":
    main()
