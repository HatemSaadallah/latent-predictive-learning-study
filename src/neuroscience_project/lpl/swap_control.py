"""Positive control for the swap pipeline: does it find the paper's effect when it should?

Post hoc (decision log 2026-12-06), started by `research/experiments/swap/run.sh control`.
Runs stage 3 with the real pretrained conv blocks, pairs, LPL loss and selectivity code, but
with the conv blocks frozen (their fine-tuning rate, 1e-7, is negligible next to the dense
layer's 0.02), so the conv maps are computed once and it runs on a CPU. Three dense layers:
- `tied_lpl`: one weight block shared by all 13 canvas rows, so the output is position-invariant
  by construction. If the code is right, LPL lowers selectivity at the swap position.
- `tied_pred_off`: the same with the predictive term off; nothing links P at X_swap to N at Xc,
  so no swap-specific drop.
- `trained_lpl`: the stage-2 dense layer of a real run; it should repeat that run's result.
Writes `controls.json` (per variant: invariance metrics and normalised selectivity curves) and
the usual run records into `$RLAB_RUN_DIR`.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from torch import Tensor, nn

from neuroscience_project.lpl.run_setup import seed_everything, start_run
from neuroscience_project.lpl.swap_canvas import (
    PairSets,
    Position,
    exposure_transitions,
    first_images,
    load_pairs,
    validation_images,
)
from neuroscience_project.lpl.swap_config import (
    CurveName,
    Protocol,
    Rule,
    SwapConfig,
    load_swap_config,
)
from neuroscience_project.lpl.swap_measure import (
    PairResponses,
    Preference,
    curve_metrics,
    invariance_metrics,
    pair_responses,
    position_outputs,
)
from neuroscience_project.lpl.swap_results import SeedCurve
from neuroscience_project.lpl.swap_train import conv_map, dense_step, load_swap_network

log = logging.getLogger(__name__)

RESULT_FILE_NAME = "controls.json"
MAP_BATCH_SIZE = 32


@dataclass(frozen=True)
class ControlVariant:
    name: str
    tied: bool
    rule: Rule


VARIANTS = (
    ControlVariant("tied_lpl", tied=True, rule=Rule.LPL),
    ControlVariant("tied_pred_off", tied=True, rule=Rule.PRED_OFF),
    ControlVariant("trained_lpl", tied=False, rule=Rule.LPL),
)


@dataclass(frozen=True)
class FrozenMaps:
    """Conv maps computed once: every curve's pairs, the exposure transitions, the W5 images."""

    curves: dict[CurveName, PairResponses]
    transitions: tuple[Tensor, Tensor]
    invariance: dict[Position, Tensor]


def frozen_maps(
    blocks: nn.ModuleList, pairs: PairSets, images: Tensor, config: SwapConfig
) -> FrozenMaps:
    def maps_of(canvases: Tensor) -> Tensor:
        return torch.cat([conv_map(blocks, chunk) for chunk in canvases.split(MAP_BATCH_SIZE)])

    curves = {c.name: pair_responses(maps_of, c.pairs, config.canvas) for c in pairs.curves()}
    before, after = exposure_transitions(pairs.swap, config.canvas)
    outputs = position_outputs(maps_of, images, config.canvas)
    return FrozenMaps(curves, (maps_of(before), maps_of(after)), outputs)


def tie_rows(dense: nn.Linear, slots: int) -> None:
    """Copy row 0's weights to every canvas row: the same response wherever the object is."""
    with torch.no_grad():
        per_row = dense.weight.view(dense.out_features, -1, slots)
        per_row[:] = per_row[:, :, :1]


def selectivity_curves(
    dense: nn.Linear, pairs: PairSets, maps: FrozenMaps, config: SwapConfig, rule: Rule
) -> dict[CurveName, list[float]]:
    """Normalised P − N of every curve at exposure 0 and every `measure_every` exposures."""
    settings = config.swap
    optimizer = torch.optim.SGD(dense.parameters(), lr=settings.dense_learning_rate)
    curves = pairs.curves()
    initial = {name: responses.mapped(dense) for name, responses in maps.curves.items()}
    preferences = {c.name: Preference.initial(initial[c.name], c.positions) for c in curves}
    rows = []
    for exposure in range(settings.exposures + 1):
        if exposure > 0:
            dense_step(dense, optimizer, maps.transitions, config.lpl_config(rule), "control")
        if exposure % settings.measure_every == 0 or exposure == settings.exposures:
            current = {name: responses.mapped(dense) for name, responses in maps.curves.items()}
            rows.append(curve_metrics(curves, current, preferences))
    exposures = numpy.arange(len(rows))
    return {
        curve: SeedCurve(
            exposures,
            numpy.array([row[f"{curve}/p"] for row in rows]),
            numpy.array([row[f"{curve}/n"] for row in rows]),
        )
        .selectivity()
        .tolist()
        for curve in CurveName
    }


def run_variant(
    variant: ControlVariant,
    trained: dict[str, Tensor],
    pairs: PairSets,
    maps: FrozenMaps,
    config: SwapConfig,
) -> dict[str, object]:
    dense = nn.Linear(trained["weight"].shape[1], trained["weight"].shape[0], bias=False)
    dense.load_state_dict(trained)
    if variant.tied:
        tie_rows(dense, config.canvas.slots)
    with torch.no_grad():
        outputs = {position: dense(value) for position, value in maps.invariance.items()}
    invariance = invariance_metrics(outputs)
    selectivity = selectivity_curves(dense, pairs, maps, config, variant.rule)
    ends = {curve: round(values[-1], 3) for curve, values in selectivity.items()}
    log.info("%s: %s, selectivity at the end %s", variant.name, invariance, ends)
    return {"invariance": invariance, "selectivity": selectivity}


def main() -> None:
    parser = argparse.ArgumentParser(description="Positive control for the swap pipeline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dense", type=Path, required=True, help="a stage-2 dense checkpoint")
    parser.add_argument("--invariance-images", type=int, default=200)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_swap_config(args.config)
    if config.protocol is not Protocol.METHODS:
        raise ValueError(
            f"the positive control is written for protocol methods, not {config.protocol}"
        )
    run_dir = start_run(args.config, config, (config.pretrain_config, args.dense))
    device = torch.device("cpu")
    seed_everything(args.seed)
    network = load_swap_network(config, args.seed, device)
    validation = validation_images(config)
    pairs = load_pairs(validation, config.swap, args.seed, device)
    images = first_images(validation, args.invariance_images, device)
    maps = frozen_maps(network.blocks, pairs, images, config)
    trained = torch.load(args.dense, map_location=device, weights_only=True)
    results = {v.name: run_variant(v, trained, pairs, maps, config) for v in VARIANTS}
    record = {"seed": args.seed, "dense": str(args.dense), **results}
    (run_dir / RESULT_FILE_NAME).write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
