"""The notebook protocol's two stages as run and logged for one seed (see swap_notebook.py).

Stage 3 logs, at exposure e (the state after e steps; the notebook records 0-399, and the row
of the last exposure is one extra measurement after its final step):
- `<curve>/p`, `<curve>/n` with the NOTEBOOK's preference: P is the image of a pair that drove
  the unit more AT THE CENTRE before any exposure (cell 38), at every position. `swap` and
  `nonswap` are the 16 swap pairs at their swap and non-swap positions; `control` pools the
  control pairs' three positions, as the notebook's third panel does. swap_results and the
  W1-W4 verdicts read these.
- `notebook/delta_<curve>` and `..._sem`: the notebook's plotted value (cell 26), the mean of
  P − N over pairs and units and its standard error over pairs × units; `delta_centre` too.
- `notebook/p_set2`, `notebook/n_set2`: the response panel (cell 25), pair set 2 at its swap
  position only.
- `measured/<curve>/p|n`: the methods protocol's reading on the same responses, P fixed at the
  measured position (control pairs at one peripheral position each).
- `exposure/pull|push|decorr`: the dense layer's loss terms, the notebook's loss curves.
"""

import logging
import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neuroscience_project.lpl.convnet_train import EpochMeans
from neuroscience_project.lpl.data import (
    loader_generator,
    seed_data_loader_worker,
)
from neuroscience_project.lpl.image_data import pretrain_pairs
from neuroscience_project.lpl.rule import LayerLoss
from neuroscience_project.lpl.swap_canvas import ImagePairs, PairSets, Position
from neuroscience_project.lpl.swap_config import CurveName, Rule, Stage, SwapConfig
from neuroscience_project.lpl.swap_measure import (
    PairResponses,
    Preference,
    at_positions,
    curve_metrics,
    network_respond,
    pair_responses,
    position_invariance,
)
from neuroscience_project.lpl.swap_notebook import (
    SwapOutputs,
    dense_adam,
    dense_sgd,
    exposure_losses,
    exposure_update,
    layer_outputs,
    random_position_canvases,
    swap_canvases,
    two_view_loss,
)
from neuroscience_project.lpl.swap_train import DENSE_PREFIX, SwapNetwork, conv_map_in_chunks
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

NOTEBOOK_PREFIX = "notebook"
MEASURED_PREFIX = "measured"
EXPOSURE_PREFIX = "exposure"
ViewPairBatch = tuple[tuple[Tensor, Tensor], Tensor]


def view_pair_loader(
    config: SwapConfig, seed: int, num_workers: int
) -> DataLoader[tuple[tuple[Tensor, Tensor], int]]:
    """`data_module.train_dataloader()`: shuffled pairs of views of the pretraining images."""
    return DataLoader(
        pretrain_pairs(config.data.dataset, config.data.root),
        batch_size=config.dense.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_data_loader_worker,
        generator=loader_generator(seed),
    )


def dense_views_step(
    network: SwapNetwork,
    optimizer: torch.optim.Optimizer,
    views: tuple[Tensor, Tensor],
    config: SwapConfig,
    generator: torch.Generator,
) -> dict[str, float]:
    """One stage-2 step: both views at random positions, the conv blocks frozen."""
    chunk_size = config.dense.conv_batch_size
    outputs = []
    for view in views:
        canvases = random_position_canvases(view, config.canvas, generator)
        outputs.append(network.dense(conv_map_in_chunks(network.blocks, canvases, chunk_size)))
    layer_loss = two_view_loss(outputs[0], outputs[1], config.lpl_config(Rule.LPL))
    optimizer.zero_grad()
    layer_loss.total.backward()
    optimizer.step()
    return loss_values(layer_loss, DENSE_PREFIX)


def loss_values(layer_loss: LayerLoss, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}/pred": layer_loss.predictive.item(),
        f"{prefix}/hebb": layer_loss.hebbian.item(),
        f"{prefix}/decorr": layer_loss.decorrelation.item(),
        f"{prefix}/loss": layer_loss.total.item(),
    }


def train_dense_views_epoch(
    network: SwapNetwork,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader[tuple[tuple[Tensor, Tensor], int]],
    config: SwapConfig,
    generator: torch.Generator,
) -> EpochMeans:
    """One stage-2 epoch (or `max_steps_per_epoch` batches in a smoke run)."""
    device = next(network.dense.parameters()).device
    epoch_means = EpochMeans()
    for (first_view, second_view), _ in loader:
        views = (
            first_view.to(device, non_blocking=True),
            second_view.to(device, non_blocking=True),
        )
        step_values = dense_views_step(network, optimizer, views, config, generator)
        epoch_means.add(step_values, batch_size=first_view.shape[0])
        if epoch_means.steps == config.dense.max_steps_per_epoch:
            break
    return epoch_means


def train_notebook_dense(
    network: SwapNetwork,
    config: SwapConfig,
    seed: int,
    writer: MetricsWriter,
    workers: int,
    images: Tensor,
) -> None:
    """Stage 2 of the notebook; logs like the methods protocol's `train_dense`."""
    optimizer = dense_adam(network.dense, config)
    loader = view_pair_loader(config, seed, workers)
    generator = torch.Generator().manual_seed(seed)
    every = config.dense.invariance_every_epochs
    if every is not None:
        invariance = position_invariance(network, images, config.canvas)
        writer.log(0, seed=seed, stage=Stage.DENSE, epoch=0, **invariance)
    steps = 0
    for epoch in range(config.dense.epochs):
        epoch_means = train_dense_views_epoch(network, optimizer, loader, config, generator)
        steps += epoch_means.steps
        row = epoch_means.means()
        if every is not None and (epoch + 1) % every == 0:
            row.update(position_invariance(network, images, config.canvas))
        writer.log(steps, seed=seed, stage=Stage.DENSE, epoch=epoch + 1, **row)
        log.info("seed %d dense epoch %d/%d", seed, epoch + 1, config.dense.epochs)


def swap_pair_responses(outputs: SwapOutputs, pairs: ImagePairs) -> PairResponses:
    """The dense outputs of one exposure, keyed by canvas position instead of swap/non-swap."""
    swaps_at_x1 = torch.tensor([position is Position.X1 for position in pairs.swap_positions])
    at_x1 = swaps_at_x1.to(outputs.swap_first.device)[:, None]
    first = {
        Position.X1: torch.where(at_x1, outputs.swap_first, outputs.nonswap_first),
        Position.CENTRE: outputs.centre_first,
        Position.X2: torch.where(at_x1, outputs.nonswap_first, outputs.swap_first),
    }
    second = {
        Position.X1: torch.where(at_x1, outputs.swap_second, outputs.nonswap_second),
        Position.CENTRE: outputs.centre_second,
        Position.X2: torch.where(at_x1, outputs.nonswap_second, outputs.swap_second),
    }
    return PairResponses(first, second)


def preferred_and_not(
    preference: Preference, current: PairResponses, positions: list[Position]
) -> tuple[Tensor, Tensor]:
    """Responses to P and to N (pairs × units) at one position per pair."""
    first = at_positions(current.first, positions)
    second = at_positions(current.second, positions)
    preferred = torch.where(preference.first_is_preferred, first, second)
    not_preferred = torch.where(preference.first_is_preferred, second, first)
    return preferred, not_preferred


def everywhere(
    preference: Preference, current: PairResponses, pair_count: int
) -> tuple[Tensor, Tensor]:
    """P and N at all three positions, stacked: the notebook's control panel."""
    panels = [
        preferred_and_not(preference, current, [position] * pair_count) for position in Position
    ]
    return torch.cat([p for p, _ in panels]), torch.cat([n for _, n in panels])


@dataclass(frozen=True)
class Responses:
    """The dense outputs of the swap and of the control pairs at one exposure."""

    swap: PairResponses
    control: PairResponses

    def by_curve(self) -> dict[CurveName, PairResponses]:
        return {
            CurveName.SWAP: self.swap,
            CurveName.NONSWAP: self.swap,
            CurveName.CONTROL: self.control,
        }


@dataclass(frozen=True)
class Preferences:
    """P and N of every pair and unit, fixed before any exposure, under both conventions."""

    centre_swap: Preference
    centre_control: Preference
    measured: dict[CurveName, Preference]

    @staticmethod
    def initial(pairs: PairSets, responses: Responses) -> "Preferences":
        swap_centre = [Position.CENTRE] * len(pairs.swap)
        control_centre = [Position.CENTRE] * len(pairs.control)
        by_curve = responses.by_curve()
        measured = {
            c.name: Preference.initial(by_curve[c.name], c.positions) for c in pairs.curves()
        }
        return Preferences(
            Preference.initial(responses.swap, swap_centre),
            Preference.initial(responses.control, control_centre),
            measured,
        )


def notebook_reading(
    pairs: PairSets, responses: Responses, preferences: Preferences
) -> dict[str, float]:
    """`<curve>/p|n`, the notebook's deltas with their s.e.m., and its response panel."""
    swap = pairs.swap
    centred = preferences.centre_swap
    at_swap = preferred_and_not(centred, responses.swap, swap.swap_positions)
    panels = {
        CurveName.SWAP: at_swap,
        CurveName.NONSWAP: preferred_and_not(centred, responses.swap, swap.nonswap_positions()),
        CurveName.CONTROL: everywhere(
            preferences.centre_control, responses.control, len(pairs.control)
        ),
        "centre": preferred_and_not(centred, responses.swap, [Position.CENTRE] * len(swap)),
    }
    metrics: dict[str, float] = {}
    for name, (preferred, not_preferred) in panels.items():
        delta = preferred - not_preferred
        metrics[f"{NOTEBOOK_PREFIX}/delta_{name}"] = delta.mean().item()
        metrics[f"{NOTEBOOK_PREFIX}/delta_{name}_sem"] = delta.std().item() / math.sqrt(
            delta.numel()
        )
        if name != "centre":
            metrics[f"{name}/p"] = preferred.mean().item()
            metrics[f"{name}/n"] = not_preferred.mean().item()
    second_set = slice(len(swap) // 2, len(swap))
    metrics[f"{NOTEBOOK_PREFIX}/p_set2"] = at_swap[0][second_set].mean().item()
    metrics[f"{NOTEBOOK_PREFIX}/n_set2"] = at_swap[1][second_set].mean().item()
    return metrics


def exposure_row(
    pairs: PairSets, responses: Responses, preferences: Preferences, dense_loss: LayerLoss
) -> dict[str, float]:
    """Everything logged at one exposure: both readings and the dense layer's loss terms."""
    row = notebook_reading(pairs, responses, preferences)
    measured = curve_metrics(pairs.curves(), responses.by_curve(), preferences.measured)
    row.update({f"{MEASURED_PREFIX}/{name}": metric for name, metric in measured.items()})
    row[f"{EXPOSURE_PREFIX}/pull"] = dense_loss.predictive.item()
    row[f"{EXPOSURE_PREFIX}/push"] = dense_loss.hebbian.item()
    row[f"{EXPOSURE_PREFIX}/decorr"] = dense_loss.decorrelation.item()
    return row


def run_notebook_exposures(
    network: SwapNetwork,
    pairs: PairSets,
    config: SwapConfig,
    rule: Rule,
    writer: MetricsWriter,
    seed: int,
) -> None:
    """Stage 3 of the notebook for one rule (`pred_off`, not in the notebook, sets pull to 0)."""
    settings = config.swap
    lpl = config.lpl_config(rule)
    dense_optimizer = dense_sgd(network.dense, config)
    canvases = swap_canvases(pairs.swap, config.canvas)
    respond = network_respond(network)
    preferences = None
    for exposure in range(settings.exposures + 1):
        layers = layer_outputs(network, canvases)
        losses = exposure_losses(layers, lpl)
        is_last = exposure == settings.exposures
        if exposure % settings.measure_every == 0 or is_last:
            swap_now = swap_pair_responses(SwapOutputs.split(layers[-1].detach()), pairs.swap)
            control_now = pair_responses(respond, pairs.control, config.canvas)
            responses = Responses(swap_now, control_now)
            if preferences is None:
                preferences = Preferences.initial(pairs, responses)
            row = exposure_row(pairs, responses, preferences, losses[-1])
            writer.log(exposure, seed=seed, stage=Stage.SWAP, rule=rule, **row)
        if not is_last:
            exposure_update(network, dense_optimizer, losses)
