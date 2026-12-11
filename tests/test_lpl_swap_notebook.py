"""The notebook protocol of swap stages 2 and 3 against the authors' notebook formulas."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

from neuroscience_project.lpl.convnet import VGG11_CHANNELS, vgg11_blocks
from neuroscience_project.lpl.convnet_train import Network, build_optimizer
from neuroscience_project.lpl.data import LabelledImages
from neuroscience_project.lpl.swap_canvas import ImagePairs, PairSets, Position, place_at
from neuroscience_project.lpl.swap_config import (
    CanvasSettings,
    CurveName,
    Rule,
    SwapConfig,
    load_swap_config,
)
from neuroscience_project.lpl.swap_measure import PairResponses
from neuroscience_project.lpl.swap_notebook import (
    SwapOutputs,
    dense_adam,
    dense_sgd,
    exposure_losses,
    exposure_update,
    layer_outputs,
    notebook_pairs,
    random_position_canvases,
    swap_canvases,
    two_view_loss,
)
from neuroscience_project.lpl.swap_notebook_stages import (
    Preferences,
    Responses,
    notebook_reading,
    run_notebook_exposures,
    train_dense_views_epoch,
)
from neuroscience_project.lpl.swap_results import swap_curves
from neuroscience_project.lpl.swap_run import run_exposures
from neuroscience_project.lpl.swap_train import SwapNetwork, train_dense_epoch
from neuroscience_project.tracking import MetricsWriter

METHODS_PATH = Path("research/experiments/swap/config.yaml")
NOTEBOOK_PATH = Path("research/experiments/swap/config-notebook.yaml")
SMALL_CANVAS = CanvasSettings(slots=3, x1_slot=0, centre_slot=1, x2_slot=2)
UNITS = 16
SIDE = 32
# The methods protocol on the fixed case of `_methods_case`, computed with the code of commit
# 028c500 (before the notebook protocol existed).
METHODS_AT_HEAD = {
    "dense/loss": 9.209510326385498,
    "dense/pred": 5.075266358289809e-07,
    "swap/p": 2.8899056911468506,
    "swap/n": 2.8128435611724854,
    "nonswap/p": 3.232941150665283,
    "control/n": 2.913297653198242,
    "exposure/loss": 7.54473876953125,
    "exposure/conv_loss_l8": 7.244691371917725,
}


def _images(count: int, seed: int) -> Tensor:
    return torch.randn(count, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(seed))


def _outputs(rows: int, seed: int, units: int = UNITS) -> Tensor:
    return torch.randn(rows, units, generator=torch.Generator().manual_seed(seed))


class NumberedImages(LabelledImages[Tensor]):
    """Image k is filled with the value k, so its place in a pair set can be read back."""

    def __init__(self, count: int) -> None:
        self.labels = [0] * count

    def __getitem__(self, position: int) -> tuple[Tensor, int]:
        return torch.full((3, SIDE, SIDE), float(position)), 0


class FixedViews(Dataset[tuple[Tensor, int]]):
    def __init__(self) -> None:
        self.images = _images(8, seed=3)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, position: int) -> tuple[Tensor, int]:
        return self.images[position], 0


class FixedViewPairs(Dataset[tuple[tuple[Tensor, Tensor], int]]):
    def __init__(self) -> None:
        self.first = _images(8, seed=3)
        self.second = _images(8, seed=4)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, position: int) -> tuple[tuple[Tensor, Tensor], int]:
        return (self.first[position], self.second[position]), 0


def _config(path: Path) -> SwapConfig:
    raw = load_swap_config(path).model_dump()
    raw.update(device="cpu")
    raw["canvas"] = SMALL_CANVAS.model_dump()
    raw["dense"].update(batch_size=4, output_units=UNITS)
    raw["swap"].update(swap_pairs=2, control_pairs=2, exposures=2, measure_every=1)
    return SwapConfig.model_validate(raw)


def _network(config: SwapConfig) -> SwapNetwork:
    torch.manual_seed(0)
    blocks = vgg11_blocks(conv_bias=False)
    conv_optimizer = build_optimizer(Network(blocks, None), config.pretraining().training)
    map_units = VGG11_CHANNELS[-1] * config.canvas.slots
    dense = nn.Linear(map_units, UNITS, bias=config.protocol.dense_has_bias)
    return SwapNetwork(blocks, conv_optimizer, dense)


def _pair_sets() -> PairSets:
    positions = [Position.X1, Position.X2]
    return PairSets(
        ImagePairs(_images(2, seed=4), _images(2, seed=5), positions),
        ImagePairs(_images(2, seed=6), _images(2, seed=7), positions),
    )


def _rows(path: Path) -> list[dict[str, float | str]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _notebook_hebbian_loss(a: Tensor) -> Tensor:
    """Cell 17 `hebbian_loss`, as written there."""
    a_center = a.mean(dim=0).detach()
    variance = ((a - a_center) ** 2).sum(dim=0) / (a.shape[0] - 1)
    return -torch.log(variance + 1e-4).mean()


def _notebook_decorr_loss(a: Tensor) -> Tensor:
    """Cell 17 `decorr_loss`, as written there."""
    a_centered = a - a.mean(dim=0).detach()
    cov = torch.einsum("ij,ik->jk", a_centered, a_centered).fill_diagonal_(0) / (a.shape[0] - 1)
    return torch.sum(cov**2) / (cov.shape[0] ** 2 - cov.shape[0])


def _notebook_exposure_loss(z: dict[str, Tensor]) -> Tensor:
    """One layer's term of `total_loss` in cell 19 `dicarlo_protocol` (coefficients 1, 1, 10)."""
    mse = functional.mse_loss
    pull_loss = (
        mse(z["P1"].detach(), z["P1_nonswap"])
        + mse(z["P1"].detach(), z["N1_swap"])
        + mse(z["N1"].detach(), z["N1_nonswap"])
        + mse(z["N1"].detach(), z["P1_swap"])
        + mse(z["P2"].detach(), z["P2_nonswap"])
        + mse(z["P2"].detach(), z["N2_swap"])
        + mse(z["N2"].detach(), z["N2_nonswap"])
        + mse(z["N2"].detach(), z["P2_swap"])
    ) / 8
    order = ["P1", "N1", "P2", "N2"]
    names = order + [f"{name}_nonswap" for name in order] + [f"{name}_swap" for name in order]
    zs_all = torch.cat([z[name] for name in names], dim=0).squeeze()
    return pull_loss + _notebook_hebbian_loss(zs_all) + 10.0 * _notebook_decorr_loss(zs_all)


def test_stage_two_puts_every_image_at_one_of_the_three_positions() -> None:
    images = _images(60, seed=0)
    canvases = random_position_canvases(images, SMALL_CANVAS, torch.Generator().manual_seed(0))
    at_position = [place_at(images, position, SMALL_CANVAS) for position in Position]
    matches = torch.stack(
        [(canvases == placed).flatten(start_dim=1).all(dim=1) for placed in at_position]
    )
    assert torch.equal(matches.sum(dim=0), torch.ones(60, dtype=torch.long))
    assert matches.sum(dim=1).min() >= 10


def test_stage_two_places_the_two_views_independently() -> None:
    images = _images(60, seed=0)
    generator = torch.Generator().manual_seed(0)
    first = random_position_canvases(images, SMALL_CANVAS, generator)
    second = random_position_canvases(images, SMALL_CANVAS, generator)
    same_position = (first == second).flatten(start_dim=1).all(dim=1)
    assert 5 <= same_position.sum() <= 35


def test_stage_two_loss_is_the_notebooks_formula() -> None:
    first = _outputs(12, seed=0)
    second = _outputs(12, seed=1)
    lpl = load_swap_config(NOTEBOOK_PATH).lpl_config(Rule.LPL)
    zs_all = torch.cat([first, second], dim=0).squeeze()
    expected = (
        1.0 * functional.mse_loss(first, second)
        + 1.0 * _notebook_hebbian_loss(zs_all)
        + 10.0 * _notebook_decorr_loss(zs_all)
    )
    assert two_view_loss(first, second, lpl).total.item() == pytest.approx(
        expected.item(), rel=1e-5
    )


def test_stage_three_loss_is_the_notebooks_formula() -> None:
    names = ["P1", "N1", "P2", "N2"]
    groups = [*names, *[f"{n}_nonswap" for n in names], *[f"{n}_swap" for n in names]]
    z = {name: _outputs(8, seed) for seed, name in enumerate(groups)}
    ours = SwapOutputs(
        centre_first=torch.cat([z["P1"], z["P2"]]),
        centre_second=torch.cat([z["N1"], z["N2"]]),
        nonswap_first=torch.cat([z["P1_nonswap"], z["P2_nonswap"]]),
        nonswap_second=torch.cat([z["N1_nonswap"], z["N2_nonswap"]]),
        swap_first=torch.cat([z["P1_swap"], z["P2_swap"]]),
        swap_second=torch.cat([z["N1_swap"], z["N2_swap"]]),
    )
    stacked = torch.cat(
        [
            ours.centre_first,
            ours.centre_second,
            ours.nonswap_first,
            ours.nonswap_second,
            ours.swap_first,
            ours.swap_second,
        ]
    )
    lpl = load_swap_config(NOTEBOOK_PATH).lpl_config(Rule.LPL)
    layer_loss = exposure_losses([stacked], lpl)[0]
    assert layer_loss.total.item() == pytest.approx(_notebook_exposure_loss(z).item(), rel=1e-5)


def test_stage_three_pull_treats_the_centre_response_as_a_constant_target() -> None:
    stacked = _outputs(12, seed=0).requires_grad_()
    lpl = load_swap_config(NOTEBOOK_PATH).lpl_config(Rule.LPL)
    exposure_losses([stacked], lpl)[0].predictive.backward()
    gradient = stacked.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[:4]) == 0
    assert torch.count_nonzero(gradient[4:]) == gradient[4:].numel()


def test_notebook_pairs_cut_consecutive_images_into_p1_n1_p2_n2_pc_nc() -> None:
    raw = _config(NOTEBOOK_PATH).model_dump()
    raw["swap"].update(swap_pairs=4, control_pairs=2)
    raw["notebook"]["first_image"] = 10
    pairs = notebook_pairs(NumberedImages(30), SwapConfig.model_validate(raw), torch.device("cpu"))
    assert pairs.swap.first[:, 0, 0, 0].tolist() == [10, 11, 14, 15]
    assert pairs.swap.second[:, 0, 0, 0].tolist() == [12, 13, 16, 17]
    assert pairs.swap.swap_positions == [Position.X1, Position.X1, Position.X2, Position.X2]
    assert pairs.control.first[:, 0, 0, 0].tolist() == [18, 19]
    assert pairs.control.second[:, 0, 0, 0].tolist() == [20, 21]


def test_notebook_pairs_refuse_a_split_that_is_too_short() -> None:
    config = _config(NOTEBOOK_PATH)
    with pytest.raises(ValueError, match="asked of a split"):
        notebook_pairs(NumberedImages(100), config, torch.device("cpu"))


def test_every_swap_pair_is_shown_at_centre_nonswap_and_swap_position() -> None:
    pairs = _pair_sets().swap
    groups = SwapOutputs.split(swap_canvases(pairs, SMALL_CANVAS))
    first_pair = pairs.first[:1]
    second_pair = pairs.first[1:]
    assert torch.equal(groups.centre_first, place_at(pairs.first, Position.CENTRE, SMALL_CANVAS))
    assert torch.equal(groups.centre_second, place_at(pairs.second, Position.CENTRE, SMALL_CANVAS))
    assert torch.equal(groups.swap_first[:1], place_at(first_pair, Position.X1, SMALL_CANVAS))
    assert torch.equal(groups.nonswap_first[:1], place_at(first_pair, Position.X2, SMALL_CANVAS))
    assert torch.equal(groups.swap_first[1:], place_at(second_pair, Position.X2, SMALL_CANVAS))
    assert torch.equal(groups.nonswap_first[1:], place_at(second_pair, Position.X1, SMALL_CANVAS))


def test_preference_is_fixed_by_the_centre_response_at_every_position() -> None:
    centre_prefers_first = {
        Position.X1: torch.tensor([[1.0, 1.0]]),
        Position.CENTRE: torch.tensor([[5.0, 5.0]]),
        Position.X2: torch.tensor([[4.0, 4.0]]),
    }
    second = {position: torch.tensor([[3.0, 3.0]]) for position in Position}
    swap = PairResponses(centre_prefers_first, second)
    pairs = PairSets(
        ImagePairs(_images(1, 0), _images(1, 1), [Position.X1]),
        ImagePairs(_images(1, 2), _images(1, 3), [Position.X1]),
    )
    responses = Responses(swap, swap)
    preferences = Preferences.initial(pairs, responses)
    reading = notebook_reading(pairs, responses, preferences)
    # At the swap position X1 the first image drives the unit less (1 < 3), but the notebook's
    # P is the centre-preferred first image, so its selectivity there starts negative.
    assert (reading["swap/p"], reading["swap/n"]) == (1.0, 3.0)
    assert reading["notebook/delta_swap"] == -2.0
    assert reading["notebook/delta_nonswap"] == 1.0
    assert not preferences.measured[CurveName.SWAP].first_is_preferred.any()
    assert preferences.measured[CurveName.NONSWAP].first_is_preferred.all()


def test_notebook_delta_and_error_are_its_plot_quantities() -> None:
    generator = torch.Generator().manual_seed(0)
    first = {position: torch.rand(4, UNITS, generator=generator) for position in Position}
    second = {position: torch.rand(4, UNITS, generator=generator) for position in Position}
    positions = [Position.X1, Position.X1, Position.X2, Position.X2]
    pairs = PairSets(
        ImagePairs(_images(4, 0), _images(4, 1), positions),
        ImagePairs(_images(4, 2), _images(4, 3), positions),
    )
    responses = Responses(PairResponses(first, second), PairResponses(first, second))
    reading = notebook_reading(pairs, responses, Preferences.initial(pairs, responses))
    # Cells 38 and 19: the sign of P − N flips where the centre response prefers image b;
    # cell 26: mean over pairs and units, std / sqrt(units × pairs).
    flipped = first[Position.CENTRE] < second[Position.CENTRE]
    swap_rows = [first[p][k] - second[p][k] for k, p in enumerate(positions)]
    delta = torch.stack(swap_rows)
    delta[flipped] = -delta[flipped]
    expected_error = delta.reshape(-1).std() / np.sqrt(delta.shape[-1] * delta.shape[-2])
    assert reading["notebook/delta_swap"] == pytest.approx(delta.mean().item(), rel=1e-5)
    assert reading["notebook/delta_swap_sem"] == pytest.approx(expected_error.item(), rel=1e-5)
    assert reading["swap/p"] - reading["swap/n"] == pytest.approx(delta.mean().item(), rel=1e-4)


def test_each_layers_loss_reaches_only_its_own_parameters() -> None:
    config = _config(NOTEBOOK_PATH)
    network = _network(config)
    layers = layer_outputs(network, swap_canvases(_pair_sets().swap, config.canvas))
    assert [layer.shape[1] for layer in layers] == [*VGG11_CHANNELS, UNITS]
    layers[-1].sum().backward()
    assert all(parameter.grad is None for parameter in network.blocks.parameters())
    assert network.dense.weight.grad is not None


def test_one_exposure_updates_the_dense_layer_its_bias_and_the_conv_blocks() -> None:
    config = _config(NOTEBOOK_PATH)
    network = _network(config)
    before = [parameter.detach().clone() for parameter in network.blocks.parameters()]
    dense_before = (network.dense.weight.detach().clone(), network.dense.bias.detach().clone())
    layers = layer_outputs(network, swap_canvases(_pair_sets().swap, config.canvas))
    losses = exposure_losses(layers, config.lpl_config(Rule.LPL))
    exposure_update(network, dense_sgd(network.dense, config), losses)
    moved = [
        not torch.equal(old, new)
        for old, new in zip(before, network.blocks.parameters(), strict=True)
    ]
    assert all(moved)
    assert not torch.equal(network.dense.weight, dense_before[0])
    assert not torch.equal(network.dense.bias, dense_before[1])


def test_methods_protocol_gives_the_numbers_it_gave_before_the_notebook_protocol(
    tmp_path: Path,
) -> None:
    config = _config(METHODS_PATH)
    network = _network(config)
    optimizer = torch.optim.SGD(network.dense.parameters(), lr=config.dense.learning_rate)
    loader = DataLoader(FixedViews(), batch_size=4)
    generator = torch.Generator().manual_seed(0)
    dense_means = train_dense_epoch(network, optimizer, loader, config, generator).means()
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricsWriter(metrics_path) as writer:
        run_exposures(network, _pair_sets(), config, Rule.LPL, writer, 0)
    measured = {**dense_means, **_rows(metrics_path)[-1]}
    for name, at_head in METHODS_AT_HEAD.items():
        # Cross-CPU / PyTorch-version BLAS rounding drifts up to ~3e-4 on swap/p.
        assert measured[name] == pytest.approx(at_head, rel=1e-3), name


def test_tiny_notebook_run_logs_both_readings_at_every_exposure(tmp_path: Path) -> None:
    raw = _config(NOTEBOOK_PATH).model_dump()
    raw["swap"].update(exposures=3, measure_every=2)
    config = SwapConfig.model_validate(raw)
    network = _network(config)
    dense_before = network.dense.weight.detach().clone()
    loader = DataLoader(FixedViewPairs(), batch_size=4)
    generator = torch.Generator().manual_seed(0)
    optimizer = dense_adam(network.dense, config)
    epoch_means = train_dense_views_epoch(network, optimizer, loader, config, generator)
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricsWriter(metrics_path) as writer:
        for rule in Rule:
            run_notebook_exposures(network, _pair_sets(), config, rule, writer, 0)
    rows = _rows(metrics_path)
    curves = swap_curves(rows)
    assert epoch_means.steps == 2
    assert not torch.equal(network.dense.weight, dense_before)
    assert [(row["rule"], row["step"]) for row in rows] == [
        (rule, step) for rule in ("lpl", "pred_off") for step in (0, 2, 3)
    ]
    assert set(rows[0]) >= {
        "swap/p",
        "control/n",
        "notebook/delta_swap",
        "notebook/delta_control_sem",
        "notebook/delta_centre",
        "notebook/p_set2",
        "measured/swap/p",
        "measured/control/n",
        "exposure/pull",
    }
    assert len(curves) == 6
    assert curves[(Rule.LPL, CurveName.SWAP, 0)].exposures.tolist() == [0, 2, 3]
    initial = [row for row in rows if row["step"] == 0]
    assert all(float(row["measured/swap/p"]) >= float(row["measured/swap/n"]) for row in initial)
