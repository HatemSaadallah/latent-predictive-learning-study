import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional

from neuroscience_project.lpl.convnet import (
    VGG11_CHANNELS,
    Condition,
    LearningRateSchedule,
    classifier_heads,
    parameter_groups,
    supervised_step,
    vgg11_blocks,
)
from neuroscience_project.lpl.convnet_config import load_convnet_config
from neuroscience_project.lpl.convnet_train import (
    EpochMeans,
    Network,
    build_network,
    build_optimizer,
    save_checkpoint,
    train_epoch,
    train_step,
)
from neuroscience_project.lpl.rule import Ablation, layer_local_forward, lpl_layer_loss

CONFIG_PATH = Path("research/experiments/convnet/config.yaml")
# Conv weights plus biases of the eight VGG-11 blocks.
VGG11_PARAMETER_COUNT = 9_220_480


def _views(batch_size: int, seed: int) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    first = torch.randn(batch_size, 3, 32, 32, generator=generator)
    second = first + 0.1 * torch.randn(batch_size, 3, 32, 32, generator=generator)
    return first, second


def test_vgg11_blocks_have_paper_channels_and_map_sizes() -> None:
    blocks = vgg11_blocks()
    hidden = torch.zeros(2, 3, 32, 32)
    shapes = []
    for block in blocks:
        hidden = block(hidden)
        shapes.append(tuple(hidden.shape[1:]))
    map_sizes = (16, 8, 8, 4, 4, 2, 2, 1)
    expected = [
        (channels, size, size) for channels, size in zip(VGG11_CHANNELS, map_sizes, strict=True)
    ]
    assert shapes == expected


def test_vgg11_blocks_have_the_paper_parameter_count() -> None:
    parameter_count = sum(parameter.numel() for parameter in vgg11_blocks().parameters())
    assert parameter_count == VGG11_PARAMETER_COUNT


def test_parameter_groups_exempt_only_biases_from_weight_decay() -> None:
    blocks = vgg11_blocks()
    decayed, not_decayed = parameter_groups([blocks])
    assert "weight_decay" not in decayed
    assert not_decayed["weight_decay"] == 0.0
    decayed_parameters = decayed["params"]
    not_decayed_parameters = not_decayed["params"]
    assert isinstance(decayed_parameters, list)
    assert isinstance(not_decayed_parameters, list)
    assert all(parameter.dim() == 4 for parameter in decayed_parameters)
    assert all(parameter.dim() == 1 for parameter in not_decayed_parameters)
    assert len(decayed_parameters) + len(not_decayed_parameters) == 16


def test_schedule_warms_up_linearly_from_the_start_rate() -> None:
    schedule = LearningRateSchedule(1e-3, 0.0, 1e-6, warmup_epochs=10, max_epochs=800)
    assert schedule.at_epoch(0) == 0.0
    assert schedule.at_epoch(3) == pytest.approx(3e-3 / 9)
    assert schedule.at_epoch(9) == pytest.approx(1e-3)


def test_schedule_follows_the_pl_bolts_cosine_after_warmup() -> None:
    schedule = LearningRateSchedule(1e-3, 0.0, 1e-6, warmup_epochs=10, max_epochs=800)
    assert schedule.at_epoch(10) == pytest.approx(1e-3)
    assert schedule.at_epoch(405) == pytest.approx((1e-3 + 1e-6) / 2)
    last = 1e-6 + (1e-3 - 1e-6) * (1 + math.cos(math.pi * 789 / 790)) / 2
    assert schedule.at_epoch(799) == pytest.approx(last)


def test_schedule_rejects_epochs_outside_the_run() -> None:
    schedule = LearningRateSchedule(1e-3, 0.0, 1e-6, warmup_epochs=10, max_epochs=20)
    with pytest.raises(ValueError, match="outside"):
        schedule.at_epoch(20)


def test_shuffled_condition_uses_full_lpl_coefficients() -> None:
    assert Condition.LPL_SHUFFLED.ablation() is Ablation.LPL
    assert Condition.LPL_SHUFFLED.shuffles_positives


def test_baseline_conditions_have_no_lpl_loss() -> None:
    baselines = (
        Condition.SUPERVISED,
        Condition.SUPERVISED_E2E,
        Condition.CONTRASTIVE,
        Condition.RANDOM_INIT,
        Condition.PIXELS,
    )
    for condition in baselines:
        assert condition.ablation() is None


@pytest.mark.parametrize("condition", [Condition.LPL_E2E, Condition.SUPERVISED_E2E])
def test_end_to_end_step_backpropagates_only_the_block_eight_loss(condition: Condition) -> None:
    config = load_convnet_config(CONFIG_PATH).with_overrides(condition, seeds=[0])
    torch.manual_seed(0)
    device = torch.device("cpu")
    network = build_network(condition, device)
    optimizer = torch.optim.SGD(parameter_groups(network.modules()), lr=0.0)
    views = _views(4, seed=1)
    labels = torch.arange(4)

    values = train_step(network, optimizer, (views, labels), config, device)
    first_conv_weight = next(network.blocks[0].parameters())
    gradient = first_conv_weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient)
    optimizer.zero_grad()

    encoder = nn.Sequential(*network.blocks)
    first = encoder(views[0]).mean(dim=(2, 3))
    second = encoder(views[1]).mean(dim=(2, 3))
    if condition.uses_labels:
        assert network.heads is not None and len(network.heads) == 1
        head = network.heads[0]
        expected = 0.5 * (
            functional.cross_entropy(head(first), labels)
            + functional.cross_entropy(head(second), labels)
        )
        assert set(values) == {"train/ce_l8"}
        total_key = "train/ce_l8"
    else:
        lpl_config = config.lpl_config()
        assert lpl_config is not None
        expected = lpl_layer_loss(first, second, lpl_config).total
        assert set(values) == {"train/pred_l8", "train/hebb_l8", "train/decorr_l8", "train/loss_l8"}
        total_key = "train/loss_l8"
    expected.backward()
    assert values[total_key] == pytest.approx(expected.item())
    torch.testing.assert_close(first_conv_weight.grad, gradient)


def test_contrastive_step_trains_every_block_and_projection_head() -> None:
    config = load_convnet_config(CONFIG_PATH).with_overrides(Condition.CONTRASTIVE, seeds=[0])
    torch.manual_seed(0)
    device = torch.device("cpu")
    network = build_network(config.condition, device)
    optimizer = build_optimizer(network, config.training)
    labels = torch.arange(4)
    values = train_step(network, optimizer, (_views(4, seed=1), labels), config, device)

    assert set(values) == {
        f"train/{term}_l{block}" for block in range(1, 9) for term in ("pull", "push", "loss")
    }
    assert network.heads is not None and len(network.heads) == 8
    for modules in (network.blocks, network.heads):
        assert all(next(module.parameters()) in optimizer.state for module in modules)


def test_supervised_step_keeps_each_heads_gradient_in_its_block() -> None:
    torch.manual_seed(0)
    blocks = vgg11_blocks()
    heads = classifier_heads()
    # lr 0 keeps the weights, so the gradients can be compared after the step.
    optimizer = torch.optim.SGD([*blocks.parameters(), *heads.parameters()], lr=0.0)
    views = _views(4, seed=1)
    labels = torch.tensor([0, 1, 2, 3])
    supervised_step(blocks, heads, optimizer, views, labels)
    first_block = blocks[0]
    assert isinstance(first_block, nn.Sequential)
    first_conv = first_block[0]
    assert isinstance(first_conv, nn.Conv2d)
    step_gradient = first_conv.weight.grad
    assert step_gradient is not None
    step_gradient = step_gradient.clone()
    blocks.zero_grad()
    first_block = nn.ModuleList([blocks[0]])
    first = layer_local_forward(first_block, views[0])[0]
    second = layer_local_forward(first_block, views[1])[0]
    head_loss = 0.5 * (
        functional.cross_entropy(heads[0](first), labels)
        + functional.cross_entropy(heads[0](second), labels)
    )
    head_loss.backward()
    head_gradient = first_conv.weight.grad
    assert head_gradient is not None
    assert torch.allclose(step_gradient, head_gradient, atol=1e-6)


def test_epoch_means_weight_steps_by_batch_size() -> None:
    epoch_means = EpochMeans()
    epoch_means.add({"loss": 1.0}, batch_size=3)
    epoch_means.add({"loss": 5.0}, batch_size=1)
    assert epoch_means.means() == {"loss": 2.0}
    assert epoch_means.steps == 2


def test_epoch_means_refuse_a_non_finite_loss() -> None:
    with pytest.raises(FloatingPointError):
        EpochMeans().add({"loss": float("nan")}, batch_size=2)


def test_train_epoch_stops_after_the_smoke_step_limit() -> None:
    config = load_convnet_config(CONFIG_PATH).for_smoke()
    torch.manual_seed(0)
    network = Network(vgg11_blocks(), heads=None)
    optimizer = build_optimizer(network, config.training)
    labels = torch.zeros(4, dtype=torch.long)
    batches = [(_views(4, seed), labels) for seed in range(10)]
    epoch_means = train_epoch(network, optimizer, batches, config, torch.device("cpu"))
    assert epoch_means.steps == config.smoke.max_steps_per_epoch
    assert set(epoch_means.means()) >= {"train/pred_l1", "train/hebb_l8", "train/decorr_l8"}


def test_bias_free_blocks_map_a_blank_canvas_to_exactly_zero() -> None:
    torch.manual_seed(0)
    blocks = vgg11_blocks(conv_bias=False)
    blank_canvas = torch.zeros(1, 3, 13 * 32, 32)
    activities = layer_local_forward(blocks, blank_canvas)
    assert all(torch.count_nonzero(activity) == 0 for activity in activities)


def test_checkpoint_keeps_adams_state_when_given_the_optimizer(tmp_path: Path) -> None:
    torch.manual_seed(0)
    network = Network(vgg11_blocks(conv_bias=False), heads=None)
    training = load_convnet_config(CONFIG_PATH).training
    optimizer = build_optimizer(network, training)
    first, _ = _views(4, seed=0)
    first_block_activity = layer_local_forward(network.blocks, first)[0]
    first_block_activity.sum().backward()
    optimizer.step()
    path = tmp_path / "lpl-seed0.pt"
    save_checkpoint(network, path, Condition.LPL, 0, optimizer)
    state = torch.load(path, weights_only=True)
    restored = build_optimizer(network, training)
    restored.load_state_dict(state["optimizer"])
    assert restored.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
