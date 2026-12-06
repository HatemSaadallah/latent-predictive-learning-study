"""The swap stages on a 96-pixel canvas, and the STL-10 configs' paper values."""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

from neuroscience_project.lpl.convnet import VGG11_CHANNELS, vgg11_blocks
from neuroscience_project.lpl.convnet_config import load_convnet_config
from neuroscience_project.lpl.convnet_train import EpochMeans, Network, build_optimizer, train_epoch
from neuroscience_project.lpl.image_data import DatasetName
from neuroscience_project.lpl.rule import layer_local_forward
from neuroscience_project.lpl.swap_canvas import (
    ImagePairs,
    Position,
    exposure_transitions,
    place_at,
)
from neuroscience_project.lpl.swap_config import (
    CanvasSettings,
    Protocol,
    Rule,
    SwapConfig,
    load_swap_config,
)
from neuroscience_project.lpl.swap_measure import pair_responses, position_invariance
from neuroscience_project.lpl.swap_train import (
    SwapNetwork,
    conv_map,
    conv_map_in_chunks,
    exposure_step,
    train_dense_epoch,
)

PRETRAIN_PATH = Path("research/experiments/swap/pretrain-stl10.yaml")
CONFIG_PATH = Path("research/experiments/swap/config-stl10.yaml")
METHODS_CONFIG_PATH = Path("research/experiments/swap/config-stl10-methods.yaml")
SMALL_CANVAS = CanvasSettings(slots=3, x1_slot=0, centre_slot=1, x2_slot=2)
STL10_SIDE = 96
LAST_CHANNELS = VGG11_CHANNELS[-1]


def _images(count: int, seed: int, side: int = STL10_SIDE) -> Tensor:
    return torch.randn(count, 3, side, side, generator=torch.Generator().manual_seed(seed))


class UnlabeledViews(Dataset[tuple[Tensor, int]]):
    """Fixed 96-pixel images with STL-10's label for an unlabeled image."""

    def __init__(self, count: int, seed: int) -> None:
        self.images = _images(count, seed)

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, position: int) -> tuple[Tensor, int]:
        return self.images[position], -1


def _blocks() -> nn.ModuleList:
    torch.manual_seed(0)
    return vgg11_blocks(conv_bias=False)


def _small_config() -> SwapConfig:
    raw = load_swap_config(METHODS_CONFIG_PATH).model_dump()
    raw.update(device="cpu")
    raw["canvas"] = SMALL_CANVAS.model_dump()
    raw["dense"].update(batch_size=4, conv_batch_size=2, max_steps_per_epoch=2)
    return SwapConfig.model_validate(raw)


def _swap_network(config: SwapConfig) -> SwapNetwork:
    blocks = _blocks()
    conv_optimizer = build_optimizer(Network(blocks, None), config.pretraining().training)
    dense = nn.Linear(LAST_CHANNELS * config.canvas.slots, config.dense.output_units, bias=False)
    return SwapNetwork(blocks, conv_optimizer, dense)


def test_vgg11_blocks_keep_their_layout_at_96_pixels() -> None:
    hidden = torch.zeros(1, 3, STL10_SIDE, STL10_SIDE)
    map_sizes = []
    for block in vgg11_blocks():
        hidden = block(hidden)
        map_sizes.append(hidden.shape[-1])
    assert map_sizes == [48, 24, 24, 12, 12, 6, 6, 3]
    assert hidden.shape[1] == LAST_CHANNELS


def test_every_block_is_average_pooled_to_one_vector_at_96_pixels() -> None:
    activities = layer_local_forward(vgg11_blocks(), _images(2, seed=0))
    assert [tuple(z.shape) for z in activities] == [(2, channels) for channels in VGG11_CHANNELS]


def test_lpl_epoch_trains_on_96_pixel_view_pairs() -> None:
    config = load_convnet_config(PRETRAIN_PATH)
    network = Network(_blocks(), heads=None)
    optimizer = build_optimizer(network, config.training)
    labels = torch.full((4,), -1)
    batches = [((_images(4, seed), _images(4, seed + 10)), labels) for seed in range(2)]
    epoch_means = train_epoch(network, optimizer, batches, config, torch.device("cpu"))
    assert epoch_means.steps == 2
    assert set(epoch_means.means()) >= {"train/pred_l1", "train/hebb_l8", "train/decorr_l8"}


def test_canvas_of_13_stl10_images_is_1248_by_96() -> None:
    canvas = CanvasSettings(slots=13, x1_slot=0, centre_slot=6, x2_slot=12)
    images = _images(1, seed=0)
    canvases = place_at(images, Position.CENTRE, canvas)
    assert canvases.shape == (1, 3, 13 * STL10_SIDE, STL10_SIDE)
    assert torch.equal(canvases[:, :, 6 * STL10_SIDE : 7 * STL10_SIDE, :], images)
    assert torch.count_nonzero(canvases) == torch.count_nonzero(images)


def test_bias_free_blocks_map_a_blank_96_pixel_canvas_to_exactly_zero() -> None:
    blank_canvas = torch.zeros(1, 3, 13 * STL10_SIDE, STL10_SIDE)
    assert torch.count_nonzero(conv_map(_blocks(), blank_canvas)) == 0


def test_conv_map_of_a_96_pixel_canvas_has_one_vector_per_slot() -> None:
    blocks = _blocks()
    canvases = place_at(_images(2, seed=1), Position.X2, SMALL_CANVAS)
    hidden = canvases
    with torch.no_grad():
        for block in blocks:
            hidden = block(hidden)
    assert hidden.shape == (2, LAST_CHANNELS, 9, 3)
    # The authors' notebook: AdaptiveAvgPool2d((13, 1)) on the last feature map.
    per_slot = functional.adaptive_avg_pool2d(hidden, (SMALL_CANVAS.slots, 1))
    maps = conv_map(blocks, canvases)
    assert maps.shape == (2, LAST_CHANNELS * SMALL_CANVAS.slots)
    assert torch.allclose(maps, per_slot.flatten(start_dim=1), atol=1e-6)


def test_conv_map_of_a_32_pixel_canvas_is_the_unpooled_map() -> None:
    blocks = _blocks()
    canvases = place_at(_images(2, seed=1, side=32), Position.X1, SMALL_CANVAS)
    hidden = canvases
    with torch.no_grad():
        for block in blocks:
            hidden = block(hidden)
    assert torch.equal(conv_map(blocks, canvases), hidden.flatten(start_dim=1))


def test_conv_maps_in_chunks_equal_the_whole_batch() -> None:
    blocks = _blocks()
    canvases = place_at(_images(5, seed=2), Position.CENTRE, SMALL_CANVAS)
    whole = conv_map_in_chunks(blocks, canvases, None)
    chunked = conv_map_in_chunks(blocks, canvases, 2)
    assert chunked.shape == whole.shape
    assert torch.allclose(chunked, whole, atol=1e-6)


def test_dense_stage_trains_on_96_pixel_saccade_canvases() -> None:
    config = _small_config()
    network = _swap_network(config)
    before = network.dense.weight.detach().clone()
    optimizer = torch.optim.SGD(network.dense.parameters(), lr=config.dense.learning_rate)
    loader = DataLoader(UnlabeledViews(8, seed=3), batch_size=config.dense.batch_size)
    generator = torch.Generator().manual_seed(0)
    epoch_means = train_dense_epoch(network, optimizer, loader, config, generator)
    assert isinstance(epoch_means, EpochMeans)
    assert epoch_means.steps == 2
    assert not torch.equal(network.dense.weight, before)


def test_swap_exposure_and_measurement_run_on_96_pixel_canvases() -> None:
    config = _small_config()
    network = _swap_network(config)
    pairs = ImagePairs(_images(2, seed=4), _images(2, seed=5), [Position.X1, Position.X2])
    transitions = exposure_transitions(pairs, config.canvas)
    dense_optimizer = torch.optim.SGD(network.dense.parameters(), lr=0.02)
    values = exposure_step(network, dense_optimizer, transitions, config.lpl_config(Rule.LPL))
    responses = pair_responses(
        lambda c: network.dense(conv_map(network.blocks, c)), pairs, config.canvas
    )
    invariance = position_invariance(network, pairs.first, config.canvas)
    assert transitions[0].shape == (8, 3, 3 * STL10_SIDE, STL10_SIDE)
    assert set(values) >= {"exposure/loss", "exposure/conv_loss_l8"}
    assert responses.first[Position.X1].shape == (2, config.dense.output_units)
    assert set(invariance) >= {"invariance/cosine_x1", "invariance/cosine_x2"}


def test_stl10_pretrain_config_holds_the_papers_settings() -> None:
    config = load_convnet_config(PRETRAIN_PATH)
    training = config.training
    assert config.data.dataset is DatasetName.STL10
    assert config.seeds == [0, 1, 2, 3]
    assert (training.epochs, training.batch_size, training.learning_rate) == (800, 1024, 1e-3)
    assert (training.warmup_epochs, training.weight_decay) == (10, 1.5e-6)
    assert config.network.conv_bias is False
    assert config.network.save_optimizer_state is True
    assert training.resumable


def test_stl10_cosine_ends_at_the_official_codes_default_rate() -> None:
    schedule = load_convnet_config(PRETRAIN_PATH).training.schedule()
    assert schedule.at_epoch(799) == pytest.approx(1e-6, rel=0.01)


@pytest.mark.parametrize("path", [CONFIG_PATH, METHODS_CONFIG_PATH])
def test_stl10_swap_configs_hold_the_papers_settings(path: Path) -> None:
    config = load_swap_config(path)
    assert config.data.dataset is DatasetName.STL10
    assert config.seeds == [0, 1, 2, 3]
    assert config.canvas.slots == 13
    assert (config.dense.epochs, config.dense.output_units) == (10, 512)
    assert config.swap.exposures == 400
    assert (config.swap.conv_learning_rate, config.swap.dense_learning_rate) == (1e-7, 0.02)
    assert config.pretraining().data.dataset is DatasetName.STL10


def test_stl10_run_uses_the_notebook_protocol_and_its_variant_the_methods_one() -> None:
    assert load_swap_config(CONFIG_PATH).protocol is Protocol.NOTEBOOK
    assert load_swap_config(METHODS_CONFIG_PATH).protocol is Protocol.METHODS


def test_stl10_configs_have_smoke_cuts() -> None:
    pretrain_smoke = load_convnet_config(PRETRAIN_PATH).for_smoke()
    swap_smoke = load_swap_config(CONFIG_PATH).for_smoke()
    assert (pretrain_smoke.training.epochs, pretrain_smoke.training.max_steps_per_epoch) == (2, 5)
    assert pretrain_smoke.training.resumable
    assert (swap_smoke.dense.epochs, swap_smoke.swap.exposures) == (1, 5)


def test_swap_config_refuses_a_pretraining_config_of_another_dataset() -> None:
    raw = load_swap_config(CONFIG_PATH).model_dump()
    raw["pretrain_config"] = Path("research/experiments/swap/pretrain.yaml")
    config = SwapConfig.model_validate(raw)
    with pytest.raises(ValueError, match="pretrains on cifar10"):
        config.pretraining()
