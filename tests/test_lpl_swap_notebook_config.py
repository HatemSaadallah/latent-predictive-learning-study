"""The notebook protocol's config and optimisers against the authors' notebook values."""

from pathlib import Path

import torch
from torch import nn

from neuroscience_project.lpl.swap_config import Protocol, load_swap_config
from neuroscience_project.lpl.swap_notebook import dense_adam, dense_sgd

METHODS_PATH = Path("research/experiments/swap/config.yaml")
NOTEBOOK_PATH = Path("research/experiments/swap/config-notebook.yaml")


def test_dense_optimisers_follow_the_notebook() -> None:
    config = load_swap_config(NOTEBOOK_PATH)
    dense = nn.Linear(8, 4)
    adam = dense_adam(dense, config)
    sgd = dense_sgd(dense, config)
    assert isinstance(adam, torch.optim.Adam)
    assert isinstance(sgd, torch.optim.SGD)
    assert [group["lr"] for group in adam.param_groups] == [1e-3, 1e-3]
    assert [group["weight_decay"] for group in adam.param_groups] == [1.5e-6, 0.0]
    assert [group["lr"] for group in sgd.param_groups] == [0.02, 0.02]
    assert [group["weight_decay"] for group in sgd.param_groups] == [1.5e-6, 0.0]
    assert adam.param_groups[1]["params"][0] is dense.bias


def test_notebook_config_holds_the_notebooks_settings() -> None:
    config = load_swap_config(NOTEBOOK_PATH)
    assert config.protocol is Protocol.NOTEBOOK
    assert config.protocol.dense_has_bias
    assert (config.dense.epochs, config.dense.batch_size, config.dense.output_units) == (
        10,
        128,
        512,
    )
    assert config.dense.learning_rate == config.pretraining().training.learning_rate == 1e-3
    assert config.notebook.weight_decay == config.pretraining().training.weight_decay == 1.5e-6
    assert (config.swap.swap_pairs, config.swap.control_pairs) == (16, 8)
    assert (config.swap.exposures, config.swap.measure_every) == (400, 1)
    assert (config.swap.conv_learning_rate, config.swap.dense_learning_rate) == (1e-7, 0.02)
    assert config.canvas.slots == 13
    assert config.seeds == [0, 1, 2, 3]
    assert config.for_smoke().swap.exposures == 5


def test_configs_without_a_protocol_key_run_the_methods_protocol() -> None:
    config = load_swap_config(METHODS_PATH)
    assert config.protocol is Protocol.METHODS
    assert not config.protocol.dense_has_bias
