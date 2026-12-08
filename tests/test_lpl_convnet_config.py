from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import ConvNetConfig, load_convnet_config

CONFIG_PATH = Path("research/experiments/convnet/config.yaml")


def _raw_config() -> dict[str, object]:
    with CONFIG_PATH.open() as handle:
        return yaml.safe_load(handle)


def test_experiment_config_is_full_lpl_with_the_code_hyperparameters() -> None:
    config = load_convnet_config(CONFIG_PATH)
    lpl_config = config.lpl_config()
    assert config.condition is Condition.LPL
    assert lpl_config is not None
    assert (lpl_config.coefficients.predictive, lpl_config.coefficients.hebbian) == (1.0, 1.0)
    assert lpl_config.coefficients.decorrelation == 10.0
    assert lpl_config.variance_epsilon == 1e-4
    assert config.training.batch_size == 1024


def test_condition_override_selects_the_ablation() -> None:
    config = load_convnet_config(CONFIG_PATH).with_overrides(Condition.HEBB_OFF, seeds=None)
    lpl_config = config.lpl_config()
    assert lpl_config is not None
    assert lpl_config.coefficients.hebbian == 0.0
    assert lpl_config.coefficients.predictive == 1.0


@pytest.mark.parametrize("name", ["lpl_e2e", "supervised_e2e", "contrastive"])
def test_new_condition_accepts_the_frozen_cifar_config(name: str) -> None:
    base = load_convnet_config(CONFIG_PATH)
    config = base.with_overrides(Condition(name), seeds=[0, 1, 2, 3])
    assert config.condition == name
    assert config.training == base.training
    assert config.training.epochs == 800
    assert config.evaluation == base.evaluation
    assert config.seeds == [0, 1, 2, 3]
    if config.condition is Condition.LPL_E2E:
        assert config.lpl_config() == base.lpl_config()
    else:
        assert config.lpl_config() is None


def test_supervised_end_to_end_rejects_unlabelled_pretraining_data() -> None:
    config = load_convnet_config(Path("research/experiments/swap/pretrain.yaml"))
    raw = config.model_dump()
    raw["data"]["dataset"] = "stl10"
    raw["condition"] = "supervised_e2e"
    with pytest.raises(ValidationError, match="unlabeled.*supervised_e2e"):
        ConvNetConfig.model_validate(raw)


def test_seed_override_rejects_a_repeated_seed() -> None:
    config = load_convnet_config(CONFIG_PATH)
    with pytest.raises(ValidationError, match="twice"):
        config.with_overrides(None, seeds=[1, 1])


def test_smoke_cut_shortens_training_and_keeps_the_condition() -> None:
    config = load_convnet_config(CONFIG_PATH).with_overrides(Condition.SUPERVISED, seeds=None)
    smoke = config.for_smoke()
    assert smoke.condition is Condition.SUPERVISED
    assert smoke.seeds == config.smoke.seeds
    assert smoke.training.epochs == config.smoke.epochs
    assert smoke.training.max_steps_per_epoch == config.smoke.max_steps_per_epoch
    assert smoke.evaluation.probe.epochs == config.smoke.probe_epochs


def test_timing_cut_trains_whole_epochs_with_the_real_probe() -> None:
    config = load_convnet_config(CONFIG_PATH)
    timing = config.for_timing()
    assert timing.training.max_steps_per_epoch is None
    assert timing.training.epochs == config.timing.epochs
    assert timing.training.batch_size == config.training.batch_size
    assert timing.evaluation.probe.epochs == config.evaluation.probe.epochs


def test_config_rejects_an_unknown_key() -> None:
    raw = _raw_config()
    raw["learning_rate"] = 0.1
    with pytest.raises(ValidationError):
        ConvNetConfig.model_validate(raw)


def test_config_rejects_a_run_shorter_than_its_warmup() -> None:
    raw = _raw_config()
    training = raw["training"]
    assert isinstance(training, dict)
    training["epochs"] = 5
    with pytest.raises(ValidationError, match="warmup"):
        ConvNetConfig.model_validate(raw)


def test_swap_pretraining_differs_from_ed_fig9_only_in_biases_seeds_and_saved_state() -> None:
    ed_fig9 = load_convnet_config(CONFIG_PATH).model_dump()
    swap = load_convnet_config(Path("research/experiments/swap/pretrain.yaml")).model_dump()
    differing = {key for key in ed_fig9 if ed_fig9[key] != swap[key]}
    assert differing == {"network", "seeds"}
    assert swap["network"] == {"conv_bias": False, "save_optimizer_state": True}
    assert swap["seeds"] == [0, 1, 2, 3]
