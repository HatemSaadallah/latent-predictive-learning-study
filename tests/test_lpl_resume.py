"""A pretraining run cut short and started again must end where an uninterrupted one does."""

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import ConvNetConfig, load_convnet_config
from neuroscience_project.lpl.convnet_eval import Monitor, ValidationData
from neuroscience_project.lpl.convnet_resume import (
    ResumeMismatchError,
    epoch_loader_seed,
    training_state_path,
)
from neuroscience_project.lpl.convnet_run import SeedRun, run_seed, train_seed
from neuroscience_project.lpl.convnet_train import (
    EpochData,
    Network,
    PairBatch,
    build_network,
    save_checkpoint,
)
from neuroscience_project.lpl.data import loader_generator
from neuroscience_project.lpl.run_setup import atomic_torch_save, seed_everything
from neuroscience_project.tracking import MetricsWriter

CONFIG_PATH = Path("research/experiments/swap/pretrain.yaml")
SEED = 3
EPOCHS = 5
NUM_IMAGES = 16
BATCH_SIZE = 8
# Wall-clock fields differ between any two runs.
UNREPEATABLE = ("time", "epoch_seconds", "monitor_seconds")
CPU = torch.device("cpu")


class JobKilledError(Exception):
    """Stands in for Slurm ending the job."""


def _fixed_images() -> Tensor:
    return torch.randn(NUM_IMAGES, 3, 32, 32, generator=torch.Generator().manual_seed(0))


class FixedImages(Dataset[tuple[Tensor, int]]):
    def __init__(self) -> None:
        self.images = _fixed_images()

    def __len__(self) -> int:
        return NUM_IMAGES

    def __getitem__(self, position: int) -> tuple[Tensor, int]:
        return self.images[position], position % 10


class NoisyViewPairs(Dataset[tuple[tuple[Tensor, Tensor], int]]):
    """Two views drawn from the global CPU stream, like torchvision's random transforms."""

    def __init__(self) -> None:
        self.images = _fixed_images()

    def __len__(self) -> int:
        return NUM_IMAGES

    def __getitem__(self, position: int) -> tuple[tuple[Tensor, Tensor], int]:
        image = self.images[position]
        first = image + 0.1 * torch.randn(image.shape)
        second = image + 0.1 * torch.randn(image.shape)
        return (first, second), position % 10


class KilledAtEpoch:
    """A loader that raises when asked for the batches of one epoch (counted from 1)."""

    def __init__(self, loader: Iterable[PairBatch], fatal_epoch: int) -> None:
        self.loader = loader
        self.fatal_epoch = fatal_epoch
        self.epochs_started = 0

    def __iter__(self) -> Iterator[PairBatch]:
        self.epochs_started += 1
        if self.epochs_started == self.fatal_epoch:
            raise JobKilledError
        return iter(self.loader)


def _config(checkpoint_every_epochs: int | None = 2, epochs: int = EPOCHS) -> ConvNetConfig:
    raw = load_convnet_config(CONFIG_PATH).model_dump()
    raw.update(device="cpu", seeds=[SEED])
    raw["data"]["num_workers"] = 0
    raw["training"].update(
        epochs=epochs,
        warmup_epochs=2,
        batch_size=BATCH_SIZE,
        checkpoint_every_epochs=checkpoint_every_epochs,
    )
    raw["evaluation"].update(monitor_every_epochs=2, batch_size=BATCH_SIZE)
    raw["evaluation"]["probe"]["epochs"] = 1
    return ConvNetConfig.model_validate(raw)


def _monitor(config: ConvNetConfig) -> Monitor:
    data = ValidationData(
        eval_images=FixedImages(),
        pair_images=NoisyViewPairs(),
        fit_positions=torch.arange(12),
        scored_positions=torch.arange(12, NUM_IMAGES),
    )
    return Monitor(data, config.evaluation, num_workers=0, device=CPU, seed=SEED)


def _data(fatal_epoch: int | None) -> EpochData:
    generator = loader_generator(SEED)
    loader: DataLoader[tuple[tuple[Tensor, Tensor], int]] = DataLoader(
        NoisyViewPairs(), batch_size=BATCH_SIZE, shuffle=True, generator=generator
    )
    if fatal_epoch is None:
        return EpochData(loader, generator)
    return EpochData(KilledAtEpoch(loader, fatal_epoch), generator)


def _train(
    config: ConvNetConfig, run_dir: Path, fatal_epoch: int | None = None
) -> tuple[Network, torch.optim.Optimizer]:
    """What `run_seed` does for one job of a seed, on synthetic images."""
    seed_everything(SEED)
    network = build_network(config.condition, CPU, config.network.conv_bias)
    state_path = training_state_path(run_dir / "checkpoints", config.condition, SEED)
    with MetricsWriter(run_dir / "metrics.jsonl") as writer:
        run = SeedRun(config, _monitor(config), writer, _data(fatal_epoch), state_path)
        optimizer = train_seed(run, network)
    return network, optimizer


def _killed_then_resumed(
    config: ConvNetConfig, run_dir: Path, fatal_epoch: int
) -> tuple[Network, torch.optim.Optimizer]:
    with pytest.raises(JobKilledError):
        _train(config, run_dir, fatal_epoch)
    return _train(config, run_dir)


def _rows(run_dir: Path) -> list[dict[str, float]]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    return [{k: v for k, v in row.items() if k not in UNREPEATABLE} for row in rows]


def _same_tensors(first: dict[str, Tensor], second: dict[str, Tensor]) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def _adam_tensors(optimizer: torch.optim.Optimizer) -> dict[str, Tensor]:
    slots = optimizer.state_dict()["state"]
    return {
        f"{index}/{name}": moment
        for index, slot in slots.items()
        for name, moment in slot.items()
        if isinstance(moment, Tensor)
    }


def test_resumed_run_ends_with_the_weights_and_adam_state_of_an_uninterrupted_one(
    tmp_path: Path,
) -> None:
    config = _config()
    whole_network, whole_optimizer = _train(config, tmp_path / "whole")
    # Killed while training epoch 4: the last saved state is that of epoch 2.
    network, optimizer = _killed_then_resumed(config, tmp_path / "resumed", fatal_epoch=4)
    assert _same_tensors(network.blocks.state_dict(), whole_network.blocks.state_dict())
    assert _same_tensors(_adam_tensors(optimizer), _adam_tensors(whole_optimizer))
    assert len(_adam_tensors(optimizer)) > 0


def test_resumed_run_logs_every_epoch_once_with_the_uninterrupted_runs_metrics(
    tmp_path: Path,
) -> None:
    config = _config()
    _train(config, tmp_path / "whole")
    _killed_then_resumed(config, tmp_path / "resumed", fatal_epoch=4)
    resumed_rows = _rows(tmp_path / "resumed")
    epoch_rows = [row for row in resumed_rows if "resumed_from_epoch" not in row]
    assert [row["epoch"] for row in epoch_rows] == [0, 1, 2, 3, 4, 5]
    assert epoch_rows == _rows(tmp_path / "whole")


def test_resumed_run_records_the_epoch_it_resumed_from(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config()
    with caplog.at_level(logging.INFO):
        _killed_then_resumed(config, tmp_path, fatal_epoch=4)
    markers = [row for row in _rows(tmp_path) if "resumed_from_epoch" in row]
    assert [(row["seed"], row["resumed_from_epoch"]) for row in markers] == [(SEED, 2)]
    assert "resumed from" in caplog.text
    assert "at epoch 2/5" in caplog.text


def test_resuming_under_another_config_is_refused(tmp_path: Path) -> None:
    with pytest.raises(JobKilledError):
        _train(_config(), tmp_path, fatal_epoch=4)
    with pytest.raises(ResumeMismatchError, match="config"):
        _train(_config(epochs=EPOCHS + 1), tmp_path)


def test_run_without_checkpoint_interval_saves_no_training_state(tmp_path: Path) -> None:
    config = _config(checkpoint_every_epochs=None, epochs=3)
    _train(config, tmp_path)
    assert not (tmp_path / "checkpoints").exists()


def test_finished_seed_of_a_resumable_run_is_skipped(tmp_path: Path) -> None:
    config = _config()
    network = build_network(config.condition, CPU, config.network.conv_bias)
    final_checkpoint = tmp_path / "checkpoints" / f"{Condition.LPL}-seed{SEED}.pt"
    save_checkpoint(network, final_checkpoint, Condition.LPL, SEED)
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricsWriter(metrics_path) as writer:
        run_seed(config, _monitor(config), writer, tmp_path)
    assert metrics_path.read_text() == ""


def test_atomic_save_replaces_the_file_and_leaves_no_temporary_one(tmp_path: Path) -> None:
    path = tmp_path / "checkpoints" / "state.pt"
    atomic_torch_save({"epochs_done": 1}, path)
    atomic_torch_save({"epochs_done": 2}, path)
    assert torch.load(path, weights_only=True) == {"epochs_done": 2}
    assert [entry.name for entry in path.parent.iterdir()] == ["state.pt"]


def test_loader_seed_depends_on_both_the_run_seed_and_the_epoch() -> None:
    seeds = {epoch_loader_seed(seed, epoch) for seed in range(4) for epoch in range(800)}
    assert len(seeds) == 4 * 800
    assert epoch_loader_seed(1, 7) == epoch_loader_seed(1, 7)
