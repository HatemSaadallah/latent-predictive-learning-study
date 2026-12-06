"""Resumable pretraining: the full training state on disk, so a 24-hour job can be continued.

With `training.checkpoint_every_epochs` set, `convnet_run` saves after every that many epochs
`checkpoints/<condition>-seed<seed>.training.pt`: the weights, Adam's state, the number of
finished epochs and steps, every random generator's state (Python, NumPy, torch CPU and CUDA)
and the config it was trained under. A run that finds this file continues from it; a run that
finds the final checkpoint skips the seed. The learning rate is a closed form of the epoch
(`LearningRateSchedule`), so the epoch count is the scheduler's whole position.

For the continued run to draw what an uninterrupted one would, a resumable run reseeds the
loader's generator at the start of every epoch from (seed, epoch) and starts its workers anew
each epoch: order and augmentations of epoch e then depend only on (seed, e), not on how many
jobs came before. On a CPU the two runs are bit-identical (tests/test_lpl_resume.py); on a GPU
they agree up to cuDNN's run-to-run nondeterminism, like any two runs of one seed.

Checkpoints are written with `run_setup.atomic_torch_save`, so a job killed while saving
leaves the previous one intact.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import ConvNetConfig
from neuroscience_project.lpl.convnet_train import Network
from neuroscience_project.lpl.run_setup import atomic_torch_save

TRAINING_STATE_SUFFIX = ".training.pt"
STATE_FORMAT = 1
# Seeds may differ between the jobs of one run folder (one job per seed); nothing else may.
CONFIG_KEYS_FREE_TO_CHANGE = ("seeds",)
NUMPY_GENERATOR_NAME = "MT19937"


class ResumeMismatchError(RuntimeError):
    """The training state on disk was not written by this run's config, condition or seed."""


@dataclass(frozen=True)
class TrainingProgress:
    """How far a seed's training has come: finished epochs and optimiser steps."""

    epochs_done: int = 0
    global_step: int = 0


def training_state_path(checkpoint_dir: Path, condition: Condition, seed: int) -> Path:
    return checkpoint_dir / f"{condition}-seed{seed}{TRAINING_STATE_SUFFIX}"


def epoch_loader_seed(seed: int, epoch: int) -> int:
    """The loader generator's seed for one epoch of one run seed: a hash of the two."""
    sequence = np.random.SeedSequence([seed, epoch])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def capture_rng() -> dict[str, object]:
    """Every global generator's state, in types `torch.load(weights_only=True)` accepts."""
    python_version, python_internal, python_gauss = random.getstate()
    _, numpy_keys, numpy_position, numpy_has_gauss, numpy_gauss = np.random.get_state(legacy=True)
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "python": [python_version, list(python_internal), python_gauss],
        "numpy": [numpy_keys.tolist(), int(numpy_position), int(numpy_has_gauss), numpy_gauss],
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def restore_rng(states: dict[str, object]) -> None:
    python_state = states["python"]
    numpy_state = states["numpy"]
    cpu_state = states["torch_cpu"]
    cuda_states = states["torch_cuda"]
    if not isinstance(python_state, list) or not isinstance(numpy_state, list):
        raise ResumeMismatchError("the saved Python or NumPy generator state is not a list")
    if not isinstance(cpu_state, torch.Tensor) or not isinstance(cuda_states, list):
        raise ResumeMismatchError("the saved torch generator states have the wrong type")
    python_version, python_internal, python_gauss = python_state
    random.setstate((python_version, tuple(python_internal), python_gauss))
    numpy_keys, numpy_position, numpy_has_gauss, numpy_gauss = numpy_state
    keys = np.array(numpy_keys, dtype=np.uint32)
    np.random.set_state((NUMPY_GENERATOR_NAME, keys, numpy_position, numpy_has_gauss, numpy_gauss))
    torch.set_rng_state(cpu_state)
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)


def comparable_config(config: ConvNetConfig) -> dict[str, object]:
    """The config as plain JSON values, without the keys a continued job may change."""
    plain = json.loads(config.model_dump_json(exclude=set(CONFIG_KEYS_FREE_TO_CHANGE)))
    if not isinstance(plain, dict):
        raise TypeError("a config dumps to a JSON object")
    return plain


def save_training_state(
    path: Path,
    network: Network,
    optimizer: torch.optim.Optimizer,
    progress: TrainingProgress,
    config: ConvNetConfig,
    seed: int,
) -> None:
    """Everything needed to continue after `progress.epochs_done` epochs, written atomically."""
    state: dict[str, object] = {
        "format": STATE_FORMAT,
        "condition": str(config.condition),
        "seed": seed,
        "config": comparable_config(config),
        "epochs_done": progress.epochs_done,
        "global_step": progress.global_step,
        "blocks": network.blocks.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": capture_rng(),
    }
    if network.heads is not None:
        state["heads"] = network.heads.state_dict()
    atomic_torch_save(state, path)


def check_written_by(
    state: dict[str, object], config: ConvNetConfig, seed: int, path: Path
) -> None:
    """Raise unless the state on disk comes from this config, condition and seed."""
    expected = {
        "format": STATE_FORMAT,
        "condition": str(config.condition),
        "seed": seed,
        "config": comparable_config(config),
    }
    for name, expected_value in expected.items():
        if state[name] != expected_value:
            raise ResumeMismatchError(
                f"{path} was written with {name} = {state[name]!r}, but this run has "
                f"{expected_value!r}. Use a new run folder, or the config the run started with."
            )


def load_training_state(
    path: Path,
    network: Network,
    optimizer: torch.optim.Optimizer,
    config: ConvNetConfig,
    seed: int,
) -> TrainingProgress:
    """Put the saved weights, Adam state and generator states back; returns where to go on."""
    device = next(network.blocks.parameters()).device
    state = torch.load(path, map_location=device, weights_only=True)
    check_written_by(state, config, seed, path)
    network.blocks.load_state_dict(state["blocks"])
    if network.heads is not None:
        network.heads.load_state_dict(state["heads"])
    optimizer.load_state_dict(state["optimizer"])
    # The CUDA generator states are ByteTensors that live on the CPU; map_location moved them.
    state["rng"]["torch_cpu"] = state["rng"]["torch_cpu"].cpu()
    state["rng"]["torch_cuda"] = [cuda_state.cpu() for cuda_state in state["rng"]["torch_cuda"]]
    restore_rng(state["rng"])
    return TrainingProgress(int(state["epochs_done"]), int(state["global_step"]))


def logged_epochs(metrics_path: Path, seed: int) -> set[int]:
    """The epochs of a seed whose row is already in the metrics file, which only grows."""
    epochs: set[int] = set()
    if not metrics_path.is_file():
        return epochs
    with metrics_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("seed") == seed and "lr" in row:
                epochs.add(int(row["epoch"]))
    return epochs
