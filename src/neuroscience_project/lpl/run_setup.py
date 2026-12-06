"""What every conv-net and swap run does before training: seeds, device, and its records.

`start_run` writes into the run folder (`$RLAB_RUN_DIR`): `env.json`, `inputs.sha256.json`
(hashes of the config, the experiment's run.sh, the reproduction plan, uv.lock and every module
of the package, plus any extra inputs) and `config.resolved.json`, the config actually run.
"""

import json
import os
import random
from pathlib import Path

import numpy
import torch
from pydantic import BaseModel

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, find_uv_lock, write_env_info
from neuroscience_project.run_manifest import write_input_manifest

RESOLVED_CONFIG_FILE_NAME = "config.resolved.json"
CHECKPOINT_DIR_NAME = "checkpoints"
TEMPORARY_SUFFIX = ".tmp"
EXPERIMENT_SCRIPT_NAME = "run.sh"
PLAN_FILE_NAME = "reproduction-plan.md"
PACKAGE_DIR = Path(__file__).resolve().parents[1]


def experiment_inputs(config_path: Path) -> tuple[list[Path], Path]:
    """The files a run depends on, and the project root they live under."""
    experiment_dir = config_path.parent
    lock_path = find_uv_lock(experiment_dir)
    files = [
        config_path,
        experiment_dir / EXPERIMENT_SCRIPT_NAME,
        experiment_dir.parent / PLAN_FILE_NAME,
        lock_path,
        *PACKAGE_DIR.rglob("*.py"),
    ]
    return files, lock_path.parent


def start_run(config_path: Path, config: BaseModel, extra_inputs: tuple[Path, ...] = ()) -> Path:
    """Create the run folder and record the environment, the inputs and the resolved config."""
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_info(run_dir)
    input_files, project_root = experiment_inputs(config_path)
    write_input_manifest(run_dir, [*input_files, *extra_inputs], project_root)
    resolved = json.dumps(config.model_dump(mode="json"), indent=2)
    (run_dir / RESOLVED_CONFIG_FILE_NAME).write_text(resolved + "\n")
    return run_dir


def atomic_torch_save(state: dict[str, object], path: Path) -> None:
    """`torch.save` under a temporary name, flushed to disk, then renamed over `path`.

    A job killed while saving therefore leaves the previous file, never a half-written one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + TEMPORARY_SUFFIX)
    with temporary.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and every CUDA device)."""
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"the config asks for {name}, but torch sees no CUDA device")
    return device
