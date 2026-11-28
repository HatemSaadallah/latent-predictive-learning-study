"""The software and GPU a run used, written into the run's folder next to its metrics.

rlab's own run record has the git revision and `nvidia-smi` output, but it cannot see
inside Python: which torch build, which CUDA runtime and cuDNN it loaded, and whether
this process actually reached the GPU. `env.json` records those alongside the lock hash.

Usage from a training script: `write_env_info()` at start-up, or from `run.sh`:
`uv run python -m neuroscience_project.envinfo`.
"""

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
import torchvision

log = logging.getLogger(__name__)

ENV_FILE_NAME = "env.json"
LOCK_FILE_NAME = "uv.lock"
RUN_DIR_VARIABLE = "RLAB_RUN_DIR"


@dataclass(frozen=True)
class GpuInfo:
    """One CUDA device as torch sees it."""

    name: str
    compute_capability: str
    memory_mib: int


@dataclass(frozen=True)
class EnvInfo:
    """Everything about the environment a result depends on."""

    python_version: str
    platform: str
    uv_lock_sha256: str
    torch_version: str
    torchvision_version: str
    numpy_version: str
    torch_cuda_version: str | None
    cudnn_version: int | None
    cuda_available: bool
    nvidia_driver_version: str | None
    gpus: list[GpuInfo]

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_uv_lock(start: Path) -> Path:
    """The nearest `uv.lock` in `start` or a parent directory."""
    resolved = start.resolve()
    for directory in [resolved, *resolved.parents]:
        candidate = directory / LOCK_FILE_NAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no {LOCK_FILE_NAME} in {resolved} or any parent")


def nvidia_driver_version() -> str | None:
    """The NVIDIA kernel driver version, or None on a machine without a working driver."""
    command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        return None
    except subprocess.CalledProcessError:
        return None
    first_line = completed.stdout.strip().splitlines()
    return first_line[0].strip() if first_line else None


def cuda_gpus() -> list[GpuInfo]:
    if not torch.cuda.is_available():
        return []
    gpus = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        capability = f"{properties.major}.{properties.minor}"
        memory_mib = properties.total_memory // (1024 * 1024)
        gpus.append(GpuInfo(properties.name, capability, memory_mib))
    return gpus


def collect_env_info(lock_path: Path | None = None) -> EnvInfo:
    """Snapshot the environment; the lock defaults to the one above this package."""
    lock = lock_path or find_uv_lock(Path(__file__).parent)
    return EnvInfo(
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        uv_lock_sha256=sha256_file(lock),
        torch_version=torch.__version__,
        torchvision_version=torchvision.__version__,
        numpy_version=numpy.__version__,
        torch_cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(),
        cuda_available=torch.cuda.is_available(),
        nvidia_driver_version=nvidia_driver_version(),
        gpus=cuda_gpus(),
    )


def write_env_info(run_dir: Path | None = None, lock_path: Path | None = None) -> Path:
    """Write `env.json` into `run_dir` (default `$RLAB_RUN_DIR`, else the current folder)."""
    target_dir = run_dir or Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    target_dir.mkdir(parents=True, exist_ok=True)
    env_info = collect_env_info(lock_path)
    env_path = target_dir / ENV_FILE_NAME
    env_path.write_text(env_info.to_json() + "\n")
    log.info("recorded environment in %s (torch %s)", env_path, env_info.torch_version)
    return env_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the run environment as env.json.")
    parser.add_argument("--run-dir", type=Path, default=None, help="default: $RLAB_RUN_DIR")
    args = parser.parse_args()
    env_path = write_env_info(args.run_dir)
    print(env_path.read_text(), end="")


if __name__ == "__main__":
    main()
