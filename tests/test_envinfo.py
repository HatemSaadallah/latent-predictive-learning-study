import hashlib
import json
from pathlib import Path

import pytest
import torch

from neuroscience_project.envinfo import (
    ENV_FILE_NAME,
    collect_env_info,
    find_uv_lock,
    write_env_info,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_LOCK = PROJECT_ROOT / "uv.lock"


def test_find_uv_lock_walks_up_to_the_nearest_lock(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text("version = 1\n")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_uv_lock(nested) == lock


def test_find_uv_lock_raises_when_there_is_no_lock(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_uv_lock(tmp_path)


def test_env_info_hashes_the_project_lock() -> None:
    env_info = collect_env_info()
    expected = hashlib.sha256(PROJECT_LOCK.read_bytes()).hexdigest()
    assert env_info.uv_lock_sha256 == expected


def test_env_info_reports_the_loaded_torch_build() -> None:
    env_info = collect_env_info()
    assert env_info.torch_version == torch.__version__
    assert env_info.torch_cuda_version == torch.version.cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_env_info_lists_the_gpu_and_driver_when_cuda_is_available() -> None:
    env_info = collect_env_info()
    assert env_info.nvidia_driver_version is not None
    assert env_info.gpus[0].name == torch.cuda.get_device_name(0)


def test_write_env_info_defaults_to_the_rlab_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RLAB_RUN_DIR", str(tmp_path))
    env_path = write_env_info()
    assert env_path == tmp_path / ENV_FILE_NAME
    recorded = json.loads(env_path.read_text())
    assert recorded["torch_version"] == torch.__version__
