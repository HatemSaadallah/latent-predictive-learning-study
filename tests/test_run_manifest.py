import hashlib
import json
from pathlib import Path

import pytest

from neuroscience_project.lpl.convnet_run import experiment_inputs
from neuroscience_project.run_manifest import input_manifest, write_input_manifest

CONFIG_PATH = Path("research/experiments/convnet/config.yaml")


def test_manifest_keys_file_hashes_by_project_relative_path(tmp_path: Path) -> None:
    config = tmp_path / "experiments" / "config.yaml"
    config.parent.mkdir()
    config.write_bytes(b"seed: 0\n")
    manifest = input_manifest([config], tmp_path)
    assert manifest == {"experiments/config.yaml": hashlib.sha256(b"seed: 0\n").hexdigest()}


def test_manifest_changes_when_a_file_changes(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("seed: 0\n")
    before = input_manifest([config], tmp_path)
    config.write_text("seed: 1\n")
    assert input_manifest([config], tmp_path) != before


def test_manifest_refuses_a_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        input_manifest([tmp_path / "missing.yaml"], tmp_path)


def test_convnet_inputs_cover_config_launcher_plan_lock_and_code(tmp_path: Path) -> None:
    files, project_root = experiment_inputs(CONFIG_PATH)
    written = write_input_manifest(tmp_path, files, project_root)
    recorded = json.loads(written.read_text())
    assert "research/experiments/convnet/config.yaml" in recorded
    assert "research/experiments/convnet/run.sh" in recorded
    assert "research/experiments/reproduction-plan.md" in recorded
    assert "uv.lock" in recorded
    assert "src/neuroscience_project/lpl/convnet.py" in recorded
    assert "src/neuroscience_project/lpl/probe.py" in recorded
