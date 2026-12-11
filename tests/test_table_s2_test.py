import json
import sys
from pathlib import Path

import pytest
import torch

from neuroscience_project.envinfo import ENV_FILE_NAME, RUN_DIR_VARIABLE
from neuroscience_project.lpl import table_s2_test
from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_config import ConvNetConfig
from neuroscience_project.lpl.convnet_test import Checkpoint
from neuroscience_project.lpl.table_s2_config import TableS2Condition

EXPERIMENTS = Path(__file__).resolve().parents[1] / "research" / "experiments"
CONFIG = EXPERIMENTS / "convnet" / "config.yaml"
ARCHIVED_METRICS = EXPERIMENTS / "table_s2" / "runs" / "test-eval-vicreg-val10k" / "metrics.jsonl"


def save_checkpoint(
    path: Path, seed: int, condition: TableS2Condition = TableS2Condition.VGG11_VICREG
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blocks = {"0.0.weight": torch.tensor([seed])}
    torch.save({"condition": str(condition), "seed": seed, "blocks": blocks}, path)


def set_args(monkeypatch: pytest.MonkeyPatch, checkpoints: list[Path], *flags: str) -> None:
    args = [table_s2_test.__name__, "--config", str(CONFIG), "--checkpoints"]
    args.extend(str(path) for path in checkpoints)
    args.extend(flags)
    monkeypatch.setattr(sys, "argv", args)


def assert_archived_schema(output: bytes) -> None:
    assert b"\r" not in output
    assert output.endswith(b"\n")
    archived_line = ARCHIVED_METRICS.read_text(encoding="utf-8").splitlines()[0]
    archived_keys = list(json.loads(archived_line))
    rows = [json.loads(line) for line in output.splitlines()]
    assert [row["seed"] for row in rows] == [2, 1]
    for row, line in zip(rows, output.splitlines(), strict=True):
        assert list(row) == archived_keys
        assert row["step"] == 0
        assert isinstance(row["time"], float)
        assert row["condition"] == "vgg11_vicreg_ll"
        assert row["probe_fit_split"] == "val_10k"
        assert [row[key] for key in archived_keys[5:]] == [block / 10 for block in range(1, 9)]
        assert line == json.dumps(row).encode("utf-8")


def test_cli_writes_archived_schema_for_each_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "a" / "nested" / "first.pt"
    second = tmp_path / "b" / "second.pt"
    save_checkpoint(first, seed=2)
    save_checkpoint(second, seed=1)
    out_dir = tmp_path / "explicit"
    env_run_dir = tmp_path / "environment"
    env_metrics = tmp_path / "other" / "metrics.jsonl"
    monkeypatch.setenv(RUN_DIR_VARIABLE, str(env_run_dir))
    monkeypatch.setenv("RLAB_METRICS", str(env_metrics))

    class Scorer:
        def __init__(self, config: ConvNetConfig, device: torch.device) -> None:
            assert config.evaluation.probe.epochs == 20
            assert device.type == ("cuda" if torch.cuda.is_available() else "cpu")

        def network_row(self, checkpoint: Checkpoint) -> dict[str, float]:
            weights = checkpoint.blocks["0.0.weight"]
            assert weights.device.type == "cpu"
            assert weights.item() == checkpoint.seed
            assert checkpoint.condition is Condition.LPL
            assert checkpoint.path == {2: first, 1: second}[checkpoint.seed]
            return {f"test/probe_acc_l{block}": block / 10 for block in range(1, 9)}

    monkeypatch.setattr(table_s2_test, "TestScorer", Scorer)
    set_args(
        monkeypatch, [second.parent, first.parent.parent, first.parent], "--out-dir", str(out_dir)
    )
    table_s2_test.main()

    assert_archived_schema((out_dir / "metrics.jsonl").read_bytes())
    assert (out_dir / ENV_FILE_NAME).is_file()
    assert not env_run_dir.exists()
    assert not env_metrics.exists()


def test_cli_rejects_another_condition_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoints" / "resnet.pt"
    save_checkpoint(checkpoint, seed=0, condition=TableS2Condition.RESNET_LPL)
    out_dir = tmp_path / "output"
    set_args(monkeypatch, [checkpoint.parent], "--out-dir", str(out_dir))

    with pytest.raises(ValueError, match="expected checkpoint condition vgg11_vicreg_ll"):
        table_s2_test.main()

    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("explicit_metrics", "existing"), [(False, b""), (True, b"existing output\n")]
)
def test_cli_refuses_existing_metrics_before_loading_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_metrics: bool, existing: bytes
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    metrics_path = run_dir / "metrics.jsonl"
    monkeypatch.setenv(RUN_DIR_VARIABLE, str(run_dir))
    monkeypatch.delenv("RLAB_METRICS", raising=False)
    if explicit_metrics:
        metrics_path = tmp_path / "custom.jsonl"
        monkeypatch.setenv("RLAB_METRICS", str(metrics_path))
    metrics_path.write_bytes(existing)
    args = ["table_s2_test", "--config", str(tmp_path / "missing.yaml"), "--checkpoints", "."]
    monkeypatch.setattr(sys, "argv", args)

    with pytest.raises(FileExistsError, match="scored once per record"):
        table_s2_test.main()

    assert metrics_path.read_bytes() == existing
    assert not (run_dir / ENV_FILE_NAME).exists()


def test_cli_preserves_metrics_created_after_initial_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoints" / "vicreg.pt"
    save_checkpoint(checkpoint, seed=0)
    out_dir = tmp_path / "run"
    metrics_path = out_dir / "metrics.jsonl"
    original_find = table_s2_test.find_checkpoints

    def find_with_concurrent_output(directories: list[Path]) -> list[Path]:
        out_dir.mkdir()
        metrics_path.write_bytes(b"concurrent output\n")
        return original_find(directories)

    monkeypatch.setattr(table_s2_test, "find_checkpoints", find_with_concurrent_output)
    set_args(monkeypatch, [checkpoint.parent], "--out-dir", str(out_dir))

    with pytest.raises(FileExistsError):
        table_s2_test.main()

    assert metrics_path.read_bytes() == b"concurrent output\n"
    assert not (out_dir / ENV_FILE_NAME).exists()
