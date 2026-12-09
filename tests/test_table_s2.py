import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from neuroscience_project.lpl.stl10_ablation_run import EvalBatch
from neuroscience_project.lpl.table_s2_config import TableS2Condition, TableS2Config, load_config
from neuroscience_project.lpl.table_s2_models import build_encoder, vicreg_loss
from neuroscience_project.lpl.table_s2_run import SOURCE_CONFIG, run_experiment, synthetic_loaders

CONDITIONS = list(TableS2Condition)
FEATURE_WIDTHS = [
    (64, 64, 128, 128, 256, 256, 512, 512),
    (64, 192, 384, 256, 256, 4096, 4096),
    (64, 128, 256, 256, 512, 512, 512, 512),
]


@pytest.fixture(scope="module", autouse=True)
def limit_smoke_threads() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_frozen_table_s2_config_indexes_seeds_fastest() -> None:
    config = load_config(SOURCE_CONFIG)
    assert config.epochs == 800
    expected = [(condition, seed) for condition in CONDITIONS for seed in range(3)]
    assert [config.task(index) for index in range(len(expected))] == expected


@pytest.mark.parametrize(
    ("condition", "widths"), list(zip(CONDITIONS, FEATURE_WIDTHS, strict=True))
)
def test_full_encoders_expose_cifar_block_features(
    condition: TableS2Condition, widths: tuple[int, ...]
) -> None:
    with torch.device("meta"):
        encoder = build_encoder(condition).eval()
        features = encoder(torch.randn(4, 3, 32, 32))
    assert [feature.shape for feature in features] == [torch.Size((4, width)) for width in widths]


@pytest.mark.parametrize("condition", CONDITIONS)
def test_final_block_objective_cannot_backpropagate_into_earlier_blocks(
    condition: TableS2Condition,
) -> None:
    torch.manual_seed(0)
    encoder = build_encoder(condition, width_multiplier=1 / 64)
    features = encoder(torch.randn(4, 3, 32, 32))
    features[-1].sum().backward()
    assert all(
        parameter.grad is None for block in encoder.blocks[:-1] for parameter in block.parameters()
    )
    assert all(parameter.grad is not None for parameter in encoder.blocks[-1].parameters())


def test_vicreg_matches_unbiased_covariance_and_view_averaged_std() -> None:
    first = torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    second = first + 1.0
    assert vicreg_loss(first, second).item() == pytest.approx(27.0)
    collapsed = torch.zeros_like(first)
    assert vicreg_loss(collapsed, collapsed).item() == pytest.approx(25.0 * (1.0 - 0.01))


def test_vicreg_gradients_match_finite_differences() -> None:
    generator = torch.Generator().manual_seed(7)
    first = torch.randn(4, 3, generator=generator, dtype=torch.double, requires_grad=True)
    second = torch.randn(4, 3, generator=generator, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(vicreg_loss, (first, second))


def test_vicreg_constant_half_precision_views_have_finite_gradients() -> None:
    first = torch.zeros((4, 3), dtype=torch.float16, requires_grad=True)
    second = torch.ones_like(first, requires_grad=True)
    loss = vicreg_loss(first, second)
    loss.backward()
    assert torch.isfinite(loss)
    assert first.grad is not None and torch.isfinite(first.grad).all()
    assert second.grad is not None and torch.isfinite(second.grad).all()


def _read_metrics(metrics_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in metrics_path.read_text().splitlines()]


@pytest.mark.parametrize("condition", CONDITIONS)
def test_smoke_logs_metrics_and_loads_test_once_after_validation(
    condition: TableS2Condition, tmp_path: Path
) -> None:
    config = TableS2Config()
    loaders = synthetic_loaders(config.for_smoke(), seed=0)
    metrics_path = tmp_path / "rlab-metrics.jsonl"
    test_loads = 0

    def once_after_validation() -> Iterable[EvalBatch]:
        nonlocal test_loads
        test_loads += 1
        latest = _read_metrics(metrics_path)[-1]
        assert latest["phase"] == "val"
        assert isinstance(latest["val/probe_acc_final"], float)
        return loaders.test()

    run_experiment(
        config,
        condition=condition,
        seed=0,
        save_dir=tmp_path,
        smoke=True,
        loaders=replace(loaders, test=once_after_validation),
        metrics_path=metrics_path,
    )
    assert test_loads == 1
    start, train, validation, test = _read_metrics(metrics_path)
    assert [row["step"] for row in (start, train, validation, test)] == [0, 1, 1, 1]
    assert train["train/steps"] == 1
    assert train["train/samples"] == 4
    step_loss = train["train/loss_l1"]
    assert isinstance(step_loss, float) and math.isfinite(step_loss)
    accuracy = test["test/probe_acc_final"]
    assert isinstance(accuracy, float) and 0 <= accuracy <= 1
    ratio = test["dim_pr_final"]
    assert isinstance(ratio, float) and math.isfinite(ratio) and ratio >= 1
