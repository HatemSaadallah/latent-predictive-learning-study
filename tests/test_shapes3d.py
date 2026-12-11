import csv
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from matplotlib.container import BarContainer
from torch import Tensor

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.shapes3d_config import Shapes3DConfig
from neuroscience_project.lpl.shapes3d_data import (
    CLIP_FRAMES,
    FACTOR_NAMES,
    SHAPE_FACTOR,
    IntArray,
    Shapes3DData,
    generate_trajectories,
    split_trajectories,
)
from neuroscience_project.lpl.shapes3d_figures import (
    CosineMatrix,
    EvaluationRow,
    EvaluationSettings,
    evaluate,
    read_final_rows,
    render_figures,
    score_figure,
)
from neuroscience_project.lpl.shapes3d_run import run_experiment, synthetic_data
from neuroscience_project.lpl.shapes3d_summary import (
    SUMMARY_FILE,
    VERDICTS_FILE,
    hue_topology_rho,
    summarise_runs,
    write_summary_csv,
    write_verdicts,
)

TINY_CARDINALITIES = (2, 2, 2, 2, 4, 2)


@pytest.fixture(scope="module", autouse=True)
def limit_threads_for_tiny_inputs() -> Iterator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


@pytest.fixture
def shapes() -> Shapes3DData:
    labels = np.indices(TINY_CARDINALITIES, dtype=np.int64).reshape(len(FACTOR_NAMES), -1).T
    random = np.random.default_rng(42)
    images = random.integers(0, 256, size=(len(labels), 4, 4, 3), dtype=np.uint8)
    return Shapes3DData.from_arrays(
        images, labels, batch_size=16, val_blocks=24, test_blocks=24, total_blocks=96
    )


def test_clip_walk_is_repeatable_and_keeps_shape_fixed() -> None:
    clips, hue_orders = generate_trajectories(TINY_CARDINALITIES, num_clips=48, seed=2)
    repeated, repeated_orders = generate_trajectories(TINY_CARDINALITIES, num_clips=48, seed=2)

    assert clips.shape == (48, CLIP_FRAMES, len(FACTOR_NAMES))
    np.testing.assert_array_equal(clips, repeated)
    for order, repeated_order in zip(hue_orders, repeated_orders, strict=True):
        np.testing.assert_array_equal(order, repeated_order)
    changes = np.diff(clips, axis=1) != 0
    assert np.any(changes)
    assert np.all(changes.any(axis=1).sum(axis=1) <= 1)
    assert not changes[..., SHAPE_FACTOR].any()


def test_trajectory_splits_keep_author_block_ranges() -> None:
    width = 17
    rows = np.arange(36 * width)
    split = split_trajectories(rows, batch_size=16, val_blocks=20, test_blocks=10)

    np.testing.assert_array_equal(split.train[:, 0], np.arange(5) * width)
    np.testing.assert_array_equal(split.val[:, 0], np.arange(6, 25) * width)
    np.testing.assert_array_equal(split.test[:, 0], np.arange(26, 35) * width)


def test_frames_use_training_channel_normalization(shapes: Shapes3DData) -> None:
    training = shapes.frames(np.unique(shapes.train_blocks))

    assert training.shape[1:] == (3, 4, 4)
    torch.testing.assert_close(training.mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        training.std(dim=(0, 2, 3), correction=0), torch.ones(3), atol=1e-6, rtol=0
    )


def test_evaluate_separates_fit_and_scored_images(shapes: Shapes3DData) -> None:
    encoded_rows: list[IntArray] = []

    def encode(ids: IntArray) -> Tensor:
        encoded_rows.append(ids)
        return torch.as_tensor(shapes.factors[ids], dtype=torch.float32)

    settings = EvaluationSettings(eval_max_images=64, probe_epochs=2, rsm_contexts=8)
    metrics = evaluate(shapes, encode, split="validation", seed=3, settings=settings)

    fit, scored = encoded_rows
    assert np.isin(fit, shapes.train_blocks).all()
    assert np.isin(scored, shapes.val_blocks).all()
    assert np.intersect1d(fit, scored).size == 0
    assert 0.0 <= metrics.shape_linear_probe_accuracy <= 1.0
    json.dumps(asdict(metrics), allow_nan=False)


def test_factor_representations_score_as_disentangled(shapes: Shapes3DData) -> None:
    def encode(ids: IntArray) -> Tensor:
        return torch.as_tensor(shapes.factors[ids], dtype=torch.float32)

    settings = EvaluationSettings(eval_max_images=64, probe_epochs=1, vote_batch_size=16)
    metrics = evaluate(shapes, encode, split="validation", seed=3, settings=settings)

    assert metrics.disentanglement_score is not None
    assert metrics.disentanglement_score > 0.9


def test_rsm_compares_matched_contexts(shapes: Shapes3DData) -> None:
    def encode(ids: IntArray) -> Tensor:
        first_factor = shapes.factors[ids, 0].reshape(-1, 1)
        return torch.as_tensor(first_factor, dtype=torch.float32)

    settings = EvaluationSettings(eval_max_images=64, probe_epochs=1)
    metrics = evaluate(shapes, encode, split="validation", seed=3, settings=settings)

    matrix = metrics.cosine_rsms["floor_hue"]
    assert matrix[0][0] == pytest.approx(1.0)
    assert matrix[1][1] == pytest.approx(1.0)
    assert matrix[1][0] == matrix[0][1] == pytest.approx(-1.0)
    assert metrics.rsm_context_counts["floor_hue"][0][1] > 0


def test_synthetic_pred_off_run_logs_evaluation_and_saves_checkpoint(tmp_path: Path) -> None:
    config = Shapes3DConfig(
        conditions=(Condition.PRED_OFF,),
        seeds=(0,),
        warmup_epochs=0,
        epochs=1,
        steps_per_epoch=1,
        batch_size=2,
        eval_batch_size=4,
        eval_max_images=16,
        probe_epochs=1,
        vote_repeats=1,
        vote_batch_size=4,
        rsm_contexts=2,
    )
    data = synthetic_data(config)
    metrics_path = tmp_path / "metrics.jsonl"
    run_experiment(config, tmp_path, torch.device("cpu"), data=data, metrics_path=metrics_path)

    metrics = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    phases = [(entry["step"], entry["phase"]) for entry in metrics]
    assert phases == [
        (0, "setup"),
        (0, "start"),
        (1, "train"),
        (1, "validation"),
        (1, "test"),
        (1, "complete"),
    ]
    assert metrics[2]["train/pred_l8"] == 0.0
    assert metrics[3]["final"] is True
    assert set(metrics[3]["cosine_rsms"]) == set(FACTOR_NAMES)
    checkpoint = torch.load(tmp_path / "checkpoints" / "pred_off-seed0.pt", weights_only=True)
    assert checkpoint["step"] == 1
    assert checkpoint["blocks"]


def test_figures_render_all_requested_panels(tmp_path: Path) -> None:
    conditions = (Condition.LPL, Condition.PRED_OFF, Condition.RANDOM_INIT, Condition.PIXELS)
    metrics_path = tmp_path / "metrics.jsonl"
    with metrics_path.open("w", encoding="utf-8") as metrics:
        for condition in conditions:
            row = {
                "condition": condition,
                "seed": 3,
                "step": 78,
                "phase": "validation",
                "final": True,
                "shape_linear_probe_accuracy": 0.5,
                "disentanglement_score": 0.6,
                "cosine_rsms": {factor: [[1.0, None], [None, 1.0]] for factor in FACTOR_NAMES},
            }
            metrics.write(json.dumps(row) + "\n")
    rows = read_final_rows([metrics_path])
    output = tmp_path / "figures"
    render_figures(rows, output)

    panels = ("edfig4c", "edfig4d", "edfig5b", "edfig5c", "edfig5d", "edfig5e")
    assert {path.stem for path in output.glob("*.pdf")} == set(panels)
    assert {path.stem for path in output.glob("*.png")} == set(panels)


def test_shape_probe_panel_displays_pixels_accuracy() -> None:
    rows = [
        EvaluationRow(
            condition=condition,
            seed=0,
            step=0,
            shape_linear_probe_accuracy=accuracy,
            disentanglement_score=None,
            cosine_rsms={},
        )
        for condition, accuracy in (
            (Condition.LPL, 0.9),
            (Condition.PRED_OFF, 0.45),
            (Condition.RANDOM_INIT, 0.25),
            (Condition.PIXELS, 0.98),
        )
    ]
    axis = score_figure(rows, "test", shape_probe=True).axes[0]
    assert [tick.get_text() for tick in axis.get_xticklabels()] == [
        "LPL",
        "Pred. off",
        "Random",
        "Pixels",
    ]
    bars = [container for container in axis.containers if isinstance(container, BarContainer)]
    assert [bar.patches[0].get_height() for bar in bars] == pytest.approx([0.9, 0.45, 0.25, 0.98])


def test_hue_topology_rho_uses_wraparound_and_excludes_diagonal() -> None:
    matrix: CosineMatrix = []
    for first in range(10):
        row: list[float | None] = []
        for second in range(10):
            separation = abs(first - second)
            distance = min(separation, 10 - separation)
            row.append(-100.0 if first == second else 1 - distance / 5)
        matrix.append(row)
    matrix[0][9] = matrix[9][0] = None

    assert hue_topology_rho(matrix) == pytest.approx(1.0)


def test_hue_topology_rho_is_undefined_for_constant_off_diagonal() -> None:
    matrix: CosineMatrix = [
        [1.0 if first == second else 0.0 for second in range(10)] for first in range(10)
    ]

    assert hue_topology_rho(matrix) is None


def test_summary_exports_both_splits_with_repo_relative_provenance(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "test-run"
    run.mkdir(parents=True)
    metrics_path = run / "metrics.jsonl"
    matrix = [[0.0] * 10 for _ in range(10)]
    with metrics_path.open("w", encoding="utf-8") as metrics:
        for split in ("validation", "test"):
            record = {
                "condition": "lpl",
                "final": True,
                "phase": split,
                "seed": 0,
                "step": 78,
                "shape_linear_probe_accuracy": 0.94,
                "disentanglement_score": 0.55,
                "cosine_rsms": {factor: matrix for factor in FACTOR_NAMES},
            }
            metrics.write(json.dumps(record) + "\n")
    rows = summarise_runs([run], tmp_path)
    csv_path = tmp_path / SUMMARY_FILE
    json_path = tmp_path / VERDICTS_FILE
    write_summary_csv(rows, csv_path)
    write_verdicts(rows, json_path, tmp_path)

    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert [row["split"] for row in csv_rows] == ["validation", "test"]
    assert {row["metrics_path"] for row in csv_rows} == {"runs/test-run/metrics.jsonl"}
    assert all(row["mean_hue_rho"] == "" for row in csv_rows)
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["source_table"] == SUMMARY_FILE
    for split in ("validation", "test"):
        evidence = report["splits"][split]["evidence"][0]
        assert evidence["metrics_path"] == "runs/test-run/metrics.jsonl"
        assert evidence["mean_hue_rho"] is None
