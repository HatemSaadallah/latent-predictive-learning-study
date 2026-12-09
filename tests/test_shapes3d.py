import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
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
    EvaluationSettings,
    evaluate,
    read_final_rows,
    render_figures,
)
from neuroscience_project.lpl.shapes3d_run import run_experiment, synthetic_data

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
