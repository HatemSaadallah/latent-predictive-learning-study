"""Evaluate frozen Shapes3D representations and draw ED Figs. 4c-d and 5b-e."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from torch import Tensor, nn
from torch.nn import functional

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.shapes3d_data import (
    FACTOR_NAMES,
    SHAPE_FACTOR,
    IntArray,
    Shapes3DData,
)

CosineMatrix = list[list[float | None]]
Split = Literal["validation", "test"]
FIGURE_ROWS = {
    Condition.PIXELS: "b",
    Condition.LPL: "c",
    Condition.PRED_OFF: "d",
    Condition.RANDOM_INIT: "e",
}
CONDITION_LABELS = {
    Condition.LPL: "LPL",
    Condition.PRED_OFF: "Pred. off",
    Condition.RANDOM_INIT: "Random",
    Condition.PIXELS: "Pixels",
}


@dataclass(frozen=True)
class EvaluationSettings:
    eval_max_images: int = 4096
    probe_epochs: int = 20
    vote_repeats: int = 40
    vote_batch_size: int = 32
    rsm_contexts: int = 100


@dataclass(frozen=True)
class FeatureSet:
    features: Tensor
    factors: IntArray


@dataclass(frozen=True)
class EvaluationMetrics:
    shape_linear_probe_accuracy: float
    disentanglement_score: float | None
    cosine_rsms: dict[str, CosineMatrix]
    rsm_context_counts: dict[str, list[list[int]]]


class EvaluationRow(BaseModel):
    condition: Condition
    seed: int
    step: int
    shape_linear_probe_accuracy: float
    disentanglement_score: float | None
    cosine_rsms: dict[str, CosineMatrix]
    metrics_path: Path | None = Field(default=None, exclude=True)


def _sample_rows(rows: IntArray, count: int, generator: np.random.Generator) -> IntArray:
    return generator.choice(rows, min(len(rows), count), replace=False)


def _fit_probe(train: FeatureSet, classes: int, epochs: int, seed: int) -> nn.Linear:
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        probe = nn.Linear(train.features.shape[1], classes)
    labels = torch.from_numpy(train.factors[:, SHAPE_FACTOR])
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    for _ in range(epochs):
        for inputs, targets in zip(train.features.split(512), labels.split(512), strict=True):
            optimizer.zero_grad(set_to_none=True)
            loss = functional.cross_entropy(probe(inputs), targets)
            loss.backward()
            optimizer.step()
    return probe


@torch.no_grad()
def _probe_accuracy(probe: nn.Linear, scored: FeatureSet) -> float:
    labels = torch.from_numpy(scored.factors[:, SHAPE_FACTOR])
    prediction = probe(scored.features).argmax(dim=1)
    return (prediction == labels).float().mean().item()


def _group_votes(
    examples: FeatureSet,
    variance: Tensor,
    settings: EvaluationSettings,
    generator: np.random.Generator,
) -> IntArray:
    """Count the least variable active coordinate when a factor value is fixed."""
    votes = np.zeros((variance.numel(), len(FACTOR_NAMES)), dtype=np.int64)
    active = variance > 0
    for factor, values in enumerate(examples.factors.T):
        groups = [np.flatnonzero(values == value) for value in np.unique(values)]
        groups = [group for group in groups if len(group) >= 2]
        if not groups:
            continue
        group_order = generator.permutation(len(groups))
        for group_index in np.resize(group_order, settings.vote_repeats):
            group = groups[group_index]
            rows = generator.choice(group, settings.vote_batch_size, replace=True)
            features = examples.features[torch.from_numpy(rows)]
            normalized = features.var(dim=0, correction=0) / variance
            normalized[~active] = torch.inf
            coordinate = normalized.argmin().item()
            votes[int(coordinate), factor] += 1
    return votes


def _disentanglement(
    train: FeatureSet,
    held_out: FeatureSet,
    variance: Tensor,
    settings: EvaluationSettings,
    fit_rng: np.random.Generator,
    held_rng: np.random.Generator,
) -> float | None:
    if not (variance > 0).any():
        return None
    train_votes = _group_votes(train, variance, settings, fit_rng)
    scored_votes = _group_votes(held_out, variance, settings, held_rng)
    if not np.all(scored_votes.sum(axis=0) > 0):
        return None
    predicted_factor = train_votes.argmax(axis=1)
    voted_coordinate = train_votes.sum(axis=1) > 0
    correct = scored_votes[np.arange(len(predicted_factor)), predicted_factor][voted_coordinate]
    return float(correct.sum() / scored_votes.sum())


def _cosine_for_factor(
    unit_features: Tensor,
    any_activity: NDArray[np.bool_],
    factors: IntArray,
    factor: int,
    value_order: IntArray,
    max_contexts: int,
    generator: np.random.Generator,
) -> tuple[CosineMatrix, list[list[int]]]:
    fixed_factors = np.delete(factors, factor, axis=1)
    context_ids = np.unique(fixed_factors, axis=0, return_inverse=True)[1]
    rows = [np.flatnonzero(factors[:, factor] == value) for value in value_order]
    size = len(value_order)
    values: CosineMatrix = [[None for _ in range(size)] for _ in range(size)]
    counts = [[0 for _ in range(size)] for _ in range(size)]
    for first, first_rows in enumerate(rows):
        for second in range(first, size):
            second_rows = rows[second]
            _, left, right = np.intersect1d(
                context_ids[first_rows], context_ids[second_rows], return_indices=True
            )
            a = first_rows[left]
            b = second_rows[right]
            valid = any_activity[a] & any_activity[b]
            chosen = _sample_rows(np.flatnonzero(valid), max_contexts, generator)
            if len(chosen) == 0:
                continue
            left_features = unit_features[torch.from_numpy(a[chosen])]
            right_features = unit_features[torch.from_numpy(b[chosen])]
            similarity = (left_features * right_features).sum(dim=1)
            mean_cosine = similarity.clamp(-1, 1).mean().item()
            values[first][second] = values[second][first] = mean_cosine
            counts[first][second] = counts[second][first] = len(chosen)
    return values, counts


def evaluate(
    data: Shapes3DData,
    encode: Callable[[IntArray], Tensor],
    *,
    split: Split,
    seed: int,
    settings: EvaluationSettings = EvaluationSettings(),
) -> EvaluationMetrics:
    """Fit readouts and centering on train images, then score held-out trajectory frames."""
    fit_rng = np.random.default_rng(seed)
    held_rng = np.random.default_rng([seed, int(split == "test") + 1])
    train_ids = np.unique(data.train_blocks)
    held_blocks = data.val_blocks if split == "validation" else data.test_blocks
    fit_ids = _sample_rows(train_ids, min(settings.eval_max_images, len(train_ids) // 2), fit_rng)
    held_ids = np.setdiff1d(np.unique(held_blocks), fit_ids)
    scored_ids = _sample_rows(held_ids, settings.eval_max_images, held_rng)
    if not len(fit_ids) or not len(scored_ids):
        raise ValueError(f"{split} needs separate training and scoring images")
    train = FeatureSet(encode(fit_ids), data.factors[fit_ids])
    scored = FeatureSet(encode(scored_ids), data.factors[scored_ids])
    probe = _fit_probe(train, data.factor_values[SHAPE_FACTOR], settings.probe_epochs, seed)
    accuracy = _probe_accuracy(probe, scored)
    variance = train.features.var(dim=0, correction=0)
    score = _disentanglement(train, scored, variance, settings, fit_rng, held_rng)
    centered = scored.features - train.features.mean(dim=0)
    unit = functional.normalize(centered, dim=1)
    any_activity = (unit != 0).any(dim=1).numpy()
    rsms: dict[str, CosineMatrix] = {}
    context_counts: dict[str, list[list[int]]] = {}
    for index, name in enumerate(FACTOR_NAMES):
        values, counts = _cosine_for_factor(
            unit,
            any_activity,
            scored.factors,
            index,
            data.permutations[index],
            settings.rsm_contexts,
            held_rng,
        )
        rsms[name] = values
        context_counts[name] = counts
    return EvaluationMetrics(accuracy, score, rsms, context_counts)


def read_final_rows(paths: list[Path], split: Split = "validation") -> list[EvaluationRow]:
    """Select the final evaluation for each condition/seed across the given JSONL files."""
    final_rows: dict[tuple[Condition, int], EvaluationRow] = {}
    for path in paths:
        metrics_path = path / "metrics.jsonl" if path.is_dir() else path
        with metrics_path.open(encoding="utf-8") as metrics:
            for line in metrics:
                entry = json.loads(line)
                if entry.get("phase") != split or not entry.get("final"):
                    continue
                row = EvaluationRow.model_validate(entry)
                key = row.condition, row.seed
                previous = final_rows.get(key)
                if (
                    previous is not None
                    and row.step == previous.step
                    and row.model_dump() != previous.model_dump()
                ):
                    name = f"{row.condition}/{row.seed}"
                    raise ValueError(f"Conflicting final {split} records for {name}")
                if previous is None or row.step > previous.step:
                    row.metrics_path = metrics_path
                    final_rows[key] = row
    if not final_rows:
        raise ValueError(f"No final {split} records found")
    return sorted(final_rows.values(), key=lambda row: (row.condition, row.seed))


def _save(figure: Figure, path: Path) -> None:
    FigureCanvasAgg(figure)
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")


def score_figure(rows: list[EvaluationRow], split: Split, *, shape_probe: bool) -> Figure:
    """Create the shape probe or disentanglement panel with per-seed points."""
    figure = Figure(figsize=(4.5, 3.2), layout="constrained")
    axis = figure.add_subplot()
    for position, condition in enumerate(CONDITION_LABELS):
        group = [row for row in rows if row.condition == condition]
        if shape_probe:
            scores = [row.shape_linear_probe_accuracy for row in group]
        else:
            scores = [
                row.disentanglement_score for row in group if row.disentanglement_score is not None
            ]
        if not scores:
            axis.text(position, 0.02, "–", ha="center", color="#595959")
            continue
        sem = float(np.std(scores, ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else None
        color = "#ee7733" if condition == Condition.LPL else "#aaaaaa"
        axis.bar(position, np.mean(scores), width=0.63, yerr=sem, color=color, capsize=3)
        jitter = np.linspace(-0.15, 0.15, len(scores)) if len(scores) > 1 else np.zeros(1)
        axis.scatter(position + jitter, scores, s=12, color="#242424", zorder=3)
    axis.set_xticks(range(len(CONDITION_LABELS)), list(CONDITION_LABELS.values()))
    axis.set_ylim(0, 1.08)
    axis.set_yticks(np.linspace(0, 1, 6), [f"{value}%" for value in range(0, 101, 20)])
    label = "Shape linear probe accuracy" if shape_probe else "Kim & Mnih disentanglement"
    axis.set(title=f"{split.capitalize()} · {label}", ylabel="Seed mean ± SEM")
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def _mean_rsm(rows: list[EvaluationRow], name: str) -> NDArray[np.float64]:
    matrices = np.asarray([row.cosine_rsms[name] for row in rows], dtype=np.float64)
    counts = np.isfinite(matrices).sum(axis=0)
    means = np.full(counts.shape, np.nan)
    return np.divide(np.nansum(matrices, axis=0), counts, out=means, where=counts > 0)


def _draw_rsms(rows: list[EvaluationRow], split: Split, condition: Condition, output: Path) -> None:
    figure = Figure(figsize=(10, 2.2), layout="constrained")
    axes = [
        figure.add_subplot(1, len(FACTOR_NAMES), index + 1) for index in range(len(FACTOR_NAMES))
    ]
    color_map = colormaps["viridis"].with_extremes(bad="#eeeeee")
    color_scale = Normalize(vmin=0, vmax=1)
    for index, name in enumerate(FACTOR_NAMES):
        axis = axes[index]
        matrix = _mean_rsm(rows, name)
        axis.imshow(matrix, cmap=color_map, norm=color_scale, interpolation="nearest")
        axis.set(title=name.replace("_", " ").capitalize(), xticks=[], yticks=[])
    color_key = ScalarMappable(norm=color_scale, cmap=color_map)
    figure.colorbar(color_key, ax=axes, label="Cosine similarity", shrink=0.6)
    figure.suptitle(f"{split.capitalize()} · {CONDITION_LABELS[condition]}")
    _save(figure, output)


def render_figures(rows: list[EvaluationRow], output: Path, split: Split = "validation") -> None:
    """Write PNG and PDF panels, averaging each available matrix entry across seeds."""
    output.mkdir(parents=True, exist_ok=True)
    _save(score_figure(rows, split, shape_probe=True), output / "edfig4c")
    _save(score_figure(rows, split, shape_probe=False), output / "edfig4d")
    for condition, panel in FIGURE_ROWS.items():
        matching = [row for row in rows if row.condition == condition]
        if matching:
            _draw_rsms(matching, split, condition, output / f"edfig5{panel}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics", type=Path, nargs="+", required=True, help="JSONL files or run directories"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    render_figures(read_final_rows(args.metrics, args.split), args.out, args.split)


if __name__ == "__main__":
    main()
