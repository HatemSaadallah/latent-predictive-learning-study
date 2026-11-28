import json
from pathlib import Path

import numpy
import pytest
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from neuroscience_project.lpl.toy import (
    RunSpec,
    SingleNeuronSimulation,
    Snapshot,
    build_run_specs,
    default_linear_init,
    next_cluster_signs,
    sample_balanced_points,
    selectivity,
    simulate_seed,
)
from neuroscience_project.lpl.toy_config import (
    DataConfig,
    PanelConfig,
    Rule,
    ToyConfig,
    load_toy_config,
)
from neuroscience_project.lpl.toy_run import TRAJECTORIES_FILE_NAME, main, run_metrics

REPO_CONFIG = Path(__file__).parents[1] / "research/experiments/toy/config.yaml"
DATA = DataConfig(cluster_centre=1.0, sigma_x=0.1, chains=200, validation_points=10_000)


def _config(panels: dict[str, PanelConfig], steps: int = 100, seeds: list[int] | None = None):
    return ToyConfig.model_validate(
        {
            "seeds": seeds or [0],
            "validation_seed_offset": 1000,
            "device": "cpu",
            "data": DATA.model_dump(),
            "training": {
                "steps": steps,
                "base_learning_rate": 0.01,
                "weight_decay": 0.15,
                "variance_epsilon": 1e-8,
                "log_every": steps // 2,
                "activity_window": steps // 2,
            },
            "panels": {name: panel.model_dump() for name, panel in panels.items()},
            "smoke": {"seeds": [0], "steps": 10, "activity_window": 5},
        }
    )


def _all_rules_panel(max_log_sigma: float = 1.0) -> PanelConfig:
    grid = {"start": max_log_sigma - 2.0, "stop": max_log_sigma, "num": 3, "spacing": "log10"}
    return PanelConfig.model_validate(
        {"rules": list(Rule), "sigma_y": grid, "crossover_probability": 0.3}
    )


def _notebook_hebbian_loss(a: Tensor) -> Tensor:
    a_center = a.mean(dim=0).detach()
    variance = ((a - a_center) ** 2).sum(dim=0) / (a.shape[0] - 1) + 1e-8
    return (-torch.log(variance)).mean()


def _notebook_trainer(rule: Rule, initial: Tensor, inputs: list[Tensor], lr: float) -> Tensor:
    """The notebook's `trainer` loop for one run, replayed on a given input sequence."""
    net = nn.Linear(2, 1, bias=False)
    net.weight.data = initial[None, :].clone()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=0.15)
    for x, new_x in zip(inputs[:-1], inputs[1:], strict=True):
        y = net(x)
        y_next = net(new_x)
        if rule is Rule.OJA:
            oja = (lr * y_next * (new_x - y_next * net.weight.data)).mean(dim=0)
            net.weight.data += oja - lr * 0.15 * net.weight.data
            continue
        loss = torch.zeros(())
        if rule in (Rule.LPL, Rule.PRED_OFF):
            loss = loss + _notebook_hebbian_loss(y_next)
        if rule in (Rule.LPL, Rule.HEBB_OFF):
            loss = loss + nn.MSELoss()(y_next, y.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.weight.data[0]


def test_vectorised_runs_match_the_notebook_trainer_step_for_step() -> None:
    # σ_y = 0.1, 1, 10, so the lr = min(0.01, 0.01 / σ_y) scaling is exercised.
    config = _config({"panel": _all_rules_panel()}, steps=1000)
    specs = build_run_specs(config)
    simulation = SingleNeuronSimulation(config, specs, seed=3)
    initial_weights = simulation.weights.clone()
    inputs = [simulation.points.clone()]
    for _ in range(30):
        simulation.step()
        inputs.append(simulation.points.clone())
    for index, spec in enumerate(specs):
        lr = min(0.01, 0.01 / spec.sigma_y)
        run_inputs = [points[index] for points in inputs]
        expected = _notebook_trainer(spec.rule, initial_weights[index], run_inputs, lr)
        torch.testing.assert_close(simulation.weights[index], expected, rtol=1e-5, atol=1e-6)


def _runs_by_grid_point(specs: list[RunSpec]) -> dict[tuple[str, int], list[int]]:
    runs: dict[tuple[str, int], list[int]] = {}
    for index, spec in enumerate(specs):
        runs.setdefault((spec.panel, spec.grid_index), []).append(index)
    return runs


def _assert_shared_across_rules(values: Tensor, specs: list[RunSpec]) -> None:
    for indices in _runs_by_grid_point(specs).values():
        for index in indices[1:]:
            assert torch.equal(values[index], values[indices[0]])


def test_rules_at_a_grid_point_see_identical_training_inputs() -> None:
    config = _config({"a": _all_rules_panel(), "b": _all_rules_panel(0.0)}, steps=1000)
    specs = build_run_specs(config)
    simulation = SingleNeuronSimulation(config, specs, seed=4)
    _assert_shared_across_rules(simulation.points, specs)
    for _ in range(20):
        simulation.step()
        _assert_shared_across_rules(simulation.points, specs)


def test_rules_at_a_grid_point_share_validation_points_and_initial_weights() -> None:
    config = _config({"a": _all_rules_panel(), "b": _all_rules_panel(0.0)}, steps=1000)
    specs = build_run_specs(config)
    simulation = SingleNeuronSimulation(config, specs, seed=4)
    _assert_shared_across_rules(simulation.validation_points, specs)
    _assert_shared_across_rules(simulation.validation_signs, specs)
    _assert_shared_across_rules(simulation.weights, specs)


def test_different_grid_points_get_their_own_inputs() -> None:
    config = _config({"a": _all_rules_panel(), "b": _all_rules_panel()}, steps=1000)
    specs = build_run_specs(config)
    simulation = SingleNeuronSimulation(config, specs, seed=4)
    simulation.step()
    first_runs = [indices[0] for indices in _runs_by_grid_point(specs).values()]
    for position, index in enumerate(first_runs):
        for other in first_runs[position + 1 :]:
            assert not torch.equal(simulation.points[index], simulation.points[other])


def test_chains_keep_their_cluster_without_crossovers() -> None:
    generator = torch.Generator().manual_seed(0)
    signs = torch.tensor([[1.0, -1.0] * 50])
    after = next_cluster_signs(signs, torch.tensor([0.0]), generator)
    assert torch.equal(after, signs)


def test_chains_always_switch_with_crossover_probability_one() -> None:
    generator = torch.Generator().manual_seed(0)
    signs = torch.tensor([[1.0, -1.0] * 50])
    after = next_cluster_signs(signs, torch.tensor([1.0]), generator)
    assert torch.equal(after, -signs)


def test_crossover_rate_matches_the_probability() -> None:
    generator = torch.Generator().manual_seed(0)
    signs = torch.ones(1, 100_000)
    after = next_cluster_signs(signs, torch.tensor([0.2]), generator)
    switched_fraction = (after < 0).float().mean().item()
    assert switched_fraction == pytest.approx(0.2, abs=0.005)


def test_sampled_points_have_the_cluster_and_noise_statistics() -> None:
    generator = torch.Generator().manual_seed(0)
    points, signs = sample_balanced_points(torch.tensor([3.0]), 100_000, DATA, generator)
    positive = points[0, signs[0] > 0]
    assert (signs[0] > 0).sum().item() == 50_000
    assert positive[:, 0].mean().item() == pytest.approx(1.0, abs=0.005)
    assert positive[:, 0].std().item() == pytest.approx(0.1, abs=0.005)
    assert points[0, :, 1].std().item() == pytest.approx(3.0, abs=0.05)


def test_selectivity_is_near_its_ceiling_for_a_slow_feature_neuron() -> None:
    generator = torch.Generator().manual_seed(0)
    points, signs = sample_balanced_points(torch.tensor([1.0]), 10_000, DATA, generator)
    chi = selectivity(torch.tensor([[1.0, 0.0]]), points, signs)
    # Cluster means ±1 over a range of about 2 + 2 · 0.1 · 3.9 (notes §2.4).
    assert chi.item() == pytest.approx(0.72, abs=0.02)


def test_selectivity_is_near_zero_for_a_fast_feature_neuron() -> None:
    generator = torch.Generator().manual_seed(0)
    points, signs = sample_balanced_points(torch.tensor([1.0]), 10_000, DATA, generator)
    chi = selectivity(torch.tensor([[0.0, 1.0]]), points, signs)
    assert chi.item() < 0.03


def test_initial_weights_use_the_default_linear_bound() -> None:
    weights = default_linear_init(10_000, torch.Generator().manual_seed(0), "cpu")
    bound = 1.0 / numpy.sqrt(nn.Linear(2, 1).in_features)
    assert weights.abs().max().item() <= bound
    assert weights.abs().max().item() > 0.99 * bound


def test_lpl_reaches_the_slow_feature_fixed_point() -> None:
    panel = PanelConfig(rules=[Rule.LPL], sigma_y=1.0, crossover_probability=0.0)
    result = simulate_seed(_config({"panel": panel}, steps=2000), seed=0)
    weights = result.snapshots[-1].weights[0]
    # w_x* = sqrt(2 / (2 σ_x² + 0.15)) ≈ 3.43 (notes §2.4).
    assert weights[0].abs().item() == pytest.approx(3.43, abs=0.15)
    assert (weights[0].abs() / weights.norm()).item() > 0.99


def test_pred_off_follows_the_high_variance_feature() -> None:
    panel = PanelConfig(rules=[Rule.PRED_OFF], sigma_y=3.0, crossover_probability=0.0)
    result = simulate_seed(_config({"panel": panel}, steps=2000), seed=0)
    assert result.snapshots[-1].selectivity[0].item() < 0.05


def test_same_seed_gives_identical_runs() -> None:
    config = _config({"panel": _all_rules_panel(-1.0)}, steps=20)
    first = simulate_seed(config, seed=5)
    second = simulate_seed(config, seed=5)
    assert torch.equal(first.snapshots[-1].weights, second.snapshots[-1].weights)


def test_different_seeds_give_different_runs() -> None:
    config = _config({"panel": _all_rules_panel(-1.0)}, steps=20)
    first = simulate_seed(config, seed=5)
    second = simulate_seed(config, seed=6)
    assert not torch.equal(first.snapshots[-1].weights, second.snapshots[-1].weights)


def test_repository_config_covers_the_planned_runs() -> None:
    config = load_toy_config(REPO_CONFIG)
    specs = build_run_specs(config)
    # Per seed: Fig. 2b 3 × 50, ED 8a 3 × 50, ED 8b 50, Fig. 2c 3 (plan §1.1).
    assert len(specs) == 353
    assert config.seeds == list(range(10))


def test_smoke_config_keeps_the_panels_and_cuts_seeds_and_steps() -> None:
    config = load_toy_config(REPO_CONFIG)
    smoke = config.for_smoke()
    assert smoke.panels == config.panels
    assert smoke.training.steps == config.smoke.steps
    assert smoke.seeds == config.smoke.seeds


def test_config_rejects_too_few_steps_for_the_largest_sigma() -> None:
    panel = PanelConfig(rules=[Rule.LPL], sigma_y=100.0, crossover_probability=0.0)
    with pytest.raises(ValidationError):
        _config({"panel": panel}, steps=1000)


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    raw = REPO_CONFIG.read_text() + "\nlearning_rate: 0.1\n"
    path = tmp_path / "config.yaml"
    path.write_text(raw)
    with pytest.raises(ValidationError):
        load_toy_config(path)


def _write_tiny_config(path: Path) -> None:
    panels = {
        "single": PanelConfig(
            rules=[Rule.LPL, Rule.HEBB_OFF], sigma_y=0.1, crossover_probability=0
        ),
        "sweep": _all_rules_panel(-1.0),
    }
    config = _config(panels, steps=20, seeds=[0, 1])
    path.write_text(json.dumps(config.model_dump(mode="json")))


def test_entry_point_writes_per_seed_final_rows_and_trajectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "config.yaml"
    _write_tiny_config(config_path)
    metrics_path = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("RLAB_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("RLAB_METRICS", str(metrics_path))
    monkeypatch.setattr("sys.argv", ["toy_run", "--config", str(config_path)])
    main()
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    final_rows = [row for row in rows if "final/single/lpl/00/selectivity" in row]
    traced_rows = [row for row in rows if "train/single/hebb_off/00/activity" in row]
    assert [row["seed"] for row in final_rows] == [0, 1]
    assert all("final/sweep/oja/02/w_y" in row for row in final_rows)
    # Logged from the start: the initial state (step 0) of each seed comes first.
    assert [row["step"] for row in traced_rows] == [0, 10, 20, 0, 10, 20]
    initial_row = traced_rows[0]
    assert "train/single/lpl/00/w_x" in initial_row
    assert "train/single/lpl/00/selectivity" in initial_row
    trajectories = numpy.load(tmp_path / TRAJECTORIES_FILE_NAME)
    # 2 seeds × 3 snapshots (steps 0, 10, 20) × (2 + 4 × 3) runs × 2 weights.
    assert trajectories["weights"].shape == (2, 3, 14, 2)


def test_collapsed_neuron_metrics_leave_out_undefined_direction_and_selectivity() -> None:
    zeros = torch.zeros(1)
    collapsed = Snapshot(
        step=10,
        weights=torch.zeros(1, 2),
        selectivity=torch.tensor([float("nan")]),
        activity=zeros,
        output_variance=zeros,
    )
    spec = RunSpec("panel", Rule.HEBB_OFF, 0, 1.0, 0.0)
    metrics = run_metrics("final", spec, collapsed, 0)
    assert sorted(metrics) == [
        "final/panel/hebb_off/00/activity",
        "final/panel/hebb_off/00/output_variance",
        "final/panel/hebb_off/00/w_x",
        "final/panel/hebb_off/00/w_y",
    ]
