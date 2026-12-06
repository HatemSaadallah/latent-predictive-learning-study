import json
from collections.abc import Sequence
from pathlib import Path

import numpy
import pytest

from neuroscience_project.lpl.spiking_config import (
    AnalysisSettings,
    InputGroup,
    SpikingCondition,
    load_spiking_config,
)
from neuroscience_project.lpl.spiking_export import (
    SPIKE_FRAME,
    bin_spikes,
    group_mean_weights,
    read_spikes,
)
from neuroscience_project.lpl.spiking_figures import build_figure
from neuroscience_project.lpl.spiking_measure import (
    SpikingRecording,
    readout_r2,
    recording_metrics,
    relative_selectivity,
    signal_selectivity,
)
from neuroscience_project.lpl.spiking_results import load_spiking_results, verdicts
from neuroscience_project.slides.style import save_figure

CONFIG_PATH = Path("research/experiments/spiking/config.yaml")
# run_snn.sh of the authors' repository, with seed 123 and the output folder filled in.
AUTHORS_LPL_COMMAND = (
    "--quiet --seed 123 --simtime 100000 --dir out --sparseness 0.1 --ampa 1 --ne 100 --ni 25 "
    "--wext 0.15 --wee 0.0 --wei 0.5 --wii 0.4 --wie 0.5 --psize 100 --plen 4 --tau_mean 600 "
    "--tau_sigma2 30 --phi 1 --lambda 1 --zeta 1e-3 --kappa 10 --eta 1e-2 "
    "--tau_weight_decay 1e9 --ieplastic"
)
ANALYSIS = AnalysisSettings(
    window_seconds=10,
    bin_seconds=0.025,
    lasso_alpha=0.1,
    test_fraction=0.05,
    selective_threshold=0.5,
)


def parsed(arguments: Sequence[str]) -> list[float | str]:
    values: list[float | str] = []
    for argument in arguments:
        try:
            values.append(float(argument))
        except ValueError:
            values.append(argument)
    return values


def flag_value(arguments: list[str], name: str) -> str:
    return arguments[arguments.index(name) + 1]


def write_spike_file(path: Path, steps_per_second: int, spikes: list[tuple[int, int]]) -> None:
    frames = numpy.array([(steps_per_second, 0), *spikes], dtype=SPIKE_FRAME)
    frames.tofile(path)


def test_lpl_arguments_equal_the_authors_run_script() -> None:
    config = load_spiking_config(CONFIG_PATH)
    arguments = config.simulator_arguments(SpikingCondition.LPL, 123, Path("out"))
    assert parsed(arguments) == parsed(AUTHORS_LPL_COMMAND.split())


def test_pred_off_only_zeroes_the_predictive_term() -> None:
    config = load_spiking_config(CONFIG_PATH)
    lpl = config.simulator_arguments(SpikingCondition.LPL, 123, Path("out"))
    pred_off = config.simulator_arguments(SpikingCondition.PRED_OFF, 123, Path("out"))
    changed = [name for name, a, b in zip(lpl, lpl[1:], pred_off[1:], strict=False) if a != b]
    assert changed == ["--phi"]
    assert flag_value(pred_off, "--phi") == "0"


def test_inhibition_off_runs_without_inhibitory_neurons() -> None:
    config = load_spiking_config(CONFIG_PATH)
    arguments = config.simulator_arguments(SpikingCondition.INHIB_OFF, 123, Path("out"))
    assert flag_value(arguments, "--ni") == "0"
    assert "--ieplastic" not in arguments


def test_fixed_inhibition_keeps_the_neurons_but_not_their_plasticity() -> None:
    config = load_spiking_config(CONFIG_PATH)
    arguments = config.simulator_arguments(SpikingCondition.INHIB_FIXED, 123, Path("out"))
    assert flag_value(arguments, "--ni") == "25"
    assert "--ieplastic" not in arguments


def test_read_spikes_returns_only_the_window(tmp_path: Path) -> None:
    path = tmp_path / "exc.0.spk"
    write_spike_file(path, 10000, [(5000, 1), (10000, 2), (15000, 3), (20000, 4)])
    spikes = read_spikes(path, 1.0, 2.0)
    assert spikes.seconds.tolist() == [1.0, 1.5]
    assert spikes.units.tolist() == [2, 3]


def test_read_spikes_refuses_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "exc.0.spk"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        read_spikes(path, 0.0, 1.0)


def test_bin_spikes_counts_per_bin_and_column() -> None:
    seconds = numpy.array([100.01, 100.02, 100.03, 100.26])
    columns = numpy.array([0, 0, 1, 1])
    counts = bin_spikes(seconds, columns, 2, 100.0, 0.25, 4)
    assert counts.tolist() == [[2, 1], [0, 1], [0, 0], [0, 0]]


def test_group_mean_weights_averages_each_input_group() -> None:
    weights = numpy.array([[1.0, 0.0], [3.0, 0.0], [0.0, 2.0], [0.0, 4.0]])
    assert group_mean_weights(weights, 2).tolist() == [[2.0, 0.0], [0.0, 3.0]]


def test_selectivity_is_one_for_a_neuron_wired_to_the_signal_only() -> None:
    group_weights = numpy.zeros((len(InputGroup), 2))
    group_weights[InputGroup.P1, 0] = 0.3
    group_weights[InputGroup.P2, 1] = 0.3
    assert signal_selectivity(group_weights, InputGroup.P1)[0] == pytest.approx(1.0)
    assert relative_selectivity(group_weights).tolist() == pytest.approx([-1.0, 1.0])


def synthetic_recording(seed: int) -> SpikingRecording:
    """Neuron 0 follows P1, neuron 1 follows P2, the rest fire independently of every input."""
    generator = numpy.random.default_rng(seed)
    bins = 400
    inputs = generator.poisson(20.0, size=(bins, len(InputGroup))).astype(float)
    activity = generator.poisson(2.0, size=(bins, 6)).astype(float)
    activity[:, 0] = inputs[:, InputGroup.P1]
    activity[:, 1] = inputs[:, InputGroup.P2]
    group_weights = numpy.full((len(InputGroup), 6), 0.1)
    return SpikingRecording(activity, inputs, group_weights, inhibitory_rate=float("nan"))


def test_readout_recovers_a_signal_a_neuron_carries() -> None:
    recording = synthetic_recording(seed=0)
    carried = readout_r2(recording.activity, recording.inputs[:, InputGroup.P1], ANALYSIS)
    absent = readout_r2(recording.activity, recording.inputs[:, InputGroup.P1_CONTROL], ANALYSIS)
    assert carried > 0.9
    assert absent < 0.2


def test_metrics_leave_out_the_inhibitory_rate_of_a_network_without_inhibition() -> None:
    metrics = recording_metrics(synthetic_recording(seed=0), ANALYSIS)
    assert "rate/inh" not in metrics
    assert metrics["participation_ratio"] > 1.0


def test_recording_survives_saving(tmp_path: Path) -> None:
    recording = synthetic_recording(seed=1)
    recording.save(tmp_path / "recording.npz")
    loaded = SpikingRecording.load(tmp_path / "recording.npz")
    assert numpy.array_equal(loaded.activity, recording.activity)
    assert numpy.array_equal(loaded.inputs, recording.inputs)


def metrics_row(condition: str, seed: int, **overrides: float) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "step": 100000,
        "condition": condition,
        "seed": seed,
        "selectivity/p1_median": 0.05,
        "selectivity/p2_median": 0.05,
        "rate/exc_mean": 5.0,
        "participation_ratio": 10.0,
        "selective_fraction": 0.1,
        "r2/p1": 0.0,
        "r2/p1_control": 0.0,
        "r2/p2": 0.0,
        "r2/p2_control": 0.0,
    }
    row.update(overrides)
    return row


def paper_like_rows(seed: int) -> list[dict[str, float | str]]:
    """Metrics shaped like the paper's Fig. 5: every criterion should hold."""
    selective = {"selectivity/p1_median": 0.6, "selectivity/p2_median": 0.5}
    readable = {"r2/p1": 0.7, "r2/p2": 0.6, "selective_fraction": 0.8}
    return [
        metrics_row("lpl", seed, **selective, **readable),
        metrics_row("pred_off", seed),
        metrics_row("hebb_off", seed, **{"rate/exc_mean": 0.01}),
        metrics_row("inhib_off", seed, **{"rate/exc_mean": 40.0, "participation_ratio": 2.0}),
        metrics_row("inhib_fixed", seed),
    ]


def write_rows(path: Path, rows: list[dict[str, float | str]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_paper_like_metrics_support_every_criterion(tmp_path: Path) -> None:
    rows = paper_like_rows(123) + paper_like_rows(124)
    results = load_spiking_results([write_rows(tmp_path / "metrics.jsonl", rows)])
    assert [verdict.supported for verdict in verdicts(results)] == [True] * 7


def test_one_seed_below_the_selectivity_floor_falsifies_k1(tmp_path: Path) -> None:
    rows = paper_like_rows(123) + paper_like_rows(124)
    rows[5]["selectivity/p2_median"] = 0.1
    results = load_spiking_results([write_rows(tmp_path / "metrics.jsonl", rows)])
    judged = {verdict.criterion: verdict.supported for verdict in verdicts(results)}
    assert judged["K1"] is False


def test_an_undefined_participation_ratio_does_not_support_k5(tmp_path: Path) -> None:
    rows = paper_like_rows(123)
    del rows[3]["participation_ratio"]
    results = load_spiking_results([write_rows(tmp_path / "metrics.jsonl", rows)])
    judged = {verdict.criterion: verdict.supported for verdict in verdicts(results)}
    assert judged["K5"] is False


def test_figure_is_written_from_run_folders(tmp_path: Path) -> None:
    run_dirs = []
    for row in paper_like_rows(123):
        run_dir = tmp_path / f"{row['condition']}-s123"
        run_dir.mkdir()
        write_rows(run_dir / "metrics.jsonl", [row])
        synthetic_recording(seed=0).save(run_dir / "recording.npz")
        run_dirs.append(run_dir)
    results = load_spiking_results([run_dir / "metrics.jsonl" for run_dir in run_dirs])
    written = save_figure(build_figure(results, run_dirs), tmp_path / "figures", "spiking_summary")
    assert all(path.stat().st_size > 0 for path in written)
