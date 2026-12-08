"""STDP protocol analysis (plan §1.7, criteria S1–S3) on synthetic Auryn weight matrices."""

import csv
import math
from collections.abc import Callable
from pathlib import Path

import numpy
import pytest
from scipy.io import mmwrite
from scipy.sparse import coo_matrix

from neuroscience_project.lpl.spiking_export import INPUT_WEIGHTS
from neuroscience_project.lpl.stdp_config import (
    StdpConfig,
    StdpGrid,
    StdpRun,
    load_stdp_config,
    runs_table,
)
from neuroscience_project.lpl.stdp_figures import (
    CURVES_CSV_NAME,
    VERDICTS_CSV_NAME,
    write_outputs,
)
from neuroscience_project.lpl.stdp_measure import (
    Criterion,
    StdpCurves,
    StdpWindow,
    Verdict,
    delta_t_ms,
    measure,
    read_final_weights,
    window_metrics,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "research/experiments/stdp/config.yaml"
# Relative weight change as a function of Δt (ms) for one run.
WindowShape = Callable[[numpy.ndarray, StdpRun], numpy.ndarray]


def paper_like_shape(offsets: numpy.ndarray, run: StdpRun) -> numpy.ndarray:
    """Causal window (Fig. 6a), all-LTP at ≥ 20 Hz, shifted down by a higher initial mean."""
    potentiation = 0.4 * numpy.exp(-(((offsets - 13.0) / 12.0) ** 2))
    depression = 0.25 * numpy.exp(-(((offsets + 30.0) / 15.0) ** 2))
    high_rate_boost = 0.6 if run.frequency_hz >= 20 else 0.0
    return potentiation - depression + high_rate_boost - 0.002 * run.initial_mean


def mirrored_shape(offsets: numpy.ndarray, run: StdpRun) -> numpy.ndarray:
    return paper_like_shape(-offsets, run)


def rate_blind_shape(offsets: numpy.ndarray, run: StdpRun) -> numpy.ndarray:
    without_rate = run.model_copy(update={"frequency_hz": 1.0})
    return paper_like_shape(offsets, without_rate)


def mean_blind_shape(offsets: numpy.ndarray, run: StdpRun) -> numpy.ndarray:
    without_mean = run.model_copy(update={"initial_mean": 0.0})
    return paper_like_shape(offsets, without_mean)


def write_weights(path: Path, weights: numpy.ndarray) -> None:
    """A MatrixMarket coordinate file, as Auryn writes; mmwrite insists on a .mtx suffix."""
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = coo_matrix(weights.reshape(-1, 1))
    with_suffix = path.with_name(path.name + ".mtx")
    mmwrite(str(with_suffix), matrix)
    with_suffix.replace(path)


def write_run_tree(run_dir: Path, config: StdpConfig, shape: WindowShape) -> None:
    """One input_con.0.wmat per simulation, where run.sh puts them."""
    initial = config.simulator.wext
    for run in config.runs():
        offsets = delta_t_ms(run.interval_seconds, config.simulator.psize)
        relative = numpy.clip(shape(offsets, run), -1.0, 1.0)
        write_weights(run_dir / run.relative_dir / INPUT_WEIGHTS, initial * (1.0 + relative))


def verdict(curves: StdpCurves, criterion: Criterion) -> Verdict:
    """The all-seed verdict of one criterion."""
    for result in curves.results:
        if result.criterion is criterion and result.seed is None:
            return result.verdict
    raise LookupError(criterion)


@pytest.fixture(scope="module")
def config() -> StdpConfig:
    return load_stdp_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def paper_like_curves(config: StdpConfig, tmp_path_factory: pytest.TempPathFactory) -> StdpCurves:
    run_dir = tmp_path_factory.mktemp("paper_like")
    write_run_tree(run_dir, config, paper_like_shape)
    return measure(run_dir, config)


def curves_for(shape: WindowShape, config: StdpConfig, run_dir: Path) -> StdpCurves:
    write_run_tree(run_dir, config, shape)
    return measure(run_dir, config)


def test_first_input_is_the_most_causal_pairing() -> None:
    offsets = delta_t_ms(20e-3, 100)

    assert offsets[0] == pytest.approx(20.0)
    assert offsets[-1] == pytest.approx(-20.0)
    assert numpy.all(numpy.diff(offsets) < 0)


def test_read_final_weights_returns_the_matrix_market_column(tmp_path: Path) -> None:
    weights = numpy.linspace(0.1, 0.9, 100)
    path = tmp_path / INPUT_WEIGHTS
    write_weights(path, weights)

    assert read_final_weights(path, 100) == pytest.approx(weights)


def test_read_final_weights_rejects_a_matrix_of_the_wrong_size(tmp_path: Path) -> None:
    path = tmp_path / INPUT_WEIGHTS
    write_weights(path, numpy.full(50, 0.5))

    with pytest.raises(ValueError, match="100 × 1"):
        read_final_weights(path, 100)


def test_relative_change_is_measured_against_the_initial_weight(config: StdpConfig) -> None:
    run = config.runs()[0]
    window = StdpWindow(
        run=run, initial_weight=0.5, delta_t_ms=[10.0, -10.0], final_weights=[0.75, 0.25]
    )

    assert window.relative_change() == pytest.approx([0.5, -0.5])
    assert window.absolute_change() == pytest.approx([0.25, -0.25])


def test_config_lists_every_grid_point_for_every_seed(config: StdpConfig) -> None:
    runs = config.runs()
    names = {run.relative_dir for run in runs}

    assert len(runs) == (8 * 3 + 7 * 8) * 3
    assert len(names) == len(runs)


def test_simulator_flags_match_the_authors_long_run_script(config: StdpConfig) -> None:
    run = next(run for run in config.runs() if run.grid is StdpGrid.LONG)
    authors_flags = (
        "--prime 0 --simtime 200 --sparsenes 1 --wext 0.5 --wee 0 --psize 100 --plen 4 "
        "--tau_mean 600 --tau_sigma2 20 --lambda 1 --eta 0.005 --initmean 0 --initsigma2 0"
    )

    assert " ".join(config.simulator_arguments(run)) == f"{authors_flags} --seed 123"
    assert config.spike_arguments(run) == [
        "--freq",
        "10",
        "--pairings",
        "100",
        "--interval",
        "0.05",
    ]


def test_runs_table_has_one_tab_separated_line_per_simulation(config: StdpConfig) -> None:
    lines = runs_table(config).splitlines()

    assert len(lines) == len(config.runs())
    assert all(len(line.split("\t")) == 3 for line in lines)


def test_paper_like_windows_support_s1_s2_s3(paper_like_curves: StdpCurves) -> None:
    verdicts = [verdict(paper_like_curves, criterion) for criterion in Criterion]

    assert verdicts == [Verdict.SUPPORTED] * 3


def test_s1_is_falsified_by_a_mirrored_window(config: StdpConfig, tmp_path: Path) -> None:
    curves = curves_for(mirrored_shape, config, tmp_path)

    assert verdict(curves, Criterion.S1) is Verdict.FALSIFIED


def test_s2_is_falsified_without_high_frequency_potentiation(
    config: StdpConfig, tmp_path: Path
) -> None:
    curves = curves_for(rate_blind_shape, config, tmp_path)

    assert verdict(curves, Criterion.S2) is Verdict.FALSIFIED


def test_s3_is_falsified_when_the_initial_mean_has_no_effect(
    config: StdpConfig, tmp_path: Path
) -> None:
    curves = curves_for(mean_blind_shape, config, tmp_path)

    assert verdict(curves, Criterion.S3) is Verdict.FALSIFIED


def test_anticausal_band_is_undefined_for_the_20_ms_protocol(
    paper_like_curves: StdpCurves, config: StdpConfig
) -> None:
    windows = paper_like_curves.windows
    short = next(window for window in windows if window.run.grid is StdpGrid.FREQUENCY)
    long = next(window for window in windows if window.run.grid is StdpGrid.LONG)

    assert math.isnan(float(window_metrics(short, config.analysis)["dw_anticausal_band"]))
    assert not math.isnan(float(window_metrics(long, config.analysis)["dw_anticausal_band"]))


def test_curves_survive_a_json_round_trip(paper_like_curves: StdpCurves) -> None:
    text = paper_like_curves.model_dump_json()

    assert StdpCurves.model_validate_json(text) == paper_like_curves


def test_figures_and_tables_are_written(
    paper_like_curves: StdpCurves, config: StdpConfig, tmp_path: Path
) -> None:
    written = write_outputs(paper_like_curves, config, tmp_path)
    with (tmp_path / CURVES_CSV_NAME).open() as handle:
        curve_rows = list(csv.DictReader(handle))
    with (tmp_path / VERDICTS_CSV_NAME).open() as handle:
        verdict_rows = list(csv.DictReader(handle))

    assert all(path.stat().st_size > 0 for path in written)
    assert len([path for path in written if path.suffix == ".png"]) == 4
    assert len(curve_rows) == len(config.runs()) * config.simulator.psize
    assert len(verdict_rows) == len(Criterion) * (len(config.seeds) + 1)
