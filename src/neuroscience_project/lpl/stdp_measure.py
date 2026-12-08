"""Weight changes of the STDP protocols (Fig. 6, ED Fig. 7) and the verdicts S1–S3 (plan §2.6).

Each simulation leaves `input_con.0.wmat`, a MatrixMarket matrix with one row per presynaptic
input and one column (the single postsynaptic neuron). In `mk_spikes.py` input j fires at
`t_pair + d_j` with `d = linspace(−interval, interval, inputs)` and the clamped postsynaptic
spike is at `t_pair`, so Δt_j = t_post − t_pre = −d_j: input 0 is the most causal pairing.

Run as a module (from `stdp/run.sh`), it reads every simulation the config lists, writes
`stdp_curves.json` (windows and verdicts) into the run folder and one JSON line per simulation
and per verdict to `$RLAB_METRICS`.
"""

import argparse
import logging
import math
import os
from enum import StrEnum
from pathlib import Path

import numpy
from pydantic import BaseModel
from scipy.io import mmread
from scipy.sparse import csr_matrix

from neuroscience_project.envinfo import RUN_DIR_VARIABLE
from neuroscience_project.lpl.convnet_config import FROZEN
from neuroscience_project.lpl.spiking_export import INPUT_WEIGHTS
from neuroscience_project.lpl.stdp_config import (
    StdpAnalysisSettings,
    StdpConfig,
    StdpGrid,
    StdpRun,
    load_stdp_config,
)
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

CURVES_FILE_NAME = "stdp_curves.json"
SECONDS_TO_MS = 1e3
ALL_SEEDS = "all"


class Criterion(StrEnum):
    S1 = "S1"
    S2 = "S2"
    S3 = "S3"


class Verdict(StrEnum):
    SUPPORTED = "supported"
    FALSIFIED = "falsified"


def delta_t_ms(interval_seconds: float, input_count: int) -> numpy.ndarray:
    """Δt = t_post − t_pre (ms) of each input, in row order of the weight matrix."""
    presynaptic_offsets = numpy.linspace(-interval_seconds, interval_seconds, input_count)
    return -presynaptic_offsets * SECONDS_TO_MS


def read_final_weights(path: Path, input_count: int) -> numpy.ndarray:
    """The weight of every input onto the one neuron; absent entries (pruned at 0) are 0."""
    matrix = csr_matrix(mmread(path)).toarray()
    if matrix.shape != (input_count, 1):
        raise ValueError(f"{path}: expected a {input_count} × 1 matrix, found {matrix.shape}")
    return matrix[:, 0]


class StdpWindow(BaseModel):
    """One simulation's final weights against Δt."""

    model_config = FROZEN

    run: StdpRun
    initial_weight: float
    delta_t_ms: list[float]
    final_weights: list[float]

    def absolute_change(self) -> numpy.ndarray:
        return numpy.asarray(self.final_weights) - self.initial_weight

    def relative_change(self) -> numpy.ndarray:
        """(w_final − w_init) / w_init, the quantity S1–S3 judge."""
        return self.absolute_change() / self.initial_weight


def load_window(run_dir: Path, run: StdpRun, config: StdpConfig) -> StdpWindow:
    input_count = config.simulator.psize
    weights = read_final_weights(run_dir / run.relative_dir / INPUT_WEIGHTS, input_count)
    offsets = delta_t_ms(run.interval_seconds, input_count)
    return StdpWindow(
        run=run,
        initial_weight=config.simulator.wext,
        delta_t_ms=offsets.tolist(),
        final_weights=weights.tolist(),
    )


def band_mean(window: StdpWindow, band_ms: tuple[float, float]) -> float:
    """Mean relative change over the inputs with Δt inside the band (inclusive)."""
    offsets = numpy.asarray(window.delta_t_ms)
    low, high = band_ms
    inside = (offsets >= low) & (offsets <= high)
    if not inside.any():
        raise ValueError(f"no input has Δt in [{low}, {high}] ms for {window.run.name}")
    return float(window.relative_change()[inside].mean())


def band_mean_if_covered(window: StdpWindow, band_ms: tuple[float, float]) -> float:
    """`band_mean`, or NaN when the protocol's Δt range does not reach the whole band.

    The 20 ms protocols end at Δt = −20 ms, so the anti-causal band [−40, −20] ms is
    undefined for them rather than an error.
    """
    low, high = band_ms
    if low < min(window.delta_t_ms) or high > max(window.delta_t_ms):
        return float("nan")
    return band_mean(window, band_ms)


def change_near(window: StdpWindow, target_ms: float) -> float:
    """Relative change of the input whose Δt is closest to the target."""
    distances = numpy.abs(numpy.asarray(window.delta_t_ms) - target_ms)
    return float(window.relative_change()[int(distances.argmin())])


def peak_delta_t_ms(window: StdpWindow) -> float:
    """Δt of the largest relative change (the first, if several are equal)."""
    return window.delta_t_ms[int(window.relative_change().argmax())]


def window_mean(window: StdpWindow) -> float:
    return float(window.relative_change().mean())


def window_metrics(window: StdpWindow, analysis: StdpAnalysisSettings) -> dict[str, float | str]:
    """The scalars logged to $RLAB_METRICS for one simulation."""
    run = window.run
    offset = analysis.pair_offset_ms
    return {
        "grid": run.grid.value,
        "seed": run.seed,
        "frequency_hz": run.frequency_hz,
        "interval_ms": run.interval_seconds * SECONDS_TO_MS,
        "initial_mean": run.initial_mean,
        "initial_sigma2": run.initial_sigma2,
        "dw_causal_band": band_mean_if_covered(window, analysis.causal_band_ms),
        "dw_anticausal_band": band_mean_if_covered(window, analysis.anticausal_band_ms),
        "dw_plus_offset": change_near(window, offset),
        "dw_minus_offset": change_near(window, -offset),
        "peak_delta_t_ms": peak_delta_t_ms(window),
        "dw_window_mean": window_mean(window),
    }


class CriterionResult(BaseModel):
    """One criterion in one seed, or over every seed when `seed` is None."""

    model_config = FROZEN

    criterion: Criterion
    seed: int | None
    verdict: Verdict
    detail: str


def find_window(
    windows: list[StdpWindow],
    grid: StdpGrid,
    seed: int,
    frequency_hz: float,
    initial_mean: float,
    initial_sigma2: float,
) -> StdpWindow:
    for window in windows:
        run = window.run
        same_point = (
            run.grid is grid
            and run.seed == seed
            and math.isclose(run.frequency_hz, frequency_hz)
            and math.isclose(run.initial_mean, initial_mean)
            and math.isclose(run.initial_sigma2, initial_sigma2)
        )
        if same_point:
            return window
    point = f"{grid} seed {seed} {frequency_hz} Hz mean {initial_mean} σ² {initial_sigma2}"
    raise LookupError(f"no simulation for {point}")


def verdict_of(supported: bool) -> Verdict:
    return Verdict.SUPPORTED if supported else Verdict.FALSIFIED


def judge_s1(
    windows: list[StdpWindow], analysis: StdpAnalysisSettings, seed: int
) -> CriterionResult:
    """Causal window: LTP for pre-before-post, LTD for post-before-pre, peak at Δt > 0."""
    selection = analysis.s1
    window = find_window(
        windows,
        selection.grid,
        seed,
        selection.frequency_hz,
        selection.initial_mean,
        selection.initial_sigma2,
    )
    tolerance = analysis.no_change_tolerance
    causal = band_mean(window, analysis.causal_band_ms)
    anticausal = band_mean(window, analysis.anticausal_band_ms)
    peak = peak_delta_t_ms(window)
    supported = causal > tolerance and anticausal < -tolerance and peak > 0
    detail = f"causal {causal:+.4f}, anti-causal {anticausal:+.4f}, peak at {peak:+.2f} ms"
    return CriterionResult(
        criterion=Criterion.S1, seed=seed, verdict=verdict_of(supported), detail=detail
    )


def judge_s2(
    windows: list[StdpWindow],
    analysis: StdpAnalysisSettings,
    seed: int,
    frequencies_hz: list[float],
) -> CriterionResult:
    """High rates potentiate both timings; low rates depress anti-causal pairs."""
    selection = analysis.s2
    tolerance = analysis.no_change_tolerance
    offset = analysis.pair_offset_ms
    high = [rate for rate in frequencies_hz if rate >= analysis.high_frequency_hz]
    low = [rate for rate in frequencies_hz if rate <= analysis.low_frequency_hz]
    if not high or not low:
        raise ValueError("S2 needs at least one high and one low pairing frequency")
    failures: list[str] = []
    for rate in frequencies_hz:
        window = find_window(
            windows, selection.grid, seed, rate, selection.initial_mean, selection.initial_sigma2
        )
        plus = change_near(window, offset)
        minus = change_near(window, -offset)
        both_timings = f"{rate:g} Hz: Δw(+{offset:g} ms) {plus:+.4f}, Δw(−) {minus:+.4f}"
        if rate in high and not (plus > tolerance and minus > tolerance):
            failures.append(both_timings)
        if rate in low and not minus < -tolerance:
            failures.append(both_timings)
    detail = "; ".join(failures) if failures else "every frequency as predicted"
    return CriterionResult(
        criterion=Criterion.S2, seed=seed, verdict=verdict_of(not failures), detail=detail
    )


def judge_s3(
    windows: list[StdpWindow],
    analysis: StdpAnalysisSettings,
    seed: int,
    frequencies_hz: list[float],
) -> CriterionResult:
    """A higher initial mean trace gives a lower window-mean change at every frequency."""
    selection = analysis.s3
    tolerance = analysis.no_change_tolerance
    failures: list[str] = []
    for rate in frequencies_hz:
        low_window = find_window(
            windows, selection.grid, seed, rate, selection.low_mean, selection.initial_sigma2
        )
        high_window = find_window(
            windows, selection.grid, seed, rate, selection.high_mean, selection.initial_sigma2
        )
        gap = window_mean(low_window) - window_mean(high_window)
        if not gap > tolerance:
            failures.append(f"{rate:g} Hz: gap {gap:+.4f}")
    detail = "; ".join(failures) if failures else "lower change for the higher mean everywhere"
    return CriterionResult(
        criterion=Criterion.S3, seed=seed, verdict=verdict_of(not failures), detail=detail
    )


def across_seeds(per_seed: list[CriterionResult]) -> CriterionResult:
    """Supported only if every seed supports it (plan §2 rule)."""
    falsified = [result.seed for result in per_seed if result.verdict is Verdict.FALSIFIED]
    detail = f"falsified in seeds {falsified}" if falsified else "supported in every seed"
    return CriterionResult(
        criterion=per_seed[0].criterion,
        seed=None,
        verdict=verdict_of(not falsified),
        detail=detail,
    )


def judge_all(windows: list[StdpWindow], config: StdpConfig) -> list[CriterionResult]:
    """S1–S3 for every seed, each followed by its all-seed verdict."""
    analysis = config.analysis
    s2_rates = config.grids[analysis.s2.grid].frequencies_hz
    s3_rates = config.grids[analysis.s3.grid].frequencies_hz
    s1 = [judge_s1(windows, analysis, seed) for seed in config.seeds]
    s2 = [judge_s2(windows, analysis, seed, s2_rates) for seed in config.seeds]
    s3 = [judge_s3(windows, analysis, seed, s3_rates) for seed in config.seeds]
    results: list[CriterionResult] = []
    for per_seed in (s1, s2, s3):
        results += [*per_seed, across_seeds(per_seed)]
    return results


class StdpCurves(BaseModel):
    """Everything the figures and the CSVs need: every window and every verdict."""

    model_config = FROZEN

    windows: list[StdpWindow]
    results: list[CriterionResult]


def measure(run_dir: Path, config: StdpConfig) -> StdpCurves:
    windows = [load_window(run_dir, run, config) for run in config.runs()]
    return StdpCurves(windows=windows, results=judge_all(windows, config))


def log_metrics(curves: StdpCurves, analysis: StdpAnalysisSettings) -> None:
    """One line per simulation (step = its index), then one per verdict."""
    with MetricsWriter() as writer:
        for step, window in enumerate(curves.windows):
            writer.log(step, **window_metrics(window, analysis))
        verdict_step = len(curves.windows)
        for result in curves.results:
            seed = ALL_SEEDS if result.seed is None else result.seed
            writer.log(
                verdict_step,
                criterion=result.criterion.value,
                seed=seed,
                verdict=result.verdict.value,
                detail=result.detail,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the STDP windows and judge S1–S3.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None, help="default: $RLAB_RUN_DIR")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_stdp_config(args.config)
    run_dir = args.run_dir or Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    curves = measure(run_dir, config)
    (run_dir / CURVES_FILE_NAME).write_text(curves.model_dump_json(indent=1) + "\n")
    log_metrics(curves, config.analysis)
    for result in curves.results:
        seed = ALL_SEEDS if result.seed is None else result.seed
        log.info("%s seed %s: %s (%s)", result.criterion, seed, result.verdict, result.detail)


if __name__ == "__main__":
    main()
