"""Read one Auryn simulation folder into a `SpikingRecording`.

Auryn's binary spike files (`*.spk`, written by `BinarySpikeMonitor`) are a sequence of 8-byte
frames of two unsigned 32-bit integers. The first frame is a header: (time steps per second,
version code). Every other frame is one spike: (time in steps, neuron index), in time order.
Weights (`*.wmat`) are MatrixMarket coordinate files, rows = presynaptic neurons; population
rates (`*.prate`) are text, one "time rate" line per sample.
"""

import bisect
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy
from scipy.io import mmread
from scipy.sparse import csr_matrix

from neuroscience_project.lpl.spiking_config import SpikingConfig
from neuroscience_project.lpl.spiking_measure import SpikingRecording

SPIKE_FRAME = numpy.dtype([("step", "<u4"), ("unit", "<u4")])
# The authors' notebook shifts spike times by this before binning (`t - t_start - 1e-4`).
BIN_OFFSET_SECONDS = 1e-4
INPUT_SPIKES = "input_group.0.spk"
EXCITATORY_SPIKES = "exc.0.spk"
INPUT_WEIGHTS = "input_con.0.wmat"
INHIBITORY_RATE = "inh.0.prate"
INPUT_SPIKE_END_TOLERANCE_SECONDS = 1.0


@dataclass(frozen=True)
class Spikes:
    """Spike times (s) and the index of the unit that fired, one entry per spike."""

    seconds: numpy.ndarray
    units: numpy.ndarray


def read_spikes(
    path: Path, start_seconds: float, stop_seconds: float, *, check_end: bool = False
) -> Spikes:
    """Spikes with start ≤ t < stop. Only the window is read, not the multi-gigabyte file."""
    size = path.stat().st_size
    frame_count, trailing_bytes = divmod(size, SPIKE_FRAME.itemsize)
    if frame_count == 0:
        if check_end:
            raise ValueError(
                f"{path}: no spike timestamp available, expected stop {stop_seconds} s"
            )
        raise ValueError(f"{path} is empty: no Auryn header")
    frames = numpy.memmap(path, dtype=SPIKE_FRAME, mode="r", shape=(frame_count,))
    steps_per_second = float(frames[0]["step"])
    spikes = frames[1:]
    last_timestamp = None
    if check_end:
        if spikes.size == 0:
            raise ValueError(
                f"{path}: no spike timestamp available, expected stop {stop_seconds} s"
            )
        last_timestamp = int(spikes[-1]["step"]) / steps_per_second
        if last_timestamp < stop_seconds - INPUT_SPIKE_END_TOLERANCE_SECONDS:
            raise ValueError(
                f"{path} is truncated: last spike timestamp {last_timestamp} s, "
                f"expected stop {stop_seconds} s"
            )
    if trailing_bytes:
        message = f"{path} ends with an incomplete Auryn spike frame"
        if last_timestamp is not None:
            message += f": last spike timestamp {last_timestamp} s, expected stop {stop_seconds} s"
        raise ValueError(message)
    # bisect touches about 30 frames; numpy.searchsorted would first convert the whole column.
    steps = spikes["step"]
    first = bisect.bisect_left(steps, math.ceil(start_seconds * steps_per_second))
    last = bisect.bisect_left(steps, math.ceil(stop_seconds * steps_per_second))
    window = numpy.asarray(spikes[first:last])
    return Spikes(window["step"] / steps_per_second, window["unit"].astype(int))


def bin_spikes(
    seconds: numpy.ndarray,
    columns: numpy.ndarray,
    column_count: int,
    start_seconds: float,
    bin_seconds: float,
    bin_count: int,
) -> numpy.ndarray:
    """Spike counts, time bins × columns, with the notebook's bin edges.

    A spike exactly at the window's start falls into the last bin, as in the notebook, where
    its index −1 wraps around.
    """
    shifted = seconds - start_seconds - BIN_OFFSET_SECONDS
    rows = numpy.floor_divide(shifted, bin_seconds).astype(int) % bin_count
    counts = numpy.zeros((bin_count, column_count))
    numpy.add.at(counts, (rows, columns), 1.0)
    return counts


def group_mean_weights(weights: numpy.ndarray, group_count: int) -> numpy.ndarray:
    """Mean weight from each input group to each neuron (groups × neurons), zeros included."""
    grouped = weights.reshape(group_count, -1, weights.shape[1])
    return grouped.mean(axis=1)


def final_inhibitory_rate(simulation_dir: Path) -> float:
    path = simulation_dir / INHIBITORY_RATE
    if not path.exists():
        return float("nan")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="loadtxt: input contained no data")
        samples = numpy.loadtxt(path, ndmin=2)
    if samples.size == 0:
        return float("nan")
    return float(samples[-1, 1])


def load_recording(
    simulation_dir: Path, config: SpikingConfig, end_seconds: float | None = None
) -> SpikingRecording:
    """Bin the window ending at `end_seconds` (or the configured end) and load final weights."""
    network = config.network
    analysis = config.analysis
    stop = config.simulated_seconds if end_seconds is None else end_seconds
    start = stop - analysis.window_seconds
    bin_count = round(analysis.window_seconds / analysis.bin_seconds)
    # Input neurons keep firing even when the excitatory population goes silent.
    inputs = read_spikes(simulation_dir / INPUT_SPIKES, start, stop, check_end=True)
    excitatory = read_spikes(simulation_dir / EXCITATORY_SPIKES, start, stop)
    input_groups = inputs.units // network.population_size
    weights = csr_matrix(mmread(simulation_dir / INPUT_WEIGHTS)).toarray()
    return SpikingRecording(
        activity=bin_spikes(
            excitatory.seconds,
            excitatory.units,
            network.excitatory,
            start,
            analysis.bin_seconds,
            bin_count,
        ),
        inputs=bin_spikes(
            inputs.seconds,
            input_groups,
            network.input_groups,
            start,
            analysis.bin_seconds,
            bin_count,
        ),
        group_weights=group_mean_weights(weights, network.input_groups),
        inhibitory_rate=final_inhibitory_rate(simulation_dir),
    )
