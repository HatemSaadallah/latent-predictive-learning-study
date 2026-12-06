"""The quantities of Fig. 5c–h from one spiking run, as the authors' notebook computes them.

Everything is measured on the last `window_seconds` of the simulation: the binned spike counts
of the excitatory neurons and of the five input populations, and the input → excitatory weights
at the end.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score

from neuroscience_project.lpl.probe import participation_ratio
from neuroscience_project.lpl.spiking_config import AnalysisSettings, InputGroup

# The notebook's guard against 0 / 0 for a neuron with no weight from either group.
RELATIVE_EPSILON = 1e-9
SIGNALS = {InputGroup.P1: InputGroup.P1_CONTROL, InputGroup.P2: InputGroup.P2_CONTROL}


@dataclass(frozen=True)
class SpikingRecording:
    """What the measurements need from one run.

    activity: spike counts, time bins × excitatory neurons.
    inputs: spike counts, time bins × input groups.
    group_weights: mean input weight, input groups × excitatory neurons (absent synapses count
        as zero, as in the notebook).
    inhibitory_rate: population rate of the inhibitory neurons at the end (Hz); NaN without them.
    """

    activity: numpy.ndarray
    inputs: numpy.ndarray
    group_weights: numpy.ndarray
    inhibitory_rate: float

    def save(self, path: Path) -> None:
        numpy.savez_compressed(
            path,
            activity=self.activity.astype(numpy.uint8),
            inputs=self.inputs.astype(numpy.uint16),
            group_weights=self.group_weights,
            inhibitory_rate=self.inhibitory_rate,
        )

    @staticmethod
    def load(path: Path) -> "SpikingRecording":
        with numpy.load(path) as stored:
            return SpikingRecording(
                activity=stored["activity"].astype(float),
                inputs=stored["inputs"].astype(float),
                group_weights=stored["group_weights"],
                inhibitory_rate=float(stored["inhibitory_rate"]),
            )


def relative_difference(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    """(a − b) / (a + b), per neuron: +1 only a, −1 only b."""
    return (first - second) / (first + second + RELATIVE_EPSILON)


def signal_selectivity(group_weights: numpy.ndarray, signal: InputGroup) -> numpy.ndarray:
    """Per neuron: the weight from a signal against the weight from its shuffled control."""
    return relative_difference(group_weights[signal], group_weights[SIGNALS[signal]])


def relative_selectivity(group_weights: numpy.ndarray) -> numpy.ndarray:
    """Per neuron: P2 against P1 (Fig. 5g–h)."""
    return relative_difference(group_weights[InputGroup.P2], group_weights[InputGroup.P1])


def firing_rates(activity: numpy.ndarray, window_seconds: float) -> numpy.ndarray:
    return activity.sum(axis=0) / window_seconds


def readout_r2(activity: numpy.ndarray, target: numpy.ndarray, analysis: AnalysisSettings) -> float:
    """R² of a Lasso from the activity to one input group, on the held-out end of the window."""
    train_bins = int((1.0 - analysis.test_fraction) * activity.shape[0])
    model = Lasso(alpha=analysis.lasso_alpha)
    model.fit(activity[:train_bins], target[:train_bins])
    predicted = model.predict(activity[train_bins:])
    return float(r2_score(target[train_bins:], predicted))


def recording_metrics(recording: SpikingRecording, analysis: AnalysisSettings) -> dict[str, float]:
    """Every scalar the criteria K1–K7 use, for one run; undefined ones are left out."""
    rates = firing_rates(recording.activity, analysis.window_seconds)
    relative = relative_selectivity(recording.group_weights)
    selective = numpy.abs(relative) > analysis.selective_threshold
    metrics = {
        "rate/exc_mean": float(rates.mean()),
        "rate/exc_max": float(rates.max()),
        "selective_fraction": float(selective.mean()),
        "relative_selectivity/median": float(numpy.median(relative)),
    }
    if not math.isnan(recording.inhibitory_rate):
        metrics["rate/inh"] = recording.inhibitory_rate
    # Methods eq. 11, the same function as the conv net's; None when the network is silent.
    ratio = participation_ratio(torch.from_numpy(recording.activity))
    if ratio is not None:
        metrics["participation_ratio"] = ratio
    for group in InputGroup:
        name = group.name.lower()
        metrics[f"weight/{name}_mean"] = float(recording.group_weights[group].mean())
        metrics[f"r2/{name}"] = readout_r2(recording.activity, recording.inputs[:, group], analysis)
    for signal in SIGNALS:
        selectivity = signal_selectivity(recording.group_weights, signal)
        metrics[f"selectivity/{signal.name.lower()}_median"] = float(numpy.median(selectivity))
    return metrics
