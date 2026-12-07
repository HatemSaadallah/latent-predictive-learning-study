"""The spiking runs' metrics over seeds, and the verdicts on K1–K7 (plan §2.4).

Every criterion must hold in each seed separately. A metric a run could not define (the
participation ratio of a silent network) is NaN here, and a comparison with NaN fails, so an
undefined value never supports a criterion.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy

from neuroscience_project.lpl.convnet_results import read_rows
from neuroscience_project.lpl.spiking_config import SpikingCondition
from neuroscience_project.lpl.swap_results import Verdict

SELECTIVITY_P1 = "selectivity/p1_median"
SELECTIVITY_P2 = "selectivity/p2_median"
RATE = "rate/exc_mean"
INHIBITORY_RATE = "rate/inh"
PARTICIPATION_RATIO = "participation_ratio"
SELECTIVE_FRACTION = "selective_fraction"
READOUTS = {"r2/p1": "r2/p1_control", "r2/p2": "r2/p2_control"}
PER_SEED_METRICS = (
    SELECTIVITY_P1,
    SELECTIVITY_P2,
    RATE,
    INHIBITORY_RATE,
    PARTICIPATION_RATIO,
    *READOUTS,
    *READOUTS.values(),
    SELECTIVE_FRACTION,
)

# The cutoffs of plan §2.4.
SELECTIVITY_FLOOR = 0.2
ABLATION_SHARE = 0.5
SILENT_RATE_HZ = 1.0
MAX_RATE_HZ = 50.0
EXCESS_RATE_FACTOR = 3.0
DIMENSION_SHARE = 0.5
READOUT_FLOOR = 0.3
READOUT_MARGIN = 0.2

LOSES_SELECTIVITY = (
    SpikingCondition.PRED_OFF,
    SpikingCondition.HEBB_OFF,
    SpikingCondition.INHIB_FIXED,
)
INTERMEDIATE_RATE = (
    SpikingCondition.LPL,
    SpikingCondition.PRED_OFF,
    SpikingCondition.INHIB_FIXED,
)


@dataclass(frozen=True)
class SpikingResults:
    """One metrics row per (condition, seed)."""

    runs: dict[tuple[SpikingCondition, int], dict[str, float]]

    def seeds(self) -> list[int]:
        return sorted({seed for _, seed in self.runs})

    def values(self, condition: SpikingCondition, metric: str) -> numpy.ndarray:
        """The metric in every seed, in seed order; NaN where a run did not define it."""
        per_seed: list[float] = []
        for seed in self.seeds():
            metrics = self.runs.get((condition, seed))
            if metrics is None:
                raise ValueError(f"missing spiking run for condition {condition}, seed {seed}")
            per_seed.append(metrics.get(metric, numpy.nan))
        return numpy.array(per_seed, dtype=float)

    def metric_names(self) -> list[str]:
        return sorted({name for metrics in self.runs.values() for name in metrics})


def load_spiking_results(metrics_files: list[Path]) -> SpikingResults:
    runs: dict[tuple[SpikingCondition, int], dict[str, float]] = {}
    for path in metrics_files:
        for row in read_rows(path):
            key = (SpikingCondition(str(row["condition"])), int(row["seed"]))
            ignored = ("condition", "seed", "step", "time")
            runs[key] = {name: float(value) for name, value in row.items() if name not in ignored}
    return SpikingResults(runs)


def per_seed_rows(results: SpikingResults) -> list[dict[str, object]]:
    """One row per run, with NaN for any undefined metric."""
    rows: list[dict[str, object]] = []
    for (condition, seed), metrics in sorted(results.runs.items()):
        row: dict[str, object] = {"condition": condition.value, "seed": seed}
        for metric in PER_SEED_METRICS:
            row[metric] = metrics.get(metric, numpy.nan)
        rows.append(row)
    return rows


def rounded(values: numpy.ndarray) -> str:
    return str(numpy.round(values, 3).tolist())


def selectivity_verdicts(results: SpikingResults) -> list[Verdict]:
    """K1 (LPL is selective) and K2 (the three ablations lose at least half of it)."""
    lpl = {m: results.values(SpikingCondition.LPL, m) for m in (SELECTIVITY_P1, SELECTIVITY_P2)}
    selective = all(bool((values >= SELECTIVITY_FLOOR).all()) for values in lpl.values())
    lost = True
    details = []
    for condition in LOSES_SELECTIVITY:
        for metric, reference in lpl.items():
            ablated = results.values(condition, metric)
            lost = lost and bool((ablated <= ABLATION_SHARE * reference).all())
            details.append(f"{condition} {metric.split('/')[1]} {rounded(ablated)}")
    lpl_detail = f"LPL P1 {rounded(lpl[SELECTIVITY_P1])}, P2 {rounded(lpl[SELECTIVITY_P2])}"
    return [Verdict("K1", selective, lpl_detail), Verdict("K2", lost, "; ".join(details))]


def rate_verdicts(results: SpikingResults) -> list[Verdict]:
    """K3 (silent without the Hebbian term, intermediate otherwise) and K4 (excess without I)."""
    silent = results.values(SpikingCondition.HEBB_OFF, RATE)
    in_range = bool((silent < SILENT_RATE_HZ).all())
    details = [f"hebb_off {rounded(silent)} Hz"]
    for condition in INTERMEDIATE_RATE:
        rates = results.values(condition, RATE)
        in_range = in_range and bool(((rates >= SILENT_RATE_HZ) & (rates <= MAX_RATE_HZ)).all())
        details.append(f"{condition} {rounded(rates)}")
    lpl = results.values(SpikingCondition.LPL, RATE)
    uninhibited = results.values(SpikingCondition.INHIB_OFF, RATE)
    excessive = bool((uninhibited >= EXCESS_RATE_FACTOR * lpl).all())
    excess_detail = f"inhib_off {rounded(uninhibited)} Hz against LPL {rounded(lpl)}"
    return [Verdict("K3", in_range, "; ".join(details)), Verdict("K4", excessive, excess_detail)]


def dimension_verdict(results: SpikingResults) -> Verdict:
    lpl = results.values(SpikingCondition.LPL, PARTICIPATION_RATIO)
    uninhibited = results.values(SpikingCondition.INHIB_OFF, PARTICIPATION_RATIO)
    fixed = results.values(SpikingCondition.INHIB_FIXED, PARTICIPATION_RATIO)
    drops = bool((uninhibited <= DIMENSION_SHARE * lpl).all())
    kept = bool((fixed >= DIMENSION_SHARE * lpl).all())
    detail = (
        f"PR LPL {rounded(lpl)}, inhib_off {rounded(uninhibited)}, inhib_fixed {rounded(fixed)}"
    )
    return Verdict("K5", drops and kept, detail)


def readout_verdict(results: SpikingResults) -> Verdict:
    supported = True
    details = []
    for signal, control in READOUTS.items():
        signal_r2 = results.values(SpikingCondition.LPL, signal)
        control_r2 = results.values(SpikingCondition.LPL, control)
        readable = bool((signal_r2 >= READOUT_FLOOR).all())
        above_control = bool((signal_r2 >= control_r2 + READOUT_MARGIN).all())
        supported = supported and readable and above_control
        details.append(f"{signal} {rounded(signal_r2)} against control {rounded(control_r2)}")
    return Verdict("K6", supported, "; ".join(details))


def selective_fraction_verdict(results: SpikingResults) -> Verdict:
    lpl = results.values(SpikingCondition.LPL, SELECTIVE_FRACTION)
    uninhibited = results.values(SpikingCondition.INHIB_OFF, SELECTIVE_FRACTION)
    detail = f"selective fraction LPL {rounded(lpl)}, inhib_off {rounded(uninhibited)}"
    return Verdict("K7", bool((lpl > uninhibited).all()), detail)


def verdicts(results: SpikingResults) -> list[Verdict]:
    """K1–K7 of plan §2.4, each judged in every seed."""
    if not results.seeds():
        raise ValueError("no spiking runs loaded")
    return [
        *selectivity_verdicts(results),
        *rate_verdicts(results),
        dimension_verdict(results),
        readout_verdict(results),
        selective_fraction_verdict(results),
    ]
