"""The conv-net criteria C1–C7 of the plan (§2.2), judged from the recorded test records.

Readout accuracy, activity and participation ratio are the test-set values (`test/…` rows,
as the paper's `eval.py`). Accuracies are fractions; margins in percentage points are written
as fractions here. Block 8 is the last layer. The cutoffs were fixed before the runs.
"""

from dataclasses import dataclass

import numpy

from neuroscience_project.lpl.convnet import Condition
from neuroscience_project.lpl.convnet_results import BLOCKS, ConditionRuns, SeedSpread
from neuroscience_project.lpl.swap_results import Verdict

READOUT = "probe_acc"
ACTIVITY = "mean_act"
DIMENSIONALITY = "dim_pr"
DEAD_UNITS = "dead_frac"
PAPER_LPL_ACCURACY = 0.594
QUANTITATIVE_BAND = 0.03
BASELINE_MARGIN = 0.05
DEPTH_GAIN = 0.15
DEPTH_SLACK = 0.05
COLLAPSED_ACTIVITY_RATIO = 0.01
CHANCE_CEILING = 0.15
ABLATION_MARGIN = 0.15
COLLAPSED_DIMENSIONALITY = 3.0
ACTIVE_RATIO = 0.10
BEST_BLOCK_LIMIT = 4
SHUFFLE_MARGIN = 0.10
TABLE_ORDER = (
    Condition.LPL,
    Condition.SUPERVISED,
    Condition.LPL_SHUFFLED,
    Condition.PRED_OFF,
    Condition.DECORR_OFF,
    Condition.HEBB_OFF,
    Condition.RANDOM_INIT,
)

SUMMARY_STATISTICS = ("mean", "sem", "sd", "min", "max")

Runs = dict[Condition, ConditionRuns]
Record = dict[str, str | float]


@dataclass(frozen=True)
class TestMeasures:
    """Test-set values of one condition: seed means per block and every seed at block 8."""

    by_block: numpy.ndarray
    last_seeds: numpy.ndarray

    @property
    def last(self) -> float:
        return float(self.by_block[-1])


def defined_means(values: numpy.ndarray) -> numpy.ndarray:
    """Per block, the mean over the seeds with a defined value; NaN where no seed has one."""
    defined = numpy.isfinite(values)
    counts = defined.sum(axis=0)
    totals = numpy.where(defined, values, 0.0).sum(axis=0)
    return numpy.where(counts > 0, totals / numpy.maximum(counts, 1), numpy.nan)


def measures(runs: Runs, condition: Condition, metric: str) -> TestMeasures:
    values = runs[condition].test_by_block(metric).values
    return TestMeasures(defined_means(values), values[:, -1])


def pixel_accuracy(runs: Runs) -> numpy.ndarray:
    """Per seed, the test accuracy of the probe on raw pixels."""
    return runs[Condition.PIXELS].test_pixels().values[:, 0]


def judge_lpl_readout(runs: Runs) -> list[Verdict]:
    """C1, C1q and C2: LPL beats the baselines, matches the paper and improves with depth."""
    lpl = measures(runs, Condition.LPL, READOUT)
    pixels = float(pixel_accuracy(runs).max())
    random_init = float(measures(runs, Condition.RANDOM_INIT, READOUT).last_seeds.max())
    lowest = float(lpl.last_seeds.min())
    beats = lowest > pixels + BASELINE_MARGIN and lowest > random_init + BASELINE_MARGIN
    matches = abs(lpl.last - PAPER_LPL_ACCURACY) <= QUANTITATIVE_BAND
    gain = float(lpl.by_block[3] - lpl.by_block[0])
    best = int(lpl.by_block.argmax())
    below_best = float(lpl.by_block[best] - lpl.last)
    deepens = gain >= DEPTH_GAIN and below_best <= DEPTH_SLACK
    return [
        Verdict(
            "C1",
            beats,
            f"LPL lowest seed {lowest:.3f}; pixels {pixels:.3f}, random init {random_init:.3f} "
            "(highest seeds), margin 0.05",
        ),
        Verdict("C1q", matches, f"LPL block-8 mean {lpl.last:.3f}; band 0.594 ± 0.03"),
        Verdict(
            "C2",
            deepens,
            f"block 4 − block 1 = {gain:+.3f}; best block {BLOCKS[best]} "
            f"({lpl.by_block[best]:.3f}), block 8 is {below_best:.3f} below",
        ),
    ]


def judge_hebb_off(runs: Runs) -> Verdict:
    """C3: without the Hebbian term the activity collapses at every block."""
    ratio = (
        measures(runs, Condition.HEBB_OFF, ACTIVITY).by_block
        / measures(runs, Condition.LPL, ACTIVITY).by_block
    )
    accuracy = measures(runs, Condition.HEBB_OFF, READOUT).last
    holds = bool(ratio.max() < COLLAPSED_ACTIVITY_RATIO) and accuracy <= CHANCE_CEILING
    worst = int(ratio.argmax())
    detail = (
        f"accuracy {accuracy:.3f}; activity ratio to LPL: highest {ratio.max():.3f} at block "
        f"{BLOCKS[worst]}, blocks 2–8 at most {ratio[1:].max():.4f} (cutoff 0.01 at every block)"
    )
    return Verdict("C3", holds, detail)


def judge_decorr_off(runs: Runs) -> Verdict:
    """C4: without decorrelation the dimensionality collapses, not the activity."""
    dimensionality = measures(runs, Condition.DECORR_OFF, DIMENSIONALITY).last
    activity_ratio = (
        measures(runs, Condition.DECORR_OFF, ACTIVITY).last
        / measures(runs, Condition.LPL, ACTIVITY).last
    )
    accuracy = measures(runs, Condition.DECORR_OFF, READOUT).last
    lpl_accuracy = measures(runs, Condition.LPL, READOUT).last
    holds = (
        dimensionality <= COLLAPSED_DIMENSIONALITY
        and activity_ratio >= ACTIVE_RATIO
        and accuracy <= lpl_accuracy - ABLATION_MARGIN
    )
    detail = (
        f"PR {dimensionality:.2f}, activity {activity_ratio:.0%} of LPL's, "
        f"accuracy {accuracy:.3f} (LPL {lpl_accuracy:.3f})"
    )
    return Verdict("C4", holds, detail)


def judge_pred_off(runs: Runs) -> list[Verdict]:
    """C5 and C5b: without prediction the features are poor but not collapsed."""
    readout = measures(runs, Condition.PRED_OFF, READOUT)
    lpl_accuracy = measures(runs, Condition.LPL, READOUT).last
    dimensionality = measures(runs, Condition.PRED_OFF, DIMENSIONALITY).last
    lpl_dimensionality = measures(runs, Condition.LPL, DIMENSIONALITY).last
    best = int(readout.by_block.argmax())
    below_best = float(readout.by_block[best] - readout.last)
    poor = readout.last <= lpl_accuracy - ABLATION_MARGIN
    higher_dimensional = dimensionality > lpl_dimensionality
    early_peak = BLOCKS[best] <= BEST_BLOCK_LIMIT and below_best >= DEPTH_SLACK
    pixels = float(pixel_accuracy(runs).min())
    highest = float(readout.last_seeds.max())
    detail = (
        f"accuracy {readout.last:.3f} (LPL {lpl_accuracy:.3f}): {outcome(poor)}; "
        f"best block {BLOCKS[best]}, block 8 is {below_best:.3f} below: {outcome(early_peak)}; "
        f"PR {dimensionality:.1f} against LPL's {lpl_dimensionality:.1f}: "
        f"{outcome(higher_dimensional)}"
    )
    return [
        Verdict("C5", poor and higher_dimensional and bool(early_peak), detail),
        Verdict(
            "C5b",
            highest < pixels,
            f"Pred. off highest seed {highest:.3f}; pixels lowest seed {pixels:.3f}",
        ),
    ]


def outcome(holds: bool) -> str:
    return "holds" if holds else "fails"


def judge_references(runs: Runs) -> list[Verdict]:
    """C6 and C7: shuffled pairs are worse than LPL, and supervised is the ceiling."""
    lpl = measures(runs, Condition.LPL, READOUT).last
    shuffled = measures(runs, Condition.LPL_SHUFFLED, READOUT).last
    supervised = measures(runs, Condition.SUPERVISED, READOUT).last
    return [
        Verdict(
            "C6",
            shuffled <= lpl - SHUFFLE_MARGIN,
            f"LPL shuffled {shuffled:.3f}, LPL {lpl:.3f} ({shuffled - lpl:+.3f})",
        ),
        Verdict("C7", supervised > lpl, f"supervised {supervised:.3f} (paper 0.817 ± 0.002)"),
    ]


def convnet_verdicts(runs: Runs) -> list[Verdict]:
    """C1–C7 with C1q and C5b, in the plan's order."""
    return [
        *judge_lpl_readout(runs),
        judge_hebb_off(runs),
        judge_decorr_off(runs),
        *judge_pred_off(runs),
        *judge_references(runs),
    ]


def seed_summary(label: str, values: numpy.ndarray) -> Record:
    """Mean, s.e.m. and s.d. (n − 1), min and max over the seeds with a defined value."""
    defined = values[numpy.isfinite(values)]
    if defined.size == 0:
        undefined: Record = dict.fromkeys(SUMMARY_STATISTICS, numpy.nan)
        return {"condition": label, **undefined, "n": 0}
    spread = SeedSpread(list(range(defined.size)), defined[:, None])
    return {
        "condition": label,
        "mean": float(spread.mean[0]),
        "sem": float(spread.sem[0]),
        "sd": float(spread.sd[0]),
        "min": float(defined.min()),
        "max": float(defined.max()),
        "n": int(defined.size),
    }


def last_block_records(runs: Runs, metric: str = READOUT) -> list[Record]:
    """Block-8 test values of every condition over seeds; the pixel probe closes the readout."""
    records = [
        seed_summary(str(condition), measures(runs, condition, metric).last_seeds)
        for condition in TABLE_ORDER
    ]
    if metric == READOUT:
        records.append(seed_summary(str(Condition.PIXELS), pixel_accuracy(runs)))
    return records


def by_block_records(runs: Runs, metric: str = READOUT) -> list[Record]:
    """Seed-mean test values of every condition at each block."""
    records: list[Record] = []
    for condition in TABLE_ORDER:
        record: Record = {"condition": str(condition)}
        means = measures(runs, condition, metric).by_block
        for block, value in zip(BLOCKS, means, strict=True):
            record[f"block {block}"] = float(value)
        records.append(record)
    return records
