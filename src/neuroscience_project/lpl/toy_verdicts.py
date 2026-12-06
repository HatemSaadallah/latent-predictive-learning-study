"""The single-neuron criteria T1–T5 and T4b of the plan (§2.1), judged from a recorded run.

Selectivity comes from the run's `trajectories.npz` (10-seed means per grid point) and the
activity of T3 from the `final/` rows of its `metrics.jsonl`. The cutoffs were approved by the
researcher before the runs; the transition grid points are left unjudged, as in the figures.
"""

from pathlib import Path

import numpy

from neuroscience_project.lpl.swap_results import Verdict
from neuroscience_project.lpl.toy_config import Rule
from neuroscience_project.lpl.toy_figure_data import (
    Panel,
    SeedSpread,
    ToyTrajectories,
    final_selectivity_rows,
    final_selectivity_sweep,
)
from neuroscience_project.lpl.toy_figures import CROSSOVER_UNJUDGED, SIGMA_UNJUDGED
from neuroscience_project.lpl.toy_run import FINAL_PREFIX

SELECTIVE_FLOOR = 0.65
UNSELECTIVE_CEILING = 0.05
LPL_ACTIVITY_BAND = (2.9, 3.9)
COLLAPSED_ACTIVITY_CEILING = 0.05
ACTIVE_FLOOR = 1.0
CROSSOVER_MAX_SIGMA = 20.0
PAPER_ED8A_ENDPOINT = 0.57
ENDPOINT_TOLERANCE = 0.15
HEBBIAN_ONLY_RULES = (Rule.PRED_OFF, Rule.OJA)


def sweep(trajectories: ToyTrajectories, panel: Panel, rule: Rule) -> SeedSpread:
    """Final χ of one rule along the swept axis of a panel (σ_y, or P for ED 8b)."""
    if panel is Panel.ED8B:
        return final_selectivity_sweep(
            trajectories, panel, rule, trajectories.crossover_probability
        )
    return final_selectivity_sweep(trajectories, panel, rule, trajectories.sigma_y)


def step_bounds(spread: SeedSpread, unjudged: tuple[float, float]) -> tuple[bool, str]:
    """Selective below the unjudged transition and unselective above it (seed means)."""
    lowest_below = float(spread.mean[spread.x < unjudged[0]].min())
    highest_above = float(spread.mean[spread.x > unjudged[1]].max())
    holds = lowest_below >= SELECTIVE_FLOOR and highest_above <= UNSELECTIVE_CEILING
    return holds, f"min {lowest_below:.3f} below, max {highest_above:.3f} above"


def hebbian_only_step(trajectories: ToyTrajectories, panel: Panel) -> tuple[bool, str]:
    """T2's bounds for Pred. off and Oja on one σ_y sweep."""
    checks = {
        rule: step_bounds(sweep(trajectories, panel, rule), SIGMA_UNJUDGED)
        for rule in HEBBIAN_ONLY_RULES
    }
    holds = all(passed for passed, _ in checks.values())
    detail = "; ".join(f"{rule}: {text}" for rule, (_, text) in checks.items())
    return holds, detail


def window_activity(metrics_path: Path, rule: Rule) -> numpy.ndarray:
    """Per seed, mean |z| over the last steps of the Fig. 2c run of one rule."""
    key = f"{FINAL_PREFIX}/{Panel.FIG2C}/{rule}/00/window_activity"
    return numpy.array([row[key] for row in final_selectivity_rows(metrics_path)])


def judge_selectivity_everywhere(trajectories: ToyTrajectories) -> Verdict:
    lowest = float(sweep(trajectories, Panel.FIG2B, Rule.LPL).mean.min())
    return Verdict("T1", lowest >= SELECTIVE_FLOOR, f"LPL min χ over the σ_y grid {lowest:.3f}")


def judge_activity(metrics_path: Path) -> Verdict:
    lpl = window_activity(metrics_path, Rule.LPL)
    hebb_off = window_activity(metrics_path, Rule.HEBB_OFF)
    pred_off = window_activity(metrics_path, Rule.PRED_OFF)
    low, high = LPL_ACTIVITY_BAND
    holds = (
        low <= lpl.mean() <= high
        and hebb_off.mean() < COLLAPSED_ACTIVITY_CEILING
        and pred_off.mean() > ACTIVE_FLOOR
    )
    detail = (
        f"LPL {lpl.mean():.3f} ({lpl.min():.3f}–{lpl.max():.3f}), "
        f"Hebb. off {hebb_off.mean():.1e} (max {hebb_off.max():.1e}), "
        f"Pred. off {pred_off.mean():.3f} (min {pred_off.min():.3f})"
    )
    return Verdict("T3", bool(holds), detail)


def judge_crossover_noise(trajectories: ToyTrajectories) -> Verdict:
    lpl = sweep(trajectories, Panel.ED8A, Rule.LPL)
    lowest = float(lpl.mean[lpl.x <= CROSSOVER_MAX_SIGMA].min())
    others_hold, others = hebbian_only_step(trajectories, Panel.ED8A)
    holds = lowest >= SELECTIVE_FLOOR and others_hold
    return Verdict("T4", holds, f"LPL min {lowest:.3f} for σ_y ≤ 20; {others}")


def judge_endpoint(trajectories: ToyTrajectories) -> Verdict:
    endpoint = float(sweep(trajectories, Panel.ED8A, Rule.LPL).mean[-1])
    agrees = abs(endpoint - PAPER_ED8A_ENDPOINT) <= ENDPOINT_TOLERANCE
    detail = f"LPL χ at σ_y = 100: {endpoint:.3f} (paper ≈ {PAPER_ED8A_ENDPOINT})"
    return Verdict("T4b (descriptive)", agrees, detail)


def toy_verdicts(trajectories: ToyTrajectories, metrics_path: Path) -> list[Verdict]:
    """T1–T5 and T4b for one recorded run, in the plan's order."""
    step_holds, step_detail = hebbian_only_step(trajectories, Panel.FIG2B)
    crossover = sweep(trajectories, Panel.ED8B, Rule.LPL)
    switch_holds, switch_detail = step_bounds(crossover, CROSSOVER_UNJUDGED)
    return [
        judge_selectivity_everywhere(trajectories),
        Verdict("T2", step_holds, step_detail),
        judge_activity(metrics_path),
        judge_crossover_noise(trajectories),
        judge_endpoint(trajectories),
        Verdict("T5", switch_holds, f"LPL over P: {switch_detail}"),
    ]
