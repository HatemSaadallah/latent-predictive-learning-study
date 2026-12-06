"""A small live run of the single-neuron simulator, for the notebook.

It runs the Fig. 2c panel of the frozen config (three rules at σ_y = 1, P = 0) on a few seeds
through the same `run_experiment` as the recorded runs, into a temporary folder. It is a
demonstration: every reported number comes from the recorded run, not from here.
"""

import tempfile
from pathlib import Path

from matplotlib.figure import Figure

from neuroscience_project.lpl.toy_config import ToyConfig, TrainingConfig
from neuroscience_project.lpl.toy_figure_data import Band, Panel, ToyTrajectories
from neuroscience_project.lpl.toy_figures import (
    FIG2C_RULES,
    SELECTIVITY_LIMITS,
    draw_spread,
    fig2c_spreads,
    legend_handles,
    style_axes,
    title_block,
)
from neuroscience_project.lpl.toy_run import TRAJECTORIES_FILE_NAME, run_experiment
from neuroscience_project.slides.style import apply_style
from neuroscience_project.tracking import MetricsWriter

LIVE_METRICS_FILE_NAME = "metrics.jsonl"


def fig2c_only(config: ToyConfig, seeds: list[int], steps: int) -> ToyConfig:
    """The frozen config cut down to its Fig. 2c panel, the given seeds and `steps` updates."""
    panel = Panel.FIG2C.value
    training = config.training.model_copy(update={"steps": steps})
    # model_copy skips validation; this checks the step count against the logging cadence.
    TrainingConfig.model_validate(training.model_dump())
    return config.model_copy(
        update={"seeds": seeds, "training": training, "panels": {panel: config.panels[panel]}}
    )


def simulate(config: ToyConfig) -> ToyTrajectories:
    """Run every seed of `config` now and return its trajectories; nothing is kept on disk."""
    with tempfile.TemporaryDirectory() as folder:
        run_dir = Path(folder)
        with MetricsWriter(run_dir / LIVE_METRICS_FILE_NAME) as writer:
            run_experiment(config, run_dir, writer)
        return ToyTrajectories.load(run_dir / TRAJECTORIES_FILE_NAME)


def live_fig2c_figure(trajectories: ToyTrajectories) -> Figure:
    """Activity and χ over training of a live Fig. 2c run (mean, seeds, ± s.d. band)."""
    apply_style()
    activity = fig2c_spreads(trajectories, trajectories.activity)
    selectivity = fig2c_spreads(trajectories, trajectories.selectivity)
    fig = Figure(figsize=(14.0, 5.2))
    activity_ax = fig.add_axes((0.06, 0.14, 0.27, 0.62))
    selectivity_ax = fig.add_axes((0.40, 0.14, 0.27, 0.62))
    for rule in FIG2C_RULES:
        draw_spread(activity_ax, activity[rule.value], rule, Band.SD)
        draw_spread(selectivity_ax, selectivity[rule.value], rule, Band.SD)
    style_axes(activity_ax, "training step", "activity mean |z|")
    style_axes(selectivity_ax, "training step", "x-selectivity χ")
    selectivity_ax.set_ylim(*SELECTIVITY_LIMITS)
    handles = legend_handles(FIG2C_RULES, [], Band.SD)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.69, 0.5), frameon=False)
    seeds = ", ".join(str(seed) for seed in trajectories.seeds)
    steps = int(trajectories.steps[-1])
    subtitle = f"σ_y = 1, P = 0; seeds {seeds}, {steps} steps, run now (not the recorded run)"
    title_block(fig, "Live demonstration: the Fig. 2c panel", subtitle)
    return fig
