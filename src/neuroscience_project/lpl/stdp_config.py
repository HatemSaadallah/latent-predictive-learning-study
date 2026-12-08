"""The STDP experiment's config (research/experiments/stdp/config.yaml), validated.

The simulator is the authors' `sim_lpl_stdp_protocol`, driven by their `mk_spikes.py`. Each
`StdpRun` is one (grid point, seed); `simulator_arguments` and `spike_arguments` give the
command lines of `run_stdp.sh` / `run_stdp_long.sh` for it.

Run as a module, it starts the run folder (environment, input hashes, resolved config) and
writes `runs.tsv`, one line per simulation, which `stdp/run.sh` executes:
`<folder relative to the run folder>\t<mk_spikes.py flags>\t<simulator flags without --dir>`.
"""

import argparse
import logging
from enum import StrEnum
from itertools import product
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from neuroscience_project.lpl.convnet_config import FROZEN
from neuroscience_project.lpl.run_setup import start_run
from neuroscience_project.lpl.spiking_config import SourceSettings, flag_text

log = logging.getLogger(__name__)

OUTPUTS_DIR_NAME = "outputs"
RUNS_FILE_NAME = "runs.tsv"


class StdpGrid(StrEnum):
    """`frequency`: sweep_stdp.sh (20 ms interval); `long`: sweep_stdp_long.sh (50 ms)."""

    FREQUENCY = "frequency"
    LONG = "long"


class SimulatorSettings(BaseModel):
    """The flags of run_stdp.sh that are the same in every run."""

    model_config = FROZEN

    prime: float = Field(ge=0)
    simtime: float = Field(gt=0)
    sparseness: float = Field(gt=0, le=1)
    wext: float = Field(gt=0)
    wee: float
    psize: int = Field(gt=1)
    plen: int = Field(gt=0)
    tau_mean: float = Field(gt=0)
    tau_sigma2: float = Field(gt=0)
    lambda_: float = Field(alias="lambda", ge=0)
    eta: float = Field(gt=0)


class GridSettings(BaseModel):
    model_config = FROZEN

    interval_seconds: float = Field(gt=0)
    frequencies_hz: list[float] = Field(min_length=1)
    initial_means: list[float] = Field(min_length=1)
    initial_sigma2s: list[float] = Field(min_length=1)


class WindowSelection(BaseModel):
    """S1: the one run whose window is judged."""

    model_config = FROZEN

    grid: StdpGrid
    frequency_hz: float
    initial_mean: float
    initial_sigma2: float


class FrequencySelection(BaseModel):
    """S2: every frequency of one grid at one initial condition."""

    model_config = FROZEN

    grid: StdpGrid
    initial_mean: float
    initial_sigma2: float


class MeanComparison(BaseModel):
    """S3: two initial means compared at every frequency of one grid."""

    model_config = FROZEN

    grid: StdpGrid
    low_mean: float
    high_mean: float
    initial_sigma2: float


class StdpAnalysisSettings(BaseModel):
    model_config = FROZEN

    no_change_tolerance: float = Field(ge=0)
    causal_band_ms: tuple[float, float]
    anticausal_band_ms: tuple[float, float]
    pair_offset_ms: float = Field(gt=0)
    high_frequency_hz: float = Field(gt=0)
    low_frequency_hz: float = Field(gt=0)
    s1: WindowSelection
    s2: FrequencySelection
    s3: MeanComparison

    @model_validator(mode="after")
    def bands_have_the_right_sign(self) -> "StdpAnalysisSettings":
        causal_low, causal_high = self.causal_band_ms
        anticausal_low, anticausal_high = self.anticausal_band_ms
        if not 0 <= causal_low < causal_high:
            raise ValueError("causal_band_ms must be an increasing range of Δt ≥ 0")
        if not anticausal_low < anticausal_high <= 0:
            raise ValueError("anticausal_band_ms must be an increasing range of Δt ≤ 0")
        return self


class StdpRun(BaseModel):
    """One simulation: a grid point and a seed."""

    model_config = FROZEN

    grid: StdpGrid
    seed: int
    frequency_hz: float
    interval_seconds: float
    initial_mean: float
    initial_sigma2: float

    @property
    def name(self) -> str:
        """The authors' file-name pattern (`mean-…_sigma2-…_fr-…`) plus the seed."""
        mean = flag_text(self.initial_mean)
        sigma2 = flag_text(self.initial_sigma2)
        frequency = flag_text(self.frequency_hz)
        return f"mean-{mean}_sigma2-{sigma2}_fr-{frequency}_s{self.seed}"

    @property
    def relative_dir(self) -> Path:
        return Path(OUTPUTS_DIR_NAME) / self.grid.value / self.name


class StdpConfig(BaseModel):
    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    sources: SourceSettings
    simulator: SimulatorSettings
    pairings: int = Field(gt=0)
    grids: dict[StdpGrid, GridSettings]

    analysis: StdpAnalysisSettings

    @model_validator(mode="after")
    def every_grid_is_present(self) -> "StdpConfig":
        missing = set(StdpGrid) - set(self.grids)
        if missing:
            raise ValueError(f"grids missing from the config: {sorted(missing)}")
        return self

    def runs(self) -> list[StdpRun]:
        """Every simulation, grid by grid, in the authors' loop order, then by seed."""
        runs: list[StdpRun] = []
        for grid, settings in self.grids.items():
            points = product(
                settings.frequencies_hz,
                settings.initial_means,
                settings.initial_sigma2s,
                self.seeds,
            )
            for frequency, mean, sigma2, seed in points:
                run = StdpRun(
                    grid=grid,
                    seed=seed,
                    frequency_hz=frequency,
                    interval_seconds=settings.interval_seconds,
                    initial_mean=mean,
                    initial_sigma2=sigma2,
                )
                runs.append(run)
        return runs

    def spike_arguments(self, run: StdpRun) -> list[str]:
        """mk_spikes.py's flags; the 20 ms interval is its default, passed explicitly."""
        return [
            "--freq",
            flag_text(run.frequency_hz),
            "--pairings",
            str(self.pairings),
            "--interval",
            flag_text(run.interval_seconds),
        ]

    def simulator_arguments(self, run: StdpRun) -> list[str]:
        """run_stdp.sh's flags in its order and spelling (`--prime`, `--sparsenes`), no --dir."""
        simulator = self.simulator
        values: dict[str, float | int] = {
            "prime": simulator.prime,
            "simtime": simulator.simtime,
            "sparsenes": simulator.sparseness,
            "wext": simulator.wext,
            "wee": simulator.wee,
            "psize": simulator.psize,
            "plen": simulator.plen,
            "tau_mean": simulator.tau_mean,
            "tau_sigma2": simulator.tau_sigma2,
            "lambda": simulator.lambda_,
            "eta": simulator.eta,
            "initmean": run.initial_mean,
            "initsigma2": run.initial_sigma2,
            "seed": run.seed,
        }
        arguments: list[str] = []
        for name, value in values.items():
            arguments += [f"--{name}", flag_text(value)]
        return arguments


def load_stdp_config(path: Path) -> StdpConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return StdpConfig.model_validate(raw)


def runs_table(config: StdpConfig) -> str:
    """The lines of runs.tsv. No value contains a space or a tab, so bash can split them."""
    lines = []
    for run in config.runs():
        spike_flags = " ".join(config.spike_arguments(run))
        simulator_flags = " ".join(config.simulator_arguments(run))
        lines.append(f"{run.relative_dir.as_posix()}\t{spike_flags}\t{simulator_flags}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start an STDP run and write its runs.tsv.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_stdp_config(args.config)
    run_dir = start_run(args.config, config)
    runs_path = run_dir / RUNS_FILE_NAME
    runs_path.write_text(runs_table(config))
    log.info("%d simulations listed in %s", len(config.runs()), runs_path)


if __name__ == "__main__":
    main()
