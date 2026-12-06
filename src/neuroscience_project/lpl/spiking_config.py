"""The spiking experiment's config (research/experiments/spiking/config.yaml), validated.

The simulator is the authors' `sim_lpl_spiking`; `simulator_arguments` turns a condition and a
seed into the command line their run scripts build.
"""

from enum import IntEnum, StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from neuroscience_project.lpl.convnet_config import FROZEN


class SpikingCondition(StrEnum):
    """The five configurations of Fig. 5d–f."""

    LPL = "lpl"
    PRED_OFF = "pred_off"
    HEBB_OFF = "hebb_off"
    INHIB_OFF = "inhib_off"
    INHIB_FIXED = "inhib_fixed"


class Inhibition(StrEnum):
    PLASTIC = "plastic"
    FIXED = "fixed"
    NONE = "none"


class InputGroup(IntEnum):
    """The input populations, in the simulator's order; each signal precedes its control."""

    P0 = 0
    P1 = 1
    P1_CONTROL = 2
    P2 = 3
    P2_CONTROL = 4


class SourceSettings(BaseModel):
    model_config = FROZEN

    official_repository: str
    official_commit: str
    auryn_repository: str
    auryn_commit: str


class NetworkSettings(BaseModel):
    model_config = FROZEN

    excitatory: int = Field(gt=0)
    inhibitory: int = Field(ge=0)
    sparseness: float = Field(gt=0, le=1)
    population_size: int = Field(gt=0)
    signal_populations: int = Field(gt=0)
    w_ext: float
    w_ee: float
    w_ei: float
    w_ie: float
    w_ii: float

    @property
    def input_groups(self) -> int:
        """P0 plus the signal populations."""
        return self.signal_populations + 1

    @model_validator(mode="after")
    def groups_match_the_analysis(self) -> "NetworkSettings":
        if self.input_groups != len(InputGroup):
            raise ValueError(f"the analysis expects {len(InputGroup)} input groups (InputGroup)")
        return self


class PlasticitySettings(BaseModel):
    model_config = FROZEN

    eta: float = Field(gt=0)
    zeta: float = Field(gt=0)
    kappa: float = Field(gt=0)
    tau_mean: float = Field(gt=0)
    tau_sigma2: float = Field(gt=0)
    tau_weight_decay: float = Field(gt=0)
    ampa: float


class ConditionSettings(BaseModel):
    model_config = FROZEN

    hebbian: float = Field(ge=0)
    predictive: float = Field(ge=0)
    inhibition: Inhibition


class AnalysisSettings(BaseModel):
    model_config = FROZEN

    window_seconds: float = Field(gt=0)
    bin_seconds: float = Field(gt=0)
    lasso_alpha: float = Field(gt=0)
    test_fraction: float = Field(gt=0, lt=1)
    selective_threshold: float = Field(gt=0, lt=1)


class SpikingSmokeSettings(BaseModel):
    model_config = FROZEN

    simulated_seconds: float = Field(gt=0)
    window_seconds: float = Field(gt=0)


class SpikingConfig(BaseModel):
    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    simulated_seconds: float = Field(gt=0)
    sources: SourceSettings
    network: NetworkSettings
    plasticity: PlasticitySettings
    conditions: dict[SpikingCondition, ConditionSettings]
    analysis: AnalysisSettings
    smoke: SpikingSmokeSettings

    def for_smoke(self) -> "SpikingConfig":
        analysis = self.analysis.model_copy(update={"window_seconds": self.smoke.window_seconds})
        update = {"simulated_seconds": self.smoke.simulated_seconds, "analysis": analysis}
        return self.model_copy(update=update)

    def simulator_arguments(
        self, condition: SpikingCondition, seed: int, output_dir: Path
    ) -> list[str]:
        """The flags of the authors' run script for this condition (plan §1.5)."""
        settings = self.conditions[condition]
        network = self.network
        plasticity = self.plasticity
        inhibitory = 0 if settings.inhibition is Inhibition.NONE else network.inhibitory
        values: dict[str, float | int | str] = {
            "seed": seed,
            "simtime": self.simulated_seconds,
            "dir": output_dir.as_posix(),
            "sparseness": network.sparseness,
            "ampa": plasticity.ampa,
            "ne": network.excitatory,
            "ni": inhibitory,
            "wext": network.w_ext,
            "wee": network.w_ee,
            "wei": network.w_ei,
            "wii": network.w_ii,
            "wie": network.w_ie,
            "psize": network.population_size,
            "plen": network.signal_populations,
            "tau_mean": plasticity.tau_mean,
            "tau_sigma2": plasticity.tau_sigma2,
            "phi": settings.predictive,
            "lambda": settings.hebbian,
            "zeta": plasticity.zeta,
            "kappa": plasticity.kappa,
            "eta": plasticity.eta,
            "tau_weight_decay": plasticity.tau_weight_decay,
        }
        arguments = ["--quiet"]
        for name, value in values.items():
            arguments += [f"--{name}", flag_text(value)]
        if settings.inhibition is Inhibition.PLASTIC:
            arguments.append("--ieplastic")
        return arguments


def flag_text(value: float | int | str) -> str:
    """A command-line value: floats in their shortest form (1e-3 → 0.001, 600.0 → 600)."""
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def load_spiking_config(path: Path) -> SpikingConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return SpikingConfig.model_validate(raw)
