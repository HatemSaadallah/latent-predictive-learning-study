"""Configuration of the conv-net experiment (ED Fig. 9; plan §1.2) and the swap pretraining.

Values come from the official code (`lpl_main.py`, `models/module.py`, `eval.py`) unless the
YAML file says otherwise. The file is validated here, at the edge, and trusted inside.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroscience_project.lpl.convnet import Condition, LearningRateSchedule
from neuroscience_project.lpl.image_data import DatasetName
from neuroscience_project.lpl.probe import PARTICIPATION_RATIO_BATCH_SIZE, ProbeSettings
from neuroscience_project.lpl.rule import CONV_NET_VARIANCE_EPSILON, LPLConfig

FROZEN = ConfigDict(extra="forbid", frozen=True)


class DataSettings(BaseModel):
    model_config = FROZEN

    # The image size, normalisation and splits follow from the dataset (image_data.py).
    dataset: DatasetName = DatasetName.CIFAR10
    root: Path
    num_workers: int = Field(ge=0)


class TrainingSettings(BaseModel):
    """Adam with coupled L2 on weights only, warmup + cosine per epoch, batches of pairs."""

    model_config = FROZEN

    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=2)
    learning_rate: float = Field(gt=0)
    warmup_epochs: int = Field(ge=0)
    warmup_start_learning_rate: float = Field(ge=0)
    final_learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    adam_betas: tuple[float, float]
    variance_epsilon: float = Field(gt=0, default=CONV_NET_VARIANCE_EPSILON)
    # Only smoke runs cut epochs short; None trains on every batch.
    max_steps_per_epoch: int | None = Field(default=None, ge=1)
    # A number makes the run resumable (convnet_resume.py): the full training state is saved
    # every this many epochs and a run folder that holds one continues from it. None, as in
    # every CIFAR-10 run, saves nothing and keeps those runs' loader random streams.
    checkpoint_every_epochs: int | None = Field(default=None, ge=1)

    @property
    def resumable(self) -> bool:
        return self.checkpoint_every_epochs is not None

    def checkpoint_due(self, epochs_done: int) -> bool:
        """Whether to save the training state now; the last epoch saves the final weights."""
        every = self.checkpoint_every_epochs
        if every is None or epochs_done == self.epochs:
            return False
        return epochs_done % every == 0

    @model_validator(mode="after")
    def _check_schedule(self) -> "TrainingSettings":
        if self.warmup_epochs == 1:
            raise ValueError("warmup_epochs must be 0 or at least 2 (pl_bolts divides by W − 1)")
        if self.epochs <= self.warmup_epochs:
            raise ValueError("epochs must exceed warmup_epochs, or the cosine is never reached")
        return self

    def schedule(self) -> LearningRateSchedule:
        return LearningRateSchedule(
            base=self.learning_rate,
            warmup_start=self.warmup_start_learning_rate,
            final=self.final_learning_rate,
            warmup_epochs=self.warmup_epochs,
            max_epochs=self.epochs,
        )


class NetworkSettings(BaseModel):
    """Architecture switches; the defaults are the ED Fig. 9 network."""

    model_config = FROZEN

    conv_bias: bool = True
    # The swap experiment restores Adam's state at the end of pretraining (Methods).
    save_optimizer_state: bool = False


class ProbeConfig(BaseModel):
    model_config = FROZEN

    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    learning_rate: float = Field(gt=0)

    def settings(self) -> ProbeSettings:
        return ProbeSettings(self.epochs, self.batch_size, self.learning_rate)


class EvaluationSettings(BaseModel):
    """Monitoring on the validation split only; the test split is never loaded here."""

    model_config = FROZEN

    monitor_every_epochs: int = Field(ge=1)
    # Feature extraction batch; also the participation-ratio batch, as in eval.py.
    batch_size: int = Field(default=PARTICIPATION_RATIO_BATCH_SIZE, ge=2)
    # The invariance views of seed s are drawn from a generator seeded s + this offset.
    invariance_seed_offset: int
    probe: ProbeConfig


class ShortRunSettings(BaseModel):
    """What a short run changes: fewer seeds and epochs, and optionally fewer steps.

    Two sections use it: `smoke` (`RLAB_SMOKE=1`, a few steps to exercise the code) and
    `timing` (`RLAB_TIMING=1`, whole epochs to measure their time and memory, card r0010).
    """

    model_config = FROZEN

    seeds: list[int] = Field(min_length=1)
    epochs: int = Field(ge=1)
    # None trains on every batch, as a production epoch does.
    max_steps_per_epoch: int | None = Field(ge=1)
    monitor_every_epochs: int = Field(ge=1)
    probe_epochs: int = Field(ge=1)


class ConvNetConfig(BaseModel):
    """Every setting of one conv-net condition. Unknown keys are an error."""

    model_config = FROZEN

    condition: Condition
    seeds: list[int] = Field(min_length=1)
    device: str
    network: NetworkSettings = Field(default_factory=NetworkSettings)
    data: DataSettings
    training: TrainingSettings
    evaluation: EvaluationSettings
    smoke: ShortRunSettings
    timing: ShortRunSettings

    @model_validator(mode="after")
    def _check_seeds(self) -> "ConvNetConfig":
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"a seed is listed twice: {self.seeds}")
        return self

    @model_validator(mode="after")
    def _check_labels(self) -> "ConvNetConfig":
        if self.condition is Condition.SUPERVISED and not self.data.dataset.pretraining_has_labels:
            raise ValueError(
                f"{self.data.dataset} pretrains on unlabeled images: no {self.condition}"
            )
        return self

    def lpl_config(self) -> LPLConfig | None:
        """The per-block LPL loss of an LPL condition; None for the other conditions."""
        ablation = self.condition.ablation()
        if ablation is None:
            return None
        return LPLConfig(
            coefficients=ablation.coefficients(),
            variance_epsilon=self.training.variance_epsilon,
        )

    def with_overrides(
        self,
        condition: Condition | None,
        seeds: list[int] | None,
        num_workers: int | None = None,
    ) -> "ConvNetConfig":
        """The same config for another condition, seed list or worker count, validated again.

        The worker count only changes which loader worker draws a given augmentation, not their
        distribution, so cloud machines with more CPUs may use more workers than the config.
        """
        updated = self.model_dump()
        if condition is not None:
            updated["condition"] = condition
        if seeds is not None:
            updated["seeds"] = seeds
        if num_workers is not None:
            updated["data"]["num_workers"] = num_workers
        return ConvNetConfig.model_validate(updated)

    def for_smoke(self) -> "ConvNetConfig":
        """The same condition cut down to the smoke seeds, epochs and steps."""
        return self.for_short_run(self.smoke)

    def for_timing(self) -> "ConvNetConfig":
        """The same condition cut down to the timing seeds and whole epochs."""
        return self.for_short_run(self.timing)

    def for_short_run(self, short_run: ShortRunSettings) -> "ConvNetConfig":
        """The same condition with a short run's seeds, epochs, steps and monitoring.

        model_copy skips validation, so the epochs-after-warmup rule does not apply here: a
        short run stays inside the warmup, which is all it needs to exercise or time the code.
        """
        training = self.training.model_copy(
            update={
                "epochs": short_run.epochs,
                "max_steps_per_epoch": short_run.max_steps_per_epoch,
            }
        )
        probe = self.evaluation.probe.model_copy(update={"epochs": short_run.probe_epochs})
        evaluation = self.evaluation.model_copy(
            update={"monitor_every_epochs": short_run.monitor_every_epochs, "probe": probe}
        )
        return self.model_copy(
            update={"seeds": short_run.seeds, "training": training, "evaluation": evaluation}
        )


def load_convnet_config(path: Path) -> ConvNetConfig:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    return ConvNetConfig.model_validate(raw)
