"""Train layer-local LPL on consecutive 3D Shapes frames and evaluate the frozen encoder.

Slice pooled outputs into overlapping views to preserve the symmetric gradient. Convolution on
supported GPUs uses BF16 with an FP32 objective. The resident image bank uses uint8.
"""

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal, TextIO

import numpy as np
import torch
from torch import Tensor, nn

from neuroscience_project.envinfo import RUN_DIR_VARIABLE, write_env_info
from neuroscience_project.lpl.convnet import (
    Condition,
    LearningRateSchedule,
    parameter_groups,
    set_learning_rate,
    vgg11_blocks,
)
from neuroscience_project.lpl.convnet_train import EpochMeans, lpl_values
from neuroscience_project.lpl.rule import (
    Ablation,
    LayerLossValues,
    LPLConfig,
    final_block_activity,
    layer_local_forward,
    lpl_layer_loss,
    step_layer_losses,
)
from neuroscience_project.lpl.run_setup import (
    CHECKPOINT_DIR_NAME,
    RESOLVED_CONFIG_FILE_NAME,
    atomic_torch_save,
    resolve_device,
    seed_everything,
)
from neuroscience_project.lpl.shapes3d_config import Shapes3DConfig, load_config
from neuroscience_project.lpl.shapes3d_data import IntArray, Shapes3DData
from neuroscience_project.lpl.shapes3d_figures import EvaluationSettings, evaluate

log = logging.getLogger(__name__)
MEBIBYTE = 1024**2
AMP_DTYPE = torch.bfloat16


@dataclass(frozen=True)
class ImageBank:
    images: Tensor
    mean: Tensor
    std: Tensor

    def frames(self, indices: Tensor) -> Tensor:
        images = self.images.index_select(0, indices).float().div_(255)
        images.sub_(self.mean).div_(self.std)
        return images.permute(0, 3, 1, 2)


@dataclass(frozen=True)
class SeedRun:
    condition: Condition
    seed: int
    metrics: TextIO

    def log(self, step: int, phase: str, **values: object) -> None:
        row: dict[str, object] = {
            "step": step,
            "time": time.time(),
            "condition": self.condition,
            "seed": self.seed,
            "phase": phase,
        }
        row.update(values)
        self.metrics.write(json.dumps(row, allow_nan=False) + "\n")
        self.metrics.flush()


def paired_step(
    blocks: nn.ModuleList,
    optimizer: torch.optim.Optimizer,
    frames: Tensor,
    loss_config: LPLConfig,
    *,
    mixed_precision: bool = False,
) -> list[LayerLossValues]:
    """Share the encoded interior frames between the two shifted LPL views."""
    with torch.autocast(frames.device.type, dtype=AMP_DTYPE, enabled=mixed_precision):
        activities = layer_local_forward(blocks, frames)
    losses = []
    for activity in activities:
        # The covariance and variance terms need FP32 even with mixed-precision convolution.
        pooled = activity.float()
        losses.append(lpl_layer_loss(pooled[:-1], pooled[1:], loss_config))
    return step_layer_losses(optimizer, losses)


def train_epoch(
    blocks: nn.ModuleList,
    optimizer: torch.optim.Optimizer,
    batches: Iterable[Tensor],
    loss_config: LPLConfig,
    *,
    mixed_precision: bool,
) -> dict[str, float]:
    blocks.train()
    means = EpochMeans()
    for frames in batches:
        losses = paired_step(
            blocks, optimizer, frames, loss_config, mixed_precision=mixed_precision
        )
        values = lpl_values(losses)
        values["train/loss"] = sum(layer.total for layer in losses)
        means.add(values, frames.shape[0] - 1)
    return means.means()


def build_encoder(
    blocks: nn.ModuleList | None, bank: ImageBank, batch_size: int, *, mixed_precision: bool
) -> Callable[[IntArray], Tensor]:
    @torch.no_grad()
    def encode(indices: IntArray) -> Tensor:
        if blocks is not None:
            blocks.eval()
        batches: list[Tensor] = []
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            rows = torch.as_tensor(selected, device=bank.images.device, dtype=torch.long)
            frames = bank.frames(rows)
            with torch.autocast(frames.device.type, dtype=AMP_DTYPE, enabled=mixed_precision):
                features = (
                    frames.flatten(start_dim=1)
                    if blocks is None
                    else final_block_activity(blocks, frames)
                )
            batches.append(features.float().cpu())
        return torch.cat(batches)

    return encode


@dataclass(frozen=True)
class Experiment:
    config: Shapes3DConfig
    data: Shapes3DData
    bank: ImageBank
    train_blocks: Tensor
    run_dir: Path
    mixed_precision: bool
    settings: EvaluationSettings

    def evaluate(
        self,
        run: SeedRun,
        encode: Callable[[IntArray], Tensor],
        step: int,
        split: Literal["validation", "test"],
        *,
        final: bool,
    ) -> None:
        started = time.perf_counter()
        metrics = evaluate(self.data, encode, settings=self.settings, split=split, seed=run.seed)
        seconds = time.perf_counter() - started
        run.log(step, split, final=final, evaluation_seconds=seconds, **asdict(metrics))

    def train(
        self, run: SeedRun, blocks: nn.ModuleList, encode: Callable[[IntArray], Tensor]
    ) -> int:
        config = self.config
        groups = parameter_groups([blocks])
        optimizer = torch.optim.Adam(
            groups, lr=config.learning_rate, weight_decay=config.weight_decay
        )
        schedule = LearningRateSchedule(
            config.learning_rate, 0.0, config.final_lr, config.warmup_epochs, config.epochs
        )
        loss_config = LPLConfig(coefficients=Ablation(run.condition).coefficients())
        generator = np.random.default_rng(run.seed)
        for epoch in range(1, config.epochs + 1):
            started = time.perf_counter()
            lr = schedule.at_epoch(epoch - 1)
            set_learning_rate(optimizer, lr)
            choices = generator.integers(len(self.train_blocks), size=config.steps_per_epoch)
            batches = (self.bank.frames(self.train_blocks[index]) for index in choices.tolist())
            means = train_epoch(
                blocks,
                optimizer,
                batches,
                loss_config,
                mixed_precision=self.mixed_precision,
            )
            step = epoch * config.steps_per_epoch
            seconds = time.perf_counter() - started
            run.log(step, "train", epoch=epoch, learning_rate=lr, epoch_seconds=seconds, **means)
            log.info(
                "%s seed %d epoch %d: %.1f s",
                run.condition,
                run.seed,
                epoch,
                seconds,
            )
            if epoch < config.epochs and epoch % config.eval_every_epochs == 0:
                self.evaluate(run, encode, step, "validation", final=False)
        return config.epochs * config.steps_per_epoch

    def run_seed(self, run: SeedRun) -> None:
        seed_everything(run.seed)
        device = self.bank.images.device
        run.log(
            0,
            "start",
            trajectory_seed=self.config.trajectory_seed,
            device=str(device),
            convolution_precision=str(AMP_DTYPE) if self.mixed_precision else "torch.float32",
            shared_frame_encoding=True,
            image_bank_dtype=str(self.bank.images.dtype),
        )
        blocks = None
        if run.condition.uses_network:
            blocks = vgg11_blocks().to(memory_format=torch.channels_last).to(device)
        encode = build_encoder(
            blocks, self.bank, self.config.eval_batch_size, mixed_precision=self.mixed_precision
        )
        step = 0
        if blocks is not None and run.condition.trains_network:
            step = self.train(run, blocks, encode)
        checkpoint = self.run_dir / CHECKPOINT_DIR_NAME / f"{run.condition}-seed{run.seed}.pt"
        state: dict[str, object] = {
            "step": step,
            "condition": str(run.condition),
            "seed": run.seed,
            "pixel_mean": self.bank.mean.cpu(),
            "pixel_std": self.bank.std.cpu(),
            "blocks": None if blocks is None else blocks.state_dict(),
        }
        atomic_torch_save(state, checkpoint)
        self.evaluate(run, encode, step, "validation", final=True)
        self.evaluate(run, encode, step, "test", final=True)
        memory = 0.0
        if device.type == "cuda":
            memory = torch.cuda.max_memory_allocated(device) / MEBIBYTE
        run.log(step, "complete", checkpoint=str(checkpoint), gpu_peak_mib=memory)


def run_experiment(
    config: Shapes3DConfig,
    run_dir: Path,
    device: torch.device,
    *,
    data: Shapes3DData | None = None,
    metrics_path: Path | None = None,
) -> None:
    path = metrics_path or default_metrics_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as metrics:
        if metrics.tell():
            raise FileExistsError(f"Metrics already exist in {path}. Use a fresh run directory.")
        setup = {
            "step": 0,
            "phase": "setup",
            "time": time.time(),
            "data_path": str(config.data_path) if data is None else "in-memory",
        }
        metrics.write(json.dumps(setup) + "\n")
        metrics.flush()
        experiment = prepare_experiment(config, run_dir, device, data)
        for condition in config.conditions:
            for seed in config.seeds:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                experiment.run_seed(SeedRun(condition, seed, metrics))


def default_metrics_path(run_dir: Path) -> Path:
    return Path(os.environ.get("RLAB_METRICS", run_dir / "metrics.jsonl"))


def prepare_experiment(
    config: Shapes3DConfig,
    run_dir: Path,
    device: torch.device,
    data: Shapes3DData | None,
) -> Experiment:
    if data is None:
        log.info("reading 3D Shapes images from %s", config.data_path)
        data = Shapes3DData.from_hdf5(
            config.data_path, batch_size=config.batch_size, trajectory_seed=config.trajectory_seed
        )
    mixed_precision = False
    if device.type == "cuda":
        with torch.cuda.device(device):
            mixed_precision = torch.cuda.is_bf16_supported()
    images = torch.from_numpy(data.images).to(device)
    bank = ImageBank(images, data.mean.to(device), data.std.to(device))
    return Experiment(
        config,
        data,
        bank,
        torch.from_numpy(data.train_blocks).to(device=device, dtype=torch.long),
        run_dir,
        mixed_precision,
        EvaluationSettings(
            eval_max_images=config.eval_max_images,
            probe_epochs=config.probe_epochs,
            vote_repeats=config.vote_repeats,
            vote_batch_size=config.vote_batch_size,
            rsm_contexts=config.rsm_contexts,
        ),
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", type=Condition)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--task-index", type=int, help="zero-based condition/seed index")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="run two steps on synthetic images")
    args = parser.parse_args()
    if args.task_index is not None and (args.condition is not None or args.seeds is not None):
        parser.error("--task-index cannot be combined with --condition or --seeds")
    return args


def apply_overrides(config: Shapes3DConfig, args: argparse.Namespace) -> Shapes3DConfig:
    overrides = config.model_dump()
    if args.condition is not None:
        overrides["conditions"] = (args.condition,)
    if args.seeds is not None:
        overrides["seeds"] = tuple(args.seeds)
    if args.task_index is not None:
        task_count = len(config.conditions) * len(config.seeds)
        if not 0 <= args.task_index < task_count:
            raise ValueError(f"--task-index must be between 0 and {task_count - 1}")
        condition_index, seed_index = divmod(args.task_index, len(config.seeds))
        overrides["conditions"] = (config.conditions[condition_index],)
        overrides["seeds"] = (config.seeds[seed_index],)
    if args.smoke:
        overrides.update(
            batch_size=min(config.batch_size, 16),
            epochs=1,
            warmup_epochs=0,
            steps_per_epoch=2,
            eval_max_images=min(config.eval_max_images, 64),
            probe_epochs=1,
            vote_repeats=1,
            vote_batch_size=min(config.vote_batch_size, 8),
            rsm_contexts=min(config.rsm_contexts, 8),
        )
        if args.seeds is None and args.task_index is None:
            overrides["seeds"] = config.seeds[:1]
    return Shapes3DConfig.model_validate(overrides)


def synthetic_data(config: Shapes3DConfig) -> Shapes3DData:
    levels = (2, 2, 2, 2, 4, 2)
    factors = np.indices(levels).reshape(len(levels), -1).T
    generator = np.random.default_rng(config.trajectory_seed)
    images = generator.integers(0, 256, size=(len(factors), 32, 32, 3), dtype=np.uint8)
    return Shapes3DData.from_arrays(
        images,
        factors,
        batch_size=config.batch_size,
        trajectory_seed=config.trajectory_seed,
        val_blocks=6,
        test_blocks=6,
        total_blocks=36,
    )


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = apply_overrides(load_config(args.config), args)
    device = resolve_device(args.device)
    run_dir = Path(os.environ.get(RUN_DIR_VARIABLE, "."))
    metrics_path = default_metrics_path(run_dir)
    if metrics_path.is_file() and metrics_path.stat().st_size > 0:
        raise FileExistsError(f"Metrics already exist in {metrics_path}")
    write_env_info(run_dir)
    resolved = config.model_dump(mode="json")
    resolved["device"] = str(device)
    resolved["synthetic_data"] = args.smoke
    if not args.smoke:
        resolved["h5py_version"] = version("h5py")
    resolved_path = run_dir / RESOLVED_CONFIG_FILE_NAME
    resolved_path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
    data = synthetic_data(config) if args.smoke else None
    run_experiment(config, run_dir, device, data=data, metrics_path=metrics_path)


if __name__ == "__main__":
    main()
