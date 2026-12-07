# Swap experiment: STL-10 at 96 x 96 and the authors' notebook protocol

Post-hoc swap runs (decision log 2026-12-06); the pre-registered CIFAR-10 run (`config.yaml`)
stays as recorded. This file was written before the STL-10 runs, and its time and memory
figures are the estimates made then unless marked measured. The runs of 2026-12-07 are
reported in `results.md` §3.6. Measured there: stage 1 took 16-17 h per seed (not the 56 h
estimated below), GPU peak 17.8 GiB, stages 2-3 about 35 minutes per seed; the exposure jobs
were named `swap-stl10-exposure-s01` and `-s23` (seeds 0 1 and 2 3), not `-s02` and `-s13`
as in the launch section.

| Config | Data | Stages 2-3 protocol |
|---|---|---|
| `config.yaml` (pre-registered), `diagnose-*.yaml` | CIFAR-10 | methods |
| `config-notebook.yaml` | CIFAR-10, same stage-1 networks | notebook |
| `pretrain-stl10.yaml` | STL-10 stage 1 (resumable) | |
| `config-stl10.yaml` | STL-10 | notebook |
| `config-stl10-methods.yaml` | STL-10 | methods |

`protocol: methods | notebook` in the swap config selects the code path; a config without the
key runs `methods`, whose numbers are unchanged (pinned in `tests/test_lpl_swap_notebook.py`).

## Stage 1 on STL-10: what the authors do and what we match

The authors' command (notebook 4, first cell):
`python lpl_main.py --dataset stl10 --no_biases --experiment_name bias_free_run --random_seed 1`.

| Item | Authors (official code `0210f55`, pl_bolts 0.5.0) | Here |
|---|---|---|
| Pretraining images | `STL10DataModule.train_dataloader()`: 100 000 unlabeled minus 5 000 (`random_split`, seed 42) = 95 000; no labelled image | same indices (`stl10.py`, frozen sha256) |
| Normalisation | mean (0.43, 0.42, 0.39), std (0.27, 0.26, 0.27) | same |
| Views | RandomResizedCrop(96), flip 0.5, colour jitter 0.8/0.8/0.8/0.2 with p 0.8, grayscale 0.2, Gaussian blur kernel int(9.6) = 9, sigma U(0.1, 2), p 0.5 | same |
| Evaluation transform | Resize(105), CenterCrop(96) | same |
| Encoder | `VGG11Encoder`, 8 conv blocks, max-pool after 1, 2, 4, 6, 8, no biases; `base_image_size` is never passed and does not change the forward pass. Maps at 96 px: 48, 24, 24, 12, 12, 6, 6, 3. Each block's loss on its global average pool, outputs detached between blocks | same |
| Batch | 1024 pairs, shuffled, last partial batch kept (93 steps per epoch) | same |
| Optimiser, schedule | Adam 1e-3, weight decay 1.5e-6 on weights; 10 warmup epochs from 0, cosine to 1e-6, per epoch, 800 epochs | same |
| Loss | predictive 1, Hebbian 1 (epsilon 1e-4), decorrelation 10 | same |

Differences in stage 1:
1. Seeds 0-3, four networks; the authors' command trains one network with seed 1.
2. Blur with torchvision's `GaussianBlur` instead of cv2's (same kernel and sigma law; D-E3).
3. Resumable training: the loader's generator is reseeded every epoch from (seed, epoch) and
   its workers restart every epoch. Same distribution, a different random stream.
4. Monitoring only: every 25 epochs; the probe is fitted on pl_bolts' 4 500 labelled training
   images, as the authors do, but scored on the 500 it sets aside, not on the test split, which
   is never loaded. The authors' validation loss is not logged.
5. The Methods say the cosine reached 4e-9 after 800 epochs (a cosine to 0); the command
   leaves `--final_lr` at its default 1e-6. We follow the command. Supplementary Table 3 was
   not available.

## Stages 2 and 3, protocol `notebook`

Ported from `notebooks/4 - Comparison to experimental data.ipynb` (`swap_notebook.py`,
`swap_notebook_stages.py`):
- Stage 2: dense `Linear(13 * 512, 512)` with bias on the detached last map pooled to 13 x 1;
  Adam at the pretraining base rate **1e-3** (`model.hparams['learning_rate']`; not the rate
  the cosine ended at), weight decay 1.5e-6 on the weight only; 128 images per step; two
  different augmented views, each at X1, Xc or X2 chosen independently per image; loss
  `mse(z1, z2) + hebbian(cat) + 10 decorr(cat)`; 10 epochs over the pretraining images.
- Stage 3: 48 fixed images in order P1, N1, P2, N2, PC, NC (8 each; set 1 swaps at X1, set 2
  at X2); 400 steps of the `dicarlo_protocol` loss over the 8 conv blocks and the dense layer;
  dense layer on SGD 0.02 with weight decay 1.5e-6 (weight only), conv blocks on the Adam
  restored from pretraining at 1e-7.
- P and N: the image of a pair that drives a unit more **at the centre** before any exposure
  is its P at all positions (cell 38), so selectivity at a peripheral position can start
  negative. The methods protocol fixes P at the measured position instead.
- Logged per exposure: `<curve>/p|n` under the notebook's P/N (read by `swap_results`, the
  figures and W1-W4, which normalise to exposure 0); `notebook/delta_<curve>` and `_sem`, the
  notebook's un-normalised plot value (mean of P − N over pairs and units, standard error over
  pairs x units; its y axis runs 0 to 1.3); `notebook/p_set2`, `notebook/n_set2`, its response
  panel (set 2 at its swap position only); `measured/<curve>/p|n`, the methods reading (P fixed
  at the measured position) of the same responses. The notebook's third panel pools the
  control pairs' three positions; `control/p|n` does the same.

Remaining differences from the notebook:
1. **Images**: positions 192-239 of our validation split (`notebook.first_image`), where the
   notebook takes those positions of its test loader. The test split is not touched. The same
   48 images for every seed.
2. Four networks (seeds 0-3) instead of one; on `config-notebook.yaml` also CIFAR-10 at 32 px
   with our CIFAR-10 stage 1 (cosine to 1e-6, 40 000 images).
3. Random streams: positions in stage 2 are drawn per batch from a generator seeded with the
   run seed; the notebook draws per image from the global stream after `seed_everything(1)`.
4. One forward pass of the 96 swap canvases instead of twelve of 8, and the control pairs
   measured without a graph: the same numbers up to rounding. The notebook's eight pull terms
   divided by 8 are computed as four over both sets (equal, the sets being the same size).
5. One extra row at exposure 400, measured after the last step; the notebook's last point is
   399 (the state after 399 steps). Verdicts read the last row.
6. The run repeats stage 3 with the predictive term off (`rule: pred_off`), which the
   notebook does not have.
7. Verdicts W1-W4 use selectivity relative to exposure 0; the notebook plots the raw value.
8. The positive control (`run.sh control`) exists for protocol methods only.

## Memory (40 GB slice)

- STL-10 stage 1, 1024 pairs: **estimated 18-19 GiB peak, so it fits; batch size unchanged.**
  Basis: the CIFAR-10 pretraining peaked at 2 189 MiB (`runs/swap-pretrain-s01/metrics.jsonl`,
  `gpu_peak_mib`); activations scale with the 9 x pixel count. Measured on a CPU here (peak
  working set of one step): 674, 971, 1 215 MiB at 16, 32, 48 pairs of 96 px, i.e. 17 MiB per
  pair. Not measured on a GPU: the smoke cut's `gpu_peak_mib` is the real figure.
- STL-10 notebook protocol: stage 2 passes 128 canvases of 1248 x 96 (about 5 GB); stage 3
  holds 96 canvases with gradients, estimated 11 GiB. About 1-1.5 h per seed (estimate).
- STL-10 methods protocol: 1024 canvases at once would need about 40 GB, so the frozen conv
  blocks take 128 at a time (`conv_batch_size`; same result); stage 3 estimated 15 GiB.
- CIFAR-10 notebook protocol: estimated under 3 GiB and 5-10 minutes per seed (3 130 stage-2
  steps at about the 12 s per epoch of the pretraining loader, then 2 x 401 passes of 96
  canvases of 416 x 32).

## Launch (HPC, from the code snapshot's root)

CIFAR-10, notebook protocol (the snapshot needs `runs/swap-pretrain-s01` and `-s23`):

    LPL_EXPERIMENT=swap sbatch --job-name=swap-notebook-s0123 \
        research/experiments/convnet/slurm_job.sh swap-notebook-s0123 swap config-notebook.yaml 0 1 2 3

STL-10 data, once: `uv run python -m neuroscience_project.lpl.stl10 --data-root data/stl10`
(2.6 GB, MD5-checked), or link an existing copy to `data/stl10` (`push_code_hpc.sh` links only
CIFAR-10 into a snapshot).

STL-10 smoke (a run folder of its own):

    LPL_EXPERIMENT=swap RLAB_SMOKE=1 sbatch --time=01:00:00 --job-name=swap-stl10-smoke \
        research/experiments/convnet/slurm_job.sh swap-stl10-smoke pretrain pretrain-stl10.yaml

STL-10 stage 1, per seed S in 0 1 2 3 (measured: 16-17 h, one job; the estimate was 56 h, so three were planned, each
continuing the run folder of the one before; `--dependency=afterany:<job id>` chains them):

    LPL_EXPERIMENT=swap sbatch --time=24:00:00 --job-name=swap-stl10-pretrain-sS \
        research/experiments/convnet/slurm_job.sh swap-stl10-pretrain-sS pretrain pretrain-stl10.yaml S

A job that finds the seed finished exits after loading the validation images. `log.txt` and
`exit_code` in the run folder are those of the last job; each job keeps its own
`slurm-<name>-<id>.out`.

STL-10 stages 2 and 3, once `checkpoints/lpl-seed<S>.pt` exists in all four run folders:

    LPL_EXPERIMENT=swap sbatch --time=24:00:00 --job-name=swap-stl10-exposure-s01 \
        research/experiments/convnet/slurm_job.sh swap-stl10-exposure-s01 swap config-stl10.yaml 0 1
    LPL_EXPERIMENT=swap sbatch --time=24:00:00 --job-name=swap-stl10-exposure-s23 \
        research/experiments/convnet/slurm_job.sh swap-stl10-exposure-s23 swap config-stl10.yaml 2 3

## Resuming stage 1

`training.checkpoint_every_epochs: 1`: after every epoch the weights, Adam's state, the epoch
and step counts, all generator states and the config are written to
`checkpoints/lpl-seed<S>.training.pt` (temporary file, fsync, rename). A job started in a run
folder that holds this file checks that the config is the same (only `seeds` may differ),
continues, logs `resumed from ... at epoch k/800` and writes a metrics row with
`resumed_from_epoch`. The metrics file only grows; an epoch whose row is already there is not
logged twice. On a CPU a killed-and-resumed run is bit-identical to an uninterrupted one
(`tests/test_lpl_resume.py`); on a GPU the two differ by cuDNN's run-to-run nondeterminism.
`env.json`, `inputs.sha256.json` and `config.resolved.json` are rewritten by every job: the
code snapshot must not change between the jobs of one seed (only the config is checked).
