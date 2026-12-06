# Hebbian + predictive plasticity: a reproduction of Halvagal & Zenke (2023)

Final project for Computational Neuroscience (Bocconi, course 20882), by Hatem Saadallah and
Nour Jennane. It covers:
- a 20-minute talk on
  M. S. Halvagal & F. Zenke, *The combination of Hebbian and predictive plasticity learns
  invariant object representations in deep sensory networks*, Nature Neuroscience 26,
  1906–1915 (2023);
- a from-scratch reproduction of two of its experiments, with my own PyTorch code.

## Results at a glance

| Experiment | Paper | Mine | Verdict |
|---|---|---|---|
| Single neuron, Fig. 2b: LPL selectivity χ across σ_y = 0.01–100 | ≈ 0.73 everywhere | ≥ 0.70 everywhere (10 seeds) | reproduced |
| Fig. 2b: Hebbian-only and Oja switch to the fast feature | above σ_y ≈ 1 | χ ≤ 0.003 above σ_y = 1.33 | reproduced |
| Fig. 2c: predictive-only neuron collapses | activity → 0 | 4 · 10⁻⁸ | reproduced |
| ED Fig. 8a–b: crossovers | LPL tracks the predictable feature | yes, switch at P = 0.5 | reproduced |
| CIFAR-10 layer-local VGG-11, last-layer readout, LPL | 59.4 ± 0.4 % | **59.7 ± 0.6 %** (4 seeds, test set, ± s.e.m.) | reproduced |
| Same, supervised (layer-local) / pixels | 81.7 / 35.9 % | 82.0 / 35.9 % | reproduced |
| ED Fig. 9a–b: ablation readouts by layer | Pred. off ≈ 21, Decorr. off ≈ 21, Hebb. off 10, shuffled ≈ 36 | 20.8, 19.8, 10.0, 35.4 % | reproduced |
| ED Fig. 9c: Decorr. off is one-dimensional | PR ≈ 1 | PR 1.01 | reproduced |
| ED Fig. 9c: Pred. off has a higher PR than LPL | ≈ 27 vs ≈ 14.5 | **23 vs 34**, also measured exactly as the paper's code | **not reproduced** |

Pre-registered tests: 13 of 15 criteria hold. The two that fail are
1. Hebb. off keeps 6 % of LPL's activity in block 1. It is collapsed everywhere else, and
   its readout is at chance.
2. The PR ordering in the last row above.

Full write-up, with every number traced to its file: [`research/experiments/results.md`](research/experiments/results.md).

![Readout by layer](research/experiments/convnet/figures/readout_by_layer.png)

## The talk

| File | What |
|---|---|
| [`presentation/lpl_talk.pptx`](presentation/lpl_talk.pptx) | 21 main slides and 5 backup slides, with timed speaker notes (≈ 19 min) |
| [`presentation/lpl_talk.pdf`](presentation/lpl_talk.pdf) | PDF backup for screen-share |
| [`presentation/qa-prep.md`](presentation/qa-prep.md) | Prepared answers for the 10-minute Q&A |
| [`presentation/outline.md`](presentation/outline.md) | Slide-by-slide plan and time budget |

The deck is generated from source, so every number on it comes from the recorded aggregates:

    cd presentation && npm install && node build_deck.js
    soffice --headless --convert-to pdf lpl_talk.pptx

## Repository layout

| Path | Contents |
|---|---|
| `src/neuroscience_project/lpl/` | The LPL rule (`rule.py`), the single-neuron experiment (`toy*.py`), the layer-local VGG-11 (`convnet*.py`), the linear probe (`probe.py`), the data split (`data.py`), and the figure and results code |
| `tests/` | pytest suite |
| `research/papers/` | Reading notes on the paper and its code, and background notes |
| `research/experiments/reproduction-plan.md` | Pre-registered hypotheses, cutoffs and every deviation from the paper |
| `research/experiments/toy/`, `convnet/` | Frozen `config.yaml`, `run.sh`, and the figures |
| `research/experiments/convnet/runs/` | Every conv-net run folder: config, metrics, environment, log. Checkpoints are kept in the private HF dataset |
| `research/experiments/r00xx-*/` | Earlier cards: the toy runs, smoke tests and timing |
| `research/decision-log.md` | Dated record of every decision and incident |

## Reproducing

Needs [uv](https://docs.astral.sh/uv/). The lock file targets Linux with CUDA 12.6.

    uv sync --frozen
    uv run python -m neuroscience_project.lpl.data --data-root data/cifar10

**Single neuron** runs on a CPU (3 530 runs):

    bash research/experiments/toy/run.sh
    uv run python -m neuroscience_project.lpl.toy_figures --run-dir <run dir> --out research/experiments/toy/figures

**Conv net**: one condition per call, every seed of the config (800 epochs, about 45 min per
seed on an H200):

    bash research/experiments/convnet/run.sh lpl 0 1 2      # also pred_off, hebb_off, decorr_off,
                                                            # lpl_shuffled, supervised, random_init, pixels

Seeds 0–2 ran on Hugging Face Jobs:
- `push_code_hf.sh` uploads a code snapshot to a private dataset;
- `launch_hf.sh <run name> h200 <condition> <seeds>` starts a job;
- the job sends its run folder back to the dataset.

Seed 3 and the swap experiment ran on the Bocconi HPC (Slurm), from a `git archive` snapshot
of a commit made by `research/experiments/convnet/push_code_hpc.sh` (never from the working
tree: on Windows it has CRLF line endings, which `sbatch` refuses):
`sbatch --job-name=<run name> research/experiments/convnet/slurm_job.sh <run name> <condition> 3`.

**Test evaluation, then the figures and aggregates.** Each record is written once. The
readout of seeds 0–2 and of seed 3 went into separate records, because seed 3 was added later:

    R=research/experiments/convnet/runs
    C=research/experiments/convnet/config.yaml
    RLAB_METRICS=$R/test-eval/metrics.jsonl uv run python -m neuroscience_project.lpl.convnet_test \
        --config $C --checkpoints $R/e800-*-s[012] $R/baseline-random_init --pixel-seeds 0 1 2
    RLAB_METRICS=$R/test-eval-s3/metrics.jsonl uv run python -m neuroscience_project.lpl.convnet_test \
        --config $C --checkpoints $R/e800-*-s3 $R/baseline-random_init-s3 --pixel-seeds 3
    RLAB_METRICS=$R/test-representation/metrics.jsonl uv run python -m neuroscience_project.lpl.convnet_test \
        --config $C --measure representation --checkpoints $R/e800-* $R/baseline-random_init*
    uv run python -m neuroscience_project.lpl.convnet_figures --runs $R/e800-* $R/baseline-* \
        --test-metrics $R/test-eval/metrics.jsonl $R/test-eval-s3/metrics.jsonl \
            $R/test-representation/metrics.jsonl \
        --out research/experiments/convnet/figures

`convnet_test` refuses to run if its metrics file already exists, so the test set cannot be
scored twice by accident.

**Checks:**

    uv run ruff format --check . && uv run ruff check . && uv run pyright && uv run pytest

## Deviations from the paper (short list)

The full list is in [`reproduction-plan.md`](research/experiments/reproduction-plan.md) §4.
Matched to the paper: 4 seeds, 800 epochs, mean ± s.e.m., the same 40k/10k split, the same
probe protocol, and activity and dimensionality on the test images as its `eval.py`. Where the
paper's text and its code disagree, the code is followed, because the published numbers come
from it (e.g. a symmetric predictive loss with no stop-gradient). What still differs:
- training is monitored on a validation split, never the test set (the code scores test every
  epoch; this does not touch the final numbers);
- GPUs and libraries: seeds 0–2 on H200 (TF32 convolutions), seed 3 on an A100 MIG slice,
  PyTorch 2.14 instead of 1.11, torchvision blur instead of cv2;
- scope: CIFAR-10 layer-local only, plus a random-init baseline the paper does not have.

## Licence and credits

- Paper figures in the deck are used under CC BY 4.0, credited on each slide.
- CIFAR-10: Krizhevsky (2009).
- Code: MIT licence ([`LICENSE`](LICENSE)), © 2026 Hatem Saadallah and Nour Jennane. It was
  written against the paper and the authors' public code (`fmi-basel/latent-predictive-learning`,
  also MIT), and the notes record where the two differ.
- Everything on Hugging Face (public, MIT), gathered in the collection
  [LPL reproduction: Halvagal & Zenke 2023](https://huggingface.co/collections/HatemSaadallah/lpl-reproduction-halvagal-and-zenke-2023-6b151c3e1921e6cad7772947):
  - [`lpl-vgg11-cifar10`](https://huggingface.co/HatemSaadallah/lpl-vgg11-cifar10): final weights, 7 conditions × 4 seeds;
  - [`lpl-reproduction-runs`](https://huggingface.co/datasets/HatemSaadallah/lpl-reproduction-runs): every run's config, metrics, logs and the test-set records.
