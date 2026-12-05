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
| CIFAR-10 layer-local VGG-11, last-layer readout, LPL | 59.4 ± 0.4 % | **60.2 ± 0.5 %** (3 seeds, test set) | reproduced |
| Same, supervised (layer-local) / pixels | 81.7 / 35.9 % | 81.8 / 35.9 % | reproduced |
| ED Fig. 9a–b: ablation readouts by layer | Pred. off ≈ 21, Decorr. off ≈ 21, Hebb. off 10, shuffled ≈ 36 | 20.9, 19.5, 10.0, 35.8 % | reproduced |
| ED Fig. 9c: Decorr. off is one-dimensional | PR ≈ 1 | PR 1.01 | reproduced |
| ED Fig. 9c: Pred. off has a higher PR than LPL | ≈ 27 vs ≈ 14.5 | **24 vs 34** | **not reproduced** |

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

The runs in this repository ran on Hugging Face Jobs:
- `push_code_hf.sh` uploads a code snapshot to a private dataset;
- `launch_hf.sh <run name> h200 <condition> <seeds>` starts a job;
- the job sends its run folder back to the dataset.

**One-time test evaluation, then the figures and aggregates:**

    RLAB_METRICS=research/experiments/convnet/runs/test-eval/metrics.jsonl \
    uv run python -m neuroscience_project.lpl.convnet_test --config research/experiments/convnet/config.yaml \
        --checkpoints research/experiments/convnet/runs/e800-* --pixel-seeds 0 1 2
    uv run python -m neuroscience_project.lpl.convnet_figures \
        --runs research/experiments/convnet/runs/e800-* research/experiments/convnet/runs/baseline-* \
        --test-metrics research/experiments/convnet/runs/test-eval/metrics.jsonl \
        --out research/experiments/convnet/figures

`convnet_test` refuses to run if its metrics file already exists, so the test set cannot be
scored twice by accident.

**Checks:**

    uv run ruff format --check . && uv run ruff check . && uv run pyright && uv run pytest

## Deviations from the paper (short list)

The full list is in [`reproduction-plan.md`](research/experiments/reproduction-plan.md) §4.
- 3 seeds instead of 4.
- Training is monitored on a validation split, never the test set.
- Activity and dimensionality are measured on validation data.
- The deep-net predictive loss is symmetric, as in the official code, with no stop-gradient.
- GPUs: H200 with TF32 convolutions.

## Licence and credits

- Paper figures in the deck are used under CC BY 4.0, credited on each slide.
- CIFAR-10: Krizhevsky (2009).
- The reproduction code is my own. It was written against the paper and the authors' public
  code (`fmi-basel/latent-predictive-learning`), and the notes record where the two differ.
