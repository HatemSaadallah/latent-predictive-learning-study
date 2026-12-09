# Hebbian + predictive plasticity: a reproduction of Halvagal & Zenke (2023)

Can a deep convolutional network learn useful image representations **without labels and without
end-to-end backpropagation**? This repository reproduces **Latent Predictive Learning (LPL)** from
Halvagal & Zenke (*Nature Neuroscience*, 2023): a self-supervised learning rule applied
**independently at every layer** (with `.detach()` between blocks, so no gradients flow backward
through the network).

In ML terms, LPL works like a layer-local, non-contrastive SSL objective (close in spirit to
VICReg) trained on pairs of augmented views of the same image. For a layer's pooled activations
$z^{(1)}, z^{(2)} \in \mathbb{R}^{B \times M}$ over a batch of $B$ images and $M$ channels
($\lambda_1 = 1,\ \lambda_2 = 10$):

$$\mathcal{L}_{\text{LPL}} = \underbrace{\frac{1}{BM}\left\|z^{(1)} - z^{(2)}\right\|_F^2}_{\mathcal{L}_{\text{pred}}\ \text{(invariance)}} + \lambda_1 \underbrace{\left(-\frac{1}{M}\sum_{i=1}^{M}\log(\sigma_i^2 + \varepsilon)\right)}_{\mathcal{L}_{\text{Hebb}}\ \text{(prevent collapse)}} + \lambda_2 \underbrace{\frac{1}{M(M-1)}\sum_{i \neq j} C_{ij}^2}_{\mathcal{L}_{\text{decorr}}\ \text{(prevent redundancy)}}$$

- **Predictive term** ($\mathcal{L}_{\text{pred}}$): pulls the two views' representations together
  to learn invariance.
- **Hebbian (variance) term** ($\mathcal{L}_{\text{Hebb}}$): pushes each unit's within-batch
  variance $\sigma_i^2$ up so outputs do not collapse to zero.
- **Decorrelation term** ($\mathcal{L}_{\text{decorr}}$): pushes off-diagonal feature covariances
  $C_{ij}$ toward zero so units do not collapse onto a single redundant direction (averaged over
  both views in the conv net, with $\varepsilon = 10^{-4}$).

This repo contains a from-scratch PyTorch reproduction of the paper's experiments — a 2-D
single-neuron benchmark, a layer-local VGG-11 on CIFAR-10 with full ablations, a feature-rewiring
("swap") experiment on CIFAR-10 and STL-10 — plus the paper's spiking network and STDP
protocols run with the authors' released simulator, all evaluated against pre-registered
pass/fail criteria, alongside a 20-minute talk deck.

*Final project for Computational Neuroscience (Bocconi, course 20882), by Hatem Saadallah and
Nour Jennane, based on M. S. Halvagal & F. Zenke, "The combination of Hebbian and predictive
plasticity learns invariant object representations in deep sensory networks", Nature Neuroscience
26, 1906–1915 (2023).*

## Results at a glance

| Experiment | Paper | Mine | Verdict |
|---|---|---|---|
| Single neuron, Fig. 2b: LPL selectivity χ across σ_y = 0.01–100 | ≈ 0.73 everywhere | ≥ 0.70 everywhere (10 seeds) | reproduced |
| Fig. 2b: Hebbian-only and Oja switch to the fast feature | above σ_y ≈ 1 | χ ≈ 0.003 or lower above σ_y = 1.33 | reproduced |
| Fig. 2c: predictive-only neuron collapses | activity → 0 | 4 · 10⁻⁸ | reproduced |
| ED Fig. 8a–b: crossovers | LPL tracks the predictable feature | yes, switch at P = 0.5 | reproduced |
| CIFAR-10 layer-local VGG-11, last-layer readout, LPL | 59.4 ± 0.4 % | **59.7 ± 0.6 %** (4 seeds, test set, ± s.e.m.) | reproduced |
| Same, supervised (layer-local) / pixels | 81.7 / 35.9 % | 82.0 / 35.9 % | reproduced |
| ED Fig. 9a–b: ablation readouts by layer | Pred. off ≈ 21, Decorr. off ≈ 21, Hebb. off 10, shuffled ≈ 36 | 20.8, 19.8, 10.0, 35.4 % | reproduced |
| ED Fig. 9c: Decorr. off is one-dimensional | PR ≈ 1 | PR 1.01 | reproduced |
| ED Fig. 9c: Pred. off has a higher PR than LPL | ≈ 27 vs ≈ 14.5 | **23 vs 34**, also measured exactly as the paper's code | **not reproduced** |
| Fig. 4b: swap exposure lowers selectivity at the swap position (CIFAR-10 network, 4 seeds), pre-registered run, my reading of the Methods | ≈ 0.3 of its start | **1.10 ± 0.07** (it rose) | **not reproduced** (W1, W4 falsified; stands) |
| Same, post-hoc diagnostics: dense layer trained 100 / 400 epochs instead of 10 | ≈ 0.3 | 0.90 ± 0.04 / 0.83 ± 0.05; P falls and N rises in 4 of 4 seeds | pattern appears, cutoff not met |
| Same, **post hoc**: the authors' Fig. 4 notebook protocol, same four networks | ≈ 0.3 | **0.67 ± 0.01** (per seed 0.65–0.70); non-swap 1.04 ± 0.02, control 1.04 ± 0.01; Pred. off 0.96 ± 0.01 | W1–W4 met in every seed, post hoc; smaller drop than the paper's |
| Same, **post hoc**: that protocol on STL-10 at 96 px, the paper's dataset (four new networks, 800 epochs) | ≈ 0.3 | **0.55 ± 0.02** (per seed 0.50–0.61); non-swap 1.02 ± 0.03, control 1.04 ± 0.005; Pred. off 0.93 ± 0.02 | W1–W4 met in every seed, post hoc; larger drop than on CIFAR-10, still smaller than the paper's |
| Spiking network, Fig. 5c–h (authors' Auryn simulator, 5 conditions × 4 seeds, 20 of 20 runs) | qualitative: selectivity needs all three terms; no Hebbian term → silent; no inhibition → high rates, low dimensionality | LPL selectivity P1 0.41, P2 0.98; Hebb. off 0.008 Hz; Inhib. off 34.2 Hz vs LPL 5.6 Hz, PR 7.5 vs 32.2 (means over 4 seeds) | **K1–K7: 7 of 7 supported in 4 of 4 seeds** (agent's cutoffs, not researcher-reviewed) |
| STDP protocols, Fig. 6 / ED Fig. 7 (one neuron, 3 seeds) | causal window at 10 Hz; frequency and initial-mean dependence | frequency (S2) and metaplasticity (S3) as in the paper; at initial mean 20 both bands are depression, peak at +12.63 ms | **S2, S3 supported; S1 falsified** at the pre-registered initial mean 20; the 3 seeds are identical |

Pre-registered tests: 12 of 14 pass/fail criteria are met, and the one descriptive
comparison (T4b) agrees. The two that fail are
1. Hebb. off keeps 6 % of LPL's activity in block 1. It is collapsed everywhere else, and
   its readout is at chance.
2. The PR ordering (ED Fig. 9c row above).

The swap experiment (Fig. 4) was added later with its own pre-registered criteria (± is
s.e.m. over 4 seeds):
- As pre-registered, with the added dense layer trained as I read the paper's Methods, W1 and
  W4 are falsified, and W2 and W3 pass only because selectivity rose everywhere. Those
  verdicts stand.
- Everything after that is **post hoc**. The effect grows with dense-layer training (10, 100,
  400 epochs: 1.10, 0.90, 0.83). The authors' own Fig. 4 notebook trains that layer
  differently; ported and run on the same four CIFAR-10 networks it meets W1–W4 in every
  seed. So the earlier miss is attributed to my reading of the Methods, not to the paper or
  the dataset.
- Also post hoc: the same protocol on STL-10 at 96 px, the paper's dataset, with four networks
  pretrained for 800 epochs. W1–W4 are met in every seed again: the swap position ends at
  0.55 ± 0.02 (per seed 0.50–0.61), the non-swap position at 1.02 ± 0.03, the controls at
  1.04 ± 0.005, P falls and N rises in 4 of 4 seeds, and with the predictive term off the swap
  position ends at 0.93 ± 0.02.
- The drop is larger on STL-10 than on CIFAR-10 (0.55 against 0.67; every STL-10 seed is below
  every CIFAR-10 seed) and still smaller than the paper's (≈ 0.3, read by eye).

| Swap run (mean ± s.e.m., 4 seeds) | Status | Swap position | Non-swap | Control | W1–W4 |
|---|---|---|---|---|---|
| CIFAR-10, my reading of the Methods | pre-registered | 1.10 ± 0.07 | 1.27 ± 0.03 | 1.11 ± 0.04 | W1, W4 falsified |
| CIFAR-10, authors' notebook protocol | post hoc | 0.67 ± 0.01 | 1.04 ± 0.02 | 1.04 ± 0.01 | all met |
| STL-10, authors' notebook protocol | post hoc | 0.55 ± 0.02 | 1.02 ± 0.03 | 1.04 ± 0.005 | all met |
| Paper (Fig. 4b, read by eye) | | ≈ 0.3 | ≈ 1.03 | ≈ 0.93 | |

The STL-10 pretraining also logs a linear probe on 500 validation images: 57.6 % at the last
block (4 seeds, s.d. 1.5 points). The paper's Table 1 has 63.2 ± 0.3 % for STL-10, measured on
the test split with its own protocol; the two are not the same measurement and I do not
compare them.

Details: `results.md` §3.

The spiking experiments were run with the authors' released Auryn code, unchanged, and their
criteria were written before any simulation (the cutoffs are the agent's and the researcher
has not reviewed them):
- **Spiking network (Fig. 5c–h), `results.md` §4:** all seven criteria K1–K7 hold in each of
  the four seeds (123–126). The closest to its cutoff is K1, where LPL's P1 selectivity is
  0.272 in seed 124, against 0.2. Seed 123, the paper's only seed, sits within the range of
  the other three on selectivity and firing rates.
- **STDP (Fig. 6, ED Fig. 7), `results.md` §5:**
  - S2 (frequency dependence) and S3 (metaplasticity) are supported.
  - S1, the causal window, is falsified at the pre-registered initial mean of 20. Both bands
    are depression (causal −0.034, anti-causal −0.567), the peak is at +12.63 ms, and the
    window never turns positive.
  - The three seeds give identical curves, so this is one result.

Full write-up, with every number traced to its file: [`research/experiments/results.md`](research/experiments/results.md).

![Readout by layer](research/experiments/convnet/figures/readout_by_layer.png)

## The talk

| File | What |
|---|---|
| [`presentation/lpl_talk.pptx`](presentation/lpl_talk.pptx) | 21 main slides and 8 backup slides (B1–B7 and references), with timed speaker notes (20 min) |
| [`presentation/lpl_talk.pdf`](presentation/lpl_talk.pdf) | PDF backup for screen-share |
| [`presentation/qa-prep.md`](presentation/qa-prep.md) | Prepared answers for the 10-minute Q&A |
| [`presentation/outline.md`](presentation/outline.md) | Slide-by-slide plan and time budget |

The deck is generated from source, so every number on it comes from the recorded aggregates:

    cd presentation && npm install && node build_deck.js
    soffice --headless --convert-to pdf lpl_talk.pptx

## Repository layout

| Path | Contents |
|---|---|
| `src/neuroscience_project/lpl/` | The LPL rule (`rule.py`), the single-neuron experiment (`toy*.py`), the layer-local VGG-11 (`convnet*.py`), the swap experiment (`swap_*.py`), the spiking-network driver and analysis (`spiking_*.py`), the STDP protocol driver and analysis (`stdp_*.py`), the linear probe (`probe.py`), the data split (`data.py`), and the figure and results code |
| `tests/` | pytest suite |
| `research/papers/` | Reading notes on the paper and its code, and background notes |
| `research/experiments/reproduction-plan.md` | Pre-registered hypotheses, cutoffs and every deviation from the paper |
| `research/experiments/toy/`, `convnet/`, `swap/` | Frozen `config.yaml`, `run.sh`, and the figures (`swap/` also has `pretrain.yaml` and the post-hoc `diagnose-*.yaml`, `config-notebook.yaml`, `pretrain-stl10.yaml` and `config-stl10.yaml`, with `stl10-setup.md`) |
| `research/experiments/spiking/` | Fig. 5 network: frozen `config.yaml`, `run.sh`, `build_simulator.sh` (Boost, Auryn and the authors' simulator), `slurm_job.sh`, the 20 run folders in `runs/` and `figures/` (K1–K7 verdicts, aggregates, per-seed values, summary figure) |
| `research/experiments/stdp/` | Fig. 6 / ED Fig. 7 protocols: frozen `config.yaml`, `run.sh`, `slurm_job.sh`, and the run `runs/stdp-fig6-813941/` with its figures and S1–S3 verdicts |
| `research/experiments/convnet/runs/` | Every conv-net run folder: config, metrics, environment, log. Checkpoints are in the public Hugging Face model repo (see Licence and credits) |
| `research/experiments/r00xx-*/` | Earlier cards: the toy runs, smoke tests and timing |
| `research/decision-log.md` | Dated record of every decision and incident |
| `notebooks/` | Executed Jupyter notebooks, one per finished experiment (see Notebooks) |

## Notebooks

[`notebooks/`](notebooks/) presents the finished experiments as executed notebooks:
- [`1_single_neuron.ipynb`](notebooks/1_single_neuron.ipynb): the toy neuron (Fig. 2, ED Fig. 8),
  criteria T1–T5 on the recorded 10-seed run, plus a small live simulation labelled as a demo;
- [`2_conv_net.ipynb`](notebooks/2_conv_net.ipynb): the CIFAR-10 layer-local network
  (Fig. 3 / ED Fig. 9), criteria C1–C7 with the two that fail (C3, C5);
- [`3_swap_experiment.ipynb`](notebooks/3_swap_experiment.ipynb): the swap experiment (Fig. 4),
  W1 and W4 falsified as pre-registered, then the positive control, the two diagnostics and
  the authors' notebook protocol on CIFAR-10 and on STL-10 (W1–W4 met in both), all labelled
  post hoc;
- [`4_spiking_network.ipynb`](notebooks/4_spiking_network.ipynb): the spiking network
  (Fig. 5c–h), criteria K1–K7 on the 20 recorded runs, then the STDP induction protocols
  (Fig. 6, ED Fig. 7), S1–S3.

Each one states the question, the rule and the pre-registered criteria, then calls the package
to load the recorded metrics, show the figures and recompute the verdicts and seed aggregates.
They train no network. Open them with `uv run jupyter lab notebooks/` or in VS Code. Runs
themselves are still started by each experiment's `run.sh` from its frozen config.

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
- `push_code_hf.sh` uploads a code snapshot to a Hugging Face dataset;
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

Every published readout comes from the single completed evaluation (`test-eval/` and
`test-eval-s3/`). An earlier CPU evaluation was aborted after scoring 6 checkpoints; its
partial record is kept in `test-eval-aborted/` (see the decision log) and none of its values
is used. `convnet_test` refuses to run if its metrics file already exists, so an existing
record cannot be overwritten.

**Swap experiment (Fig. 4)**: pretraining, the swap stages and a positive control, each from `research/experiments/swap/run.sh`:

    bash research/experiments/swap/run.sh pretrain 0 1 2 3   # bias-free LPL network, 800 epochs (pretrain.yaml)
    bash research/experiments/swap/run.sh swap 0 1 2 3       # dense layer, then 400 swap exposures (config.yaml)
    bash research/experiments/swap/run.sh swap diagnose-dense100.yaml 0 1 2 3   # post-hoc diagnostic 1
    bash research/experiments/swap/run.sh swap diagnose-dense400.yaml 0 1 2 3   # post-hoc diagnostic 2
    bash research/experiments/swap/run.sh control 0 <dense-seed0.pt>            # positive control, CPU
    uv run python -m neuroscience_project.lpl.swap_figures \
        --metrics research/experiments/swap/runs/swap-exposure-s02/metrics.jsonl \
                  research/experiments/swap/runs/swap-exposure-s13/metrics.jsonl \
        --out research/experiments/swap/figures

The authors' notebook protocol (post hoc), on the same pretrained networks:

    bash research/experiments/swap/run.sh swap config-notebook.yaml 0 1 2 3
    uv run python -m neuroscience_project.lpl.swap_figures \
        --metrics research/experiments/swap/runs/swap-notebook-s0123/metrics.jsonl \
        --out research/experiments/swap/figures/notebook-protocol

The same protocol on STL-10 (post hoc). Stage 1 is one network per seed and took about 16 h
per seed on the HPC's A100 slice (40 GB; 16.1, 17.1 and 16.3 h for seeds 1–3, peak 17.38 GiB);
it saves its state after every epoch, and the same command started again continues the run.
Stages 2–3 took about 35 minutes per seed:

    uv run python -m neuroscience_project.lpl.stl10 --data-root data/stl10     # 2.6 GB, once
    bash research/experiments/swap/run.sh pretrain pretrain-stl10.yaml 0       # then 1, 2 and 3
    bash research/experiments/swap/run.sh swap config-stl10.yaml 0 1 2 3
    uv run python -m neuroscience_project.lpl.swap_figures \
        --metrics research/experiments/swap/runs/swap-stl10-exposure-s01/metrics.jsonl \
                  research/experiments/swap/runs/swap-stl10-exposure-s23/metrics.jsonl \
        --out research/experiments/swap/figures/stl10-notebook-protocol --network STL-10

`config-stl10.yaml` expects the four checkpoints under
`research/experiments/swap/runs/swap-stl10-pretrain-s<seed>/checkpoints`; the Slurm commands
are in `research/experiments/swap/stl10-setup.md`.

`swap_figures` writes the figure, the aggregates and the W1–W4 verdicts; the diagnostics'
are in `figures/diagnose-dense100/` and `figures/diagnose-dense400/`. On the HPC the stages
ran as `LPL_EXPERIMENT=swap sbatch ... slurm_job.sh <run name> <stage> [config] <seeds>`.

**Spiking network (Fig. 5c–h)** runs the authors' C++ simulator, built once on the HPC with
Boost 1.74, Auryn `36b3c197` and Intel MPI (see `reproduction-plan.md` §4.5 for why). Each run
is single-threaded; 20 runs (5 conditions × seeds 123–126) of 100 000 simulated seconds:

    bash research/experiments/spiking/build_simulator.sh ~/spiking   # once
    SPIKING_SIMULATOR_DIR=~/spiking/lpl/spiking_simulations \
        bash research/experiments/spiking/run.sh lpl 123   # also pred_off, hebb_off, inhib_off, inhib_fixed; seeds 124-126
    uv run python -m neuroscience_project.lpl.spiking_figures \
        --runs research/experiments/spiking/runs/*-s* --out research/experiments/spiking/figures

On the HPC: `sbatch --job-name=<name> research/experiments/spiking/slurm_job.sh <condition>:<seed> ...`
runs several simulations in one CPU job. `spiking_figures` writes `spiking_summary.png`,
`spiking_aggregates.csv`, `spiking_per_seed.csv` and the K1–K7 verdicts.

**STDP (Fig. 6, ED Fig. 7)** uses the same simulator build. One CPU job of about an hour runs
all 240 single-neuron simulations (two grids × 3 seeds), then the measurement, the figures
and the S1–S3 verdicts:

    sbatch --job-name=stdp research/experiments/stdp/slurm_job.sh
    # or, anywhere the simulator is built:
    RLAB_RUN_DIR=research/experiments/stdp/runs/<name> SPIKING_HOME=~/spiking \
        bash research/experiments/stdp/run.sh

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
- scope: CIFAR-10 layer-local only, plus a random-init baseline the paper does not have;
- spiking network: the authors' code unchanged, but four seeds instead of their one, a two-line
  MPI fix in Auryn's error paths, Intel MPI instead of OpenMPI, and an excitatory → inhibitory
  connectivity redrawn once with a fixed seed because theirs has none (D-K1 to D-K7);
- STDP: the authors' sweep scripts re-expressed in `stdp/run.sh` with the same flags, seeds
  124–125 added, weight change shown relative to the initial weight (D-P1 to D-P5);
- the pre-registered swap experiment pretrains on CIFAR-10 (32 px), not STL-10 (96 px) as the
  paper, and its stages 2–3 follow the Methods text, which differs from the authors' notebook
  (run post hoc as a second protocol, on CIFAR-10 and then on STL-10);
- the STL-10 swap run uses four seeds where the authors' command trains one network, takes its
  48 exposure images from my validation split instead of the test loader, and one of its four
  networks (seed 0) was trained in two jobs, resumed from its checkpoint at epoch 749
  (`results.md` §3.6).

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
