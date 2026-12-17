# Hebbian + predictive plasticity: a reproduction of Halvagal & Zenke (2023)

Can a deep convolutional network learn useful image representations **without labels and without
end-to-end backpropagation**? This repository reproduces **Latent Predictive Learning (LPL)** from
Halvagal & Zenke (*Nature Neuroscience*, 2023): a self-supervised learning rule applied
**independently at every layer** (with `.detach()` between blocks, so no gradients flow backward
through the network).

In ML terms, LPL is a layer-local, non-contrastive SSL objective (close in spirit to VICReg)
trained on pairs of augmented views of the same image. For a layer's pooled activations
$z^{(1)}, z^{(2)} \in \mathbb{R}^{B \times M}$ over a batch of $B$ images and $M$ channels
($\lambda_1 = 1,\ \lambda_2 = 10$):

$$\mathcal{L}_{\text{LPL}} = \underbrace{\frac{1}{BM}\left\|z^{(1)} - z^{(2)}\right\|_F^2}_{\mathcal{L}_{\text{pred}}\ \text{(invariance)}} + \lambda_1 \underbrace{\left(-\frac{1}{M}\sum_{i=1}^{M}\log(\sigma_i^2 + \varepsilon)\right)}_{\mathcal{L}_{\text{Hebb}}\ \text{(prevent collapse)}} + \lambda_2 \underbrace{\frac{1}{M(M-1)}\sum_{i \neq j} C_{ij}^2}_{\mathcal{L}_{\text{decorr}}\ \text{(prevent redundancy)}}$$

- **Predictive term**: pulls the two views' representations together (invariance).
- **Hebbian (variance) term**: pushes each unit's within-batch variance $\sigma_i^2$ up, so
  outputs do not collapse to zero.
- **Decorrelation term**: pushes off-diagonal covariances $C_{ij}$ toward zero, so units do not
  collapse onto one direction (averaged over both views in the conv net, $\varepsilon = 10^{-4}$).

We reimplemented the paper's experiments in PyTorch: the 2-D single neuron, a layer-local VGG-11
on CIFAR-10 with all ablations and the end-to-end and contrastive baselines, STL-10 (Fig. 3),
the IT "swap" experiment, MNIST toy digits and 3D Shapes. The spiking network and STDP protocols
run on the authors' released simulator. Two extensions are our own: an STDP metaplasticity
phase diagram, and layer-local VICReg against layer-local LPL. Only ImageNet-1k was left out
(HPC disk and quota limits).

*Final project for Computational Neuroscience (Bocconi, course 20882), by Hatem Saadallah and
Nour Jennane, based on M. S. Halvagal & F. Zenke, "The combination of Hebbian and predictive
plasticity learns invariant object representations in deep sensory networks", Nature
Neuroscience 26, 1906–1915 (2023).*

## Results at a glance

Pass/fail criteria were fixed in the repo before each run (with commit hashes in
[`results.md`](research/experiments/results.md)); the authors reviewed and adopted all
criteria, cutoffs and listed deviations on 2026-12-11. Anything decided after seeing a result is
labelled **post hoc**. ± is s.e.m. over seeds; CIFAR-10 and STL-10 numbers are test-set
linear-probe accuracy at the last block.

**Strength:** *Strong* = paper's protocol and budget, ≥ 4 seeds,
headline numbers match the paper; failures are listed. *Sound* =
holds, but with a protocol change, a post-hoc step, one deterministic run, or a qualitative
match to the paper's figures with no published numbers to compare. *Exploratory* =
reduced budget or modified protocol; read as indicative, not as a reproduction.

| Workstream | Paper figure / table | Strength | Paper vs. ours | Main caveat / direction |
|---|---|---|---|---|
| Single neuron, 10 seeds | Fig. 2b–c, ED Fig. 8 | Strong | selectivity χ ≈ 0.73 at every noise level vs ≥ 0.70 everywhere; Hebbian-only and Oja switch to the fast feature | none of note |
| CIFAR-10 layer-local VGG-11, 4 seeds | Table 1, ED Fig. 9 | Strong | LPL **59.7 ± 0.6 %** (59.4); supervised layer-local 82.0 % (81.7); pixels 35.9 % (35.9); ablations collapse as in ED Fig. 9a–b | 2 of our 9 criteria fail: Hebb. off keeps 6 % of LPL's activity in block 1 (the paper's figure shows about the same), and the dimensionality ordering: participation ratio LPL 34 vs Pred. off 23, while ED Fig. 9c shows ≈ 14.5 vs ≈ 27. The authors' own notebook output shows ≈ 34 vs ≈ 23, as ours |
| CIFAR-10 end-to-end and contrastive, 4 seeds | Table 1 | Strong | E2E LPL **69.9 ± 0.3 %** (70.4); supervised E2E 87.1 % (87.1); layer-local contrastive 66.0 ± 0.5 % (67.4) | contrastive is 1.4 pp below the paper; it peaks at block 6 (75.0 %), above Table 1's block 8 |
| IT swap, 4 seeds | Fig. 4 | Sound (post hoc) | swap-position selectivity ≈ 0.3 of its start (paper) vs **1.10 ± 0.07** in the run we planned (it rose); authors' notebook protocol, post hoc: **0.67** (CIFAR-10), **0.55** (STL-10) | our first run followed our reading of the Methods and failed; the notebook protocol passes every criterion in every seed, but the drop is about half the paper's |
| Spiking network, 20 of 20 runs | Fig. 5c–h | Sound | qualitative claims vs all 7 criteria met in 4 of 4 seeds | closest margin: LPL selectivity 0.27 vs a 0.2 cutoff in one seed |
| STDP protocols, one run | Fig. 6, ED Fig. 7 | Sound | frequency dependence and metaplasticity replicate; causal window at 10 Hz **fails** at the default initial mean of 20 (both bands depress) | the 3 seeds are identical, so this is one deterministic run |
| Extension #1: STDP phase diagram | – (ours) | Exploratory (post hoc) | initial mean 10–15 gives a biphasic Hebbian window; 20 lies just past the boundary | descriptive only, no verdict |
| MNIST toy digits, 4 seeds | Supp. S4 | Sound | LPL follows whichever feature is slow (location 0.48, digit 0.42); Pred. off and Oja do not | one linear neuron, a toy |
| 3D Shapes, 16 of 16 runs | ED Figs 4–5 | **Exploratory** | shape probe ≈ 100 % vs LPL 91.82 % val / 91.33 % test (pixels 98.55 / 98.15 %); hue-only rank correlation ρ (post hoc) LPL 0.973 val / 0.974 test vs Pred. off 0.067 / 0.039, pixels 0.010 / 0.006 | 78 epochs (notebook 400), bf16, batch-64 disentanglement estimator (0.52 vs paper ≈ 0.95); shape criterion falsified; the original six-factor ρ is left unjudged |
| STL-10 layer-local, 3 seeds | Fig. 3, Table 1 | **Exploratory** | LPL **64.5 ± 0.2 %** (63.2); supervised layer-local 69.8 % (70.8); the three ablations fail in three different ways, as in Fig. 3 | modified protocol: batch 256 (paper 1,024), 100k unlabeled images, 4,000-image probe (paper 4,500), 400 epochs (paper 800) |
| Extension #2: layer-local VICReg vs LPL, CIFAR-10, 3 seeds | – (ours) | **Exploratory** | 10k-validation probe, block 8: VICReg **54.54 ± 0.19 %** (peak block 5, 57.12 ± 0.17 %) vs LPL 60.18 ± 0.27 % on the same seeds, a gap of **5.65 ± 0.46 pp** (5.13 pp vs all 4 LPL seeds) | VICReg at default coefficients (25, 25, 1) scores lower under layer-local training; one untuned setting, n = 3 |

Per-experiment tables, every criterion and its verdict, per-seed values, the commit at which
each set of criteria was fixed, and the full reproduce commands are in
[`research/experiments/results.md`](research/experiments/results.md). Every number above comes
from a recorded metrics file or from the summary tables in
`research/experiments/summary_tables/` (regenerated by
`uv run python -m neuroscience_project.lpl.results_tables`).

![Readout by layer](research/experiments/convnet/figures/readout_by_layer.png)

## How this was built

This is a two-author course project (Bocconi 20882, Hatem Saadallah and Nour Jennane). We built
it with AI coding and orchestration agents (Claude, Codex, Antigravity), which did most of the
implementation, testing and HPC job orchestration. We are responsible for the experimental
decisions, the verification of results, and the final sign-off; the dated record of who decided
what is in [`research/decision-log.md`](research/decision-log.md).

## The talk

| File | What |
|---|---|
| [`presentation/lpl_talk.pptx`](presentation/lpl_talk.pptx) | 20-minute deck with timed speaker notes and backup slides |
| [`presentation/lpl_talk.pdf`](presentation/lpl_talk.pdf) | PDF backup for screen-share |
| [`presentation/qa-prep.md`](presentation/qa-prep.md) | Prepared answers for the 10-minute Q&A |
| [`presentation/outline.md`](presentation/outline.md) | Slide-by-slide plan and time budget |

The deck is generated from source, so its numbers come from the recorded aggregates:

    cd presentation && npm install && node build_deck.js
    soffice --headless --convert-to pdf lpl_talk.pptx

The deck uses Calibri and Cambria. Without them, install Carlito and Caladea (same metrics) before
exporting the PDF, or the line breaks change.

## Notebooks

[`notebooks/`](notebooks/) holds executed notebooks that load the recorded metrics, show the
figures and recompute the verdicts; they train nothing. Open with `uv run jupyter lab notebooks/`.
- [`1_single_neuron.ipynb`](notebooks/1_single_neuron.ipynb): Fig. 2, ED Fig. 8.
- [`2_conv_net.ipynb`](notebooks/2_conv_net.ipynb): CIFAR-10 layer-local network, including
  the two criteria that fail.
- [`3_swap_experiment.ipynb`](notebooks/3_swap_experiment.ipynb): Fig. 4, the planned run and
  the post-hoc diagnostics and notebook protocol (CIFAR-10 and STL-10).
- [`4_spiking_network.ipynb`](notebooks/4_spiking_network.ipynb): Fig. 5c–h and the STDP
  protocols of Fig. 6 / ED Fig. 7.

## Repository layout

| Path | Contents |
|---|---|
| `src/neuroscience_project/lpl/` | The LPL rule (`rule.py`), single neuron (`toy*.py`), VGG-11 (`convnet*.py`), swap (`swap_*.py`), spiking and STDP drivers and analysis (`spiking_*.py`, `stdp_*.py`), STL-10 (`stl10*.py`), 3D Shapes (`shapes3d_*.py`), MNIST (`mnist_*.py`), layer-local VICReg (`table_s2_*.py`), probe, data split, figures and result tables |
| `tests/` | pytest suite |
| `research/papers/` | Reading notes on the paper and its code |
| `research/experiments/reproduction-plan.md` | Hypotheses, cutoffs and every deviation from the paper |
| `research/experiments/results.md` | Full write-up, every number traced to its file |
| `research/experiments/<experiment>/` | One folder per experiment (`toy`, `convnet`, `swap`, `spiking`, `stdp`, `mnist`, `shapes3d`, `stl10`, `table_s2`): frozen `config.yaml`, `run.sh`, Slurm script, run folders and figures |
| `research/experiments/summary_tables/` | Cross-experiment summary CSVs used in the table above |
| `research/decision-log.md` | Dated record of every decision and incident |
| `notebooks/`, `presentation/` | Notebooks and talk (see above) |

## Reproducing

Needs [uv](https://docs.astral.sh/uv/). The lock file targets Linux with CUDA 12.6.

    uv sync --frozen
    uv run python -m neuroscience_project.lpl.data --data-root data/cifar10

Every run is started by an experiment's `run.sh` from its frozen `config.yaml`, which copies the
config and `uv.lock` into a fresh run folder. One example per experiment:

    bash research/experiments/toy/run.sh                          # single neuron, CPU
    bash research/experiments/convnet/run.sh lpl 0 1 2 3          # or pred_off, hebb_off, decorr_off,
                                                                  # lpl_shuffled, supervised, lpl_e2e,
                                                                  # supervised_e2e, contrastive, ...
    bash research/experiments/swap/run.sh swap config-notebook.yaml 0 1 2 3
    bash research/experiments/spiking/run.sh lpl 123              # needs the authors' simulator
    bash research/experiments/stdp/run.sh
    bash research/experiments/stl10/run.sh lpl 0 1 2
    bash research/experiments/shapes3d/run.sh lpl 0 1 2 3
    bash research/experiments/mnist/run.sh
    bash research/experiments/table_s2/run.sh vgg11_vicreg_ll 0 1 2

On the HPC each experiment's `slurm_job.sh` wraps the same `run.sh`. The test set is scored
once per network by `convnet_test`, which refuses to overwrite an existing record. The exact
evaluation, figure and aggregate commands are in `results.md`.

**Checks:**

    uv run ruff format --check .
    uv run ruff check .
    uv run pyright
    uv run pytest

## Deviations from the paper (short list)

The full list is in [`reproduction-plan.md`](research/experiments/reproduction-plan.md) §4.
Where the paper's text and its code disagree, we follow the code, because the published numbers
come from it (e.g. a symmetric predictive loss with no stop-gradient). What still differs:
- training is monitored on a validation split, never on test;
- hardware and libraries: H200 and A100 MIG slices, PyTorch 2.14 instead of 1.11, torchvision
  blur instead of cv2;
- scope: no ImageNet-1k, no end-to-end ablations, no STL-10 end-to-end or contrastive, no
  Supp. S3; a random-init baseline is added throughout;
- STL-10: batch 256, 100k unlabeled images, 4,000-image probe, 400 epochs, 3 seeds;
- 3D Shapes: 78 epochs, bf16, a batch-64 disentanglement estimator, single probe instead of
  10-fold cross-validation;
- spiking network: the authors' code unchanged, four seeds instead of one, Intel MPI and a
  two-line MPI fix in Auryn;
- swap: the planned run pretrains on CIFAR-10 (32 px) and follows the Methods text; the authors'
  notebook protocol was run afterwards, post hoc, on CIFAR-10 and STL-10.

## Licence and credits

- Code: MIT licence ([`LICENSE`](LICENSE)), © 2026 Hatem Saadallah and Nour Jennane, written
  against the paper and the authors' public code (`fmi-basel/latent-predictive-learning`, MIT);
  the notes record where the two differ.
- Paper figures in the deck are used under CC BY 4.0, credited on each slide. CIFAR-10:
  Krizhevsky (2009).
- Weights and run records on Hugging Face (public, MIT), in the collection
  [LPL reproduction: Halvagal & Zenke 2023](https://huggingface.co/collections/HatemSaadallah/lpl-reproduction-halvagal-and-zenke-2023-6b151c3e1921e6cad7772947):
  [`lpl-vgg11-cifar10`](https://huggingface.co/HatemSaadallah/lpl-vgg11-cifar10) (final weights,
  7 conditions × 4 seeds) and
  [`lpl-reproduction-runs`](https://huggingface.co/datasets/HatemSaadallah/lpl-reproduction-runs)
  (configs, metrics, logs and test-set records).
