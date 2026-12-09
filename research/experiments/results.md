# Results: reproduction of Halvagal & Zenke (2023), LPL

Card r0017, updated 2026-12-06 for **n = 4 seeds**, as the paper, 2026-12-07 for the
STL-10 swap run (§3.6), and 2026-12-09 for the spiking network (§4) and the STDP protocols
(§5). Every hypothesis below was
fixed before any run, with its cutoffs, in `reproduction-plan.md` §2 (approved by the
researcher on 2026-11-28). Each number names its file. Conv-net numbers are **mean ± s.e.m.
over 4 seeds**, as the paper's Table 1, with s.d. and min–max where it matters. A difference is
claimed only when it passes the plan's margin **and** every seed agrees.

**Summary (single neuron and conv net).** 12 of the 14 pre-registered pass/fail criteria are
met, at n = 3 and again at n = 4, and the one descriptive comparison (T4b) agrees. The two
that fail are both in the conv net, and both are about the size of a collapse measure, not
about readout:
- **C3 (Hebb. off):** activity collapses in blocks 2–8 (0.01–0.4 % of LPL's), but block 1
  keeps 6.2 %, so the "< 1 % at every block" criterion fails.
- **C5 (Pred. off):** the readout predictions hold, but Pred. off's last-layer dimensionality
  is *lower* than LPL's (23.4 vs 34.2), the opposite of the paper's ordering. Measuring it
  exactly as the paper's code does (test images, batches of 256) does not change this.

Everything else reproduces. Layer-local LPL reaches **59.7 ± 0.6 %** CIFAR-10 test readout at
the last layer (paper 59.4 ± 0.4 %), supervised **82.0 ± 0.2 %** (paper 81.7 ± 0.2 %) and
pixels **35.9 %** (paper 35.9 %). The per-layer curves of LPL, Pred. off and LPL shuffled lie
on the paper's ED Fig. 9b values, and LPL's activity per layer matches ED Fig. 9d within 0.05.

**Swap experiment (Fig. 4), added 2026-12-06 (§3).**
- **Pre-registered run** (stages 2–3 built from the paper's Methods text, protocol `methods`):
  it does **not** reproduce the paper. Selectivity rose at the swap position (1.10 ± 0.07,
  cutoff ≤ 0.8), so **W1 and W4 are falsified, and those verdicts stand.**
- **Post hoc, diagnostics:** the effect grows with the training of the added dense layer. At
  10, 100 and 400 dense epochs the swap-position selectivity ends at 1.10 ± 0.07, 0.90 ± 0.04
  and 0.83 ± 0.05; W1 is still not met at 400 (three of four seeds above 0.8).
- **Post hoc, the authors' notebook protocol:** the notebook that drew Fig. 4 trains the dense
  layer differently from our reading of the Methods. Ported and run on the same four CIFAR-10
  networks, it meets W1–W4 in every seed: swap position 0.67 ± 0.01 (per seed 0.65–0.70),
  non-swap 1.04 ± 0.02, control 1.04 ± 0.01, P falls and N rises in 4 of 4 seeds, and no such
  drop with the predictive term off (0.96 ± 0.01). Following plan §4.6, written before this
  run, the earlier miss is attributed to this project's reading of the Methods, not to the
  paper or the dataset. The drop is still smaller than the paper's ≈ 0.3.
- **Post hoc, the same protocol on STL-10, the paper's dataset (added 2026-12-07):** four
  networks pretrained for 800 epochs at 96 px. W1–W4 are again met in every seed: swap position
  0.55 ± 0.02 (per seed 0.50–0.61, s.d. 0.05), non-swap 1.02 ± 0.03, control 1.04 ± 0.005,
  P falls and N rises in 4 of 4 seeds, Pred. off 0.93 ± 0.02. The drop is larger than on
  CIFAR-10 (every STL-10 seed is below every CIFAR-10 seed) and still smaller than the
  paper's ≈ 0.3.
- Both notebook-protocol results were obtained after seeing the pre-registered failure and
  are labelled post hoc throughout. They do not change the pre-registered verdicts.

**Spiking network (Fig. 5c–h), added 2026-12-09 (§4).**
- **7 of 7 pre-registered criteria (K1–K7) supported in 4 of 4 seeds** (123–126), 20 of 20
  runs (5 conditions × 4 seeds) with the authors' Auryn simulator
  (`spiking/figures/spiking_verdicts.csv`). The cutoffs are the agent's and were not reviewed
  by the researcher.

**STDP induction protocols (Fig. 6, ED Fig. 7), added 2026-12-09 (§5).**
- **S2 (frequency dependence) and S3 (metaplasticity) supported in 3 of 3 seeds; S1 (causal
  window) falsified** at the pre-registered initial mean of 20: both bands are depression
  (causal −0.0337, anti-causal −0.5673), the peak is at +12.63 ms, and the causal band is only
  0.53 above the anti-causal one (`stdp_verdicts.csv`). The three seeds give identical curves,
  so this is one result, not three.

---

## 1. Single neuron (Fig. 2b, 2c, ED Fig. 8a, 8b)

Source: run r4 of card r0011 (`r0011-toy-runs-lpl-hebbian-only/runs/r4`), 10 seeds, 10 000
SGD steps per run, 3 530 runs. Aggregates: `toy/figures/*.csv` (one row per series and grid
point, 10-seed mean). Figures: `toy/figures/`.

| ID | Criterion (plan §2.1) | Measured (10-seed means) | Verdict |
|---|---|---|---|
| T1 | LPL χ ≥ 0.65 at all 50 σ_y (P = 0) | min over the grid 0.702 (`fig2b_…csv`, lpl) | **supported** |
| T2 | Pred. off and Oja: χ ≥ 0.65 for σ_y ≤ 0.754, ≤ 0.05 for σ_y ≥ 1.326 | both: min 0.721 below, max 0.003 above (`fig2b_…csv`) | **supported** |
| T3 | σ_y = 1, mean \|z\| over the last 1 000 steps: LPL in [2.9, 3.9], Hebb. off < 0.05, Pred. off > 1.0 | LPL 3.430 (3.428–3.432), Hebb. off 4.2e-8 (max 7.2e-8), Pred. off 3.201 (min 2.920) (`r0011…/result.md`, r4) | **supported** |
| T4 | P = 0.2: LPL χ ≥ 0.65 for σ_y ≤ 20; Pred. off and Oja meet T2's bounds | LPL min 0.714; Pred. off and Oja min 0.722 below, max 0.003 above (`ed8a_…csv`) | **supported** |
| T4b | descriptive: LPL endpoint at σ_y = 100 within ±0.15 of the paper's 0.57 | 0.606 (`ed8a_…csv`) | **agrees** |
| T5 | σ_y = 1: LPL χ ≥ 0.65 for P ≤ 0.429, ≤ 0.05 for P ≥ 0.571 | min 0.726 below, max 0.004 above (`ed8b_…csv`) | **supported** |

Notes:
- χ is scale-free, so the collapsed Hebb. off neuron keeps LPL's χ (0.731); collapse shows
  only in activity (T3). The figures put the two side by side (`fig2c_activity_over_training`).
- One LPL seed dips to χ = 0.45 at σ_y = 32.4 in Fig. 2b; the mean stays above 0.70 there.

## 2. CIFAR-10 layer-local conv net (ED Fig. 9a–d)

**Runs.** 24 training runs, one per (condition, seed), seeds 0–3, the paper's 800 epochs:
`convnet/runs/e800-<condition>-s<seed>/` (all exit 0). Seeds 0–2 ran on Hugging Face Jobs
H200 GPUs; seed 3 on the Bocconi HPC (MIG 4g.40gb slice of an A100 80GB, `slurm_job.sh`).
Baselines without training: `baseline-random_init/`, `baseline-pixels/` (seeds 0–2) and
`baseline-*-s3/`.

**Test-set records.** Every published readout comes from the single completed evaluation
below. An earlier CPU evaluation was aborted after scoring 6 checkpoints; its partial record is
kept in `runs/test-eval-aborted/` (decision log) and none of its values is used. The test
script refuses to overwrite an existing output path, so no record was rewritten:
- `runs/test-eval/` — readout of seeds 0–2 (probe fitted on the 10 000 validation images,
  scored on the 10 000 test images, as the paper's `eval.py`);
- `runs/test-eval-s3/` — the same for seed 3;
- `runs/test-representation/` — activity, dead units and participation ratio of all four seeds
  on the test images, per batch of 256, as `eval.py` computes the values plotted in ED 9c–d.

**Aggregates** (mean, s.d., s.e.m., min, max over seeds, per block):
`convnet/figures/convnet_aggregates.csv`. Metrics named `test/…` come from the records above;
`final/…` are the validation-split values from the end of each training run.

### 2.1 Readout by layer (test set, mean over 4 seeds; paper: ED Fig. 9b)

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| **LPL** | 0.305 | 0.492 | 0.573 | 0.602 | **0.616** | 0.614 | 0.601 | **0.597** |
| paper LPL [dig] | ≈ 0.30 | 0.486 | 0.572 | 0.599 | 0.614 | 0.610 | 0.599 | 0.596 |
| Pred. off | 0.299 | 0.405 | 0.407 | 0.334 | 0.322 | 0.256 | 0.228 | 0.208 |
| paper Pred. off [vis] | 0.30 | 0.41 | 0.41 | 0.34 | 0.32 | 0.26 | 0.23 | 0.21 |
| LPL shuffled | 0.296 | 0.436 | 0.477 | 0.407 | 0.424 | 0.399 | 0.362 | 0.354 |
| paper LPL shuffled [vis] | 0.30 | 0.43 | 0.48 | 0.40 | 0.43 | 0.40 | 0.37 | 0.36 |
| Decorr. off | 0.188 | 0.201 | 0.211 | 0.246 | 0.195 | 0.236 | 0.212 | 0.198 |
| Hebb. off | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| Supervised (layer-local) | 0.343 | 0.575 | 0.746 | 0.798 | 0.807 | 0.808 | 0.818 | 0.820 |
| Random init (not in paper) | 0.264 | 0.270 | 0.267 | 0.261 | 0.256 | 0.215 | 0.122 | 0.100 |

Chance 0.100. Paper values: notes §3.5 ([dig] digitized, [vis] read by eye, ±0.01–0.02).

### 2.2 Last block next to Table 1 (test, %)

| Condition | Ours, mean ± s.e.m. (n = 4) | s.d. | min–max | Paper, mean ± s.e.m. (n = 4) |
|---|---|---|---|---|
| LPL | **59.7 ± 0.6** | 1.1 | 58.1–60.7 | 59.4 ± 0.4 |
| Supervised, layer-local | **82.0 ± 0.2** | 0.5 | 81.6–82.6 | 81.7 ± 0.2 |
| Pixels | **35.9 ± 0.05** | 0.1 | 35.8–36.0 | 35.9 |
| LPL shuffled | 35.4 ± 0.4 | 0.8 | 34.2–36.0 | ≈ 36 [vis] |
| Pred. off | 20.8 ± 0.2 | 0.4 | 20.4–21.2 | ≈ 21 [vis] |
| Decorr. off | 19.8 ± 0.4 | 0.9 | 18.6–20.6 | ≈ 21 [vis] |
| Hebb. off | 10.0 ± 0.0 | 0.0 | 10.0 | ≈ 10 [vis] |

LPL is 0.3 points above the paper (59.7 vs 59.4), inside one s.e.m. of either study (0.6 and
0.4). Supervised is 0.31 points above it (82.01 vs 81.7), against s.e.m.s of 0.24 (ours) and
0.2 (paper), so the gap is slightly more than one s.e.m. of either study; with n = 4 per study
this is not a claimed difference. Per seed, LPL scores 60.7, 59.9, 59.9 and 58.1 (seed 3). Seed 3 is
also the lowest seed for LPL shuffled but the highest for supervised and Decorr. off, so with
one seed on the A100 we do not attribute anything to the hardware.

### 2.3 Collapse diagnostics (test set, as `eval.py`; mean over 4 seeds)

| Condition | Block-8 participation ratio, mean ± s.e.m. (min–max) | Block-8 mean activity | Block-8 dead units |
|---|---|---|---|
| LPL | 34.2 ± 0.4 (33.2–35.2) | 2.99 | 0.8 % |
| Pred. off | 23.4 ± 0.6 (22.0–24.3) | 0.30 | 0 % |
| Decorr. off | 1.01 ± 0.00 | 2.39 | 7 % |
| Hebb. off | undefined (zero variance in every batch) | 0.0037 | 50 % |
| LPL shuffled | 116.3 ± 0.4 | 1.68 | 5 % |
| Random init | 8.2 ± 0.8 | 0.0049 | 39 % |
| paper (ED 9c–d) | LPL ≈ 14.5, Pred. off ≈ 27, Decorr. off ≈ 1 [vis] | LPL 2.943 [dig] | – |

LPL's mean activity by block (0.672, 1.520, 1.095, 0.809, 1.029, 1.276, 2.251, 2.986) matches the
paper's digitized ED 9d values (0.652, 1.524, 1.103, 0.828, 1.043, 1.279, 2.236, 2.943) within
0.05 at every block.

At block 8 the validation-split participation ratios (`final/dim_pr`) are close to the test-set
ones: LPL 34.21 vs 34.16, Pred. off 23.67 vs 23.36 (a difference of 0.31). At other blocks the
two splits differ by more than 0.3 for 11 condition/block means, the largest being Pred. off
block 5 (30.78 test vs 33.06 validation). Both splits give the same LPL > Pred. off ordering
at block 8, so the split was not the cause of the C5 mismatch (§2.5).

### 2.4 Hypotheses (plan §2.2), n = 4

| ID | Criterion | Measured | Verdict |
|---|---|---|---|
| C1 | LPL block 8 > pixels + 5 pp and > random-init block 8 + 5 pp, every seed | LPL min 0.581 vs pixels 0.359 + 0.05 and random init 0.100 + 0.05 | **supported** |
| C1q | LPL block-8 mean within 59.4 ± 3 pp | 59.7 | **supported** |
| C2 | block 4 − block 1 ≥ 15 pp; block 8 within 5 pp of the best block | +29.7 pp; best is block 5 (0.616), block 8 is 2.0 pp below | **supported** |
| C3 | Hebb. off: mean activity < 1 % of LPL's at every block **and** block-8 accuracy ≤ 15 % | accuracy 10.0 % ✓; activity ratio 0.01–0.4 % in blocks 2–8 but **6.2 % in block 1** (0.042 vs 0.672) | **falsified as stated** |
| C4 | Decorr. off: block-8 PR ≤ 3, activity ≥ 10 % of LPL's, accuracy ≤ LPL − 15 pp | PR 1.01, activity 80 % of LPL's, accuracy 19.8 % | **supported** |
| C5 | Pred. off: block-8 accuracy ≤ LPL − 15 pp; block-8 PR > LPL's; best block ≤ 4 and block 8 ≥ 5 pp below it | accuracy 20.8 % ✓; best block 3 (0.407), block 8 20 pp below ✓; **PR 23.4 < LPL's 34.2** (every seed) ✗ | **falsified (PR part)** |
| C5b | Pred. off block 8 < pixels, every seed | max 0.212 < 0.358 | **supported** |
| C6 | LPL shuffled block 8 ≤ LPL − 10 pp | 35.4 vs 59.7 (−24.3 pp) | **supported** |
| C7 | supervised block 8 > LPL; compare to 81.7 ± 0.2 | 82.0 | **supported** |

The verdicts are the same at n = 3 (seeds 0–2, judged before seed 3 existed) and at n = 4.
With the single neuron (§1), 12 of the 14 pass/fail criteria are met (T1–T5, C1, C1q, C2,
C4, C5b, C6, C7; C3 and C5 fail), and the descriptive T4b agrees.

### 2.5 The two failures

- **C3.** The Hebb. off network is collapsed by every other reading: readout at chance in every
  block, 50–80 % dead units, block-8 activity 0.1 % of LPL's, zero variance across images from
  block 2 on. Block 1 keeps a little input-driven activity (its participation ratio is defined,
  1.17). The "every block" cutoff was our own and stricter than the data; it is reported as
  failed, not moved.
- **C5.** Our LPL representation is about twice as high-dimensional as the paper's estimate
  (34.2 vs ≈ 14.5); Pred. off is close to the paper (23.4 vs ≈ 27).
  - **Tested and ruled out (2026-12-06):** the split. On the test images, with the code's
    batch of 256, LPL is 34.2 and Pred. off 23.4, the same as on validation (34.2, 23.7).
  - **Already identical to the code:** the estimator (`(Σλ)²/Σλ²` per batch of 256, averaged).
  - **Remaining explanations, not testable from our side:** the paper's values are read by eye
    from a bar plot; and the published networks differ from ours in ways the code does not show
    (library versions, hardware, the cv2 blur).
  - The point ED 9c makes still holds: Pred. off is far from dimensional collapse (23 vs 1.0
    for Decorr. off) while its augmentation invariance is near zero (0.02 vs LPL's 0.59), so it
    fails for lack of invariance, not collapse. What does not reproduce is the LPL–Pred. off
    ordering.

**Compared with the authors' released code and its saved output (2026-12-06, post hoc).**
Neither failure comes from a difference between our code and theirs, and neither verdict is
changed by what follows.

- **Code.** Their `eval.py` measures both quantities as ours does: features after ReLU and
  max-pooling, averaged over space, test images in batches of 256, participation ratio centred
  per batch and averaged. Their ablations only set one coefficient to zero (`--pull_coeff 0.`,
  `--push_coeff 0.`, `--decorr_coeff 0.`), as ours do.
- **C3.** In the published ED Fig. 9d and in the saved output of their notebook
  `3 - Deep nets.ipynb` (mean-activity cell), the Hebb. off point at block 1 is visibly above
  zero, about 0.05 against LPL's 0.65 (read by eye). Ours is 0.042 against 0.672
  (`convnet_aggregates.csv`, `test/mean_act`, n = 4). So our block-1 value matches the paper's
  figure, and the "< 1 % at every block" cutoff asked for more than the figure shows. The
  criterion was ours and stays failed as written.
- **C5.** The saved output of the same notebook (dimensionality cell, `dataset = 'cifar10'`,
  one run, log axis) shows LPL at about 34 and Pred. off at about 23 (read by eye): the same
  values and the same ordering as ours (34.2 and 23.4, `test/dim_pr`, block 8, n = 4). The
  published ED Fig. 9c shows the other ordering (about 14.5 and 27). We reproduce what the
  released code produces; we cannot tell how the published panel was made, because the
  release is a single commit and does not say which networks the panel used.

### 2.6 Other observations (not pre-registered)

- **Augmentation invariance** (`final/invariance`, validation split): LPL's last block responds
  alike to two views of an image (0.59); Pred. off and LPL shuffled do not (0.02 and 0.03).
- **Random-init block 8 scores exactly chance on test** in all four seeds. Its block-8 activity
  is 0.005 and the probe uses raw features (as pl_bolts does), so 20 epochs of Adam do not move
  it off a single-class answer. Blocks 1–5 (0.26–0.27) are the meaningful random-feature floor.
- **LPL shuffled** has the highest dimensionality (116) and ends at pixel level: without true
  positive pairs the predictive term pulls together responses to unrelated images.
- **Training curves** (`convnet/figures/training_curves.png`, validation only): LPL's block-8
  readout is still rising slowly at epoch 800. Supervised rises fastest but does not stop at
  epoch 300: its monitoring readout goes from 80.16 % at epoch 300 to 82.51 % at epoch 800.
  Pred. off reaches 32.43 % at epoch 25 and then falls.

## 3. Swap experiment (Fig. 4b–c), CIFAR-10 network, then STL-10

Added 2026-12-06. Protocol and the cutoffs W1–W5 were written into `reproduction-plan.md`
§1.4 and §2.3 before any swap code ran; the cutoffs are the agent's and the researcher has not
reviewed them. Deviation D-W1: the network is pretrained on CIFAR-10 (32 px), not STL-10
(96 px) as in the paper (§3.1 to §3.5; §3.6 uses STL-10). Selectivity S is P − N at the last of 400 swap exposures divided by
its value at exposure 0, so every curve starts at 1.

Only §3.1 is pre-registered. §3.2 to §3.6 were all done after seeing §3.1 and are post hoc;
they do not change the verdicts of §3.1. Two protocols for stages 2–3 appear below:
`methods` (ours, written from the paper's Methods text; §3.1 to §3.4) and `notebook` (ported
from the authors' own Fig. 4 notebook; §3.5 on CIFAR-10, §3.6 on STL-10).

### 3.1 Pre-registered run: the paper's effect does not appear

Runs `swap/runs/swap-exposure-s02` and `swap-exposure-s13` (seeds 0–3, 10 dense epochs as the
paper's Methods), on the bias-free networks of `swap-pretrain-s01` and `swap-pretrain-s23`.
Aggregates: `swap/figures/swap_aggregates.csv`; verdicts: `swap/figures/swap_verdicts.csv`;
figure: `swap/figures/swap_selectivity.png`. Mean ± s.e.m. over 4 seeds.

| | Swap position | Non-swap position | Control objects |
|---|---|---|---|
| LPL | 1.10 ± 0.07 (0.91–1.23) | 1.27 ± 0.03 | 1.11 ± 0.04 |
| Pred. off (E-W1, not in the paper) | 1.36 ± 0.07 | 1.46 ± 0.03 | 1.22 ± 0.04 |
| paper (plan §2.3) | ≈ 0.3 | ≈ 1.03 | ≈ 0.93 |

| # | Prediction and cutoff | Observed, per seed (`swap_verdicts.csv`) | Verdict |
|---|---|---|---|
| W1 | S(swap position) ≤ 0.8 in every seed | 1.231, 1.089, 1.178, 0.910 | **falsified** |
| W2 | S(non-swap position) ≥ 0.9 in every seed | 1.319, 1.166, 1.287, 1.304 | **supported, trivially** |
| W3 | S(control) ≥ 0.9 in every seed | 1.186, 1.040, 1.165, 1.051 | **supported, trivially** |
| W4 | at the swap position P falls and N rises, every seed | P rose and N fell in seeds 0–2; the reverse only in seed 3 | **falsified** |
| W5 | descriptive: cosine of the dense outputs at X1 / X2 against the centre | 0.11 ± 0.03 / 0.30 ± 0.04 | reported |

W2 and W3 pass only because selectivity rose everywhere; they do not show that the swap
position was treated differently. The dense outputs were barely position-invariant (W5), and
the stage-2 loss was still falling at epoch 10 in every seed (the runs' `metrics.jsonl`).

### 3.2 Positive control (post hoc, seed 0 only)

`swap/controls/positive-control-seed0/controls.json` (`run.sh control`; conv blocks frozen, so
it runs on a CPU). The dense layer is made position-invariant by construction (its 13 row
blocks tied): cosine 0.93 / 0.97.

| Dense layer | Rule | Swap | Non-swap | Control |
|---|---|---|---|---|
| tied (invariant) | LPL | 1.98 | 1.87 | 1.78 |
| tied (invariant) | Pred. off | 2.27 | 1.94 | 1.86 |
| trained, from the pre-registered run (cosine 0.16 / 0.40) | LPL | 1.18 | 1.26 | 1.15 |

- The predictive term lowers selectivity most at the swap position (−0.29, against −0.07 and
  −0.08 elsewhere), so the pipeline carries the mechanism.
- No absolute drop appears even with an invariant dense layer: every response difference
  grows.
- The trained dense layer repeats the pre-registered run's seed 0 (1.18 / 1.26 / 1.15 here,
  1.23 / 1.32 / 1.19 there with the conv blocks learning), so freezing the conv blocks is not
  what decides the outcome. One seed; no spread to report.

### 3.3 Diagnostic 1 (post hoc): 100 dense epochs instead of 10

**Post hoc.** Written after seeing §3.1; identical to the pre-registered config except the
dense stage trains 100 epochs (`swap/diagnose-dense100.yaml`). **W1–W4 stay judged on the
pre-registered run**; the cutoffs are quoted here only for comparison. Runs
`swap/runs/swap-dense100-s01` and `swap-dense100-s23`, seeds 0–3. Aggregates and figure:
`swap/figures/diagnose-dense100/`. Mean ± s.e.m. over 4 seeds.

| | Swap position | Non-swap position | Control objects |
|---|---|---|---|
| LPL | 0.90 ± 0.04 (0.83–0.98) | 1.10 ± 0.03 | 1.03 ± 0.02 |
| Pred. off | 1.15 ± 0.02 | 1.20 ± 0.03 | 1.11 ± 0.02 |

- Position invariance (W5): cosine 0.68 ± 0.03 / 0.72 ± 0.02, against 0.11 / 0.30 after 10
  epochs.
- At the swap position P fell and N rose in all four seeds
  (`diagnose-dense100/swap_verdicts.csv`: dP −0.007, −0.054, −0.001, −0.052; dN +0.013,
  +0.047, +0.009, +0.049), the direction of Fig. 4c.
- With LPL the swap curve ends below the non-swap curve in every seed (0.964 / 1.120,
  0.829 / 1.009, 0.981 / 1.139, 0.831 / 1.127). With the predictive term off the two are close
  (1.15 against 1.20).
- The drop is much smaller than the paper's: no seed reaches the 0.8 cutoff of W1 (per seed
  0.964, 0.829, 0.981, 0.831), and the paper shows ≈ 0.3.

Reading: the dense layer was undertrained after 10 epochs on our 32-px network, and with it
trained longer the qualitative pattern of Fig. 4 appears, at a fraction of the paper's size.
This is a diagnosis made after the fact, not a reproduction of Fig. 4.

### 3.4 Diagnostic 2 (post hoc): 400 dense epochs

**Post hoc.** The pre-registered config with the dense stage trained 400 epochs
(`swap/diagnose-dense400.yaml`), protocol `methods`. Runs `swap/runs/swap-dense400-s01` and
`swap-dense400-s23`, seeds 0–3. Aggregates, verdicts and figure:
`swap/figures/diagnose-dense400/`. Mean ± s.e.m. over 4 seeds. The cutoffs are again quoted
for comparison only.

| | Swap position | Non-swap position | Control objects |
|---|---|---|---|
| LPL | 0.83 ± 0.05 (0.69–0.93) | 1.01 ± 0.04 | 1.01 ± 0.02 |
| Pred. off | 1.08 ± 0.04 | 1.08 ± 0.04 | 1.07 ± 0.02 |

- Per seed at the swap position: 0.925, 0.685, 0.880, 0.827. One seed is under the 0.8 cutoff
  of W1 and three are not, so **W1 is still not met**. The cutoffs of W2, W3 and W4 are met
  (non-swap 1.079, 0.912, 1.070, 0.989; control 1.017, 0.956, 1.042, 1.024).
- P fell and N rose at the swap position in all four seeds
  (`diagnose-dense400/swap_verdicts.csv`: dP −0.027, −0.136, −0.042, −0.063; dN +0.032,
  +0.141, +0.050, +0.063).
- With LPL the swap curve ends below the non-swap curve in every seed; with the predictive
  term off the two are equal (1.08 and 1.08).
- Position invariance (W5): cosine 0.84 ± 0.005 / 0.88 ± 0.01.

Across the three `methods` runs, which differ only in the dense epochs:

| Dense epochs | Cosine X1 / X2 | LPL, swap position | Seeds ≤ 0.8 | Status |
|---|---|---|---|---|
| 10 | 0.11 / 0.30 | 1.10 ± 0.07 | 0 of 4 | pre-registered (§3.1) |
| 100 | 0.68 / 0.72 | 0.90 ± 0.04 | 0 of 4 | post hoc (§3.3) |
| 400 | 0.84 / 0.88 | 0.83 ± 0.05 | 1 of 4 | post hoc (§3.4) |

The mean falls with dense-layer training, but the step from 100 to 400 epochs (0.90 to 0.83)
is inside the seed spread of either run (s.d. 0.08 and 0.10), so only the direction over the
three runs is claimed, not that 400 is better than 100. Forty times the Methods' dense
training does not reach the W1 cutoff with this protocol.

![Diagnostic 2](swap/figures/diagnose-dense400/swap_selectivity.png)

### 3.5 The authors' notebook protocol on CIFAR-10 (post hoc; plan §4.6, run 1)

**Post hoc.** After the diagnostics pointed at the dense stage, the authors' repository was
found to hold the notebook that produced Fig. 4
(`notebooks/4 - Comparison to experimental data.ipynb`, official commit `0210f55`). Its
stages 2–3 differ from ours, which were written from the Methods text. Plan §4.6 was written
before any run of the notebook protocol: same criteria W1–W4, same cutoffs, and the reading
rule "if the CIFAR-10 notebook run meets W1–W4, the earlier miss is attributed to this
project's reading of the Methods, not to the dataset".

| Stage | `methods` (ours, §3.1) | `notebook` (authors') |
|---|---|---|
| Dense layer | no bias | with bias |
| Dense optimiser | SGD 0.02, 1 024 pairs per step, 400 steps in 10 epochs | Adam 1e-3, 128 per step, 3 130 steps in 10 epochs |
| Dense inputs | the same image at a peripheral position, then at the centre | two different augmented views, each at X1, Xc or X2 drawn independently |
| Exposure images | 16 swap and 16 control pairs | one fixed batch of 48 images: 16 swap pairs (8 swap at X1, 8 at X2) and 8 control pairs |
| P and N | fixed at the measured position | fixed from the centre response, at all positions |

(Step counts: the last dense row of each run's `metrics.jsonl`. The rest: `swap/config.yaml`,
`swap/config-notebook.yaml` and `swap/stl10-setup.md`.)

Run `swap/runs/swap-notebook-s0123` (`config-notebook.yaml`, seeds 0–3, exit 0), on the same
four stage-1 networks as §3.1 (`swap-pretrain-s01`, `-s23`). Aggregates, verdicts and figure:
`swap/figures/notebook-protocol/`. S at exposure 400, relative to exposure 0.

| Seed | LPL, swap position | LPL, non-swap | LPL, control | dP / dN at the swap position | Pred. off, swap position |
|---|---|---|---|---|---|
| 0 | 0.660 | 1.084 | 1.030 | −0.130 / +0.132 | 0.952 |
| 1 | 0.682 | 1.051 | 1.025 | −0.112 / +0.135 | 0.972 |
| 2 | 0.700 | 1.045 | 1.070 | −0.123 / +0.123 | 0.986 |
| 3 | 0.647 | 0.987 | 1.045 | −0.137 / +0.131 | 0.938 |
| **mean** | **0.672** | **1.042** | **1.043** | | **0.962** |
| s.d. | 0.024 | 0.040 | 0.020 | | 0.021 |
| s.e.m. | 0.012 | 0.020 | 0.010 | | 0.011 |
| paper (plan §2.3) | ≈ 0.3 | ≈ 1.03 | ≈ 0.93 | P falls, N rises | not in the paper |

| # | Cutoff (plan §2.3, unchanged) | Observed (`notebook-protocol/swap_verdicts.csv`) | Outcome (post hoc) |
|---|---|---|---|
| W1 | S(swap position) ≤ 0.8 in every seed | max 0.700 | **met** |
| W2 | S(non-swap position) ≥ 0.9 in every seed | min 0.987 | **met** |
| W3 | S(control) ≥ 0.9 in every seed | min 1.025 | **met** |
| W4 | P falls and N rises at the swap position, every seed | 4 of 4 seeds | **met** |
| W5 | descriptive: cosine at X1 / X2 against the centre | 0.80 ± 0.005 / 0.81 ± 0.01 | reported |

- **Pred. off** (E-W1, not in the paper or the notebook): with the predictive term off the
  swap position ends at 0.96 ± 0.01, next to 0.97 ± 0.02 at the non-swap position and
  1.06 ± 0.01 for the controls, so the swap position is not treated differently. The LPL
  curve ends 0.29 below Pred. off at the swap position in every seed (0.286–0.292). The drop
  needs the predictive term.
- **Seed spread.** The four seeds lie within 0.65–0.70 at the swap position (s.d. 0.024); the
  distance to the 0.8 cutoff is more than four s.d.
- **Other P/N convention.** The same responses read with the `methods` convention (P fixed at
  the measured position; keys `measured/swap/p|n` of the run's `metrics.jsonl`, exposure 400
  over exposure 0) give 0.720, 0.764, 0.765, 0.732 at the swap position (mean 0.745), also
  under 0.8 in every seed, with P falling and N rising in every seed. These four values were
  computed from the metrics file for this document and are not in a figures CSV.
- **Size.** 0.67 is still a smaller drop than the paper's ≈ 0.3. The paper's network is
  trained on STL-10 at 96 px; §3.6 runs that setup, where the drop is larger (0.55) and still
  short of the paper's.

![Notebook protocol](swap/figures/notebook-protocol/swap_selectivity.png)

**Remaining differences from the notebook** (`swap/stl10-setup.md`):
1. Images: positions 192–239 of our validation split, where the notebook takes those
   positions of its test loader. The test split is not touched. The same 48 images for every
   seed.
2. Four networks (seeds 0–3) instead of one, and CIFAR-10 at 32 px with our CIFAR-10 stage 1
   (cosine to 1e-6, 40 000 images) instead of STL-10 at 96 px.
3. Random streams: stage-2 positions are drawn per batch from a generator seeded with the run
   seed; the notebook draws per image from the global stream after `seed_everything(1)`.
4. One forward pass of the 96 swap canvases instead of twelve of 8, and the control pairs
   measured without a graph (the same numbers up to rounding).
5. One extra row at exposure 400, measured after the last step; the notebook's last point is
   399. Verdicts read the last row.
6. Stage 3 is repeated with the predictive term off, which the notebook does not have.
7. W1–W4 use selectivity relative to exposure 0; the notebook plots the raw value.
8. The positive control (§3.2) exists for the `methods` protocol only.
9. Stage 1 as in §2 and §6: torchvision blur instead of cv2.

### 3.6 The authors' notebook protocol on STL-10 (post hoc; plan §4.6, run 2)

**Post hoc.** The paper's own setup for Fig. 4: networks pretrained on STL-10 at 96 px with
the authors' command line (`lpl_main.py --dataset stl10 --no_biases`), then the notebook
protocol of §3.5, unchanged. Plan §4.6 listed this run, with the same criteria and cutoffs,
before any run of the notebook protocol. It was launched on 2026-12-06 after the CIFAR-10
result of §3.5 was known (decision log, 21:22), so it is not a pre-registered confirmation,
and the attribution made in §3.5 does not rest on it.

**Runs** (all exit 0, all on the HPC's A100 MIG 4g.40gb slice, each run's `env.json`):
- Stage 1: `swap/runs/swap-stl10-pretrain-s0` to `-s3` (`pretrain-stl10.yaml`), one network
  per seed, 800 epochs of 93 steps at 1 024 pairs on the 95 000 unlabelled pretraining images.
  It took 16.1, 17.1 and 16.3 h for seeds 1, 2 and 3 (the `done in` line of each `log.txt`);
  GPU peak 17.38 GiB (`gpu_peak_mib` 17 794.76 MiB / 1 024).
- **Seed 0 ran in two jobs.** The first stopped after epoch 749 when the HPC account reached
  its disk quota (decision log, 2026-12-07 14:05). The second resumed from the training state
  saved after epoch 749 (row `resumed_from_epoch: 749` in its `metrics.jsonl`, which holds
  800 epoch rows, none twice). Its `log.txt` is the second job's only (1.0 h for epochs
  750–800); its recorded `epoch_seconds` add up to 16.9 h.
- Stages 2–3: `swap-stl10-exposure-s01` (seeds 0, 1) and `swap-stl10-exposure-s23` (seeds 2,
  3), `config-stl10.yaml`. Stage 2 took 7 430 Adam steps (10 epochs of 743 steps at 128
  images; the last dense row of each run's `metrics.jsonl`); a job of two seeds took about
  70 minutes (first and last time stamps of its `log.txt`).
- Aggregates, verdicts and figure: `swap/figures/stl10-notebook-protocol/`.

S at exposure 400, relative to exposure 0.

| Seed | LPL, swap position | LPL, non-swap | LPL, control | dP / dN at the swap position | Pred. off, swap position |
|---|---|---|---|---|---|
| 0 | 0.606 | 1.091 | 1.026 | −0.194 / +0.142 | 0.966 |
| 1 | 0.525 | 0.982 | 1.033 | −0.237 / +0.216 | 0.912 |
| 2 | 0.498 | 0.973 | 1.045 | −0.214 / +0.270 | 0.876 |
| 3 | 0.569 | 1.039 | 1.046 | −0.160 / +0.198 | 0.955 |
| **mean** | **0.550** | **1.021** | **1.038** | | **0.928** |
| s.d. | 0.048 | 0.055 | 0.009 | | 0.041 |
| s.e.m. | 0.024 | 0.027 | 0.005 | | 0.021 |
| paper (plan §2.3) | ≈ 0.3 | ≈ 1.03 | ≈ 0.93 | P falls, N rises | not in the paper |

| # | Cutoff (plan §2.3, unchanged) | Observed (`stl10-notebook-protocol/swap_verdicts.csv`) | Outcome (post hoc) |
|---|---|---|---|
| W1 | S(swap position) ≤ 0.8 in every seed | max 0.606 | **met** |
| W2 | S(non-swap position) ≥ 0.9 in every seed | min 0.973 | **met** |
| W3 | S(control) ≥ 0.9 in every seed | min 1.026 | **met** |
| W4 | P falls and N rises at the swap position, every seed | 4 of 4 seeds | **met** |
| W5 | descriptive: cosine at X1 / X2 against the centre | 0.903 ± 0.003 / 0.903 ± 0.002 | reported |

- **Pred. off** (E-W1, not in the paper or the notebook): with the predictive term off the
  swap position ends at 0.93 ± 0.02 and the non-swap position at 0.92 ± 0.02 (s.e.m.; controls
  1.06 ± 0.004). Selectivity falls a little at both positions, by the same amount, so the swap
  position is not treated differently. The LPL curve ends 0.36–0.39 below Pred. off at the
  swap position in every seed. The position-specific drop needs the predictive term.
- **Seed spread.** The four seeds lie within 0.50–0.61 at the swap position (s.d. 0.048); the
  highest seed is 0.19 under the 0.8 cutoff.
- **Other P/N convention.** Read with the `methods` convention (P fixed at the measured
  position; keys `measured/swap/p|n`, exposure 400 over exposure 0) the swap position gives
  0.621, 0.570, 0.537, 0.601 (mean 0.582), under 0.8 in every seed, with P falling and N
  rising in every seed. These four values were computed from the metrics files for this
  document and are not in a figures CSV.
- **Against CIFAR-10 under the same protocol (§3.5).** The drop is larger on STL-10: 0.550
  (s.d. 0.048) against 0.672 (s.d. 0.024), and every STL-10 seed (highest 0.606) ends below
  every CIFAR-10 seed (lowest 0.647). The dense layer is also more position-invariant (cosine
  0.90 against 0.80). The two runs differ in dataset, image size, the pretrained networks and
  the number of dense steps (7 430 against 3 130) at once, so which of these makes the
  difference is not known.
- **Size.** 0.55 is still a smaller drop than the paper's ≈ 0.3 (read by eye from Fig. 4b);
  the lowest seed ends at 0.498. The paper's effect size is not reproduced.

![STL-10, notebook protocol](swap/figures/stl10-notebook-protocol/swap_selectivity.png)

**Stage-1 readout: a monitoring value, not Table 1's measurement.** Each pretraining run ends
with a linear probe per block (`final/probe_acc_l1` to `l8` in its `metrics.jsonl`), fitted on
the 4 500 labelled training images that pl_bolts keeps and scored on the **500 validation
images** it sets aside.

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| mean over 4 seeds | 0.270 | 0.479 | 0.545 | 0.544 | 0.561 | 0.579 | 0.588 | 0.576 |
| min–max | 0.266–0.272 | 0.464–0.492 | 0.542–0.550 | 0.528–0.568 | 0.554–0.574 | 0.566–0.600 | 0.564–0.604 | 0.560–0.590 |

Block 8 per seed: 0.586, 0.590, 0.560, 0.566 (mean 57.6 %, s.d. 1.5 points). The paper's
Table 1 gives 63.2 ± 0.3 % for layer-local LPL on STL-10 (s.e.m., n = 4). **The two are not
the same measurement**: ours is scored on 500 validation images (one image is 0.2 points) of
the bias-free networks trained for the swap experiment, the paper's on the test split with its
own evaluation protocol. That protocol was not run here and the STL-10 test split was never
loaded, so neither agreement nor a difference with Table 1 is claimed.

**Deviations that apply to this run** (`swap/stl10-setup.md`, decision log):
1. Four networks, seeds 0–3; the authors' command trains one, with seed 1.
2. torchvision's Gaussian blur instead of cv2's (same kernel and sigma law; D-E3).
3. Resumable training: the loader's generator is reseeded every epoch from (seed, epoch).
   Same distribution, a different random stream from the authors'.
4. Seed 0 was trained in two jobs (above). The resumed job restores the weights, Adam's
   state, the counters and the generator states; on a GPU a resumed run still differs from an
   uninterrupted one by cuDNN's run-to-run nondeterminism (bit-identical on a CPU,
   `tests/test_lpl_resume.py`).
5. The cosine schedule ends at 1e-6, the default of the authors' command; the Methods' "4e-9
   after 800 epochs" would be a cosine to 0. Supplementary Table 3 was not available.
6. Monitoring only: the probe is scored on pl_bolts' 500 held-out labelled images, never on
   the test split; the authors' validation loss is not logged.
7. Images of the exposures: positions 192–239 of our validation split, where the notebook
   takes those positions of its test loader. The same 48 images for every seed.
8. Stage-2 positions are drawn per batch from a generator seeded with the run seed; the
   notebook draws per image from the global stream after `seed_everything(1)`.
9. One forward pass of the 96 swap canvases instead of twelve of 8 (the same numbers up to
   rounding); one extra row at exposure 400, which the verdicts read.
10. Stage 3 is repeated with the predictive term off, which the notebook does not have;
    W1–W4 use selectivity relative to exposure 0, where the notebook plots the raw value.
11. No positive control and no `methods`-protocol run exist on STL-10
    (`config-stl10-methods.yaml` was not run).

### 3.7 What the swap results say

Mean ± s.e.m. over 4 seeds at exposure 400; the cosine is W5 (X1 / X2 against the centre).

| Run | Status | LPL, swap position | Non-swap | Control | Pred. off, swap position | Cosine | W1–W4 |
|---|---|---|---|---|---|---|---|
| CIFAR-10, `methods` protocol (§3.1) | **pre-registered** | 1.10 ± 0.07 | 1.27 ± 0.03 | 1.11 ± 0.04 | 1.36 ± 0.07 | 0.11 / 0.30 | **W1, W4 falsified**; W2, W3 trivially |
| CIFAR-10, `notebook` protocol (§3.5) | post hoc | 0.67 ± 0.01 | 1.04 ± 0.02 | 1.04 ± 0.01 | 0.96 ± 0.01 | 0.80 / 0.81 | all met, 4 of 4 seeds |
| STL-10, `notebook` protocol (§3.6) | post hoc | 0.55 ± 0.02 | 1.02 ± 0.03 | 1.04 ± 0.005 | 0.93 ± 0.02 | 0.90 / 0.90 | all met, 4 of 4 seeds |
| paper (Fig. 4b, read by eye; plan §2.3) | | ≈ 0.3 | ≈ 1.03 | ≈ 0.93 | not in the paper | not given | |

- **Pre-registered (`methods` protocol, §3.1): W1 and W4 falsified.** This is the only
  pre-registered swap result and it stays as recorded.
- **Post hoc:** the miss is attributed to this project's reading of the Methods for stages
  2–3, not to the paper's claim and not to CIFAR-10. The evidence is §3.5 (same networks, same
  data, same cutoffs, only the protocol changed, 4 of 4 seeds) and the trend in §3.4. The
  attribution rule was written before the notebook run (plan §4.6), but the run itself, the
  port and the choice to look for the notebook all came after seeing §3.1.
- **Post hoc, STL-10 (§3.6):** on the paper's own dataset the notebook protocol also meets
  W1–W4 in 4 of 4 seeds, with a larger drop than on CIFAR-10 (every STL-10 seed below every
  CIFAR-10 seed).
- **Not shown:** the paper's effect size (≈ 0.3 against our 0.55 on STL-10 and 0.67 on
  CIFAR-10). The `methods` protocol was not run on STL-10, so the pre-registered protocol's
  outcome on the paper's dataset is not known.
- Which of the protocol differences in the table of §3.5 carries the effect was not isolated;
  they were changed together.

## 4. Spiking network (Fig. 5c–h)

**Setup** (`reproduction-plan.md` §1.5, criteria §2.4, deviations D-K1 to D-K7 in §4.5). The
authors' `sim_lpl_spiking.cpp` and `LPLConnection` (official commit `0210f55`), unchanged,
built against Auryn `36b3c197`: 100 excitatory and 25 inhibitory LIF neurons, 500 Poisson
inputs in five groups (P0 constant, slow signals P1 and P2, and their time-shuffled controls),
100 000 s of simulated time, analysed on the last 100 s. Five conditions (LPL, Pred. off,
Hebb. off, Inhib. off, Inhib. fixed) × four seeds (123, the paper's only seed, and 124–126;
D-K2) = 20 runs, `spiking/runs/<condition>-s<seed>/`, all exit 0. Deviations, in short:
- D-K1: the code's rule is followed where it differs from Methods eq. (18).
- D-K3, D-K6, D-K7: toolchain. Boost 1.74, a two-line MPI fix in Auryn's `SyncBuffer.cpp`
  (error paths only), Intel MPI instead of OpenMPI 5, one process per run.
- D-K4: figures are redrawn with this project's code, not the authors' notebook.
- D-K5: the excitatory → inhibitory connectivity is drawn once with NumPy seed 0 (the authors'
  script has no seed) and shared by all 20 runs, as are the input signals. The seeds vary the
  simulator's randomness only.

**The cutoffs K1–K7 were written by the agent on 2026-12-06, before Auryn was built and before
any simulation, as a reading of the paper's qualitative claims (it gives no numbers for these
panels). The researcher has not reviewed them.**

Verdicts (`spiking/figures/spiking_verdicts.csv`; lists are seeds 123, 124, 125, 126):

| ID | Criterion (plan §2.4), every seed | Measured | Verdict |
|---|---|---|---|
| K1 | LPL selectivity ≥ 0.2 for P1 and for P2 | P1 0.301, 0.272, 0.382, 0.680; P2 0.982, 0.994, 0.974, 0.987 | **supported** |
| K2 | Pred. off, Hebb. off, Inhib. fixed: P1 and P2 selectivity each ≤ half of LPL's | all six medians between −0.270 and +0.053 | **supported** |
| K3 | Hebb. off < 1 Hz; LPL, Pred. off, Inhib. fixed within 1–50 Hz | Hebb. off 0.006–0.008 Hz; LPL 5.30–5.85; Pred. off 9.14–9.68; Inhib. fixed 8.99–10.33 Hz | **supported** |
| K4 | Inhib. off rate ≥ 3 × LPL's | 35.10, 31.74, 33.69, 36.11 Hz against LPL 5.77, 5.52, 5.30, 5.85 | **supported** |
| K5 | PR(Inhib. off) ≤ 0.5 × PR(LPL) and PR(Inhib. fixed) ≥ 0.5 × PR(LPL) | LPL 29.3, 29.5, 36.3, 33.8; Inhib. off 7.8, 6.5, 7.5, 8.2; Inhib. fixed 40.1, 35.6, 32.9, 36.4 | **supported** |
| K6 | LPL R²(P1), R²(P2) each ≥ 0.3 and ≥ its control's + 0.2 | P1 0.793–0.808 (controls −0.0005–0.068); P2 0.799–0.844 (controls 0.025–0.048) | **supported** |
| K7 | fraction with \|relative selectivity\| > 0.5: LPL > Inhib. off | LPL 0.75, 0.79, 0.88, 0.83; Inhib. off 0.59, 0.66, 0.68, 0.61 | **supported** |

**Margins.** I worked these out by hand from `spiking_per_seed.csv` for this document; they
are not in a figures CSV.
- K1 is the closest to its cutoff: P1 selectivity in seed 124 is 0.272, against 0.2.
- K7's smallest margin is 0.13 (seed 124, 0.79 against 0.66).
- Every other criterion has a wide margin:
  - K4: Inhib. off fires 5.7–6.4 times LPL's rate, against a cutoff of 3.
  - K5: Inhib. off's PR is 0.21–0.27 of LPL's, against ≤ 0.5.
  - K6: each signal's R² is at least 0.73 above its control's, against a margin of 0.2.

**Aggregates** (`spiking/figures/spiking_aggregates.csv`, mean ± s.d. over 4 seeds; rate in
Hz; selectivity is the median over the 100 excitatory neurons):

| Condition | Sel. P1 | Sel. P2 | Exc. rate | Inh. rate | PR | R² P1 / P2 | Selective fraction |
|---|---|---|---|---|---|---|---|
| LPL | 0.41 ± 0.19 | 0.98 ± 0.01 | 5.61 ± 0.25 | 18.40 ± 1.54 | 32.2 ± 3.4 | 0.80 / 0.83 | 0.81 ± 0.06 |
| Pred. off | −0.01 ± 0.02 | −0.01 ± 0.05 | 9.44 ± 0.25 | 39.87 ± 1.78 | 84.0 ± 3.0 | 0.35 / 0.46 | 0.02 ± 0.01 |
| Hebb. off | −0.17 ± 0.01 | −0.24 ± 0.02 | 0.008 ± 0.001 | 0.00 | 25.6 ± 4.1 | −0.03 / −0.01 | 0.003 ± 0.005 |
| Inhib. off | 0.59 ± 0.12 | 0.90 ± 0.06 | 34.16 ± 1.89 | – (no inh. neurons) | 7.5 ± 0.7 | 0.70 / 0.80 | 0.64 ± 0.04 |
| Inhib. fixed | −0.03 ± 0.03 | −0.01 ± 0.05 | 9.41 ± 0.62 | 37.97 ± 1.76 | 36.2 ± 3.0 | 0.46 / 0.54 | 0.185 ± 0.045 |

**Not pre-registered, descriptive:**
- **Inhib. off keeps selectivity.** Without inhibition, the weights still prefer the signals
  (P1 0.59, P2 0.90). What it loses is dimensionality (PR 7.5) and the split of neurons between
  P1 and P2 (K5, K7, and the right panel of the figure). K2 does not cover this condition.
- **Pred. off has the highest dimensionality** (84.0 against LPL's 32.2), but selectivity
  near zero. Its readout of the signals (R² 0.35 / 0.46 for P1 / P2) is on average only
  0.17 / 0.30 above that of their controls, which are themselves 0.18 / 0.16. Like the conv net (§2.5), high
  dimensionality without the predictive term carries little signal.
- **Hebb. off** is silent: 0.008 Hz excitatory, 0 Hz inhibitory. Its PR of 25.6 is computed
  on a few spikes in 100 s and should not be read as a dimensionality.
- **Inhibitory rates** (plan §2.4, descriptive):
  - LPL 18.4 Hz (16.8–20.5);
  - Pred. off 39.9 Hz and Inhib. fixed 38.0 Hz, about twice LPL's;
  - Hebb. off 0 in every seed.
- **Seed 123 (the paper's seed) against seeds 124–126** (`spiking_per_seed.csv`, LPL). Seed
  123 lies inside the range of the other three on selectivity and firing rates. It is the
  lowest of the four on PR, R² P1 and selective fraction, narrowly for the first two:
  - selectivity P1 0.301 (others 0.272–0.680);
  - selectivity P2 0.982 (others 0.974–0.994);
  - excitatory rate 5.77 Hz (others 5.30–5.85);
  - inhibitory rate 18.02 Hz (others 16.84–20.52);
  - PR 29.3 (others 29.5–36.3);
  - R² P1 0.793 (others 0.798–0.808);
  - selective fraction 0.75 (others 0.79–0.88), the lowest of the four.

  P1 selectivity varies most between seeds (0.27–0.68, s.d. 0.19). Seed 126 is the high one,
  so a single-seed P1 value, like the paper's, is uncertain at about this size.

![Spiking network summary](spiking/figures/spiking_summary.png)

## 5. STDP induction protocols (Fig. 6, ED Fig. 7)

**Setup** (`reproduction-plan.md` §1.7, criteria §2.6, deviations D-P1 to D-P5 in §4.7). The
authors' `sim_lpl_stdp_protocol.cpp` and `mk_spikes.py` (official `0210f55`) run unchanged.
One voltage-clamped LIF neuron receives 100 inputs, each paired with the postsynaptic spike at
a fixed offset Δt = t_post − t_pre, 100 times at frequency ρ. The grids are `frequency`
(ρ 0.1–50 Hz, initial mean 0 / 20 / 50) and `long` (10 Hz, ±50 ms, seven initial means ×
eight initial σ²), seeds 123–125, 240 simulations in run `stdp/runs/stdp-fig6-813941/`.
Deviations:
- D-P1: the authors' sweep scripts are re-expressed in `stdp/run.sh`, with the same flags.
- D-P2: the duplicated mean-20 loop is run once.
- D-P3: seeds 124 and 125 are added to the authors' 123.
- D-P4: Δw is relative to the initial weight 0.5. The paper plots ΔW; the signs are the same.
- D-P5: the simulator ignores `--tau_sigma2`, as it does for the authors.

The cutoffs S1–S3 were written by the agent on 2026-12-08, before any run. The researcher has
not reviewed them.

Verdicts (`stdp/runs/stdp-fig6-813941/figures/stdp_verdicts.csv`):

| ID | Criterion (plan §2.6), every seed | Measured (each of 123, 124, 125) | Verdict |
|---|---|---|---|
| S1 | `long`, 10 Hz, mean 20, σ² 0.1: causal band [+5, +20] ms positive, anti-causal band [−40, −20] ms negative, peak at Δt > 0 | causal **−0.0337**, anti-causal −0.5673, peak at **+12.63 ms** | **falsified** (3 of 3 seeds) |
| S2 | `frequency`, mean 20: Δw(±10 ms) positive at every ρ ≥ 20 Hz and Δw(−10 ms) negative at every ρ ≤ 1 Hz | every frequency as predicted | **supported** (3 of 3) |
| S3 | window-mean Δw at initial mean 0 exceeds that at mean 50 by > 0.01 at every ρ | lower change for the higher mean at every ρ | **supported** (3 of 3) |

- **S1 fails on its first part only.** The window is asymmetric in the causal direction. The
  causal band is 0.53 above the anti-causal one, and the peak is at a positive Δt. But the
  causal band is still depression (−0.034), so the window never turns positive at this setting.
  At lower initial means the causal peak is positive (`ed7_sigma2_windows.png`, descriptive
  S3b). That was seen after the run, and the pre-registered verdict stays.
- **Three identical seeds.** The verdict rows are identical across seeds 123–125, and the
  curves in `stdp_curves.csv` match to the last digit (`build_deck.js` checks this at every
  build). The plan expected the seeds to differ
  only through the random initial membrane potential (D-P3). Here they do not differ at all,
  so this is **one result, not three**. Why the seed has no effect has not been found.

![Fig. 6a, STDP window](stdp/runs/stdp-fig6-813941/figures/fig6a_stdp_window.png)

![Fig. 6, initial-mean dependence](stdp/runs/stdp-fig6-813941/figures/fig6_initial_mean.png)

## 6. Deviations from the plan and the paper

All deviations are in `reproduction-plan.md` §4 and the decision log.
- **Resolved:** 800 epochs (D-C2); **4 seeds** (D-S4, seed 3 added 2026-12-06 after the 3-seed
  results; all four reported, verdicts unchanged); activity and dimensionality on the **test**
  images as the code that drew ED 9c–d (D-C9; validation values kept alongside); s.e.m. over
  n = 4 as the paper (D-C15).
- **Followed the official code where it differs from the paper's text,** because the published
  numbers come from the code: symmetric predictive loss (D-C1), decorrelation per the erratum
  (D-C3), the code's scalings, ε, LR schedule, decay sign and grayscale augmentation
  (D-C4 to D-C8).
- **Changed from the code for test hygiene, no effect on final numbers:** the online probe is
  scored on validation, not test, during training (D-C10).
- **Cannot be removed:** hardware (seeds 0–2 on H200 with TF32 convolutions, seed 3 on an A100
  MIG slice; the paper used Quadro RTX 5000 / V100 / A100), PyTorch 2.14 instead of 1.11,
  torchvision blur instead of cv2 (D-E1, D-E3, D-E5 to D-E7); test evaluation on a laptop CPU.
- **Scope:** CIFAR-10 layer-local only for the readout experiments; no STL-10 test readout
  (Table 1's STL-10 column), end-to-end or contrastive experiments (D-S1 to D-S3). Random-init baseline added (not in the paper). The swap experiment was added
  on 2026-12-06 on the CIFAR-10 network (§3; D-S6 updated, D-W1 to D-W3), with a second,
  post-hoc protocol ported from the authors' notebook (plan §4.6; §3.5), run on 2026-12-07
  also on four STL-10 networks (§3.6, with its own list of deviations). The spiking network
  (Fig. 5c–h; §4) was first left out for lack of time and was then run with the authors'
  Auryn code: 20 runs, four seeds instead of the paper's one (D-K1 to D-K7). The STDP
  protocols of Fig. 6 and ED Fig. 7 (§5) were added on 2026-12-08, with three seeds that turned
  out identical (D-P1 to D-P5). The cutoffs of both (K1–K7, S1–S3) are the agent's and were not
  reviewed by the researcher.
- **Not reported here:** the CIFAR-10 end-to-end and contrastive runs (plan §1.6, E1–E3) and
  3D Shapes (plan §1.8). Their sections will be added when they are judged.
