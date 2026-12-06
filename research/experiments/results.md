# Results: reproduction of Halvagal & Zenke (2023), LPL

Card r0017, updated 2026-12-06 for **n = 4 seeds**, as the paper. Every hypothesis below was
fixed before any run, with its cutoffs, in `reproduction-plan.md` §2 (approved by the
researcher on 2026-11-28). Each number names its file. Conv-net numbers are **mean ± s.e.m.
over 4 seeds**, as the paper's Table 1, with s.d. and min–max where it matters. A difference is
claimed only when it passes the plan's margin **and** every seed agrees.

**Summary.** 13 of the 15 pre-registered criteria hold, at n = 3 and again at n = 4. The two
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

**Test-set records**, each written once:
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

LPL and supervised are within 0.3 points of the paper, inside one s.e.m. of either study; no
difference is claimed. Per seed, LPL scores 60.7, 59.9, 59.9 and 58.1 (seed 3). Seed 3 is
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

The validation-split values (`final/…`) agree with the test-set ones to within 0.3 for every
participation ratio (e.g. LPL 34.2, Pred. off 23.7), so the split was not the cause of the C5
mismatch (§2.5).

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

### 2.6 Other observations (not pre-registered)

- **Augmentation invariance** (`final/invariance`, validation split): LPL's last block responds
  alike to two views of an image (0.59); Pred. off and LPL shuffled do not (0.02 and 0.03).
- **Random-init block 8 scores exactly chance on test** in all four seeds. Its block-8 activity
  is 0.005 and the probe uses raw features (as pl_bolts does), so 20 epochs of Adam do not move
  it off a single-class answer. Blocks 1–5 (0.26–0.27) are the meaningful random-feature floor.
- **LPL shuffled** has the highest dimensionality (116) and ends at pixel level: without true
  positive pairs the predictive term pulls together responses to unrelated images.
- **Training curves** (`convnet/figures/training_curves.png`, validation only): LPL's block-8
  readout is still rising slowly at epoch 800; supervised saturates by about epoch 300.

## 3. Deviations from the plan and the paper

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
- **Scope:** CIFAR-10 layer-local only; no STL-10, end-to-end, contrastive, swap or spiking
  experiments (D-S1 to D-S3, D-S6). Random-init baseline added (not in the paper).
