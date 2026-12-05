# Results: reproduction of Halvagal & Zenke (2023), LPL

Card r0017. Every hypothesis below was fixed before any run, with its cutoffs, in
`reproduction-plan.md` §2 (approved by the researcher on 2026-11-28). Each number names its
file. "Mean ± s.d." is over seeds; a difference is claimed only when it passes the plan's
margin **and** every seed agrees (min of the better condition > max of the worse).

**Summary.** 13 of the 15 pre-registered criteria hold. The two that fail are both in the conv
net, and both are about the size of a collapse measure, not about readout:
- **C3 (Hebb. off):** activity collapses in blocks 2–8, but block 1 keeps 6 % of LPL's
  activity, so the "< 1 % at every block" criterion fails.
- **C5 (Pred. off):** the readout predictions hold, but Pred. off's last-layer dimensionality
  is *lower* than LPL's (24 vs 34), the opposite of the paper's ordering.

Everything else, including the headline number, reproduces: layer-local LPL reaches
**60.2 ± 0.5 %** CIFAR-10 test readout at the last layer (paper 59.4 ± 0.4 %, s.e.m.), and the
per-layer curves of LPL, Pred. off and LPL shuffled lie on the paper's ED Fig. 9b values.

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

**Runs.** 18 training runs, one per (condition, seed), seeds 0–2, the paper's 800 epochs, on
Hugging Face Jobs H200 GPUs: `convnet/runs/e800-<condition>-s<seed>/` (all exit 0).
Baselines without training: `convnet/runs/baseline-random_init/`, `baseline-pixels/`.
**Test set, scored once** (probe fitted on all 10 000 validation images, scored on the
10 000 test images): `convnet/runs/test-eval/metrics.jsonl`. **Aggregates** of both (mean,
s.d., s.e.m., min, max over seeds, per block): `convnet/figures/convnet_aggregates.csv`.
Readout numbers are test (`test/probe_acc`); dimensionality, activity and dead units are on
the validation split after training (`final/…`), as the plan requires (D-C9).

### 2.1 Readout by layer (test set, mean over 3 seeds; paper: ED Fig. 9b)

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| **LPL** | 0.305 | 0.494 | 0.575 | 0.608 | **0.621** | 0.620 | 0.607 | **0.602** |
| paper LPL [dig] | ≈ 0.30 | 0.486 | 0.572 | 0.599 | 0.614 | 0.610 | 0.599 | 0.596 |
| Pred. off | 0.306 | 0.411 | 0.411 | 0.334 | 0.322 | 0.254 | 0.228 | 0.209 |
| paper Pred. off [vis] | 0.30 | 0.41 | 0.41 | 0.34 | 0.32 | 0.26 | 0.23 | 0.21 |
| LPL shuffled | 0.300 | 0.435 | 0.477 | 0.409 | 0.426 | 0.401 | 0.365 | 0.358 |
| paper LPL shuffled [vis] | 0.30 | 0.43 | 0.48 | 0.40 | 0.43 | 0.40 | 0.37 | 0.36 |
| Decorr. off | 0.186 | 0.199 | 0.209 | 0.244 | 0.192 | 0.235 | 0.212 | 0.195 |
| Hebb. off | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| Supervised (layer-local) | 0.342 | 0.573 | 0.746 | 0.797 | 0.806 | 0.805 | 0.817 | 0.818 |
| Random init (not in paper) | 0.265 | 0.271 | 0.267 | 0.262 | 0.259 | 0.216 | 0.120 | 0.100 |

Pixels: **0.359 ± 0.001** (paper Table 1: 0.359). Chance 0.100. Paper values: notes §3.5
([dig] digitized, [vis] read by eye, ±0.01–0.02).

### 2.2 Last block next to Table 1 (test, %)

| Condition | Ours: mean ± s.d. (min–max), n = 3 | Ours: s.e.m. | Paper (mean ± s.e.m., n = 4) |
|---|---|---|---|
| LPL | **60.2 ± 0.5** (59.9–60.7) | 0.3 | 59.4 ± 0.4 |
| Supervised, layer-local | **81.8 ± 0.3** (81.6–82.2) | 0.2 | 81.7 ± 0.2 |
| Pixels | **35.9 ± 0.1** | 0.1 | 35.9 |
| LPL shuffled | 35.8 ± 0.3 | 0.2 | ≈ 36 [vis] |
| Pred. off | 20.9 ± 0.4 | 0.2 | ≈ 21 [vis] |
| Decorr. off | 19.5 ± 0.8 | 0.5 | ≈ 21 [vis] |
| Hebb. off | 10.0 ± 0.0 | 0.0 | ≈ 10 [vis] |

The LPL gap to the paper (+0.8 pp) is within the seed spread of both studies and is not
claimed as a difference.

### 2.3 Collapse diagnostics (validation split, mean over 3 seeds)

| Condition | Block-8 participation ratio | Block-8 mean activity | Block-8 dead units |
|---|---|---|---|
| LPL | 34.3 (33.2–35.3) | 2.95 | 0.8 % |
| Pred. off | 23.9 (22.8–25.9) | 0.30 | 0 % |
| Decorr. off | 1.01 | 2.35 | 9 % |
| Hebb. off | undefined (zero variance in every batch) | 0.0036 | 51 % |
| LPL shuffled | 116.3 | 1.69 | 5 % |
| Random init | 8.1 | 0.0048 | 40 % |
| paper (ED 9c–d) | LPL ≈ 14.5, Pred. off ≈ 27, Decorr. off ≈ 1 [vis] | LPL 2.943 [dig] | – |

LPL's mean activity by block (0.684, 1.550, 1.111, 0.812, 1.027, 1.271, 2.249, 2.948)
matches the paper's digitized ED 9d values (0.652, 1.524, 1.103, 0.828, 1.043, 1.279, 2.236,
2.943) within 0.04 at every block.

### 2.4 Hypotheses (plan §2.2)

| ID | Criterion | Measured | Verdict |
|---|---|---|---|
| C1 | LPL block 8 > pixels + 5 pp and > random-init block 8 + 5 pp, every seed | LPL min 0.599 vs pixels 0.359 + 0.05 and random init 0.100 + 0.05 | **supported** |
| C1q | LPL block-8 mean within 59.4 ± 3 pp | 60.2 | **supported** |
| C2 | block 4 − block 1 ≥ 15 pp; block 8 within 5 pp of the best block | +30.3 pp; best is block 5 (0.621), block 8 is 1.9 pp below | **supported** |
| C3 | Hebb. off: mean activity < 1 % of LPL's at every block **and** block-8 accuracy ≤ 15 % | accuracy 10.0 % ✓; activity ratio < 1 % in blocks 2–8 (0.01–0.4 %) but **6.4 % in block 1** (0.044 vs 0.684) | **falsified as stated** |
| C4 | Decorr. off: block-8 PR ≤ 3, activity ≥ 10 % of LPL's, accuracy ≤ LPL − 15 pp | PR 1.01, activity 80 % of LPL's, accuracy 19.5 % | **supported** |
| C5 | Pred. off: block-8 accuracy ≤ LPL − 15 pp; block-8 PR > LPL's; best block ≤ 4 and block 8 ≥ 5 pp below it | accuracy 20.9 % ✓; best block 2–3 (0.411), block 8 20 pp below ✓; **PR 23.9 < LPL's 34.3** (every seed) ✗ | **falsified (PR part)** |
| C5b | Pred. off block 8 < pixels, every seed | max 0.212 < 0.359 | **supported** |
| C6 | LPL shuffled block 8 ≤ LPL − 10 pp | 35.8 vs 60.2 (−24.4 pp) | **supported** |
| C7 | supervised block 8 > LPL; compare to 81.7 ± 0.2 | 81.8 | **supported** |

**About the two failures.**
- C3: the Hebb. off network is collapsed by any reading (readout at chance in every block,
  51–79 % dead units, block-8 activity 0.1 % of LPL's, zero variance across images from
  block 2 on). Block 1 keeps a little input-driven activity (its PR is defined, 1.17), so the
  cutoff we chose for "every block" was stricter than the data. We report the criterion as
  failed rather than moving it after the fact.
- C5: our LPL representation is higher-dimensional than the paper's estimate (34 vs ≈ 14.5),
  while Pred. off is close (24 vs ≈ 27). Possible causes, none tested: the paper's PR values
  are read by eye from a bar plot; the code computes PR on the test set and we use the
  validation split (D-C9); and the published figure may use a different batch size than the
  code's 256. The qualitative message of ED 9c (Decorr. off collapses to one dimension, LPL
  and Pred. off do not) holds.

### 2.5 Other observations (not pre-registered)

- **Augmentation invariance** (`final/invariance`, card r0009): LPL's last block responds
  alike to two views of an image (0.59), Pred. off and LPL shuffled do not (0.02 and 0.03).
  This is the mechanism the paper proposes: the predictive term buys invariance.
- **Random-init block 8 scores exactly chance on test (0.100)** while its validation probe
  scored 0.11–0.14. Its block-8 activity is 0.005 and the probe uses raw features (as
  pl_bolts does), so 20 epochs of Adam do not move it off a single-class answer. The floor
  is therefore probe-limited in the deepest blocks; blocks 1–5 (0.26–0.27) are the
  meaningful random-feature floor. C1 holds by a wide margin either way.
- **LPL shuffled** has the highest dimensionality (116) and is below LPL: without true
  positive pairs the predictive term only pulls responses to unrelated images together,
  which does not teach object identity.
- **Training curves** (`convnet/figures/training_curves.png`, validation monitoring only):
  LPL's block-8 readout is still rising slowly at epoch 800 (0.61 at the end), supervised
  saturates by about epoch 300.

## 3. Deviations from the plan and the paper

All deviations are in `reproduction-plan.md` §4 and the decision log. Those that changed
during the runs:
- **D-C2 resolved:** 800 epochs as in the paper (not a reduced E).
- **D-S5 / D-E7:** H200 GPUs on Hugging Face Jobs instead of the HPC slices; TF32 convolutions
  (cuDNN default).
- **D-E6:** 22 data-loader workers instead of 6.
- **Test evaluation on a different machine:** the laptop CPU (Windows, torch 2.15.0+cpu),
  from the downloaded checkpoints, with denormal flushing (decision log 2026-12-05).
- Unchanged and still relevant: 3 seeds instead of 4 (D-S4); symmetric predictive loss as in
  the code (D-C1); activity, PR and dead units on the validation split (D-C9).
