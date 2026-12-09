# Reproduction plan: Halvagal & Zenke (2023), LPL

Card `r0004-map-figures-to-experiments-hypotheses`, written 2026-11-28.

This plan turns the reading notes (`research/papers/halvagal-zenke-2023-notes.md`, abbreviated
**N§x** below) into experiments. Every panel we target is mapped to its experiment, conditions,
metric and seeds; every hypothesis has a falsification criterion fixed **before** any run; the
compute budget and every deviation from the paper and its code are listed. The paper is the
source of truth for what is claimed, the official code (`fmi-basel/latent-predictive-learning`,
HEAD `0210f55d72f1`) for what was run.

## 0. Researcher decisions (asked 2026-11-28 via `ask_user`)

| Question | Answer |
|---|---|
| Target panels | **Toy + CIFAR-10 layer-local**: Fig. 2b, 2c, ED Fig. 8a, 8b; ED Fig. 9a–d (layer-local) with LPL, Pred. off, Hebb. off, Decorr. off, LPL shuffled, plus random-init and supervised baselines |
| Compute | **HPC, ~48 GPU slice-hours** (two MIG `4g.40gb` slices for ~24 h); laptop for the toy experiment and smoke runs |
| Network | **Full VGG-11 conv stack** (the paper's architecture) |
| Seeds | **3 per CIFAR-10 condition** (paper: 4). Toy: 10, as in the paper |
| CIFAR-10 split | **Paper's 40k / 10k** (pretrain / probe-fit), official 10k test set used once |
| Evaluation metrics (asked after check 001) | **Approved as proposed**: toy χ (Eq. 9) on 10k fresh points and mean `|z|` for Fig. 2c; CIFAR-10 per-block linear-probe test accuracy (primary), with per-block participation ratio and mean activity on the val split (secondary). Dead-unit fraction stays a diagnostic, not a judged metric |
| Toy cutoffs (asked after check 001) | **Approved as proposed**: T1–T5 and T4b in §2.1 (χ ≥ 0.65 selective, ≤ 0.05 not selective, transition grid points not judged; Fig. 2c activity bands) |
| CIFAR-10 cutoffs (asked after check 001) | **Approved as proposed**: C1–C7, C1q (59.4 ± 3 pp) and C5b in §2.2 |
| Seed aggregation (asked after check 001) | **All-seed separation**: a CIFAR-10 difference is claimed only if the mean gap exceeds the margin and every seed agrees; toy criteria use the 10-seed mean per grid point |
| Expanded scope (2026-12-08) | **Researcher request**: add CIFAR-10 end-to-end LPL, end-to-end supervised and layer-local contrastive (§1.6, E1–E3), the STDP induction protocols of Fig. 6 / ED Fig. 7 (§1.7, S1–S3), and a 3D Shapes placeholder (§1.8). The cutoffs E1–E3 and S1–S3 were proposed by the agent from the researcher's outline and are frozen here before any of these runs; the researcher has not reviewed the exact numbers |
| Batch C (2026-12-09) | **Orchestrating brief**: specify 3D Shapes (§1.8, D1–D3; 78 epochs, seeds 0–3) and add Supp. Note S4, MNIST toy digits (§1.9, M1–M2; seeds 0–3). Cutoffs proposed by the agent and frozen before any of these runs; not reviewed by the researcher. The 78-epoch budget differs from the notebook's 400 epochs (D-H1) and awaits the researcher's confirmation |

These answers override the earlier wording of three downstream cards: r0006 ("45k/5k" →
40k/10k), r0009 ("small VGG-style net" → full VGG-11 conv stack) and r0010 ("fit 8 GB" → time
on the HPC slice; the laptop is not the production target).

---

## 1. Panel → experiment map

### 1.1 Single neuron (Fig. 2, ED Fig. 8) — experiment `toy` (cards r0008, r0011, r0015)

Shared setup, copied from the notebook `2 - Toy 2D.ipynb` (N§2):
- Data: 2-D input, two clusters at x = ±1 with σ_x = 0.1, y ~ N(0, σ_y²) i.i.d. per step.
  B = 200 parallel chains (100 per cluster at start); each step redraws a point from the same
  cluster, except that with probability P a chain switches cluster.
- Neuron: linear `z = W·x`, `nn.Linear(2, 1, bias=False)`, default PyTorch init.
- Loss: `MSE(z(t), SG(z(t−1)))` (mean over batch, no ½) `− log(var_b z(t) + 1e-8)`;
  weight decay +0.15·W through `torch.optim.SGD(weight_decay=0.15)`.
- Optimiser: plain SGD, lr = min(1e-2, 1e-2/σ_y), steps = max(10 000, 100·σ_y) = 10 000 on the
  whole grid. Fig. 2c uses max(10 000, 10·σ_y) = 10 000 as well.
- Oja baseline: manual update `ΔW = lr·mean_b[z (x − z W)] − lr·0.15·W`.
- Selectivity χ (Eq. 9): `|⟨z⟩_{x=+1} − ⟨z⟩_{x=−1}| / (z_max − z_min)` on a fresh set of 10 000
  points drawn for that σ_y (and P), after training.
- **Seeds:** 10 per (condition, grid point), seeds 0–9, each seeding Python, NumPy and torch;
  the validation set uses a separate recorded seed stream. The notebook's 10 repetitions were
  unseeded (N§2.1), so only the statistics can be matched, not the curves.

| Panel | Conditions | Sweep | Metric logged | Band (as in the plotting code, N§2.3) |
|---|---|---|---|---|
| **Fig. 2b** | LPL, Pred. off (Hebbian + decay), Oja | σ_y = `logspace(−2, 2, 50)`, P = 0 | χ per seed and grid point | mean ± 1 s.d. |
| **Fig. 2c** | LPL, Pred. off, Hebb. off (predictive + decay) | σ_y = 1, P = 0, 10 000 steps | `mean_b |z(t+1)|` every 100 steps | mean ± SEM |
| **ED Fig. 8a** | LPL, Pred. off, Oja | σ_y = `logspace(−2, 2, 50)`, P = 0.2 | χ | mean ± 1 s.d. (caption says SEM; see deviations) |
| **ED Fig. 8b** | LPL | P = `linspace(0, 1, 50)`, σ_y = 1 | χ | mean ± 1 s.d. (caption says SEM) |

Every reproduced panel states its band type in the caption. Also logged for each run: the final
weight vector and its cosine with the x-axis, so a χ value can be traced to the learned
direction.

Run count: 2b 1 500 + 8a 1 500 + 8b 500 + 2c 30 = 3 530 runs of 10 000 SGD steps on a 2-weight
model. Card r0008 vectorises runs across seeds/grid points and **times** this on the laptop;
nothing here has been timed yet.

### 1.2 CIFAR-10 conv net (ED Fig. 9a–d) — experiment `convnet` (cards r0006, r0007, r0009, r0010, r0012–r0014, r0016)

Shared setup (N§3; code values unless marked):
- **Network:** VGG-11 conv stack, 8 blocks `Conv3×3(pad 1, bias) → ReLU → [MaxPool 2×2]`,
  channels 64, 128, 256, 256, 512, 512, 512, 512, pools after blocks 1, 2, 4, 6, 8; no BN, no
  dropout, no FC; default PyTorch init; ~9.2 M parameters. z^(l) = `AdaptiveAvgPool2d(1)` of
  each block's output.
- **Layer-local training:** the loss is applied at every block's z^(l) and summed; each block's
  output is `.detach()`ed before entering the next block.
- **Loss per block (code form):** `L = MSE(z1, z2) + 1·L_Hebb + 10·L_decorr`, where
  - `MSE` is `F.mse_loss` over B·M with gradients into **both** views (code; the paper's Eq. 4
    has a stop-gradient on the past, see D-C1),
  - `L_Hebb = mean_i −log(σ_i² + 1e-4)` with the mean detached, within-batch estimates,
    averaged over the two views,
  - `L_decorr` = mean of squared off-diagonal covariance entries (erratum form), averaged over
    the two views.
- **Pairs:** two independent SimCLR augmentations of the same image (RandomResizedCrop(32),
  HorizontalFlip 0.5, ColorJitter(0.8, 0.8, 0.8, 0.2) with p = 0.8, RandomGrayscale 0.2,
  Gaussian blur p = 0.5 with kernel 3 and σ ~ U(0.1, 2), normalise with the pl_bolts CIFAR-10
  mean/std). Evaluation transform: Resize(35) → CenterCrop(32) → normalise.
- **Optimiser:** Adam (0.9, 0.999), lr 1e-3, 10-epoch linear warmup from 0, then cosine to
  1e-6 at the last epoch, stepped per epoch; coupled L2 weight decay 1.5e-6 on weights, not on
  biases; batch 1 024 pairs (2 048 images per step).
- **Epochs:** E, fixed by r0010 (see §3). The same E for every condition and seed.
- **Data:** CIFAR-10 train set split once with a fixed seed (42, as in pl_bolts) into
  **40 000 pretraining** and **10 000 validation** images; the official 10 000-image test set is
  untouched until the final evaluation. The validation split is further split once (fixed
  seed) into **8 000 probe-fit / 2 000 probe-eval** for monitoring.
- **Seeds:** 0, 1, 2 per condition. Each seed sets Python, NumPy, torch (CPU and CUDA) and the
  data-loader worker seeds; the split seed is separate and fixed across all runs.

**Conditions** (one config each; only the flags change):

| Condition | Coefficients (pred, Hebb, decorr) | Other | Paper reference |
|---|---|---|---|
| LPL | 1, 1, 10 | – | ED 9a–d |
| Pred. off | 0, 1, 10 | – | ED 9a–d |
| Hebb. off | 1, 0, 10 | – | ED 9a, 9b, 9d |
| Decorr. off | 1, 1, 0 | – | ED 9a–d |
| LPL shuffled | 1, 1, 10 | view 2 permuted within the batch (`--shuffle_positives`) | ED 9b |
| Supervised (layer-local) | – | per-block linear head on z^(l), cross-entropy on both views, blocks detached; same optimiser, augmentation and E (code's `SupervisedBaseline`) | Table 1 / S1 (81.7 ± 0.2) |
| Random-init (frozen) | – | no training; seeds 0–2 set the init | **not in the paper** (our floor) |
| Pixels | – | the probe on flattened normalised pixels | Table 1 (35.9) |

**Metrics** (eval transform, encoder frozen):

| Metric | Definition | Data | Panel |
|---|---|---|---|
| `probe_acc_l{1..8}` (final) | pl_bolts-style logistic regression: Adam lr 1e-3, 20 epochs, batch 512, no regularisation, on z^(l); probe seed = run seed | fit on all 10 000 val images, scored **once** on the 10 000 test images | ED 9a (block 8), 9b (blocks 1–8) |
| `val_probe_acc_l8` (monitoring) | same probe on block 8 | fit on 8 000 val, scored on 2 000 val; every 25 epochs and at the end | diagnostics only |
| `dim_pr_l{1..8}` | participation ratio `(Σλ)²/Σλ²` of the centred Gram matrix, per batch of 256, averaged over batches | 10 000 val images | ED 9c (block 8) |
| `mean_act_l{1..8}` | mean of z^(l) over images and units | 10 000 val images | ED 9d |
| `dead_frac_l{1..8}` | fraction of units whose z^(l) is 0 on every val image (card r0009; not in the paper) | 10 000 val images | extra |
| training losses | each term per block, per step | training batches | diagnostics |

All metrics go to `$RLAB_METRICS` as JSON lines with a `step` field. Final-epoch weights are
evaluated, as in the code (no checkpoint selection, N§3.4). There is no hyperparameter search:
every hyperparameter is the paper's or the code's, so nothing is selected on validation data
except that monitoring can flag a broken run (see §3).

**Reporting:** per condition, mean ± s.d. over the 3 seeds with each seed drawn as a point
(card r0016); tables also give mean ± s.e.m. next to the paper's mean ± s.e.m. (n = 4). The
pixel reference line is our measured value next to Table 1's 0.359 (not the notebook's 0.32,
N§3.5). Chance = 0.10.

### 1.3 Panels not reproduced (talk background only)

Fig. 1 (schematic), Fig. 3 and Table 1 STL-10 column (STL-10), ED Figs 1–3 and 10, the
end-to-end bars of the ED Fig. 9a *ablations* (Pred. off, Hebb. off, Decorr. off end-to-end),
the end-to-end negative-sample entry of Table 1 (76.5), Table S2 variants, Supp. Notes S3
(naive variance / VICReg variants) and S4 (MNIST digits).

Moved into scope on 2026-12-08 at the researcher's request: the CIFAR-10 end-to-end LPL and
supervised entries and the layer-local negative-sample entry of Table 1 (§1.6), Fig. 6 and ED
Fig. 7 (STDP protocols, §1.7), and ED Figs 4–5 (3D Shapes, §1.8, specification pending). Fig. 5
moved to §1.5 on 2026-12-06.

### 1.4 IT swap experiment (Fig. 4b–c) — experiment `swap` (added 2026-12-06)

Added on the researcher's request ("go ahead and do the swap experiment"). The paper releases no
code for it, so the protocol below is the Methods ("Model of unsupervised learning in
inferotemporal cortex") and Supp. Note S5, with every unstated detail fixed here before any run.

**Stage 1, pretraining** (`swap/pretrain.yaml`, `run.sh pretrain`): the ED Fig. 9 LPL config
with the conv biases removed (Methods: "to prevent boundary effects") and Adam's state saved;
800 epochs, seeds 0–3, CIFAR-10 40k split. The paper pretrains on STL-10 (D-W1).

**Stage 2, dense layer** (`swap/config.yaml`, `run.sh swap`): inputs are a 416 × 32 canvas, 13
CIFAR images tall (paper: 13·96 × 96), so the frozen conv blocks give a 13 × 1 × 512 map
(Supp. S5's 13 × 1 pooling is the identity here). A dense layer, 13·512 → 512, linear, no bias,
is trained with the LPL loss (coefficients 1, 1, 10; ε 1e-4; symmetric) for 10 epochs over the
40k split, conv blocks frozen. Each pair is one augmented image (the pretraining augmentations)
at a peripheral position X1 or X2 (random), then the *same* image at the centre Xc ("true
temporal transitions wherein the image was not altered … apart from changing position").
Positions: X1 = slot 0 (top), Xc = slot 6, X2 = slot 12. The canvas is 0 in normalised units,
i.e. the dataset-mean grey (the Methods say "black", the Results "gray"; a zero tensor is
both, and with no biases it gives exactly zero activity). SGD, lr 0.02, batch 1 024 pairs.

**Stage 3, swap exposures:** 16 swap pairs and 16 control pairs of images, drawn with the seed
from the 10k validation split, the two images of a pair from different classes. X1 is the swap
position for swap pairs 0–7, X2 for 8–15 (Methods: "X1 … for half the pairs … X2 for the other
half"); control pairs get X1/X2 in the same way and are measured but never shown. One exposure
= one step on all 64 transitions of the swap pairs: P at X_swap → N at Xc, N at X_swap → P at
Xc, P at X_nonswap → P at Xc, N at X_nonswap → N at Xc (Fig. 4a). No augmentation. 400
exposures (Fig. 4b axis). Conv blocks: layer-local LPL, Adam with its pretraining state
restored, lr 1e-7 (Methods). Dense layer: LPL on its output, SGD lr 0.02 (Methods).

**Measurement** (no gradient), at exposure 0 and every 10: the 512 dense outputs for every image
of every pair at X1, Xc and X2. For neuron i and pair k, P and N are fixed at exposure 0 as the
image with the larger response *at the measured position* (Methods: "N … at the same position
on the canvas"), so initial selectivity is positive by definition. Selectivity
S(x, t) = mean over i, k of [r_i(P_k at x, t) − r_i(N_k at x, t)], normalised by its own value
at t = 0. Curves: swap pairs at the swap position, swap pairs at the non-swap position, control
pairs at their assigned swap position; and Fig. 4c's mean P and N responses at the swap position.

**Exploratory, not in the paper (E-W1):** the same stage 3 with the predictive coefficient set
to 0 in both optimisers. Our reasoning (background notes §7), not a paper claim: without the
temporal term nothing links P at the swap position to N at the centre, so no swap-specific
drop is expected. Reported, not judged.

---

### 1.5 Spiking network (Fig. 5c–h, ED Fig. 6) — experiment `spiking` (added 2026-12-06)

Added at the researcher's request ("bro do it and do everything"). The reason given earlier for
leaving it out (compute) was wrong: the network has 125 neurons; what it needs is the authors'
simulator. The authors' own code is run unchanged.

- **Code:** `spiking_simulations/` of the official repository at commit `0210f55`
  (`sim_lpl_spiking.cpp`, `LPLConnection.cpp`), built against Auryn at commit `36b3c197` (the
  commit the paper's Reporting Summary names), Boost 1.74 and OpenMPI 5.0.9 on the Bocconi HPC.
  No source file is edited. The simulated rule is the code's, which the erratum says differs
  from Methods eq. (18) in five places (D-K1).
- **Network:** 100 excitatory and 25 inhibitory conductance-based LIF neurons; 500 Poisson
  inputs in five groups of 100: P0 constant 5 Hz, P1 and P2 slow signals (periods 3 s and
  3 + 1/13 s), P1ctl and P2ctl their time-shuffled copies (`mk_rates.py`, NumPy seed 42).
  Input → excitatory weights learn with spiking LPL; inhibitory → excitatory weights learn with
  inhibitory STDP in the conditions that have it.
- **Conditions** (the five of Fig. 5d–f), each with the flags of the authors' run script:

  | Condition | Script | λ (Hebbian) | φ (predictive) | Inhibition |
  |---|---|---|---|---|
  | LPL | `run_snn.sh` | 1 | 1 | 25 neurons, plastic (`--ieplastic`) |
  | Pred. off | `run_snn.sh` | 1 | 0 | plastic |
  | Hebb. off | `run_snn.sh` | 0 | 1 | plastic |
  | Inhib. off | `run_snn_feedforward.sh` | 1 | 1 | none (`--ni 0`) |
  | Inhib. fixed | `run_snn_fixed_inh.sh` | 1 | 1 | 25 neurons, fixed |

  Common flags: `--simtime 100000` (≈ 28 h of simulated time), `--eta 1e-2 --zeta 1e-3 --kappa 10
  --sparseness 0.1 --ne 100 --wext 0.15 --wee 0 --wei 0.5 --wie 0.5 --wii 0.4 --psize 100
  --plen 4 --tau_mean 600 --tau_sigma2 30 --tau_weight_decay 1e9 --ampa 1`.
- **Seeds:** 123 (the paper's only seed) and 124, 125, 126: four seeds per condition, 20 runs
  (D-K2). The seed sets the connectivity and the Poisson spikes; the input rate signals are the
  same in every run, as in the paper.
- **Measurements,** as the authors' notebook `5 - LPL spiking.ipynb`, on the last 100 s:
  - mean input weight per excitatory neuron and input group (from `input_con.0.wmat`);
  - signal selectivity per neuron, (w_signal − w_ctl) / (w_signal + w_ctl), for P1 and P2;
  - relative selectivity between the signals, (w_P2 − w_P1) / (w_P2 + w_P1);
  - firing rate per excitatory neuron (spikes in the last 100 s / 100 s);
  - participation ratio of the excitatory spike counts in 25-ms bins;
  - R² of a Lasso (α = 0.1) from the binned excitatory activity to each input group's binned
    spike count, fitted on the first 95 s and scored on the last 5 s.
- **Not reproduced:** Fig. 5a–b's raster panels as figures (their R² is measured). Fig. 6 and
  ED Fig. 7 (STDP induction protocols) were added on 2026-12-08 as their own experiment (§1.7).

### 1.6 CIFAR-10 end-to-end and contrastive baselines (Table 1, ED Fig. 9a) — experiment `convnet` (added 2026-12-08)

Added at the researcher's request of 2026-12-08. Everything not listed here is §1.2 unchanged:
network, augmentations, optimiser (Adam 1e-3, 10-epoch warmup, cosine to 1e-6, weight decay
1.5e-6), batch 1 024 pairs, **800 epochs**, the 40k / 10k split, the probe, and the single test
evaluation. **Seeds 0–3** (n = 4, as the paper and D-S4).

| Condition | Code (`module.py`, official `0210f55`) | Loss | Paper (Table 1 / S1, CIFAR-10) |
|---|---|---|---|
| End-to-end LPL | `LPL(train_end_to_end=True)` | the §1.2 LPL loss (1, 1, 10); gradients flow through all blocks (no `.detach()` between blocks) | 70.4 ± 0.2 |
| End-to-end supervised | `SupervisedBaseline(train_end_to_end=True)` | linear head + cross-entropy, averaged over both views | 87.1 ± 0.2 |
| Layer-local contrastive | `NegSampleBaseline` (`--decorr_coeff 0`) | `cosine_pull_loss` + `cosine_push_loss` from `metrics/losses.py`, per block, blocks detached | 67.4 ± 0.3 |

- **Where the loss sits end-to-end.** In `module.py` the loss loops over every `z[i]` that
  `LPLNet` returns; with `train_end_to_end=True` that list is expected to hold the last block
  only. The conv-net owner confirms this against `models/networks.py` before the run and records
  the answer here; if `LPLNet` returns all blocks, the loss is summed over them, as the code does.
- **Metrics:** `probe_acc_l8` (final, test, once) for all three; `probe_acc_l{1..8}`,
  `dim_pr_l{1..8}` and `mean_act_l{1..8}` as in §1.2 (descriptive for these conditions).
- **Comparisons** reuse the layer-local LPL, layer-local supervised, pixel and random-init runs
  of §1.2 (seeds 0–3), so every comparison has the same data, budget and seeds.
- **Not run:** end-to-end contrastive (76.5) and the end-to-end ablations.
- **Budget:** 12 runs (3 conditions × 4 seeds) at the per-run cost of the existing 800-epoch
  runs on the H200 jobs; the end-to-end runs keep activations for the backward pass through all
  blocks, so their memory and time are measured on a 2-epoch smoke run first. The total is the
  researcher's to approve before launch.

### 1.7 STDP induction protocols (Fig. 6, ED Fig. 7) — experiment `stdp` (added 2026-12-08)

Added at the researcher's request of 2026-12-08. The authors' simulator
`sim_lpl_stdp_protocol.cpp` and their spike generator `mk_spikes.py` (official `0210f55`) are
run **unchanged**, with the flags of `run_stdp.sh` / `run_stdp_long.sh` and the grids of
`sweep_stdp.sh` / `sweep_stdp_long.sh`. The loops of those scripts are re-expressed in
`stdp/run.sh` from `stdp/config.yaml`, because the scripts write to `~/data/lpl/stdp` and call
the authors' `make`, whose paths do not exist on the HPC (D-P1).

- **Model:** one conductance-based LIF neuron (`IFGroup`, AMPA/NMDA ratio 1), 100 presynaptic
  inputs replayed from `spikes.ras` (`FileInputGroup`), all-to-all `LPLConnection` (sparseness
  1) with initial weight `wext = 0.5` and `wmax = 1`; `η = 5e-3`, λ = 1, φ = 1, `tau_mean = 600`,
  no priming, 200 simulated seconds. The postsynaptic membrane is driven by a voltage clamp
  (`post_voltage.dat`): 10 ms depolarisation to −51 mV, a 0.2 ms step to −20 mV (the spike),
  then back.
- **Protocol** (`mk_spikes.py`): 100 pairings at frequency ρ starting at 100 ms. In pairing p
  the postsynaptic spike is at `t_p = 0.1 + p/ρ`, and input j fires at `t_p + d_j`, with
  `d = linspace(−I, I, 100)`. Hence **Δt_j = t_post − t_pre = −d_j**: input 0 is the most
  causal (pre leads by I), input 99 the most anti-causal. The axis is the paper's
  ("Δt = t_post − t_pre").
- **Grids:**

  | Grid | Script | I | ρ (Hz) | initial mean trace (Hz) | initial σ² trace | Runs/seed |
  |---|---|---|---|---|---|---|
  | `frequency` | `sweep_stdp.sh` | 20 ms | 0.1, 1, 5, 10, 20, 30, 40, 50 | 0, 20, 50 | 0.1 | 24 |
  | `long` | `sweep_stdp_long.sh` | 50 ms | 10 | 0, 5, 10, 12, 15, 20, 30 | 0, 0.001, 0.005, 0.01, 0.1, 0.2, 1, 100 | 56 |

  The first loop of `sweep_stdp.sh` (defaults mean 20, σ² 0.1) is the same command as the
  `frequency` grid's mean-20 row and is not run twice (D-P2).
- **Seeds:** 123 (the simulator's default, which the authors' scripts use) and 124, 125, passed
  with `--seed`. The protocol is deterministic apart from the random initial membrane potential,
  so the three seeds mainly check that; the spread is reported (D-P3).
- **Measurement** (`stdp_measure.py`): final weights from `input_con.0.wmat` (MatrixMarket,
  rows = inputs), relative change `Δw_j = (w_j,final − w_init) / w_init` with `w_init = wext`.
  A change with |Δw| ≤ 0.01 counts as no change. Per run: the full window Δw(Δt); the mean Δw
  in the causal band Δt ∈ [+5, +20] ms and the anti-causal band Δt ∈ [−40, −20] ms; Δw at the
  inputs nearest Δt = ±10 ms; the Δt of the largest Δw; the mean Δw over the window.
- **Figures** (`stdp_figures.py`): Fig. 6a (window, `long`, mean 20, σ² 0.1), the frequency
  panel (Δw at ±10 ms vs ρ, `frequency`, mean 20, as erratum Fig. d), and ED Fig. 7-style
  windows across the `long` grid's σ² and mean values. The paper draws ΔW; we plot the relative
  change, which is ΔW / 0.5 (D-P4).
- **Compute:** one CPU job on `stud` (4 CPUs, 8 GB, 1 h), 240 simulations of a single neuron.

### 1.8 3D Shapes (ED Figs 4–5) — experiment `shapes3d` (added 2026-12-08, specified 2026-12-09)

Specified on 2026-12-09, before any 3D Shapes code ran, from the authors'
`notebooks/E5 - 3D shapes.ipynb` and `datasets/shapes3d_datamodule.py` (official `0210f55`).
The notebook's own title says "Extended Data Figures 5 and 6"; the published numbering is
ED Figs 4–5 (D-H6). The code is owned by the Codex track (`shapes3d*` files); this section is
what that code must implement.

- **Data:** DeepMind's `3dshapes.h5`, 480 000 RGB images of 64 × 64 px with six factors
  (floor hue 10, wall hue 10, object hue 10, scale 8, shape 4, orientation 15 values), fetched
  by the authors' `prepare_3dshapes.sh`. Pixels are scaled to [0, 1] and standardised per
  channel (D-H3). Labels as `_create_labels`: hues `⌊10·v⌋`; scale and orientation digitised on
  `linspace(0.75, 1.25, 8)` and `linspace(−30, 30, 15)`; shape as is.
- **Sequences:** `datasets/sequence_generator.py` writes `indexed_trajectories.npy`, a long
  concatenation of **17-frame gradual trajectories** in which one factor at a time steps to a
  neighbouring value, with the hue values randomly permuted first (`permutations.npy`;
  `shuffled_colors = True`) so that "neighbouring" hues are not neighbouring colours. The index
  list is cut into blocks of 1 025 consecutive frames; a training sample is one random block,
  giving 1 024 pairs (frame t, frame t + 1). The last 30 blocks are held out: blocks −30…−11
  are validation and −10…−1 test (10 240 frames). One epoch is 999 steps. The generator's seed
  and output files are recorded with their hashes.
- **Network:** the layer-local VGG-11 conv stack of §1.2 (8 blocks, every block detached),
  64 × 64 input; final features = the last block's pooled 512-d output (what `network(ims)[0]`
  returns in the notebook; the Codex owner checks this against `models/networks.py`).
  Optimiser and schedule as §1.2 except **lr 1e-5** (the notebook's command line).
- **Conditions** (the notebook's three commands plus its pixel baseline):

  | Condition | Command (notebook) | Trained |
  |---|---|---|
  | `LPL` | `--dataset shapes3d --learning_rate 1e-5` | yes |
  | `Pred. off` | same, `--pull_coeff 0.0` | yes |
  | `Random` | `--learning_rate 0.0 --max_steps 1` | no (initial weights of the same seed) |
  | `Pixels` | `FlatView`: the standardised image flattened to 12 288 values | no |

- **Budget:** **78 epochs (≈ 78 000 steps, matching Table S3)** per trained run. The
  notebook's command line says `--max_epochs 400` (≈ 400 000 steps); the 78-epoch budget was
  set by the orchestrating brief of 2026-12-09 and is listed as D-H1 for the researcher to
  confirm before launch.
- **Seeds:** 0–3 (n = 4) for every condition; `Pixels` is deterministic, so its seeds differ
  only in the evaluation's random batches.
- **Metrics** (all on the final networks, after training; computed once per seed):
  1. **Shape readout:** multinomial logistic regression on the final features of the 10 240
     held-out test frames, `shape` label (4 classes), **stratified 10-fold cross-validation**;
     reported: mean accuracy over folds. Feature standardisation is fitted inside each
     training fold only.
  2. **Kim & Mnih disentanglement** as the notebook's `evaluate_network`: feature variances from
     100 random batches of 4 000 images; majority-vote classifier from batches of 4 000 with one
     factor fixed (10 examples per factor value); test on fresh batches; `num_reps = 10`
     repetitions; both the lenient score and the notebook's strict score (one feature per
     factor value) are reported, the lenient score is judged.
  3. **Cosine RSMs** per factor as `get_averaged_rdm`: features centred by the dataset mean,
     cosine similarity between the values of one factor with the others fixed, 100 batches × 11
     repetitions; compared with the empirical one-step transition matrix of
     `indexed_trajectories.npy` in the same (unpermuted) index order.
  Descriptive only: the PCA manifold plots and the per-factor scatter plots.
- **Figures:** RSMs (6 factors × 4 conditions, permuted order as the notebook), transition
  matrices, disentanglement bars with every seed, shape-readout bars.

### 1.9 Supp. Note S4: MNIST toy digits — experiment `mnist` (added 2026-12-09)

Added 2026-12-09, before any run, from the authors' `notebooks/S2 - Toy digits.ipynb`
(official `0210f55`; the notebook calls its panel "Figure S2", the brief "Supp. Note S4",
D-M6). Code: `lpl/mnist_{config,run,figures}.py`, run by `mnist/run.sh` from `mnist/config.yaml`.

- **Data:** MNIST digits 5 (label 0) and 6 (label 1), pixels in [0, 1] (no normalisation). The
  first 1 000 images of each class in MNIST's training file are trained on; the last 1 000 of
  each are the test images (disjoint; D-M2). Each input is a blank **56 × 56 canvas** with one
  digit in the **top-left or bottom-right quadrant** (3 136 inputs).
- **Network:** one linear neuron, `nn.Linear(3136, 1, bias=False)`, default PyTorch init.
- **Temporal sequences:** B = 200 parallel chains, a new frame every step.

  | Sequence | Constant along a chain (slow) | Redrawn every frame (fast) |
  |---|---|---|
  | `location` ("Loc. seq.") | the quadrant | the digit: a random training image of either class, distinct within the batch |
  | `digit` ("Dig. seq.") | the class | the exemplar (random, same class, distinct within the batch) and the quadrant (random) |

  Any single frame has the same distribution in both sequences (a random digit at a random
  quadrant); only the order of frames differs.
- **Conditions** (plain SGD, lr 1e-2, 1 000 steps, batch 200):

  | Condition | Update |
  |---|---|
  | `LPL` | `MSE(y(t), SG(y(t−1))) − log(var_b y(t) + 1e-8)`, SGD weight decay 0.15, via `rule.lpl_layer_loss` (`STOP_GRADIENT_PAST`, coefficients 1, 1, 0) |
  | `Pred. off` | Hebbian term only, weight decay 0.15 |
  | `Oja` | `ΔW = lr · mean_b[y (x − y W)]` on inputs centred by the mean of 2 000 random canvases, no decay |
  | `Random` | initial weights, not trained (the same weights the trained runs of that seed start from) |

- **Seeds:** 0–3 (n = 4) for every condition and sequence. Each seed fixes the initial weights
  and the frame stream, shared by all conditions of that seed (paired design, D-M4).
- **Metrics** (after training, on the test images): **location selectivity**
  `|⟨y⟩_top-left − ⟨y⟩_bottom-right| / (y_max − y_min)` over all 2 000 test digits placed at
  each quadrant, and **digit selectivity** the same between all fives and all sixes, each at
  both quadrants (the notebook's `location_sensitivity` / `digit_sensitivity`). Logged:
  `|mean_b y|` every 10 steps, and the final 56 × 56 weight map.
- **Figures:** the notebook's `MNIST_selectivity_full` (location and digit selectivity per rule ×
  sequence plus random; mean ± s.e.m., every seed drawn) and the weight maps of seed 0.
- **Compute:** CPU only, 28 runs of a 3 136-weight neuron; one `stud` CPU job (2 CPUs, 4 GB,
  ≤ 30 min) or the laptop.

## 2. Hypotheses and falsification criteria (approved by the researcher)

The metrics, every numerical cutoff below and the seed aggregation rule were proposed by the
agent and **approved by the researcher on 2026-11-28** (four `ask_user` questions after check
001; see §0 and the decision log). They are frozen at pre-registration; any change after that
goes through the researcher.

Rules for every criterion:
- "Mean" is over seeds. For the toy, a criterion "at every grid point in a range" uses the
  10-seed mean at each grid point.
- A difference between two CIFAR-10 conditions is claimed only if it exceeds the stated margin
  **and** holds for every seed (min of the better condition > max of the worse). Otherwise it is
  reported as inside the seed noise.
- The CIFAR-10 hypotheses are judged on the single final test evaluation; monitoring numbers
  are never used to judge them.
- Toy grid points between the thresholds (σ_y ∈ {0.910, 1.099}; P ∈ {0.449–0.551}) are reported
  but not judged, because the paper's drop lies between grid points (N§2.4).

### 2.1 Single neuron

| ID | Panel | Hypothesis (paper's claim) | Supported if | Falsified if |
|---|---|---|---|---|
| **T1** | Fig. 2b | LPL learns the slow feature x regardless of the fast feature's variance | LPL mean χ ≥ 0.65 at all 50 σ_y grid points (paper ≈ 0.73, ceiling ≈ 0.72; N§2.4) | mean χ < 0.65 at any grid point |
| **T2** | Fig. 2b | Without prediction (Pred. off) and with Oja, the neuron follows the first PC | for **both** rules: mean χ ≥ 0.65 for σ_y ≤ 0.754 and ≤ 0.05 for σ_y ≥ 1.326 | either rule breaks either bound at any grid point in those ranges |
| **T3** | Fig. 2c | The Hebbian term prevents activity collapse; prediction alone collapses | at σ_y = 1, mean `|z|` over the last 1 000 steps: LPL in [2.9, 3.9] (fixed point 3.43, N§2.4), Hebb. off < 0.05, Pred. off > 1.0 | any of the three conditions fails its bound |
| **T4** | ED 8a | With 20 % crossover transitions LPL still prefers x over most of the noise range | LPL mean χ ≥ 0.65 for every σ_y ≤ 20; Pred. off and Oja satisfy the T2 bounds at P = 0.2 | any of these bounds fails |
| **T4b** (descriptive) | ED 8a | LPL partially loses selectivity at the highest noise | reported against the paper's read-offs (first dip ≈ 0.59 near σ_y ≈ 30; endpoint ≈ 0.57 at σ_y = 100). Agreement if the endpoint mean is within ±0.15 of 0.57 | not a pass/fail claim; a flat curve or a collapse to 0 is reported as a mismatch |
| **T5** | ED 8b | LPL tracks whichever feature is temporally predictable: x for P < 0.5, not x for P > 0.5 | LPL mean χ ≥ 0.65 for P ≤ 0.429 and ≤ 0.05 for P ≥ 0.571 | either bound fails at any grid point |

### 2.2 CIFAR-10 conv net (layer-local, E epochs, 3 seeds; block 8 = last layer)

| ID | Panel | Hypothesis | Supported if | Falsified if |
|---|---|---|---|---|
| **C1** | ED 9a | Layer-local LPL learns linearly decodable object features | LPL block-8 accuracy > our pixel baseline + 5 pp **and** > random-init block 8 + 5 pp, every seed | either margin fails |
| **C1q** | ED 9a / Table 1 | Quantitative match of the headline number | LPL block-8 mean accuracy within **59.4 ± 3 pp** | outside the band. If E < 800 a miss is reported as "not reproduced at E epochs"; the epoch cut is a plausible cause but would be untested, and we will not claim it is the cause |
| **C2** | ED 9b | LPL readout improves with depth and does not degrade | mean accuracy block 4 − block 1 ≥ 15 pp, and block 8 within 5 pp of the best block | either fails |
| **C3** | ED 9a, 9d | Hebb. off → representational collapse | mean activity < 1 % of LPL's at every block **and** block-8 accuracy ≤ 15 % | either fails |
| **C4** | ED 9a, 9c, 9d | Decorr. off → dimensional (not activity) collapse | block-8 PR ≤ 3, block-8 mean activity ≥ 10 % of LPL's, block-8 accuracy ≤ LPL − 15 pp | any fails |
| **C5** | ED 9a–c | Pred. off learns poor features without collapsing | block-8 accuracy ≤ LPL − 15 pp; block-8 PR > LPL's; the best block is ≤ 4 and block 8 is ≥ 5 pp below it | any fails |
| **C5b** (secondary) | ED 9a | Pred. off falls below pixel level at the last layer (paper 0.21 vs 0.359) | block-8 accuracy < pixel baseline, every seed | otherwise (reported, not a headline claim) |
| **C6** | ED 9b | Temporal contiguity is needed: LPL shuffled is worse than LPL | shuffled block-8 accuracy ≤ LPL − 10 pp | margin fails |
| **C7** (sanity) | Table S1 | Supervised layer-local is the ceiling | supervised block-8 accuracy > LPL's; compared to 81.7 ± 0.2 | supervised ≤ LPL (would point to a bug in the baseline) |

### 2.3 IT swap (Fig. 4b–c; 4 seeds; exposure 400; S normalised to 1 at exposure 0)

Proposed by the agent and frozen on 2026-12-06 before any swap code ran; the researcher asked for
the experiment but has not reviewed these cutoffs.

| ID | Panel | Hypothesis (paper's claim) | Supported if | Falsified if |
|---|---|---|---|---|
| **W1** | 4b left | Swap exposure erodes selectivity at the swap position | S(swap position) ≤ 0.8 in every seed (paper ≈ 0.3) | > 0.8 in any seed |
| **W2** | 4b centre | Selectivity at the non-swap position is preserved | S(non-swap position) ≥ 0.9 in every seed (paper ≈ 1.03) | < 0.9 in any seed |
| **W3** | 4b right | Control objects at the swap position are unaffected | S(control) ≥ 0.9 in every seed (paper ≈ 0.93) | < 0.9 in any seed |
| **W4** | 4c | The drop comes from both a fall in P and a rise in N | at the swap position, mean P(400) < P(0) **and** mean N(400) > N(0), every seed | either moves the other way in any seed |
| **W5** (descriptive) | Supp. Fig. 2 / bioRxiv ED Fig. 7 | After stage 2 the output is position-invariant | reported: mean cosine similarity of the 512-d outputs for one image at X1 or X2 vs Xc, and the ratio of their norms | not a pass/fail claim |

PR for Hebb. off is undefined when all units are silent (0/0). It is reported as "undefined
(silent)", not plotted as 0 as the notebook does.

---

### 2.4 Spiking network (Fig. 5c–h; 4 seeds; last 100 s of 100 000 s)

Written 2026-12-06, before Auryn was built and before any simulation ran. The paper gives no
numbers for these panels in the text, so the cutoffs below are the agent's reading of its
qualitative claims; the researcher has not reviewed them. "Every seed" means the criterion must
hold in each of the four seeds separately; selectivity is the median over the 100 excitatory
neurons, rate the mean over them.

| ID | Claim (paper) | Supported if | Falsified if |
|---|---|---|---|
| K1 | LPL weights prefer the slow signals to their shuffled controls (Fig. 5c–d) | LPL: selectivity ≥ 0.2 for P1 **and** for P2, every seed | either is < 0.2 in any seed |
| K2 | That selectivity is lost without the predictive term, the Hebbian term or inhibitory plasticity (Fig. 5d) | Pred. off, Hebb. off and Inhib. fixed: selectivity for P1 and for P2 each ≤ half of LPL's in the same seed, every seed | any of the six is > half of LPL's in any seed |
| K3 | Activity collapses without the Hebbian term and stays intermediate otherwise (Fig. 5e) | Hebb. off rate < 1 Hz; LPL, Pred. off and Inhib. fixed between 1 and 50 Hz, every seed | any outside its range |
| K4 | Without inhibition, firing rates are excessive (Fig. 5e) | Inhib. off rate ≥ 3 × LPL's, every seed | < 3 × in any seed |
| K5 | Without inhibition, dimensionality drops; fixed inhibition keeps it (Fig. 5f) | PR(Inhib. off) ≤ 0.5 × PR(LPL) **and** PR(Inhib. fixed) ≥ 0.5 × PR(LPL), every seed | either fails in any seed |
| K6 | The slow signals can be read out from the activity, their controls cannot (Fig. 5b) | LPL: R²(P1) and R²(P2) each ≥ 0.3 and each ≥ its control's R² + 0.2, every seed | either fails in any seed |
| K7 | With plastic inhibition neurons are selective to P1 or to P2; without inhibition fewer are (Fig. 5g–h) | fraction of neurons with \|relative selectivity\| > 0.5: LPL > Inhib. off, every seed | not greater in any seed |

Descriptive, no verdict: the values for the paper's seed 123 next to the other three seeds;
inhibitory firing rates; the weight distributions of Fig. 5c.

### 2.5 CIFAR-10 end-to-end and contrastive (§1.6; 800 epochs; seeds 0–3; block 8)

Written 2026-12-08, before any of these runs, from the researcher's outline. The §2 rules apply:
a difference is claimed only if it exceeds the margin **and** holds in every seed; judged on the
single final test evaluation.

| ID | Claim (paper) | Supported if | Falsified if |
|---|---|---|---|
| **E1** | End-to-end training helps full LPL (Table 1: 70.4 vs 59.4) | end-to-end LPL ≥ layer-local LPL + 5 pp, every seed, **and** end-to-end LPL mean within **70.4 ± 3 pp** | either part fails; the two parts are reported separately |
| **E2** | Supervised end-to-end is the ceiling (87.1) | end-to-end supervised ≥ end-to-end LPL + 5 pp **and** ≥ layer-local supervised + 2 pp, every seed; its mean is reported next to 87.1 ± 0.2 | either margin fails (a fail against end-to-end LPL would point to a bug in the baseline) |
| **E3** | Layer-local contrastive learns useful features without decorrelation (Table 1: 67.4) | layer-local contrastive ≥ pixel probe + 5 pp **and** ≥ random-init block 8 + 5 pp, every seed | either margin fails |
| **E3q** (descriptive) | Quantitative match | contrastive mean within 67.4 ± 3 pp; its order relative to layer-local LPL (paper: contrastive above LPL by 8 pp) is reported | a miss is reported, not a pass/fail claim |

### 2.6 STDP protocols (§1.7; 3 seeds; relative weight change Δw)

Written 2026-12-08, before the simulator was built for this experiment and before any run. The
paper gives no numbers for these panels; the cutoffs are the agent's reading of Fig. 6a (published)
and of the erratum's corrected STDP figure (panels a–d, `erratum/figs/20240115-figure_stdp.png`).
"Every seed" means each of 123–125 separately. "Positive" means Δw > +0.01, "negative" Δw < −0.01.

| ID | Claim (paper) | Grid, settings | Supported if | Falsified if |
|---|---|---|---|---|
| **S1** | LPL gives a causal STDP window at an intermediate frequency (Fig. 6a) | `long`, ρ = 10 Hz, mean 20, σ² 0.1 | mean Δw over Δt ∈ [+5, +20] ms is positive, mean Δw over Δt ∈ [−40, −20] ms is negative, and the largest Δw is at Δt > 0; every seed | any of the three fails in any seed |
| **S2** | The sign of plasticity depends on pairing frequency: high ρ potentiates at both timings, low ρ depresses anti-causal pairs (erratum Fig. d) | `frequency`, mean 20, σ² 0.1, inputs nearest Δt = ±10 ms | Δw(+10 ms) and Δw(−10 ms) positive at every ρ ≥ 20 Hz, **and** Δw(−10 ms) negative at every ρ ≤ 1 Hz; every seed | any of these fails in any seed |
| **S3** | Metaplasticity: a higher initial postsynaptic rate estimate shifts the rule toward depression (Fig. 6b–d) | `frequency`, σ² 0.1, every ρ | window-mean Δw for mean 0 exceeds window-mean Δw for mean 50 by more than 0.01 at every ρ, every seed | not so at any ρ in any seed |
| **S3b** (descriptive) | The window shape depends on the initial variance estimate (ED Fig. 7) | `long`, all means and σ² | reported: window per (mean, σ²), its causal/anti-causal band means and peak Δt | not a pass/fail claim: the erratum labels its panels σ² = 10⁻⁵, 10⁻⁴, 10⁻², values the authors' long sweep does not contain, so no grid point can be matched to a panel |

Notes fixed before running: the 0.1 Hz runs contain only 20 pairings, because 100 pairings at
0.1 Hz last 1 000 s and the simulation is 200 s (the authors' settings, unchanged). The window
mean in S3 averages Δw over all 100 inputs. Whether the published Fig. 6b–d use mean 0 / 20 / 50
exactly is not stated; S3 tests the direction of the effect, not a panel's values.

### 2.7 3D Shapes (§1.8; 78 epochs; seeds 0–3; final features)

Written 2026-12-09, before any 3D Shapes code or run. The cutoffs are the agent's reading of
the paper's numbers (N§4: shape classification "close to 100 %", Kim & Mnih LPL 95.0 ± 0.8 % vs
pixels 93.0 ± 0.0 %, Pred. off RSM diagonal); the researcher has not reviewed them. The §2
rule applies: a difference is claimed only if it exceeds the margin **and** holds in every seed.

| ID | Claim (paper) | Supported if | Falsified if |
|---|---|---|---|
| **D1** | LPL features make object shape linearly decodable (ED Fig. 4) | LPL 10-fold CV shape accuracy ≥ 0.95 in every seed, **and** ≥ Random's + 5 pp in every seed | either part fails in any seed |
| **D2** | LPL features are more disentangled than pixels (ED Fig. 5; 95.0 vs 93.0) | LPL Kim & Mnih score > Pixels' mean score + 1 pp in every seed, **and** LPL > Pred. off and > Random in every seed (min LPL > max other) | any comparison fails |
| **D2q** (descriptive) | Quantitative match | LPL mean within 95.0 ± 3 pp, Pixels within 93.0 ± 3 pp | a miss is reported, not a pass/fail claim |
| **D3** | LPL's RSM recovers the transition topology; Pred. off's does not (ED Fig. 4) | Spearman ρ between the off-diagonal entries of each factor's RSM and of the symmetrised transition matrix, averaged over the six factors: LPL ≥ 0.5 in every seed, **and** LPL > Pred. off in every seed | either part fails in any seed |

Strict Kim & Mnih scores, per-factor ρ and the Random / Pixels ρ are reported next to the
verdicts without a verdict of their own.

### 2.8 MNIST toy digits (§1.9; seeds 0–3; test digits)

Written 2026-12-09, before any MNIST run. The notebook's figure shows LPL selective to the
location on the location sequence and to the digit on the digit sequence, and the rules without
prediction unchanged between sequences; it states no numbers, so the cutoffs are the agent's
and the researcher has not reviewed them. S_loc and S_dig are the location and digit
selectivities of §1.9; "slow" is the feature held constant by the sequence. Judged by
`mnist_figures.py` from `results.npz` and logged as `verdict/<id>`.

| ID | Claim | Supported if | Falsified if |
|---|---|---|---|
| **M1** | LPL becomes selective to whichever feature is slow | in every seed and both sequences: S_slow ≥ 2 × S_fast **and** S_slow ≥ Random's selectivity to the same feature (same seed) + 0.1 | any seed or sequence fails either bound |
| **M2a** | Without the predictive term (Pred. off) the learned feature does not depend on the sequence | seed-mean S_loc and seed-mean S_dig each differ by ≤ 0.1 between the two sequences, **and** the feature with the larger seed-mean selectivity is the same in both sequences | either part fails |
| **M2b** | Same for Oja's rule | as M2a, for Oja | as M2a |

Descriptive, no verdict: `|mean_b y|` over training (LPL should not collapse), the weight maps,
and the values next to the notebook's figure. M2 tests a "no difference" claim, so a pass
means "no shift larger than 0.1 at n = 4", not proof of equality.

## 3. Compute budget

| Item | Where | Budget | Basis |
|---|---|---|---|
| Toy, all 3 530 runs | laptop (RTX 4060 or CPU) | ≤ 2 h wall | unmeasured; r0008 times it. If it exceeds 2 h, ask before cutting anything |
| Conv smoke / timing (r0010) | HPC `4g.40gb` | ≤ 4 slice-h | 1–2 epochs per condition type, fp32 vs bf16 check |
| **Conv production: 18 runs** (6 trained conditions × 3 seeds) | HPC `4g.40gb` | **≤ 40 slice-h**, i.e. ≤ 2.2 slice-h per run including in-run monitoring and final evaluation | researcher's ~48 slice-h |
| Random-init and pixel probes, reruns of crashed jobs | HPC or laptop | ≤ 4 slice-h | reserve |
| **Total HPC** | | **48 slice-h** | |
| End-to-end and contrastive (§1.6, added 2026-12-08): 12 runs | HF Jobs H200, as D-C2 | to be approved by the researcher after a 2-epoch smoke run | 3 conditions × 4 seeds × 800 epochs |
| STDP protocols (§1.7, added 2026-12-08): 240 simulations | HPC `stud`, CPU only | 1 job, 4 CPUs, ≤ 1 h | 80 grid points × 3 seeds, one neuron, 200 s simulated each |
| 3D Shapes (§1.8, added 2026-12-09): 8 trained runs + 4 random-init | HPC GPU slice | **to be measured on a smoke run and approved by the researcher before launch** | 2 trained conditions × 4 seeds × 78 000 steps at batch 1 024 and 64 × 64 px (≈ 10 × the pixels-times-steps of one 800-epoch CIFAR-10 run); the dataset held as float32 takes ≈ 24 GB of host memory, as in the authors' data module |
| MNIST toy digits (§1.9, added 2026-12-09): 28 runs | HPC `stud` CPU or laptop | 1 job, 2 CPUs, 4 GB, ≤ 30 min | 4 seeds × (2 sequences × 3 rules + random), 1 000 steps of a 3 136-weight neuron |

**How r0010 fixes E.** Measure `t_epoch` (training + amortised monitoring) on a `4g.40gb` slice
at batch 1 024 pairs, then set `E = min(800, floor(2.0 h / t_epoch))` (0.2 h per run kept for
the final 8-block evaluation and start-up). E is rounded down to a multiple of 25 and written
into this plan's deviation D-C2 and the frozen config before any production run. If **E < 100**,
or batch 1 024 does not fit on the slice, stop and ask the researcher rather than shrinking the
network, batch or seeds.

**HPC facts** (read-only probe, 2026-11-28): Slurm partition `stud`, MIG slices
`4g.40gb` / `3g.40gb` / one `7g.80gb` (80 GB data-centre GPU; model not visible from the login
node), student QoS = at most 2 GPUs and 2 running jobs (4 submitted), 12 CPUs per user, 24 h
wall limit; CUDA modules 12.1–12.8; no `uv` installed; BeeGFS scratch. So at most 2 runs execute
at once: 18 runs × ≤ 2.2 h / 2 ≈ 20 h of wall time plus queue waits. Jobs request
`gpu:4g.40gb` explicitly, so all runs see the same hardware; 6 CPUs per job (two jobs share the
12-CPU cap). r0010 must check whether CPU augmentation with 6 workers keeps the GPU busy; moving
the same augmentations to the GPU is allowed only if their distributions match the CPU
pipeline (recorded as a decision).

**Not yet set up:** the HPC is not an rlab target (`~/.config/rlab/targets.toml` does not
exist), and `uv` must be installed in user space there. Configuring the target is a remote
action and needs the researcher's approval; no card owns it yet. It must happen before r0010.

**Precision:** the paper's code trains in fp32 (Lightning default). r0010 may switch the conv
layers to bf16 autocast only if a short fp32-vs-bf16 comparison shows matching loss curves;
the variance, log and covariance terms always run in fp32.

---

## 4. Deviations from the paper and its code

### 4.1 Scope and budget (decided by the researcher)

| ID | Paper / code | This reproduction | Expected effect |
|---|---|---|---|
| D-S1 | STL-10 (Fig. 3, Table 1) and CIFAR-10 (ED Fig. 9) | CIFAR-10 only | STL-10 numbers are not reproduced |
| D-S2 | Layer-local and end-to-end | layer-local for all conditions; **end-to-end LPL added 2026-12-08** (§1.6, E1). End-to-end ablations not run | the 11-point end-to-end gain is tested for full LPL only, as the paper reports it |
| D-S3 | Baselines: negative-sample (contrastive), supervised (layer-local and end-to-end), pixels | supervised layer-local and pixels, **random-init frozen net added**; **end-to-end supervised and layer-local negative-sample added 2026-12-08** (§1.6, E2–E3). End-to-end negative-sample not run | no end-to-end contrastive comparison (76.5) |
| D-S4 | n = 4 seeds (conv) | **Resolved 2026-12-06: n = 4** (seed 3 added after the 3-seed results; all four reported) | none; the pre-registered criteria were judged on seeds 0-2 first, and are re-checked on all four |
| D-S5 | Hardware: Quadro RTX 5000 / V100 / A100 | seeds 0-2: H200 (HF Jobs); seed 3: MIG `4g.40gb` slice of an A100 80GB (HPC) | none expected beyond nondeterminism |
| D-S6 | IT swap, SNN, STDP protocols, 3D Shapes, Supp. S3/S4 | **IT swap and SNN added 2026-12-06** (§1.4, §1.5); **STDP protocols added 2026-12-08** (§1.7); **3D Shapes specified 2026-12-09** (§1.8, D1–D3); **Supp. S4 (MNIST toy digits) added 2026-12-09** (§1.9, M1–M2); Supp. S3 not run | talk background only for S3 |
| D-W1 | Swap network pretrained on STL-10 (96 px), canvas 13·96 × 96 | CIFAR-10 (32 px), canvas 13·32 × 32 | different features and image size; the 13 × 1 output map is the same |
| D-W2 | Swap: number of pairs, exposure batch, dense-layer stage-2 optimiser, canvas value, slot positions, P/N per position, normalisation of S | not stated in the paper; fixed in §1.4 before running | unknown; the paper calls its own match qualitative |
| D-W3 | Fine-tuning lr 1e-7 is "≈100×" the end of the cosine (4e-9) | lr 1e-7 as stated; our cosine ends at 1e-6 (D-C6), so 1e-7 is 10× *below* our final rate | conv layers barely move; the dense layer (SGD 0.02) carries the effect in both |

### 4.2 Training budget (fixed by r0010)

| ID | Paper / code | This reproduction |
|---|---|---|
| **D-C2** | 800 epochs (~32 000 steps at 40 steps/epoch) | **Resolved 2026-12-05: E = 800**, as in the paper, on Hugging Face Jobs H200 GPUs instead of the HPC slices (decision log). No deviation remains |

### 4.3 Method choices where paper and code disagree (code followed unless stated)

| ID | Paper | Code | Ours | Why |
|---|---|---|---|---|
| D-C1 | Eq. 4: stop-gradient on z(t−Δt) | symmetric `mse(z1, z2)`, gradient into both views | **code** (conv net); the toy keeps the SG, as its notebook does | the published conv numbers come from the symmetric form; the two views are exchangeable |
| D-C3 | Eq. 6/7 decorrelation (wrong, per erratum) | mean squared off-diagonal covariance | **code / erratum** | official erratum |
| D-C4 | ½ factors, 1/(2M) | no ½; Hebb and decorr averaged over the two views | **code** | reported results use the code's scaling |
| D-C5 | ε = 1e-6 | 1e-4 (net), 1e-8 (toy) | **code** | as above |
| D-C6 | lr cosine to 0 | 10-epoch warmup from 0, cosine to 1e-6 | **code** (over E epochs) | as above |
| D-C7 | Eq. 8 decay "− η_w ΣW²" (sign typo) | + decay | **code** | the printed sign would make weights grow |
| D-C8 | augmentations: crop, blur, jitter, flip | + RandomGrayscale(0.2) | **code** | as above |
| D-C9 | activity on the "validation set"; PR split unnamed | activity and PR on the **test** set | **both; the test-set values (as the code that drew ED 9c-d) are the ones compared with the paper** (changed 2026-12-06) | measured once from the final networks, after training; PR per batch of 256 as in the code |
| D-C10 | – | online probe scored on the **test** set every epoch | monitoring probe on the 8k/2k **validation** split only | never look at test to choose anything |
| D-C11 | – | Hebb. off PR NaN plotted as 0 | reported as undefined | NaN is not 0 |
| D-C12 | ED 9a pixel line ≈ 0.36 | notebook hard-codes 0.32 | our measured pixel probe next to Table 1's 0.359 | the 0.32 is the STL-10 value |
| D-C13 | ED 8a/8b caption: ± SEM | plots ± 1 s.d. | **code** (± 1 s.d.), labelled | the published curves show s.d. |
| D-C14 | "ten random seeds" (toy) | 10 unseeded repetitions | 10 explicit seeds (0–9) | original seeds are unavailable; we record ours |
| D-C15 | conv error bars ± s.e.m. (n = 4) | – | tables: mean ± s.e.m. (n = 4) as the paper, with s.d. and min-max; figures show every seed | matches the paper's error bars |

### 4.4 Software and data handling

| ID | Code | Ours | Expected effect |
|---|---|---|---|
| D-E1 | PyTorch 1.11, Lightning 1.6.1, pl_bolts 0.5.0, Python 3.8 | PyTorch 2.14.1+cu126, plain PyTorch loops, Python 3.12; pl_bolts pieces (split, normalisation, LR schedule, logistic regression) re-implemented to match their 0.5.0 source | small numerical differences |
| D-E2 | `random_split` seed 42 inside pl_bolts | our own seeded 40k/10k split (seed 42) | the image indices may not equal the paper's; the split sizes do |
| D-E3 | Gaussian blur via cv2 | torchvision `GaussianBlur` with the same kernel size and σ range | small differences in blurred pixels |
| D-E4 | – | 8k/2k sub-split of validation for monitoring | none on the final numbers (the final probe uses all 10k) |
| D-E5 | fp32 | fp32, or bf16 autocast for convs if r0010 shows no difference | none expected; recorded either way |
| D-E6 | – | 22 data-loader workers on the H200 jobs instead of the config's 6 (`LPL_NUM_WORKERS`) | none on the distribution of augmentations; the realised random draws differ |
| D-E7 | Quadro RTX 5000 / V100 / A100 | NVIDIA H200 (HF Jobs), TF32 convolutions as PyTorch's cuDNN default | none expected beyond nondeterminism |

Any further deviation found during implementation is added here and to the decision log
before the affected run starts.

---

### 4.5 Spiking network (added 2026-12-06)

- **D-K1:** the authors' released code is run as it is; where it differs from Methods eq. (18)
  (the erratum's five points: transmitter-triggered term inside the filter, filter amplitudes,
  and the others listed there) the code is followed, as for the deep networks.
- **D-K2:** four seeds (123–126) instead of the paper's single seed 123, to state every claim
  per seed. The paper's Fig. 5 statistics are over the 100 neurons of one run.
- **D-K3:** Boost 1.74 and OpenMPI 5.0.9 with GCC 11.5 (the paper does not give its versions);
  one MPI rank per run.
- **D-K4:** figures are redrawn from the same quantities with this project's plotting code, not
  with the authors' notebook. Fig. 6 and ED Fig. 7 (STDP protocols), first left out, are
  reproduced since 2026-12-08 as experiment `stdp` (§1.7, deviations D-P1–D-P5 in §4.7).
- **D-K5** (added before any simulation, when the build showed it): the authors' script for
  the excitatory → inhibitory connectivity (`mk_local_inh_connectivity.py`) draws it without a
  seed, so the matrix behind the paper's figure cannot be regenerated. It is drawn once here
  with NumPy seed 0 and shared by all 20 runs, as are the input rate signals (`mk_rates.py`,
  the authors' seed 42). The seeds 123–126 therefore vary the simulator's randomness (initial
  weights, sparse connectivity, Poisson spikes), not the input signals or this matrix. The
  files' hashes are in each run's `simulator.sha256.json`.
- **D-K6** (added before any simulation): Auryn at the pinned commit does not compile with
  the HPC's OpenMPI 5, which has no MPI C++ bindings. Two lines in `SyncBuffer.cpp`, both in
  error paths, are changed from `MPI::COMM_WORLD.Abort(-1)` to `MPI_Abort(MPI_COMM_WORLD, -1)`.
  Auryn's library is compiled directly with its CMake release flags, because its CMake build
  asks for Boost parts only its examples and tests use. Boost is 1.74. The authors' own
  simulation code (`sim_lpl_spiking.cpp`, `LPLConnection`) is unchanged.
- **D-K7** (added 2026-12-06, after the 30-second smoke run and before any full run): the
  simulator is built and run with the HPC's Intel MPI 2021.8 instead of OpenMPI 5, whose
  module cannot start programs on the nodes (missing `libhcoll` and others). Each run is one
  process, so no messages are exchanged. The authors' simulator also primes the network for
  `3 × tau_mean` simulated seconds before the 100 000 s; that is their code, unchanged, and
  the analysis window is still the last 100 s.

### 4.6 Swap, second protocol (post hoc): the authors' notebook, then STL-10

Written 2026-12-06, after the pre-registered CIFAR-10 swap run (W1, W4 falsified) and the
post-hoc dense-stage diagnostics 1 and 2, and before any run of this protocol. Those verdicts
stay as recorded; everything in this section is post hoc.

Reason: stages 2 and 3 of §1.4 were built from the Methods text. The authors' repository holds
the notebook that produced Fig. 4 (`notebooks/4 - Comparison to experimental data.ipynb`,
official commit `0210f55`), and it differs: a dense layer with bias trained with Adam (1e-3,
weight decay 1.5e-6) on 128 pairs per step for 10 epochs, two different augmented views each
at a random one of the three positions, one fixed batch of 48 images for the 400 exposures
(8 P and 8 N for each swap position, 8 + 8 controls), a loss built over all image groups at
once, and P/N fixed from the centre response. The diagnostics pointed at the dense stage.

Runs, in this order:
1. `config-notebook.yaml`: the notebook protocol on the existing CIFAR-10 networks (seeds 0–3).
2. `pretrain-stl10.yaml` then `config-stl10.yaml`: the paper's own setup, STL-10 at 96 px,
   800 epochs, the authors' command line (`--dataset stl10 --no_biases`), seeds 0–3 (the
   researcher's choice of 2026-12-06: "Full paper setup on HPC").

Criteria: W1–W4 of §2.3, unchanged cutoffs, read with the notebook's P/N convention; the
project's convention is logged next to it. Both runs are reported whatever they show. If the
CIFAR-10 notebook run meets W1–W4, the earlier miss is attributed to this project's reading of
the Methods, not to the dataset; if only the STL-10 run does, to the dataset and image size;
if neither does, the swap effect's size is not reproduced here.

Remaining differences from the notebook are listed in `swap/stl10-setup.md` (images from the
validation split instead of the test loader, four networks instead of one, torchvision blur).

### 4.7 STDP protocols (added 2026-12-08, before any run)

- **D-P1:** the authors' `sweep_stdp*.sh` / `run_stdp*.sh` are not executed; `stdp/run.sh`
  runs the same `mk_spikes.py` and `sim_lpl_stdp_protocol` with the same flags, one working
  folder per run (so parallel runs never share `spikes.ras`), writing into the run folder
  instead of `~/data/lpl/stdp`. The simulator is built with the `build_simulator.sh` toolchain
  (Intel MPI, Boost 1.74, Auryn `36b3c197` with the D-K6 change). The authors' flag spellings
  `--prime` and `--sparsenes` are kept; Boost's option parser resolves them as unambiguous
  prefixes of `--primetime` and `--sparseness`.
- **D-P2:** the first loop of `sweep_stdp.sh` is the `frequency` grid's mean-20 row with the
  same flags; it is run once, not twice.
- **D-P3:** seeds 124 and 125 are added to the authors' implicit 123.
- **D-P4:** Δw is reported relative to the initial weight 0.5, as the researcher asked; the
  paper's axis is ΔW. Signs, and so S1–S3, do not depend on the choice; the CSVs carry both.
- **D-P5** (observation, code unchanged): `sim_lpl_stdp_protocol.cpp` parses `--tau_sigma2 20`
  but does not pass it to `LPLConnection`, which therefore keeps its default of 300 s. Our runs
  pass the flag as the authors did and inherit the same behaviour.

### 4.8 3D Shapes (added 2026-12-09, before any run)

- **D-H1 (budget, open):** the notebook trains for `--max_epochs 400` (999 steps per epoch,
  ≈ 400 000 steps); the brief sets **78 epochs (≈ 78 000 steps, Table S3)**. Which of the two
  produced the published figures is not settled here. The researcher confirms the budget before
  launch; a miss at 78 epochs is reported as "not reproduced at 78 epochs", without claiming
  the budget as its cause.
- **D-H2:** n = 4 seeds (0–3); the notebook evaluates one network per condition and reports the
  s.d. over its 10 evaluation repetitions, not over seeds.
- **D-H3 (data hygiene):** the authors standardise pixels with the per-channel mean and s.d. of
  all 480 000 images, held-out trajectories included. These are label-free pixel statistics and
  the held-out split is over trajectory blocks, not images (every image can occur in training
  trajectories), so the code is followed and the overlap is stated with the results.
- **D-H4:** the shape readout (10-fold CV logistic regression) is not in the notebook; it is
  this plan's operationalisation of the paper's "object classification" claim.
- **D-H5:** D3's Spearman correlation between RSMs and transition matrices is this plan's
  quantification; the paper compares them by eye.
- **D-H6:** the notebook titles itself "Extended Data Figures 5 and 6"; this plan follows the
  published ED Figs 4–5 numbering.

### 4.9 MNIST toy digits (added 2026-12-09, before any run)

- **D-M1:** 4 explicit seeds (0–3) instead of the notebook's 10 unseeded repetitions. Error
  bars: mean ± s.e.m. with ddof = 1 (the notebook uses `np.std` with ddof = 0 over 10), every
  seed drawn.
- **D-M2:** images come from torchvision's MNIST training file in file order. The notebook takes
  the first and last 1 000 of each class from pl_bolts' `MNISTDataModule` training loader (55 000
  images after its seeded 5 000-image validation split), so the particular images differ; counts,
  classes, scaling and train/test disjointness are the same.
- **D-M3:** the notebook calls `digit_sequence(batch, loc_labels)`, so the class each chain
  keeps is its initial random *location* label, not the class of its first digit. Both are
  random 0/1 per chain; the code here keeps the first digit's class, which differs only in the
  first transition of 1 000.
- **D-M4:** within a seed every condition starts from the same weights and sees the same frames
  (the notebook's runs are independent draws), so the conditions are compared pairwise.
- **D-M5:** Oja's input centre is the mean of 2 000 random canvases drawn per run from that
  run's generator; the notebook draws it once per session. Centring shifts every output by the
  same constant, so selectivity does not depend on it.
- **D-M6:** the notebook names its panel "Figure S2"; the brief and this plan call the
  experiment Supp. Note S4. The figure is the same.

## 5. Order of work and freeze points

1. r0006 (split, transforms) → r0007 (loss, tests) → r0008 (toy loop) → r0009 (VGG-11, probes).
2. HPC rlab target and `uv` install (needs the researcher's approval; not yet a card).
3. r0010: smoke runs and timing on `4g.40gb`; fix E and precision; record them in D-C2/D-E5.
4. Pre-registration freezes hypotheses (§2), configs and `run.sh`. After that, changes go
   through the researcher.
5. r0011 toy runs; r0012–r0014 conv runs, all seeds reported, including failures.
6. r0015/r0016 figures; the test-set probe runs **once** in r0016; r0017 writes results against
   §2, including the criteria that fail.
