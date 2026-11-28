# Halvagal & Zenke (2023): reading notes for the reproduction

**Paper.** M. S. Halvagal and F. Zenke, "The combination of Hebbian and predictive plasticity learns
invariant object representations in deep sensory networks", *Nature Neuroscience* 26, 1906–1915
(2023). doi:10.1038/s41593-023-01460-y. Received 25 Jul 2022, accepted 8 Sep 2023, published
12 Oct 2023. Open access (CC-BY).

## Sources read (2026-11-27; re-fetched and re-checked 2026-11-28)

**All cited sources are stored, with checksums, in
[`halvagal-zenke-2023-sources/`](halvagal-zenke-2023-sources/).** The folder holds:
- the three PDFs;
- the official code and notebooks at the exact commit;
- the lightning-bolts 0.5.0 files the code depends on;
- text extracts;
- 600 dpi figure renders;
- pixel-digitized curve values.

[`EVIDENCE.md`](halvagal-zenke-2023-sources/EVIDENCE.md) maps every checkable claim in these
notes to a file and line, notebook cell or digitized reading. `tools/rebuild_evidence.sh`
regenerates all renders and readings from the stored PDF after verifying `MANIFEST.sha256`.

| Source | Where | What it has |
|---|---|---|
| Nature Neuroscience article (main text, Methods, ED Figs 1–10) | https://www.nature.com/articles/s41593-023-01460-y. Stored as `pdf/nature-neuroscience-2023.pdf`: 29 pp. per `pdfinfo` (article and ED figures pp. 1–26, Reporting Summary pp. 27–29); `file` reports 26 from the original header | Final equations, Table 1, Figs 1–6, ED Figs 1–10 |
| Supplementary Information | `41593_2023_1460_MOESM1_ESM.pdf` on static-content.springer.com. Stored as `pdf/supplementary-information.pdf`: 14 pp. per `pdfinfo` (`file`: 6) | Tables S1–S5 (baselines, ablations, **hyperparameters**), Supp. Notes S1–S5 (derivation, Oja link, variance-modulation, digit task, **VGG-11 printout**) |
| bioRxiv preprint v3 | doi:10.1101/2022.03.17.484712, posted 15 Mar 2023 (39 pp. per `pdfinfo`, CC-BY 4.0) | **The text is not identical to the journal version.** The abstract, for example, is worded differently. I checked only the items below against the journal; they match: Table 1 (all four LPL values and both pixel values), the 63.2 ± 0.3% and 27.0 ± 0.2% STL-10 values in the text, λ1 = 1, ε = 10⁻⁶, VGG-11, 800 epochs, and the reference to Table S3. The ED figure numbering differs: the CIFAR-10 figure is **ED Fig. 11** in the preprint and **ED Fig. 9** in the journal. The preprint PDF does not include the Supplementary Information. |
| **Official code** | https://github.com/fmi-basel/latent-predictive-learning, MIT licence, HEAD `0210f55d72f1` (14 Jan 2025) | PyTorch 1.11 + Lightning 1.6.1 + lightning-bolts 0.5.0. `lpl_main.py`, `models/module.py` (losses), `models/encoders.py` (VGG-11), `datasets/simclr_transforms.py`, `eval.py`, notebooks `2 - Toy 2D.ipynb` (Fig. 2) and `3 - Deep nets.ipynb` (Fig. 3 / ED Fig. 9), **`erratum/erratum.md`** |
| lightning-bolts 0.5.0 source (pinned in the repo's `requirements.txt`) | github.com/Lightning-Universe/lightning-bolts, tag 0.5.0 | Defaults the code relies on: CIFAR-10 `val_split=0.2`, `cifar10_normalization`, `LogisticRegression` (Adam, no L1/L2), `LinearWarmupCosineAnnealingLR` |

Course brief: the course PDF attached to the card, which lists this paper among the
project choices. The paper is the source of truth for what is *claimed*. The code is the source
of truth for what was *run*. They differ in several places, listed in
[Paper vs. code discrepancies](#paper-vs-code-discrepancies).

---

## 1. The LPL rule

### 1.1 Continuous-time single-neuron form (Eq. 1)

    dW_j/dt = η x_j(t) f'(a(t)) [ −dz/dt  +  (λ / σ_z²(t)) (z(t) − z̄(t)) ]
                                   predictive      Hebbian (variance-modulated)

- z = f(a), a = Σ_k W_k x_k. z̄(t) is a running mean of z. σ_z²(t) is an online estimate of
  the postsynaptic variance.
- Rearranged as BCM with a sliding threshold (Eq. 2):
  `dW_j/dt = ηλ x_j f'(a)/σ_z² · ( z − Θ(t) )`, where `Θ(t) = z̄ + (σ_z²/λ) dz/dt`. The
  threshold is linear in z̄ (BCM's is supralinear), shifted by the rate of change dz/dt, and
  the whole Hebbian term is scaled by 1/σ_z² (metaplasticity).

### 1.2 Objective form used in all simulations (Methods Eqs 3–7)

`L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr`, plus weight decay. The layer has N inputs and M
outputs and is trained on mini-batches of B pairs of consecutive stimuli. dz/dt is approximated
by the finite difference z(t) − z(t−Δt). Only one transition enters, so a batch of B
(t−Δt, t) **pairs** stands in for a long sequence.

**Predictive term (Eq. 4)**, with the stop-gradient on the past:

    L_pred(t) = 1/(2MB) Σ_b Σ_i ( z_i^b(t) − SG(z_i^b(t−Δt)) )²

SG means no gradient flows into the past activity, so there is no backpropagation through time.

**Hebbian term (Eq. 5)**, the negative log variance per unit:

    L_Hebb(t) = (1/M) Σ_i −log σ_i²(t)          (the SI writes 1/(2M); constant factor only)
    z̄_i = SG( (1/B) Σ_b z_i^b ),   σ_i² = 1/(B−1) Σ_b (z_i^b − z̄_i)²

No gradient flows through the mean (SG). Mean and variance are estimated **within the
mini-batch**. Using stale estimates from the previous batch costs accuracy (Table S2).

**Decorrelation term.** This is used in all non-spiking *network* simulations and is not used in
the single neuron. The **corrected** form from the official erratum, which is what the code
computes, is the mean of the squared off-diagonal covariance:

    C_ik = 1/(B−1) Σ_b (z_i^b − z̄_i)(z_k^b − z̄_k)
    L_decorr = 1/(M² − M) Σ_i Σ_{k≠i} C_ik²

The printed Eq. 6, and the gradients derived from it in Eq. 7 and SI Eqs 3–4, are wrong
(Σ_b of products of squares). See the erratum. The corrected gradient term in the rule is
`−λ2 β Σ_{k≠i} (z_k^b − z̄_k) C_ik`.

**Full rule (Eq. 7, corrected).** This is the negative gradient plus decay:

    ΔW_ij = η/(MB) Σ_b [ −(z_i^b − z_i^b(t−Δt)) + λ1 (α/σ_i²)(z_i^b − z̄_i)
                         − λ2 β Σ_{k≠i}(z_k^b − z̄_k) C_ik ] f'(a_i^b) x_j^b  − η η_w W_ij

**Normalising constants α and β.** These pull the per-term constants out so that every term
shares the common prefactor η/(MB). For the objective as displayed above:

    α = 2B/(B−1)               β = 4B/((B−1)(M−1))

Derivation:
- **α:** `∂L_Hebb/∂W_ij = −(1/M)(1/σ_i²)·(2/(B−1)) Σ_b (z_i^b − z̄_i) f' x_j`. Writing this as
  `(1/(MB)) Σ_b (α/σ_i²)(…)` gives α = 2B/(B−1).
- **β:** `∂L_decorr/∂W_ij = 4/((B−1)(M²−M)) Σ_b f' x_j Σ_{k≠i}(z_k^b − z̄_k) C_ik`. This matches
  the erratum's corrected gradient. The factor 4 comes from 2 for the square times 2 because
  C_ik = C_ki. Writing it as `(1/(MB)) Σ_b β Σ_{k≠i}(…)` gives β = 4B/((B−1)(M−1)).

Other normalisations give different constants:
- The SI writes L_Hebb with 1/(2M) and uses the printed (erroneous) decorrelation loss with
  1/(2(B−1)(M²−M)). It states **α = B/(B−1)** and **β = B/((B−1)(M−1))**
  (`supplementary-information.layout.txt:279–280`; see EVIDENCE.md §2).
- These factor-of-2 and factor-of-4 differences only rescale the effective λ1 and λ2 relative to
  the predictive term.
- The published results come from the code's scaling (discrepancy 3), which matches neither form
  exactly.

The paper fixes λ1 = 1 everywhere and uses λ2 = 10 for networks.

**Implementation.** Everything is done as autograd gradient descent on the objective, not with
hand-coded ΔW (PyTorch 1.11, Lightning 1.6.1, Python 3.8).

### 1.3 Layer-local vs end-to-end

- **Layer-local** (the main bio-plausible result): L_LPL is applied at **every conv block's
  output** and the losses are summed, Σ_l L^(l). The output of each block is `.detach()`ed
  before entering the next block, so there is no backprop between layers. Inside a block, the
  gradient does flow through conv → ReLU → maxpool → GAP.
- **End-to-end:** the loss is applied only at the final output, and backprop trains all layers.
  This is an upper bound and is not bio-plausible.
- **Global average pooling (GAP):** each block's feature map is average-pooled to a C-vector
  before the loss. z is the **GAP of the post-ReLU (post-maxpool where present) activity**. GAP
  is "not strictly necessary" on CIFAR-10 (47.7% without it vs 59.4% with it) but is essential
  on STL-10 (29.2% without it).

---

## 2. Single-neuron synthetic experiment (Fig. 2, ED Fig. 8, Supp. Note S3)

### 2.1 Data (Methods; the notebook `2 - Toy 2D.ipynb` is authoritative)

- 2-D input (x, y). There are two clusters, centred at x = +1 and x = −1, with σ_x = **0.1**
  in x. The y component is N(0, σ_y²) i.i.d. at every time step.
- **Sequence:** B = 200 parallel chains, with 100 in each cluster at the start. At each step
  every chain draws a fresh, independent point **from the same cluster**. With probability P
  (ρ in ED Fig. 8) a chain jumps to the other cluster (a "crossover pair"). Fig. 2 uses P = 0.
- The slow, predictable feature is cluster identity (x). The fast feature is y, whose variance
  is set by σ_y. var(x) = 1 + σ_x² = 1.01, so in theory PC1 switches from x to y at
  **σ_y = √1.01 ≈ 1.005**. This is my derivation from the generator, not a measured panel value.
- σ_y sweep: **50 values, `torch.logspace(−2, 2, 50)`**. The grid points around 1 are σ_y ≈ 0.910
  (index 24), 1.099 (index 25) and 1.326 (index 26); no grid point lies at 1. The P sweep for
  ED Fig. 8b is `torch.linspace(0, 1, 50)`. Its points around 0.5 are 0.469, 0.490, 0.510 and
  0.531.
- **Seeds vs repetitions.**
  - The paper reports "ten random seeds" (Fig. 2 and ED Fig. 8 captions).
  - The released notebook instead runs `num_reps = 10` repetitions in a loop. It never calls
    `torch.manual_seed` or sets any other seed; a search of the notebook for "seed" finds
    nothing.
  - The original seed values are therefore **not available** from the released code, and the
    published curves cannot be regenerated bit for bit. A reproduction can match only the
    statistics over 10 repetitions, and it should set and record its own seeds.

### 2.2 Neuron and learning

- Linear neuron `z = W·x` (`nn.Linear(2, 1, bias=False)`, default PyTorch init). f is the
  identity. There is no decorrelation term (M = 1).
- Objective (Eq. 8; the printed "− η_w Σ W²" has the wrong sign, and the code *adds* the decay):

      L = MSE( z(t), SG(z(t−1)) )  −  log( σ_z²(t) + ε )  +  decay

  - Code: `nn.MSELoss()(y_next, y.detach())` is the mean over the batch with **no ½**. The
    Hebbian term is computed on `y_next` only. ε is **1e-8** in the code (the paper says 1e-6).
  - Weight decay is torch SGD `weight_decay = 0.15`, i.e. +0.15·W is added to the gradient.
- Optimiser: **plain SGD**, lr = **min(1e-2, 1e-2/σ_y)**, batch **200**, steps
  **max(10 000, 100 σ_y)**. Since σ_y ≤ 100, this is always 10 000 steps. Source: Table S3 and
  the notebook.
- Ablations:
  - "Pred. off" drops the MSE term (Hebbian + decay only).
  - "Hebb. off" drops the −log var term (predictive + decay only).
  - **Oja's rule** is a manual update, `ΔW = lr·mean_b[ z (x − z W) ] − lr·0.15·W`. It uses the
    same lr and has an extra decay.
- Supp. Note S3 / Fig. S3 variants (optional): naive variance loss −σ_z² (diverges or
  collapses), and VICReg `ReLU(1 − σ_z)` (works).

### 2.3 Metrics

- **Selectivity (Eq. 9):** `χ = |⟨z⟩_{x=+1} − ⟨z⟩_{x=−1}| / (z_max − z_min)`. It is computed
  after training on a fresh validation set of **10 000** points drawn from the same σ_y
  distribution, and the code takes its abs. The curve shows the mean over 10 repetitions (the
  paper calls them seeds; see §2.1).
- **Activity (Fig. 2c):** `mean_b |z_{t+1}|` at each training step for σ_y = 1. It is plotted
  every 100 steps as the mean over 10 repetitions.

**Error bands: caption vs. plotting code (n = 10 repetitions throughout).**

| Panel | Caption says | Notebook `2 - Toy 2D.ipynb` plots | Agree? |
|---|---|---|---|
| Fig. 2b (χ vs σ_y) | "1 s.d." | `std(dim=0)`, i.e. ±1 s.d. (cell 20) | yes |
| Fig. 2c (activity vs steps) | no band type stated | `std/sqrt(10)`, i.e. ±SEM (cell 28) | caption silent |
| ED Fig. 8a (χ vs σ_y, P = 0.2) | "averages ± SEM" | `std(dim=0)`, i.e. ±1 s.d. (cell 37) | **no** |
| ED Fig. 8b (χ vs P, σ_y = 1) | "averages xy5SEM" (typo for ± SEM) | `std(dim=0)`, i.e. ±1 s.d. (cell 34) | **no** |

With n = 10, an s.d. band is √10 ≈ 3.2× wider than an SEM band. **Proposed convention (to
confirm in r0004):** match the plotting code, since that is what the published figures show:
s.d. for Fig. 2b and ED Fig. 8a/b, SEM for Fig. 2c. Label the band type on every reproduced
panel.

### 2.4 Target numbers (digitized from the published figures; the paper gives no table)

**Sources:** the values marked **[dig]** were measured from pixels by `tools/digitize_panel.py`
on 600 dpi renders of the journal PDF. Each comes from the `digitized/*.json` file named in
EVIDENCE.md §6.
- The axes are calibrated from each panel's own tick marks.
- On clean curve segments the readings agree with published numbers to within 0.002 (see the
  check below).
- Band limits include the line's own stroke, about ±0.02.

Values marked **[vis]** are visual estimates. All targets refer to the notebook's grid points
only (§2.1). Band types follow the caption-vs-code table above.

| Panel | Condition | Value |
|---|---|---|
| Fig. 2b | LPL, all 50 σ_y points | χ = **0.708–0.742**, flat; σ_y = 100 → 0.708 [dig] |
| Fig. 2b | Pred. off, σ_y ≤ 0.910 | χ ≈ 0.72 (0.718 at σ_y = 0.910) [dig] |
| Fig. 2b | Pred. off, σ_y ≥ 1.326 | χ ≈ **0** (0.018 at 1.326, |χ| ≤ 0.02 after that) [dig] |
| Fig. 2b | Pred. off, σ_y = 1.099 | 0.29 [dig]. This reading lies **on the steep drop**, so it is imprecise. The drop happens **between the grid points 0.910 and 1.326**; there is no measurement at σ_y = 1. Oja's dashed line overlies Pred. off throughout [vis] |
| Fig. 2c | LPL, σ_y = 1 (single setting, not the sweep grid) | 0.48 at step 0, 3.37 at step 1 000, **3.42–3.45** from step 2 000 to 9 000 [dig] |
| Fig. 2c | Pred. off | saturates near 3.1, noisier [vis] |
| Fig. 2c | Hebb. off | collapses to ≈ 0 within a few hundred steps [vis] |
| ED Fig. 8a | LPL, P = 0.2, **plateau**, σ_y ≤ 22.2 (indices 0–41) | χ = **0.720–0.738** [dig] |
| ED Fig. 8a | LPL, P = 0.2, **high-noise decline**, σ_y = 26.8 … 82.9 | irregular, not monotonic: 0.699, **0.625** (σ_y = 32.4; band 0.35–0.86), 0.706, 0.666, 0.681, 0.699, 0.666 [dig] |
| ED Fig. 8a | LPL, P = 0.2, **endpoint** σ_y = 100 | **0.592**, band 0.37–0.78 [dig]. The band is ±1 s.d. in the code but "± SEM" in the caption |
| ED Fig. 8a | Pred. off, P = 0.2 | 0.697 at σ_y = 0.910; 0.39 at 1.099 (on the steep drop, imprecise); 0.005 at 1.326 [dig] |
| ED Fig. 8b | LPL, σ_y = 1, P sweep | 0.72–0.73 for P ≤ 0.469; then 0.58 at P = 0.490 and 0.22 at 0.510 (both on the steep drop, imprecise); 0.026 at 0.531; ≤ 0.006 for P ≥ 0.551 [dig]. The drop happens **between P = 0.469 and 0.531** |

**Interpreting ED Fig. 8a.** At P = 0.2, LPL keeps cluster selectivity over 42 of the 50 σ_y
values. It **partly loses it at the highest noise levels**: the mean falls to 0.59–0.71 and the
spread across repetitions grows. Judge a reproduction against the plateau, the decline and the
endpoint separately, not against a flat 0.73.

**Corrections from my earlier visual read-offs (check 002 round):**
- ED Fig. 8a: first dip was given as "≈ 0.59" and is actually 0.625; the endpoint was given as
  "≈ 0.57" and is actually 0.592.
- ED Fig. 8b: was given as "0.73 up to P = 0.490" and is actually 0.72 only up to P = 0.469.
- Fig. 2b: the drop was given as "between 0.910 and 1.099" and actually ends at 1.326.

**Sanity checks I derived; neither is stated in the paper:**

- χ = 0.73 is the *ceiling*, not a shortfall. With W ∥ x, the cluster means are ±1 and the
  range over 10 000 points is about 2 + 2·0.1·3.9 ≈ 2.78, so χ ≈ 2/2.78 ≈ 0.72.
- **Fixed point of the LPL weight (σ_y = 1, code's scaling).** The gradient on w_x has three
  parts:
  - prediction: 2σ_x² w = 0.02 w
  - decay: 0.15 w
  - Hebbian: −2/w

  Setting them to balance gives `w_x* = sqrt(2 / (2σ_x² + η_w)) = sqrt(2/0.17) ≈ 3.43`. This
  gives mean |z| ≈ 3.4, which matches the digitized Fig. 2c plateau of 3.42–3.45.

---

## 3. Deep conv net (Fig. 3 on STL-10; ED Fig. 9 on CIFAR-10)

### 3.1 Architecture (Supp. Note S5; `models/encoders.py`)

These are the VGG-11 **conv layers only**. There are 8 blocks, each `Conv3×3(pad 1, stride 1,
bias) → ReLU → [MaxPool 2×2]`. There is **no batch norm, no dropout and no FC layers**.

| Block | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Channels | 64 | 128 | 256 | 256 | 512 | 512 | 512 | 512 |
| MaxPool | ✓ | ✓ | – | ✓ | – | ✓ | – | ✓ |
| Map size (CIFAR 32²) | 16 | 8 | 8 | 4 | 4 | 2 | 2 | 1 |

- Each block's `AdaptiveAvgPool2d(1)` gives z^(l) ∈ R^{C_l}, and the loss is applied there.
  The representation dimension is therefore M = 64 … 512 per layer.
- About 9.2 M conv parameters. Default PyTorch init.
- Weight decay is not applied to biases (the code's param groups skip `bias`).

### 3.2 Data and augmentation (Methods; `simclr_transforms.py`, `lpl_main.py`)

- **Datasets:** STL-10 (96×96; pretraining on the unlabeled split) and **CIFAR-10** (32×32).
- CIFAR-10 uses pl_bolts 0.5.0 `CIFAR10DataModule`. Its default `val_split=0.2` is a fraction,
  verified in the 0.5.0 source, so the split is a seeded random split (seed 42) of the 50k train
  set into **40 000 pretraining / 10 000 validation** images. 40 000/1024 → 40 steps × 800 =
  32 000 steps, which is consistent with Table S3's "~35 000".
- STL-10 pretrains on the unlabeled split minus 5 000 held out, so 95 000 images. That gives
  93 steps × 800 = 74 400 steps vs "~78 000" in Table S3.
- `lpl_main.py` sets validation for STL-10 to `train_dataloader_labeled` (4 500 labelled
  images). For CIFAR-10 it is the 10k split above.
- **"Consecutive" inputs** are two independent SimCLR augmentations of the same image
  (Chen et al. 2020). `lpl_main.py` builds the transform with `H = data_module.size()[1]`, the
  dataset's native height. Pipeline per view:
  1. `RandomResizedCrop(H)` (default scale (0.08, 1), ratio (3/4, 4/3))
  2. `RandomHorizontalFlip(0.5)`
  3. `RandomApply(ColorJitter(0.8, 0.8, 0.8, 0.2), p=0.8)`
  4. `RandomGrayscale(0.2)`
  5. Gaussian blur, p = 0.5: kernel `int(0.1·H)` forced odd, σ ~ U(0.1, 2), cv2
  6. `ToTensor`
  7. Normalise with the per-channel dataset mean/std (pl_bolts `cifar10_normalization`, mean =
     (125.3, 123.0, 113.9)/255, std = (63.0, 62.1, 66.7)/255; `stl10_normalization` for STL-10)
- Grayscale appears in the code but not in the Methods sentence ("crops, blurring, colour jitter,
  flips").
- **Sizes by dataset:**

  | Condition | Native size | Train crop H | Blur kernel | Eval transform (probe and metrics) |
  |---|---|---|---|---|
  | **CIFAR-10** | 32×32 | 32 | 3 | `Resize(35) → CenterCrop(32)` |
  | **STL-10 (standard; Fig. 3, Table 1)** | 96×96 | **96** | 9 | `Resize(105) → CenterCrop(96)` |
  | STL-10 downsampled (**separate condition**, `--downsample_images`; Table S2 row "without GAP, downsampled", 45.3%) | 96×96 → `Resize(32)` first | 32 | 3 | `Resize(32)`, then `Resize(35) → CenterCrop(32)` |

  The 32-pixel STL-10 setting appears only as that Table S2 ablation. Fig. 3 and Table 1 use
  96-pixel inputs.

### 3.3 Optimiser and hyperparameters (Table S3, "Network simulations"; code defaults)

| Item | Paper | Code (`lpl_main.py`/`module.py`) |
|---|---|---|
| λ1 (Hebbian, `push_coeff`) | 1 | 1.0 |
| λ2 (decorrelation, `decorr_coeff`) | 10 | 10.0 |
| Predictive coeff (`pull_coeff`) | 1 (implicit) | 1.0 |
| Optimiser | Adam, default betas | Adam(β = 0.9, 0.999) |
| Learning rate | 1e-3, cosine to zero | 1e-3, **10-epoch linear warmup from 0**, cosine to `eta_min = 1e-6` (pl_bolts `LinearWarmupCosineAnnealingLR`, stepped per epoch) |
| Weight decay η_w | 1.5e-6 | 1.5e-6 as Adam L2 (coupled), not applied to biases |
| Batch size B | 1024 | 1024 pairs (2 048 images per step) |
| Epochs / steps | 800 epochs; ~35 000 steps CIFAR-10, ~78 000 STL-10 | `max_epochs = 800` |
| Variance ε | 1e-6 stated for the single neuron | **1e-4** in `hebbian_loss` |
| Seeds | n = 4 | default `--random_seed 24` |
| Hardware | Quadro RTX 5000, V100, A100 | – |

Ablation flags: `--pull_coeff 0` (Pred. off), `--push_coeff 0` (Hebb. off),
`--decorr_coeff 0` (Decorr. off), `--shuffle_positives` (LPL shuffled: view 2 is permuted
within the batch, so pairs are unrelated images), `--train_end_to_end`.

### 3.4 Evaluation protocol (Methods; `lpl_main.py` + `callbacks/ssl_callbacks.py`; `eval.py`)

The official code has **two** readout paths, and both touch the test labels.

**(a) Online readout during training (`SSLEvalCallback`).**
- In the default single-GPU path, `lpl_main.py:161` builds
  `SSLEvalCallback(num_epochs=20, test_dataloader=data_module.test_dataloader())`.
- Lightning runs validation every epoch (no `check_val_every_n_epoch` is set). At the end of each
  validation epoch the callback:
  - collects final-layer GAP features of the validation split (eval-transformed view),
  - fits a fresh pl_bolts `LogisticRegression` (lr 1e-3, 20 epochs, batch 512),
  - **evaluates it on the test set** and logs `Performance/linear_readout_acc` to TensorBoard.
- The test set is therefore scored repeatedly during training. With `--gpus > 1` the callback is
  disabled.
- **Unknown:** whether the authors used these online test scores to choose hyperparameters or
  stopping points. The paper does not say.
- What the code does show:
  - No `ModelCheckpoint` is configured, so Lightning 1.6's default callback keeps only the
    latest epoch's checkpoint.
  - `eval.py` loads the first `.ckpt` it finds in that directory, i.e. the final-epoch weights.
    There is no checkpoint selection by score.

**(b) Final readout after training (`eval.py`).** These are the numbers in Fig. 3 and ED Fig. 9.
- **Linear readout:** the encoder is frozen. GAP features from each layer feed a pl_bolts
  `LogisticRegression` with Adam lr 1e-3, **20 epochs**, batch 512 and no regularisation.
  - **CIFAR-10:** trained on the **10 000-image validation split** (not the 40k pretraining
    images) and tested on the 10 000 test images.
  - **STL-10:** trained on 4 500 of the 5 000 labelled train images (`train_val_split=500`) and
    tested on the 8 000 test images.
  - Pixel baseline: the same classifier on flattened normalised pixels gives **31.6% STL-10 and
    35.9% CIFAR-10**.
- **Dimensionality (Eq. 11):** participation ratio `(Σλ)²/Σλ²` of the eigenvalues of the
  centred Gram matrix of GAP features. The bar plots show the last layer.
- **Mean activity:** the mean of GAP features over all images and units, per layer.
- Error bars: **mean ± s.e.m. over n = 4 seeds**.

**Which images define the activity and dimensionality targets (Fig. 3d–e, ED Fig. 9c–d):**

| Metric | Paper (Methods, "Dimensionality and activity measures") | Code (`eval.py`, `run_eval`) |
|---|---|---|
| Mean activity | "averaged neuronal responses over all inputs in the **validation set**" | `mean_acts` from `get_representations(data_module.test_dataloader(), …)`, i.e. the **test set** |
| Dimensionality | "B input images"; no split named | `participation_ratios` from the **test set**, computed per test batch of 256 and averaged over batches, so it is bounded by 256 |

The published panels were produced by the code, so they reflect test-set images.

**Proposed for our reproduction (r0004 to confirm):**
- Compute activity and dimensionality on the **validation split**. That follows the paper's text
  and keeps test untouched until the end.
- Record this as a deviation from the code, along with the batch size used for the participation
  ratio.
- Do all interim monitoring (online probe, early checks, hyperparameter choices) on validation
  data only.
- Run the held-out test readout **once**, after model selection, for the final numbers.

### 3.5 Target numbers

**Table 1 / Table S1: linear readout accuracy, %, mean ± s.e.m. (n = 4), last layer.**

| | STL-10 layer-local | STL-10 end-to-end | CIFAR-10 layer-local | CIFAR-10 end-to-end |
|---|---|---|---|---|
| **LPL** | **63.2 ± 0.3** | 72.5 ± 0.1 | **59.4 ± 0.4** | 70.4 ± 0.2 |
| Neg. samples (contrastive) | 77.0 ± 0.2 | 81.0 ± 0.3 | 67.4 ± 0.3 | 76.5 ± 0.1 |
| Supervised | 70.8 ± 0.3 | **unresolved**: printed "77.8.5±0.3" | 81.7 ± 0.2 | 87.1 ± 0.2 |
| Pixel decoding | 31.6 | | 35.9 | |

**The supervised STL-10 end-to-end entry is unresolved.**
- The Supplementary Information prints it as "77.8.5±0.3". That is malformed, and the printed
  entry does not show which digit is wrong: it could be 77.8 or 78.5, for example.
- The bioRxiv PDF has no supplement, the paper's main text does not mention this baseline, and
  the repository has no results file for it.
- I found no independent source for the value, so it is **not** usable as a numerical target. It
  stays unresolved unless such a source turns up.

**Table S2: layer-local LPL variants, %.**

| Variant | STL-10 | CIFAR-10 |
|---|---|---|
| VGG-11 (default) | 63.2 ± 0.3 | 59.4 ± 0.4 |
| without bias terms | 58.7 | 54.6 |
| stale mean/variance (previous batch) | 59.3 ± 0.6 | 47.7 ± 0.6 |
| without GAP (loss on full feature maps) | 29.2 ± 1.8 | 47.7 ± 0.3 |
| without GAP, STL downsampled to 32² | 45.3 ± 0.5 | – |

**Text values for STL-10 (Fig. 3):**
- Pred. off: **27.0 ± 0.2%**, which is below the pixel level.
- Dimensionality: LPL **≈ 15**, Pred. off **≈ 50**, Hebb. off and Decorr. off **≈ 1**.

**ED Fig. 9 (CIFAR-10; most relevant to this project).** Each value is tagged with its source:
- **[T1]** Table 1;
- **[dig]** pixel-digitized (EVIDENCE.md §6; within ~0.002 of Table 1 at layer 8);
- **[vis]** visual estimate, ±0.01–0.02, used for the gray ablation curves and the bars, which
  were not digitized.

The paper gives no table for the per-layer values.

*Panel a: last-layer readout, layer-local / end-to-end.*

| Condition | Layer-local | End-to-end |
|---|---|---|
| LPL | 0.594 ± 0.004 [T1] | 0.704 ± 0.002 [T1] |
| Pred. off | 0.21 [vis] | 0.19 [vis] |
| Hebb. off | 0.10, chance [vis] | 0.10 [vis] |
| Decorr. off | 0.21 [vis] | 0.25, high spread across seeds [vis] |

Reference lines: pixel ≈ 0.36 as drawn in ED Fig. 9a, chance 0.10.

**The pixel reference line in the official plotting code is wrong for CIFAR-10.** The notebook
`3 - Deep nets.ipynb` defaults to `dataset = 'cifar10'` but hard-codes
`pixel_readout_acc = 0.32`. That is the STL-10 value (31.6%) rounded, and the published ED Fig. 9a
line sits at ≈ 0.36. Running the notebook as shipped on CIFAR-10 would draw the line 4 points too
low, so more layers would appear to beat pixel decoding. For our reference lines, use Table 1's
dataset-specific values: **0.359 for CIFAR-10** and **0.316 for STL-10**.

*Panel b: readout by layer (layers 1 → 8, layer-local).*

| Condition | Layers 1 → 8 |
|---|---|
| LPL | layer 1 hidden under the gray markers (≈ 0.30 [vis]), then 0.486, 0.572, 0.599, 0.614, 0.610, 0.599, 0.596 [dig]. Rises, then saturates from about layer 4 |
| LPL shuffled | 0.30, 0.43, 0.48, 0.40, 0.43, 0.40, 0.37, 0.36 [vis] |
| Pred. off | 0.30, 0.41, 0.41, 0.34, 0.32, 0.26, 0.23, 0.21 [vis]. Peaks early, then falls below the pixel level |
| Decorr. off | ≈ 0.19–0.24, flat [vis] |
| Hebb. off | ≈ 0.10, flat [vis] |

*Panel c: last-layer dimensionality [vis].* LPL ≈ 14.5, Pred. off ≈ 27, Decorr. off ≈ 1. The Hebb. off
bar is absent: dead units give NaN, which the notebook sets to 0.

*Panel d: mean activity by layer.*

| Condition | Layers 1 → 8 |
|---|---|
| LPL | 0.652, 1.524, 1.103, 0.828, 1.043, 1.279, 2.236, 2.943 [dig] |
| Pred. off | 0.65, 1.05, 0.85, 0.4, 0.9, 0.3, 0.35, 0.3 [vis] |
| Decorr. off | 3.25, 2.4, 2.5, 2.2, 2.25, 1.95, 1.8, 2.1 [vis] |
| Hebb. off | ≈ 0 at every layer, i.e. representational collapse [vis] |

**Fig. 3 (STL-10).**
- Panel b, last-layer readout (layer-local / end-to-end):
  - LPL 0.632 / 0.725 [T1]
  - Pred. off 0.270 [text] / 0.21 [vis]
  - Hebb. off 0.10 / 0.10 [vis]
  - Decorr. off 0.22 / 0.23 [vis]
- Panel c, LPL by layer: 0.315, 0.466, 0.555, 0.595, 0.620, 0.633, 0.635, 0.633 [dig]. Layer 1
  overlaps the gray markers, so 0.315 is uncertain. Pred. off peaks at about 0.42 (layer 3) and
  ends at 0.27; LPL shuffled ends at about 0.27 [vis].
- Panel d, dimensionality: LPL ≈ 15, Pred. off ≈ 47, others ≈ 1 [vis]. The text says ≈ 15 and
  ≈ 50.
- Panel e, LPL mean activity by layer: 0.646, 1.964, 1.868, 1.172, 1.541, 0.808, 1.138, 1.159
  [dig].

**Qualitative claims to reproduce (Fig. 3 / ED Fig. 9):**
1. LPL readout is far above the pixel level and rises with depth.
2. Pred. off rises in early layers, then falls below the pixel level with depth. Its
   dimensionality is *higher* than LPL's, so there is no collapse; it simply learns poor features.
3. Hebb. off: every layer goes silent (mean activity ≈ 0) and readout is at chance. This is
   **representational collapse**.
4. Decorr. off: activity stays non-zero but dimensionality ≈ 1 and readout ≈ 0.2. This is
   **dimensional collapse**.
5. LPL shuffled (temporal contiguity destroyed) behaves like Pred. off.
6. **For full LPL only,** end-to-end beats layer-local by **9.3 percentage points on STL-10**
   (72.5 vs 63.2) and **11.0 points on CIFAR-10** (70.4 vs 59.4), from Table 1. The ablations do
   *not* gain from end-to-end training. Figure read-offs, layer-local → end-to-end:

   | Ablation | STL-10 (Fig. 3b) | CIFAR-10 (ED Fig. 9a) | Effect of end-to-end |
   |---|---|---|---|
   | Pred. off | 0.27 → 0.21 | 0.21 → 0.19 | slightly lower |
   | Hebb. off | 0.10 → 0.10 | 0.10 → 0.10 | none (chance both ways) |
   | Decorr. off | 0.22 → 0.23 | 0.21 → 0.25 | about the same, high seed spread |

   A reproduction should not expect an end-to-end gain for the ablations.

---

## 4. Other parts of the paper (proposed as talk context only; scope is decided in r0004)

- **3D Shapes videos (ED Figs 4–5):** 17-frame clips with one factor changing at a time and hue
  order permuted.
  - LPL object classification is close to 100%.
  - Kim & Mnih disentanglement score: LPL 95.0 ± 0.8%, pixels 93.0 ± 0.0%.
  - The LPL RSM recovers the transition (manifold) topology. Pred. off gives a diagonal RSM.
- **IT swap experiment (Fig. 4)**, after Li & DiCarlo (2008).
  - Pretraining: VGG-11 without biases, LPL on STL-10 for 800 epochs. Then a 13×1 pooled map
    feeds a dense 512-unit layer, trained 10 epochs with LPL on a (13·96)×96 canvas.
  - Swap fine-tuning: Adam (state restored) at lr 1e-7 for the conv layers, SGD lr 0.02 for the
    dense layer.
  - Result: object selectivity P − N falls at the swap position only. Controls are unchanged.
    The fall comes from both a rise in N and a drop in P.
- **Spiking network (Figs 5–6):** 100 excitatory + 25 inhibitory conductance-based LIF neurons
  with 500 Poisson inputs, simulated in Auryn (C++).
  - LPL with inhibitory plasticity selects the slow signals P1/P2 over the shuffled controls.
  - Hebb. off collapses the activity. Removing inhibition makes rates diverge and dimensionality
    fall.
  - The rule yields an STDP window whose rate dependence comes out as metaplasticity.
  - The erratum lists five code-vs-Methods mismatches for the SNN.
- **Links:**
  - BCM: sliding threshold.
  - Oja: Supp. Note S2. LPL's Hebbian term ≈ z x / ⟨z²⟩, which has the same fixed point as Oja
    when η_w = 1.
  - VICReg: variance + invariance + covariance; LPL is a log-variance analogue.
  - SFA / slowness.
- **Supp. Note S4 (MNIST 5 vs 6 digit task):** the feature LPL learns follows the temporal
  contiguity of the sequence (location sequence vs digit sequence), whereas Pred. off and Oja
  follow PC1 (location). Single neuron, SGD lr 1e-2, decay 0.15, B 200, 1 000 steps.

---

## Paper vs. code discrepancies

These must be resolved (and recorded as deviations) in r0004/r0007.

1. **Decorrelation loss (erratum, official).** The printed Eq. 6/7 is wrong. The code uses the
   mean of squared off-diagonal covariances (§1.2). Use the erratum/code form.
2. **No stop-gradient in the deep-net code.**
   - `module.py` computes `F.mse_loss(z1, z2)` with gradients into *both* views. The two
     augmented views are exchangeable, so this is a symmetric version of the predictive term.
   - The Methods (Eq. 4) say SG on z(t−Δt). The toy notebook *does* use SG (`y.detach()`).
   - Decision needed: follow the paper (SG, bio-plausible, "temporally local") or the code
     (symmetric) for the conv net. Note that the symmetric version doubles the effective pull
     strength relative to the Hebbian term.
3. **Constant factors.** The code has no ½ in either the MSE or −log var. Its Hebbian and
   decorrelation losses are averaged over the two views (0.5·(view1 + view2)), and the MSE is a
   mean over B·M. The relative weights therefore differ by factors of about 2 from Eqs 4–5. The
   reported results come from the code's scaling.
4. **ε in the variance:** paper 1e-6; code 1e-4 (net) and 1e-8 (toy).
5. **LR schedule:** paper says "cosine to zero after 800 epochs". Code adds a 10-epoch linear
   warmup and a floor of 1e-6. The paper's "4 × 10⁻⁹ at the end" (Methods, IT section) does not
   match either one exactly.
6. **Single-neuron weight-decay sign:** Eq. 8 prints "− η_w Σ W²". The code adds decay (+). Use +.
7. **Readout training set and test access (CIFAR-10):**
   - The final probe (`eval.py`) is fit on the 10k validation split, not the 40k pretraining
     images, which likely gives lower numbers than a full-train probe.
   - Separately, the online `SSLEvalCallback` scores a probe on the **test set** at every
     validation epoch during training (§3.4a). Whether those scores informed any choice is
     unknown.
   - Our plan: interim monitoring on validation only, with one test evaluation after model
     selection (§3.4).
8. **Augmentations:** the code includes RandomGrayscale(0.2), which the Methods text omits.
9. **Error bars:** see the table in §2.3. Fig. 2b agrees (s.d. in both caption and code). ED
   Fig. 8a and 8b **disagree**: the captions say SEM but the code plots s.d. (√10 ≈ 3.2× wider).
   Fig. 2c's caption is silent and the code plots SEM.
10. **Activity and dimensionality split:** the paper says validation set; `eval.py` uses the test
    set (§3.4).
11. **Table S1 malformed entry:** STL-10 end-to-end supervised is printed "77.8.5±0.3". The value
    is unresolved and not used as a target (§3.5).
12. **Pixel reference line:** the plotting notebook hard-codes 0.32 even for CIFAR-10. Table 1 and
    ED Fig. 9a give 0.359. Use 0.359 (CIFAR-10) and 0.316 (STL-10) (§3.5).
13. **Toy seeds:** the paper says 10 random seeds, but the notebook runs 10 unseeded repetitions,
    so the original seed values are unavailable (§2.1).
14. **Sweep grids:** Fig. 2b and ED Fig. 8a have no point at σ_y = 1, and ED Fig. 8b has none at
    P = 0.5. In the digitized curves (§2.4):
    - the Pred. off drop runs from σ_y = 0.910 (still ≈ 0.70) to 1.326 (≈ 0), with 1.099 on the
      steep part;
    - the ED Fig. 8b drop runs from P = 0.469 (≈ 0.72) to 0.531 (≈ 0.03).

    The text's "at σ_y = 1" and "below ρ = 0.5" describe drops between grid points. The
    theoretical crossover σ_y = √1.01 is my derivation, not a measured value.
15. **Single-neuron grid sizes vs. a reproduction:** to compare at the same points, a
    reproduction should use the notebook's grids (`logspace(−2, 2, 50)`, `linspace(0, 1, 50)`).

## Proposed scope (input to r0004; nothing here is decided)

**Status: proposal only.** The researcher has not answered any scope or budget question; the
card's `questions` list is empty and `budget_hours` is null. r0004 owns the scope and budget
decision. Nothing below is a project constraint until the researcher's answer is recorded there.

- **Fig. 2 (single neuron)** looks cheap: 50 σ values × 10 repetitions × 4 rules × 10k SGD steps of a
  2-weight model with batch 200, plus ED Fig. 8. **Runtime is unmeasured.** I expect it to be
  small, but r0010 or r0008 must time it before it is used for planning.
- **ED Fig. 9 (CIFAR-10, layer-local)** is the deep-net target I propose for the RTX 4060 (8 GB).
  - The full protocol is VGG-11, batch 1024 pairs, 800 epochs (≈ 32–35k steps) × (LPL + 3
    ablations + shuffled) × 4 seeds. My unmeasured guess is that this exceeds a laptop budget.
    VRAM and time are measured in r0010.
  - The cards already plan a "small VGG-style" net and 3 seeds. Every reduction (width, depth,
    epochs, batch size, seeds) is a deviation that must be listed and asked about.
  - Batch size matters for LPL in a way it does not for most SSL methods, because mean and
    variance are batch estimates; Table S2 shows a drop with stale estimates.
- **No random-init baseline appears in the paper's CIFAR results.** The r0014 random-init
  baseline is our own addition. The paper's ceiling is the supervised layer-local and
  end-to-end net (81.7 / 87.1%).
- **Proposed exclusions (for the researcher to accept or reject in r0004):** STL-10 (Fig. 3),
  3D Shapes (ED Figs 4–5), the IT swap simulation (Fig. 4) and the SNN (Figs 5–6). Reasons:
  - STL-10 has 96-pixel inputs and ~74k steps.
  - The IT swap simulation needs the STL-10-pretrained net.
  - The SNN needs the C++ Auryn simulator.

  These reasons are estimates; nothing has been timed. If excluded, these parts would serve as
  background for the talk.
