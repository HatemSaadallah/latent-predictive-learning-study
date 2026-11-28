# Evidence for `halvagal-zenke-2023-notes.md`

Everything the notes cite is stored in this folder, so each claim can be re-checked offline.

- **Line numbers** refer to the stored text extracts (`text/*.txt`) and code files (`code/...`).
- **Cell numbers** refer to the notebook dumps (`text/notebook-*.cells.txt`), which print every
  cell as `--- [cell N]`.
- **Figure values** come from `digitized/*.json`, produced by `tools/digitize_panel.py` from the
  600 dpi renders in `figures/`.
- **Rebuilding:** `bash research/papers/halvagal-zenke-2023-sources/tools/rebuild_evidence.sh`
  (from the project root) first checks `MANIFEST.sha256`, then regenerates every crop and
  reading.

## 1. Inventory

| File | Origin | Integrity |
|---|---|---|
| `pdf/nature-neuroscience-2023.pdf` | https://www.nature.com/articles/s41593-023-01460-y.pdf, fetched 2026-11-28 | SHA-256 in `MANIFEST.sha256`. `pdfinfo` reports 29 pages; `file` reads 26 from the original header (the PDF has incremental updates). Article pp. 1–26, Reporting Summary pp. 27–29. |
| `pdf/supplementary-information.pdf` | static-content.springer.com `41593_2023_1460_MOESM1_ESM.pdf`, fetched 2026-11-28 | `pdfinfo` 14 pages, `file` 6, for the same reason |
| `pdf/biorxiv-v3.pdf` | https://www.biorxiv.org/content/10.1101/2022.03.17.484712v3.full.pdf, fetched 2026-11-28 | `pdfinfo` 39 pages |
| `code/latent-predictive-learning/…` | github.com/fmi-basel/latent-predictive-learning at commit `0210f55d72f11bb7c74e8823b829c32b93ecf57a` (2025-01-14), 14 files copied verbatim | Notebook `2 - Toy 2D.ipynb` hashes to `dae16b5b…bb8b`, identical to `git show 0210f55:"notebooks/2 - Toy 2D.ipynb"` |
| `code/lightning-bolts-0.5.0/…` | raw.githubusercontent.com Lightning-Universe/lightning-bolts, tag `0.5.0` (the version pinned in the repo's `requirements.txt`) | SHA-256 in manifest |
| `text/*.layout.txt`, `text/*.flow.txt` | `pdftotext -layout` and plain `pdftotext` (poppler) of the PDFs | regenerable |
| `text/notebook-*.cells.txt` | cell-by-cell dumps of the two notebooks | regenerable |
| `figures/page-NN.png` | full journal pages 3, 4, 24 and 25 at 150 dpi | regenerable |
| `figures/*-600dpi-*.png` | 600 dpi panel crops (coordinates in `tools/rebuild_evidence.sh`) | regenerable |

**Licences:**
- Journal article: CC BY 4.0 (`text/nature-neuroscience-2023.flow.txt:1746`).
- bioRxiv preprint: CC-BY 4.0 (`text/biorxiv-v3.flow.txt:3`).
- Code: MIT (LPL repository), Apache-2.0 (lightning-bolts).
- The Supplementary Information PDF does not state its own licence.

Whether to commit `pdf/` (about 16 MB) is the researcher's decision. The folder is not committed.

## 2. Model, loss and normalisation

| Claim in notes | Source location |
|---|---|
| Stop-gradient on the past term in L_pred (Eq. 4) | `text/nature-neuroscience-2023.flow.txt:1817` |
| L_Hebb has 1/M in the journal and 1/(2M) in the SI | journal Eq. 5 at `text/nature-neuroscience-2023.flow.txt:1818–1842`; SI `text/supplementary-information.layout.txt:198–216` |
| Printed decorrelation loss ("sum of the squared off-diagonal …") | `text/nature-neuroscience-2023.flow.txt:1853` |
| Erratum: corrected decorrelation loss and learning rule | `code/latent-predictive-learning/erratum/erratum.md` (section "Mathematical expression for the decorrelation loss") |
| The code computes the corrected decorrelation loss | `code/latent-predictive-learning/models/module.py:103–108` |
| SI definitions of α and β (for the 1/(2M) Hebbian term and the printed decorrelation loss) | `text/supplementary-information.layout.txt:279–280`. The layout puts the numerators "B" on line 279 above "B−1" and "(B−1)(M−1)" on line 280, giving α = B/(B−1) and β = B/((B−1)(M−1)). |
| λ1 = 1 and ε = 10⁻⁶ (journal, single neuron) | `text/nature-neuroscience-2023.flow.txt:1951` |
| Code's ε = 1e-4 (net) | `code/latent-predictive-learning/models/module.py:94` |
| Code's ε = 1e-8 (toy) | `text/notebook-2-toy-2d.cells.txt:98` (cell 14) |
| No stop-gradient in the conv-net code (`F.mse_loss(z1, z2)`) | `module.py:72` and `module.py:133` |
| Hebbian and decorrelation losses averaged over the two views | `module.py:146`, `module.py:165` |
| LPL shuffled: view 2 permuted | `module.py:131` |
| Layer-local: `.detach()` between blocks; GAP z per block | `code/latent-predictive-learning/models/encoders.py:111–117` |
| VGG-11 channels and pooling pattern | `encoders.py:72–73`; SI printout `text/supplementary-information.layout.txt:588–658` |

## 3. Single-neuron setup (Fig. 2, ED Fig. 8)

| Claim | Source location |
|---|---|
| Linear neuron, no bias | `text/notebook-2-toy-2d.cells.txt:126` (cell 15) |
| Predictive term with SG, `pred_loss(y_next, y.detach())` | `notebook-2-toy-2d.cells.txt:157` (cell 15) |
| Hebbian term on `y_next` only | `notebook-2-toy-2d.cells.txt:152` (cell 15) |
| Oja update with extra decay | `notebook-2-toy-2d.cells.txt:145` (cell 15) |
| `num_reps = 10` | `notebook-2-toy-2d.cells.txt:179` (cell 17) |
| **No seed is ever set**: `grep -c seed` on the cell dump returns 0, and the notebook JSON contains no "seed" either | `text/notebook-2-toy-2d.cells.txt` |
| σ_y grid `torch.logspace(-2, 2, 50)` | `notebook-2-toy-2d.cells.txt:186` (cell 18) |
| Steps `max(10000, int(100*sigma))`, lr `min(1e-2/sigma, 1e-2)`, decay 0.15, validation set of 10 000 points | `notebook-2-toy-2d.cells.txt:184, 205, 206, 218` (cell 18) |
| SI Table S3 (toy lr, decay 0.15, B 200, steps) | `text/supplementary-information.layout.txt:66–79` |
| P grid `torch.linspace(0, 1, 50)` | `notebook-2-toy-2d.cells.txt:479` (cell 33) |
| P = 0.2 sweep for ED Fig. 8a | `notebook-2-toy-2d.cells.txt:519` (cell 36) |

### Error bands: caption vs plotting code

| Panel | Caption (location) | Plotting code (location) |
|---|---|---|
| Fig. 2b | "The shaded area corresponds to 1 s.d." (`nature-neuroscience-2023.flow.txt:315`) | `torch.abs(lpl_selectivity).std(dim=0)`, plotted as the band (`notebook-2-toy-2d.cells.txt:239`, cell 20) |
| Fig. 2c | no band type stated (caption at flow lines 315–319) | `.std(axis=0)[::100]/np.sqrt(10)`, i.e. SEM (`notebook-2-toy-2d.cells.txt:401, 406, 411`, cell 28) |
| ED Fig. 8a | "Data are averages ± SEM (n = 10" (`nature-neuroscience-2023.flow.txt:2840`) | `.std(dim=0)`, i.e. s.d. (`notebook-2-toy-2d.cells.txt:560`, cell 37) |
| ED Fig. 8b | "Values are averages xy5SEM (n = 10 random seeds)" (`nature-neuroscience-2023.flow.txt:2849`) | `.std(dim=0)`, i.e. s.d. (`notebook-2-toy-2d.cells.txt:497`, cell 34) |

## 4. Deep-net training and evaluation

| Claim | Source location |
|---|---|
| Defaults: 800 epochs, batch 1024, lr 1e-3, decay 1.5e-6, 10-epoch warmup, final lr 1e-6, seed 24 | `code/latent-predictive-learning/lpl_main.py:35, 38–41, 43, 58` |
| Online probe scored on the **test** loader during training | `lpl_main.py:161`; `callbacks/ssl_callbacks.py:135, 141` |
| Final probe: Adam, 20 epochs | `eval.py:190–192` |
| Final probe trained on the validation loader | `eval.py:142` |
| Activity and dimensionality taken from the **test** loader | `eval.py:146` (`mean_acts`, `participation_ratios`), `eval.py:117` |
| Activity defined on the **validation set** in the Methods | `text/nature-neuroscience-2023.flow.txt:2142` |
| Eval batch size 256 | `eval.py:260` |
| Checkpoint: first `.ckpt` found (no score-based selection) | `eval.py:213` |
| STL-10 validation and probe use `train_dataloader_labeled` | `lpl_main.py:116` |
| Transform built with the dataset's own height `h` | `lpl_main.py:131` |
| Augmentations | `code/latent-predictive-learning/datasets/simclr_transforms.py:52, 60, 63, 67, 124, 174` |
| Weight decay not applied to biases | `module.py:224` |
| CIFAR-10 `val_split = 0.2` (fraction) | `code/lightning-bolts-0.5.0/pl_bolts/datamodules/cifar10_datamodule.py:65`; `vision_datamodule.py:99` |
| CIFAR normalisation values | `pl_bolts/transforms/dataset_normalizations.py:27–28` |
| Probe has no L1/L2 | `pl_bolts/models/regression/logistic_regression.py:24–25` |
| STL-10 split sizes | `pl_bolts/datamodules/stl10_datamodule.py:59–60` |
| Plotting notebook defaults to `dataset = 'cifar10'` | `text/notebook-3-deep-nets.cells.txt:47` (cell 3) |
| Plotting notebook hard-codes `pixel_readout_acc = 0.32` | `text/notebook-3-deep-nets.cells.txt:144` (cell 14) |

## 5. Published numbers (text and tables)

| Claim | Source location |
|---|---|
| Table 1 (63.2 ± 0.3 … 31.6, 35.9) | `text/nature-neuroscience-2023.flow.txt:656–686` |
| Table S1, including the malformed "77.8.5±0.3" | `text/supplementary-information.layout.txt:33–42` (that entry: line 37) |
| Table S2 | `text/supplementary-information.layout.txt:47–61` |
| Pred. off 27.0 ± 0.2% (STL-10) | `text/nature-neuroscience-2023.flow.txt:616` |
| Dimensionality ≈15 / ≈50 | `text/nature-neuroscience-2023.flow.txt:696` |
| "cosine … to zero after 800 epochs" | `text/nature-neuroscience-2023.flow.txt:2029` |
| bioRxiv Table 1 values | `text/biorxiv-v3.flow.txt:415–432` |
| bioRxiv CIFAR-10 figure is "Extended Data Fig. 11" | `grep -n "Extended Data Fig. 11:" text/biorxiv-v3.flow.txt` |

## 6. Digitized figure values

**Method** (`tools/digitize_panel.py`):
1. Find the panel's y-axis (the longest dark column) and x-axis (the longest dark row).
2. Detect the tick marks on each axis and fit a linear map, logarithmic for σ_y.
3. Sample the curve at the x positions of the notebook's own grids.

**Curve value:** the centre of the topmost run of line-coloured pixels in a 3-px column window.
- orange = LPL (#EE7733)
- `--colour gray` = the Pred. off line

**Band:** the contiguous coloured region around the curve (line plus its alpha-0.2 band).
- It **includes the line's own stroke**, about ±0.02 in selectivity units, so bands narrower than
  the stroke cannot be resolved.

**Accuracy check against published numbers:**

| Digitized | Reading | Published | Gap |
|---|---|---|---|
| ED Fig. 9b, LPL layer 8 | 0.596 | Table 1 CIFAR-10 layer-local: 59.4% | 0.002 |
| Fig. 3c, LPL layer 8 | 0.633 | Table 1 STL-10 layer-local: 63.2% | 0.001 |
| Fig. 2c, LPL plateau | 3.43 | analytic fixed point in the notes: 3.43 | 0.00 |

**Known limits:**
- On steep segments (Fig. 2b and ED Fig. 8a near σ_y ≈ 1, ED Fig. 8b near P ≈ 0.5), the
  3-px column straddles a near-vertical stroke. Those readings show the line *passing through*;
  they are not precise vertex values.
- Where another series' marker covers the orange one, the reading is `null` (ED Fig. 9b layer 1).
- The gray mask also catches anti-aliased legend text. For σ_y ≈ 0.3–0.6 the gray readings
  (≈0.37–0.41) are legend text, not the Pred. off curve, and are not used.

| File | Panel | Readings used in the notes |
|---|---|---|
| `digitized/fig2b-lpl.json` | Fig. 2b LPL | indices 0–49: 0.708–0.742 throughout; σ_y = 100 → 0.708 |
| `digitized/fig2b-predoff-gray.json` | Fig. 2b Pred. off | σ_y 0.910 → 0.718; 1.099 → 0.286 (steep); 1.326 → 0.018 |
| `digitized/fig2c-lpl.json` | Fig. 2c LPL | step 0 → 0.48; 1 000 → 3.37; 2 000–9 000 → 3.42–3.45 |
| `digitized/edfig8a-lpl.json` | ED Fig. 8a LPL | indices 0–41 (σ_y ≤ 22.2): 0.720–0.738; then 26.8 → 0.699, 32.4 → **0.625** (band 0.35–0.86), 39.1 → 0.706, 47.1 → 0.666, 56.9 → 0.681, 68.7 → 0.699, 82.9 → 0.666, **100 → 0.592** (band 0.37–0.78) |
| `digitized/edfig8a-predoff-gray.json` | ED Fig. 8a Pred. off | σ_y 0.910 → 0.697; 1.099 → 0.387 (steep); 1.326 → 0.005 |
| `digitized/edfig8b-lpl.json` | ED Fig. 8b LPL (run with `--ignore-above 0.9` so the "LPL" legend line at top right, P ≈ 0.7–0.9, is not read as the curve) | P ≤ 0.469 → 0.72–0.73; 0.490 → 0.577 (steep); 0.510 → 0.224 (steep); 0.531 → 0.026; ≥ 0.551 → ≤ 0.006 |
| `digitized/edfig9b-lpl.json` | ED Fig. 9b LPL (CIFAR-10) | layers 2–8: 0.486, 0.572, 0.599, 0.614, 0.610, 0.599, 0.596; layer 1 occluded (`null`) |
| `digitized/edfig9d-lpl.json` | ED Fig. 9d LPL activity | 0.652, 1.524, 1.103, 0.828, 1.043, 1.279, 2.236, 2.943 |
| `digitized/fig3c-lpl.json` | Fig. 3c LPL (STL-10) | 0.315 (layer 1 overlaps gray markers; uncertain), 0.466, 0.555, 0.595, 0.620, 0.633, 0.635, 0.633 |
| `digitized/fig3e-lpl.json` | Fig. 3e LPL activity | 0.646, 1.964, 1.868, 1.172, 1.541, 0.808, 1.138, 1.159 |

**Not digitized; these remain visual estimates and are labelled as such in the notes:**
- the gray ablation curves of Fig. 3c/e and ED Fig. 9b/d, which overlap each other;
- the bar charts (Fig. 3b/d, ED Fig. 9a/c);
- Fig. 2c Pred. off and Hebb. off.
