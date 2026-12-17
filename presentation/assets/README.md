# Slide assets: schematics and paper panels (card r0019)

Figures for the 20-minute talk on Halvagal & Zenke (2023). Slide numbers follow
[`presentation/outline.md`](../outline.md) (r0018). Nothing here is a result of mine: the
schematics are drawings, and the paper panels are crops of the published article. My own
results come from r0015 and r0016.

**Rebuild everything** (from the project root):

    uv run python -m neuroscience_project.slides.build_assets

The script first checks the article PDF's SHA-256 against
`research/papers/halvagal-zenke-2023-sources/MANIFEST.sha256`. It then draws the schematics
(`src/neuroscience_project/slides/schematics_*.py`) and crops the panels with `pdftoppm` at
300 dpi (`paper_panels.py`). `tests/test_slides.py` checks, among other things, that no crop
cuts through ink at its edge.

## Slide map

Current deck (2026-12-17: 16 main slides, backups B1–B25; see `../outline.md`). Our own result
figures come from the experiment folders and are listed in `../deck_data.js`; only the assets
in this folder are listed here.

| Slide | Asset | What it shows |
|---|---|---|
| 2 | `schematics/ventral_stream.png` | V1→V2→V4→IT, receptive fields grow, selectivity and tolerance both rise; tangled vs untangled object manifolds with a linear readout |
| 3 | `schematics/slowness.png` | identity changes slowly while pixels change fast (trace rule, SFA) |
| 4 | `schematics/why_fail.png` | left: Oja's rule follows the largest variance (synthetic points); right: healthy vs collapsed embeddings |
| 5 | `schematics/eq_lpl_objective.png` | math box: L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr + weight decay, one colour per term |
| 5 | `schematics/eq_term_pred.png`, `eq_term_hebb.png`, `eq_term_decorr.png` | each term's loss, in its colour |
| 6 | `schematics/eq_bcm_threshold.png` | math box: the BCM form of LPL and Θ(t) = z̄ + (σ_z²/λ) dz/dt |
| 6 | `schematics/layer_local.png` | layer-local LPL (a loss on each block's GAP output, stop-gradient between blocks) vs end-to-end |
| 8 | `schematics/eq_why_works.png` | math box: the single-neuron loss, the direction with the least change per unit of variance, and the weight length |
| 12 | `schematics/swap_compact.png` | one swap-position row of the Li & DiCarlo protocol: the object is swapped during the saccade |
| B1 | `schematics/hebbian_bcm.png` | Oja's rule converges to PC1; BCM φ(z, θ_M) with LTD/LTP and the sliding threshold |
| B2 | `schematics/ssl_collapse.png` | two views, shared encoder, "make them agree"; healthy vs complete vs dimensional collapse |
| B3 | `schematics/lpl_rule.png` | the LPL rule on one neuron: Eq. 1, the three terms with their losses, what is local |
| B4 | `schematics/eq_derivation.png` | Eq. 1 → Eq. 2 in four lines, ending with Θ(t) |
| B5 | `schematics/lpl_mapping.png` | Eq. 2 and the SFA / VICReg / LPL term mapping |
| B6 | `paper/paper_fig2abc_single_neuron.png` | Fig. 2a–c |
| B7 | `paper/paper_edfig9b_cifar10_readout_by_layer.png` | ED Fig. 9b (CIFAR-10, the dataset we reproduce) |
| B8 | `paper/paper_fig4_swap.png` | Fig. 4a–c, model vs monkey IT |
| B12 | `schematics/eq_participation_ratio.png` | the participation ratio (Eq. 11) |
| B25 | `schematics/methods_pipeline.png` | two views → LPL without labels → frozen features → linear probe (labels only here) → readout accuracy |
| – | `schematics/swap_protocol.png`, `lpl_rule_takeaways.png`, `paper/paper_table1_readout.png`, `paper/paper_fig6a_stdp.png`, `paper/paper_edfig9_cifar10_full.png`, `paper/paper_fig5_snn.png`, `paper/paper_edfig8ab_noise.png` | built and tested, not on a slide of the current deck |

Every schematic is in two formats: SVG, with text stored as paths so it does not depend on
installed fonts, and PNG at 200 dpi. `paper/panels.json` records each crop's page, box
(fractions of the page), figure label, slide and credit line.

### Why these panels

The reasoning from the first outline (r0018); its slide numbers are those of that outline.

- **Fig. 2a–c (slide 8):** this is the experiment I reproduce first (r0011/r0015). Panel a
  explains the task, so the slide needs no extra drawing.
- **ED Fig. 9b instead of Fig. 3c (slide 9):** Fig. 3 is STL-10, but my conv net is trained
  on CIFAR-10 (r0004 scope), so the CIFAR-10 panel is the one my slide-14 figure will be
  compared with. Panel b is cropped on its own because panel a's rotated tick labels overlap
  the "c" panel letter vertically, and no a–b crop is clean. The full a–d figure is the slide-15
  asset.
- **Table 1 (slide 9):** the headline numbers (CIFAR-10 layer-local 59.4 ± 0.4%, pixels
  35.9%), including its footnote so the error-bar type (s.e.m., n = 4) is on screen.
- **Fig. 4a–c (slide 10):** model and monkey data side by side are the paper's biological
  test. It is shown as a paper result and is not reproduced (out of scope per r0004); the
  slide should say so.
- **Fig. 6a for slide 11 (the outline asked for one panel from Fig. 5 or 6):** slide 11 has
  30 s. An STDP window is recognisable at a glance, whereas Fig. 5 has eight panels and needs
  explaining. Fig. 5 is kept as a backup for questions.
- **Not used:**
  - Fig. 1: replaced by my own background schematics, which match the talk's order.
  - Fig. 3: STL-10, see above.
  - Fig. 3a: my `layer_local` schematic covers it and states the stop-gradient explicitly.
  - ED Figs 1–7 and 10: outside the talk's scope.

## Credit lines to print on slides

Paper panels: print the `slide_credit` from `paper/panels.json` under each panel, e.g.
"Halvagal & Zenke 2023, Nat. Neurosci., Fig. 2a-c (CC BY 4.0)". The article is CC BY 4.0
(`text/nature-neuroscience-2023.flow.txt:1746` in the paper sources). Attribution is required.
The crops are cropped but otherwise unaltered. Full reference for the references slide:

> Halvagal, M. S. & Zenke, F. (2023). The combination of Hebbian and predictive plasticity
> learns invariant object representations in deep sensory networks. *Nature Neuroscience* 26,
> 1906–1915. doi:10.1038/s41593-023-01460-y

Schematics: each one carries its references in its footer. These are the full references
for the references slide.

| Reference | Used on | How checked |
|---|---|---|
| DiCarlo, J. J. & Cox, D. D. (2007). Untangling invariant object recognition. *Trends Cogn. Sci.* 11(8), 333–341. doi:10.1016/j.tics.2007.06.010 | 2 | web lookup this card (DiCarlo lab and PubMed records) |
| Rust, N. C. & DiCarlo, J. J. (2010). Selectivity and tolerance ("invariance") both increase as visual information propagates from cortical area V4 to IT. *J. Neurosci.* 30(39), 12978–12995. doi:10.1523/JNEUROSCI.0179-10.2010 | 2 | web lookup this card (PMC2975390, MIT DSpace) |
| Hung, C. P., Kreiman, G., Poggio, T. & DiCarlo, J. J. (2005). Fast readout of object identity from macaque inferior temporal cortex. *Science* 310(5749), 863–866. doi:10.1126/science.1117593 | 2 | web lookup this card (DiCarlo lab, Kreiman lab, MIT DSpace) |
| Yamins, D. L. K. et al. (2014). Performance-optimized hierarchical models predict neural responses in higher visual cortex. *PNAS* 111, 8619–8624 | 2 (text only) | the paper's reference list, ref. 3 |
| Földiák, P. (1991). Learning invariance from transformation sequences. *Neural Comput.* 3(2), 194–200. doi:10.1162/neco.1991.3.2.194 | 3 | web lookup this card (St Andrews portal, ML Anthology) |
| Wiskott, L. & Sejnowski, T. J. (2002). Slow feature analysis: unsupervised learning of invariances. *Neural Comput.* 14, 715–770 | 3, 7 | the paper's reference list, ref. 20 |
| Li, N. & DiCarlo, J. J. (2008). Unsupervised natural experience rapidly alters invariant object representation in visual cortex. *Science* 321, 1502–1507 | 3, 10 | the paper's reference list, ref. 12 |
| Oja, E. (1982). Simplified neuron model as a principal component analyzer. *J. Math. Biol.* 15, 267–273 | 4 | the paper's reference list, ref. 25 |
| Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex. *J. Neurosci.* 2, 32–48 | 4 | the paper's reference list, ref. 35 (the paper misspells "Munroe") |
| Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML 2020*, PMLR 119, 1597–1607 | 5 | the paper's reference list, ref. 19 |
| Bardes, A., Ponce, J. & LeCun, Y. (2022). VICReg: variance-invariance-covariance regularization for self-supervised learning. *ICLR 2022* | 5, 7 | the paper's reference list, ref. 24 |
| Jing, L., Vincent, P., LeCun, Y. & Tian, Y. (2022). Understanding dimensional collapse in contrastive self-supervised learning. *ICLR 2022* | 5 | the paper's reference list, ref. 41 |

The first five rows close the "check before it goes on a slide" item in the r0018 outline
for Rust & DiCarlo 2010, Hung et al. 2005, Yamins et al. 2014 and Földiák 1991. The paper's
reference list is checked in `research/papers/halvagal-zenke-2023-sources/text/nature-neuroscience-2023.flow.txt`,
lines 1566–1700.

## Caveats for whoever builds the deck (r0020)

- **Loss forms.** The equations in `lpl_rule` follow the journal: L_pred has a stop-gradient
  on the past output (Methods Eq. 4) and L_Hebb has 1/M (Eq. 5). The decorrelation loss is
  the **erratum** form, the mean squared off-diagonal covariance, not the printed Eq. 6
  (notes §1.2, discrepancy 1). L_pred is written "∝" because constant factors differ between
  the journal, the SI and the code.
- **Stop-gradient.** The official deep-net code has no stop-gradient in the predictive loss
  (notes §1.2). The schematic shows the paper's Methods. If asked, B2 covers the difference.
- **Synthetic illustrations.** These are drawn from a fixed seed and labelled as
  illustrations or sketches, not data:
  - the points in `hebbian_bcm` and `ssl_collapse`;
  - the pixel trace in `slowness`;
  - the result curve in `swap_protocol`.
- **Paper results not reproduced by me** (Figs 4, 5, 6): the slide should say "paper
  result" (outline §4).
- Colours: predictive = blue `#0072B2`, Hebbian = vermillion `#D55E00`, decorrelation =
  green `#009E73` (Okabe–Ito, colour-blind safe). They are used for the same terms on every
  schematic. The paper's own orange marks "LPL" in its panels, not the Hebbian term. The
  deck should not imply a link between the two oranges.
