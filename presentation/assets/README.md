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

| Slide | Asset | What it shows |
|---|---|---|
| 1 | `schematics/lpl_rule.png` (thumbnail) | optional small LPL schematic on the title slide |
| 2 | `schematics/ventral_stream.png` | V1→V2→V4→IT, receptive fields grow, selectivity and tolerance both rise; tangled vs untangled object manifolds with a linear readout |
| 3 | `schematics/slowness.png` | identity changes slowly while pixels change fast (trace rule, SFA) |
| 3 | `schematics/swap_protocol.png` | Li & DiCarlo (2008) normal vs swap exposure, with a **sketch** of the result (labelled "not data") |
| 4 | `schematics/hebbian_bcm.png` | Oja's rule converges to PC1 (synthetic points); BCM φ(z, θ_M) with LTD/LTP and the sliding threshold; the output is written z, as in the LPL schematic |
| 5 | `schematics/ssl_collapse.png` | two views, shared encoder, "make them agree"; healthy vs complete vs dimensional collapse; VICReg's three terms in the LPL term colours |
| 6 | `schematics/lpl_rule.png` | **the LPL rule**: Eq. 1, large across the top, with the predictive and Hebbian terms coloured; the three objective terms (predictive, Hebbian, decorrelation) with their losses; L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr, λ1 = 1, λ2 = 10; what is local to the neuron or layer |
| 7 | `schematics/lpl_mapping.png` | Eq. 2 (BCM-like threshold shifted by dz/dt) and the SFA / VICReg / LPL term mapping |
| 7 | `schematics/layer_local.png` | layer-local LPL (a loss on each block's GAP output, stop-gradient between blocks) vs end-to-end |
| 8 | `paper/paper_fig2abc_single_neuron.png` | Fig. 2a–c |
| 9 | `paper/paper_edfig9b_cifar10_readout_by_layer.png` | ED Fig. 9b (CIFAR-10, the dataset I reproduce) |
| 9 | `paper/paper_table1_readout.png` | Table 1 with its footnote (s.e.m., n = 4) |
| 10 | `paper/paper_fig4_swap.png` | Fig. 4a–c, model vs monkey IT |
| 11 | `paper/paper_fig6a_stdp.png` | Fig. 6a, STDP window from spiking LPL |
| 15 | `paper/paper_edfig9_cifar10_full.png` | ED Fig. 9a–d; c–d are the paper's dimensionality and activity to set beside my collapse diagnostics |
| – | `schematics/lpl_rule_takeaways.png` | the slide-6 schematic with each term tagged by what it does: learns invariant features / prevents complete collapse / prevents dimensional collapse. Not used since 2026-12-17: the closing slide is a text summary |
| 11 backup | `paper/paper_fig5_snn.png` | Fig. 5a–h, the spiking network (Hebb. off collapses activity) |
| B1 | `paper/paper_edfig8ab_noise.png` | ED Fig. 8a–b, noisy cluster transitions |

Every schematic is in two formats: SVG, with text stored as paths so it does not depend on
installed fonts, and PNG at 200 dpi. `paper/panels.json` records each crop's page, box
(fractions of the page), figure label, slide and credit line.

### Why these panels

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
