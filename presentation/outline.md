# Talk outline and time budget

**Talk:** Computational Neuroscience (course 20882) final project, Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks", *Nature Neuroscience* 26, 1906–1915.
**Format (course brief):** 20-minute presentation over Zoom (background, main results of the
paper, my own simulation results), then 10 minutes of questions.
**Plan:** 18 main slides in 20:00, plus 3 backup slides kept for the Q&A (not timed).

Sources for every slide's content:
- paper facts and target numbers: `research/papers/halvagal-zenke-2023-notes.md` (r0002 notes, cited
  below as "notes §x");
- background: `research/papers/background-notes.md` (cited as "bg §x");
- scope of my reproduction: the researcher's answers to r0004, recorded in
  `research/decision-log.md` on 2026-11-28 (single-neuron toy + CIFAR-10 layer-local, full VGG-11
  conv stack, 3 seeds, 40k/10k split, run on the HPC);
- citations: several background references (e.g. Rust & DiCarlo 2010, Hung et al. 2005,
  Yamins et al. 2014, Földiák 1991) are marked unverified in bg's reference list and must be
  checked before they go on a slide (r0019);
- my own numbers: only from r0016/r0017 once those cards are done. **No result of mine exists
  yet**, so slides 13–17 below describe what each slide will show, not what it will say.

---

## 1. Time budget

| Section | Slides | Target | Playbook target |
|---|---|---|---|
| A. Motivation and background | 1–5 | 5:00 | about 5 min |
| B. The LPL rule and the paper's main results | 6–11 | 7:00 | about 7 min |
| C. My simulations | 12–16 | 6:00 | about 6 min |
| D. Limitations and takeaways | 17–18 | 2:00 | about 2 min |
| **Total** | **18** | **20:00** | 20 min |
| Backup (Q&A only) | B1–B3 | – | – |

### Per-slide budget and checkpoints

The "ends at" column is the clock to check during the Zoom talk (a timer beside the slides).
At each **checkpoint** row, more than 30 s behind means using the cut listed in §4.

| # | Slide | Section | Time | Ends at | ~Words of notes |
|---|---|---|---|---|---|
| 1 | Title and the question | A | 0:20 | 0:20 | 40 |
| 2 | Invariant object recognition in the ventral stream | A | 1:00 | 1:20 | 130 |
| 3 | Where could invariance come from without labels? Slowness and Li & DiCarlo | A | 1:15 | 2:35 | 160 |
| 4 | Hebbian plasticity: Oja finds PC1, BCM's sliding threshold | A | 1:15 | 3:50 | 160 |
| 5 | Self-supervised learning and the collapse problem | A | 1:10 | **5:00** ✓ | 150 |
| 6 | The LPL rule: three terms, one neuron | B | 1:45 | 6:45 | 230 |
| 7 | How LPL relates to BCM, SFA and VICReg; layer-local in deep nets | B | 1:00 | 7:45 | 130 |
| 8 | Paper result 1: a single neuron learns the slow feature (Fig. 2) | B | 1:15 | 9:00 | 160 |
| 9 | Paper result 2: deep nets learn invariant, linearly decodable features (Fig. 3, ED Fig. 9, Table 1) | B | 1:30 | 10:30 | 200 |
| 10 | Paper result 3: the IT swap experiment (Fig. 4) | B | 1:00 | 11:30 | 130 |
| 11 | Paper result 4, in brief: spiking networks and STDP (Figs 5–6) | B | 0:30 | **12:00** ✓ | 65 |
| 12 | What I reproduced and how (scope, setup, deviations) | C | 1:00 | 13:00 | 130 |
| 13 | My single-neuron results (Fig. 2b–c reproduced) | C | 1:30 | 14:30 | 200 |
| 14 | My conv net: readout by layer (ED Fig. 9b reproduced) | C | 1:30 | 16:00 | 200 |
| 15 | My conv net: two kinds of collapse (activity, dimensionality, dead units) | C | 1:15 | 17:15 | 160 |
| 16 | Final test-set numbers next to the paper's | C | 0:45 | **18:00** ✓ | 100 |
| 17 | Limitations of the paper and of my reproduction | D | 1:00 | 19:00 | 130 |
| 18 | Takeaways, then questions | D | 1:00 | **20:00** ✓ | 130 |
| | **Total** | | **20:00** | | **~2 600** |

Word counts assume about 130 spoken words per minute, a calm pace for a Zoom talk to a course
audience. r0020 should keep each slide's speaker notes near its count.

---

## 2. Slide-by-slide outline

Each entry gives the one message the slide must land, the content, the visual and where the
visual comes from. "Paper panel" visuals are cropped from the article with a citation on the
slide (chosen and drawn in r0019). "My figure" visuals are produced by r0015 / r0016.

### Section A. Motivation and background (5:00)

**Slide 1. Title and the question (0:20)**
- Message: can a local, unsupervised plasticity rule learn invariant object representations?
- Content: paper title, authors, journal and year; my name and course; one-line question.
- Visual: none (or a small LPL schematic thumbnail from r0019).

**Slide 2. Invariant object recognition in the ventral stream (1:00)**
- Message: along V1 → V4 → IT, neurons become more selective *and* more tolerant, so objects
  become linearly separable ("untangling"). This is why linear readout is the benchmark used
  for the rest of the talk.
- Content: ventral-stream hierarchy; selectivity and tolerance both rise (Rust & DiCarlo 2010);
  untangling (DiCarlo & Cox 2007); linear decoding from IT (Hung et al. 2005). Goal-driven CNNs
  predict IT, but they are trained with labels and backprop, which the brain lacks
  (Yamins et al. 2014). Source: bg §6.
- Visual: ventral-stream diagram plus a tangled vs untangled manifold sketch (r0019 schematic).

**Slide 3. Invariance without labels: temporal slowness (1:15)**
- Message: object identity changes slowly while pixels change fast, so temporal contiguity is a
  free teaching signal, and IT really uses it.
- Content: trace rule (Földiák 1991), slow feature analysis (Wiskott & Sejnowski 2002).
  Li & DiCarlo (2008): swapping object identity during saccades at one retinal position
  reduces IT selectivity (P − N) at that position only, within about an hour, with no reward.
  Source: bg §3, §7.
- Visual: swap-protocol cartoon (r0019 schematic), with Li & DiCarlo cited.

**Slide 4. Hebbian plasticity: what it finds and why it needs a threshold (1:15)**
- Message: Hebbian learning finds high-variance directions (PCA), which need not be the useful
  ones; BCM's sliding threshold stabilises it.
- Content: Hebb Δw = η x y; instability; Oja's rule converges to PC1; BCM
  φ(y, θ_M) with θ_M sliding with recent activity, giving LTP above and LTD below the threshold.
  Source: bg §1–2.
- Visual: BCM φ(y) curve with a moving threshold (r0019 schematic).

**Slide 5. Self-supervised learning and representational collapse (1:10)**
- Message: "make two views agree" has a trivial solution (a constant output). Machine-learning
  methods avoid it with negatives (SimCLR) or with explicit variance and decorrelation terms
  (VICReg), which is where LPL comes in.
- Content: joint-embedding SSL; complete collapse vs dimensional collapse; VICReg's
  invariance / variance / covariance terms. The open question: can this be done with a local
  plasticity rule, layer by layer, without backprop? Source: bg §5.
- Visual: two-view diagram with the two collapse modes (r0019 schematic).

### Section B. The LPL rule and the paper's main results (7:00)

**Slide 6. The LPL rule (1:45)**
- Message: LPL = predictive term (pull the current output towards the previous one) + Hebbian
  term scaled by 1/variance (keeps activity up) + decorrelation term (in networks).
- Content: Eq. 1, dW_j/dt = η x_j f'(a) [ −dz/dt + (λ/σ_z²)(z − z̄) ]; the objective
  L = L_pred + λ1 L_Hebb + λ2 L_decorr with L_pred = ‖z(t) − SG(z(t−Δt))‖², L_Hebb = −log σ²,
  L_decorr = mean squared off-diagonal covariance (erratum form); λ1 = 1, λ2 = 10.
  Prediction is in latent space: no decoder, no input error neurons. Source: notes §1.1–1.2.
- Visual: the LPL schematic (r0019), one colour per term, used again on slides 8–15.

**Slide 7. How LPL relates to known rules; layer-local deep nets (1:00)**
- Message: LPL is a BCM-like rule whose threshold is shifted by dz/dt, and it lines up term by
  term with SFA and VICReg. In deep nets it is applied at every layer with no backprop between
  layers.
- Content: Eq. 2, Θ(t) = z̄ + (σ_z²/λ) dz/dt; three-row table SFA / VICReg / LPL
  (slowness–invariance–predictive, unit variance–variance–Hebbian,
  decorrelation–covariance–decorrelation). Layer-local: loss on each block's global-average-pooled
  output, output detached before the next block. Source: notes §1.3, bg §2–3, §5.
- Visual: the mapping table, and a stacked-blocks diagram with "no gradient" arrows (r0019).

**Slide 8. Paper result 1: a single neuron learns the slow feature (1:15)**
- Message: with two features, a slow one (cluster identity) and a fast noisy one, LPL keeps
  selecting the slow feature at every noise level, while Hebbian-only rules switch to the
  high-variance one, and predictive-only collapses.
- Content: 2-D input, σ_y sweep 0.01–100. Fig. 2b: LPL selectivity χ ≈ 0.71–0.74, flat;
  Pred. off and Oja drop to ≈ 0 between σ_y ≈ 0.91 and 1.33 (where the fast feature's variance
  passes the slow one's). Fig. 2c: Hebb. off activity collapses to ≈ 0. Source: notes §2.4.
- Visual: paper panels Fig. 2b and 2c (cited).

**Slide 9. Paper result 2: deep conv nets (1:30)**
- Message: layer-local LPL learns features that linear readout can classify far above pixels,
  improving with depth; removing any one term breaks it in a different way.
- Content: VGG-11 conv stack, two augmentations of an image as "consecutive" inputs.
  Linear readout (Table 1): CIFAR-10 layer-local 59.4 ± 0.4% (pixels 35.9%, end-to-end LPL
  70.4%, supervised 81.7%); STL-10 63.2 ± 0.3%. Ablations (ED Fig. 9): Hebb. off → silent units,
  chance readout (complete collapse); Decorr. off → dimensionality ≈ 1, readout ≈ 0.2
  (dimensional collapse); Pred. off → higher dimensionality (≈ 27 vs ≈ 14.5) but readout
  falls below pixels with depth. Source: notes §3.5.
- Visual: paper panels ED Fig. 9a–b (CIFAR-10, the dataset I reproduce), Table 1 excerpt.

**Slide 10. Paper result 3: the IT swap experiment (1:00)**
- Message: an LPL-trained net, exposed to the Li & DiCarlo swap protocol, loses selectivity at
  the swap position only, qualitatively like monkey IT.
- Content: STL-10-pretrained VGG-11 plus a dense 512-unit layer; swap exposure; P − N falls at
  the swap position, controls unchanged, from both N rising and P falling. Not reproduced by me
  (needs the STL-10-pretrained net; out of scope per r0004). Source: notes §4, bg §7.
- Visual: paper Fig. 4 (model vs monkey panels, cited).

**Slide 11. Paper result 4, in brief: spiking networks (0:30)**
- Message: the same rule works in a spiking network with inhibitory plasticity providing the
  decorrelation, and it produces an STDP window.
- Content: 100 excitatory + 25 inhibitory LIF neurons; Hebb. off collapses activity. Not
  reproduced (needs the Auryn C++ simulator). Source: notes §4.
- Visual: one paper panel from Fig. 5 or 6 (r0019 picks which).

### Section C. My simulations (6:00)

**Slide 12. What I reproduced and how (1:00)**
- Message: two experiments, the paper's toy (Fig. 2) and CIFAR-10 layer-local (ED Fig. 9),
  with the conditions, seeds and the main deviations stated up front.
- Content:
  - single neuron: LPL, Hebbian-only (Pred. off), predictive-only (Hebb. off), the paper's
    σ_y grid, seeds as run in r0011;
  - conv net: full VGG-11 conv stack, layer-local, CIFAR-10 40k pretrain / 10k probe-fit split,
    test set touched once; conditions LPL, Pred. off, Hebb. off, Decorr. off, shuffled pairs,
    plus random-init and supervised baselines; 3 seeds each;
  - the main deviations (epochs vs the paper's 800, seeds 3 vs 4, the stop-gradient choice,
    activity and dimensionality on validation rather than test), with the final list taken
    from r0017.
- Visual: a compact table of conditions × seeds × budget.

**Slide 13. My single-neuron results (1:30)**
- Message: whether LPL's selectivity stays flat across σ_y while Hebbian-only drops near
  σ_y ≈ 1, and whether predictive-only collapses, as in the paper.
- Content: my Fig. 2b (χ vs σ_y, mean ± s.d. over seeds) with the paper's digitized LPL and
  Pred. off curves overlaid for comparison; my Fig. 2c (activity vs step, mean ± SEM). One line
  on where my curves agree or differ from the paper's.
- Visual: **my figure** from r0015. Band type labelled on the panel (notes §2.3).

**Slide 14. My conv net: readout by layer (1:30)**
- Message: whether layer-local LPL beats the pixel line and rises with depth, and how the
  ablations and baselines compare, on validation-split probes.
- Content: my ED Fig. 9b equivalent: probe accuracy vs layer for each condition, mean ± s.d.
  over 3 seeds; reference lines for pixels (0.359), chance (0.10) and the paper's LPL curve;
  random-init floor and supervised ceiling.
- Visual: **my figure** from r0016.

**Slide 15. My conv net: two kinds of collapse (1:15)**
- Message: whether Hebb. off gives silent units (complete collapse), Decorr. off gives about one
  active dimension (dimensional collapse), and Pred. off keeps high dimensionality but poor
  readout.
- Content: last-layer participation ratio by condition; mean activity by layer; fraction of
  dead units. Paper values for comparison: dimensionality LPL ≈ 14.5, Pred. off ≈ 27,
  Decorr. off ≈ 1 (notes §3.5).
- Visual: **my figure(s)** from r0016.

**Slide 16. Final test-set numbers (0:45)**
- Message: the one-time test evaluation, side by side with Table 1, with differences inside the
  seed noise flagged as such.
- Content: table of last-layer test readout (mean ± s.d., n = 3) per condition next to the
  paper's (mean ± s.e.m., n = 4); every number is a recomputed claim from r0017.
- Visual: **my table** from r0016 / r0017.

### Section D. Limitations and takeaways (2:00)

**Slide 17. Limitations (1:00)**
- Message: what the paper does not show, and what my reproduction cannot show.
- Content:
  - paper: augmentations stand in for temporal sequences; layer-local LPL is still about 11
    points below end-to-end on CIFAR-10 and well below contrastive and supervised baselines;
    decorrelation is layer-local, not synapse-local; the deep-net code has no stop-gradient
    while the Methods have one; the official online probe scores the test set during training
    (notes, discrepancies 2 and 7);
  - mine: reduced epochs and seeds, CIFAR-10 only, no swap or spiking experiments, every other
    deviation from r0017.
- Visual: none (two short columns: "paper" and "my reproduction").

**Slide 18. Takeaways, then questions (1:00)**
- Message: Hebbian + predictive + decorrelation, each local to a layer, is enough to learn
  invariant features without labels, and each term prevents a specific failure. Then state what
  my reproduction confirmed and what it did not (from r0017).
- Content: three takeaways (one per term); one line on my reproduction's outcome; "Questions?"
  with code and paper links.
- Visual: the LPL schematic again, each term tagged with the failure it prevents.

### Backup slides (Q&A only, not timed)

- **B1.** Effect of crossover probability P on the single neuron (ED Fig. 8): LPL stays
  selective until P ≈ 0.5 (notes §2.4).
- **B2.** Paper vs code differences that matter: stop-gradient, constant factors, ε, LR
  schedule, test-set access during training, pixel line in the plotting notebook (notes,
  discrepancies 1–14).
- **B3.** Compute and hyperparameters of my runs: epochs, batch size, GPU hours, seeds
  (from r0010 / r0017).

r0021 prepares the Q&A answers; these backups give it something to point at.

---

## 3. Dependencies on other cards

| Slides | Needs | From |
|---|---|---|
| 2–7, 18 | schematics (ventral stream, swap protocol, BCM curve, collapse modes, LPL rule, layer-local) | r0019 |
| 8–11 | cropped paper panels with citations | r0019 |
| 12, B3 | final conditions, seeds, epochs, compute | r0010, r0011–r0014 |
| 13 | toy figures | r0015 |
| 14–16 | conv-net figures and the one-time test table | r0016 |
| 12, 16–18 | claims, which hypotheses held, deviations | r0017 |
| all | deck with speaker notes timed to §1 | r0020 |

---

## 4. Running long or short

- **Behind at a checkpoint by more than 30 s:** drop slide 11 (spiking nets, saves 0:30) and
  say one sentence about it on slide 10; then shorten slide 7 to the mapping table only (saves
  about 0:20). Do not cut from section C: the course brief asks for my own results.
- **If a reproduction result is missing or a run failed** when the deck is built: keep the slide
  and say so plainly ("this run did not finish / failed because …"), reassigning its time to
  slide 17. Do not replace it with a paper panel shown as if it were mine.
- **If a result goes against the paper:** the slide states that, with the seed spread, and
  slide 18 repeats it. This outline does not assume any result.
- **Ahead of time:** use the spare time on slide 15 (collapse diagnostics), the part of the
  results most useful for the questions in r0021.

## 5. Zoom practicalities

- Slide numbers on every slide, so questions can refer to them.
- A visible timer next to the shared window; check the four checkpoints in §1.
- PDF backup of the deck in case the slide software fails during screen-share (r0020).
- Figures readable at screen-share resolution: large axis labels, no more than about 5 bullets
  per slide.
