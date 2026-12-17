# Talk outline and time budget

**Talk:** Computational Neuroscience (course 20882) final project, Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks", *Nature Neuroscience* 26, 1906–1915.
**Format (course brief):** 20-minute presentation over Zoom (background, main results of the
paper, our own simulation results), then 10 minutes of questions.
**Presenters:** Hatem Saadallah (slides 1–8) and Nour Jennane (slides 9–16).
**Deck:** `presentation/lpl_talk.pptx` (PDF backup `lpl_talk.pdf`), built with
`node build_deck.js` from `presentation/`. **16 main slides in exactly 18:30 (1 110 s)**, plus
backups B1–B25 and references for the Q&A (not timed). The remaining 1:30 of the slot is for
Zoom, the handover at slide 9 and pauses.
**Speaker script:** `presentation/script.md`, written by the build from the same objects as the
PowerPoint notes: per slide, the speaker, the time, SAY (the exact spoken words), → NEXT (the
transition), MATH BOX, GRAPH and OPTIONAL (for questions). It also holds the per-slide timing
table. Rehearsal checklist: `presentation/rehearsal.md`.

## Revision (2026-12-17, second pass): theory depth and science-first framing

An examiner-style review of the deck (graded as a course examiner would) found that the
points were being lost on theory and framing, not on the work. Changes:

1. **New slide 8, "Why it works"** (replaces the methods slide, which is now backup B25). For
   one linear neuron the expected loss splits into a direction and a length: the weights point
   where the input changes least per unit of variance (slow feature analysis with decay), and
   the length is set by decay against the Hebbian push. A table shows why the noise level drops
   out (fast noise costs as much as it pays), what Pred. off and Hebb. off do, and predicts
   activity 3.43; slide 9 shows the measured value. The prediction is read from the toy
   config and the build stops if it is more than 2 % from the measured activity.
2. **Slide 5:** weight decay added to the objective; the Hebbian gradient (z − z̄)·x/σ² named
   as a covariance rule; the locality claim narrowed (in the deep net, the statistics are
   taken over a batch); the symmetric deep-net loss named in the math box.
3. **Slide 6:** "BCM-like sliding threshold" instead of "the same rule"; BCM's threshold is
   supralinear.
4. **Slides 12–16 lead with the science, then the caveat:** swap mechanism said (prediction
   pulls the responses to the swapped objects together), the failed pre-set protocol kept one
   line down; slide 13 uses a three-panel spiking figure (`spiking_talk`) and defines P1/P2,
   the neuron model and inhibitory plasticity; slide 14 is derived from slide 6's threshold;
   slide 11's dimensionality footer removed; take-home 3 is about the rule, not about us.
5. **Slide 7** defines χ and the swap number. **Q&A:** new answers on the derivation, what
   bounds the weights, why −log σ² is Hebbian, locality, the spiking rule, the swap mechanism,
   predictive coding, and MNIST as evidence that temporal order matters.

Times changed: slide 8 0:45 → 1:20; slide 9 1:25 → 1:15; slide 12 1:35 → 1:20; slide 13
1:35 → 1:25. Still 18:30; Hatem 8:55, Nour 9:35.

## Revision (2026-12-17): 16 slides, 18:30, structured script

Major changes from the 20-slide, 19:00 deck:

1. **Background merged and trimmed** (old slides 2–9, 7:15 → new 2–6, 6:05, with the LPL rule
   now given more room). The Li & DiCarlo swap moves into the slowness slide as two spoken
   sentences; its schematic moves to the swap result (slide 12). Hebbian/Oja and "make views
   agree" share one figure (slide 4, new `why_fail`). The BCM reading and the layer-local
   architecture share slide 6.
2. **The paper's results are one slide** (slide 7: four findings as text cards with the paper's
   numbers). The paper's own figures are in backup (B6–B8).
3. **A methods slide** (slide 8, new `methods_pipeline`): two views stand in for time, LPL
   trains without labels, the probe is the only step that sees labels, the test set is scored
   once.
4. **More time for our results:** slides 9–14 get 8:25 (old slides 13–19 had 7:20). The single
   neuron is one slide (Fig. 2c moves to B9); the STDP phase map is replaced on the main slide
   by its simplest slice (new `stdp_phase_slice`), with the full map in B19.
5. **Math boxes on the slides:** the LPL objective with its three terms colour-coded
   (predictive blue, Hebbian orange, decorrelation green; slide 5) and the BCM form with
   Θ(t) = z̄ + (σ<sub>z</sub>²/λ) dz/dt (slide 6). Each box has the equation, one line naming
   the symbols, and one sentence of meaning. The derivation is backup B4; the participation
   ratio formula is on B12.
6. **Structured speaker script** for every main slide (see above). SAY never reads a formula
   aloud; every results slide goes question → setup → result → interpretation, and its GRAPH
   block says what each axis shows and which curve matters.
7. **Two speakers, one handover:** the build checks the order H 1–8, N 9–16.
8. **Honesty points kept on the slides and in SAY:** 59.7 % is the 4-seed mean and 60.2 % the
   matched 3-seed mean (slide 11); 81.7 % is supervised layer-local, 87.1 % supervised end to
   end (slides 7, 10); the planned swap protocol failed and that verdict stands (slide 12); the
   STDP threshold explanation is a hypothesis, unverified and post hoc (slide 14); the
   dimensionality mismatch with the published figure is on slide 11's footer and slide 15;
   augmentations stand in for time (slides 8, 16).
9. **Closing:** slide 15 summarises (reproduced / diverged / in backup); slide 16 gives three
   take-home messages and "Thanks, questions?".

No experiment was re-run and no number changed. Every number of ours on a slide or in the
script is read at build time from a recorded file, and the build stops if a stated outcome no
longer matches the data (one guard added: LPL ahead of VICReg in every seed). The previous
outlines (2026-12-11 restructure, 2026-12-17 visual review) are in the git history.

Sources for every slide's content:
- paper facts and target numbers: `research/papers/halvagal-zenke-2023-notes.md`;
- background: `research/papers/background-notes.md`;
- our numbers: `research/experiments/results.md`, which names the run and file for each, and
  the recorded files the build reads (`deck_data.js` lists them).

---

## 1. Time budget

The build refuses any main slide outside 105–150 spoken words per minute (SAY + → NEXT only),
any total other than 18:30, and any speaker order other than H 1–8, N 9–16. Per-slide times,
words and pace: the table at the top of `script.md`.

| Section | Slides | Speaker | Time | Ends at |
|---|---|---|---|---|
| A. Motivation and background | 1–4 | Hatem | 3:40 | **3:40** |
| B. The LPL rule, the paper, why it works | 5–8 | Hatem | 5:15 | **8:55** |
| C. Our results and extensions | 9–14 | Nour | 7:50 | **16:45** |
| D. Summary and take-home messages | 15–16 | Nour | 1:45 | **18:30** |
| **Total** | **16** | Hatem 8:55, Nour 9:35 | **18:30** | |
| Slack (Zoom, handover, pauses) | – | – | 1:30 | 20:00 |
| Backup (Q&A only) | B1–B25, references | – | – | – |

---

## 2. Slide-by-slide outline

Layout rule for every main slide: an assertion title, one hero figure or one math box, one
takeaway line; dark mode, figures on white mats, plain English.

### A. Motivation and background (Hatem)

1. **Title (0:30).** The research question as subtitle: can a local, unsupervised plasticity
   rule learn invariant object representations?
2. **Ventral stream (1:00).** Selectivity and tolerance rise together; untangling; a linear
   readout is our benchmark.
3. **Slowness (1:00).** Identity changes slowly, pixels fast: a free teaching signal (Földiák,
   SFA). Li & DiCarlo's swap experiment, said in two sentences.
4. **Why each idea alone fails (1:10).** `why_fail`: Oja follows the largest variance; "make
   two views agree" collapses to a point.

### B. The rule, the paper, why it works (Hatem)

5. **LPL objective (1:40).** Math box with the colour-coded objective plus weight decay;
   three columns, one per term: what it does, its formula, what fails without it. Takeaway:
   the Hebbian gradient (z − z̄)·x/σ² is a covariance rule.
6. **BCM-like threshold and layer-local (1:15).** Math box with the BCM form and Θ(t);
   `layer_local` schematic; autodiff gives the local gradient inside a block, no gradient
   crosses between blocks.
7. **What the paper shows (1:00).** Four cards: single neuron χ ≈ 0.73; CIFAR-10 59.4 %
   (pixels 35.9 %, supervised layer-local 81.7 %); swap ≈ 0.3; spiking + STDP window.
8. **Why it works (1:20).** Math box `eq_why_works`: the single-neuron loss, the direction
   with the least (change + η_w/2)/variance, and the length 1/√(c + η_w/2). Table: slow x 0.08,
   fast y > 1 at every σ_y. Pred. off flips at σ_y ≈ 1; Hebb. off goes silent; predicted
   activity 3.43. Ends with the handover line.

### C. Our results and extensions (Nour)

9. **Single neuron (1:15).** Criteria and seeds in one sentence. Our Fig. 2b: LPL χ 0.70–0.74
   at every noise level; Hebbian-only rules flip near σ<sub>y</sub> ≈ 1, as slide 8 predicts;
   predictive-only activity collapses; LPL activity 3.41 against 3.43 predicted (Fig. 2c in
   B9).
10. **CIFAR-10 (1:30).** Readout by layer with the paper's points; Table 1 next to ours:
    59.7 / 59.4, 69.9 / 70.4, 66.0 / 67.4, 87.1 / 87.1, all within 1.5 points; labels only in
    the probe. The grey dashed curve is supervised **layer-local** (82.0 %, labelled so in the
    figure and said aloud), not the 87.1 % end-to-end row of the table.
11. **VICReg extension (1:05).** 54.5 % vs LPL 60.2 % (seeds 0–2, same 10k probe), +5.65 pp,
    LPL ahead in every seed; untuned, no expander, no general claim.
12. **Swap (1:20).** `swap_compact` schematic, the outcome statements and the STL-10 figure.
    Mechanism: prediction pulls the responses to the swapped objects together. Authors'
    notebook protocol: 0.67 CIFAR-10, 0.55 STL-10, about half the paper's drop; post hoc,
    because our protocol fixed in advance failed (1.10).
13. **Spiking network and STDP (1:25).** `spiking_talk` (selectivity, rate, dimensionality)
    and the STDP window; LIF network, P1/P2, online mean and variance, inhibitory plasticity
    as decorrelation. 7 of 7 criteria in 4 seeds; STDP: frequency dependence and
    metaplasticity replicate, the window at the default 20 Hz does not.
14. **STDP extension (1:15).** `stdp_phase_slice` (σ² = 0.1, 7 initial means from the
    56-setting sweep): causal Δw changes sign between 15 and 20 Hz; 5–15 Hz is classic
    Hebbian on this slice; 20 Hz depresses. Read from slide 6's threshold (a higher initial
    rate estimate raises Θ), the same mechanism as the metaplasticity effect; post hoc,
    untested.

### D. Summary (Nour)

15. **The core claims reproduce; three results diverge in part (1:05).** Three columns: reproduced, diverged, in
    backup.
16. **Take-home messages (0:40).** Three messages, "Thanks, questions?", the limitation line.

### Backup slides (Q&A only, not timed)

| # | Backup | Content |
|---|---|---|
| B1 | Hebbian learning, Oja and BCM | `hebbian_bcm.png` |
| B2 | Two-view learning and collapse | `ssl_collapse.png` |
| B3 | The LPL rule on one neuron | `lpl_rule.png` |
| B4 | From the LPL rule to a BCM threshold | `eq_derivation` math box, Eq. 1 → Eq. 2 |
| B5 | LPL, SFA and VICReg | `lpl_mapping.png` |
| B6 | Paper: single neuron | paper Fig. 2a–c |
| B7 | Paper: CIFAR-10 readout by layer | paper ED Fig. 9b |
| B8 | Paper: swap | paper Fig. 4a–c |
| B9 | Our Fig. 2c: activity collapse | `fig2c_activity_over_training.png` |
| B10 | Single neuron with crossovers | ED Fig. 8a–b |
| B11 | CIFAR-10 last-layer table | every condition vs Table 1 / ED 9 |
| B12 | CIFAR-10 collapse diagnostics | `collapse_diagnostics.png` + participation ratio formula |
| B13 | VICReg per seed | per-seed table; superseded 40k-probe number |
| B14 | Training curves | `training_curves.png` |
| B15 | Swap runs | the three runs vs the paper |
| B16 | Spiking network | `spiking_summary.png` + the seven criteria |
| B17 | STDP frequency and initial mean | `fig6_frequency.png`, `fig6_initial_mean.png` |
| B18 | STDP windows | `ed7_sigma2_windows.png` |
| B19 | STDP phase map | `stdp_phase_diagram.png`, 56 settings |
| B20 | STL-10, exploratory | modified protocol, table |
| B21 | 3D Shapes, exploratory | readout and similarity, table |
| B22 | MNIST toy digits, sound | `selectivity.png` |
| B23 | Paper vs code differences | table |
| B24 | Setup and compute | hyperparameters, exceptions, hardware |
| B25 | How we tested it | `methods_pipeline.png`, criteria, seeds, probe |
| – | References | |

Main slides refer to backups by key (`bref` in `deck_backup.js`), so their numbers follow the
order above automatically.

---

## 3. Running long or short

Checkpoints: **3:40** after slide 4, **8:55** after slide 8 (handover), **15:30** after
slide 13.

- **Behind by more than 20 s at 3:40 or 8:55.** Hatem cuts, in this order:
  1. Slide 5: drop "Two things to notice …" to the end (saves about 0:25).
  2. Slide 2: drop the Hung and Yamins sentences (saves about 0:20).
  3. Slide 7: give only the four headline numbers, not the comparisons (saves about 0:15).
  4. Slide 6: drop the end-to-end sentence (saves about 0:05).
- **Behind at 15:30.** Nour drops the "In short" sentence on slide 15 and, on slide 13, the
  sentence on how the spiking rule tracks its mean and variance. Never cut a caveat: the list in `rehearsal.md` is said every time.
- **Ahead of time:** open B11 (full CIFAR-10 table) or B19 (the full phase map) only if asked.
- **If a stated result changes when the deck is rebuilt:** the build stops with an error; the
  slide is rewritten, never patched.

## 4. Zoom practicalities

- Slide numbers on every slide, so questions can refer to them; backups are numbered B1–B25.
- A visible timer next to the shared window; check the checkpoints above.
- PDF backup of the deck in case the slide software fails during screen-share.
- Q&A preparation: `presentation/qa-prep.md`.
