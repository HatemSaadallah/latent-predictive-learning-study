# Talk outline and time budget

**Talk:** Computational Neuroscience (course 20882) final project, Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks", *Nature Neuroscience* 26, 1906–1915.
**Format (course brief):** 20-minute presentation over Zoom (background, main results of the
paper, our own simulation results), then 10 minutes of questions.
**Presenters:** Hatem Saadallah and Nour Jennane.
**Deck:** `presentation/lpl_talk.pptx` (PDF backup `lpl_talk.pdf`), built with
`node build_deck.js` from `presentation/`. **20 main slides in exactly 19:00 (1 140 s)**, plus
13 backup slides and references for the Q&A (not timed). The last minute of the 20-minute slot
is left for Zoom screen-sharing and slide changes.

**Revision (2026-12-17): visual review.** A full read of the deck found the numbers right and
the visuals inconsistent. Changes: the four-pillars agenda slide is cut and slide 10 trimmed to
0:50, so the script runs 19:00 and leaves a minute of slack; slide 7 no longer promises that the
term colours hold for the whole talk, and slide 10 says once that the paper draws LPL orange and
our plots draw it pink (slide 16's VICReg figure now does too, with VICReg in brown); slide 5
writes the neuron's output as z, as slide 7 does; slide 11 says "supervised layer-local
training (81.7 %)" so it does not look like it contradicts slide 15's end-to-end 87.1 %;
Eq. 1 on slide 7 is about twice as large; slide 18's two STDP panels sit side by side and the
figure labels are fixed (no overlapping Δt labels, no cut-off axis labels); slide 19's takeaway
fits one line and its legend uses plain names; the closing slide is a three-column summary
with "Thanks, questions?"; figure labels show σ<sub>y</sub>, w<sub>init</sub> and
t<sub>post</sub> − t<sub>pre</sub> as maths, not code. Slide numbers below are the new ones.

**Restructure (2026-12-11): four-pillar main deck, exploratory backups** (slide numbers in this
paragraph are the old ones). The reviewer's main
critique was that eight slides carried ten workstreams, leaving slides 13–20 under a minute
each. The results section now covers four core pillars of the paper (single neuron; CIFAR-10
VGG-11 against Table 1; IT swap; spiking network + STDP), plus our STDP phase map, with one
idea per slide. STL-10 and 3D Shapes (exploratory) and MNIST (sound, matching `README.md`)
moved to backups B7–B9.
Slides 1–12 are unchanged in content and timing (one sentence of slide 11's notes now points
to slide 16 instead of the backups).

Every number of ours is read at build time from a recorded file; the build refuses to run if
an outcome the slides state stops matching the data. New sources in this restructure:
`summary_tables/e2e_contrastive_summary.csv` (slide 16, cross-checked against the test
records), `summary_tables/vicreg_val10k_vs_lpl.csv` and
`table_s2/runs/test-eval-vicreg-val10k/metrics.jsonl` (slide 17, B2, B10: VICReg's probe on the
same 10k validation images as LPL's), `shapes3d/figures/shapes3d_summary.csv` and
`summary_tables/shapes3d_val_test.csv` (B8), `stl10/config.yaml` (B7, B13). The stale 40k-probe
VICReg number (55.56 %) appears only in B10, labelled as superseded. Paper values come from
`PAPER` in `build_deck.js` and `PAPER_MORE` in `deck_results.js`, each with its source.

Sources for every slide's content:
- paper facts and target numbers: `research/papers/halvagal-zenke-2023-notes.md`;
- background: `research/papers/background-notes.md`;
- our numbers: `research/experiments/results.md`, which names the run and file for each, and
  the recorded files listed above.

---

## 1. Time budget

Word targets assume about 130 spoken words per minute; `build_deck.js` refuses any main slide
outside 105–150 wpm and any total other than 19:00. Word counts are the build's own (words
after the time tag; a number inserted at build time counts as one word).

| Section | Deck slides | Time | Ends at |
|---|---|---|---|
| A. Motivation and background | 1–6 | 4:55 | **4:55** |
| B. The LPL rule and the paper's results | 7–12 | 5:45 | **10:40** |
| C. Our reproduction: four pillars + phase map | 13–19 | 7:20 | **18:00** |
| D. Summary and questions | 20 | 1:00 | **19:00** |
| **Total** | **20** | **19:00** | |
| Slack for Zoom (screen-share, slide changes) | – | 1:00 | 20:00 |
| Backup (Q&A only) | B1–B13, references | – | – |

### Per-slide budget

| # | Slide | Sec. | Time | s | Ends at | Words (notes) | wpm |
|---|---|---|---|---|---|---|---|
| 1 | Title and the question | A | 0:20 | 20 | 0:20 | 41 | 123 |
| 2 | Ventral stream: objects become linearly separable | A | 1:00 | 60 | 1:20 | 129 | 129 |
| 3 | Slowness: a free teaching signal | A | 0:40 | 40 | 2:00 | 83 | 125 |
| 4 | Li & DiCarlo swap protocol | A | 0:35 | 35 | 2:35 | 77 | 132 |
| 5 | Hebbian learning, Oja and BCM | A | 1:10 | 70 | 3:45 | 159 | 136 |
| 6 | SSL and collapse | A | 1:10 | 70 | 4:55 | 143 | 123 |
| 7 | The LPL rule | B | 1:40 | 100 | 6:35 | 203 | 122 |
| 8 | LPL as a BCM rule; SFA and VICReg | B | 0:35 | 35 | 7:10 | 72 | 123 |
| 9 | Layer-local deep networks | B | 0:25 | 25 | 7:35 | 57 | 137 |
| 10 | Paper: single neuron (Fig. 2a–c) | B | 0:50 | 50 | 8:25 | 113 | 136 |
| 11 | Paper: deep nets (ED Fig. 9b) | B | 1:30 | 90 | 9:55 | 195 | 130 |
| 12 | Paper: swap (Fig. 4) | B | 0:45 | 45 | 10:40 | 98 | 131 |
| 13 | Pillar 1: our neuron stays selective (Fig. 2b, ED Fig. 8) | C | 1:05 | 65 | 11:45 | 138 | 127 |
| 14 | Pillar 1: without the Hebbian term it goes silent (Fig. 2c) | C | 0:40 | 40 | 12:25 | 87 | 131 |
| 15 | Pillar 2: CIFAR-10 Table 1, all four rows within 1.5 points | C | 1:05 | 65 | 13:30 | 134 | 124 |
| 16 | Pillar 2: default layer-local VICReg reads out below LPL (block by block, L8) | C | 1:15 | 75 | 14:45 | 157 | 126 |
| 17 | Pillar 3: swap fails as planned, works post hoc | C | 1:05 | 65 | 15:50 | 131 | 121 |
| 18 | Pillar 4: spiking network + STDP | C | 1:10 | 70 | 17:00 | 147 | 126 |
| 19 | Extension #1: STDP phase map | C | 1:00 | 60 | 18:00 | 132 | 132 |
| 20 | Summary and questions | D | 1:00 | 60 | **19:00** | 135 | 135 |
| | **Total** | | **19:00** | **1 140** | | | |

Check: 20 + 60 + 40 + 35 + 70 + 70 = 295 s (slides 1–6); 100 + 35 + 25 + 50 + 90 + 45 = 345 s
(slides 7–12); 65 + 40 + 65 + 75 + 65 + 70 + 60 = 440 s (slides 13–19); 60 s (slide 20);
295 + 345 + 440 + 60 = 1 140 s.

---

## 2. Slide-by-slide outline

Layout rule for every main slide: an assertion title, one hero figure (two halves or a stack
where stated), one takeaway line; dark mode, no boxes, plain English, no criterion IDs.

### Section A. Motivation and background (slides 1–6, 4:55)

1. **Title (0:20).** Can a local, unsupervised plasticity rule learn invariant object
   representations? Paper, authors, presenters.
2. **Ventral stream (1:00).** Selectivity and tolerance rise together; untangling; linear
   readout is our benchmark. Schematic.
3. **Slowness (0:40).** Identity changes slowly, pixels fast: a free teaching signal (Földiák,
   SFA). Schematic.
4. **Swap protocol (0:35).** Li & DiCarlo 2008: an hour of swapped views lowers IT selectivity
   at the swap position only. Schematic.
5. **Hebbian / BCM (1:10).** Oja finds the largest-variance direction; BCM's sliding threshold.
   The neuron's output is written z, as on slide 7.
6. **SSL collapse (1:10).** "Make two views agree" collapses; SimCLR and VICReg avoid it; can a
   local rule?

### Section B. The rule and the paper (slides 7–12, 5:45)

7. **LPL rule (1:40).** Predictive, Hebbian ÷ variance, decorrelation; one colour per term on
   this slide (the term colours are not reused as a talk-wide code). Eq. 1 large, across the top.
8. **Mapping (0:35).** LPL is a BCM rule whose threshold tracks dz/dt; same ingredients as SFA
   and VICReg.
9. **Layer-local (0:25).** One LPL loss per block, no gradient between blocks.
10. **Paper single neuron (0:50).** Fig. 2a–c. One line under the figure: in the paper's
    figures LPL is orange; in ours it is pink.
11. **Paper deep nets (1:30).** ED Fig. 9b; ablations; Table 1 shown next to ours on slide 15.
    Takeaway: below supervised *layer-local* training (81.7 %); the 87.1 % on slide 15 is
    supervised end to end.
12. **Paper swap (0:45).** Fig. 4.

### Section C. Our reproduction (slides 13–19, 7:20)

The four-pillars agenda slide was cut on 2026-12-17; slide 13's notes now open with one
sentence saying we rebuilt four core pieces of the paper, each with criteria fixed in advance.

13. **Pillar 1, single neuron (1:05).** Our Fig. 2b (`toy/figures/fig2b_selectivity_vs_noise.png`):
    LPL χ ≥ 0.70 at every σ<sub>y</sub> (paper ≈ 0.73); Hebbian-only rules flip near σ<sub>y</sub> ≈ 1. ED Fig. 8
    reproduces too (B1).
14. **Pillar 1, collapse (0:40).** Our Fig. 2c: predictive-only activity collapses towards
    zero; collapse shows in activity, not in selectivity.
15. **Pillar 2, CIFAR-10 Table 1 (1:05).** Left: our readout by layer with the paper's LPL
    points. Right: a four-row table, ours vs paper (`e2e_contrastive_summary.csv`, n = 4):
    layer-local LPL 59.7 vs 59.4; end-to-end LPL 69.9 vs 70.4; layer-local contrastive 66.0 vs
    67.4; end-to-end supervised 87.1 vs 87.1. The build checks every row is within 1.5 points.
16. **Pillar 2, VICReg vs LPL (1:15).** Title: "Default layer-local VICReg reads out below
    LPL, block by block and at L8", matching the hero `table_s2/figures/vicreg_vs_lpl.png`
    (A: readout by block; B: final block L8; LPL pink, VICReg brown). Extension #2: layer-local VICReg at default
    coefficients (25, 25, 1) scores 54.5 % vs matched LPL 60.2 % (seeds 0–2, same 10k
    validation probe), +5.65 pp, every seed; untuned, n = 3. The figure has no dimensionality
    panel, so the dimensionality mismatch is in the spoken notes and the footer only, pointing
    to B6: our LPL 34.2 vs Pred. off 23.4 (every seed); the authors' notebook shows ≈ 34 and
    ≈ 23; the published ED Fig. 9c shows ≈ 14.5 and ≈ 27 (`results.md` §2.5). Footer kept
    short, units joined to numbers by non-breaking spaces so "pp" cannot wrap alone.
17. **Pillar 3, IT swap (1:05).** Hero: STL-10 notebook-protocol swap figure. The run fixed in
    advance failed (1.10 vs paper ≈ 0.3); the authors' notebook protocol, post hoc, meets every
    criterion in every seed (0.67 CIFAR-10, 0.55 STL-10), with a drop about half the paper's
    (33–45 % vs ≈ 70 %).
18. **Pillar 4, spiking + STDP (1:10).** Top: `spiking_summary.png` (Fig. 5, 20/20 runs, 7/7
    criteria in 4/4 seeds). Bottom: our Fig. 6a window and frequency panel, side by side. One deterministic
    STDP run (identical seeds): frequency dependence and metaplasticity replicate; the causal
    window fails at the default initial mean of 20 Hz (peak +12.63 ms, just below zero).
19. **Extension #1, STDP phase map (1:00).** Hero: `stdp_phase_diagram.png`. Causal Δw changes
    sign between 15 and 20 Hz; 10–15 Hz gives the textbook biphasic window; the default 20 Hz is
    the first cell past the boundary; σ² = 100 is anti-Hebbian across the row. A BCM-like
    reading, as a hypothesis; post hoc and descriptive; the falsified verdict stands.

### Section D. Summary (slide 20, 1:00)

20. **Summary and questions (1:00).** No figure: three columns. Reproduced: single neuron,
    Table 1, spiking network. Diverged: dimensionality (notebook vs published figure), the STDP
    window at the default setting, the swap effect (post hoc protocol, about half the size). In
    backup: MNIST (sound); STL-10 and 3D Shapes (exploratory); B1–B13. "Thanks, questions?"
    across the bottom. The notes still say that augmentations stand in for time.

### Backup slides (Q&A only, not timed)

| # | Backup | Content and source |
|---|---|---|
| B1 | Single neuron with crossovers | ED Fig. 8a–b (`toy/figures`) |
| B2 | CIFAR-10 full last-layer table | every condition vs Table 1 / ED 9; VICReg 54.5 % on the same 10k probe (apples to apples) |
| B3 | Swap runs table | three runs vs paper, from `swap/figures` CSVs |
| B4 | STDP initial mean and σ² windows | `fig6_initial_mean.png`, `ed7_sigma2_windows.png`; one deterministic run |
| B5 | Fig. 5 network | `spiking_summary.png` + per-criterion table; cutoffs reviewed and adopted 2026-12-11 |
| B6 | CIFAR-10 collapse diagnostics | `collapse_diagnostics.png`; the two failed collapse criteria |
| B7 | STL-10, exploratory, modified protocol | `stl10/figures/stl10_summary.png` + table; batch 256, 100k unlabelled images, 4k-image probe, 400 epochs, 3 seeds |
| B8 | 3D Shapes, exploratory | `edfig4c.png` (with Pixels bar) + `edfig5c.png`; val / test table: shape readout LPL 91.8 / 91.3 % vs Pixels 98.5 / 98.1 %; hue-only ρ (post hoc) LPL 0.973 / 0.974 vs Pred. off 0.067 / 0.039, Pixels 0.010 / 0.006; 78 epochs; shape cutoff falsified; six-factor topology test unjudged |
| B9 | MNIST toy digits, sound | `mnist-s4-815120/figures/selectivity.png` |
| B10 | Extension #2 details | per-seed VICReg vs LPL on the 10k probe; first harness (40k-image probe) 55.56 %, superseded; "VICReg at default coefficients (25, 25, 1) scores lower", n = 3, untuned |
| B11 | Training curves | `training_curves.png` |
| B12 | Paper vs code differences | table |
| B13 | Setup and compute | nothing tuned; explicit exceptions: STL-10 batch 256 / 400 epochs / 100k unlabelled, 3D Shapes 78 epochs |
| – | References | |

The former B9 (phase diagram) is now main slide 19, so it is no longer duplicated in the
backups.

---

## 3. Running long or short

- **Behind by more than 30 s at 10:40 (after slide 12)**, cut in this order:
  1. Slide 5 (Hebbian / BCM): say only "Oja finds the largest-variance direction; BCM's sliding
     threshold keeps activity in range" (saves about 0:30).
  2. Slide 6 (SSL collapse): skip the SimCLR / VICReg sentence (saves about 0:15).
  3. Slide 11 (paper deep nets): name the three ablation failures in one sentence (saves
     about 0:20).
  4. Slide 10 (paper single neuron): skip the setup, go straight to panels b and c (saves
     about 0:10).
  Do not cut from slides 13–20: the course brief asks for our own results. The minute of slack
  after 19:00 is for Zoom; it is not a reason to talk longer.
- **Ahead of time:** open backup B2 (full CIFAR-10 table) or B6 (collapse diagnostics).
- **If a stated result changes when the deck is rebuilt:** the build stops with an error; the
  slide is rewritten, never patched with a paper panel shown as ours.

## 4. Zoom practicalities

- Slide numbers on every slide, so questions can refer to them.
- A visible timer next to the shared window; check the checkpoints in §1.
- PDF backup of the deck in case the slide software fails during screen-share.
- Q&A preparation: `presentation/qa-prep.md`.
