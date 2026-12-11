# Talk outline and time budget

**Talk:** Computational Neuroscience (course 20882) final project, Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks", *Nature Neuroscience* 26, 1906–1915.
**Format (course brief):** 20-minute presentation over Zoom (background, main results of the
paper, our own simulation results), then 10 minutes of questions.
**Presenters:** Hatem Saadallah and Nour Jennane.
**Deck:** `presentation/lpl_talk.pptx` (PDF backup `lpl_talk.pdf`), built with
`node build_deck.js` from `presentation/`. **21 main slides in exactly 20:00 (1 200 s)**, plus
13 backup slides and references for the Q&A (not timed).

**Restructure (2026-12-11): four-pillar main deck, exploratory backups.** The reviewer's main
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
outside 105–150 wpm and any total other than 20:00. Word counts for slides 13–21 were counted by
hand (words after the time tag; a number inserted at build time counts as one word); slides
1–12 show the target at 130 wpm.

| Section | Deck slides | Time | Ends at |
|---|---|---|---|
| A. Motivation and background | 1–6 | 4:55 | **4:55** |
| B. The LPL rule and the paper's results | 7–12 | 6:15 | **11:10** |
| C. Our reproduction: four pillars + phase map | 13–20 | 7:50 | **19:00** |
| D. Takeaways and honest limits | 21 | 1:00 | **20:00** |
| **Total** | **21** | **20:00** | |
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
| 7 | The LPL rule | B | 1:45 | 105 | 6:40 | 218 | 125 |
| 8 | LPL as a BCM rule; SFA and VICReg | B | 0:35 | 35 | 7:15 | 72 | 123 |
| 9 | Layer-local deep networks | B | 0:25 | 25 | 7:40 | 57 | 137 |
| 10 | Paper: single neuron (Fig. 2a–c) | B | 1:15 | 75 | 8:55 | 162 | 130 |
| 11 | Paper: deep nets (ED Fig. 9b) | B | 1:30 | 90 | 10:25 | 194 | 129 |
| 12 | Paper: swap (Fig. 4) | B | 0:45 | 45 | 11:10 | 98 | 131 |
| 13 | Overview: four core pillars | C | 0:35 | 35 | 11:45 | 78 | 134 |
| 14 | Pillar 1: our neuron stays selective (Fig. 2b, ED Fig. 8) | C | 1:00 | 60 | 12:45 | 123 | 123 |
| 15 | Pillar 1: without the Hebbian term it goes silent (Fig. 2c) | C | 0:40 | 40 | 13:25 | 87 | 131 |
| 16 | Pillar 2: CIFAR-10 Table 1, all four rows within 1.5 points | C | 1:05 | 65 | 14:30 | 136 | 126 |
| 17 | Pillar 2: default layer-local VICReg reads out below LPL (block by block, L8) | C | 1:15 | 75 | 15:45 | 157 | 126 |
| 18 | Pillar 3: swap fails as planned, works post hoc | C | 1:05 | 65 | 16:50 | 133 | 123 |
| 19 | Pillar 4: spiking network + STDP | C | 1:10 | 70 | 18:00 | 148 | 127 |
| 20 | Extension #1: STDP phase map | C | 1:00 | 60 | 19:00 | 132 | 132 |
| 21 | Takeaways and honest limits | D | 1:00 | 60 | **20:00** | 135 | 135 |
| | **Total** | | **20:00** | **1 200** | | | |

Check: 20 + 60 + 40 + 35 + 70 + 70 + 105 + 35 + 25 + 75 + 90 + 45 = 670 s (slides 1–12);
35 + 60 + 40 + 65 + 75 + 65 + 70 + 60 + 60 = 530 s (slides 13–21); 670 + 530 = 1 200 s.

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
6. **SSL collapse (1:10).** "Make two views agree" collapses; SimCLR and VICReg avoid it; can a
   local rule?

### Section B. The rule and the paper (slides 7–12, 6:15)

7. **LPL rule (1:45).** Predictive, Hebbian ÷ variance, decorrelation; one colour per term.
8. **Mapping (0:35).** LPL is a BCM rule whose threshold tracks dz/dt; same ingredients as SFA
   and VICReg.
9. **Layer-local (0:25).** One LPL loss per block, no gradient between blocks.
10. **Paper single neuron (1:15).** Fig. 2a–c.
11. **Paper deep nets (1:30).** ED Fig. 9b; ablations; Table 1 shown next to ours on slide 16.
12. **Paper swap (0:45).** Fig. 4.

### Section C. Our reproduction (slides 13–20, 7:50)

13. **Overview: four core pillars (0:35).** Plain-English list: (1) a single neuron, (2) a deep
    network on CIFAR-10 against Table 1, (3) the IT swap experiment, (4) a spiking network and
    STDP; one line: "In backup: MNIST (sound); STL-10 and 3D Shapes (exploratory)." No table,
    no criterion IDs.
14. **Pillar 1, single neuron (1:00).** Our Fig. 2b (`toy/figures/fig2b_selectivity_vs_noise.png`):
    LPL χ ≥ 0.70 at every σ_y (paper ≈ 0.73); Hebbian-only rules flip near σ_y ≈ 1. ED Fig. 8
    reproduces too (B1).
15. **Pillar 1, collapse (0:40).** Our Fig. 2c: predictive-only activity collapses towards
    zero; collapse shows in activity, not in selectivity.
16. **Pillar 2, CIFAR-10 Table 1 (1:05).** Left: our readout by layer with the paper's LPL
    points. Right: a four-row table, ours vs paper (`e2e_contrastive_summary.csv`, n = 4):
    layer-local LPL 59.7 vs 59.4; end-to-end LPL 69.9 vs 70.4; layer-local contrastive 66.0 vs
    67.4; end-to-end supervised 87.1 vs 87.1. The build checks every row is within 1.5 points.
17. **Pillar 2, VICReg vs LPL (1:15).** Title: "Default layer-local VICReg reads out below
    LPL, block by block and at L8", matching the hero `table_s2/figures/vicreg_vs_lpl.png`
    (A: readout by block; B: final block L8). Extension #2: layer-local VICReg at default
    coefficients (25, 25, 1) scores 54.5 % vs matched LPL 60.2 % (seeds 0–2, same 10k
    validation probe), +5.65 pp, every seed; untuned, n = 3. The figure has no dimensionality
    panel, so the dimensionality mismatch is in the spoken notes and the footer only, pointing
    to B6: our LPL 34.2 vs Pred. off 23.4 (every seed); the authors' notebook shows ≈ 34 and
    ≈ 23; the published ED Fig. 9c shows ≈ 14.5 and ≈ 27 (`results.md` §2.5). Footer kept
    short, units joined to numbers by non-breaking spaces so "pp" cannot wrap alone.
18. **Pillar 3, IT swap (1:05).** Hero: STL-10 notebook-protocol swap figure. The run fixed in
    advance failed (1.10 vs paper ≈ 0.3); the authors' notebook protocol, post hoc, meets every
    criterion in every seed (0.67 CIFAR-10, 0.55 STL-10), with a drop about half the paper's
    (33–45 % vs ≈ 70 %).
19. **Pillar 4, spiking + STDP (1:10).** Top: `spiking_summary.png` (Fig. 5, 20/20 runs, 7/7
    criteria in 4/4 seeds). Bottom: our Fig. 6a window and frequency panel. One deterministic
    STDP run (identical seeds): frequency dependence and metaplasticity replicate; the causal
    window fails at the default initial mean of 20 Hz (peak +12.63 ms, just below zero).
20. **Extension #1, STDP phase map (1:00).** Hero: `stdp_phase_diagram.png`. Causal Δw changes
    sign between 15 and 20 Hz; 10–15 Hz gives the textbook biphasic window; the default 20 Hz is
    the first cell past the boundary; σ² = 100 is anti-Hebbian across the row. A BCM-like
    reading, as a hypothesis; post hoc and descriptive; the falsified verdict stands.

### Section D. Takeaways (slide 21, 1:00)

21. **Takeaways and honest limits (1:00).** Reproduced cleanly: single neuron, Table 1, spiking
    network. Diverged: dimensionality (notebook vs published figure), the STDP window at the
    default setting, the swap effect (post hoc protocol, about half the size). One line: in the
    backups, MNIST (sound); STL-10 and 3D Shapes (exploratory). Augmentations still
    stand in for time. Questions.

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

The former B9 (phase diagram) is now main slide 20, so it is no longer duplicated in the
backups.

---

## 3. Running long or short

- **Behind by more than 30 s at 11:10 (after slide 12)**, cut in this order:
  1. Slide 5 (Hebbian / BCM): say only "Oja finds the largest-variance direction; BCM's sliding
     threshold keeps activity in range" (saves about 0:30).
  2. Slide 6 (SSL collapse): skip the SimCLR / VICReg sentence (saves about 0:15).
  3. Slide 11 (paper deep nets): name the three ablation failures in one sentence (saves
     about 0:20).
  4. Slide 10 (paper single neuron): skip the setup, go straight to panels b and c (saves
     about 0:15).
  Do not cut from slides 13–21: the course brief asks for our own results.
- **Ahead of time:** open backup B2 (full CIFAR-10 table) or B6 (collapse diagnostics).
- **If a stated result changes when the deck is rebuilt:** the build stops with an error; the
  slide is rewritten, never patched with a paper panel shown as ours.

## 4. Zoom practicalities

- Slide numbers on every slide, so questions can refer to them.
- A visible timer next to the shared window; check the checkpoints in §1.
- PDF backup of the deck in case the slide software fails during screen-share.
- Q&A preparation: `presentation/qa-prep.md`.
