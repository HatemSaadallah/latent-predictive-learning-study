# Rehearsal checklist

For the 20-minute Zoom talk: 16 main slides, 18:30 of script, Hatem on slides 1–8 and Nour on
9–16. The exact words are in `script.md` (SAY and → NEXT); timing table at its top.

## Before the first run-through

- [ ] Each speaker reads their half of `script.md` aloud once, slowly, with no timer.
- [ ] Practise the hard names and symbols: Halvagal, Zenke, Földiák, Θ ("theta"),
      σ ("sigma"), λ ("lambda"), χ ("chi"). SAY never reads a formula: point at the math box.
- [ ] For every results slide (9–14), each of you can say without notes what the x-axis and
      y-axis show and which curve matters (the GRAPH block).
- [ ] Both of you can redo slide 8's argument on paper in two minutes: the loss, the split
      into direction and length, the table, and the predicted 3.43. It is the answer to the
      most likely theory question (`qa-prep.md` §2, first three questions).

## Must be said, every time

These are the caveats and numbers that keep the talk honest. Never cut them to save time.

| Slide | Must say |
|---|---|
| 7 | 81.7 % is supervised **layer-local**; supervised end to end is 87.1 % (slide 10). |
| 8 | The argument is for one linear neuron, on average; the predicted activity (3.43) is checked on slide 9. |
| 10 | 59.7 % (ours, 4 seeds) vs 59.4 % (paper); all four rows within 1.5 points; labels only enter through the probe. The grey dashed curve is supervised **layer-local**, not the 87.1 % end-to-end row. |
| 11 | VICReg 54.5 % vs LPL **60.2 % on the same three seeds**; the 59.7 % on slide 10 is over four seeds. Untuned, no expander: about this setting, not VICReg in general. |
| 12 | The effect (0.67 CIFAR-10, 0.55 STL-10) is about half the paper's drop, and **post hoc**: our own protocol fixed in advance failed (1.10), and that verdict stands. |
| 13 | 7 of 7 spiking criteria in 4 seeds. STDP: two effects replicate; the window at the default 20 Hz is **not reproduced** (both orders depress). |
| 14 | No new simulations: a post hoc reading of the authors' 56-setting sweep. The threshold explanation is **post hoc and untested**. |
| 15 | Dimensionality diverges from the published figure; our result matches the authors' notebook. |
| 16 | Limitation: augmentations still stand in for real time. |

## The handover (slide 8 → 9)

- Hatem ends slide 8 with: "Nour will now show whether our simulations behave like this."
- Nour opens slide 9 with: "Thanks, Hatem." Who controls the slides is agreed beforehand; if
  Hatem keeps sharing, Nour says "next slide" and Hatem advances.
- Rehearse this switch at least twice; it should cost under 5 seconds.

## Timed run-throughs

- [ ] Run 1: each half alone, against a stopwatch. Hatem's half should end at **8:55**;
      Nour's half should take **9:35**.
- [ ] Run 2: the full talk, with the handover, over Zoom with screen-share. Note the clock at
      each checkpoint below.
- [ ] Run 3: the full talk again, after fixing what ran long in run 2.

| Checkpoint | Target | If later by more than 20 s |
|---|---|---|
| End of slide 4 | 3:40 | Hatem uses the cuts in `outline.md` §3 |
| End of slide 8 (handover) | 8:55 | Hatem uses the remaining cuts before handing over |
| End of slide 13 | 15:30 | Nour uses the slide 13 and 15 cuts in `outline.md` §3 |
| End of slide 16 | 18:30 | the 1:30 of slack absorbs it; stop at 20:00 at the latest |

Running short is fine: do not fill time. Open a backup only when asked.

## Questions

- [ ] Each of you answers five questions from `qa-prep.md` aloud, about 30–60 s each, without
      reading.
- [ ] You can find any backup in a few seconds: B1–B5 theory, B6–B8 the paper's figures,
      B9–B16 our results in detail, B17–B19 STDP, B20–B22 the exploratory datasets,
      B23–B24 code differences and setup, B25 how we tested (criteria, seeds, probe).

## Zoom checks (on the day)

- [ ] Share the slide window, not the whole screen; speaker notes on a second screen or on
      paper (`script.md`).
- [ ] `lpl_talk.pdf` open as a fallback if the slide software fails.
- [ ] Microphone and camera tested; notifications off.
- [ ] A visible timer next to the shared window.
- [ ] Slide numbers readable at the shared resolution (questions refer to them).
