# Q&A preparation (card r0021)

Hatem Saadallah & Nour Jennane.

Ten minutes of questions after the talk. Each answer is meant to be about 30–60 s spoken.
My numbers come from `research/experiments/results.md` (which names the run and the file for
each); paper numbers from `research/papers/halvagal-zenke-2023-notes.md`. The slide numbers
are those of `lpl_talk.pptx`.

---

## 1. My results

**Q: Two of your pre-registered predictions failed. Why, and does it matter?**

Both failures are about the *size* of a collapse diagnostic. Neither is about readout
accuracy or which ablation fails how.

- **C3 (Hebb. off: activity < 1 % of LPL's in every block).**
  - What failed: blocks 2–8 are at 0.01–0.4 % of LPL's activity, but block 1 keeps 6.2 %
    (0.042 vs 0.672, test images, 4 seeds).
  - The network is still collapsed by every other measure:
    - readout at chance (10.0 %) in every block;
    - 50–80 % dead units;
    - zero variance across images from block 2 on.
  - Why block 1 keeps a little activity: probably because it sees the raw, augmented pixels.
    The predictive term shrinks the response differences, and its gradient shrinks with them,
    so activity decays towards zero without reaching it. Deeper blocks get a near-constant
    input from the collapsed block below and die completely. I have not tested this.
  - Does it matter? The "< 1 % at every block" cutoff was my own, set before the runs. The
    paper does not state one. The claim "without the Hebbian term the network collapses"
    holds. I report the criterion as failed rather than moving it after the fact.
- **C5 (Pred. off has a higher last-layer dimensionality than LPL).**
  - What failed: Pred. off is 23.4 against LPL's 34.2, in every one of the 4 seeds. The
    paper's ED 9c shows about 27 against about 14.5.
  - My Pred. off is close to the paper; my LPL is more than twice the paper's value.
  - What I checked: I measured it exactly as the paper's `eval.py` does, on the test images,
    in batches of 256, averaged over batches. The numbers don't move (34.2 and 23.4, against
    34.2 and 23.7 on validation). So the split and the estimator are ruled out.
  - What remains, and can't be checked from our side: the paper's values are read by eye from
    a bar plot, and the published networks differ from ours in library versions, GPUs and the
    blur implementation.
  - Does it matter? Not for the paper's argument. ED 9c exists to show that Pred. off fails
    for a reason other than dimensional collapse. My data support that: its PR is 23, far
    from the 1.0 of Decorr. off, while its augmentation invariance is near zero (0.02 vs
    LPL's 0.59). So Pred. off fails for lack of invariance, not collapse, as the paper says.
    What does not reproduce is the ordering between LPL and Pred. off, and I say so on
    slides 17 and 21.

**Q: Did you compare the two failures with the authors' own code?**
Yes, afterwards (post hoc, nothing was run; `results.md` §2.5). Both of my values match what
the authors' released code and the saved output of their notebook `3 - Deep nets.ipynb` show.
Neither verdict changes.
- Their `eval.py` measures activity and dimensionality as mine does, and their ablations
  only set one coefficient to zero, as mine do.
- C3: in the published ED Fig. 9d and in their notebook's saved output, Hebb. off at block 1
  is visibly above zero, about 0.05 against LPL's 0.65 (read by eye). Mine is 0.042 against
  0.672. So my block-1 value matches the paper's figure; my "< 1 % at every block" cutoff
  asked for more than the figure shows. It stays failed as written.
- C5: their notebook's saved CIFAR-10 output shows LPL at about 34 and Pred. off at about 23
  (read by eye, one run), my values and my ordering (34.2 and 23.4). The published ED Fig. 9c
  shows the reverse (about 14.5 and 27). I reproduce what the released code produces; I
  cannot tell how the published panel was made. It stays failed as pre-registered.

**Q: Your LPL number is 59.7 and the paper's 59.4. Is that a difference?**
No. Both are mean ± s.e.m. over 4 seeds: 59.7 ± 0.6 and 59.4 ± 0.4. A 0.3-point gap is inside
the seed noise of either study. I claim agreement, nothing more.

**Q: Your seeds ran on different GPUs. Does that matter?**
Seeds 0–2 ran on H200s (Hugging Face), seed 3 on an A100 slice (Bocconi HPC). Seed 3's LPL is
the lowest of the four (58.1 vs 59.9–60.7), but it is also the highest for supervised and
Decorr. off. One seed per machine can't separate hardware from seed noise, so I don't claim
either.

**Q: Why is random init at exactly chance in the last block, but above chance earlier?**
- Random weights shrink the signal block by block: block-8 activity is 0.005.
- The probe uses raw features, as the paper's pl_bolts probe does. On such tiny features,
  20 epochs of Adam do not get off a one-class answer.
- So the deep random-init floor is limited by the probe. Blocks 1–5 (about 26–27 %) are the
  meaningful random-feature floor.
- The paper has no random-init baseline; I added it.

**Q: How sure are you of the pixel baseline?**
35.9 ± 0.05 % (s.e.m.) over 4 probe seeds, matching Table 1's 35.9. The paper's code notebook hard-codes
0.32 for the line in ED 9a, which is the STL-10 value; I measured it instead.

**Q: Did you tune anything on the test set?**
No.
- Training was monitored on 2k images of the 10k validation split.
- The test set was used only after all training, with the paper's protocol: probes fitted on
  the 10k validation images, scored on the 10k test images (`convnet/runs/test-eval/` for
  seeds 0–2, `test-eval-s3/` for seed 3). Activity and dimensionality were then measured on
  the test images, as the paper's code does (`test-representation/`). Nothing was chosen
  from any of these.
- An earlier CPU test evaluation was aborted after scoring 6 checkpoints. Its partial record
  is kept in `convnet/runs/test-eval-aborted/` and none of its scores is used: every reported
  readout comes from the completed evaluation above (`results.md` §2, "Test-set records").
- The official code scores its online probe on the test set every epoch; I changed that.

**Q: You added the fourth seed after seeing the results. Isn't that a problem?**
The plan had 3 seeds for budget reasons; the paper has 4, so I added seed 3 to match it. All
four seeds are reported, the verdicts were already written for seeds 0–2, and they are the
same with all four.

**Q: How long did it take, and what did it cost?**
- Conv net: 24 runs of 800 epochs. Seeds 0–2 on NVIDIA H200s (Hugging Face Jobs, 3 s per
  epoch, about 45 min a run, about $100 including timing runs and one failed launch); seed 3
  on A100 slices of the Bocconi HPC (12 s per epoch, about 2.7 h a run).
- Single neuron: 3 530 runs on a laptop CPU.
- STL-10 swap networks: four runs of 800 epochs on the HPC's A100 slice, 16 to 17 h each
  (16.1, 17.1 and 16.3 h for seeds 1–3; seed 0 ran in two jobs, its epochs add up to 16.9 h),
  then about 35 minutes per seed for the dense layer and the exposures.

## 2. The rule

**Q: Is the stop-gradient biologically plausible?**
- In the single-neuron rule, the stop-gradient just means the past output z(t−Δt) is a fixed
  target the current output moves towards. A synapse needs a trace of recent activity for
  this, such as a calcium trace.
- Note: the official deep-network code has no stop-gradient (symmetric MSE between the two
  views). I followed the code for the conv net, because the published numbers come from it,
  and kept the stop-gradient in the toy, as the toy notebook does.

**Q: Is the decorrelation term local?**
Only to the layer: it needs the covariance between neurons of the same layer.
- The paper's spiking model implements it with inhibitory plasticity (lateral inhibition
  learning to decorrelate), which is local.
- In the rate-based deep network it is a layer-wide loss.
- I list this as a limitation of the paper (slide 20).

**Q: How does it relate to BCM?**
Rewritten, LPL is a BCM-like rule. The plasticity threshold is the mean output, shifted by
(σ²/λ)·dz/dt. If the output is rising, the threshold rises and the synapse is depressed,
which slows the neuron. The 1/σ² factor is the BCM-like homeostasis that prevents collapse
(slide 8).

**Q: How is this different from VICReg or SimCLR?**
- Objective: term by term it is close to VICReg (invariance, variance, covariance).
- Differences:
  1. It is applied layer-locally with no backprop between layers.
  2. It has no projector head.
  3. The variance term is −log σ², a smooth 1/σ² push rather than a hinge.
- SimCLR needs negative samples instead. The paper's contrastive baseline gets 67.4 % layer-
  local on CIFAR-10, against LPL's 59.4 %.

**Q: Why does removing the predictive term make readout worse than pixels?**
Without it, each layer only keeps variance high and decorrelated: a kind of whitening or
PCA. Nothing asks for invariance, so the features keep whatever varies most, including
nuisance variation such as colour and position. Readout peaks at block 2–3 and then decays to
20.8 % (slide 16). Invariance at block 8 is 0.02 vs LPL's 0.59.

**Q: Why does shuffling the pairs hurt?**
With shuffled pairs, the predictive term pulls together the responses to *unrelated* images.
That carries no information about object identity, so the representation ends near pixel
level (35.4 %) with very high dimensionality (116).

## 3. The paper's scope

**Q: Do augmentations really stand in for time?**
Only partly. Two augmentations of one image are a stand-in for two moments of viewing the
same object. The paper's 3D Shapes and swap experiments use more realistic transformations.
A natural video stream would be the stronger test, and that is the main limitation I name.

**Q: Why is layer-local worse than end-to-end?**
- End-to-end LPL on CIFAR-10 gets 70.4 % (Table 1), 11 points above layer-local.
- With backprop, early layers can learn features that help later layers become invariant.
  Layer-locally, each block only sees its own objective.
- I only ran layer-local, the biologically plausible setting.

**Q: What does the swap experiment show, and did yours reproduce it?**
- The paper reproduces Li & DiCarlo 2008: after swap exposure, model IT units lose selectivity
  at the swap position only, with the same pattern as the monkey data: P falls, N rises
  (slide 12). Selectivity ends near 0.3 of its starting value (an endpoint, i.e. a drop of
  about 0.7, read by eye).
- Mine (slide 18, `results.md` §3) was pre-registered on a CIFAR-10 network, not STL-10,
  with 4 seeds and criteria fixed before the run. The short answer has two parts, and both
  are said:
  1. As pre-registered it is **not reproduced**, and that verdict stands.
  2. Post hoc, with the authors' own notebook protocol, every criterion is met in every
     seed, on the same CIFAR-10 networks and on four STL-10 networks, with a smaller drop
     than the paper's in both.
- The pre-registered run (`swap/figures/swap_aggregates.csv`, `swap_verdicts.csv`):
  - selectivity at the swap position rose to 1.10 ± 0.07 (cutoff ≤ 0.8), so W1 is falsified;
  - P rose and N fell in 3 of 4 seeds, so W4 is falsified;
  - it also rose at the non-swap position (1.27 ± 0.03) and for the control objects
    (1.11 ± 0.04), so W2 and W3 pass only because everything rose.

**Q: Why did it fail, and what did you do afterwards?** (everything here is post hoc)
- The added dense layer, trained for 10 epochs as I read the Methods, was barely
  position-invariant: the cosine between its responses to one object at two positions was
  0.11 ± 0.03 and 0.30 ± 0.04, and its loss was still falling.
- Positive control (seed 0 only, `swap/controls/positive-control-seed0/controls.json`): with a
  dense layer made position-invariant by construction, the predictive term lowers selectivity
  by 0.29 at the swap position against 0.07 and 0.08 elsewhere. So the code can find the
  effect.
- Diagnostics 1 and 2 (`swap/figures/diagnose-dense100/`, `diagnose-dense400/`): the same
  config with 100 and 400 dense epochs, 4 seeds each. Selectivity at the swap position ends at
  0.90 ± 0.04 and 0.83 ± 0.05 (10 epochs: 1.10 ± 0.07); P falls and N rises in 4 of 4 seeds in
  both. At 400 epochs one seed is under the 0.8 cutoff (0.69) and three are not (up to 0.93),
  so W1 is still not met. The 100-to-400 step is inside the seed spread; only the direction
  over the three runs is claimed.
- Then I found the authors' notebook for Fig. 4 in their repository. Its dense stage differs
  from my reading of the Methods: Adam at 1e-3 with 128 images per step and a bias (mine: SGD
  0.02, 1 024 pairs, no bias), two different augmented views at independently drawn positions,
  one fixed batch of 48 images for the exposures, and P and N fixed from the centre response.

**Q: What does the notebook-protocol run show?** (post hoc; `swap/figures/notebook-protocol/`)
- Run `swap-notebook-s0123`, same four CIFAR-10 networks, same cutoffs. Mean ± s.e.m., n = 4:
  swap position 0.67 ± 0.01 (per seed 0.660, 0.682, 0.700, 0.647; s.d. 0.024), non-swap
  1.04 ± 0.02, control 1.04 ± 0.01; P falls and N rises in 4 of 4 seeds. W1–W4 all met.
- With the predictive term off: 0.96 ± 0.01 at the swap position, 0.97 ± 0.02 at the non-swap
  position. The drop needs the predictive term.
- The rule for reading it was written before the run (plan §4.6): if the CIFAR-10 notebook
  run meets W1–W4, the earlier miss is attributed to my reading of the Methods, not to the
  dataset. That is what happened.

**Q: And on STL-10, the paper's dataset?** (post hoc; `swap/figures/stl10-notebook-protocol/`,
`results.md` §3.6)
- Four networks pretrained on STL-10 at 96 px for 800 epochs with the authors' command line
  (runs `swap-stl10-pretrain-s0` to `-s3`), then the notebook protocol unchanged
  (`swap-stl10-exposure-s01`, `-s23`). Same cutoffs. Mean ± s.e.m., n = 4: swap position
  0.55 ± 0.02 (per seed 0.606, 0.525, 0.498, 0.569; s.d. 0.048), non-swap 1.02 ± 0.03, control
  1.04 ± 0.005; P falls and N rises in 4 of 4 seeds. W1–W4 all met.
- With the predictive term off: 0.93 ± 0.02 at the swap position and 0.92 ± 0.02 at the
  non-swap position. A small drop at both, the same at both, so not position-specific.
- The dense layer is more position-invariant than on CIFAR-10: cosine 0.90 against 0.80.
- The drop is larger than on CIFAR-10 under the same protocol (0.55 against 0.67; every STL-10
  seed is below every CIFAR-10 seed) and still smaller than the paper's 0.3. Dataset, image
  size, networks and the number of dense steps all differ between the two runs, so I cannot
  say which of them makes the difference.
- One of the four networks (seed 0) was trained in two jobs: the first stopped at epoch 749
  when the disk quota was reached, the second resumed from the saved state. It is reported
  with the others; its swap result (0.606) is the highest of the four and well under 0.8.
- This run was listed in the plan before the notebook protocol was first run, but it was
  started after I knew the CIFAR-10 result, so it is post hoc too.

**Q: What accuracy do your STL-10 networks reach? The paper has 63.2 %.**
I do not have the paper's measurement. Pretraining logs a linear probe scored on 500
validation images: 57.6 % at the last block (4 seeds: 58.6, 59.0, 56.0, 56.6; s.d. 1.5
points), for the bias-free networks of the swap experiment. Table 1's 63.2 ± 0.3 % is on the
test split with the paper's protocol, which I did not run; I never loaded the STL-10 test
split. The two numbers are not the same measurement, so I claim neither agreement nor a gap.

**Q: So is Fig. 4 reproduced or not?**
- Pre-registered: no. Post hoc: the direction, the position specificity, the P/N pattern and
  the dependence on the predictive term, yes, in every seed, on CIFAR-10 and on STL-10. I do
  not call the post-hoc runs a pre-registered confirmation: I ran them after seeing a
  failure, and I ported the notebook myself.
- The size is not reproduced: 0.55 on STL-10 and 0.67 on CIFAR-10, against about 0.3.
- The paper's network is trained on STL-10 at 96 px. Running that setup brought the drop
  closer to the paper's but not to it. I did not run my Methods-text protocol on STL-10, so I
  cannot say what the pre-registered protocol gives there.
- I did not isolate which of the protocol differences matters; they were changed together.
- Remaining differences from the notebook (`swap/stl10-setup.md`): the 48 images come from my
  validation split, not the test loader; four networks instead of one; different random
  streams; W1–W4 use selectivity relative to exposure 0, where the notebook plots raw values.

**Q: Does it work with spikes?** (slide 19, backups B4 and B5; `results.md` §4–§5)
- The paper shows a spiking implementation that learns predictive features (Fig. 5) and gives
  an STDP window (Fig. 6). We ran both with the authors' released Auryn code, unchanged.
- **Fig. 5 network: all 7 pre-registered criteria (K1–K7) are supported in each of the 4
  seeds** (123–126; 20 of 20 runs; `spiking/figures/spiking_verdicts.csv`). Means over 4 seeds
  from `spiking_aggregates.csv`:
  - LPL's weights prefer the slow signals over their shuffled copies: median selectivity 0.41
    for P1 and 0.98 for P2 (cutoff ≥ 0.2, lowest seed 0.27 for P1).
  - Removing the predictive term, the Hebbian term or inhibitory plasticity takes that
    selectivity to about zero or below (all six medians between −0.27 and +0.05).
  - Hebb. off is silent at 0.008 Hz. LPL fires at 5.6 Hz; Inhib. off at 34.2 Hz, about six
    times LPL's.
  - Without inhibition, dimensionality drops to a PR of 7.5, against LPL's 32.2. Fixed
    inhibition keeps it, at 36.2.
  - P1 and P2 can be read out from the activity (R² 0.80 and 0.83), their controls cannot
    (0.03 and 0.04).
- Fig. 6 STDP protocol, three pre-registered criteria (`stdp/runs/stdp-fig6-813941/figures/stdp_verdicts.csv`):
  - S2, frequency dependence: **supported**. Low pairing rates give timing-dependent changes,
    high rates potentiate both orders, as in the paper.
  - S3, metaplasticity: **supported**. A higher initial mean gives a lower signed window-mean
    weight change at every frequency, shifted towards depression.
  - S1, the window: **falsified** at the pre-registered initial mean of 20 (10 Hz, σ² = 0.1).
    Both the causal and the anti-causal band are depression; the peak is at +12.63 ms, so the
    shape is asymmetric but never turns positive. At lower initial means the causal peak is
    positive (backup B4), but we keep the pre-registered verdict.
  - The 3 seeds give bit-identical curves, so this is one result, not three; we have not yet
    found out why.

**Q: All seven Fig. 5 criteria passed. Were the cutoffs too easy?**
- The paper gives no numbers for these panels. The cutoffs are our reading of its qualitative
  claims, written on 2026-12-06 before Auryn was built and before any simulation. The
  researcher has not reviewed them, and I say so on slide 20.
- Most pass by a wide margin. These margins were computed by hand from
  `spiking_per_seed.csv` and are not in a figures CSV:
  - Inhib. off fires 5.7–6.4 times LPL's rate, against a cutoff of 3;
  - its PR is 0.21–0.27 of LPL's, against ≤ 0.5;
  - the signals' R² is at least 0.73 above their controls', against + 0.2.
- Two are closer:
  - K1: P1 selectivity is 0.27 in seed 124, against 0.2.
  - K7: the fraction of P1- or P2-selective neurons is 0.79 for LPL against 0.66 without
    inhibition in that seed, a margin of 0.13.

**Q: Does the paper's seed 123 look like the others?**
On selectivity and firing rates it is inside the range of seeds 124–126. It is the lowest of
the four on PR (29.3 against 29.5–36.3), R² for P1 (0.793 against 0.798–0.808) and the
selective fraction (0.75 against 0.79–0.88). P1 selectivity varies most between seeds (0.27 to
0.68, with seed 126 the high one), so a single-seed value like the paper's is uncertain at
about that size (`spiking_per_seed.csv`).

**Q: Anything in Fig. 5 you did not expect?** (descriptive, not pre-registered)
- Without inhibition the weights stay selective (P1 0.59, P2 0.90). What that network loses is
  dimensionality and the split of neurons between P1 and P2.
- Without the predictive term the PR is highest of all, 84.0, yet selectivity is about zero.
  This is the same lesson as the conv net: high dimensionality without the predictive term
  carries little signal.
- Inhibitory neurons fire at 18.4 Hz with LPL, and about twice that with Pred. off (39.9) or
  fixed inhibition (38.0).

## 4. If something goes wrong on Zoom

- Screen-share fails: share `presentation/lpl_talk.pdf` instead (same slides, no notes).
- Running long: shorten slides 5, 6, 11 and 10, in that order, per `outline.md` §4; never cut
  slides 13–19 (our results).
- Asked for a number not on the slides: `research/experiments/results.md` §2.1–2.3 and
  `convnet/figures/convnet_aggregates.csv`; for the spiking network §4 and
  `spiking/figures/spiking_aggregates.csv`; for STDP §5.
