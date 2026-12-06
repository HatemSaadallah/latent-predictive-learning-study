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
    slides 18 and 22.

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
- I list this as a limitation of the paper (slide 21).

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
20.8 % (slide 17). Invariance at block 8 is 0.02 vs LPL's 0.59.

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
  (slide 12). Selectivity ends near 0.3 of its starting value.
- Mine (slide 20, `results.md` §3) runs on a CIFAR-10 network, not STL-10, with 4 seeds and
  criteria fixed before the run. The short answer has two parts, and both are said:
  1. As pre-registered it is **not reproduced**, and that verdict stands.
  2. Post hoc, with the authors' own notebook protocol on the same networks, every criterion
     is met in every seed, with a smaller drop than the paper's.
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

**Q: So is Fig. 4 reproduced or not?**
- Pre-registered: no. Post hoc: the direction, the position specificity, the P/N pattern and
  the dependence on the predictive term, yes, in every seed. I do not call the post-hoc run a
  pre-registered confirmation: I ran it after seeing a failure, and I ported the notebook
  myself.
- The size is not reproduced: 0.67 against about 0.3.
- The paper's network is trained on STL-10 at 96 px; mine on CIFAR-10 at 32 px. STL-10 has
  not been run, so I cannot say whether it accounts for the rest.
- I did not isolate which of the protocol differences matters; they were changed together.
- Remaining differences from the notebook (`swap/stl10-setup.md`): the 48 images come from my
  validation split, not the test loader; four networks instead of one; different random
  streams; W1–W4 use selectivity relative to exposure 0, where the notebook plots raw values.

**Q: Does it work with spikes?**
- The paper shows a spiking implementation that learns predictive features and gives an STDP
  window.
- It is not in this talk. The authors released their Auryn code, and a reproduction with it
  is in progress. It was first left out for lack of time, not compute.

## 4. If something goes wrong on Zoom

- Screen-share fails: share `presentation/lpl_talk.pdf` instead (same slides, no notes).
- Running long: drop slide 13 (spiking) and shorten slide 8, per `outline.md` §4.
- Asked for a number not on the slides: `research/experiments/results.md` §2.1–2.3 and
  `convnet/figures/convnet_aggregates.csv`.
