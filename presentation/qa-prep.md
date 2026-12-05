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
  - What failed: blocks 2–8 are at 0.01–0.4 % of LPL's activity, but block 1 keeps 6.4 %
    (0.044 vs 0.684).
  - The network is still collapsed by every other measure:
    - readout at chance (10.0 %) in every block;
    - 51–79 % dead units;
    - zero variance across images from block 2 on.
  - Why block 1 keeps a little activity: probably because it sees the raw, augmented pixels.
    The predictive term shrinks the response differences, and its gradient shrinks with them,
    so activity decays towards zero without reaching it. Deeper blocks get a near-constant
    input from the collapsed block below and die completely. I have not tested this.
  - Does it matter? The "< 1 % at every block" cutoff was my own, set before the runs. The
    paper does not state one. The claim "without the Hebbian term the network collapses"
    holds. I report the criterion as failed rather than moving it after the fact.
- **C5 (Pred. off has a higher last-layer dimensionality than LPL).**
  - What failed: Pred. off is 23.9 against LPL's 34.3, in every seed. The paper's ED 9c shows
    about 27 against about 14.5.
  - My Pred. off matches the paper; my LPL is more than twice the paper's value.
  - Candidate causes, none tested:
    1. The paper's PR values are read by eye from a bar plot.
    2. PR depends on the batch it is estimated on. Ours is the code's per-256-image batch
       average; the paper does not say which batch size its figure used.
    3. I measured on the validation split, the code on the test split (deviation D-C9).
  - Does it matter? Not for the paper's argument. ED 9c exists to show that Pred. off fails
    for a reason other than dimensional collapse. My data support that: its PR is 24, far
    from the 1.0 of Decorr. off, while its augmentation invariance is near zero (0.02 vs
    LPL's 0.59). So Pred. off fails for lack of invariance, not collapse, as the paper says.
    What does not reproduce is the ordering between LPL and Pred. off, and I say so on
    slides 18 and 21.
  - Follow-up check, cheap and not done: recompute PR from the saved checkpoints with several
    batch sizes on the validation split. If LPL's PR moves strongly with batch size, cause 2
    is likely.

**Q: Your LPL number is higher than the paper's (60.2 vs 59.4). Is yours better?**
No. My spread is ± 0.5 s.d. over 3 seeds and the paper's is ± 0.4 s.e.m. over 4. A 0.8-point
gap is inside the seed noise. I claim agreement, not improvement.

**Q: Why is random init at exactly chance in the last block, but above chance earlier?**
- Random weights shrink the signal block by block: block-8 activity is 0.005.
- The probe uses raw features, as the paper's pl_bolts probe does. On such tiny features,
  20 epochs of Adam do not get off a one-class answer.
- So the deep random-init floor is limited by the probe. Blocks 1–5 (about 26–27 %) are the
  meaningful random-feature floor.
- The paper has no random-init baseline; I added it.

**Q: How sure are you of the pixel baseline?**
35.9 ± 0.1 % over 3 probe seeds, matching Table 1's 35.9. The paper's code notebook hard-codes
0.32 for the line in ED 9a, which is the STL-10 value; I measured it instead.

**Q: Did you tune anything on the test set?**
No.
- Training was monitored on 2k images of the 10k validation split.
- The test set was scored once, after all training: probes fitted on the 10k validation
  images, scored on the 10k test images (`convnet/runs/test-eval/`).
- The official code scores its online probe on the test set every epoch; I changed that.

**Q: Why three seeds and not four?**
The budget was set before the runs (deviation D-S4). The spreads are small (LPL s.d. 0.5 pp),
and every claim I make holds in every seed, not just on average.

**Q: How long did it take, and what did it cost?**
- Conv net: 18 runs of 800 epochs, about 45 min each on one NVIDIA H200 (Hugging Face Jobs),
  3 s per epoch.
- Total spend about $100, including timing runs and one failed launch.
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
20.9 % (slide 17). Invariance at block 8 is 0.02 vs LPL's 0.59.

**Q: Why does shuffling the pairs hurt?**
With shuffled pairs, the predictive term pulls together the responses to *unrelated* images.
That carries no information about object identity, so the representation ends near pixel
level (35.8 %) with very high dimensionality (116).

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

**Q: What does the swap experiment show, and why didn't you run it?**
- It reproduces Li & DiCarlo 2008: after swap exposure, model IT units lose selectivity at the
  swap position only, with the same pattern as the monkey data: P falls, N rises (slide 12).
- It needs the STL-10-pretrained network, which was outside my scope.

**Q: Does it work with spikes?**
- The paper shows a spiking implementation that learns predictive features and gives an STDP
  window.
- I did not reproduce it: it needs the authors' Auryn simulator.

## 4. If something goes wrong on Zoom

- Screen-share fails: share `presentation/lpl_talk.pdf` instead (same slides, no notes).
- Running long: drop slide 13 (spiking) and shorten slide 8, per `outline.md` §4.
- Asked for a number not on the slides: `research/experiments/results.md` §2.1–2.3 and
  `convnet/figures/convnet_aggregates.csv`.
