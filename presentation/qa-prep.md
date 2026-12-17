# Q&A preparation (card r0021)

Hatem Saadallah & Nour Jennane.

Ten minutes of questions after the talk. Each answer is meant to be about 30–60 s spoken.
Our numbers come from `research/experiments/results.md` (which names the run and the file for
each); paper numbers from `research/papers/halvagal-zenke-2023-notes.md`. The slide numbers
are those of `lpl_talk.pptx` (16 main slides, backups B1–B24).

---

## 1. Our results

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
    input from the collapsed block below and die completely. We have not tested this.
  - Does it matter? The "< 1 % at every block" cutoff was our own, set before the runs. The
    paper does not state one. The claim "without the Hebbian term the network collapses"
    holds. We report the criterion as failed rather than moving it after the fact.
- **C5 (Pred. off has a higher last-layer dimensionality than LPL).**
  - What failed: Pred. off is 23.4 against LPL's 34.2, in every one of the 4 seeds. The
    paper's ED 9c shows about 27 against about 14.5.
  - Our Pred. off is close to the paper; our LPL is more than twice the paper's value.
  - What we checked: we measured it exactly as the paper's `eval.py` does, on the test images,
    in batches of 256, averaged over batches. The numbers don't move (34.2 and 23.4, against
    34.2 and 23.7 on validation). So the split and the estimator are ruled out.
  - What remains, and can't be checked from our side: the paper's values are read by eye from
    a bar plot, and the published networks differ from ours in library versions, GPUs and the
    blur implementation.
  - Does it matter? Not for the paper's argument. ED 9c exists to show that Pred. off fails
    for a reason other than dimensional collapse. Our data support that: its PR is 23, far
    from the 1.0 of Decorr. off, while its augmentation invariance is near zero (0.02 vs
    LPL's 0.59). So Pred. off fails for lack of invariance, not collapse, as the paper says.
    What does not reproduce is the ordering between LPL and Pred. off, and we say so in
    slide 11's notes and footer, on slide 15 and in backup B12 (slide 11's figure itself shows
    the VICReg readout, not dimensionality). In the exploratory STL-10 runs (backup B20, modified
    protocol) the paper's ordering does hold (Pred. off PR 165 against LPL's 37).

**Q: Did you compare the two failures with the authors' own code?**
Yes, afterwards (post hoc, nothing was run; `results.md` §2.5). Both of our values match what
the authors' released code and the saved output of their notebook `3 - Deep nets.ipynb` show.
Neither verdict changes.
- Their `eval.py` measures activity and dimensionality as ours does, and their ablations
  only set one coefficient to zero, as ours do.
- C3: in the published ED Fig. 9d and in their notebook's saved output, Hebb. off at block 1
  is visibly above zero, about 0.05 against LPL's 0.65 (read by eye). Ours is 0.042 against
  0.672. So our block-1 value matches the paper's figure; our "< 1 % at every block" cutoff
  asked for more than the figure shows. It stays failed as written.
- C5: their notebook's saved CIFAR-10 output shows LPL at about 34 and Pred. off at about 23
  (read by eye, one run), our values and our ordering (34.2 and 23.4). The published ED Fig. 9c
  shows the reverse (about 14.5 and 27). We reproduce what the released code produces; we
  cannot tell how the published panel was made. It stays failed as pre-registered.

**Q: Your LPL number is 59.7 and the paper's 59.4. Is that a difference?**
No. Both are mean ± s.e.m. over 4 seeds: 59.7 ± 0.6 and 59.4 ± 0.4. A 0.3-point gap is inside
the seed noise of either study. We claim agreement, nothing more.

**Q: Slide 7 says supervised is 81.7 %, slide 10 says 87.1 %. Which is it?**
Both, for two different networks. 81.7 % is supervised training *layer by layer* (each block
its own linear head, no gradient between blocks), the fair comparison for layer-local LPL;
we get 82.0 ± 0.2 (backup B11). 87.1 % is supervised training *end to end* with backprop, the
ceiling in Table 1; we get 87.1 too. Both are in the paper's Table 1 / Table S1.

**Q: Your seeds ran on different GPUs. Does that matter?**
Seeds 0–2 ran on H200s (Hugging Face), seed 3 on an A100 slice (Bocconi HPC). Seed 3's LPL is
the lowest of the four (58.1 vs 59.9–60.7), but it is also the highest for supervised and
Decorr. off. One seed per machine can't separate hardware from seed noise, so we don't claim
either.

**Q: Why is random init at exactly chance in the last block, but above chance earlier?**
- Random weights shrink the signal block by block: block-8 activity is 0.005.
- The probe uses raw features, as the paper's pl_bolts probe does. On such tiny features,
  20 epochs of Adam do not get off a one-class answer.
- So the deep random-init floor is limited by the probe. Blocks 1–5 (about 26–27 %) are the
  meaningful random-feature floor.
- The paper has no random-init baseline; we added it.

**Q: How sure are you of the pixel baseline?**
35.9 ± 0.05 % (s.e.m.) over 4 probe seeds, matching Table 1's 35.9. The paper's code notebook hard-codes
0.32 for the line in ED 9a, which is the STL-10 value; we measured it instead.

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
- The official code scores its online probe on the test set every epoch; we changed that.

**Q: You added the fourth seed after seeing the results. Isn't that a problem?**
The plan had 3 seeds for budget reasons; the paper has 4, so we added seed 3 to match it. All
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

**Q: Why is LPL's selectivity independent of the noise level? Derive it.** (slide 8)
One linear neuron, z = w·(x, y). x is the slow input (clusters ±1, jitter σ_x = 0.1), y fast
noise, redrawn every step (σ_y).
- With the stop-gradient, the predictive gradient is, on average, the gradient of
  ½⟨(Δz)²⟩. So the expected loss is L(w) = ½⟨(Δz)²⟩ − log Var z + (η_w/2)‖w‖², η_w = 0.15.
- Write w = r·u with u a unit vector, c_u = ½⟨(Δz_u)²⟩ and v_u = Var z_u. Then
  L = r²c_u − log(r²v_u) + (η_w/2)r². Minimising over r: r² = 1/(c_u + η_w/2), and
  L = 1 + log((c_u + η_w/2)/v_u). So u minimises the change per unit of variance: a
  generalised eigenproblem, (½Ċ + (η_w/2)I)w = μCw. That is slow feature analysis with decay.
- Slow x: c = σ_x² = 0.01, v = 1.01, ratio 0.08. Fast y: c = v = σ_y², ratio 1 + 0.075/σ_y²,
  above 1 for every σ_y. The noise is penalised as much as it is rewarded, so σ_y drops out.
- Pred. off (c = 0) maximises variance and flips to y once σ_y² > 1.01: σ_y ≈ 1, as in our
  Fig. 2b. Hebb. off has no variance reward, so r → 0: the silent neuron.
- Caveats: expectation only (ignores batch noise and ε); needs y uncorrelated with x.

**Q: What stops the weights from growing without bound?** (slide 8)
The Hebbian push falls like 1/‖w‖ (the gradient of −log(r²v) is −2/r), while prediction and
decay grow like ‖w‖. They balance at r² = 1/(σ_x² + η_w/2) = 1/0.085, r ≈ 3.43. Mean |z| ≈ r,
and our measured Fig. 2c plateau is 3.43 over the last 1 000 steps (3.41 at the last logged
step; `results.md` T3). Without the decay the Pred.-off weights would grow forever, since
−log σ² is unbounded below; that is why the objective on slide 5 shows the decay term.

**Q: Why is −log σ² called Hebbian? How does it relate to Oja and BCM?**
- Its negative gradient is (z − z̄)·x/σ² (times f′): presynaptic input times postsynaptic
  activity minus its mean, a covariance rule (Sejnowski 1977), with a gain 1/σ² that grows
  as the neuron goes quiet. That gain is what prevents collapse.
- Oja: the paper's Supp. Note S2 shows the term behaves like z·x/⟨z²⟩, which has Oja's fixed
  point (the first principal component). Without prediction, LPL is Oja-like: it follows the
  variance (slide 9, Pred. off).
- BCM: see the next answer. The honest wording is "BCM-like": LPL's threshold is linear in
  z̄, BCM's is supralinear (E[z²]), and BCM's stability comes from that supralinearity. Here
  stability comes from the 1/σ² gain and the decay.

**Q: Is the stop-gradient biologically plausible?**
- In the single-neuron rule, the stop-gradient just means the past output z(t−Δt) is a fixed
  target the current output moves towards. A synapse needs a trace of recent activity for
  this, such as a calcium trace.
- Note: the official deep-network code has no stop-gradient (symmetric MSE between the two
  views). We followed the code for the conv net, because the published numbers come from it,
  and kept the stop-gradient in the toy, as the toy notebook does.

**Q: Is LPL really local?**
The single-neuron rule is: it needs the input, the output now and a moment ago, and running
estimates of the output's mean and variance. The deep-network version is less so:
- the mean and variance are computed over a batch of 1 024 image pairs seen at once, not as
  running averages over time;
- convolutions share weights across positions, which no synapse can do;
- decorrelation needs the covariance of all pairs of units in a layer;
- the official code drops the stop-gradient (a symmetric loss between the two views).
What survives is the spiking version: online moving averages of rate and variance, and
inhibitory plasticity in place of the decorrelation term (next answers). The layer-local
claim is about the absence of backprop between layers, not about every operation.

**Q: How does the spiking version implement LPL?** (slide 13; the paper's Methods, Eq. 18–25)
- Network: 100 excitatory and 25 inhibitory conductance-based LIF neurons, 500 Poisson
  inputs, simulated in Auryn (C++). We ran the authors' simulator unchanged.
- Rule: SuperSpike, a surrogate-gradient online rule, with the supervised loss replaced by
  the LPL loss without its decorrelation term. Spike trains are filtered with
  double-exponential kernels; the surrogate derivative makes it voltage-dependent.
- The mean rate S̄ and variance σ² are exponential moving averages (τ_mean = 600 s,
  τ_var = 20 s). That slow mean is what gives the rule metaplasticity, and is the "initial
  rate estimate" of our STDP extension (slide 14).
- A small transmitter-triggered term (δ = 10⁻⁵) slowly potentiates quiet neurons.
- Decorrelation: inhibitory STDP (Vogels et al. 2011) on I→E synapses, target rate 10 Hz.
  Switching it off is the "Inhib. off" condition: rates rise and dimensionality collapses.

**Q: How is this different from predictive coding (Rao & Ballard)?**
Predictive coding predicts the *input* from a higher layer: error neurons carry the
mismatch and top-down connections reconstruct the image. LPL predicts the neuron's *own*
output a moment ago: no error neurons, no top-down reconstruction, no decoder. Its
"prediction" is a slowness constraint in the latent space, hence latent predictive learning.

**Q: Is the decorrelation term local?**
Only to the layer: it needs the covariance between neurons of the same layer.
- The paper's spiking model implements it with inhibitory plasticity (lateral inhibition
  learning to decorrelate), which is local.
- In the rate-based deep network it is a layer-wide loss.
- We list this as a limitation of the paper (`results.md`, and the summary on slide 15).

**Q: How does it relate to BCM?**
Rewritten, LPL is a BCM-like rule (strictly, a covariance rule with a sliding threshold). The plasticity threshold is the mean output, shifted by
(σ²/λ)·dz/dt. If the output is rising, the threshold rises and the synapse is depressed,
which slows the neuron. The 1/σ² factor is the BCM-like homeostasis that prevents collapse
(slide 6; derivation in backup B4, SFA and VICReg mapping in B5).

**Q: How is this different from VICReg or SimCLR?**
- Objective: term by term it is close to VICReg (invariance, variance, covariance).
- Differences:
  1. It is applied layer-locally with no backprop between layers.
  2. It has no projector head.
  3. The variance term is −log σ², a smooth 1/σ² push rather than a hinge.
- SimCLR needs negative samples instead. The paper's contrastive baseline gets 67.4 % layer-
  local on CIFAR-10, against LPL's 59.4 %; ours gets 66.0 % against 59.7 %.
- We also ran VICReg itself layer-locally (Extension #2): see section 4 below.

**Q: Why does removing the predictive term make readout worse than pixels?**
Without it, each layer only keeps variance high and decorrelated: a kind of whitening or
PCA. Nothing asks for invariance, so the features keep whatever varies most, including
nuisance variation such as colour and position. Readout peaks at block 2–3 and then decays to
20.8 % (backup B11). Invariance at block 8 is 0.02 vs LPL's 0.59.

**Q: Why does shuffling the pairs hurt?**
With shuffled pairs, the predictive term pulls together the responses to *unrelated* images.
That carries no information about object identity, so the representation ends near pixel
level (35.4 %) with very high dimensionality (116).

## 3. The paper's scope

**Q: Do augmentations really stand in for time?**
Only partly. Two augmentations of one image are a stand-in for two moments of viewing the
same object. The paper's 3D Shapes and swap experiments use more realistic transformations.
A natural video stream would be the stronger test, and that is the main limitation we name.
- Evidence that temporal order, not image statistics, drives what LPL learns: our MNIST test
  (backup B22, `results.md` §6). Every frame has the same distribution in both sequences;
  only the order differs. LPL becomes selective to whichever factor stays constant over time
  (location ≈ 0.48 or digit ≈ 0.42), while Pred. off and Oja pick location, the larger
  variance, whatever the order.

**Q: Why is layer-local worse than end-to-end?**
- End-to-end LPL on CIFAR-10 gets 70.4 % in Table 1; ours gets **69.9 ± 0.3 %** (4 seeds,
  `test-eval-e2e`), 10.2 points above our layer-local 59.7 (paper: 11.0). E1 supported.
- With backprop, early layers can learn features that help later layers become invariant.
  Layer-locally, each block only sees its own objective. Our end-to-end curve rises steeply
  in the last blocks (54.0 % at block 4, 69.9 % at block 8), where layer-local is flat.
- Supervised end-to-end is the ceiling: 87.1 ± 0.1 %, the paper's 87.1 (E2). Layer-local
  contrastive: 66.0 ± 0.5 % against 67.4 (E3), above layer-local LPL as in the paper.
- Oddity (descriptive): contrastive peaks at block 6 (75.0 %) and drops 7.5–9.8 points by
  block 8 in every seed. Table 1 reports block 8, so we compare block 8.

**Q: Why does swapping objects reduce selectivity, mechanistically?** (slide 12)
The predictive term makes responses to consecutive images similar. At the swap position, the
preferred object P is always followed by the non-preferred object N at the centre (and vice
versa). So the response to P at that position is pulled down towards the response to N, and
the response to N is pulled up: P − N falls. Only that position's transitions are altered,
so the effect is position-specific. The paper reports both parts (P falls and N rises); our
panel 4c shows the same. Why ours is about half the size is open; how position-invariant the
dense layer is before the swap seems to matter (cosine 0.80 vs 0.90, below).

**Q: What does the swap experiment show, and did yours reproduce it?**
- The paper reproduces Li & DiCarlo 2008: after swap exposure, model IT units lose selectivity
  at the swap position only, with the same pattern as the monkey data: P falls, N rises
  (slide 7; the paper's figure in backup B8). Selectivity ends near 0.3 of its starting value (an endpoint, i.e. a drop of
  about 0.7, read by eye).
- Ours (slide 12, `results.md` §3) was pre-registered on a CIFAR-10 network, not STL-10,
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
- The added dense layer, trained for 10 epochs as we read the Methods, was barely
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
- Then we found the authors' notebook for Fig. 4 in their repository. Its dense stage differs
  from our reading of the Methods: Adam at 1e-3 with 128 images per step and a bias (ours: SGD
  0.02, 1 024 pairs, no bias), two different augmented views at independently drawn positions,
  one fixed batch of 48 images for the exposures, and P and N fixed from the centre response.

**Q: What does the notebook-protocol run show?** (post hoc; `swap/figures/notebook-protocol/`)
- Run `swap-notebook-s0123`, same four CIFAR-10 networks, same cutoffs. Mean ± s.e.m., n = 4:
  swap position 0.67 ± 0.01 (per seed 0.660, 0.682, 0.700, 0.647; s.d. 0.024), non-swap
  1.04 ± 0.02, control 1.04 ± 0.01; P falls and N rises in 4 of 4 seeds. W1–W4 all met.
- With the predictive term off: 0.96 ± 0.01 at the swap position, 0.97 ± 0.02 at the non-swap
  position. The drop needs the predictive term.
- The rule for reading it was written before the run (plan §4.6): if the CIFAR-10 notebook
  run meets W1–W4, the earlier miss is attributed to our reading of the Methods, not to the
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
  size, networks and the number of dense steps all differ between the two runs, so we cannot
  say which of them makes the difference.
- One of the four networks (seed 0) was trained in two jobs: the first stopped at epoch 749
  when the disk quota was reached, the second resumed from the saved state. It is reported
  with the others; its swap result (0.606) is the highest of the four and well under 0.8.
- This run was listed in the plan before the notebook protocol was first run, but it was
  started after we knew the CIFAR-10 result, so it is post hoc too.

**Q: What accuracy do your STL-10 networks reach? The paper has 63.2 %.**
**64.46 ± 0.20 %** (s.e.m., 3 seeds: 64.73, 64.59, 64.06), from the separate, exploratory
STL-10 Fig. 3 experiment (backup B20, `results.md` §8). It ran under a **modified protocol**
(`stl10/config.yaml`): batch 256 instead of 1 024, the full 100 000 unlabelled images, 400
epochs instead of 800, 3 seeds, probe fitted on 4 000 labelled training images (1 000 held
out for validation) and scored once on the 8 000 test images. Because the protocol differs,
we don't call the 1.3-point gap to Table 1 a match or a difference; it is exploratory. The
57.6 % you may see elsewhere is a different number: the monitoring probe of the bias-free swap
networks, on 500 validation images (§3.6).

**Q: So is Fig. 4 reproduced or not?**
- Pre-registered: no. Post hoc: the direction, the position specificity, the P/N pattern and
  the dependence on the predictive term, yes, in every seed, on CIFAR-10 and on STL-10. We do
  not call the post-hoc runs a pre-registered confirmation: we ran them after seeing a
  failure, and we ported the notebook ourselves.
- The size is not reproduced: 0.55 on STL-10 and 0.67 on CIFAR-10, against about 0.3.
- The paper's network is trained on STL-10 at 96 px. Running that setup brought the drop
  closer to the paper's but not to it. We did not run our Methods-text protocol on STL-10, so we
  cannot say what the pre-registered protocol gives there.
- We did not isolate which of the protocol differences matters; they were changed together.
- Remaining differences from the notebook (`swap/stl10-setup.md`): the 48 images come from our
  validation split, not the test loader; four networks instead of one; different random
  streams; W1–W4 use selectivity relative to exposure 0, where the notebook plots raw values.

**Q: Does it work with spikes?** (slides 13–14, backups B16–B19; `results.md` §4–§5)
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
  - S1, the window: **falsified** at the pre-registered initial mean of 20, the authors'
    default (10 Hz, σ² = 0.1). Both the causal and the anti-causal band are depression; the
    peak is at +12.63 ms, so the shape is asymmetric but never turns positive. At lower
    initial means the causal peak is positive (backup B18, slide 14, full map in B19), but we keep the
    pre-registered verdict.
  - **One deterministic run.** The 3 seeds give bit-identical curves, so this is one result,
    not three, and it carries no seed spread; we have not yet found out why the seed has no
    effect.

**Q: All seven Fig. 5 criteria passed. Were the cutoffs too easy?**
- The paper gives no numbers for these panels. The cutoffs are our reading of its qualitative
  claims, written on 2026-12-06 before Auryn was built and before any simulation. We
  reviewed and adopted them on 2026-12-11; backup B16 says so.
- Most pass by a wide margin (`research/experiments/summary_tables/spiking_margins.csv`):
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

## 4. The later workstreams and the two extensions

**Q: What does STL-10 Fig. 3 show?** (backup B20, exploratory; `results.md` §8)
- Exploratory, under a modified protocol (`stl10/config.yaml`): batch 256 instead of 1 024,
  the full 100 000 unlabelled images, 400 epochs instead of 800, probe fitted on 4 000
  labelled images. That is why it is a backup, not a main slide.
- 7 conditions × 3 seeds = 21 of 21 runs. L1, L2, L3a, L3b and L4 are supported in
  every seed (`stl10/figures/verdicts.json`).
- LPL 64.5 %, supervised layer-local 69.8 % (paper 70.8), a 5.3-point gap (cutoff ≤ 10.6).
- Each ablation fails in its own way:
  - Hebb. off is silent, at 0.2 % of LPL's activity, and its readout is at chance;
  - Decorr. off is active but one-dimensional, with a PR of 1.02 and 20.0 % readout;
  - Pred. off is very high-dimensional (PR 165) yet reads out at 15.7 %, below pixels
    (28.9 %). The paper's 27.0 is higher, but the direction is the same.
- On STL-10, Pred. off is more dimensional than LPL, the paper's ordering. On CIFAR-10 it was
  not (C5). That is descriptive, and we don't know which difference between the two setups
  causes it. Our LPL PR is again about twice the paper's estimate (37 vs ≈ 15).

**Q: Why do you only have 3 seeds, batch 256 and 400 epochs on STL-10?**
The GPU budget. We chose 400 epochs (about 100 GPU-slice-hours) on 2026-12-09; batch 256 and
the full 100k unlabelled split are further departures from the paper's protocol (deviation
D-L7). That is exactly why STL-10 is presented as exploratory, in the backup, and why we do not
compare its LPL number with Table 1 as a match.

**Q: Did 3D Shapes reproduce?** (backup B21, exploratory; `results.md` §7,
`shapes3d/figures/shapes3d_summary.csv`, `summary_tables/shapes3d_val_test.csv`)
Partly, and we report the miss. It is exploratory: 78 epochs (the notebook trains 400).
- 16 of 16 runs: LPL, Pred. off, Random, Pixels × 4 seeds. Every number below is given on
  validation and on test.
- **D1 falsified on both splits:** LPL's linear shape readout is 91.8 % (validation) / 91.3 %
  (test). Our cutoff was ≥ 0.95, and the paper says "close to 100 %". Pixels reach 98.5 % /
  98.1 %, so shape, a coarse high-contrast factor, is easy to read off the raw frames. The
  `edfig4c` bar plot now includes the pixel bar.
- **D2 supported:** LPL is more disentangled than pixels and both controls in every seed (Kim
  & Mnih 0.52 vs pixels 0.38, Pred. off 0.21, Random 0.21, validation). The absolute scores are
  far below the paper's 95.0 / 93.0, because our vote estimator uses small batches; only the
  ordering is comparable.
- **Hue-only rank correlation (descriptive):** Spearman ρ between LPL's similarity matrices
  and the hue trajectory, averaged over the three hue factors, is 0.973 (validation) / 0.974
  (test), against Pred. off 0.067 / 0.039 and Pixels 0.010 / 0.006.
- **D3 stays unjudged:** the planned test averaged ρ over all six factors and was not computed
  by the code that ran. The hue-only number covers three factors and was computed after the
  fact, so it describes the result but does not judge D3.

**Q: And MNIST?** (backup B22, sound, as in `README.md`; `results.md` §6)
M1, M2a and M2b are all supported, over 4 seeds. One linear neuron sees a 5 or a 6 in one of
two corners:
- When the corner is held constant over time, LPL's location selectivity is about 0.48 and
  its digit selectivity about 0.001.
- When the digit is held constant, its digit selectivity is about 0.42.
- Pred. off and Oja choose location, the higher-variance feature, in both sequences (≈ 0.50).
  So what LPL learns depends on the order of the frames, though every single frame has the
  same distribution in both sequences.

**Q: What is the STDP phase diagram, and why does S1 fail?** (slide 14, full map in backup B19; `results.md` §5.1)
- Extension #1, **post hoc and descriptive**, chosen after S1 failed; no verdict, and S1 stays
  falsified. No new simulations were run: it relabels the 56 cells of the authors' own long
  sweep (initial mean × initial σ², ρ = 10 Hz) by the sign of the causal (+5 to +20 ms) and
  anti-causal (−40 to −20 ms) bands. It comes from one deterministic run (the three seeds are
  bit-identical), so it has no seed spread or confidence interval.
- Counts: 25 classic Hebbian, 13 all-LTP, 11 all-LTD, 7 anti-Hebbian, 0 flat.
- At σ² = 0.1, the causal band falls as the initial mean rises: +0.39 at 10 Hz, +0.29 at 12,
  +0.16 at 15, **−0.03 at 20**, −0.35 at 30. It changes sign between 15 and 20 Hz. Our
  pre-registered point, the authors' default of 20 Hz, is the first cell past that boundary,
  so both bands are depression there. From 5 to 15 Hz the window is biphasic Hebbian; the
  closest to Fig. 6a is 12 Hz (+0.29 / −0.32, peak +13.6 ms).
- If someone points at panel B and says the green band starts at 5 Hz, not 10: yes, at
  σ² = 0.1 it does. The slide's "10–15 Hz" is the range that stays green down the map: 10, 12
  and 15 Hz are classic Hebbian in every row from σ² = 0.001 to 0.2, while 5 Hz is only at
  σ² = 0.1 and 0.2 (`stdp_phase_diagram.csv`).
- Reading, a hypothesis: the initial rate and variance estimates act like a BCM sliding
  threshold; a higher one shifts the window toward depression.

**Q: What is the ANTI_HEBBIAN class at σ² = 100?**
- Every cell with an initial variance estimate of 100, whatever the mean, has a slightly
  depressing causal band (≈ −0.046) and a slightly potentiating anti-causal band (≈ +0.016).
  That is the reverse of the Hebbian sign pattern, so we gave it its own class rather than
  call it flat.
- It is a deviation from the brief, which had four classes, and the class is thin: the
  anti-causal band is only about 0.006 above the ±0.01 threshold.
- A plausible reading, not tested: with a huge variance estimate the 1/σ² Hebbian term is
  tiny, so the predictive term, which depresses whatever drives a change in output, dominates
  at both timings, weakly.

**Q: Why does layer-local VICReg, at default coefficients, score lower than LPL at block 8?** (slide 11, B13;
`summary_tables/vicreg_val10k_vs_lpl.csv`, `table_s2/runs/test-eval-vicreg-val10k/`)
- Numbers, apples to apples: VICReg's probe fitted on the same 10 000 validation images as
  LPL's and scored on the same 10 000 test images. VICReg at its default coefficients
  (25, 25, 1) scores **54.5 ± 0.2 %** against LPL's **60.2 %** on the same seeds 0–2, a gap of
  **+5.65 pp** with LPL ahead in every seed (+6.57, +5.16, +5.21). VICReg does learn: it is
  about 19 points above pixels.
- Why not 55.6 %? Our first harness fitted VICReg's probe on the 40 000 training images and
  gave 55.56 %. That was not the same probe as LPL's, so we re-scored it on the identical 10k
  probe; 54.5 % is the number we use. The pre-registered verdict (A3, "no gap above 3 points")
  is falsified in LPL's favour either way.
- VICReg peaks at block 5 (57.1 % on the 10k probe) and falls to 54.5 % by block 8; LPL stays
  within 2 points of its peak. So the gap widens in the late layers.
- Candidate reasons (not tested):
  1. VICReg's coefficients (25, 25, 1) were tuned for end-to-end training with an expander
     head. Layer-locally, without an expander, the strong invariance weight may over-compress
     the deep blocks; its block-8 PR is 25, against LPL's 34.
  2. LPL's −log σ² variance term keeps pushing every unit's variance up smoothly. VICReg's
     hinge stops at unit s.d.
- The fair statement: VICReg at default coefficients (25, 25, 1) scores lower under the same
  layer-local constraint, the same optimiser and no tuning for either, with n = 3. That is not
  a claim about VICReg in general.

**Q: Isn't the VICReg comparison unfair to VICReg?**
Possibly, and we say so. VICReg had no tuning and no expander, but neither had LPL: it uses the
paper's code values. It is n = 3 and untuned. The comparison was pre-registered as "no
difference larger than 3 points". It came out with LPL ahead, and that is what we report.

**Q: How was this built?**
- Two authors, Hatem Saadallah and Nour Jennane. We used AI coding and orchestration agents
  (Claude, Codex and Antigravity) for implementation, testing and HPC job orchestration.
- The decisions are ours: scope, budgets, datasets, which extensions to run and the pass or
  fail criteria, which we reviewed and adopted on 2026-12-11. We verified the results against
  the recorded metrics files and signed off on every number in the talk.
- Every number on the slides is read at build time from a recorded file, and the build refuses
  to run if a stated outcome stops matching the data.

**Q: What did you not run?**
The authors' optional ImageNet-1k dataset (`--dataset imagenet2012`, not in Table 1), because of HPC disk and per-user quota limits. Also not run:
- end-to-end ablations and end-to-end contrastive;
- STL-10 end-to-end and contrastive;
- the ResNet and AlexNet conditions of the architecture study (deferred);
- Supp. S3.

Every run we planned finished.

## 5. If something goes wrong on Zoom

- Screen-share fails: share `presentation/lpl_talk.pdf` instead (same slides, no notes).
- Running long: the script is 18:30, so 1:30 is already spare for screen-sharing and the
  handover. If still behind, use the cuts in `outline.md` §3 (all on slides 2–7); never cut
  the caveats on slides 9–16 (listed in `rehearsal.md`).
- Asked for a number not on the slides: `research/experiments/results.md` (executive summary
  at the top); §2.1–2.3 and `convnet/figures/convnet_aggregates.csv` for CIFAR-10, §2.7 for
  Table 1's baselines, §4 and `spiking/figures/spiking_aggregates.csv` for the spiking
  network, §5 and §5.1 for STDP, §6 MNIST, §7 3D Shapes, §8 STL-10, §9 VICReg.
