# Background notes for the talk: Halvagal & Zenke (2023), Latent Predictive Learning

Short notes on the ideas the talk needs before it gets to the LPL results. Each section gives
the core idea, the key equation where one helps, and how it connects to LPL. Numbered
citations point to the reference list at the end.

Scope note: the exact LPL equations, hyperparameters and target numbers are the job of card
r0002 (`research/papers/halvagal-zenke-2023-notes.md`). The first version of these notes used
the bioRxiv v3 prose only [2]. This revision takes the LPL equations, the ablation outcomes
and the Fig. 4 swap details from the r0002 notes, which were read from the published article,
its Supplementary Information and the official code [1]. Section numbers like "r0002 §1.1"
point into that file.

---

## 0. The paper in one paragraph (used to frame the background)

Halvagal & Zenke [1] (bioRxiv versions [2]) propose **Latent Predictive Learning (LPL)**, a
local synaptic plasticity rule for a single neuron or a layer of neurons, made of three parts:

1. a **predictive term** that pulls the neuron's current output towards its output for the
   previous, temporally adjacent input. The paper calls it predictive "because it promotes
   learning of slow features", and it "cancels when the neural activity does not change" [2];
2. a **Hebbian term** whose strength is scaled inversely by a running estimate of the
   postsynaptic variance. It involves a running average of activity, "reminiscent of
   BCM-theory", and the paper rewrites the rule with a "time-dependent sliding plasticity
   threshold" [2]. Without the variance scaling, activity "either collapsed or succumbed to
   runaway activity" [2];
3. a **decorrelation term** between neurons in the same layer (in the deep nets), which the
   paper suggests inhibitory plasticity could provide in biology [2].

In deep networks the rule is applied **layer-locally**: "there was no backpropagation through
layers" [2]. The abstract states that LPL "conceptually extends Bienenstock-Cooper-Munro (BCM)
theory by unifying Hebbian plasticity with predictive learning" [1]. Prediction happens in
latent space (the neuron's own output), not at the input, so no decoder is needed.
The per-layer objective **as written in the Methods** (Eqs 3–7) is
`L = L_pred + λ₁ L_Hebb + λ₂ L_decorr`, where `L_pred = ½‖z(t) − SG(z(t−Δt))‖²`,
`L_Hebb = −Σᵢ log σᵢ²` and `L_decorr = Σ_{i≠k} Cᵢₖ²`, each averaged over units and batch.
SG is stop-gradient, λ₁ = 1 and λ₂ = 10 for networks. The decorrelation term follows the
erratum's corrected form. Source: r0002 notes §1.2, read from the published Methods and the
official code.

**The official implementations do not all use the stop-gradient.** I checked the code at
commit `0210f55d72f1`:
- **Single neuron (toy notebook, Fig. 2):** `nn.MSELoss()(y_next, y.detach())`. The past
  output is detached, as in the Methods equation (r0002 notes §2.2).
- **Deep network (`models/module.py`, Fig. 3 and ED Fig. 9):** `predictive_loss = F.mse_loss`,
  called as `predictive_loss(z1[i], z2[i])` on the two augmented views with **no `.detach()`**.
  Gradients flow through both views, so the pull term is symmetric: each view moves towards
  the other.
  The Hebbian term is likewise applied to both views and averaged
  (`0.5 * (push(z1) + push(z2))`). Only the batch means inside the variance and covariance
  estimates are detached.

So the published deep-network numbers come from a symmetric, stop-gradient-free predictive
term. The stop-gradient matters for the single-neuron rule and for the biological reading
("the present is pulled towards the past, not the reverse"). It is not what produced the
conv-net results. Whether our own conv net follows the Methods (stop-gradient) or the code
(symmetric) is the researcher's decision, to be made in r0004 and recorded as a
paper-vs-code difference. These notes do not assume either.

The background sections below are ordered to build up to this: Hebbian learning (term 2),
slowness (term 1), predictive coding (where "predictive" comes from), SSL and collapse (why
all three terms are needed), then the biology the model is tested against: ventral-stream
invariance and Li & DiCarlo.

---

## 1. Hebbian learning

**Idea.** Hebb's postulate [3]: when cell A repeatedly takes part in firing cell B, the
connection from A to B is strengthened. In rate form, `Δwⱼ = η xⱼ y`, where `xⱼ` is the
presynaptic and `y` the postsynaptic rate.

**Experimental support.** Long-term potentiation in the hippocampus [4]; spike-timing-dependent
plasticity, where the sign depends on the pre/post spike order [5, 6].

**Problems.**
- **Instability.** Plain Hebbian learning is positive feedback, so weights grow without bound.
  It needs normalisation or constraints [7], and in biology compensatory processes such as
  synaptic scaling [8] that act on several timescales [9].
- **Covariance form.** Subtracting means, `Δwⱼ = η (xⱼ − ⟨xⱼ⟩)(y − ⟨y⟩)` [10], makes the rule
  learn the input covariance, so a stabilised Hebbian neuron finds high-variance directions.

**Link to LPL.** The Hebbian term in LPL is what pushes a neuron towards high output variance.
High variance alone is not invariance, though: the leading principal component of natural
images is not an object identity feature. That is why LPL adds the predictive term. The
paper's single-neuron experiment (Fig. 2b) has two different Hebbian-only comparators that
should not be merged [1]:
- **Oja's rule**, a separate classic Hebbian rule with its own update `Δw = η y (x − y w)`;
- **LPL with the predictive term disabled** ("Pred. off"): the same LPL objective with the
  MSE term removed, leaving only the variance-scaled Hebbian term and weight decay.

Both follow PC1 and lose the slow feature once the fast feature's variance exceeds it
(σ_y ≥ 1), while full LPL stays selective (r0002 notes, §2). The paper also has a third
condition, "Hebb. off" (predictive term only), which collapses. Our toy runs (card r0011)
cover LPL, Hebbian-only and predictive-only.

## 2. Oja's rule and BCM theory

### Oja's rule (1982)
`Δw = η y (x − y w)`, with `y = wᵀx` [11]. The decay term `−η y² w` keeps `‖w‖ → 1`. For
zero-mean input, `w` converges to the leading eigenvector of the input covariance, so a single
linear neuron becomes a principal component analyser [11]. The paper calls it "a classic
Hebbian rule that finds the principal component" [2].

*Talk point:* Oja is the cleanest picture of what Hebbian learning alone does: it finds
the direction of most variance, whether or not that direction is useful.

### BCM theory (1982)
Bienenstock, Cooper & Munro [12] proposed `Δwⱼ = η xⱼ φ(y, θ_M)`, with for example
`φ = y (y − θ_M)`: potentiation when `y > θ_M` and depression when `y < θ_M`. The key is a
**sliding threshold** `θ_M` that tracks a supralinear function of recent activity, commonly
`θ_M = E[y²]`. When the neuron is very active the threshold rises and LTD wins, which
stabilises the rule without explicit weight normalisation, and it gives selectivity
(orientation tuning, ocular dominance) [12]. Intrator & Cooper [13] showed that BCM does
gradient ascent on an objective, `R = ⅓E[y³] − ¼E[y²]²`, which favours skewed (bimodal,
selective) output distributions. Evidence for a sliding threshold (metaplasticity) in cortex is
reviewed in [14].

**Link to LPL.** The paper draws the BCM connection itself. The single-neuron rule (Eq. 1)
can be rearranged (Eq. 2) into a BCM-like form with a sliding threshold [1]:

    dW_j/dt = (ηλ / σ_z²) x_j f'(a) ( z − Θ(t) ),     Θ(t) = z̄(t) + (σ_z² / λ) dz/dt

Three separate quantities play three separate roles here, and the talk should keep them
apart:
- **Running mean `z̄`:** the threshold depends on it **linearly**. BCM's threshold is
  typically "a supralinear function of the moving average" (e.g. `E[y²]`).
- **Rate of change `dz/dt`:** the predictive term enters as a **shift of the threshold**. The
  threshold rises when activity is increasing and falls when it is decreasing. The shift is
  scaled by `σ_z²/λ`. This term has no BCM counterpart.
- **Variance `σ_z²`:** it does not set the threshold level. It **inversely scales the
  learning strength** of the whole Hebbian update (prefactor `1/σ_z²`), and it scales the
  predictive shift above. A neuron whose output variance is low learns faster, which pushes
  its variance back up. The paper presents this as a metaplasticity mechanism [1, 2].

Equations from the r0002 notes (`research/papers/halvagal-zenke-2023-notes.md`, §1.1), which
were read from the published version [1]. In the talk: LPL = a BCM-like Hebbian rule with a
mean-tracking threshold, shifted by a slowness/prediction term, with variance-dependent
learning strength.

## 3. Slow feature analysis and temporal slowness

**Idea.** Object identity changes slowly over time, while pixels change fast as the object or
the eye moves. Features that change slowly are therefore likely to be invariant ones.
Temporal contiguity acts as a free, unsupervised teaching signal.

- **Trace rule (Földiák 1991)** [15]: a Hebbian rule where the postsynaptic term is a
  low-pass-filtered trace, `ȳ(t) = (1−δ) ȳ(t−1) + δ y(t)`, `Δw = η ȳ(t)(x(t) − w)`. Trained on
  sweeping oriented bars, units became position-invariant, like complex cells. Wallis & Rolls
  [16] used trace learning in a hierarchical model of the ventral stream (VisNet).
- **Anti-Hebbian differential rule (Mitchison 1991)** [17]: removing time variation by
  penalising `ẏ`.
- **Slow feature analysis (Wiskott & Sejnowski 2002)** [18]: find functions `yᵢ = gᵢ(x)` that
  minimise `⟨ẏᵢ²⟩` subject to `⟨yᵢ⟩ = 0`, `⟨yᵢ²⟩ = 1` (no trivial constant solution) and
  `⟨yᵢ yⱼ⟩ = 0` for `j < i` (decorrelated, so units don't all learn the same feature).
  Applied to natural image sequences, SFA learns complex-cell properties [19].
- **Slowness and STDP** [20]: Sprekeler, Michaelis & Wiskott show that STDP-like learning can
  implement SFA under some conditions. The paper cites this work [2].
- Related: Becker & Hinton [21] maximise mutual information between neighbouring patches,
  another way to use "nearby things share a cause".

**Link to LPL.** The paper says the predictive term makes LPL "similar to slow feature analysis
(SFA)" [2]. The SFA problem lines up with the three LPL terms one to one:

| SFA                         | LPL                               |
|-----------------------------|-----------------------------------|
| minimise `⟨ẏ²⟩` (slowness)    | predictive term                   |
| unit variance constraint    | Hebbian (variance-raising) term   |
| decorrelation constraint    | decorrelation term                |

The difference is that SFA enforces the constraints exactly, as a global whitening and
eigenvalue problem over the whole input. LPL turns them into online plasticity terms with
different locality:
- **Predictive and Hebbian terms:** at synapse `W_ij` these need only the presynaptic
  activity `x_j`, the postsynaptic neuron's own output `z_i` (now and one step ago) and
  running estimates of its own mean and variance. A single synapse could plausibly compute
  them.
- **Decorrelation term:** the corrected update for neuron `i` contains
  `Σ_{k≠i} (z_k − z̄_k) C_ik`. That depends on the **other neurons in the layer** and their
  pairwise covariances with `i`, which an isolated feedforward synapse does not have. The
  objective is **layer-local** (no gradients pass between layers), not synapse-local. The
  authors propose that interactions within the layer, namely lateral inhibition with
  inhibitory plasticity, could provide decorrelation in biology [1, 2]. Their spiking model
  implements it that way (r0002 notes §4).

## 4. Predictive coding

**Classical predictive coding.**
- **Retina** (Srinivasan, Laughlin & Dubs 1982) [22]: centre-surround inhibition subtracts a
  prediction of a pixel from its neighbours and transmits only the residual. This is
  efficient coding.
- **Cortex** (Rao & Ballard 1999) [23]: a hierarchy where higher areas send top-down
  predictions of lower-area activity and error units send the residual upwards. This
  explains extra-classical receptive field effects such as end-stopping. Friston [24]
  generalised it to free-energy / hierarchical Bayesian inference.
- **Predictive processing as a cortical computation** (Keller & Mrsic-Flogel 2018) [25]:
  evidence for prediction-error-like responses, for example to visuomotor mismatch in mouse
  V1.
- **Temporal prediction** (Singer et al. 2018) [26]: training a network to predict the
  immediate future of natural movies reproduces many V1 receptive field properties. Bialek,
  Nemenman & Tishby [27] give an information-theoretic account of the predictive information
  in a signal.

**How LPL differs (important for the talk and Q&A).** Classical predictive coding predicts
the **input** (it needs a generative/decoder pathway and explicit error neurons). LPL predicts
in **latent space**: a neuron's output at time t is pushed towards its own output at t−Δt
(with a stop-gradient on the past in the Methods and the single-neuron code, symmetric in the
deep-network code; see Section 0). There is no decoder and no reconstruction error at the input. The authors
argue this is more plausible since there is little experimental support for input-level
prediction errors [1]. "Predictive" in LPL is therefore close to "temporally consistent" or
"slow". The paper cites Rao & Ballard, Keller & Mrsic-Flogel and Singer et al. for this
background [2]. Machine learning has a parallel: Contrastive Predictive Coding [28] also
predicts in latent space.

## 5. Self-supervised learning and representational collapse

**Joint-embedding SSL.** Two "views" of the same thing (two augmentations of an image, or
two adjacent video frames) are passed through an encoder, and the loss makes their embeddings
agree. Labels are never used. Linear readout on frozen features is the standard test.

**The collapse problem.** "Make the two embeddings agree" has a trivial minimiser: output a
constant. The paper's wording: "without any forces opposing this representational pull, such
learning inevitably leads to 'representational collapse'" [2]. There are two kinds:
- **complete collapse**: all inputs map to the same point;
- **dimensional collapse**: the embeddings span only a low-dimensional subspace (some units are
  dead or redundant) [29, 30].

The paper's two ablations show the two kinds separately. Values are read off CIFAR-10
ED Fig. 9c–d (r0002 notes §3.5):
- **Hebbian off → complete collapse.** Every layer goes silent (mean activity ≈ 0). The total
  variance is zero, so the participation-ratio dimensionality is undefined, and ED Fig. 9c
  has no bar for this condition.
- **Decorrelation off → dimensional collapse.** Activity stays on (mean activity ≈ 2–3 per
  layer), but the participation ratio is ≈ 1, meaning about one active dimension.

The STL-10 Fig. 3d legend summarises both as dimensionality that "collapses to one" [2]. For
the talk, the CIFAR-10 panels give the clearer story: silent units in one case, one active
dimension in the other.

**Families of fixes.**
- **Contrastive (SimCLR, CPC, MoCo)** [28, 31, 32]: also push apart embeddings of *different*
  images (negatives). This works but needs many negatives (large batches or memory banks) and
  a comparison across samples that is hard to make local in biology. CLAPP [33] is a
  layer-local contrastive rule cited by the paper [2]. The paper's own contrastive comparison
  in Table 1 is an LPL-architecture variant trained with negative samples, not CLAPP itself
  (r0002 notes §3.5).
- **Asymmetric / stop-gradient (BYOL, SimSiam)**: BYOL [34] trains an online network with a
  predictor head to predict the output of a target network whose weights are an exponential
  moving average of the online weights. SimSiam [35] shows that a predictor plus
  **stop-gradient** on one branch is enough, with no negatives and no EMA. Tian, Chen &
  Ganguli [36] analyse why these dynamics avoid collapse. BYOL and SimSiam are not cited in
  the bioRxiv v3 text I read. They are in the notes for the stop-gradient analogy only.
- **Redundancy reduction (Barlow Twins)** [37]: drive the cross-correlation matrix `C` between
  the two views' (batch-normalised) embeddings to the identity:
  `L = Σᵢ (1 − Cᵢᵢ)² + λ Σᵢ Σ_{j≠i} Cᵢⱼ²`. The diagonal gives invariance and the off-diagonal
  gives decorrelation. Named after Barlow's redundancy-reduction hypothesis [38].
- **Variance-Invariance-Covariance (VICReg)** [39]: three explicit terms, one for each job:
  - invariance: mean squared distance between the two views' embeddings;
  - variance: a hinge keeping each dimension's batch std above a threshold γ (= 1);
  - covariance: the sum of squared off-diagonal covariances, pushed to zero.
  The default weights are 25 / 25 / 1 [39]. VICReg needs no weight sharing, no stop-gradient,
  no EMA and no negatives. The paper cites VICReg for its variance term as a way to avoid
  collapse [2].
- **Layer-local / greedy training**: Greedy InfoMax [40] trains each module with its own
  InfoNCE loss and no gradients between modules. CLAPP [33] makes this a local plasticity rule.
  Both are relevant because LPL is also layer-local.

**Link to LPL (the main slide of the background).**

| VICReg term  | LPL term                                     | job                                |
|--------------|----------------------------------------------|------------------------------------|
| invariance   | predictive (current vs previous output)      | pull adjacent views together       |
| variance     | Hebbian, variance-scaled (`−log σ²`?)        | prevent complete collapse          |
| covariance   | decorrelation                                | prevent dimensional collapse       |

LPL is roughly "VICReg made layer-local, online and temporal": temporal neighbours instead of
augmented pairs (the paper uses augmentations as a stand-in for temporal transitions in the
image experiments), one layer at a time, with the variance term coming out as a BCM-like
Hebbian rule.

**On the stop-gradient analogy with SimSiam and BYOL:** the parallel holds only for the Methods
formulation and the single-neuron code, which detach the past output. The deep-network code
behind the published conv-net results uses a symmetric MSE with no stop-gradient and no
predictor head (Section 0). There, collapse is prevented by the variance and decorrelation
terms, as in VICReg, not by the asymmetry that SimSiam and BYOL rely on. VICReg is therefore
the closer analogue for the deep-network results. The exact
variance term is the negative log variance per unit, `−log σᵢ²` (Eq. 5; r0002 notes §1.2),
a log-variance analogue of VICReg's hinge on the standard deviation.

Our reproduction tests this table with **two separate sets of ablations**:
- **Conv net (card r0013):** three single-term removals, each against full LPL at the same
  budget. They are **predictive off**, **Hebbian off** and **decorrelation off**. In the paper
  (Fig. 3 on STL-10, ED Fig. 9 on CIFAR-10) these give three different failures [1]:
  - *Hebbian off*: activity goes to zero in every layer and readout falls to chance. This is
    complete collapse. Dimensionality is undefined because the units are silent.
  - *Decorrelation off*: activity stays on, but there is about one active dimension
    (participation ratio ≈ 1, ED Fig. 9c) and readout is about 0.2. This is dimensional
    collapse.
  - *Predictive off*: activity stays on and dimensionality is kept. It is even *higher* than
    LPL's (CIFAR-10 ED Fig. 9c: ≈ 27 vs ≈ 14.5). Yet linear class readout falls with depth to
    below pixel level. This is the key control.
    - **Observed:** avoiding collapse is not enough for good **linear class readout**.
    - **Interpretation, not shown directly:** without the slowness term the features have
      lost task-relevant invariance. Readout accuracy measures how well a linear classifier
      recovers class labels. Features could be stable across transformations and still carry
      little class information, so low readout does not by itself prove the features vary
      across views.
    - **Direct test:** compare each unit's responses to the two views of the same image
      (e.g. the predictive loss, or the correlation of view-1 and view-2 responses, on held-out
      data) between LPL and Pred. off. I have not seen such a comparison for this ablation in
      the r0002 notes. If our conv-net code logs that quantity, it would turn the
      interpretation into a measurement.
- **Single neuron (card r0011):** LPL, Hebbian-only (= predictive off) and predictive-only
  (= Hebbian off), matching the Fig. 2 conditions above.

## 6. Invariance in the ventral stream

**Anatomy.** The ventral visual stream runs from V1 through V2 and V4 to inferotemporal
cortex (IT) [41]. Along it, receptive fields grow and preferred features grow more complex,
from oriented edges (Hubel & Wiesel simple and complex cells [42]) to object parts and whole
objects in IT [43, 44].

**Invariance (tolerance).** IT neurons keep their object preferences across changes in
position, size and pose. Selectivity and tolerance *both* increase from V4 to IT [45], so
the trade-off between them is overcome step by step.

**Untangling.** DiCarlo & Cox [46] and DiCarlo, Zoccolan & Rust [47] describe object
recognition as untangling: in pixel space, the images of one object under all its
transformations form a curved manifold tangled with other objects' manifolds. The ventral
stream reshapes them so that objects become **linearly separable** at the IT population
level. Evidence: a linear classifier on a few hundred IT neurons decodes object category and
identity within ~100 ms, and the decoding generalises across position and scale [48].

*Talk point:* this is why the paper (and our reproduction) uses **linear readout accuracy
per layer** as the main measure of representation quality. It is the computational version
of "untangled".

**Models.**
- Neocognitron [49] and HMAX [50]: hierarchies that alternate feature-selective "simple"
  stages with pooling "complex" stages. In HMAX invariance is built in by max-pooling, not
  learned.
- Yamins et al. (2014) [51] chose hierarchical CNNs **for object-recognition performance**,
  using labelled categorisation tasks and no fitting to neural data. The model's top layer
  then predicted IT responses well, and its intermediate layers predicted V4. Their model was
  built by *hierarchical modular optimisation* (HMO), which combines boosting with a
  hyperparameter search over architectures. It was not a single network trained end-to-end
  with backprop, though later goal-driven models are usually trained that way. For this talk,
  the relevant point is the **supervision**: the result depends on optimising with object
  labels, which the brain does not have.
- Self-supervised CNNs match ventral-stream responses about as well as supervised ones
  (Zhuang et al. 2021) [52]. That motivates asking whether a *local, unsupervised* rule like
  LPL can get there.

**The open question LPL addresses.** Where does the invariance come from, given no labels and
no backprop through the hierarchy? Temporal-slowness theories (Section 3) say it comes from
the statistics of natural visual experience. Li & DiCarlo tested this directly.

## 7. Li & DiCarlo: unsupervised temporal slowness learning in IT

**Psychophysics first.** Cox, Meier, Oertelt & DiCarlo [53] "broke" position invariance in
humans. When object identity was secretly swapped during saccades, so that one object at a
peripheral position was consistently followed by a different object at the fovea, subjects
began to confuse those object pairs at that position.

**Li & DiCarlo 2008 (Science)** [54] did the neural version in monkey IT:
- Recorded IT neurons with a preferred object **P** and a less preferred object **N**.
- **Swap exposure**: when the monkey saccaded to an object at one peripheral position (the
  *swap position*), the object was replaced by the other one during the saccade, so the
  retinal image at the swap position was paired in time with the other object at the fovea.
  At a second, *non-swap* position, exposures were normal (identity preserved).
- **Result**: the neurons' selectivity `(P − N)` at the swap position decreased with exposure
  and could reverse, while selectivity at the non-swap position changed little [54]. The
  effect was "substantial, increased with experience, and was significant in single IT
  neurons after just 1 hour" [54]. The authors called it **unsupervised temporal slowness
  learning (UTL)**: no reward or label was tied to the swap.

**Li & DiCarlo 2010 (Neuron)** [55] extended this to **size tolerance**. Swapping object
identity across a change in size reshaped IT size tolerance "with a quantitatively similar
magnitude" to the position effect, even under naturally occurring dynamic visual experience
without eye movements [55]. Their conclusion: the ventral stream uses a general unsupervised
tolerance-learning algorithm [55].

**Link to LPL.** This is the paper's main biological test. The paper cites the 2008 Science
paper [54] as the experiment it simulates (ref. 14 in the bioRxiv text [2]). It takes a deep
network trained with LPL, exposes it to the swap protocol, and compares the change in P − N
selectivity at swap and non-swap positions with the replotted monkey data. Details from the
r0002 notes (§4) [1]:
- It is **Fig. 4**, a **position** swap after Li & DiCarlo 2008.
- The network is VGG-11 without biases, pretrained with LPL on STL-10, with a dense 512-unit
  layer on top.
- P − N selectivity falls at the swap position only and controls are unchanged. The fall
  comes from both a rise in N and a drop in P.
- The paper says LPL "qualitatively reproduced" the experiment.

The mechanism is intuitive: the predictive term pulls the representation of "P at the swap
position" towards the representation of what follows it in time (N at the fovea), so
selectivity at that position erodes. This is my reasoning, not a result the paper reports:
a rule without the temporal term has nothing that links the two objects across the swap, so
it should not show the effect.

**Scope status: undecided.** The r0002 notes *propose* leaving the swap simulation out of our
experiments, given the one-GPU budget. This is only a proposal. Including or excluding it is
the researcher's decision, to be made in card r0004 (map figures to experiments), and no
answer has been recorded yet. Until then, these notes treat the swap experiment as background
for the talk and make no assumption either way about whether we reproduce it.

---

## 8. One-line takeaways for the talk

- **Hebb / Oja**: correlation-based plasticity finds high-variance directions (PCA) and is
  unstable without normalisation.
- **BCM**: a sliding threshold stabilises Hebbian learning and creates selectivity. LPL is
  BCM-like with a threshold that is linear in the running mean, shifted by the predictive
  (dz/dt) term, and a learning strength scaled by 1/variance.
- **Slowness / SFA**: objects change slowly and pixels change fast, so learning slow features
  gives invariance. SFA = slowness + unit variance + decorrelation, the same three ingredients
  as LPL.
- **Predictive coding**: LPL predicts its own next *latent* state, not the input, so it needs
  no decoder and no input error neurons.
- **SSL and collapse**: pulling views together collapses unless something keeps variance up
  and dimensions decorrelated. LPL ≈ a layer-local, temporal VICReg.
- **Ventral stream**: invariance and linear separability rise along V1→IT, which is why
  linear readout is the benchmark.
- **Li & DiCarlo**: temporally swapped experience reshapes IT invariance within hours and
  without supervision, which is the behaviour LPL's predictive term predicts.

---

## References

Verification status: **[v]** = citation details (authors, year, venue) checked against an
online record during this card (bioRxiv v3 reference list [2], publisher/DSpace records, or
arXiv/ICLR pages). Unmarked = standard citation written from memory and not looked up in
this card. Check those before they go on a slide.

1. **[v]** Halvagal, M. S. & Zenke, F. (2023). The combination of Hebbian and predictive
   plasticity learns invariant object representations in deep sensory networks. *Nature
   Neuroscience* 26, 1906–1915. doi:10.1038/s41593-023-01460-y. Code:
   github.com/fmi-basel/latent-predictive-learning
2. **[v]** Halvagal, M. S. & Zenke, F. (2022/2023). Same title, bioRxiv
   doi:10.1101/2022.03.17.484712 (v3 read for this card; it may differ from the published
   version).
3. Hebb, D. O. (1949). *The Organization of Behavior: A Neuropsychological Theory*. Wiley.
4. Bliss, T. V. P. & Lømo, T. (1973). Long-lasting potentiation of synaptic transmission in
   the dentate area of the anaesthetized rabbit following stimulation of the perforant path.
   *J. Physiol.* 232, 331–356.
5. Markram, H., Lübke, J., Frotscher, M. & Sakmann, B. (1997). Regulation of synaptic
   efficacy by coincidence of postsynaptic APs and EPSPs. *Science* 275, 213–215.
6. Bi, G.-Q. & Poo, M.-M. (1998). Synaptic modifications in cultured hippocampal neurons:
   dependence on spike timing, synaptic strength, and postsynaptic cell type. *J. Neurosci.*
   18, 10464–10472.
7. Miller, K. D. & MacKay, D. J. C. (1994). The role of constraints in Hebbian learning.
   *Neural Computation* 6, 100–126.
8. Turrigiano, G. G., Leslie, K. R., Desai, N. S., Rutherford, L. C. & Nelson, S. B. (1998).
   Activity-dependent scaling of quantal amplitude in neocortical neurons. *Nature* 391,
   892–896.
9. Zenke, F. & Gerstner, W. (2017). Hebbian plasticity requires compensatory processes on
   multiple timescales. *Phil. Trans. R. Soc. B* 372, 20160259.
10. Sejnowski, T. J. (1977). Storing covariance with nonlinearly interacting neurons.
    *J. Math. Biol.* 4, 303–321.
11. **[v]** Oja, E. (1982). Simplified neuron model as a principal component analyzer.
    *J. Math. Biol.* 15(3), 267–273.
12. **[v]** Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). Theory for the
    development of neuron selectivity: orientation specificity and binocular interaction in
    visual cortex. *J. Neurosci.* 2(1), 32–48.
13. Intrator, N. & Cooper, L. N. (1992). Objective function formulation of the BCM theory of
    visual cortical plasticity: statistical connections, stability conditions. *Neural
    Networks* 5, 3–17.
14. **[v]** Cooper, L. N. & Bear, M. F. (2012). The BCM theory of synapse modification at 30:
    interaction of theory with experiment. *Nat. Rev. Neurosci.* 13, 798–810.
15. Földiák, P. (1991). Learning invariance from transformation sequences. *Neural
    Computation* 3(2), 194–200.
16. Wallis, G. & Rolls, E. T. (1997). Invariant face and object recognition in the visual
    system. *Prog. Neurobiol.* 51, 167–194.
17. Mitchison, G. (1991). Removing time variation with the anti-Hebbian differential synapse.
    *Neural Computation* 3, 312–320.
18. **[v]** Wiskott, L. & Sejnowski, T. J. (2002). Slow feature analysis: unsupervised learning
    of invariances. *Neural Computation* 14(4), 715–770.
19. Berkes, P. & Wiskott, L. (2005). Slow feature analysis yields a rich repertoire of complex
    cell properties. *J. Vision* 5(6), 579–602.
20. **[v]** Sprekeler, H., Michaelis, C. & Wiskott, L. (2007). Slowness: an objective for
    spike-timing-dependent plasticity? *PLoS Comput. Biol.* 3(6), e112.
21. Becker, S. & Hinton, G. E. (1992). Self-organizing neural network that discovers surfaces
    in random-dot stereograms. *Nature* 355, 161–163.
22. Srinivasan, M. V., Laughlin, S. B. & Dubs, A. (1982). Predictive coding: a fresh view of
    inhibition in the retina. *Proc. R. Soc. Lond. B* 216, 427–459.
23. **[v]** Rao, R. P. N. & Ballard, D. H. (1999). Predictive coding in the visual cortex: a
    functional interpretation of some extra-classical receptive-field effects. *Nat.
    Neurosci.* 2(1), 79–87.
24. Friston, K. (2005). A theory of cortical responses. *Phil. Trans. R. Soc. B* 360,
    815–836.
25. **[v]** Keller, G. B. & Mrsic-Flogel, T. D. (2018). Predictive processing: a canonical
    cortical computation. *Neuron* 100(2), 424–435.
26. **[v]** Singer, Y., Teramoto, Y., Willmore, B. D. B., Schnupp, J. W. H., King, A. J. &
    Harper, N. S. (2018). Sensory cortex is optimized for prediction of future input. *eLife*
    7, e31557.
27. Bialek, W., Nemenman, I. & Tishby, N. (2001). Predictability, complexity, and learning.
    *Neural Computation* 13, 2409–2463.
28. **[v]** van den Oord, A., Li, Y. & Vinyals, O. (2018). Representation learning with
    contrastive predictive coding. arXiv:1807.03748.
29. Hua, T., Wang, W., Xue, Z., Ren, S., Wang, Y. & Zhao, H. (2021). On feature decorrelation
    in self-supervised learning. *ICCV 2021*, 9598–9608.
30. Jing, L., Vincent, P., LeCun, Y. & Tian, Y. (2022). Understanding dimensional collapse in
    contrastive self-supervised learning. *ICLR 2022*.
31. **[v]** Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. (2020). A simple framework for
    contrastive learning of visual representations (SimCLR). *ICML 2020*, PMLR 119,
    1597–1607.
32. He, K., Fan, H., Wu, Y., Xie, S. & Girshick, R. (2020). Momentum contrast for unsupervised
    visual representation learning (MoCo). *CVPR 2020*, 9729–9738.
33. **[v]** Illing, B., Ventura, J., Bellec, G. & Gerstner, W. (2021). Local plasticity rules
    can learn deep representations using self-supervised contrastive predictions (CLAPP).
    *NeurIPS 34*.
34. Grill, J.-B. et al. (2020). Bootstrap your own latent: a new approach to self-supervised
    learning (BYOL). *NeurIPS 33*, 21271–21284.
35. Chen, X. & He, K. (2021). Exploring simple Siamese representation learning (SimSiam).
    *CVPR 2021*, 15750–15758.
36. Tian, Y., Chen, X. & Ganguli, S. (2021). Understanding self-supervised learning dynamics
    without contrastive pairs. *ICML 2021*, PMLR 139, 10268–10278.
37. Zbontar, J., Jing, L., Misra, I., LeCun, Y. & Deny, S. (2021). Barlow Twins:
    self-supervised learning via redundancy reduction. *ICML 2021*, PMLR 139, 12310–12320.
    (Venue found only in a model-generated summary of the bioRxiv reference list, so not
    checked directly.)
38. Barlow, H. B. (1961). Possible principles underlying the transformations of sensory
    messages. In W. A. Rosenblith (ed.), *Sensory Communication*, 217–234. MIT Press.
39. **[v]** Bardes, A., Ponce, J. & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance
    Regularization for self-supervised learning. *ICLR 2022*. arXiv:2105.04906.
40. **[v]** Löwe, S., O'Connor, P. & Veeling, B. (2019). Putting an end to end-to-end:
    gradient-isolated learning of representations (Greedy InfoMax). *NeurIPS 32*.
41. Felleman, D. J. & Van Essen, D. C. (1991). Distributed hierarchical processing in the
    primate cerebral cortex. *Cereb. Cortex* 1, 1–47.
42. Hubel, D. H. & Wiesel, T. N. (1962). Receptive fields, binocular interaction and
    functional architecture in the cat's visual cortex. *J. Physiol.* 160, 106–154.
43. Tanaka, K. (1996). Inferotemporal cortex and object vision. *Annu. Rev. Neurosci.* 19,
    109–139.
44. Logothetis, N. K. & Sheinberg, D. L. (1996). Visual object recognition. *Annu. Rev.
    Neurosci.* 19, 577–621.
45. Rust, N. C. & DiCarlo, J. J. (2010). Selectivity and tolerance ("invariance") both
    increase as visual information propagates from cortical area V4 to IT. *J. Neurosci.* 30,
    12978–12995.
46. DiCarlo, J. J. & Cox, D. D. (2007). Untangling invariant object recognition. *Trends Cogn.
    Sci.* 11, 333–341.
47. DiCarlo, J. J., Zoccolan, D. & Rust, N. C. (2012). How does the brain solve visual object
    recognition? *Neuron* 73, 415–434.
48. Hung, C. P., Kreiman, G., Poggio, T. & DiCarlo, J. J. (2005). Fast readout of object
    identity from macaque inferior temporal cortex. *Science* 310, 863–866.
49. Fukushima, K. (1980). Neocognitron: a self-organizing neural network model for a mechanism
    of pattern recognition unaffected by shift in position. *Biol. Cybern.* 36, 193–202.
50. Riesenhuber, M. & Poggio, T. (1999). Hierarchical models of object recognition in cortex.
    *Nat. Neurosci.* 2, 1019–1025.
51. Yamins, D. L. K. et al. (2014). Performance-optimized hierarchical models predict neural
    responses in higher visual cortex. *PNAS* 111, 8619–8624.
52. Zhuang, C. et al. (2021). Unsupervised neural network models of the ventral visual stream.
    *PNAS* 118(3), e2014196118.
53. Cox, D. D., Meier, P., Oertelt, N. & DiCarlo, J. J. (2005). 'Breaking' position-invariant
    object recognition. *Nat. Neurosci.* 8, 1145–1147.
54. **[v]** Li, N. & DiCarlo, J. J. (2008). Unsupervised natural experience rapidly alters
    invariant object representation in visual cortex. *Science* 321(5895), 1502–1507.
    doi:10.1126/science.1160028.
55. **[v]** Li, N. & DiCarlo, J. J. (2010). Unsupervised natural visual experience rapidly
    reshapes size-invariant object representation in inferior temporal cortex. *Neuron*
    67(6), 1062–1075.

### Sources consulted online for this card
- r0002 paper notes: `research/papers/halvagal-zenke-2023-notes.md` (published article, SI
  and official code; used for the LPL equations, Fig. 2 / Fig. 3 / ED Fig. 9 ablations and
  Fig. 4)
- Yamins et al. 2014, author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC4270441/
  (HMO description, as cited in check 001; not fetched by me)
- bioRxiv v3 full text: https://www.biorxiv.org/content/10.1101/2022.03.17.484712v3.full
  (the Nature HTML was behind a login for the fetch tool and PMC returned a captcha)
- Nature Neuroscience record: https://www.nature.com/articles/s41593-023-01460-y
- Li & DiCarlo 2008: https://dicarlolab.mit.edu/?p=216 ; https://news.mit.edu/2008/neuron-object-0911
- Li & DiCarlo 2010: https://dspace.mit.edu/handle/1721.1/96054 ; https://dicarlolab.mit.edu/?p=194
- VICReg: https://arxiv.org/abs/2105.04906 ; https://iclr.cc/virtual/2022/poster/6481
- Official LPL code: https://github.com/fmi-basel/latent-predictive-learning
  - `models/module.py` at commit 0210f55d72f1 (read for this card: deep-network
    predictive loss is `F.mse_loss(z1, z2)` without `.detach()`, lines 72 and 133)
  - `erratum/erratum.md` (corrected decorrelation term)
