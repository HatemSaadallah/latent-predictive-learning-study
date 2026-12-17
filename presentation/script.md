# Speaker script

Written by `node build_deck.js` from the script objects in `deck_background.js` and
`deck_results.js`; edit those, not this file. The same text is in the PowerPoint speaker notes.

Main talk: 16 slides, 18:30 of the 20-minute slot. The rest is
for Zoom, the handover and pauses. Only SAY and → NEXT are spoken; the build checks their pace
(105–150 words per minute). MATH BOX, GRAPH and OPTIONAL are for reference and questions.

## Timing

| # | Slide | Speaker | Time | Ends at | Spoken words | wpm |
|---|---|---|---|---|---|---|
| 1 | Title | Hatem | 0:30 | 0:30 | 66 | 132 |
| 2 | Along the ventral stream, objects become linearly separable | Hatem | 1:00 | 1:30 | 125 | 125 |
| 3 | Identity changes slowly, pixels change fast: a free teaching signal | Hatem | 1:00 | 2:30 | 127 | 127 |
| 4 | Hebbian learning chases variance; "make two views agree" collapses | Hatem | 1:10 | 3:40 | 146 | 125 |
| 5 | LPL: stay predictable, keep variance, decorrelate | Hatem | 1:40 | 5:20 | 221 | 133 |
| 6 | LPL has a BCM-like sliding threshold; each block has its own loss | Hatem | 1:15 | 6:35 | 167 | 134 |
| 7 | What the paper shows: four findings | Hatem | 1:00 | 7:35 | 123 | 123 |
| 8 | Why it works: LPL picks the least change per unit of variance | Hatem | 1:20 | 8:55 | 178 | 134 |
| 9 | Our single neuron picks the slow feature; predictive-only goes silent | Nour | 1:15 | 10:10 | 162 | 130 |
| 10 | CIFAR-10: all four Table 1 rows land within 1.5 points of the paper | Nour | 1:30 | 11:40 | 190 | 127 |
| 11 | Our extension: default layer-local VICReg reads out below LPL | Nour | 1:05 | 12:45 | 132 | 122 |
| 12 | Swap: selectivity falls only at the swap position, half the paper's drop | Nour | 1:20 | 14:05 | 170 | 128 |
| 13 | Spiking LPL learns the slow signals; STDP reproduces two of three effects | Nour | 1:25 | 15:30 | 174 | 123 |
| 14 | Extension: the causal weight change flips sign between 15 and 20 Hz | Nour | 1:15 | 16:45 | 165 | 132 |
| 15 | The core claims reproduce; three results diverge in part | Nour | 1:05 | 17:50 | 134 | 124 |
| 16 | Take-home messages | Nour | 0:40 | 18:30 | 83 | 125 |
| | **Total** | Hatem 8:55, Nour 9:35 | **18:30** | | | |

## 1. Title

**Hatem**, 0:30

**SAY**

> Hi everyone. I'm Hatem, and together with Nour we're presenting Halvagal and Zenke, 2023. Their question is simple: can a local plasticity rule, with no labels, learn the kind of object representations we see in the visual cortex? I'll cover the background, the rule and the paper's results. Then Nour will present our own reproduction, built from scratch, and one extension.

**→ NEXT**

Let's start with the brain.

**OPTIONAL: if asked**

Course brief: background, the paper's main results, an implementation of the model and our own simulations. Paper: Nat. Neurosci. 26, 1906–1915 (2023).

## 2. Along the ventral stream, objects become linearly separable

**Hatem**, 1:00

**SAY**

> Along the ventral stream, from V1 to V4 to IT, neurons respond to larger parts of the image. They become more selective for objects, and at the same time more tolerant to changes in position, size and pose. Rust and DiCarlo showed that selectivity and tolerance rise together. DiCarlo and Cox call this untangling: object manifolds that are tangled in pixel space become linearly separable in IT. And Hung and colleagues could read object identity out of IT with a simple linear classifier. That's why a linear readout is our benchmark for the rest of the talk. Deep networks trained with labels predict IT responses well, but the brain has no labels and no backprop.

**→ NEXT**

So which local rule could build a representation like this?

**GRAPH: what to point at**

Left: the hierarchy V1 → V2 → V4 → IT. Right: two object manifolds. In pixel space no straight line separates them; after untangling, one does.

**OPTIONAL: if asked**

Why a linear readout? It measures what one downstream layer of weights could decode, so it credits the representation, not the readout. Hung et al. 2005 decoded IT this way; Yamins et al. 2014 compared supervised deep nets with IT.

## 3. Identity changes slowly, pixels change fast: a free teaching signal

**Hatem**, 1:00

**SAY**

> So where could invariance come from without labels? Here's the key observation. Within a second of natural vision, the pixels on your retina change completely, but the object you're looking at usually stays the same. Identity changes slowly; pixels change fast. Földiák's trace rule and slow feature analysis turn this into a learning goal: find the features that change slowly over time. The world provides this teaching signal for free. And the brain seems to use it. Li and DiCarlo swapped one object for another during eye movements to one position. Within about an hour, with no reward, IT neurons lost selectivity at that position only. Nour will come back to this swap experiment.

**→ NEXT**

So why not simply use Hebbian learning, or ask nearby moments to agree?

**MATH BOX (reference)**

Slow feature analysis (Wiskott & Sejnowski 2002): minimise ⟨(dz/dt)²⟩ subject to ⟨z⟩ = 0, ⟨z²⟩ = 1, and different outputs decorrelated. Slowness, unit variance and decorrelation are the same three ingredients LPL uses.

**GRAPH: what to point at**

Top row: frames over time, the object stays the same while the pixels change. Bottom: object identity is a slow line; pixel values jump.

**OPTIONAL: if asked**

Li & DiCarlo 2008 (Science 321, 1502): during saccades to one retinal position the object was swapped; IT selectivity (preferred minus non-preferred response) fell at that position only, within about an hour. The schematic is on slide 12.

## 4. Hebbian learning chases variance; "make two views agree" collapses

**Hatem**, 1:10

**SAY**

> Both of these ideas fail on their own. On the left is Hebbian learning. Plain Hebb, pre times post, is unstable, and Oja's normalised version converges to the direction with the largest variance in the input. But the largest variance is often noise, lighting or background, not the identity of the object. On the right is the opposite idea, from machine learning: show two views of the same image and ask the network to give the same output. That's slowness again, with augmentations playing the role of time. But this goal has a trivial solution: output a constant. Every image maps to the same point, and the two views agree perfectly. That's collapse. Methods like SimCLR and VICReg avoid it with extra terms, but they train the whole network with backprop.

**→ NEXT**

The paper asks whether one local rule can avoid both failures. That rule is LPL.

**MATH BOX (reference)**

Oja: Δw = η z (x − z w), converges to the first principal component of x. Two-view objective: minimise ‖z − z′‖², minimised by any constant z.

**GRAPH: what to point at**

Left: grey dots are inputs; the orange arrow is where Oja's weight vector ends up, the first principal component. Right: embeddings of many images, a spread cloud when healthy, a single point when collapsed.

**OPTIONAL: if asked**

Dimensional collapse: units stay active but all code one or two directions (backup B2). BCM's sliding threshold also stabilises Hebb (backup B1); it comes back on slide 6. SimCLR uses negative pairs; VICReg uses variance and covariance terms.

## 5. LPL: stay predictable, keep variance, decorrelate

**Hatem**, 1:40

**SAY**

> LPL, latent predictive learning, puts three terms in one objective, and every term is local to a layer. The first, in blue, is predictive. It pulls the output at one moment towards the output a moment earlier, so the neuron becomes slow, or invariant. Alone, this would collapse, as we just saw. The second, in orange, is Hebbian. It rewards each neuron for keeping its output variance up. It's written as minus the log of the variance, so the push gets stronger as the variance gets smaller, and that's what stops the collapse. Why call it Hebbian? Its gradient is the input times the output minus its mean, divided by the variance: a covariance rule, as in the course. The third, in green, decorrelates the neurons of a layer, so they don't all learn the same feature. A small weight decay keeps the weights finite. Two things to notice. First, the prediction happens in the neuron's own output space: there's no decoder and no reconstruction of the image. Second, the rule only needs the neuron's current and previous output, its running mean and variance, and its neighbours' outputs. In the deep network, though, the mean and variance are taken over a batch of images rather than over time.

**→ NEXT**

There's a neat way to read this rule as a classic plasticity rule.

**MATH BOX (reference)**

L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr + (η_w/2)‖W‖², with λ1 = 1 and λ2 = 10 (λ: "lambda"; η_w: weight decay).
L_pred = 1/(2MB) Σ_b Σ_i (z_i(t) − SG[z_i(t − Δt)])², SG = stop-gradient on the past.
L_Hebb = −(1/M) Σ_i log σ_i²(t), σ_i² the running output variance (σ: "sigma").
L_decorr = 1/(M² − M) Σ_{i≠k} C_ik², C the covariance of the layer's outputs.
M: neurons in the layer; B: batch size.

**GRAPH: what to point at**

Top box: the objective, one colour per term. Below: each term, what it does, its formula, and what fails without it.

**OPTIONAL: if asked**

Why log variance? Its gradient is (1/σ²)(z − z̄) times the input, so the Hebbian push grows as the variance shrinks. Decorrelation's gradient is anti-Hebbian between neighbours (Földiák 1990); in the spiking model, inhibitory plasticity does this job. Locality caveats: batch statistics, convolutional weight sharing, and a layer-wide covariance in the deep network. The SI writes 1/(2M); constant factors only rescale λ1. In the official code the predictive term is a symmetric MSE between both views (backup B23). The rule on one neuron, drawn: backup B3.

## 6. LPL has a BCM-like sliding threshold; each block has its own loss

**Hatem**, 1:15

**SAY**

> If you rearrange the single-neuron rule, LPL becomes a BCM rule. BCM says: activity above a threshold strengthens the synapse, activity below it weakens it. In LPL, the threshold sits at the neuron's average activity, shifted by how fast its output is changing. If the output is rising quickly, the threshold rises too, the synapse weakens, and the neuron slows down. Strictly, it's a covariance rule with a sliding threshold: BCM's threshold grows faster than linearly with activity. On the right is how this scales to a deep network, a VGG-11. Each block gets its own LPL loss on its averaged output. Inside a block, we compute that local gradient with ordinary automatic differentiation. But the output is detached before the next block, so no gradient ever crosses between layers. That's much closer to what a real synapse can know. This is layer-local LPL, the version we reproduce. End-to-end LPL, at the bottom, backpropagates through everything and is only a comparison.

**→ NEXT**

So what did the paper find?

**MATH BOX (reference)**

dW_j/dt = (ηλ/σ_z²) x_j f′(a) (z − Θ), with Θ(t) = z̄ + (σ_z²/λ) dz/dt (Θ: "theta").
z̄, σ_z²: running mean and variance of the output; f′(a): the neuron's gain; η: learning rate; λ: Hebbian weight. In simulations dz/dt is a finite difference, (z(t) − z(t − Δt))/Δt. Obtained from Eq. 1 by factoring out λ/σ_z² (backup B4).

**GRAPH: what to point at**

Left: the threshold. Right, top row: pink bars are stop-gradients, and each dashed arrow shows a loss's gradient staying inside its block. Bottom row: the long arrow is end-to-end backprop, the comparison.

**OPTIONAL: if asked**

BCM's threshold is supralinear in mean activity (for example E[z²]); LPL's is linear in z̄ and shifted by dz/dt. The direction above/below Θ assumes f′ > 0 and λ > 0. Autodiff inside a block is still local: the gradient uses only that block's input and output. LPL compared with SFA and VICReg term by term: backup B5.

## 7. What the paper shows: four findings

**Hatem**, 1:00

**SAY**

> Here are the paper's four main findings, which we then tried to reproduce. First, a single LPL neuron picks the slow feature at every noise level, with a selectivity of about 0.73, while purely Hebbian rules follow whichever input has more variance. Second, a VGG-11 trained layer by layer with LPL reaches 59.4 percent linear readout on CIFAR-10. That's far above the 35.9 percent from raw pixels, though below supervised layer-local training, at 81.7. Third, exposed to the swap protocol, the network loses selectivity at the swapped position only, down to about 0.3 of its starting value, like IT. Fourth, the same rule works with spiking neurons, and an STDP-like timing window emerges.

**→ NEXT**

Before our results, why does this rule work at all?

**GRAPH: what to point at**

Four cards, one per finding; the blue number is the headline value the paper reports.

**OPTIONAL: if asked**

The paper's own figures are in backup B6–B8. 81.7 % is supervised layer-local training; supervised end to end is 87.1 % (slide 10). The swap network is the STL-10 network plus one dense layer trained with LPL during the swap.

## 8. Why it works: LPL picks the least change per unit of variance

**Hatem**, 1:20

**SAY**

> Here's the answer, worked out for one neuron. Take its loss on average. The blue term costs change between consecutive moments, the orange term rewards variance, and the weight decay keeps the weights finite. Minimising it splits into two parts. The weights point along the input direction that changes least per unit of variance. That's slow feature analysis, for one neuron. The length is then set by the decay against the Hebbian push. Now the table. The slow feature x barely changes, so its cost is small, about 0.08. Fast noise y changes as much as it varies, so its cost stays above one at any noise level. The noise is penalised as much as it is rewarded, so LPL picks x whatever sigma y is. Remove prediction, and only variance counts: the neuron flips to the noise once its variance passes x's, like Oja. Remove the Hebbian term, and nothing pays for activity, so the weights decay to zero. And the length predicts an activity of 3.43.

**→ NEXT**

Nour will now show whether our simulations behave like this.

**MATH BOX (reference)**

With the stop-gradient, the predictive gradient is on average that of ½⟨(z(t) − z(t − 1))²⟩. Along a unit direction u, write c_u = ½⟨(Δz_u)²⟩ and v_u = Var z_u; then L(r u) = r² c_u − log(r² v_u) + (η_w/2) r². Minimising over r gives r² = 1/(c_u + η_w/2) and L = 1 + log((c_u + η_w/2)/v_u): a generalised eigenproblem, (½Ċ + (η_w/2) I) w = μ C w, i.e. SFA with decay. Numbers from the toy config: σ_x = 0.1, clusters ±1, η_w = 0.15. ‖w‖ = 1/√(0.01 + 0.075) = 3.43.

**GRAPH: what to point at**

Left: the loss and its solution. Right: the cost per unit of variance of the two input directions; the smaller one wins. Below: what each ablation predicts.

**OPTIONAL: if asked**

Pred. off has c = 0, so it maximises variance: it flips to y once σ_y² > 1.01, i.e. σ_y ≈ 1.0. Hebb. off has nothing rewarding variance, so ‖w‖ → 0. The argument ignores batch noise and ε, and needs the noise to be uncorrelated with x. Our notes derive the same fixed point (research/papers/halvagal-zenke-2023-notes.md §2).

## 9. Our single neuron picks the slow feature; predictive-only goes silent

**Nour**, 1:15

**SAY**

> Thanks, Hatem. For every experiment we fixed pass or fail criteria in advance and ran several seeds. First question: does our single neuron behave as predicted? This is the paper's Figure 2. x sits at plus or minus one; y is fast noise, redrawn at every step, and we sweep sigma y over 4 orders of magnitude. On the x-axis is that noise level; on the y-axis, selectivity for the slow feature. LPL, in pink, stays between 0.70 and 0.74 at every noise level, matching the paper's 0.73, the hollow markers. The Hebbian-only rule and Oja flip to the noise near sigma y of one, as Hatem's argument said. With the predictive term alone, the neuron goes silent: its activity falls to about ten to the minus 8. LPL's activity ends at 3.41, against 3.43 predicted. One lesson: selectivity is scale-free, so a silent neuron still scores well. You have to look at activity to see the collapse.

**→ NEXT**

Next, the deep network.

**MATH BOX (reference)**

Selectivity (Eq. 9): χ = |⟨z⟩ at x = +1 − ⟨z⟩ at x = −1| / (z_max − z_min) (χ: "chi"). 0.73 is the ceiling for this input, not a shortfall: with the weights along x, the cluster means are ±1 but the noise still widens z's range.

**GRAPH: what to point at**

x-axis: noise level σ_y, log scale. y-axis: selectivity χ. Pink: LPL, ours, 10 seeds per point; hollow markers: the paper. The curve that matters is pink staying flat at the top while the Hebbian-only curves fall near σ_y ≈ 1.

**OPTIONAL: if asked**

One LPL seed dips at a high noise level, which the paper does not show. Activity over training (Fig. 2c): LPL ends at 3.41, predictive-only at 1.6 × 10⁻⁸ after 10000 steps (backup B9). Crossover version, ED Fig. 8: backup B10.

## 10. CIFAR-10: all four Table 1 rows land within 1.5 points of the paper

**Nour**, 1:30

**SAY**

> Second question: does LPL train a deep network layer by layer as well as the paper says? We trained a VGG-11 on CIFAR-10, 4 seeds per condition, and scored each condition once on the test set. On the left, the x-axis is the layer and the y-axis is linear readout accuracy. Our LPL curve, in pink, rises with depth, and the paper's points, the hollow circles, sit on it. The grey dashed line at the top is supervised training, also layer by layer, at 82.0 percent: the ceiling for a layer-local network. On the right is the paper's Table 1 next to ours. Layer-local LPL reaches 59.7 percent; the paper reports 59.4, a gap inside the seed noise. End to end, LPL reaches 69.9 against 70.4. Layer-local contrastive learning reaches 66.0 against 67.4. And supervised end-to-end training, the ceiling, gives 87.1 against 87.1. So all four rows land within 1.5 points, in the same order. The representation itself is learned without labels; labels only enter through the probe. And as in the paper, without the Hebbian term readout drops to chance.

**→ NEXT**

Is LPL special, or would any similar objective do?

**GRAPH: what to point at**

Left: x-axis layer 1 to 8, y-axis readout accuracy. Pink line: our LPL, mean of 4 seeds; hollow circles: the paper. Grey dashed: supervised layer-local (82.0 %), not the end-to-end 87.1 % in the table. Right: Table 1, ours in the middle column.

**OPTIONAL: if asked**

Supervised layer-local: ours 82.0 %, paper 81.7 % (backup B11); that is slide 7's 81.7, while 87.1 is end to end. Every ablation: backup B11. Hebb. off ends at 10.0 %, chance. Collapse diagnostics: backup B12. Training curves (LPL still rising at epoch 800): backup B14.

## 11. Our extension: default layer-local VICReg reads out below LPL

**Nour**, 1:05

**SAY**

> This is our own extension. VICReg is LPL's closest relative in machine learning. It also has three terms: invariance between two views, variance to stop collapse, and covariance to decorrelate. We swapped LPL's loss for VICReg, kept everything layer-local, and used its published default weights. On the left is readout at every block; on the right, the last block. VICReg reaches 54.5 percent, against 60.2 for LPL on the same three seeds and the same probe, a gap of 5.65 points, and LPL is ahead in every seed. This 60.2 is the three-seed mean; the 59.7 on the last slide is over four seeds. VICReg was not tuned and had no expander, so this is about this setting, not about VICReg in general.

**→ NEXT**

Now the experiment that links the model to biology.

**MATH BOX (reference)**

VICReg (Bardes et al. 2022): λ_inv · invariance (MSE between views) + λ_var · hinge on each unit's standard deviation + λ_cov · squared off-diagonal covariance; defaults (25, 25, 1). LPL's terms line up one to one: predictive, Hebbian, decorrelation.

**GRAPH: what to point at**

A: x-axis block 1 to 8, y-axis readout accuracy; pink LPL, brown VICReg. B: block 8 only, dots are seeds.

**OPTIONAL: if asked**

Per-seed numbers and the superseded first probe: backup B13. VICReg peaks at block 5 (57.1 %) and then falls. Dimensionality mismatch (slide 15): the paper's ED Fig. 9c gives LPL's last layer ≈ 14.5, below Pred. off (≈ 27); we measure 34.2 and 23.4, the opposite order, as does the authors' notebook (≈ 34 and ≈ 23). Backup B12.

## 12. Swap: selectivity falls only at the swap position, half the paper's drop

**Nour**, 1:20

**SAY**

> Third question: does LPL show the swap effect? The protocol is on the left. When the network looks at an object at one position, it is swapped for a different object, as in Li and DiCarlo's monkeys. Why should anything change? The predictive term makes responses to consecutive images similar. At the swap position, the preferred object is always followed by the other one, so the response to the preferred object is pulled down and the response to the other one is pulled up. Selectivity should fall there, and only there. And it does. In the first panel, the swap position, the pink line falls; the other position and the control objects stay flat. Every criterion holds in every seed: 0.67 on CIFAR-10, and 0.55 on STL-10, the paper's dataset. Two caveats. Our drop, 33 to 45 percent, is about half the paper's 70. And this is the authors' protocol, which we found after our own pre-set protocol failed, at 1.10. So the success is post hoc.

**→ NEXT**

Last, spiking neurons.

**MATH BOX (reference)**

Object selectivity = P − N: response to the preferred minus the non-preferred object, relative to its value before the swap exposure. Pass criteria: swap position ≤ 0.8, non-swap position and control objects ≥ 0.9.

**GRAPH: what to point at**

Bottom figure, first panel: x-axis swap exposures, y-axis selectivity relative to the start. The pink line falling is the effect; the dashed orange line is without the predictive term. The next two panels stay flat: the effect is specific to the swap position.

**OPTIONAL: if asked**

All runs and criteria: backup B15. Without the predictive term, selectivity at the swap position stays near 0.93. The protocols differ in how the added dense layer is trained (optimiser, batch, bias; backup B23). The paper's Fig. 4: backup B8.

## 13. Spiking LPL learns the slow signals; STDP reproduces two of three effects

**Nour**, 1:25

**SAY**

> Fourth question: does the rule still work with spiking neurons? We ran the paper's spiking experiments with the authors' own simulator, unchanged. The network has 100 excitatory and 25 inhibitory leaky integrate-and-fire neurons, driven by 500 Poisson inputs. Two input groups, P1 and P2, carry slowly changing signals; their controls carry the same signals shuffled in time. Each neuron tracks its own mean rate and variance online, and inhibitory plasticity takes the place of the decorrelation term. On the left, selectivity for the slow signals: clear with LPL, near zero without the predictive term. Without the Hebbian term, the network falls almost silent. Without inhibition, it fires about 6 times faster and its dimensionality collapses. All 7 criteria hold in all 4 seeds. On the right is spike-timing-dependent plasticity. Of the paper's three STDP effects, frequency dependence and metaplasticity replicate. The timing window does not: at the default initial rate estimate of 20 hertz, both spike orders weaken the synapse.

**→ NEXT**

We wanted to know why the window fails, which led to our second extension.

**MATH BOX (reference)**

Spiking LPL (Eq. 18): SuperSpike with the LPL loss, no decorrelation term; filtered spike trains, a voltage-dependent surrogate derivative, and S̄, σ² as exponential moving averages (τ_mean 600 s, τ_var 20 s). Inhibitory plasticity: inhibitory STDP of Vogels et al. 2011 on I→E synapses, target 10 Hz. STDP sign: Δt = t_post − t_pre; Δt > 0 usually potentiates.

**GRAPH: what to point at**

Left, three panels: selectivity for P1 (solid) and P2 (hatched), excitatory firing rate (log scale), dimensionality; bars are means, dots seeds. Right: our STDP window, x-axis Δt, y-axis weight change; its peak, at +12.63 ms, stays just below zero.

**OPTIONAL: if asked**

The STDP simulation is deterministic: the 3 seeds give identical curves, so it counts as one run. Criteria table: backup B16. Readout and selectivity histogram: backup B16. Frequency and initial-mean panels: backup B17.

## 14. Extension: the causal weight change flips sign between 15 and 20 Hz

**Nour**, 1:15

**SAY**

> Why does the window fail? Our reading follows from Hatem's BCM threshold. The threshold sits at the neuron's estimate of its own mean rate. If that estimate starts high, even causal pairing leaves the neuron below it, and the synapse weakens. We ran no new simulations here. We took the authors' own sweep, 56 settings, and sorted each by the sign of the weight change. The x-axis is the initial estimate of the mean rate; the y-axis, the weight change. The solid line is causal pairing, pre before post. It falls as the initial estimate rises, and crosses zero between 15 and 20 hertz. In the green region we get the textbook window: causal strengthens, anti-causal weakens. The dashed line, anti-causal pairing, stays negative over most of the range. The default, 20 hertz, sits just past the crossing. It's the same mechanism as the metaplasticity effect that did replicate. This reading is post hoc, and we haven't tested it directly.

**→ NEXT**

Let me pull everything together.

**MATH BOX (reference)**

From slide 6: Θ(t) = z̄ + (σ_z²/λ) dz/dt. A higher initial estimate of the mean rate z̄ raises Θ, so the same causal pairing can fall below Θ and depress.

**GRAPH: what to point at**

Solid line: causal band, Δt from +5 to +20 ms. Dashed: anti-causal, −40 to −20 ms. Green shading: classic Hebbian window (5–15 Hz on this slice). Dotted line: the default, 20 Hz.

**OPTIONAL: if asked**

The paper already derives the BCM-like threshold; our contribution is the map of where each regime occurs, not a new mechanism. Across most variance settings, 10, 12 and 15 Hz are classic Hebbian; 5 Hz is only at σ² = 0.1 and 0.2. At σ² = 100 the whole row is anti-Hebbian. Full map: backup B19. The falsified verdict on the window stands.

## 15. The core claims reproduce; three results diverge in part

**Nour**, 1:05

**SAY**

> To sum up. What reproduced: the single neuron picks the slow feature, the deep network matches all four rows of Table 1 within 1.5 points, and the spiking network meets all 7 criteria. What diverged in part: first, dimensionality. The paper's published figure gives LPL's last layer a lower dimensionality than the network without the predictive term; we measure the opposite, and so does the authors' own notebook. Second, the STDP window fails at the default setting, which our map explains only after the fact. Third, the swap effect appears only with the authors' protocol, post hoc, at about half the size. The smaller studies on MNIST, STL-10 and 3D Shapes are in backup. In short, the core claims hold, and we've shown where they only partly do.

**→ NEXT**

So, three things to take home.

**GRAPH: what to point at**

Three columns: reproduced, diverged, in backup.

**OPTIONAL: if asked**

Dimensionality: backup B12. Swap runs: backup B15. STL-10 and 3D Shapes used modified protocols (backups B20, B21); MNIST: backup B22.

## 16. Take-home messages

**Nour**, 0:40

**SAY**

> Three take-home messages. First, one local rule that combines prediction with Hebbian plasticity learns invariant features without labels, and the paper's core results held up when we rebuilt them from scratch. Second, the two terms split the work: prediction decides what a neuron codes, and the Hebbian term keeps it active. Third, read as a sliding threshold, the rule links slowness learning to BCM, STDP and metaplasticity. One limitation: augmentations still stand in for real time.

**→ NEXT**

Thank you, we're happy to take questions.

**OPTIONAL: if asked**

If asked what we would do next: test the threshold hypothesis directly in the spiking simulator; train on real video instead of augmentations. Evidence that temporal order matters: in our MNIST test (backup B22), LPL follows whichever factor stays constant over time, while Oja and Pred. off follow the largest variance.
