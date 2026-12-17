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
| 5 | LPL: stay predictable, keep variance, decorrelate | Hatem | 1:40 | 5:20 | 210 | 126 |
| 6 | LPL acts like BCM, and each block learns with its own loss | Hatem | 1:15 | 6:35 | 161 | 129 |
| 7 | What the paper shows: four findings | Hatem | 1:00 | 7:35 | 123 | 123 |
| 8 | How we tested it: criteria first, labels only at the end | Hatem | 0:45 | 8:20 | 91 | 121 |
| 9 | Our single neuron picks the slow feature; predictive-only goes silent | Nour | 1:25 | 9:45 | 180 | 127 |
| 10 | CIFAR-10: all four Table 1 rows land within 1.5 points of the paper | Nour | 1:30 | 11:15 | 180 | 120 |
| 11 | Our extension: default layer-local VICReg reads out below LPL | Nour | 1:05 | 12:20 | 132 | 122 |
| 12 | Swap: our planned protocol failed; the authors' protocol works, post hoc | Nour | 1:35 | 13:55 | 191 | 121 |
| 13 | Spiking network: 7 of 7 criteria; STDP: two effects of three | Nour | 1:35 | 15:30 | 184 | 116 |
| 14 | Extension: the causal weight change flips sign between 15 and 20 Hz | Nour | 1:15 | 16:45 | 154 | 123 |
| 15 | What reproduced and what diverged | Nour | 1:05 | 17:50 | 131 | 121 |
| 16 | Take-home messages | Nour | 0:40 | 18:30 | 83 | 125 |
| | **Total** | Hatem 8:20, Nour 10:10 | **18:30** | | | |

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

> LPL, latent predictive learning, puts three terms in one objective, and every term is local to a layer. The first, in blue, is predictive. It pulls the output at one moment towards the output a moment earlier, so the neuron becomes slow, or invariant. Alone, this would collapse, as we just saw. The second, in orange, is Hebbian. It rewards each neuron for keeping its output variance up. It's written as minus the log of the variance, so the push gets stronger as the variance gets smaller, and that's what stops the collapse. The third, in green, decorrelates the neurons of a layer, so they don't all learn the same feature. The paper keeps the Hebbian weight at one and the decorrelation weight at ten. Two things to notice. First, the prediction happens in the neuron's own output space: there's no decoder and no reconstruction of the image. Second, everything is available at the neuron or its layer: its current and previous output, its running mean and variance, and its neighbours' outputs. And each term answers one failure from the last slide: prediction alone collapses, Hebbian learning alone chases variance, and without decorrelation the units become redundant.

**→ NEXT**

There's a neat way to read this rule as a classic plasticity rule.

**MATH BOX (reference)**

L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr, with λ1 = 1 and λ2 = 10 (λ: "lambda").
L_pred = 1/(2MB) Σ_b Σ_i (z_i(t) − SG[z_i(t − Δt)])², SG = stop-gradient on the past.
L_Hebb = −(1/M) Σ_i log σ_i²(t), σ_i² the running output variance (σ: "sigma").
L_decorr = 1/(M² − M) Σ_{i≠k} C_ik², C the covariance of the layer's outputs.
M: neurons in the layer; B: batch size.

**GRAPH: what to point at**

Top box: the objective, one colour per term. Below: each term, what it does, its formula, and what fails without it.

**OPTIONAL: if asked**

Why log variance? Its gradient is (1/σ²)(z − z̄) times the input, so the Hebbian push grows as the variance shrinks. The SI writes 1/(2M); constant factors only rescale λ1. In the official code the predictive term is a symmetric MSE between both views (backup B23). The rule on one neuron, drawn: backup B3.

## 6. LPL acts like BCM, and each block learns with its own loss

**Hatem**, 1:15

**SAY**

> If you rearrange the single-neuron rule, LPL becomes a BCM rule. BCM says: activity above a threshold strengthens the synapse, activity below it weakens it. In LPL, the threshold sits at the neuron's average activity, shifted by how fast its output is changing. If the output is rising quickly, the threshold rises too, the synapse weakens, and the neuron slows down. So slowness and a classic Hebbian threshold are the same rule. On the right is how this scales to a deep network, a VGG-11. Each block gets its own LPL loss on its averaged output. Inside a block, we compute that local gradient with ordinary automatic differentiation. But the output is detached before the next block, so no gradient ever crosses between layers. That's much closer to what a real synapse can know. This is layer-local LPL, the version we reproduce. End-to-end LPL, at the bottom, backpropagates through everything and is only a comparison.

**→ NEXT**

So what did the paper find?

**MATH BOX (reference)**

dW_j/dt = (ηλ/σ_z²) x_j f′(a) (z − Θ), with Θ(t) = z̄ + (σ_z²/λ) dz/dt (Θ: "theta").
z̄, σ_z²: running mean and variance of the output; f′(a): the neuron's gain; η: learning rate; λ: Hebbian weight. Obtained from Eq. 1 by factoring out λ/σ_z² (backup B4).

**GRAPH: what to point at**

Left: the threshold. Right, top row: pink bars are stop-gradients, and each dashed arrow shows a loss's gradient staying inside its block. Bottom row: the long arrow is end-to-end backprop, the comparison.

**OPTIONAL: if asked**

BCM's threshold is supralinear in mean activity (for example E[z²]); LPL's is linear in z̄ and shifted by dz/dt. The direction above/below Θ assumes f′ > 0 and λ > 0. Autodiff inside a block is still local: the gradient uses only that block's input and output. LPL compared with SFA and VICReg term by term: backup B5.

## 7. What the paper shows: four findings

**Hatem**, 1:00

**SAY**

> Here are the paper's four main findings, which we then tried to reproduce. First, a single LPL neuron picks the slow feature at every noise level, with a selectivity of about 0.73, while purely Hebbian rules follow whichever input has more variance. Second, a VGG-11 trained layer by layer with LPL reaches 59.4 percent linear readout on CIFAR-10. That's far above the 35.9 percent from raw pixels, though below supervised layer-local training, at 81.7. Third, exposed to the swap protocol, the network loses selectivity at the swapped position only, down to about 0.3 of its starting value, like IT. Fourth, the same rule works with spiking neurons, and an STDP-like timing window emerges.

**→ NEXT**

Before our results, a word on how we tested them.

**GRAPH: what to point at**

Four cards, one per finding; the blue number is the headline value the paper reports.

**OPTIONAL: if asked**

The paper's own figures are in backup B6–B8. 81.7 % is supervised layer-local training; supervised end to end is 87.1 % (slide 10). The swap network is the STL-10 network plus one dense layer trained with LPL during the swap.

## 8. How we tested it: criteria first, labels only at the end

**Hatem**, 0:45

**SAY**

> We reproduced these four findings from scratch. Our pipeline is the paper's: two augmented views of one image stand in for two moments in time, LPL trains the network without labels, and then the network is frozen. Only a linear probe sees labels, and only to measure what the features contain. Before every experiment we wrote down pass or fail criteria. We ran three or four seeds wherever runs are random, made choices on validation data, and scored the test set once.

**→ NEXT**

Nour will now take you through what we found.

**GRAPH: what to point at**

Left to right: two views, LPL training without labels, frozen features, the linear probe (the only step with labels), readout accuracy.

**OPTIONAL: if asked**

Where the paper's text and code differ we followed the code (backup B23). Setup, seeds and compute: backup B24. Nothing was tuned; STL-10 and 3D Shapes used modified protocols and are reported as exploratory.

## 9. Our single neuron picks the slow feature; predictive-only goes silent

**Nour**, 1:25

**SAY**

> Thanks, Hatem. First question: does our single neuron pick the slow feature? This is the simplest test, the paper's Figure 2. The input has two dimensions. x is the slow feature: it sits at plus or minus one and rarely switches. y is fast noise, redrawn at every step, and we sweep its size, sigma y, over 4 orders of magnitude. On the x-axis is that noise level; on the y-axis, selectivity for the slow feature. LPL, in pink, stays between 0.70 and 0.74 at every noise level, matching the paper's 0.73, the hollow markers. The Hebbian-only rule and Oja drop to zero near sigma y of one, exactly where the noise variance overtakes the signal. And with the predictive term alone, the neuron goes silent: its activity falls to about ten to the minus 8. One lesson for us: selectivity is scale-free, so the silent neuron still scores well. You have to look at activity to see the collapse. So the Hebbian term keeps the neuron alive, and the predictive term decides what it codes.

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

> Second question: does LPL train a deep network layer by layer as well as the paper says? We trained a VGG-11 on CIFAR-10, 4 seeds per condition, and scored each condition once on the test set. On the left, the x-axis is the layer and the y-axis is linear readout accuracy. Our LPL curve, in pink, rises with depth, and the paper's points, the hollow circles, sit on it. Early layers stay close to pixels, and the later layers pull clearly ahead. On the right is the paper's Table 1 next to ours. Layer-local LPL reaches 59.7 percent; the paper reports 59.4, a gap inside the seed noise. End to end, LPL reaches 69.9 against 70.4. Layer-local contrastive learning reaches 66.0 against 67.4. And supervised end-to-end training, the ceiling, gives 87.1 against 87.1. So all four rows land within 1.5 points, in the same order. The representation itself is learned without labels; labels only enter through the probe. And as in the paper, without the Hebbian term readout drops to chance.

**→ NEXT**

Is LPL special, or would any similar objective do?

**GRAPH: what to point at**

Left: x-axis layer 1 to 8, y-axis readout accuracy. Pink line: our LPL, mean of 4 seeds; hollow circles: the paper. Right: Table 1, ours in the middle column.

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

Per-seed numbers and the superseded first probe: backup B13. VICReg peaks at block 5 (57.1 %) and then falls. Dimensionality mismatch, in the footer: the paper's ED Fig. 9c gives LPL's last layer ≈ 14.5, below Pred. off (≈ 27); we measure 34.2 and 23.4, the opposite order, as does the authors' notebook (≈ 34 and ≈ 23). Backup B12.

## 12. Swap: our planned protocol failed; the authors' protocol works, post hoc

**Nour**, 1:35

**SAY**

> Third question: does LPL show the swap effect? Here's the protocol, on the left. During training, an object seen at one position is swapped for a different object, as in Li and DiCarlo's monkeys. If LPL links things that follow each other in time, it should start treating the two objects as one at that position, so selectivity there should drop, and only there. We fixed this protocol and its pass criteria in advance, reading the training of the added layer from the paper's Methods. That run failed: selectivity at the swap position ended at 1.10 of its starting value, where the paper shows about 0.3. That verdict stands. Afterwards, we found the authors' notebook, which trains the added layer differently. With their protocol, every criterion holds in every seed: 0.67 on CIFAR-10, and 0.55 on STL-10, the paper's dataset, shown below. In the first panel, the swap position, the pink line falls; the next two panels, the other position and the control objects, stay flat. Two caveats: this success is post hoc, and our drop is about half the paper's, 33 to 45 percent against about 70.

**→ NEXT**

Last, spiking neurons.

**MATH BOX (reference)**

Object selectivity = P − N: response to the preferred minus the non-preferred object, relative to its value before the swap exposure. Pass criteria: swap position ≤ 0.8, non-swap position and control objects ≥ 0.9.

**GRAPH: what to point at**

Bottom figure, first panel: x-axis swap exposures, y-axis selectivity relative to the start. The pink line falling is the effect; the dashed orange line is without the predictive term. The next two panels stay flat: the effect is specific to the swap position.

**OPTIONAL: if asked**

All runs and criteria: backup B15. Without the predictive term, selectivity at the swap position stays near 0.93. The protocols differ in how the added dense layer is trained (optimiser, batch, bias; backup B23). The paper's Fig. 4: backup B8.

## 13. Spiking network: 7 of 7 criteria; STDP: two effects of three

**Nour**, 1:35

**SAY**

> Fourth question: does the rule still work with spiking neurons? We ran both of the paper's spiking experiments with the authors' own simulator, unchanged. On top is the network of Figure 5: 20 runs, five conditions times 4 seeds. The panels show selectivity, firing rate, dimensionality, readout and a histogram of selectivity. All 7 criteria we fixed in advance hold in every seed. With LPL, neurons become selective to the slow input signals. Without the Hebbian term, the network falls silent. Without inhibition, it fires about 6 times faster and loses dimensionality. Below is spike-timing-dependent plasticity. Usually, an input spike just before the output spike strengthens the synapse, and the reverse order weakens it. Of the paper's three STDP effects, frequency dependence and metaplasticity replicate. The timing window does not. At the default initial rate estimate of 20 hertz, both orders weaken the synapse. You can see it in the window on the bottom left: its peak, at about 13 milliseconds, stays just below zero. So that criterion is falsified.

**→ NEXT**

We wanted to know why the window fails, which led to our second extension.

**MATH BOX (reference)**

Pre before post (Δt > 0): usually potentiation (LTP). Post before pre (Δt < 0): usually depression (LTD). Δt = t_post − t_pre; y-axis Δw / w_init.

**GRAPH: what to point at**

Top, five panels: selectivity, firing rate, dimensionality, linear readout, selectivity histogram; bars are means, dots seeds. Bottom left: our STDP window, x-axis Δt, y-axis weight change; its peak, at +12.63 ms, stays just below zero.

**OPTIONAL: if asked**

The STDP simulation is deterministic: the 3 seeds give identical curves, so it counts as one run. Criteria table: backup B16. Frequency and initial-mean panels: backup B17.

## 14. Extension: the causal weight change flips sign between 15 and 20 Hz

**Nour**, 1:15

**SAY**

> We ran no new simulations here. We took the authors' own sweep, 56 settings, and sorted each by the sign of the weight change after causal and anti-causal pairing. This is the simplest slice. The x-axis is the neuron's initial estimate of its own mean firing rate; the y-axis is the weight change. The solid line is causal pairing, pre before post. Its weight change falls as the initial rate estimate rises, and crosses zero between 15 and 20 hertz. In the green region we get the textbook window: causal strengthens, anti-causal weakens. The dashed line, anti-causal pairing, stays negative over most of the range. The default, 20 hertz, sits just past the crossing. Our hypothesis is that a higher initial rate estimate raises the BCM-like threshold, so causal activity falls below it, and potentiation turns into depression. This is plausible but unverified, and the analysis is post hoc.

**→ NEXT**

Let me pull everything together.

**MATH BOX (reference)**

From slide 6: Θ(t) = z̄ + (σ_z²/λ) dz/dt. A higher initial estimate of the mean rate z̄ raises Θ, so the same causal pairing can fall below Θ and depress.

**GRAPH: what to point at**

Solid line: causal band, Δt from +5 to +20 ms. Dashed: anti-causal, −40 to −20 ms. Green shading: classic Hebbian window (5–15 Hz on this slice). Dotted line: the default, 20 Hz.

**OPTIONAL: if asked**

The paper already derives the BCM-like threshold; our contribution is the map of where each regime occurs, not a new mechanism. Across most variance settings, 10, 12 and 15 Hz are classic Hebbian; 5 Hz is only at σ² = 0.1 and 0.2. At σ² = 100 the whole row is anti-Hebbian. Full map: backup B19. The falsified verdict on the window stands.

## 15. What reproduced and what diverged

**Nour**, 1:05

**SAY**

> To sum up. What reproduced: the single neuron picks the slow feature, the deep network matches all four rows of Table 1 within 1.5 points, and the spiking network meets all 7 criteria. What diverged: first, dimensionality. The paper's published figure gives LPL's last layer a lower dimensionality than the network without the predictive term; we measure the opposite, and so does the authors' own notebook. Second, the STDP window fails at the default setting, which our map explains only after the fact. Third, the swap effect appears only with the authors' protocol, post hoc, at about half the size. The smaller studies on MNIST, STL-10 and 3D Shapes are in backup. In short, the core claims hold, and we flag the details that don't.

**→ NEXT**

So, three things to take home.

**GRAPH: what to point at**

Three columns: reproduced, diverged, in backup.

**OPTIONAL: if asked**

Dimensionality: backup B12. Swap runs: backup B15. STL-10 and 3D Shapes used modified protocols (backups B20, B21); MNIST: backup B22.

## 16. Take-home messages

**Nour**, 0:40

**SAY**

> Three take-home messages. First, one local rule that combines prediction with Hebbian plasticity learns invariant features without labels, and most of the paper's core results hold up when rebuilt from scratch. Second, the Hebbian term is what prevents collapse, in the single neuron, in the deep network and in the spiking network. Third, where results diverged, we reported it, and our STDP map suggests one testable explanation. One limitation: augmentations still stand in for real time.

**→ NEXT**

Thank you, we're happy to take questions.

**OPTIONAL: if asked**

If asked what we would do next: test the threshold hypothesis directly in the spiking simulator; train on real video instead of augmentations.
