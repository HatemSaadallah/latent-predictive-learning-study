// Slides 1-8, presented by Hatem: background, the LPL rule, the paper's findings and how we
// tested them. Each slide carries a script object (deck_script.js): SAY and NEXT are spoken,
// MATH, GRAPH and OPTIONAL are reference notes. Paper values come from build_deck's PAPER.
"use strict";
const path = require("path");
const D = require("./build_deck");
const { bref } = require("./deck_backup");

const { PAPER_MORE } = require("./deck_data");
const { pres, content, hero, takeaway, statements, mathBox, addFitted, PAPER } = D;
const A = (...p) => path.join(D.ASSETS, ...p);
const EQ = (stem) => A("schematics", `${stem}.png`);

function titleSlide() {
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: D.inSection(D.SEC_A) });
  s.addText("Hebbian + predictive plasticity", {
    x: 0.8, y: 1.7, w: 11.5, h: 1.0, fontFace: D.HEAD, fontSize: 44, bold: true, color: D.INK,
    margin: 0, isTextBox: true,
  });
  s.addText("Can a local, unsupervised plasticity rule learn invariant object representations?", {
    x: 0.8, y: 2.75, w: 11.5, h: 1.0, fontFace: D.HEAD, fontSize: 26, color: D.LPL, margin: 0,
    isTextBox: true,
  });
  s.addText([
    { text: "Halvagal & Zenke (2023), Nature Neuroscience: our reproduction", options: { breakLine: true } },
    { text: "Hatem Saadallah & Nour Jennane · Computational Neuroscience (20882)" },
  ], { x: 0.8, y: 4.9, w: 11.5, h: 0.9, fontFace: D.BODY, fontSize: 18, color: D.MUTED,
    margin: 0, paraSpaceAfter: 6, isTextBox: true });
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 4.5, w: 4.0, h: 0, line: { color: D.RULE, width: 1 } });
  D.addNotes(s, D.SEC_A, {
    speaker: "H", time: "0:30",
    say: "Hi everyone. I'm Hatem, and together with Nour we're presenting Halvagal and Zenke, " +
      "2023. Their question is simple: can a local plasticity rule, with no labels, learn the " +
      "kind of object representations we see in the visual cortex? I'll cover the background, " +
      "the rule and the paper's results. Then Nour will present our own reproduction, built " +
      "from scratch, and one extension.",
    next: "Let's start with the brain.",
    optional: "Course brief: background, the paper's main results, an implementation of the " +
      "model and our own simulations. Paper: Nat. Neurosci. 26, 1906–1915 (2023).",
  }, "Title");
}

function ventralStream() {
  const s = content(D.SEC_A, "Along the ventral stream, objects become linearly separable", {
    speaker: "H", time: "1:00",
    say: "Along the ventral stream, from V1 to V4 to IT, neurons respond to larger parts of the " +
      "image. They become more selective for objects, and at the same time more tolerant to " +
      "changes in position, size and pose. Rust and DiCarlo showed that selectivity and " +
      "tolerance rise together. DiCarlo and Cox call this untangling: object manifolds that are " +
      "tangled in pixel space become linearly separable in IT. And Hung and colleagues could " +
      "read object identity out of IT with a simple linear classifier. That's why a linear " +
      "readout is our benchmark for the rest of the talk. Deep networks trained with labels " +
      "predict IT responses well, but the brain has no labels and no backprop.",
    next: "So which local rule could build a representation like this?",
    graph: "Left: the hierarchy V1 → V2 → V4 → IT. Right: two object manifolds. In pixel space " +
      "no straight line separates them; after untangling, one does.",
    optional: "Why a linear readout? It measures what one downstream layer of weights could " +
      "decode, so it credits the representation, not the readout. Hung et al. 2005 decoded IT " +
      "this way; Yamins et al. 2014 compared supervised deep nets with IT.",
  });
  hero(s, A("schematics", "ventral_stream.png"), "ventral stream schematic");
  takeaway(s, "Our benchmark: can a linear readout decode object identity?");
}

function slowness() {
  const s = content(D.SEC_A, "Identity changes slowly, pixels change fast: a free teaching signal", {
    speaker: "H", time: "1:00",
    say: "So where could invariance come from without labels? Here's the key observation. " +
      "Within a second of natural vision, the pixels on your retina change completely, but the " +
      "object you're looking at usually stays the same. Identity changes slowly; pixels change " +
      "fast. Földiák's trace rule and slow feature analysis turn this into a learning goal: find " +
      "the features that change slowly over time. The world provides this teaching signal for " +
      "free. And the brain seems to use it. Li and DiCarlo swapped one object for another during " +
      "eye movements to one position. Within about an hour, with no reward, IT neurons lost " +
      "selectivity at that position only. Nour will come back to this swap experiment.",
    next: "So why not simply use Hebbian learning, or ask nearby moments to agree?",
    math: "Slow feature analysis (Wiskott & Sejnowski 2002): minimise ⟨(dz/dt)²⟩ subject to " +
      "⟨z⟩ = 0, ⟨z²⟩ = 1, and different outputs decorrelated. Slowness, unit variance and " +
      "decorrelation are the same three ingredients LPL uses.",
    graph: "Top row: frames over time, the object stays the same while the pixels change. " +
      "Bottom: object identity is a slow line; pixel values jump.",
    optional: "Li & DiCarlo 2008 (Science 321, 1502): during saccades to one retinal position " +
      "the object was swapped; IT selectivity (preferred minus non-preferred response) fell at " +
      "that position only, within about an hour. The schematic is on slide 12.",
  });
  hero(s, A("schematics", "slowness.png"), "slowness schematic");
  takeaway(s, "Learn features that change slowly, and invariance comes without labels.");
}

function whyFail() {
  const s = content(D.SEC_A, "Hebbian learning chases variance; \"make two views agree\" collapses", {
    speaker: "H", time: "1:10",
    say: "Both of these ideas fail on their own. On the left is Hebbian learning. Plain Hebb, " +
      "pre times post, is unstable, and Oja's normalised version converges to the direction " +
      "with the largest variance in the input. But the largest variance is often noise, " +
      "lighting or background, not the identity of the object. On the right is the opposite " +
      "idea, from machine learning: show two views of the same image and ask the network to " +
      "give the same output. That's slowness again, with augmentations playing the role of " +
      "time. But this goal has a trivial solution: output a constant. Every image maps to the " +
      "same point, and the two views agree perfectly. That's collapse. Methods like SimCLR and " +
      "VICReg avoid it with extra terms, but they train the whole network with backprop.",
    next: "The paper asks whether one local rule can avoid both failures. That rule is LPL.",
    math: "Oja: Δw = η z (x − z w), converges to the first principal component of x. " +
      "Two-view objective: minimise ‖z − z′‖², minimised by any constant z.",
    graph: "Left: grey dots are inputs; the orange arrow is where Oja's weight vector ends up, " +
      "the first principal component. Right: embeddings of many images, a spread cloud when " +
      "healthy, a single point when collapsed.",
    optional: "Dimensional collapse: units stay active but all code one or two directions " +
      `(backup ${bref("ssl")}). BCM's sliding threshold also stabilises Hebb (backup ` +
      `${bref("hebbian")}); it comes back on slide 6. SimCLR uses negative pairs; VICReg uses ` +
      "variance and covariance terms.",
  });
  hero(s, A("schematics", "why_fail.png"), "Oja and collapse schematic");
  takeaway(s, "Each idea alone fails. Can one local rule keep the good part of both?");
}

const TERMS = [
  ["Predictive", D.PRED, "keep outputs at nearby moments similar", "eq_term_pred",
    "Without it: features are not invariant"],
  ["Hebbian", D.HEBB, "keep each neuron's output variance up", "eq_term_hebb",
    "Without it: the output collapses to a constant"],
  ["Decorrelation", D.DECORR, "neurons in a layer code different things", "eq_term_decorr",
    "Without it: all units code the same direction"],
];

function termColumn(slide, index, [name, colour, role, stem, without]) {
  const x = 0.6 + index * 4.1;
  slide.addText([
    { text: name, options: { color: colour, bold: true, fontSize: 22, breakLine: true } },
    { text: role, options: { color: D.INK, fontSize: 16 } },
  ], { x, y: 3.5, w: 3.9, h: 0.9, fontFace: D.BODY, margin: 0, valign: "top", isTextBox: true });
  addFitted(slide, EQ(stem), { x, y: 4.45, w: 3.9, h: 0.95 }, `${name} term`);
  slide.addText(without, { x, y: 5.55, w: 3.9, h: 0.6, fontFace: D.BODY, fontSize: 15,
    color: D.MUTED, margin: 0, valign: "top", isTextBox: true });
}

function lplRule() {
  const s = content(D.SEC_B, "LPL: stay predictable, keep variance, decorrelate", {
    speaker: "H", time: "1:40",
    say: "LPL, latent predictive learning, puts three terms in one objective, and every term is " +
      "local to a layer. The first, in blue, is predictive. It pulls the output at one moment " +
      "towards the output a moment earlier, so the neuron becomes slow, or invariant. Alone, " +
      "this would collapse, as we just saw. The second, in orange, is Hebbian. It rewards each " +
      "neuron for keeping its output variance up. It's written as minus the log of the " +
      "variance, so the push gets stronger as the variance gets smaller, and that's what stops " +
      "the collapse. The third, in green, decorrelates the neurons of a layer, so they don't " +
      "all learn the same feature. The paper keeps the Hebbian weight at one and the " +
      "decorrelation weight at ten. Two things to notice. First, the prediction happens in the " +
      "neuron's own output space: there's no decoder and no reconstruction of the image. " +
      "Second, everything is available at the neuron or its layer: its current and previous " +
      "output, its running mean and variance, and its neighbours' outputs. And each term " +
      "answers one failure from the last slide: prediction alone collapses, Hebbian learning " +
      "alone chases variance, and without decorrelation the units become redundant.",
    next: "There's a neat way to read this rule as a classic plasticity rule.",
    math: "L_LPL = L_pred + λ1 L_Hebb + λ2 L_decorr, with λ1 = 1 and λ2 = 10 (λ: \"lambda\").\n" +
      "L_pred = 1/(2MB) Σ_b Σ_i (z_i(t) − SG[z_i(t − Δt)])², SG = stop-gradient on the past.\n" +
      "L_Hebb = −(1/M) Σ_i log σ_i²(t), σ_i² the running output variance (σ: \"sigma\").\n" +
      "L_decorr = 1/(M² − M) Σ_{i≠k} C_ik², C the covariance of the layer's outputs.\n" +
      "M: neurons in the layer; B: batch size.",
    graph: "Top box: the objective, one colour per term. Below: each term, what it does, its " +
      "formula, and what fails without it.",
    optional: "Why log variance? Its gradient is (1/σ²)(z − z̄) times the input, so the Hebbian " +
      "push grows as the variance shrinks. The SI writes 1/(2M); constant factors only rescale " +
      "λ1. In the official code the predictive term is a symmetric MSE between both views " +
      `(backup ${bref("differences")}). The rule on one neuron, drawn: backup ${bref("lplRule")}.`,
  });
  mathBox(s, { x: 0.6, y: 1.3, w: 12.1, h: 2.0 }, {
    equation: EQ("eq_lpl_objective"), eqHeight: 0.72, accent: D.LPL, name: "LPL objective",
    symbols: "λ₁ = 1, λ₂ = 10 · each term uses only a layer's own outputs z, now and a moment ago",
    meaning: "Three local pressures on every layer: be slow, stay active, stay diverse. No labels.",
  });
  TERMS.forEach((term, i) => termColumn(s, i, term));
  takeaway(s, "Every quantity is local: the neuron's output, its recent past, its neighbours.");
}

function bcmAndLayers() {
  const s = content(D.SEC_B, "LPL acts like BCM, and each block learns with its own loss", {
    speaker: "H", time: "1:15",
    say: "If you rearrange the single-neuron rule, LPL becomes a BCM rule. BCM says: activity " +
      "above a threshold strengthens the synapse, activity below it weakens it. In LPL, the " +
      "threshold sits at the neuron's average activity, shifted by how fast its output is " +
      "changing. If the output is rising quickly, the threshold rises too, the synapse " +
      "weakens, and the neuron slows down. So slowness and a classic Hebbian threshold are the " +
      "same rule. On the right is how this scales to a deep network, a VGG-11. Each block gets " +
      "its own LPL loss on its averaged output. Inside a block, we compute that local gradient " +
      "with ordinary automatic differentiation. But the output is detached before the next " +
      "block, so no gradient ever crosses between layers. That's much closer to what a real " +
      "synapse can know. This is layer-local LPL, the version " +
      "we reproduce. End-to-end LPL, at the bottom, backpropagates through everything and is " +
      "only a comparison.",
    next: "So what did the paper find?",
    math: "dW_j/dt = (ηλ/σ_z²) x_j f′(a) (z − Θ), with Θ(t) = z̄ + (σ_z²/λ) dz/dt " +
      "(Θ: \"theta\").\nz̄, σ_z²: running mean and variance of the output; f′(a): the neuron's " +
      "gain; η: learning rate; λ: Hebbian weight. Obtained from Eq. 1 by factoring out λ/σ_z² " +
      `(backup ${bref("derivation")}).`,
    graph: "Left: the threshold. Right, top row: pink bars are stop-gradients, and each dashed " +
      "arrow shows a loss's gradient staying inside its block. Bottom row: the long arrow is " +
      "end-to-end backprop, the comparison.",
    optional: "BCM's threshold is supralinear in mean activity (for example E[z²]); LPL's is " +
      "linear in z̄ and shifted by dz/dt. The direction above/below Θ assumes f′ > 0 and λ > 0. " +
      "Autodiff inside a block is still local: the gradient uses only that block's input and " +
      "output. LPL compared with SFA and VICReg term by term: backup " + `${bref("mapping")}.`,
  });
  mathBox(s, { x: 0.4, y: 1.3, w: 4.3, h: 4.1 }, {
    equation: EQ("eq_bcm_threshold"), eqHeight: 1.6, accent: D.HEBB, name: "BCM threshold",
    symbols: "z̄, σ²: running mean and variance of the output · λ: Hebbian weight · η: learning rate",
    meaning: "Above Θ the synapse strengthens, below it weakens. Θ rises while the output " +
      "rises, which slows the neuron down.",
  });
  statements(s, [`Full derivation: ${bref("derivation")}`], { x: 0.5, y: 5.6, w: 4.1, h: 0.4 }, 15);
  hero(s, A("schematics", "layer_local.png"), "layer-local schematic", { x: 4.85, y: 1.3, w: 8.1, h: 4.55 });
  statements(s, ["Inside a block, ordinary autodiff gives the local gradient; nothing crosses a stop-grad."],
    { x: 4.95, y: 5.95, w: 7.9, h: 0.5 }, 15);
  takeaway(s, "One rule, read two ways: a BCM-like threshold, and one local loss per block.");
}

// Each card: one finding of the paper, its headline number, the context, and the source figure.
function findingCard(slide, index, { heading, value, context, source }) {
  const x = 0.6 + (index % 2) * 6.15;
  const y = 1.35 + Math.floor(index / 2) * 2.62;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w: 5.95, h: 2.45, fill: { color: D.TABLE_HEAD_FILL }, line: { color: D.RULE, width: 1 },
    rectRadius: 0.08, objectName: `finding ${index + 1}`,
  });
  slide.addText([
    { text: heading, options: { color: D.INK, bold: true, fontSize: 19, breakLine: true, paraSpaceAfter: 4 } },
    { text: value, options: { color: D.PRED, bold: true, fontSize: 32, breakLine: true, paraSpaceAfter: 4 } },
    { text: context, options: { color: D.TABLE_TEXT, fontSize: 15, breakLine: true } },
    { text: source, options: { color: D.MUTED, fontSize: 12 } },
  ], { x: x + 0.25, y: y + 0.15, w: 5.45, h: 2.15, fontFace: D.BODY, margin: 0, valign: "top",
    isTextBox: true });
}

function paperFindings() {
  const s = content(D.SEC_B, "What the paper shows: four findings", {
    speaker: "H", time: "1:00",
    say: "Here are the paper's four main findings, which we then tried to reproduce. First, a " +
      "single LPL neuron picks the slow feature at every noise level, with a selectivity of " +
      `about ${PAPER.chi}, while purely Hebbian rules follow whichever input has more variance. ` +
      "Second, a VGG-11 trained layer by layer with LPL reaches " +
      `${PAPER.lpl} percent linear readout on CIFAR-10. That's far above the ${PAPER.pix} ` +
      `percent from raw pixels, though below supervised layer-local training, at ${PAPER.sup}. ` +
      "Third, exposed to the swap protocol, the network loses selectivity at the swapped " +
      `position only, down to about ${PAPER.swapEnd} of its starting value, like IT. Fourth, ` +
      "the same rule works with spiking neurons, and an STDP-like timing window emerges.",
    next: "Before our results, a word on how we tested them.",
    graph: "Four cards, one per finding; the blue number is the headline value the paper reports.",
    optional: `The paper's own figures are in backup ${bref("paperFig2")}–${bref("paperSwap")}. ` +
      `${PAPER.sup} % is supervised layer-local training; supervised end to end is ${PAPER_MORE.supE2e} % ` +
      `(slide 10). The swap network is the STL-10 network plus one dense layer trained with ` +
      "LPL during the swap.",
  });
  [
    { heading: "A single neuron picks the slow feature", value: `χ ≈ ${PAPER.chi}`,
      context: "at every noise level; Hebbian-only rules follow the variance", source: "Fig. 2" },
    { heading: "A layer-local deep net learns useful features", value: `${PAPER.lpl} %`,
      context: `CIFAR-10 linear readout; pixels ${PAPER.pix} %, supervised layer-local ${PAPER.sup} %`,
      source: "Table 1, ED Fig. 9" },
    { heading: "The model shows the IT swap effect", value: `≈ ${PAPER.swapEnd}`,
      context: "selectivity left at the swap position; other positions unchanged", source: "Fig. 4" },
    { heading: "It also works with spiking neurons", value: "STDP window",
      context: "a spiking LPL network learns slow features; an STDP-like window emerges",
      source: "Figs. 5–6" },
  ].forEach((card, i) => findingCard(s, i, card));
  takeaway(s, "Next: we rebuilt each of these four findings ourselves.");
}

function methods() {
  const s = content(D.SEC_B, "How we tested it: criteria first, labels only at the end", {
    speaker: "H", time: "0:45",
    say: "We reproduced these four findings from scratch. Our pipeline is the paper's: two " +
      "augmented views of one image stand in for two moments in time, LPL trains the network " +
      "without labels, and then the network is frozen. Only a linear probe sees labels, and " +
      "only to measure what the features contain. Before every experiment we wrote down pass " +
      "or fail criteria. We ran three or four seeds wherever runs are random, made choices on " +
      "validation data, and scored the test set once.",
    next: "Nour will now take you through what we found.",
    graph: "Left to right: two views, LPL training without labels, frozen features, the linear " +
      "probe (the only step with labels), readout accuracy.",
    optional: `Where the paper's text and code differ we followed the code (backup ${bref("differences")}). ` +
      `Setup, seeds and compute: backup ${bref("compute")}. Nothing was tuned; STL-10 and 3D Shapes ` +
      "used modified protocols and are reported as exploratory.",
  });
  hero(s, A("schematics", "methods_pipeline.png"), "methods pipeline", { x: 0.4, y: 1.35, w: 12.53, h: 2.7 });
  statements(s, ["Pass or fail criteria written down before every run",
    "3–4 seeds wherever runs are random"], { x: 0.8, y: 4.35, w: 5.8, h: 2.0 }, 20);
  statements(s, ["Choices on validation data; the test set scored once",
    `Where text and code differ, we followed the code (${bref("differences")})`],
  { x: 6.9, y: 4.35, w: 5.8, h: 2.0 }, 20);
  takeaway(s, "Augmentations stand in for time: two views of one image are \"now\" and \"a moment ago\".");
}

module.exports = {
  addSlides() {
    for (const make of [titleSlide, ventralStream, slowness, whyFail, lplRule, bcmAndLayers,
      paperFindings, methods]) {
      make();
    }
  },
};
