// Sections A (background) and B (the paper), in outline.md order, each with its speaker notes.
// Layout: an assertion title, one hero figure, one takeaway line; nothing boxed.
// Notes are written for about 128 spoken words per minute; build_deck.js checks the pace.
"use strict";
const path = require("path");
const D = require("./build_deck");

const { pres, content, hero, takeaway, credit, PAPER, TOYN } = D;
const A = (...p) => path.join(D.ASSETS, ...p);
const sigmaOrders = Math.round(Math.log10(TOYN.sigmaMax / TOYN.sigmaMin));

function titleSlide() {
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: D.inSection(D.SEC_A) });
  s.addText("Hebbian + predictive plasticity", {
    x: 0.8, y: 1.9, w: 11.5, h: 1.0, fontFace: D.HEAD, fontSize: 44, bold: true, color: D.INK,
    margin: 0, isTextBox: true,
  });
  s.addText("A local rule learns invariant object features. Does it reproduce?", {
    x: 0.8, y: 2.9, w: 11.5, h: 0.7, fontFace: D.HEAD, fontSize: 26, color: D.LPL, margin: 0,
    isTextBox: true,
  });
  s.addText([
    { text: "Halvagal & Zenke (2023), Nature Neuroscience", options: { breakLine: true } },
    { text: "Hatem Saadallah & Nour Jennane · Computational Neuroscience (20882)" },
  ], { x: 0.8, y: 4.9, w: 11.5, h: 0.9, fontFace: D.BODY, fontSize: 18, color: D.MUTED,
    margin: 0, paraSpaceAfter: 6, isTextBox: true });
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 4.5, w: 4.0, h: 0, line: { color: D.RULE, width: 1 } });
  D.addNotes(s, D.SEC_A,
    "[0:20] Today's paper asks a simple question: can a local, unsupervised plasticity rule " +
    "learn the invariant object representations we see in the ventral stream? We'll cover the " +
    "background, the rule, the paper's main results, and then our own reproduction, trained " +
    "from scratch.");
}

function ventralStream() {
  const s = content(D.SEC_A, "Along the ventral stream, objects become linearly separable",
    "[1:00] Let's start with the brain. Along the ventral stream, from V1 to V4 to IT, neurons " +
    "get larger receptive fields. They also become more selective for objects and, at the same " +
    "time, more tolerant to changes in position, size and pose. Rust and DiCarlo showed that " +
    "selectivity and tolerance rise together. DiCarlo and Cox call the result untangling: " +
    "object manifolds that are tangled in pixel space become linearly separable. And Hung and " +
    "colleagues could read object identity out of IT with a simple linear classifier. That's " +
    "why linear readout is the benchmark for the rest of this talk. Deep nets trained with " +
    "labels predict IT responses well, but the brain has no labels and no backprop. So the " +
    "question is: which local rule could build a representation like this?");
  hero(s, A("schematics", "ventral_stream.png"), "ventral stream schematic");
  takeaway(s, "Our benchmark: can a linear readout decode object identity?");
}

function slowness() {
  const s = content(D.SEC_A, "Identity changes slowly, pixels change fast: a free teaching signal",
    "[0:40] So where could invariance come from without labels? Here's the key observation. " +
    "Within a second of natural vision, the pixels on your retina change completely, but the " +
    "object you're looking at usually doesn't. Identity changes slowly; pixels change fast. " +
    "Földiák's trace rule and Wiskott and Sejnowski's slow feature analysis turn this into a " +
    "learning objective: find the features that change slowly over time. The world itself " +
    "provides the teaching signal, for free, with no labels needed. That's the idea the paper " +
    "builds on.");
  hero(s, A("schematics", "slowness.png"), "slowness schematic");
  takeaway(s, "Learn features that change slowly, and invariance comes without labels.");
}

function swapProtocol() {
  const s = content(D.SEC_A, "An hour of swapped views reduces IT selectivity at that position",
    "[0:35] And the brain does use this signal. Li and DiCarlo swapped one object for another " +
    "during saccades to one retinal position, so the object the monkey saw in the periphery " +
    "turned into a different one when it looked at it. Within about an hour, with no reward, " +
    "IT neurons lost selectivity at the swap position only. Other positions were unaffected. " +
    "Keep this experiment in mind, because the paper reproduces it with its model, and so did we.");
  hero(s, A("schematics", "swap_protocol.png"), "swap protocol schematic");
  takeaway(s, "Temporal contiguity shapes IT invariance, with no reward (Li & DiCarlo 2008).");
}

function hebbian() {
  const s = content(D.SEC_A, "Hebbian learning finds high-variance directions, not useful ones",
    "[1:10] Now the plasticity side. Plain Hebbian learning, where the weight change is " +
    "proportional to pre times post, is unstable: weights just grow, and the neuron ends up " +
    "saturated. Oja's normalised version fixes that, and it converges to the first principal " +
    "component, the direction of largest variance in the input. But that's a problem for us. " +
    "The direction with the most variance is often noise, or lighting, or background. It isn't " +
    "necessarily the identity of the object you care about. So Hebbian learning on its own finds " +
    "high-variance directions, not useful ones. BCM adds a sliding threshold. Activity above the " +
    "threshold gives potentiation, activity below it gives depression, and the threshold itself " +
    "moves with recent activity. That keeps the neuron in a useful operating range, so it " +
    "neither goes silent nor runs away. Please remember this threshold. In a moment we'll see " +
    "that LPL is a BCM-like rule, whose threshold is shifted by how fast the neuron's output is " +
    "changing.");
  hero(s, A("schematics", "hebbian_bcm.png"), "Oja and BCM schematic");
  takeaway(s, "Oja converges to the largest variance. BCM's sliding threshold keeps activity in range.");
}

function sslCollapse() {
  const s = content(D.SEC_A, "\"Make two views agree\" has a trivial solution: collapse",
    "[1:10] Machine learning arrived at the same idea from a different direction. In " +
    "self-supervised learning, two augmented views of the same image should map to the same " +
    "representation. That's slowness again, with augmentations playing the role of time. But " +
    "this objective has a trivial solution: output a constant. Every image then maps to the same " +
    "point, and the two views agree perfectly. That's complete collapse. There's a subtler " +
    "failure too, called dimensional collapse, where all the units end up coding the same one or " +
    "two directions, and most of the representation is wasted. SimCLR avoids collapse with " +
    "negative samples, pushing different images apart. VICReg instead adds a variance term and a " +
    "covariance term to the loss. So the open question the paper asks is this: can we do the " +
    "same thing with a local plasticity rule, one layer at a time, and without backprop?");
  hero(s, A("schematics", "ssl_collapse.png"), "SSL collapse schematic");
  takeaway(s, "Open question: can a local rule avoid collapse, layer by layer, without backprop?");
}

function lplRule() {
  const s = content(D.SEC_B, "One local rule: stay predictable, keep variance, decorrelate",
    "[1:40] Here's the rule. In its single-neuron form, the weight change is the presynaptic " +
    "input, times the postsynaptic gain, times two things. In blue, minus dz by dt. That's a " +
    "predictive term: it pulls the current output towards the previous one, so the neuron " +
    "becomes slow. In orange, a Hebbian term: z minus its running mean, divided by the output " +
    "variance. Dividing by the variance is the key idea. When the variance gets small, this term " +
    "gets large, so activity can't collapse to a constant. In a network there's a third term, in " +
    "green, which decorrelates neurons in the same layer, so they don't all learn the same " +
    "feature. You can also write the rule as an objective: a prediction error with a " +
    "stop-gradient on the past, minus the log of the variance, plus the squared off-diagonal " +
    "covariance. Notice two things. First, the prediction happens in latent space. There's no " +
    "decoder and there are no error neurons for the input. Second, every quantity is local, " +
    "either to the neuron or to its layer. So each term maps onto one failure from the " +
    "background: the predictive term alone would collapse, the Hebbian term alone would chase " +
    "variance, and without decorrelation the units would be redundant.");
  hero(s, A("schematics", "lpl_rule.png"), "LPL rule schematic");
  takeaway(s, [
    { text: "Predictive: be slow", options: { color: D.PRED, bold: true } },
    { text: "   ·   " },
    { text: "Hebbian ÷ variance: don't go silent", options: { color: D.HEBB, bold: true } },
    { text: "   ·   " },
    { text: "Decorrelation: don't be redundant", options: { color: D.DECORR, bold: true } },
  ]);
}

function mapping() {
  const s = content(D.SEC_B, "LPL is a BCM rule whose threshold tracks how fast the output changes",
    "[0:35] If you rearrange the rule, LPL becomes a BCM rule with a moving threshold. The " +
    "threshold is shifted by sigma squared over lambda, times dz by dt. So if the output is " +
    "rising, the threshold rises too, the neuron gets depressed, and that slows it down. Term by " +
    "term, LPL also lines up with slow feature analysis and with VICReg: slowness or invariance, " +
    "unit variance, and decorrelation. Same three ingredients, now local.");
  hero(s, A("schematics", "lpl_mapping.png"), "LPL mapping schematic");
  takeaway(s, "The same three ingredients as SFA and VICReg, but local to the neuron.");
}

function layerLocal() {
  const s = content(D.SEC_B, "In a deep network, every block learns with its own LPL loss",
    "[0:25] In a deep network, here a VGG-11, every block gets its own LPL loss on its spatially " +
    "averaged output. Its unpooled feature map is detached before it enters the next block, so no gradient " +
    "ever crosses between layers. No backprop, no labels, just one local rule per block. This " +
    "layer-local setting is exactly the one we reproduce.");
  hero(s, A("schematics", "layer_local.png"), "layer-local schematic");
  takeaway(s, "No gradient crosses layers: each block learns from its own local loss.");
}

function paperSingleNeuron() {
  const s = content(D.SEC_B, "A single LPL neuron picks the slow feature, at any noise level",
    "[0:50] Now the paper's results, starting with the simplest case. The input is " +
    "two-dimensional. x is the slow feature: it sits at plus or minus one and rarely switches " +
    "cluster. y is the fast feature, fresh noise at every step, and its standard deviation, " +
    `sigma y, is swept over ${sigmaOrders} orders of magnitude. In the paper's figures LPL is ` +
    "orange; in ours it will be pink. In panel b, LPL stays selective, at about " +
    `${PAPER.chi}, at every noise level. The Hebbian-only rules, Pred. off and Oja, follow ` +
    "whichever feature has more variance, so they flip to y near sigma y of one. In panel c, " +
    "the predictive term alone makes the neuron go silent.");
  const placed = hero(s, A("paper", "paper_fig2abc_single_neuron.png"), "paper Fig 2a-c");
  // Said once here: the paper draws LPL orange, every plot of ours draws it pink.
  s.addText([
    { text: "In the paper's figures LPL is " },
    { text: "orange", options: { color: D.HEBB, bold: true } },
    { text: "; in ours it is " },
    { text: "pink", options: { color: D.LPL, bold: true } },
    { text: "." },
  ], { x: placed.x, y: placed.y + placed.h + 0.15, w: 8, h: 0.35, fontFace: D.BODY, fontSize: 16,
    color: D.MUTED, margin: 0, isTextBox: true });
  takeaway(s, "LPL stays selective; Hebbian-only rules follow the variance; predictive-only goes silent.");
  credit(s, "Fig. 2a–c");
}

function paperDeepNets() {
  const s = content(D.SEC_B,
    `Layer-local LPL reaches ${PAPER.lpl} % on CIFAR-10, far above pixels (${PAPER.pix} %)`,
    "[1:30] Now a deep network: VGG-11 without its classifier, trained layer-locally. Two " +
    "augmentations of one image stand in for two consecutive moments in time. On CIFAR-10, the " +
    `dataset we reproduce, a linear readout of the last layer reaches ${PAPER.lpl} percent. ` +
    `That's well above the ${PAPER.pix} percent you get from raw pixels, and readout improves ` +
    "with depth. Early layers are close to pixels, and the later layers pull clearly ahead. It's " +
    `still below supervised layer-local training, at ${PAPER.sup}, and below contrastive learning, but it's ` +
    "learned with a local rule and without a single label. The ablations are the interesting " +
    "part, because each one fails in its own way. Without the Hebbian term, the network " +
    "collapses and readout drops to chance. Without decorrelation, all units code the same " +
    "direction. Without the predictive term, readout actually falls below pixel level as you go " +
    "deeper. And if you shuffle the pairs, so that the two views come from different images, " +
    "most of the gain disappears. So the temporal pairing really matters. The pairs have to show " +
    "the same object, otherwise there is nothing slow to learn. We'll put the paper's Table 1 " +
    "numbers next to ours in a few minutes.");
  hero(s, A("paper", "paper_edfig9b_cifar10_readout_by_layer.png"), "paper ED Fig 9b");
  takeaway(s, `Below supervised layer-local training (${PAPER.sup} %), but learned with a local rule and no labels.`);
  credit(s, "Extended Data Fig. 9b");
}

function paperSwap() {
  const s = content(D.SEC_B, "Exposed to the swap protocol, the model behaves like monkey IT",
    "[0:45] Back to Li and DiCarlo. The authors take their STL-10 network, add one dense layer, " +
    "and expose it to the same swap protocol, while it keeps learning with LPL. Selectivity, P " +
    "minus N, drops at the swap position and not at the control position, just like in the " +
    "monkey data on the right. In both cases, the drop comes from the preferred response falling " +
    "and the non-preferred response rising. No reward, no labels: only the order of the images " +
    "changes. This is the paper's main link to biology, and we'll come back to it with our own " +
    "version.");
  hero(s, A("paper", "paper_fig4_swap.png"), "paper Fig 4");
  takeaway(s, "Selectivity drops at the swap position only: preferred falls, non-preferred rises.");
  credit(s, "Fig. 4a–c");
}

module.exports = {
  addAllSlides() {
    for (const make of [titleSlide, ventralStream, slowness, swapProtocol, hebbian, sslCollapse,
      lplRule, mapping, layerLocal, paperSingleNeuron, paperDeepNets, paperSwap]) {
      make();
    }
    require("./deck_results").addResultSlides();
  },
};
