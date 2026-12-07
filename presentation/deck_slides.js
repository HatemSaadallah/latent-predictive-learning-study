// The slides of the talk, in outline.md order, each with its speaker notes.
// Notes are written for about 130 spoken words per minute; the target time is in each note.
"use strict";
const path = require("path");
const D = require("./build_deck");

const { pres, content, bullets, card, stat, caption, addFitted, N, pct } = D;
const A = (...p) => path.join(D.ASSETS, ...p);
const paperCredit = (label) => `${D.PAPER_CREDIT}, ${label} (CC BY 4.0)`;

function titleSlide() {
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: D.inSection(D.SEC_A) });
  s.addText("Hebbian + predictive plasticity", {
    x: 0.8, y: 1.6, w: 11.5, h: 1.0, fontFace: D.HEAD, fontSize: 44, bold: true, color: "FFFFFF",
    margin: 0, isTextBox: true,
  });
  s.addText("learns invariant object representations — and does it reproduce?", {
    x: 0.8, y: 2.6, w: 11.5, h: 0.7, fontFace: D.HEAD, fontSize: 26, color: D.LPL, margin: 0,
    isTextBox: true,
  });
  s.addText([
    { text: "Halvagal, M. S. & Zenke, F. (2023). Nature Neuroscience 26, 1906–1915", options: { breakLine: true } },
    { text: "Hatem Saadallah & Nour Jennane · Computational Neuroscience (20882) · final project" },
  ], { x: 0.8, y: 4.6, w: 11.5, h: 1.0, fontFace: D.BODY, fontSize: 18, color: "D5DCE1",
    margin: 0, paraSpaceAfter: 6, isTextBox: true });
  D.addNotes(s, D.SEC_A,
    "[0:20] Today's paper asks a simple question: can a local, unsupervised plasticity rule " +
    "learn the kind of invariant object representations we see in the ventral stream? " +
    "I'll give the background, the rule and the paper's main results, and then my own " +
    "reproduction of two of its experiments, which I trained from scratch.",
  );
}

function ventralStream() {
  const s = content(D.SEC_A, "Background", "Along the ventral stream, objects become linearly separable",
    "[1:00] Along V1, V4 and IT, neurons get larger receptive fields and become both more " +
    "selective for objects and more tolerant to changes in position, size and pose. Rust and " +
    "DiCarlo showed selectivity and tolerance rise together. DiCarlo and Cox call the result " +
    "untangling: object manifolds that are tangled in pixel space become linearly separable, " +
    "and Hung and colleagues could read object identity from IT with a linear classifier. " +
    "That is why linear readout is the benchmark for the rest of this talk. Deep nets trained " +
    "with labels predict IT responses well, but the brain has no labels and no backprop, so " +
    "the question is which local rule could build such a representation.");
  addFitted(s, A("schematics", "ventral_stream.png"), D.CONTENT_BOX, "ventral stream schematic");
}

function slowness() {
  const s = content(D.SEC_A, "Background", "Identity changes slowly, pixels change fast: a free teaching signal",
    "[0:40] Within a second of natural vision the pixels on the retina change completely, but " +
    "the object you are looking at usually does not. Földiák's trace rule and Wiskott and " +
    "Sejnowski's slow feature analysis turn this into a learning objective: find features " +
    "that change slowly.");
  addFitted(s, A("schematics", "slowness.png"), D.CONTENT_BOX, "slowness schematic");
}

function swapProtocol() {
  const s = content(D.SEC_A, "Background", "Monkey IT learns from temporal contiguity (Li & DiCarlo 2008)",
    "[0:35] Li and DiCarlo showed IT actually uses temporal contiguity. They swapped one object " +
    "for another during saccades to one retinal position. Within about an hour, with no reward, " +
    "IT neurons' selectivity dropped at the swap position only. Keep this experiment in mind: " +
    "the paper reproduces it with its model.");
  addFitted(s, A("schematics", "swap_protocol.png"), D.CONTENT_BOX, "swap protocol schematic");
}

function hebbian() {
  const s = content(D.SEC_A, "Background", "Hebbian learning finds high-variance directions, not useful ones",
    "[1:15] Plain Hebbian learning, weight change proportional to pre times post, is unstable. " +
    "Oja's normalised version converges to the first principal component, the direction of " +
    "largest variance. That is a problem: the largest-variance direction in the input is often " +
    "noise, not object identity. BCM adds a sliding threshold: activity above it gives LTP, " +
    "below it LTD, and the threshold moves with recent activity, which keeps the neuron in a " +
    "useful range. Remember the threshold: LPL turns out to be a BCM-like rule whose threshold " +
    "is shifted by how fast the output is changing.");
  addFitted(s, A("schematics", "hebbian_bcm.png"), D.CONTENT_BOX, "Oja and BCM schematic");
}

function sslCollapse() {
  const s = content(D.SEC_A, "Background", "\"Make two views agree\" has a trivial solution: collapse",
    "[1:10] Self-supervised learning in machine learning uses the same idea as slowness: two " +
    "views of the same image should map to the same representation. But that objective has a " +
    "trivial solution: output a constant. That is complete collapse. A subtler failure is " +
    "dimensional collapse, where all units code the same one or two directions. SimCLR avoids " +
    "this with negative samples; VICReg adds a variance term and a covariance term. The open " +
    "question the paper asks is whether this can be done with a local plasticity rule, one " +
    "layer at a time, without backprop.");
  addFitted(s, A("schematics", "ssl_collapse.png"), D.CONTENT_BOX, "SSL collapse schematic");
}

function lplRule() {
  const s = content(D.SEC_B, "The paper", "Latent predictive learning: three local terms",
    "[1:45] Here is the rule. In its single-neuron form, the weight change is the input times " +
    "the post-synaptic gain times two things. In blue, minus dz/dt: a predictive term that pulls " +
    "the current output towards the previous one, so the neuron becomes slow. In orange, a " +
    "Hebbian term, z minus its mean, divided by the output variance. Dividing by the variance " +
    "is the key: when the variance gets small, this term gets large, so activity cannot collapse. " +
    "In a network a third term, in green, decorrelates neurons of the same layer so they don't " +
    "all learn the same feature. As an objective: the prediction error with a stop-gradient on " +
    "the past, minus the log variance, and the squared off-diagonal covariance, with weights 1 " +
    "and 10. Two things to notice. The prediction is in latent space: there is no decoder and " +
    "no error neurons for the input. And every quantity is local to the neuron or its layer. " +
    "I'll use these three colours for the three terms for the rest of the talk.");
  addFitted(s, A("schematics", "lpl_rule.png"), D.CONTENT_BOX, "LPL rule schematic");
}

function mapping() {
  const s = content(D.SEC_B, "The paper", "LPL is a BCM rule with a moving threshold, and matches SFA and VICReg",
    "[0:35] Rewritten, LPL is a BCM rule whose threshold is shifted by sigma squared over " +
    "lambda times dz/dt: if the output is rising, the threshold rises and the neuron is " +
    "depressed, which slows it down. Term by term it matches slow feature analysis and VICReg: " +
    "slowness or invariance, unit variance, and decorrelation.");
  addFitted(s, A("schematics", "lpl_mapping.png"), D.CONTENT_BOX, "LPL mapping schematic");
}

function layerLocal() {
  const s = content(D.SEC_B, "The paper", "In a deep network, every block learns with its own LPL loss",
    "[0:25] In a deep network, here VGG-11, each block gets its own LPL loss on its spatially " +
    "averaged output, and the output is detached before it enters the next block, so no " +
    "gradient crosses layers. That is the layer-local setting I reproduce.");
  addFitted(s, A("schematics", "layer_local.png"), D.CONTENT_BOX, "layer-local schematic");
}

function paperSingleNeuron() {
  const s = content(D.SEC_B, "Paper result 1", "A single LPL neuron picks the slow feature, at any noise level",
    "[1:15] The toy: a two-dimensional input. x is the slow feature: it sits at plus or minus 1 " +
    "and only rarely switches cluster. y is the fast feature, fresh noise at every step, and its " +
    "standard deviation sigma_y is swept from 0.01 to 100. Selectivity chi measures how much the " +
    "output separates the two x-clusters. Panel b: LPL stays at about 0.73 at every noise level. " +
    "The Hebbian-only rules, Pred. off and Oja, track whichever feature has more variance, so " +
    "they flip to y as soon as sigma_y passes the variance of x, near 1. Panel c: without the " +
    "Hebbian term, the predictive term alone shrinks the output to zero. Each term is needed.");
  const img = addFitted(s, A("paper", "paper_fig2abc_single_neuron.png"),
    { x: 0.6, y: 1.9, w: 12.1, h: 4.4 }, "paper Fig 2a-c");
  caption(s, paperCredit("Fig. 2a–c"), img.x, img.y + img.h + 0.1, 8);
}

function paperDeepNets() {
  const s = content(D.SEC_B, "Paper result 2", "Layer-local LPL in a VGG-11 learns linearly decodable features",
    "[1:30] Now a deep network, VGG-11 without its classifier, trained layer-locally. Two " +
    "augmentations of one image stand in for two consecutive moments in time. On CIFAR-10, " +
    "the dataset I reproduce, a linear readout of the last layer reaches 59.4 percent, well " +
    "above the 35.9 percent you get from pixels, and readout rises with depth. That is still " +
    "below supervised training at 81.7 and below contrastive learning, but it is learned with " +
    "a local rule and no labels. The ablations fail in different ways: without the Hebbian " +
    "term the network collapses to chance; without decorrelation, all units code the same " +
    "direction; without the predictive term, readout falls below pixel level with depth. And " +
    "shuffling the pairs, so the two views come from different images, removes most of the gain.");
  const left = addFitted(s, A("paper", "paper_edfig9b_cifar10_readout_by_layer.png"),
    { x: 0.6, y: 1.8, w: 6.2, h: 4.4 }, "paper ED Fig 9b");
  caption(s, paperCredit("Extended Data Fig. 9b"), left.x, left.y + left.h + 0.1, 6.2);
  const right = addFitted(s, A("paper", "paper_table1_readout.png"),
    { x: 7.1, y: 1.9, w: 5.6, h: 3.6 }, "paper Table 1");
  caption(s, paperCredit("Table 1"), right.x, right.y + right.h + 0.1, 5.6);
}

function paperSwap() {
  const s = content(D.SEC_B, "Paper result 3", "Exposed to the swap protocol, the model behaves like monkey IT",
    "[0:45] Back to Li and DiCarlo. The authors take their STL-10-trained network, add a layer, " +
    "and expose it to the same swap protocol, continuing to learn with LPL. Selectivity, P minus " +
    "N, drops at the swap position and not at the control position, as in the monkey data on " +
    "the right, and in both cases it comes from the preferred response falling and the " +
    "non-preferred response rising. This is the paper's main link to biology. I come back " +
    "to it with my own version.");
  const img = addFitted(s, A("paper", "paper_fig4_swap.png"), { x: 0.6, y: 1.75, w: 12.1, h: 4.75 },
    "paper Fig 4");
  caption(s, paperCredit("Fig. 4a–c"), img.x, img.y + img.h + 0.05, 8);
}

function paperSnn() {
  const s = content(D.SEC_B, "Paper result 4", "The same rule works in spiking networks and gives an STDP window",
    "[0:30] Briefly: the same rule implemented in a spiking network of excitatory and " +
    "inhibitory neurons, with inhibitory plasticity doing the decorrelation, also learns " +
    "predictive features, and as a spike-timing rule it produces an STDP window like this one. " +
    "The authors released their simulator code; my reproduction of it is in progress and " +
    "is not in this talk.");
  const img = addFitted(s, A("paper", "paper_fig6a_stdp.png"), { x: 0.6, y: 1.9, w: 6.0, h: 4.4 },
    "paper Fig 6a");
  caption(s, paperCredit("Fig. 6a"), img.x, img.y + img.h + 0.1, 6);
  card(s, { x: 7.2, y: 2.3, w: 5.4, h: 2.6 }, "Not in this talk",
    "Spiking network (Fig. 5c–h): a reproduction with the Auryn code the authors released " +
    "is in progress. It was first left out for lack of time. The swap experiment (Fig. 4) " +
    "I ran on CIFAR-10 networks and, post hoc, on STL-10 networks: see my results.",
    D.MUTED, "not reproduced card");
}

module.exports = {
  titleSlide, ventralStream, slowness, swapProtocol, hebbian, sslCollapse, lplRule, mapping,
  layerLocal, paperSingleNeuron, paperDeepNets, paperSwap, paperSnn,
  addAllSlides() {
    for (const make of [titleSlide, ventralStream, slowness, swapProtocol, hebbian, sslCollapse,
      lplRule, mapping, layerLocal, paperSingleNeuron, paperDeepNets, paperSwap, paperSnn]) {
      make();
    }
    require("./deck_results").addResultSlides();
  },
};
