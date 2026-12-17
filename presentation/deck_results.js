// Slides 9-16, presented by Nour: our reproduction, our two extensions, and the summary. Every
// number of ours comes from build_deck's or deck_data's loaders (recorded CSVs, verdict files,
// test records); the paper's values from PAPER and PAPER_MORE. Each slide follows question,
// setup, result, interpretation, and carries a script object (deck_script.js).
"use strict";
const path = require("path");
const D = require("./build_deck");
const {
  sci, PAPER_MORE, NOTEBOOK_PR, T1, TABLE1_TOLERANCE, VIC10K, VIC_FIGURE, PHASE, SPIKING_FIGURES,
  SPK, swapDrop, PAPER_SWAP_DROP,
} = require("./deck_data");
const { bref } = require("./deck_backup");

const { content, hero, takeaway, statements, N, f2, PAPER, TOYN, STDPN, SPIKES, SWAPS,
  swapAt } = D;
const A = (...p) => path.join(D.ASSETS, ...p);
const sigmaOrders = Math.round(Math.log10(TOYN.sigmaMax / TOYN.sigmaMin));

function singleNeuron() {
  const s = content(D.SEC_C, "Our single neuron picks the slow feature; predictive-only goes silent", {
    speaker: "N", time: "1:25",
    say: "Thanks, Hatem. First question: does our single neuron pick the slow feature? This is " +
      "the simplest test, the paper's Figure 2. The " +
      "input has two dimensions. x is the slow feature: it sits at plus or minus one and " +
      "rarely switches. y is fast noise, redrawn at every step, and we sweep its size, sigma y, " +
      `over ${sigmaOrders} orders of magnitude. On the x-axis is that noise level; on the y-axis, ` +
      "selectivity for the slow feature. LPL, in pink, stays between " +
      `${f2(TOYN.chiMin)} and ${f2(TOYN.chiMax)} at every noise level, matching the paper's ` +
      `${PAPER.chi}, the hollow markers. The Hebbian-only rule and Oja drop to zero near sigma y ` +
      "of one, exactly where the noise variance overtakes the signal. And with the predictive " +
      `term alone, the neuron goes silent: its activity falls to about ten to the minus ` +
      `${-Math.round(Math.log10(TOYN.actHebbOff))}. ` +
      "One lesson for us: selectivity is scale-free, so the silent neuron still scores well. " +
      "You have to look at activity to see the collapse. So the Hebbian term keeps the neuron " +
      "alive, and the predictive term decides what it codes.",
    next: "Next, the deep network.",
    math: "Selectivity (Eq. 9): χ = |⟨z⟩ at x = +1 − ⟨z⟩ at x = −1| / (z_max − z_min) " +
      `(χ: "chi"). ${PAPER.chi} is the ceiling for this input, not a shortfall: with the ` +
      "weights along x, the cluster means are ±1 but the noise still widens z's range.",
    graph: "x-axis: noise level σ_y, log scale. y-axis: selectivity χ. Pink: LPL, ours, " +
      `${TOYN.seeds} seeds per point; hollow markers: the paper. The curve that matters is ` +
      "pink staying flat at the top while the Hebbian-only curves fall near σ_y ≈ 1.",
    optional: "One LPL seed dips at a high noise level, which the paper does not show. Activity " +
      `over training (Fig. 2c): LPL ends at ${f2(TOYN.actLpl)}, predictive-only at ` +
      `${sci(TOYN.actHebbOff)} after ${TOYN.lastStep} steps (backup ${bref("collapseToy")}). ` +
      `Crossover version, ED Fig. 8: backup ${bref("crossover")}.`,
  });
  hero(s, path.join(D.TOY, "fig2b_selectivity_vs_noise.png"), "our Fig 2b",
    { x: 0.4, y: 1.3, w: 8.4, h: 5.2 });
  statements(s, [
    `LPL stays selective: χ ${f2(TOYN.chiMin)}–${f2(TOYN.chiMax)} at every noise level (paper ≈ ${PAPER.chi})`,
    "Hebbian-only and Oja flip to the noise once its variance overtakes the signal",
    `Predictive-only goes silent: activity ${sci(TOYN.actHebbOff)} vs LPL ${f2(TOYN.actLpl)}`,
  ], { x: 9.1, y: 1.6, w: 3.85, h: 4.8 }, 19);
  takeaway(s, "Collapse shows in activity, not in selectivity: we always report both.");
}

function table1Rows() {
  const head = (text) => ({ text, options: { bold: true, color: D.MUTED, fontSize: 18 } });
  const rows = [[head("CIFAR-10, last layer"), head("Ours"), head("Paper")]];
  const lines = [
    ["LPL, layer by layer", T1.lpl, PAPER.lpl, true],
    ["LPL, end to end", T1.lplE2e, PAPER.endToEnd],
    ["Contrastive, layer by layer", T1.contrastive, PAPER.contrastive],
    ["Supervised, end to end", T1.supE2e, PAPER_MORE.supE2e],
  ];
  for (const [name, ours, paper, highlight] of lines) {
    const color = highlight ? D.LPL : D.INK;
    rows.push([
      { text: name, options: { color: D.INK, fontSize: 20 } },
      { text: `${ours.mean.toFixed(1)} %`, options: { color, bold: true, fontSize: 24 } },
      { text: `${paper} %`, options: { color: D.MUTED, fontSize: 24 } },
    ]);
  }
  return rows;
}

function cifar() {
  const gap = Math.abs(T1.lpl.mean - Number(PAPER.lpl));
  const inside = gap <= 2 * Math.hypot(T1.lpl.sem, Number(PAPER.lplSem)) ? "inside" : "outside";
  const s = content(D.SEC_C, `CIFAR-10: all four Table 1 rows land within ${TABLE1_TOLERANCE} points of the paper`, {
    speaker: "N", time: "1:30",
    say: "Second question: does LPL train a deep network layer by layer as well as the paper " +
      `says? We trained a VGG-11 on CIFAR-10, ${T1.lpl.n} seeds per condition, and scored each ` +
      "condition once on the test set. On the left, the x-axis is the layer and the y-axis is " +
      "linear readout accuracy. Our LPL curve, in pink, rises with depth, and the paper's " +
      "points, the hollow circles, sit on it. Early layers stay close to pixels, and the later " +
      "layers pull clearly ahead. On the right is the paper's Table 1 next to ours. " +
      `Layer-local LPL reaches ${T1.lpl.mean.toFixed(1)} percent; the paper reports ${PAPER.lpl}, ` +
      `a gap ${inside} the seed noise. End to end, LPL reaches ${T1.lplE2e.mean.toFixed(1)} ` +
      `against ${PAPER.endToEnd}. Layer-local contrastive learning reaches ` +
      `${T1.contrastive.mean.toFixed(1)} against ${PAPER.contrastive}. And supervised ` +
      `end-to-end training, the ceiling, gives ${T1.supE2e.mean.toFixed(1)} against ` +
      `${PAPER_MORE.supE2e}. So all four rows land within ${TABLE1_TOLERANCE} points, in the ` +
      "same order. The representation itself is learned without labels; labels only enter " +
      "through the probe. And as in the paper, without the Hebbian term readout drops to chance.",
    next: "Is LPL special, or would any similar objective do?",
    graph: "Left: x-axis layer 1 to 8, y-axis readout accuracy. Pink line: our LPL, mean of " +
      `${T1.lpl.n} seeds; hollow circles: the paper. Right: Table 1, ours in the middle column.`,
    optional: `Supervised layer-local: ours ${(100 * N.sup.mean).toFixed(1)} %, paper ${PAPER.sup} ` +
      `% (backup ${bref("testTable")}); that is slide 7's ${PAPER.sup}, while ${PAPER_MORE.supE2e} ` +
      `is end to end. Every ablation: backup ${bref("testTable")}. Hebb. off ends at ` +
      `${(100 * N.hebb.mean).toFixed(1)} %, chance. Collapse diagnostics: backup ` +
      `${bref("collapse")}. Training curves (LPL still rising at epoch 800): backup ${bref("training")}.`,
  });
  hero(s, path.join(D.CONV, "readout_by_layer.png"), "our readout by layer", D.HERO_LEFT);
  s.addTable(table1Rows(), { x: 6.9, y: 2.0, w: 6.0, colW: [3.2, 1.4, 1.4], rowH: 0.75,
    fontFace: D.BODY, border: { type: "none" }, valign: "middle", margin: 0 });
  statements(s, [`Mean of ${T1.lpl.n} seeds, test set; paper values from its Table 1.`],
    { x: 6.9, y: 5.9, w: 6.0, h: 0.4 }, 14);
  takeaway(s, [
    { text: `LPL ${T1.lpl.mean.toFixed(1)} %`, options: { color: D.LPL, bold: true } },
    { text: ` (paper ${PAPER.lpl})  ·  same ordering as Table 1; labels used only by the probe` },
  ]);
}

function vicreg() {
  const vic = VIC10K.vicregPct.toFixed(1);
  const lpl = VIC10K.lplPct.toFixed(1);
  const gap = VIC10K.gapPp.toFixed(2);
  const s = content(D.SEC_C, "Our extension: default layer-local VICReg reads out below LPL", {
    speaker: "N", time: "1:05",
    say: "This is our own extension. VICReg is LPL's closest relative in machine learning. It " +
      "also has three terms: invariance between two views, variance to stop collapse, and " +
      "covariance to decorrelate. We swapped LPL's loss for VICReg, kept everything " +
      "layer-local, and used its published default weights. On the left is readout at every " +
      `block; on the right, the last block. VICReg reaches ${vic} percent, against ${lpl} for ` +
      `LPL on the same three seeds and the same probe, a gap of ${gap} points, and LPL is ahead in every seed. ` +
      `This ${lpl} is the three-seed mean; the ${T1.lpl.mean.toFixed(1)} on the last slide is ` +
      "over four seeds. VICReg was not tuned and had no expander, so this is about this " +
      "setting, not about VICReg in general.",
    next: "Now the experiment that links the model to biology.",
    math: "VICReg (Bardes et al. 2022): λ_inv · invariance (MSE between views) + λ_var · hinge on " +
      "each unit's standard deviation + λ_cov · squared off-diagonal covariance; defaults " +
      "(25, 25, 1). LPL's terms line up one to one: predictive, Hebbian, decorrelation.",
    graph: "A: x-axis block 1 to 8, y-axis readout accuracy; pink LPL, brown VICReg. B: block 8 " +
      "only, dots are seeds.",
    optional: `Per-seed numbers and the superseded first probe: backup ${bref("vicreg")}. ` +
      `VICReg peaks at block ${VIC10K.peakBlock.replace("L", "")} (${VIC10K.peakPct.toFixed(1)} %) ` +
      "and then falls. Dimensionality mismatch, in the footer: the paper's ED Fig. 9c gives LPL's " +
      `last layer ≈ ${PAPER.dimLpl}, below Pred. off (≈ ${PAPER_MORE.dimPred}); we measure ` +
      `${N.prLpl.mean.toFixed(1)} and ${N.prPred.mean.toFixed(1)}, the opposite order, as does ` +
      `the authors' notebook (≈ ${NOTEBOOK_PR.lpl} and ≈ ${NOTEBOOK_PR.pred}). Backup ${bref("collapse")}.`,
  });
  hero(s, VIC_FIGURE, "VICReg against LPL, CIFAR-10");
  // Non-breaking spaces keep each unit on the line of its number.
  takeaway(s, [
    { text: "VICReg (25, 25, 1): ", options: { color: D.VICREG, bold: true } },
    { text: `${vic} % vs LPL ${lpl} %, untuned   ·   ` },
    { text: `Dimensionality (${bref("collapse")}): `, options: { color: D.MISMATCH, bold: true } },
    { text: `ours ${N.prLpl.mean.toFixed(1)}, paper ≈ ${PAPER.dimLpl}` },
  ]);
}

function swap() {
  const planned = swapAt("planned");
  const dropPct = (run) => Math.round(100 * swapDrop(swapAt(run).mean));
  const s = content(D.SEC_C, "Swap: our planned protocol failed; the authors' protocol works, post hoc", {
    speaker: "N", time: "1:35",
    say: "Third question: does LPL show the swap effect? Here's the protocol, on the left. " +
      "During training, an object seen at one position is swapped for a different object, as " +
      "in Li and DiCarlo's monkeys. If LPL links things that follow each other in time, it " +
      "should start treating the two objects as one at that position, so selectivity there " +
      "should drop, and only there. We fixed this protocol and its pass criteria in advance, " +
      "reading the training of the added layer from the paper's Methods. That run failed: " +
      `selectivity at the swap position ended at ${f2(planned.mean)} of its starting value, ` +
      `where the paper shows about ${PAPER.swapEnd}. That verdict stands. Afterwards, we found ` +
      "the authors' notebook, which trains the added layer differently. With their protocol, " +
      `every criterion holds in every seed: ${f2(swapAt("notebook").mean)} on CIFAR-10, and ` +
      `${f2(swapAt("stl10").mean)} on STL-10, the paper's dataset, shown below. In the first ` +
      "panel, the swap position, the pink line falls; the next two panels, the other position " +
      "and the control objects, stay flat. Two caveats: " +
      "this success is post hoc, and our drop is about half the paper's, " +
      `${dropPct("notebook")} to ${dropPct("stl10")} percent against about ` +
      `${Math.round(100 * PAPER_SWAP_DROP)}.`,
    next: "Last, spiking neurons.",
    math: "Object selectivity = P − N: response to the preferred minus the non-preferred object, " +
      "relative to its value before the swap exposure. Pass criteria: swap position ≤ 0.8, " +
      "non-swap position and control objects ≥ 0.9.",
    graph: "Bottom figure, first panel: x-axis swap exposures, y-axis selectivity relative to " +
      "the start. The pink line falling is the effect; the dashed orange line is without the " +
      "predictive term. The next two panels stay flat: the effect is specific to the swap position.",
    optional: `All runs and criteria: backup ${bref("swapTable")}. Without the predictive term, ` +
      `selectivity at the swap position stays near ${f2(SWAPS.stl10("pred_off", "selectivity_end/swap").mean)}. ` +
      "The protocols differ in how the added dense layer is trained (optimiser, batch, bias; " +
      `backup ${bref("differences")}). The paper's Fig. 4: backup ${bref("paperSwap")}.`,
  });
  hero(s, A("schematics", "swap_compact.png"), "swap exposure schematic", { x: 0.4, y: 1.2, w: 4.6, h: 2.0 });
  statements(s, [
    `Fixed in advance: ${f2(planned.mean)}, failed`,
    `Authors' protocol, post hoc: ${f2(swapAt("notebook").mean)} CIFAR-10 · ${f2(swapAt("stl10").mean)} STL-10`,
    `Paper ≈ ${PAPER.swapEnd}: our drop is about half`,
  ], { x: 5.4, y: 1.3, w: 7.5, h: 1.9 }, 18);
  hero(s, path.join(D.SWAP_STL10_DIR, "swap_selectivity.png"),
    "our swap figure, STL-10, authors' notebook protocol", { x: 0.4, y: 3.2, w: 12.53, h: 3.4 });
  takeaway(s, [
    { text: "Fixed in advance: failed   ·   ", options: { color: D.MISMATCH, bold: true } },
    { text: "authors' protocol: every criterion, every seed, post hoc", options: { color: D.LPL, bold: true } },
  ]);
}

function spiking() {
  const rateRatio = Math.round(SPK.at("inhib_off", "rate/exc_mean").mean / SPK.at("lpl", "rate/exc_mean").mean);
  const s = content(D.SEC_C, `Spiking network: ${SPK.supported} of ${SPK.total} criteria; STDP: two effects of three`, {
    speaker: "N", time: "1:35",
    say: "Fourth question: does the rule still work with spiking neurons? We ran both of the " +
      "paper's spiking experiments with the authors' own simulator, unchanged. On top is the " +
      `network of Figure 5: ${SPIKES.done} runs, five conditions times ${SPK.nSeeds} seeds. The ` +
      "panels show selectivity, firing rate, dimensionality, readout and a histogram of " +
      "selectivity. All " +
      `${SPK.total} criteria we fixed in advance hold in every seed. With LPL, neurons become ` +
      "selective to the slow input signals. Without the Hebbian term, the network falls silent. " +
      `Without inhibition, it fires about ${rateRatio} times faster and loses dimensionality. ` +
      "Below is spike-timing-dependent plasticity. Usually, an input spike just before the " +
      "output spike strengthens the synapse, and the reverse order weakens it. Of the paper's " +
      "three STDP effects, frequency dependence and metaplasticity replicate. The timing window " +
      `does not. At the default initial rate estimate of ${STDPN.s1Mean} hertz, both orders ` +
      "weaken the synapse. You can see it in the window on the bottom left: its peak, at about " +
      `${Math.round(STDPN.peakMs)} milliseconds, stays just below zero. So that criterion is falsified.`,
    next: "We wanted to know why the window fails, which led to our second extension.",
    math: "Pre before post (Δt > 0): usually potentiation (LTP). Post before pre (Δt < 0): " +
      "usually depression (LTD). Δt = t_post − t_pre; y-axis Δw / w_init.",
    graph: "Top, five panels: selectivity, firing rate, dimensionality, linear readout, " +
      "selectivity histogram; bars are means, dots seeds. Bottom left: our STDP window, x-axis " +
      `Δt, y-axis weight change; its peak, at ${STDPN.peakMs} ms, stays just below zero.`,
    optional: `The STDP simulation is deterministic: the ${STDPN.nSeeds} seeds give identical ` +
      `curves, so it counts as one run. Criteria table: backup ${bref("spiking")}. Frequency ` +
      `and initial-mean panels: backup ${bref("stdpFreq")}.`,
  });
  hero(s, path.join(SPIKING_FIGURES, "spiking_summary.png"), "our Fig 5d-h spiking summary",
    { x: 0.4, y: 1.2, w: 12.53, h: 3.0 });
  hero(s, path.join(D.STDP, "fig6a_stdp_window.png"), "our Fig 6a STDP window", { x: 0.4, y: 4.3, w: 3.6, h: 2.3 });
  statements(s, [
    "STDP: frequency dependence ✓  ·  metaplasticity ✓",
    `Timing window at the default ${STDPN.s1Mean} Hz ✗: both orders depress`,
    `One deterministic run (${STDPN.nSeeds} seeds, identical curves)`,
  ], { x: 4.3, y: 4.45, w: 8.6, h: 2.1 }, 19);
  takeaway(s, [
    { text: "Spiking network: ", options: { color: D.LPL, bold: true } },
    { text: `${SPK.supported} of ${SPK.total} criteria, ${SPK.nSeeds} seeds   ·   ` },
    { text: `STDP window at ${STDPN.s1Mean} Hz: falsified`, options: { color: D.MISMATCH, bold: true } },
  ]);
}

function phaseSlice() {
  const hebbianLow = Math.min(...PHASE.sliceHebbian);
  const hebbianHigh = Math.max(...PHASE.sliceHebbian);
  const s = content(D.SEC_C, "Extension: the causal weight change flips sign between 15 and 20 Hz", {
    speaker: "N", time: "1:15",
    say: `We ran no new simulations here. We took the authors' own sweep, ${PHASE.cells} ` +
      "settings, and sorted each by the sign of the weight change after causal and anti-causal " +
      "pairing. This is the simplest slice. The x-axis is the neuron's initial estimate of its " +
      "own mean firing rate; the y-axis is the weight change. The solid line is causal pairing, " +
      "pre before post. Its weight change falls as the initial rate estimate rises, and crosses " +
      `zero between ${PHASE.lastPositive} and ${PHASE.firstNegative} hertz. In the green region ` +
      "we get the textbook window: causal strengthens, anti-causal weakens. The dashed line, " +
      "anti-causal pairing, stays negative over most of the range. The default, " +
      `${STDPN.s1Mean} hertz, sits just past the crossing. Our hypothesis is that a higher ` +
      "initial rate estimate raises the BCM-like threshold, so causal activity falls below it, " +
      "and potentiation turns into depression. This is plausible but unverified, and the " +
      "analysis is post hoc.",
    next: "Let me pull everything together.",
    math: "From slide 6: Θ(t) = z̄ + (σ_z²/λ) dz/dt. A higher initial estimate of the mean " +
      "rate z̄ raises Θ, so the same causal pairing can fall below Θ and depress.",
    graph: "Solid line: causal band, Δt from +5 to +20 ms. Dashed: anti-causal, −40 to −20 ms. " +
      `Green shading: classic Hebbian window (${hebbianLow}–${hebbianHigh} Hz on this slice). ` +
      `Dotted line: the default, ${STDPN.s1Mean} Hz.`,
    optional: "The paper already derives the BCM-like threshold; our contribution is the map " +
      "of where each regime occurs, not a new mechanism. Across most variance settings, 10, " +
      "12 and 15 Hz are classic Hebbian; 5 Hz is only at σ² = 0.1 and 0.2. At σ² = " +
      `${PHASE.topSigma2} the whole row is anti-Hebbian. Full map: backup ${bref("phaseMap")}. ` +
      "The falsified verdict on the window stands.",
  });
  hero(s, path.join(D.STDP, "stdp_phase_slice.png"), "our STDP slice (Extension 1)",
    { x: 0.4, y: 1.25, w: 12.53, h: 5.3 });
  takeaway(s, [
    { text: "Hypothesis, unverified: ", options: { color: D.HEBB, bold: true } },
    { text: "a higher initial rate estimate raises the BCM-like threshold · post hoc" },
  ]);
}

// One column of the summary slide: a coloured heading, then each item and its one-line detail.
function summaryColumn(slide, index, heading, colour, items) {
  const width = 3.85;
  const runs = [{ text: heading, options: { color: colour, bold: true, fontSize: 26, breakLine: true,
    paraSpaceAfter: 14 } }];
  items.forEach(([name, detail], i) => {
    runs.push({ text: name, options: { color: D.INK, bold: true, fontSize: 20, breakLine: true } });
    runs.push({ text: detail, options: { color: D.MUTED, fontSize: 16, breakLine: i < items.length - 1,
      paraSpaceAfter: 16 } });
  });
  slide.addText(runs, {
    x: 0.6 + index * (width + 0.275), y: 1.5, w: width, h: 4.9, fontFace: D.BODY, margin: 0,
    valign: "top", isTextBox: true,
  });
}

function summary() {
  const s = content(D.SEC_D, "What reproduced and what diverged", {
    speaker: "N", time: "1:05",
    say: "To sum up. What reproduced: the single neuron picks the slow feature, the deep " +
      `network matches all four rows of Table 1 within ${TABLE1_TOLERANCE} points, and the ` +
      `spiking network meets all ${SPK.total} criteria. What diverged: first, dimensionality. ` +
      "The paper's published figure gives LPL's last layer a lower dimensionality than the " +
      "network without the predictive term; we measure the opposite, and so does the authors' " +
      "own notebook. Second, the STDP window fails at the default setting, which our map " +
      "explains only after the fact. Third, the swap effect appears only with the authors' " +
      "protocol, post hoc, at about half the size. The smaller studies on MNIST, STL-10 and 3D " +
      "Shapes are in backup. In short, the core claims hold, and we flag the details that don't.",
    next: "So, three things to take home.",
    graph: "Three columns: reproduced, diverged, in backup.",
    optional: `Dimensionality: backup ${bref("collapse")}. Swap runs: backup ${bref("swapTable")}. ` +
      `STL-10 and 3D Shapes used modified protocols (backups ${bref("stl10")}, ${bref("shapes")}); ` +
      `MNIST: backup ${bref("mnist")}.`,
  });
  summaryColumn(s, 0, "Reproduced", D.LPL, [
    ["Single neuron", `χ ${f2(TOYN.chiMin)}–${f2(TOYN.chiMax)} at every noise level`],
    ["Table 1, CIFAR-10", `all four rows within ${TABLE1_TOLERANCE} points`],
    ["Spiking network", `${SPK.supported} of ${SPK.total} criteria, ${SPK.nSeeds} seeds`],
  ]);
  summaryColumn(s, 1, "Diverged", D.MISMATCH, [
    ["Dimensionality", `ours ${N.prLpl.mean.toFixed(0)}, notebook ≈ ${NOTEBOOK_PR.lpl}, paper ≈ ${PAPER.dimLpl}`],
    ["STDP window", `falsified at ${STDPN.s1Mean} Hz; post hoc map, hypothesis only`],
    ["Swap", "authors' protocol only, post hoc, about half the paper's drop"],
  ]);
  summaryColumn(s, 2, "In backup", D.MUTED, [
    ["MNIST", "sound"],
    ["STL-10, 3D Shapes", "exploratory, modified protocols"],
    [`B1–${bref("compute")}`, "derivations, every table, protocol and difference"],
  ]);
}

function conclusion() {
  const s = content(D.SEC_D, "Take-home messages", {
    speaker: "N", time: "0:40",
    say: "Three take-home messages. First, one local rule that combines prediction with Hebbian " +
      "plasticity learns invariant features without labels, and most of the paper's core " +
      "results hold up when rebuilt from scratch. Second, the Hebbian term is what prevents " +
      "collapse, in the single neuron, in the deep network and in the spiking network. Third, where results diverged, we reported it, and our STDP map suggests one " +
      "testable explanation. One limitation: augmentations still stand in for real time.",
    next: "Thank you, we're happy to take questions.",
    optional: "If asked what we would do next: test the threshold hypothesis directly in the " +
      "spiking simulator; train on real video instead of augmentations.",
  });
  statements(s, [
    "1   A local rule, predictive + Hebbian, learns invariant features without labels",
    "2   The Hebbian term is what prevents collapse",
    "3   Most core results reproduce; where they diverge, we say so",
  ], { x: 0.9, y: 1.6, w: 11.6, h: 3.2 }, 26);
  s.addText("Thanks, questions?", {
    x: 0.6, y: 5.2, w: 12.1, h: 1.0, fontFace: D.HEAD, fontSize: 40, bold: true, color: D.INK,
    align: "center", valign: "middle", margin: 0, isTextBox: true,
  });
  takeaway(s, [
    { text: "Limitation: ", options: { color: D.MUTED, bold: true } },
    { text: "augmentations stand in for real time.", options: { color: D.MUTED } },
  ]);
}

module.exports = {
  addSlides() {
    for (const make of [singleNeuron, cifar, vicreg, swap, spiking, phaseSlice, summary, conclusion]) {
      make();
    }
  },
};
