// Slides 9-16, presented by Nour: our reproduction, our two extensions, and the summary. Every
// number of ours comes from build_deck's or deck_data's loaders (recorded CSVs, verdict files,
// test records); the paper's values from PAPER and PAPER_MORE. Each slide follows question,
// setup, result, interpretation, and carries a script object (deck_script.js).
"use strict";
const path = require("path");
const D = require("./build_deck");
const {
  sci, PAPER_MORE, NOTEBOOK_PR, T1, TABLE1_TOLERANCE, VIC10K, VIC_FIGURE, PHASE, SPIKING_FIGURES,
  SPK, swapDrop, PAPER_SWAP_DROP, TOY_THEORY,
} = require("./deck_data");
const { bref } = require("./deck_backup");

const { content, hero, takeaway, statements, N, f2, PAPER, TOYN, STDPN, SPIKES, SWAPS,
  swapAt } = D;
const A = (...p) => path.join(D.ASSETS, ...p);
const sigmaOrders = Math.round(Math.log10(TOYN.sigmaMax / TOYN.sigmaMin));

function singleNeuron() {
  const s = content(D.SEC_C, "Our single neuron picks the slow feature; predictive-only goes silent", {
    speaker: "N", time: "1:15",
    say: "Thanks, Hatem. For every experiment we fixed pass or fail criteria in advance and ran " +
      "several seeds. First question: does our single neuron behave as predicted? This is the " +
      "paper's Figure 2. x sits at plus or minus one; y is fast noise, redrawn at every step, " +
      `and we sweep sigma y over ${sigmaOrders} orders of magnitude. On the x-axis is that ` +
      "noise level; on the y-axis, selectivity for the slow feature. LPL, in pink, stays " +
      `between ${f2(TOYN.chiMin)} and ${f2(TOYN.chiMax)} at every noise level, matching the ` +
      `paper's ${PAPER.chi}, the hollow markers. The Hebbian-only rule and Oja flip to the ` +
      "noise near sigma y of one, as Hatem's argument said. With the predictive term alone, " +
      "the neuron goes silent: its activity falls to about ten to the minus " +
      `${-Math.round(Math.log10(TOYN.actHebbOff))}. LPL's activity ends at ` +
      `${f2(TOYN.actLpl)}, against ${TOY_THEORY.norm.toFixed(2)} predicted. One lesson: ` +
      "selectivity is scale-free, so a silent neuron still scores well. You have to look at " +
      "activity to see the collapse.",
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
    "Hebbian-only and Oja flip to the noise near σ_{y} ≈ 1, as predicted",
    `Predictive-only goes silent: activity ${sci(TOYN.actHebbOff)}`,
    `LPL activity ${f2(TOYN.actLpl)}; predicted ${TOY_THEORY.norm.toFixed(2)} (slide 8)`,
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
      "points, the hollow circles, sit on it. The grey dashed line at the top is supervised training, " +
      `also layer by layer, at ${(100 * N.sup.mean).toFixed(1)} percent: the ceiling for a ` +
      "layer-local network. On the right is the paper's Table 1 next to ours. " +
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
      `${T1.lpl.n} seeds; hollow circles: the paper. Grey dashed: supervised layer-local ` +
      `(${(100 * N.sup.mean).toFixed(1)} %), not the end-to-end ${PAPER_MORE.supE2e} % in the table. ` +
      "Right: Table 1, ours in the middle column.",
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
      "and then falls. Dimensionality mismatch (slide 15): the paper's ED Fig. 9c gives LPL's " +
      `last layer ≈ ${PAPER.dimLpl}, below Pred. off (≈ ${PAPER_MORE.dimPred}); we measure ` +
      `${N.prLpl.mean.toFixed(1)} and ${N.prPred.mean.toFixed(1)}, the opposite order, as does ` +
      `the authors' notebook (≈ ${NOTEBOOK_PR.lpl} and ≈ ${NOTEBOOK_PR.pred}). Backup ${bref("collapse")}.`,
  });
  hero(s, VIC_FIGURE, "VICReg against LPL, CIFAR-10");
  // Non-breaking spaces keep each unit on the line of its number.
  takeaway(s, [
    { text: "VICReg, default weights: ", options: { color: D.VICREG, bold: true } },
    { text: `${vic} % vs LPL ${lpl} %, LPL ahead in all three seeds (untuned)` },
  ]);
}

function swap() {
  const planned = swapAt("planned");
  const dropPct = (run) => Math.round(100 * swapDrop(swapAt(run).mean));
  const s = content(D.SEC_C, "Swap: selectivity falls only at the swap position, half the paper's drop", {
    speaker: "N", time: "1:20",
    say: "Third question: does LPL show the swap effect? The protocol is on the left. When the " +
      "network looks at an object at one position, it is swapped for a different object, as " +
      "in Li and DiCarlo's monkeys. Why should anything change? The predictive term makes " +
      "responses to consecutive images similar. At the swap position, the preferred object is " +
      "always followed by the other one, so the response to the preferred object is pulled " +
      "down and the response to the other one is pulled up. Selectivity should fall there, and " +
      "only there. And it does. In the first panel, the swap position, the pink line falls; " +
      "the other position and the control objects stay flat. Every criterion holds in every " +
      `seed: ${f2(swapAt("notebook").mean)} on CIFAR-10, and ${f2(swapAt("stl10").mean)} on ` +
      "STL-10, the paper's dataset. Two caveats. Our drop, " +
      `${dropPct("notebook")} to ${dropPct("stl10")} percent, is about half the paper's ` +
      `${Math.round(100 * PAPER_SWAP_DROP)}. And this is the authors' protocol, which we ` +
      `found after our own pre-set protocol failed, at ${f2(planned.mean)}. So the success is ` +
      "post hoc.",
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
    `Swap position: ${f2(swapAt("notebook").mean)} CIFAR-10 · ${f2(swapAt("stl10").mean)} STL-10 (start = 1)`,
    `Paper ≈ ${PAPER.swapEnd}: our drop is about half`,
    `Authors' protocol, post hoc; our pre-set one failed (${f2(planned.mean)})`,
  ], { x: 5.4, y: 1.3, w: 7.5, h: 1.9 }, 18);
  hero(s, path.join(D.SWAP_STL10_DIR, "swap_selectivity.png"),
    "our swap figure, STL-10, authors' notebook protocol", { x: 0.4, y: 3.2, w: 12.53, h: 3.4 });
  takeaway(s, [
    { text: "Position-specific, every seed: ", options: { color: D.LPL, bold: true } },
    { text: "prediction links the swapped objects   ·   " },
    { text: "post hoc, authors' protocol", options: { color: D.MISMATCH, bold: true } },
  ]);
}

function spiking() {
  const rateRatio = Math.round(SPK.at("inhib_off", "rate/exc_mean").mean / SPK.at("lpl", "rate/exc_mean").mean);
  const s = content(D.SEC_C, "Spiking LPL learns the slow signals; STDP reproduces two of three effects", {
    speaker: "N", time: "1:25",
    say: "Fourth question: does the rule still work with spiking neurons? We ran the paper's " +
      "spiking experiments with the authors' own simulator, unchanged. The network has 100 " +
      "excitatory and 25 inhibitory leaky integrate-and-fire neurons, driven by 500 Poisson " +
      "inputs. Two input groups, P1 and P2, carry slowly changing signals; their controls carry " +
      "the same signals shuffled in time. Each neuron tracks its own mean rate and variance " +
      "online, and inhibitory plasticity takes the place of the decorrelation term. On the " +
      "left, selectivity for the slow signals: clear with LPL, near zero without the " +
      "predictive term. Without the Hebbian term, the network falls almost silent. Without " +
      `inhibition, it fires about ${rateRatio} times faster and its dimensionality collapses. ` +
      `All ${SPK.total} criteria hold in all ${SPK.nSeeds} seeds. On the right is ` +
      "spike-timing-dependent plasticity. Of the paper's three STDP effects, frequency " +
      "dependence and metaplasticity replicate. The timing window does not: at the default " +
      `initial rate estimate of ${STDPN.s1Mean} hertz, both spike orders weaken the synapse.`,
    next: "We wanted to know why the window fails, which led to our second extension.",
    math: "Spiking LPL (Eq. 18): SuperSpike with the LPL loss, no decorrelation term; filtered " +
      "spike trains, a voltage-dependent surrogate derivative, and S̄, σ² as exponential moving " +
      "averages (τ_mean 600 s, τ_var 20 s). Inhibitory plasticity: inhibitory STDP of Vogels et " +
      "al. 2011 on I→E synapses, target 10 Hz. STDP sign: Δt = t_post − t_pre; Δt > 0 usually " +
      "potentiates.",
    graph: "Left, three panels: selectivity for P1 (solid) and P2 (hatched), excitatory firing " +
      "rate (log scale), dimensionality; bars are means, dots seeds. Right: our STDP window, " +
      `x-axis Δt, y-axis weight change; its peak, at ${STDPN.peakMs} ms, stays just below zero.`,
    optional: `The STDP simulation is deterministic: the ${STDPN.nSeeds} seeds give identical ` +
      `curves, so it counts as one run. Criteria table: backup ${bref("spiking")}. Readout and ` +
      `selectivity histogram: backup ${bref("spiking")}. Frequency and initial-mean panels: ` +
      `backup ${bref("stdpFreq")}.`,
  });
  hero(s, path.join(SPIKING_FIGURES, "spiking_talk.png"), "our Fig 5 spiking summary",
    { x: 0.4, y: 1.2, w: 9.1, h: 3.55 });
  hero(s, path.join(D.STDP, "fig6a_stdp_window.png"), "our Fig 6a STDP window",
    { x: 9.6, y: 1.2, w: 3.35, h: 3.55 });
  statements(s, [
    "P1, P2: slow input signals; controls: the same, shuffled in time",
    "Mean and variance tracked online; inhibitory plasticity replaces decorrelation",
  ], { x: 0.6, y: 4.95, w: 6.3, h: 1.6 }, 17);
  statements(s, [
    "STDP: frequency dependence ✓  ·  metaplasticity ✓",
    `Timing window at the default ${STDPN.s1Mean} Hz ✗: both orders depress`,
  ], { x: 7.1, y: 4.95, w: 5.8, h: 1.6 }, 17);
  takeaway(s, [
    { text: "Spiking network: ", options: { color: D.LPL, bold: true } },
    { text: `${SPK.supported} of ${SPK.total} criteria, ${SPK.nSeeds} seeds   ·   ` },
    { text: `STDP window at ${STDPN.s1Mean} Hz: not reproduced`, options: { color: D.MISMATCH, bold: true } },
  ]);
}

function phaseSlice() {
  const hebbianLow = Math.min(...PHASE.sliceHebbian);
  const hebbianHigh = Math.max(...PHASE.sliceHebbian);
  const s = content(D.SEC_C, "Extension: the causal weight change flips sign between 15 and 20 Hz", {
    speaker: "N", time: "1:15",
    say: "Why does the window fail? Our reading follows from Hatem's BCM threshold. The " +
      "threshold sits at the neuron's estimate of its own mean rate. If that estimate starts " +
      "high, even causal pairing leaves the neuron below it, and the synapse weakens. We ran no " +
      `new simulations here. We took the authors' own sweep, ${PHASE.cells} settings, and ` +
      "sorted each by the sign of the weight change. The x-axis is the initial estimate of the " +
      "mean rate; the y-axis, the weight change. The solid line is causal pairing, pre before " +
      "post. It falls as the initial estimate rises, and crosses zero between " +
      `${PHASE.lastPositive} and ${PHASE.firstNegative} hertz. In the green region we get the ` +
      "textbook window: causal strengthens, anti-causal weakens. The dashed line, anti-causal " +
      `pairing, stays negative over most of the range. The default, ${STDPN.s1Mean} hertz, ` +
      "sits just past the crossing. It's the same mechanism as the metaplasticity effect that " +
      "did replicate. This reading is post hoc, and we haven't tested it directly.",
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
    { text: "Slide 6's threshold: ", options: { color: D.HEBB, bold: true } },
    { text: "higher initial rate → higher Θ → causal pairing depresses (post hoc, untested)" },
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
  const s = content(D.SEC_D, "The core claims reproduce; three results diverge in part", {
    speaker: "N", time: "1:05",
    say: "To sum up. What reproduced: the single neuron picks the slow feature, the deep " +
      `network matches all four rows of Table 1 within ${TABLE1_TOLERANCE} points, and the ` +
      `spiking network meets all ${SPK.total} criteria. What diverged in part: first, dimensionality. ` +
      "The paper's published figure gives LPL's last layer a lower dimensionality than the " +
      "network without the predictive term; we measure the opposite, and so does the authors' " +
      "own notebook. Second, the STDP window fails at the default setting, which our map " +
      "explains only after the fact. Third, the swap effect appears only with the authors' " +
      "protocol, post hoc, at about half the size. The smaller studies on MNIST, STL-10 and 3D " +
      "Shapes are in backup. In short, the core claims hold, and we've shown where they only partly do.",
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
  summaryColumn(s, 1, "Diverged in part", D.MISMATCH, [
    ["Dimensionality", `ours ${N.prLpl.mean.toFixed(0)}, paper ≈ ${PAPER.dimLpl}; the authors' notebook agrees with us`],
    ["STDP window", `not reproduced at ${STDPN.s1Mean} Hz; the threshold explains it, post hoc`],
    ["Swap", "about half the paper's drop, with the authors' protocol (post hoc)"],
  ]);
  summaryColumn(s, 2, "In backup", D.MUTED, [
    ["MNIST", "sound"],
    ["STL-10, 3D Shapes", "exploratory, modified protocols"],
    [`B1–${bref("methods")}`, "derivations, every table, protocol and difference"],
  ]);
}

function conclusion() {
  const s = content(D.SEC_D, "Take-home messages", {
    speaker: "N", time: "0:40",
    say: "Three take-home messages. First, one local rule that combines prediction with Hebbian " +
      "plasticity learns invariant features without labels, and the paper's core results " +
      "held up when we rebuilt them from scratch. Second, the two terms split the work: " +
      "prediction decides what a neuron codes, and the Hebbian term keeps it active. Third, " +
      "read as a sliding " +
      "threshold, the rule links slowness learning to BCM, STDP and metaplasticity. One " +
      "limitation: augmentations still stand in for real time.",
    next: "Thank you, we're happy to take questions.",
    optional: "If asked what we would do next: test the threshold hypothesis directly in the " +
      "spiking simulator; train on real video instead of augmentations. Evidence that temporal " +
      `order matters: in our MNIST test (backup ${bref("mnist")}), LPL follows whichever factor ` +
      "stays constant over time, while Oja and Pred. off follow the largest variance.",
  });
  statements(s, [
    "1   A local rule, predictive + Hebbian, learns invariant features without labels",
    "2   Prediction decides what a neuron codes; the Hebbian term keeps it active",
    "3   Its sliding threshold links slowness learning to BCM and STDP",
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
