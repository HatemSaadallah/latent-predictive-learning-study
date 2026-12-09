// Section C (our reproduction), section D (wrap-up), backup slides and references.
// Every number of ours comes from build_deck's loaders (recorded CSVs and run configs); the
// paper's values come from build_deck's PAPER. Main slides: one hero figure, one takeaway line.
"use strict";
const path = require("path");
const D = require("./build_deck");

const { pres, content, hero, takeaway, statements, bullets, addFitted, N, agg, pct, f2 } = D;
const { PAPER, TOYN, STDPN, SPIKES, SWAPS, swapAt } = D;
const pm = (a) => `${pct(a.mean)} ± ${pct(a.sd / Math.sqrt(a.n))}`;
const SUPERSCRIPT = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const sci = (v) => {
  const [mantissa, exponent] = v.toExponential(1).split("e");
  const sup = [...String(Number(exponent))].map((ch) => SUPERSCRIPT[ch]).join("");
  return `${mantissa} × 10${sup}`;
};
const TABLE_HEAD = { bold: true, color: D.INK, fill: { color: D.TABLE_HEAD_FILL } };
const tableCell = (text, extra = {}) => ({
  text, options: { fontFace: D.BODY, fontSize: 14, color: D.TABLE_TEXT, ...extra },
});
const GRID = { type: "solid", pt: 0.75, color: D.RULE };
// Alternating fills on the body rows of a table whose first row is the header.
function zebra(rows) {
  rows.slice(1).forEach((row, i) => {
    const fill = { color: D.TABLE_ROW_FILLS[i % 2] };
    row.forEach((cell) => {
      cell.options.fill = fill;
    });
  });
  return rows;
}
// Fig. 5 spiking network: the K1-K7 verdicts and the per-condition aggregates over seeds, as
// written by spiking_figures.py.
const SPIKING_FIGURES = path.join(__dirname, "..", "research", "experiments", "spiking", "figures");
function loadSpiking() {
  const verdicts = D.readCsv(path.join(SPIKING_FIGURES, "spiking_verdicts.csv"));
  const table = {};
  for (const row of D.readCsv(path.join(SPIKING_FIGURES, "spiking_aggregates.csv"))) {
    table[`${row.condition}|${row.metric}`] = row;
  }
  const at = (condition, metric) => {
    const row = table[`${condition}|${metric}`];
    if (!row) throw new Error(`no spiking aggregate ${condition} ${metric}`);
    return { mean: +row.mean, min: +row.min, max: +row.max, n: +row.n };
  };
  return {
    verdicts, at,
    supported: verdicts.filter((row) => row.supported === "True").length,
    total: verdicts.length,
    nSeeds: at("lpl", "selectivity/p1_median").n,
  };
}
const SPK = loadSpiking();
// The spiking slides say every run finished and every criterion held in every seed.
if (SPIKES.done !== SPIKES.planned || SPK.supported !== SPK.total) {
  throw new Error("Fig. 5 runs or K1-K7 verdicts changed: rewrite the spiking slides before building");
}

// The STDP slide's title and wording assume this pattern of verdicts and a depressing window.
if (STDPN.S1 !== "falsified" || STDPN.S2 !== "supported" || STDPN.S3 !== "supported" ||
  STDPN.causal >= 0 || STDPN.anticausal >= 0 ||
  !(STDPN.s3LowWindowMean > 0 && STDPN.s3HighWindowMean < 0)) {
  throw new Error("STDP verdicts changed: rewrite the STDP slide before building");
}
// The collapse and swap slides state these orderings; refuse to build if the data disagree.
if (!(N.prPred.mean < N.prLpl.mean)) throw new Error("collapse slide says Pred. off < LPL in dimensionality");
if (!(swapAt("stl10").mean > Number(PAPER.swapEnd))) throw new Error("swap slide says our drop is smaller than the paper's");

function whatWeReproduced() {
  const s = content(D.SEC_C, "Five experiments, retrained against pre-set criteria",
    "[0:45] Here's what we reproduced: three experiments in our own PyTorch code, and two with " +
    "the authors' released spiking simulator. The single neuron, the CIFAR-10 network trained " +
    "layer-locally for the paper's full budget, the swap experiment, the spiking network from " +
    "Figure 5, and the STDP protocol from Figure 6. Before any run, we wrote down the hypotheses " +
    "and the pass or fail cutoffs. Every reported readout comes from the one completed test " +
    "evaluation; six scores from an earlier, aborted CPU run were excluded. Where the paper's " +
    `text and its code disagree, we followed the code. All ${SPIKES.done} spiking runs finished.`);
  const muted = { color: D.MUTED };
  const rows = [
    ["Single neuron", "Fig. 2", `${TOYN.seeds} seeds`],
    ["CIFAR-10, layer-local", "ED Fig. 9", `${N.lpl.n} seeds`],
    ["Swap (CIFAR-10, STL-10)", "Fig. 4", `${swapAt("stl10").n} seeds`],
    ["Spiking network", "Fig. 5", `${SPK.nSeeds} seeds`],
    ["Spiking STDP", "Fig. 6", `${STDPN.nSeeds} seeds`],
  ].map(([name, figure, seeds]) => [
    { text: name, options: { fontFace: D.BODY, fontSize: 24, color: D.INK } },
    { text: figure, options: { fontFace: D.BODY, fontSize: 24, ...muted } },
    { text: seeds, options: { fontFace: D.BODY, fontSize: 24, ...muted } },
  ]);
  s.addTable(rows, { x: 0.6, y: 1.7, w: 12.1, colW: [6.6, 2.6, 2.9], rowH: 0.7,
    border: { type: "none" }, valign: "middle", margin: 0 });
  statements(s, [`Fig. 5 network: ${SPIKES.done}/${SPIKES.planned} runs, K1–K7 ` +
    `${SPK.supported} of ${SPK.total} supported in all ${SPK.nSeeds} seeds.`],
    { x: 0.6, y: 5.6, w: 12.1, h: 0.6 }, 20);
}

function mySingleNeuron() {
  const s = content(D.SEC_C, "Our LPL neuron stays selective at every noise level",
    "[0:50] Now our own results, starting again with the single neuron. This is our Figure 2b: " +
    `selectivity against noise, with ${TOYN.seeds} seeds per point, and the paper's digitized ` +
    `curve as hollow markers. LPL, in pink, stays between ${f2(TOYN.chiMin)} and ` +
    `${f2(TOYN.chiMax)} across ${Math.round(Math.log10(TOYN.sigmaMax / TOYN.sigmaMin))} orders ` +
    "of magnitude of noise. The Hebbian-only rule and Oja drop near zero above sigma y of about " +
    "one, where the variance of y passes that of x, right on top of the paper's squares. One LPL " +
    "seed dips at a high noise level, which the paper doesn't show. Otherwise, this panel " +
    "reproduces the paper's figure almost point for point. That's the first check passed.");
  hero(s, path.join(D.TOY, "fig2b_selectivity_vs_noise.png"), "our Fig 2b");
  takeaway(s, [
    { text: `LPL χ ${f2(TOYN.chiMin)}–${f2(TOYN.chiMax)} at every σ_y`, options: { color: D.LPL, bold: true } },
    { text: ` (paper ≈ ${PAPER.chi})  ·  Hebbian-only rules flip near σ_y ≈ 1` },
  ]);
}

function mySingleNeuronCollapse() {
  const s = content(D.SEC_C, "Without the Hebbian term, the neuron goes silent",
    `[0:40] Figure 2c, at sigma y equal to one. LPL's activity settles at ${f2(TOYN.actLpl)}. ` +
    "Hebbian-only stays active. Predictive-only collapses towards zero, ending at about " +
    `${sci(TOYN.actHebbOff)} after ${TOYN.lastStep} steps. So without the Hebbian term, the ` +
    "neuron simply switches itself off. Every pre-registered single-neuron hypothesis held, " +
    "including the crossover sweep, which is in the backup slides. One lesson for us: the " +
    "selectivity measure is scale-free, so the collapsed neuron still scores well on " +
    "selectivity. You have to look at activity to see the collapse. That's why we always report " +
    "both.");
  hero(s, path.join(D.TOY, "fig2c_activity_over_training.png"), "our Fig 2c");
  takeaway(s, [
    { text: `Predictive-only activity → ${sci(TOYN.actHebbOff)}`, options: { color: D.PRED, bold: true } },
    { text: ` (LPL ${f2(TOYN.actLpl)}): collapse shows in activity, not in selectivity` },
  ]);
}

const blockMeans = (condition) => [1, 2, 3, 4, 5, 6, 7, 8]
  .map((b) => agg("test/probe_acc", condition, b).mean);

function myReadout() {
  const predMeans = blockMeans("pred_off");
  const predPeak = Math.max(...predMeans);
  const decMeans = blockMeans("decorr_off");
  const lplSem = (100 * N.lpl.sd) / Math.sqrt(N.lpl.n);
  const gap = Math.abs(100 * N.lpl.mean - Number(PAPER.lpl));
  const inside = gap <= 2 * Math.hypot(lplSem, Number(PAPER.lplSem)) ? "inside" : "outside";
  const s = content(D.SEC_C, `Layer-local LPL reaches ${pct(N.lpl.mean)} % on CIFAR-10, on the paper's curve`,
    "[1:30] This is the main result of our reproduction: test-set linear readout at every layer, " +
    `with ${N.lpl.n} seeds per condition. The dots are individual seeds. Pink is LPL, and the ` +
    "hollow circles are the paper's digitized values, which lie right on our curve. At the last " +
    `layer, LPL reaches ${pct(N.lpl.mean)} percent, against the paper's ${PAPER.lpl}, and that ` +
    `difference is ${inside} the seed noise. It rises from ${pct(blockMeans("lpl")[0])} percent ` +
    "at the first block and flattens out in the deeper blocks. So the headline number " +
    "reproduces. The ablations separate cleanly. Without the predictive term, in orange, readout " +
    `peaks at block ${predMeans.indexOf(predPeak) + 1}, at ${pct(predPeak)} percent, and then ` +
    `falls to ${pct(N.pred.mean)} percent, below pixels, which is the paper's shape. Shuffled ` +
    "pairs, dashed purple, end at pixel level, so without real pairs, depth buys nothing. " +
    `Without decorrelation, in green, readout stays between ${pct(Math.min(...decMeans))} and ` +
    `${pct(Math.max(...decMeans))} percent across blocks. Without the Hebbian term, it's at ` +
    "chance in every layer. That's complete collapse, which we'll look at next. Supervised " +
    `layer-local training is the ceiling, at ${pct(N.sup.mean)} percent, against the paper's ` +
    `${PAPER.sup}. Pixels give ${pct(N.pix.mean)}, against the paper's ${PAPER.pix}. The full ` +
    "test-set table, next to the paper's, is in the backup slides.");
  hero(s, path.join(D.CONV, "readout_by_layer.png"), "our readout by layer");
  takeaway(s, [
    { text: `LPL ${pct(N.lpl.mean)} %`, options: { color: D.LPL, bold: true } },
    { text: ` (paper ${PAPER.lpl} %)   ·   supervised ${pct(N.sup.mean)} %   ·   pixels ${pct(N.pix.mean)} %` },
  ]);
}

function collapse() {
  const lplAct = (b) => agg("test/mean_act", "lpl", b).mean;
  const hebbAct = (b) => agg("test/mean_act", "hebb_off", b).mean;
  const s = content(D.SEC_C, "Two ablations collapse; predictive-off keeps high dimensionality",
    "[1:15] Why do the ablations fail? On the left is the dimensionality of the last layer, " +
    `measured as the participation ratio. Without decorrelation it's ${N.prDec.mean.toFixed(1)}: ` +
    "every unit codes the same direction. That's dimensional collapse, even though activity is " +
    "still high. Without the Hebbian term, in the middle panel, last-layer activity is " +
    `${Math.round(lplAct(8) / hebbAct(8))} times lower than LPL's, and ` +
    `${pct(agg("test/dead_frac", "hebb_off", 8).mean)} percent of the units are dead. The rest ` +
    "no longer vary across images, so the dimensionality isn't even defined. That's complete " +
    `collapse. Two things did not match the paper. Our LPL dimensionality is ${N.prLpl.mean.toFixed(0)}, ` +
    `while the paper reads about ${PAPER.dimLpl}, so Pred. off, at ${N.prPred.mean.toFixed(0)}, ` +
    "ends up below LPL rather than above it. We measured it exactly as the paper's code does, on " +
    "the test images in batches of 256, and the gap stays. And block 1 of Hebb. off keeps " +
    `${pct(hebbAct(1) / lplAct(1))} percent of LPL's activity, which fails the strict cutoff ` +
    "we'd written down. We report both as failed predictions, rather than adjusting the cutoffs.");
  hero(s, path.join(D.CONV, "collapse_diagnostics.png"), "our collapse diagnostics");
  takeaway(s, [
    { text: "Matches: ", options: { color: D.DECORR, bold: true } },
    { text: `Decorr. off → ${N.prDec.mean.toFixed(1)} dimension, Hebb. off → silent.   ` },
    { text: "Mismatch: ", options: { color: D.MISMATCH, bold: true } },
    { text: `LPL dimensionality ${N.prLpl.mean.toFixed(0)}, paper ≈ ${PAPER.dimLpl}` },
  ]);
}

function mySwap() {
  const planned = swapAt("planned");
  const s = content(D.SEC_C, "The swap effect appears only with the authors' protocol, post hoc",
    `[0:50] Our swap experiment, with ${planned.n} seeds and criteria fixed in advance. As ` +
    "pre-registered, on CIFAR-10, with the added layer trained the way we read the Methods, " +
    `selectivity at the swap position ended at ${f2(planned.mean)}, so ${D.SWAP_PLANNED_FAILED} ` +
    "were falsified. That failure stands. The authors' own notebook trains that added layer " +
    "differently. Ported over, it meets every criterion in every seed: " +
    `${f2(swapAt("notebook").mean)} on the same CIFAR-10 networks, and ${f2(swapAt("stl10").mean)} ` +
    "on STL-10, which is what you see here. Without the predictive term, swap selectivity stays " +
    `at ${f2(SWAPS.stl10("pred_off", "selectivity_end/swap").mean)}. But both successful runs are ` +
    "post hoc, and the drop is smaller than the paper's, whose selectivity ends at about " +
    `${PAPER.swapEnd} of its start, a drop of about ${(1 - Number(PAPER.swapEnd)).toFixed(1)}.`);
  hero(s, path.join(D.SWAP_STL10_DIR, "swap_selectivity.png"),
    "our swap figure, STL-10, authors' notebook protocol");
  takeaway(s, [
    { text: "Pre-registered: ", options: { color: D.MISMATCH, bold: true } },
    { text: `${f2(planned.mean)}, ${D.SWAP_PLANNED_FAILED} falsified   ·   ` },
    { text: "Authors' protocol, STL-10: ", options: { color: D.LPL, bold: true } },
    { text: `${f2(swapAt("stl10").mean)}   ·   paper ≈ ${PAPER.swapEnd}` },
  ]);
}

function mySpikingStdp() {
  const caveat = STDPN.identical
    ? `The ${STDPN.nSeeds} STDP seeds give identical curves, so treat that as one run.`
    : `S2 holds in ${STDPN.s2Seeds} of ${STDPN.nSeeds} STDP seeds.`;
  const signed = (v) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(3)}`;
  const lplRate = SPK.at("lpl", "rate/exc_mean").mean;
  const rateRatio = Math.round(SPK.at("inhib_off", "rate/exc_mean").mean / lplRate);
  const s = content(D.SEC_C, "Fig. 5 network reproduces; the STDP window does not",
    "[1:10] Both spiking experiments use the authors' simulator. First, the Figure 5 network: " +
    `${SPK.total} pre-registered criteria, all supported in each of the ${SPK.nSeeds} seeds. ` +
    "LPL's weights prefer the slow signals over their shuffled copies, with a median selectivity " +
    `of ${f2(SPK.at("lpl", "selectivity/p1_median").mean)} and ` +
    `${f2(SPK.at("lpl", "selectivity/p2_median").mean)}. Without the Hebbian term the network ` +
    `falls silent, at ${SPK.at("hebb_off", "rate/exc_mean").mean.toFixed(3)} hertz, and without ` +
    `inhibition it fires ${rateRatio} times faster, with a lower dimensionality. Backup B5 has ` +
    "the panels. Second, the STDP protocol from Figure 6: one synapse, pre and post spikes " +
    "paired at a fixed offset. Frequency dependence, S2, holds: low pairing rates give " +
    "timing-dependent changes, high rates potentiate both orders. Metaplasticity, S3, holds " +
    "too: a higher initial mean shifts the window-mean change from " +
    `${signed(STDPN.s3LowWindowMean)} to ${signed(STDPN.s3HighWindowMean)}. But the window ` +
    `itself, S1, is falsified. At our pre-registered initial mean of ${STDPN.s1Mean}, both bands ` +
    `are depression, and the peak sits at ${STDPN.peakMs} milliseconds. ${caveat}`);
  hero(s, path.join(D.STDP, "fig6a_stdp_window.png"), "our Fig 6a STDP window", D.HERO_LEFT);
  hero(s, path.join(D.STDP, "fig6_initial_mean.png"), "our Fig 6 initial-mean dependence", D.HERO_RIGHT);
  takeaway(s, [
    { text: "Fig. 5 ✓ ", options: { color: D.LPL, bold: true } },
    { text: `K1–K7 ${SPK.supported}/${SPK.total}, ${SPK.nSeeds} seeds   ·   ` },
    { text: "Fig. 6 ✓ ", options: { color: D.LPL, bold: true } },
    { text: "frequency, metaplasticity   ·   " },
    { text: "✗ ", options: { color: D.MISMATCH, bold: true } },
    { text: `window, peak ${STDPN.peakMs} ms` },
  ]);
}

function limitations() {
  const s = content(D.SEC_D, "Evidence is weakest where time and biology enter",
    "[0:45] Where is the evidence weakest? First, in the paper, augmented image pairs stand in " +
    "for time. A video stream would be the stronger test. Second, the swap experiment, our " +
    "closest link to biology, meets its criteria only post hoc, with a smaller drop than the " +
    "paper's. Third, our LPL dimensionality disagrees with the published figure, though it " +
    "matches the output saved in the authors' notebook. Fourth, the STDP window doesn't " +
    "reproduce, and the Figure 5 cutoffs are our own. Beyond that, layer-local LPL " +
    `sits ${(Number(PAPER.endToEnd) - Number(PAPER.lpl)).toFixed(0)} points below end-to-end ` +
    "training, and decorrelation needs a whole layer's covariance, so it isn't synapse-local.");
  statements(s, [
    "Augmentations stand in for time: no video test.",
    "Swap: post hoc only, smaller than the paper's.",
    `Dimensionality: LPL ${N.prLpl.mean.toFixed(0)}, paper ≈ ${PAPER.dimLpl}.`,
    "STDP window not reproduced; Fig. 5 cutoffs are our own.",
  ], { x: 0.6, y: 1.8, w: 12.1, h: 4.8 }, 24);
}

function takeaways() {
  const s = content(D.SEC_D, "Each term prevents one failure; together they learn without labels",
    "[1:00] Three takeaways, one per term. The predictive term makes neurons slow, and that's " +
    "what makes them invariant: without it, readout falls below pixels. The Hebbian term, scaled " +
    "by one over the variance, prevents complete collapse. And decorrelation prevents " +
    "dimensional collapse. Together, applied layer by layer without backprop, they " +
    `learn features that a linear readout classifies at about ${Math.round(100 * N.lpl.mean)} ` +
    "percent on CIFAR-10. Our reproduction confirms the paper's readout numbers and ablations, " +
    `${pct(N.lpl.mean)} against ${PAPER.lpl}, and the single-neuron results fully. The spiking ` +
    `network passes all ${SPK.total} of its criteria, and the synapse reproduces the frequency ` +
    "and metaplasticity effects. It doesn't confirm the dimensionality ordering, or the STDP " +
    "window. The swap experiment failed as we pre-registered it, and meets its criteria post " +
    "hoc with the authors' protocol, on CIFAR-10 and on STL-10. Thank you, we're happy to take " +
    "questions.");
  hero(s, path.join(D.ASSETS, "schematics", "lpl_rule_takeaways.png"), "takeaways schematic");
  takeaway(s, [
    { text: "Reproduced: ", options: { color: D.LPL, bold: true } },
    { text: `single neuron, readout (${pct(N.lpl.mean)} vs ${PAPER.lpl} %), ablations, Fig. 5   ·   ` },
    { text: "Not: ", options: { color: D.MISMATCH, bold: true } },
    { text: "dimensionality, STDP window" },
  ]);
}

// ---------- backup ----------
function backupCrossover() {
  const s = content(D.SEC_X, "B1 · With crossovers, LPL follows whichever feature is predictable",
    "Backup. Left, ED Fig. 8a: with crossover transitions, LPL stays selective over most of the " +
    "noise range and partly loses it at the highest noise, as in the paper. Right, ED Fig. 8b: " +
    "sweeping the crossover probability, LPL tracks x until x stops being the more predictable " +
    "feature.");
  addFitted(s, path.join(D.TOY, "ed8a_selectivity_vs_noise_crossover.png"), D.HERO_LEFT, "our ED 8a");
  addFitted(s, path.join(D.TOY, "ed8b_selectivity_vs_crossover.png"), D.HERO_RIGHT, "our ED 8b");
}

function backupTestTable() {
  const s = content(D.SEC_X, "B2 · Last-layer test readout, condition by condition, next to the paper",
    "Backup. The completed test evaluation, last layer, next to the paper. Source: runs/test-eval " +
    "(seeds 0–2) and runs/test-eval-s3 (seed 3), aggregated in convnet_aggregates.csv; the six " +
    "scores of the aborted CPU evaluation in runs/test-eval-aborted are excluded. Paper: " +
    "Table 1 and Table S1; the ablation values are read off ED Fig. 9a–b by eye.");
  const rows = [[tableCell("Condition (last layer)", TABLE_HEAD),
    tableCell(`Ours, % (mean ± s.e.m., n = ${N.lpl.n})`, TABLE_HEAD), tableCell("Paper, %", TABLE_HEAD)]];
  const lines = [
    ["LPL", N.lpl, `${PAPER.lpl} ± ${PAPER.lplSem}`, true],
    ["Supervised (layer-local)", N.sup, `${PAPER.sup} ± ${PAPER.supSem}`],
    ["Pixels", N.pix, PAPER.pix],
    ["LPL shuffled", N.shuf, `≈ ${PAPER.shuf} (ED 9b)`],
    ["Pred. off", N.pred, `≈ ${PAPER.pred} (ED 9a)`],
    ["Decorr. off", N.dec, `≈ ${PAPER.dec} (ED 9a)`],
    ["Hebb. off", N.hebb, `≈ ${PAPER.hebb}, chance`],
  ];
  for (const [name, a, paper, bold] of lines) {
    const extra = bold ? { bold: true, color: D.LPL } : {};
    rows.push([tableCell(name, extra), tableCell(pm(a), extra), tableCell(paper)]);
  }
  s.addTable(zebra(rows), { x: 0.6, y: 1.5, w: 12.1, colW: [4.4, 4.2, 3.5], border: GRID, rowH: 0.55,
    valign: "middle" });
}

function swapRow(label, status, get, verdict, extra = {}) {
  const sel = (rule, curve) => {
    const a = get(rule, `selectivity_end/${curve}`);
    // A third decimal where two would print the s.e.m. as 0.00.
    const sem = a.sem < 0.005 ? a.sem.toFixed(3) : f2(a.sem);
    return `${f2(a.mean)} ± ${sem}`;
  };
  const cell = (text) => tableCell(text, { fontSize: 13, ...extra });
  return [cell(label), cell(status), cell(sel("lpl", "swap")), cell(sel("lpl", "nonswap")),
    cell(sel("lpl", "control")), cell(sel("pred_off", "swap")), cell(verdict)];
}

function backupSwapTable() {
  const s = content(D.SEC_X, "B3 · Only the authors' notebook protocol meets W1–W4",
    "Backup. The three swap runs next to the paper, read from the recorded CSVs in swap/figures. " +
    "Cutoffs are in the header. The pre-registered verdict stands.");
  const head = (text) => tableCell(text, { ...TABLE_HEAD, fontSize: 13 });
  const paper = (text) => tableCell(text, { fontSize: 13, color: D.MUTED });
  const rows = [
    [head(`Run (mean ± s.e.m., n = ${swapAt("planned").n})`), head("Status"), head("Swap (≤ 0.8)"),
      head("Non-swap (≥ 0.9)"), head("Control (≥ 0.9)"), head("Pred. off, swap"), head("W1–W4")],
    swapRow("CIFAR-10, our reading of the Methods", "pre-registered", SWAPS.planned,
      `${D.SWAP_PLANNED_FAILED} falsified`, { color: D.MISMATCH }),
    swapRow("CIFAR-10, authors' notebook protocol", "post hoc", SWAPS.notebook, "all met"),
    swapRow("STL-10, authors' notebook protocol", "post hoc", SWAPS.stl10, "all met",
      { bold: true, color: D.LPL }),
    [paper("Paper, STL-10 (Fig. 4b, by eye)"), paper(""), paper(`≈ ${PAPER.swapEnd}`),
      paper(`≈ ${PAPER.swapNonswap}`), paper(`≈ ${PAPER.swapControl}`), paper("not in the paper"), paper("")],
  ];
  s.addTable(zebra(rows), { x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 1.5, 1.6, 1.6, 1.6, 1.4, 1.1],
    border: GRID, rowH: 0.5, valign: "middle" });
  bullets(s, [
    `Highest seed at the swap position: ${f2(swapAt("planned").max)} (pre-registered), ` +
      `${f2(swapAt("notebook").max)} (CIFAR-10, notebook), ${f2(swapAt("stl10").max)} (STL-10)`,
    `Post hoc, Methods protocol with 100 / 400 dense epochs: ${f2(swapAt("dense100").mean)} / ` +
      `${f2(swapAt("dense400").mean)}`,
  ], { x: 0.6, y: 4.6, w: 12.1, h: 1.5 }, 16);
}

function backupStdp() {
  const s = content(D.SEC_X, "B4 · The STDP window turns positive at lower initial means",
    "Backup. Left: frequency dependence at the pre-registered initial mean, for plus and minus " +
    "10 ms pairings; this is criterion S2. Right: windows across initial variances and initial " +
    "means, as in ED Fig. 7. At the pre-registered variance, low initial means give a positive " +
    "causal peak; at the pre-registered mean the peak stays just below zero, which is why S1 " +
    "fails. The overlapping line labels on the left panel are a plotting defect, not data.");
  addFitted(s, path.join(D.STDP, "fig6_frequency.png"), { x: 0.4, y: 1.3, w: 4.6, h: 5.4 }, "our Fig 6 frequency");
  addFitted(s, path.join(D.STDP, "ed7_sigma2_windows.png"), { x: 5.1, y: 1.3, w: 7.9, h: 5.4 }, "our ED 7 windows");
}

const range = (a, digits = 2) => `${a.min.toFixed(digits)}–${a.max.toFixed(digits)}`;

// Pre-registered cutoffs (reproduction-plan.md §2.4) beside the measured min–max over seeds.
function spikingCriteriaRows() {
  const a = SPK.at;
  const ablatedMax = Math.max(...["pred_off", "hebb_off", "inhib_fixed"].flatMap((c) =>
    ["p1", "p2"].map((p) => a(c, `selectivity/${p}_median`).max)));
  const activeRates = ["lpl", "pred_off", "inhib_fixed"].map((c) => a(c, "rate/exc_mean"));
  const controlMax = Math.max(a("lpl", "r2/p1_control").max, a("lpl", "r2/p2_control").max);
  const pr = (c) => a(c, "participation_ratio").mean.toFixed(1);
  return [
    ["K1", "LPL selectivity ≥ 0.2, P1 and P2",
      `P1 ${range(a("lpl", "selectivity/p1_median"))}, P2 ${range(a("lpl", "selectivity/p2_median"))}`],
    ["K2", "Pred. off, Hebb. off, Inhib. fixed ≤ ½ LPL's", `all six at most ${f2(ablatedMax)}`],
    ["K3", "Hebb. off < 1 Hz; the others 1–50 Hz",
      `Hebb. off ≤ ${a("hebb_off", "rate/exc_mean").max.toFixed(3)} Hz; others ` +
      `${Math.min(...activeRates.map((r) => r.min)).toFixed(1)}–${Math.max(...activeRates.map((r) => r.max)).toFixed(1)} Hz`],
    ["K4", "Inhib. off rate ≥ 3 × LPL's",
      `${range(a("inhib_off", "rate/exc_mean"), 1)} Hz vs LPL ${range(a("lpl", "rate/exc_mean"), 1)} Hz`],
    ["K5", "PR: Inhib. off ≤ ½ LPL's, Inhib. fixed ≥ ½",
      `mean PR: LPL ${pr("lpl")}, Inhib. off ${pr("inhib_off")}, Inhib. fixed ${pr("inhib_fixed")}`],
    ["K6", "LPL R² ≥ 0.3 and ≥ its control's + 0.2",
      `P1 ≥ ${f2(a("lpl", "r2/p1").min)}, P2 ≥ ${f2(a("lpl", "r2/p2").min)}; controls ≤ ${f2(controlMax)}`],
    ["K7", "selective fraction: LPL > Inhib. off",
      `LPL ${range(a("lpl", "selective_fraction"))} vs Inhib. off ${range(a("inhib_off", "selective_fraction"))}`],
  ];
}

function backupSpiking() {
  const s = content(D.SEC_X, `B5 · Fig. 5 network: K1–K7 hold in all ${SPK.nSeeds} seeds`,
    "Backup. Our Fig. 5d–h from the 20 runs with the authors' simulator, last 100 s of 100 000 s; " +
    "bars are means, dots the seeds 123 to 126. The table gives each pre-registered cutoff and " +
    "the range over seeds, read from spiking_aggregates.csv; verdicts from spiking_verdicts.csv. " +
    "The cutoffs are our reading of a qualitative figure, written before any simulation, and the " +
    "researcher has not reviewed them. Seed 123, the paper's only seed, sits inside the others' " +
    "range on selectivity and rates.");
  addFitted(s, path.join(SPIKING_FIGURES, "spiking_summary.png"), { x: 0.4, y: 1.2, w: 12.53, h: 3.1 },
    "our Fig 5d-h spiking summary");
  const verdictOf = Object.fromEntries(SPK.verdicts.map((row) => [row.criterion, row.supported === "True"]));
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 12, ...extra });
  const rows = [[cell("ID", TABLE_HEAD), cell("Cutoff, every seed", TABLE_HEAD),
    cell(`Measured, range over ${SPK.nSeeds} seeds`, TABLE_HEAD), cell("Verdict", TABLE_HEAD)]];
  for (const [id, cutoff, measured] of spikingCriteriaRows()) {
    const ok = verdictOf[id];
    rows.push([cell(id), cell(cutoff), cell(measured),
      cell(ok ? "supported" : "falsified", { bold: true, color: ok ? D.LPL : D.MISMATCH })]);
  }
  s.addTable(zebra(rows), { x: 0.6, y: 4.45, w: 12.1, colW: [0.6, 4.4, 5.6, 1.5], border: GRID,
    rowH: 0.3, valign: "middle" });
}

function backupTraining() {
  const s = content(D.SEC_X, "B6 · Training curves: LPL is still rising slowly at epoch 800",
    // Epoch-level values are in results.md §2.6; they are not in a recorded CSV, so not quoted here.
    "Backup. Block-8 readout during training, on the validation split only. Supervised rises " +
    "fastest and keeps improving slowly to the end. LPL climbs through the whole run and is " +
    "still rising slowly at the last epoch, so a longer run might add a little. Pred. off peaks " +
    "early and then falls; Hebb. off collapses immediately.");
  addFitted(s, path.join(D.CONV, "training_curves.png"), D.HERO, "training curves");
}

function backupDifferences() {
  const s = content(D.SEC_X, "B7 · Where text and code differ, we followed the code",
    "Backup. The differences between the methods section and the official code that matter, " +
    "and which one we followed. The published numbers come from the code, so we followed the " +
    "code, except where it scores the test set during training. The last row is the swap " +
    "experiment: we wrote its protocol from the methods before finding the notebook.");
  const rows = [
    [tableCell("Topic", TABLE_HEAD), tableCell("Paper", TABLE_HEAD), tableCell("Code", TABLE_HEAD), tableCell("Ours", TABLE_HEAD)],
    [tableCell("Predictive term"), tableCell("stop-gradient on the past"), tableCell("symmetric MSE, both views"), tableCell("code (toy keeps SG)")],
    [tableCell("Decorrelation"), tableCell("Eq. 6/7 (wrong, erratum)"), tableCell("mean squared off-diagonal cov."), tableCell("code / erratum")],
    [tableCell("Variance ε"), tableCell("1e-6"), tableCell("1e-4 (net), 1e-8 (toy)"), tableCell("code")],
    [tableCell("Learning rate"), tableCell("cosine to 0"), tableCell("10-epoch warmup, cosine to 1e-6"), tableCell("code")],
    [tableCell("Online probe"), tableCell("–"), tableCell("scored on the test set each epoch"), tableCell("validation split only")],
    [tableCell("Pixel line, ED 9a"), tableCell(`≈ ${PAPER.pix}`), tableCell("notebook hard-codes 0.32 (STL-10)"), tableCell(`measured: ${pct(N.pix.mean)} %`)],
    [tableCell("Swap, dense layer (Fig. 4)"), tableCell("10 epochs; optimiser not stated"), tableCell("notebook: Adam 1e-3, 128 per step, bias"), tableCell("planned: SGD 0.02, 1 024, no bias; post hoc: notebook")],
  ];
  s.addTable(zebra(rows), { x: 0.6, y: 1.4, w: 12.1, colW: [2.4, 3.0, 3.8, 2.9], border: GRID, rowH: 0.6,
    valign: "middle" });
}

function backupCompute() {
  const s = content(D.SEC_X, "B8 · Nothing was tuned: every hyperparameter is the paper's code value",
    "Backup. Setup, splits and compute. Hyperparameters are the paper's code values; nothing was " +
    "tuned. Every reported readout comes from the one completed test evaluation, at the end. An " +
    "earlier CPU evaluation was aborted after scoring six checkpoints; it is kept in " +
    "test-eval-aborted and none of its scores is used. The evaluation script refuses to " +
    "overwrite a record.");
  bullets(s, [
    "CIFAR-10: 40k / 10k train / validation split; readouts from the one completed test evaluation (6 aborted CPU scores excluded)",
    "VGG-11 conv stack (8 blocks, no BN, ~9.2 M parameters); loss on each block's global-average-pooled output; the unpooled feature map is detached before the next block",
    "Adam (0.9, 0.999), lr 1e-3, 10-epoch warmup, cosine to 1e-6; weight decay 1.5e-6; batch 1 024 pairs; 800 epochs",
    "λ_Hebb = 1, λ_decorr = 10, ε = 1e-4; SimCLR-style augmentations (crop, flip, jitter, grayscale, blur)",
    "Probe: logistic regression, Adam 1e-3, 20 epochs, batch 512, raw features; fitted on validation, scored on test",
    "Compute: conv seeds 0–2 on NVIDIA H200, seed 3 and the swap networks on an A100 MIG slice; toy on a laptop CPU; STDP and spiking runs on the HPC",
    "Seeds recorded for Python, NumPy, torch and loader workers in every run",
  ], { x: 0.6, y: 1.4, w: 12.1, h: 5.5 }, 16);
}

function references() {
  const s = content(D.SEC_X, "References",
    "References for the background slides. All paper figures are reproduced under CC BY 4.0.");
  const refs = [
    "Halvagal, M. S. & Zenke, F. (2023). The combination of Hebbian and predictive plasticity learns invariant object representations in deep sensory networks. Nat. Neurosci. 26, 1906–1915.",
    "DiCarlo, J. J. & Cox, D. D. (2007). Untangling invariant object recognition. Trends Cogn. Sci. 11, 333–341.",
    "Rust, N. C. & DiCarlo, J. J. (2010). Selectivity and tolerance both increase from V4 to IT. J. Neurosci. 30, 12978–12995.",
    "Hung, C. P. et al. (2005). Fast readout of object identity from macaque IT cortex. Science 310, 863–866.",
    "Yamins, D. L. K. et al. (2014). Performance-optimized hierarchical models predict neural responses in higher visual cortex. PNAS 111, 8619–8624.",
    "Földiák, P. (1991). Learning invariance from transformation sequences. Neural Comput. 3, 194–200.",
    "Wiskott, L. & Sejnowski, T. J. (2002). Slow feature analysis. Neural Comput. 14, 715–770.",
    "Li, N. & DiCarlo, J. J. (2008). Unsupervised natural experience rapidly alters invariant object representation in visual cortex. Science 321, 1502–1507.",
    "Oja, E. (1982). Simplified neuron model as a principal component analyzer. J. Math. Biol. 15, 267–273.",
    "Bienenstock, E. L., Cooper, L. N. & Munro, P. W. (1982). Theory for the development of neuron selectivity. J. Neurosci. 2, 32–48.",
    "Chen, T. et al. (2020). SimCLR. ICML 2020. · Bardes, A. et al. (2022). VICReg. ICLR 2022. · Jing, L. et al. (2022). Dimensional collapse in contrastive SSL. ICLR 2022.",
  ];
  bullets(s, refs, { x: 0.6, y: 1.3, w: 12.1, h: 5.6 }, 12);
}

module.exports = {
  addResultSlides() {
    for (const make of [whatWeReproduced, mySingleNeuron, mySingleNeuronCollapse, myReadout,
      collapse, mySwap, mySpikingStdp, limitations, takeaways, backupCrossover, backupTestTable,
      backupSwapTable, backupStdp, backupSpiking, backupTraining, backupDifferences, backupCompute,
      references]) {
      make();
    }
  },
};
