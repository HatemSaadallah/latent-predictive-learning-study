// Section C (my reproduction), section D (wrap-up), backup slides and references.
// Numbers come from build_deck's N (the recorded aggregates CSV) or results.md.
"use strict";
const fs = require("fs");
const path = require("path");
const D = require("./build_deck");

const { pres, content, bullets, card, stat, caption, addFitted, N, pct, agg } = D;
const pm = (a) => `${pct(a.mean)} ± ${pct(a.sd / Math.sqrt(a.n))}`;

const TABLE_HEAD = { bold: true, color: "FFFFFF", fill: { color: D.DARK } };
function tableCell(text, extra = {}) {
  return { text, options: { fontFace: D.BODY, fontSize: 14, color: D.INK, ...extra } };
}

function whatIReproduced() {
  const s = content(D.SEC_C, "My reproduction", "Two experiments as planned, and the swap experiment added later; all trained from scratch",
    "[1:00] I reproduced two experiments with my own PyTorch code, written against the paper " +
    "and its official repository. First, the single neuron: the full sigma_y grid and the " +
    "crossover sweep, three rules, ten seeds, three and a half thousand runs on a laptop. " +
    "Second, CIFAR-10 with the VGG-11 conv stack, layer-local, for the paper's 800 epochs: LPL, " +
    "three ablations, the shuffled control, a supervised ceiling, a random-init floor and " +
    "pixels, four seeds each. Training was monitored on a validation split; the published test " +
    "numbers come from one evaluation at the end. Hypotheses and cutoffs were written before " +
    "any run, and where text and code disagree I followed the code. Later I added the swap " +
    "experiment, on CIFAR-10 and STL-10, with its own criteria.");
  const rows = [
    [tableCell("Experiment", TABLE_HEAD), tableCell("Conditions", TABLE_HEAD),
      tableCell("Seeds", TABLE_HEAD), tableCell("Budget", TABLE_HEAD)],
    [tableCell("Single neuron\n(Fig. 2b–c, ED 8a–b)"),
      tableCell("LPL, Pred. off (Hebbian only), Hebb. off (predictive only), Oja"),
      tableCell("10"), tableCell("3 530 runs × 10 000 SGD steps, laptop CPU")],
    [tableCell("CIFAR-10 VGG-11,\nlayer-local (ED 9a–d)"),
      tableCell("LPL, Pred. off, Hebb. off, Decorr. off, LPL shuffled; supervised, random init, pixels"),
      tableCell("4"), tableCell("800 epochs (as the paper), batch 1 024 pairs, 24 runs: H200 (HF Jobs) and A100 (Bocconi HPC)")],
    [tableCell("Swap exposure (Fig. 4b–c),\nadded later"),
      tableCell("LPL, and Pred. off (not in the paper), on a bias-free VGG-11: CIFAR-10 as planned, STL-10 (the paper's data) post hoc"),
      tableCell("4"), tableCell("800-epoch pretraining, dense layer, 400 swap exposures; A100 (Bocconi HPC)")],
  ];
  s.addTable(rows, { x: 0.6, y: 1.75, w: 12.1, colW: [2.6, 4.6, 1.0, 3.9], border: { type: "solid",
    pt: 0.75, color: "D0D4D8" }, rowH: [0.45, 0.9, 0.9, 0.9], valign: "middle" });
  bullets(s, [
    "40k / 10k CIFAR-10 split; published test numbers come from one completed evaluation at the end, and the script refuses to overwrite a record",
    "Hypotheses and pass/fail cutoffs fixed before any run",
    "Same seeds (4) and error bars (s.e.m.) as the paper; activity and dimensionality on test images, as its code",
  ], { x: 0.6, y: 5.1, w: 12.1, h: 1.7 }, 15);
}

function mySingleNeuron() {
  const s = content(D.SEC_C, "My reproduction · single neuron", "My LPL neuron stays selective at every noise level; Hebbian-only rules flip",
    "[0:50] My Fig. 2b: selectivity against noise, ten seeds per point, with the paper's " +
    "digitized curve as hollow markers. LPL, in pink, stays between 0.70 and 0.74 across four " +
    "orders of magnitude of noise. The Hebbian-only rule and Oja drop to zero exactly where the " +
    "variance of y passes that of x, near sigma_y of 1, on top of the paper's squares. One LPL " +
    "seed dips at sigma_y 32, which the paper does not show.");
  addFitted(s, path.join(D.TOY, "fig2b_selectivity_vs_noise.png"), { x: 0.4, y: 1.6, w: 9.0, h: 5.3 },
    "my Fig 2b");
  card(s, { x: 9.6, y: 2.0, w: 3.2, h: 3.6 }, "As in the paper",
    "LPL χ ≥ 0.70 at every σ_y (paper ≈ 0.73)\n\nPred. off and Oja ≥ 0.72 below σ_y ≈ 0.75, ≈ 0.003 or lower above 1.3",
    D.LPL, "toy 2b card");
}

function mySingleNeuronCollapse() {
  const s = content(D.SEC_C, "My reproduction · single neuron", "Without the Hebbian term, the neuron goes silent",
    "[0:40] Fig. 2c at sigma_y = 1: LPL's activity settles at 3.43, the analytical fixed point; " +
    "Hebbian-only stays active; predictive-only collapses to zero within two thousand steps. All " +
    "five single-neuron hypotheses held, including the crossover sweep, which is in the backup. " +
    "One lesson: the selectivity measure is scale-free, so the collapsed neuron still scores " +
    "0.73 on the right. You have to look at activity to see collapse.");
  addFitted(s, path.join(D.TOY, "fig2c_activity_over_training.png"), { x: 0.4, y: 1.6, w: 12.5, h: 4.6 },
    "my Fig 2c");
  card(s, { x: 0.6, y: 6.0, w: 12.1, h: 0.85 }, "All five pre-registered single-neuron tests passed",
    "Predictive-only activity → 4·10⁻⁸ (LPL 3.43) · χ is scale-free: collapse shows only in activity",
    D.LPL, "toy verdict card");
}

const BLOCKS = [1, 2, 3, 4, 5, 6, 7, 8];
const blockMeans = (condition) => BLOCKS.map((b) => agg("test/probe_acc", condition, b).mean);

function myReadout() {
  const predMeans = blockMeans("pred_off");
  const predPeak = Math.max(...predMeans);
  const predPeakBlock = predMeans.indexOf(predPeak) + 1;
  const decMeans = blockMeans("decorr_off");
  const decRange = `${pct(Math.min(...decMeans))} to ${pct(Math.max(...decMeans))}`;
  const s = content(D.SEC_C, "My reproduction · CIFAR-10", `Layer-local LPL reaches ${pct(N.lpl.mean)} % on CIFAR-10, on top of the paper's curve`,
    `[1:30] This is the main result of my reproduction: test-set linear readout at every layer, ` +
    `four seeds per condition, dots are seeds. Pink is LPL, and the hollow circles are the ` +
    `paper's digitized values: they lie on my curve. At the last layer LPL reaches ` +
    `${pct(N.lpl.mean)} percent, against the paper's 59.4; the difference is inside the seed ` +
    `noise. It rises from 30 percent at block 1 to a plateau from block 4. The ablations ` +
    `separate cleanly. Without the predictive term, orange, readout peaks at block ` +
    `${predPeakBlock}, ${pct(predPeak)} percent, and then falls to ${pct(N.pred.mean)} percent, ` +
    `below pixels, the paper's shape. Shuffled pairs, dashed purple, end at pixel level. ` +
    `Without decorrelation, green, ${decRange} percent across blocks. Without the Hebbian term, chance at every layer. Supervised layer-local ` +
    `training is the ceiling at ${pct(N.sup.mean)}, the paper's 81.7. Pixels give ` +
    `${pct(N.pix.mean)}, the paper's 35.9.`);
  addFitted(s, path.join(D.CONV, "readout_by_layer.png"), { x: 0.4, y: 1.65, w: 8.9, h: 5.2 },
    "my readout by layer");
  stat(s, 9.6, 1.9, `${pct(N.lpl.mean)}%`, `LPL, last layer (± ${pct(N.lpl.sd / Math.sqrt(N.lpl.n))} s.e.m., n = 4)\npaper: 59.4 ± 0.4 (s.e.m., n = 4)`, D.LPL);
  stat(s, 9.6, 3.55, `${pct(N.sup.mean)}%`, "supervised, layer-local\npaper: 81.7 ± 0.2", "4D4D4D");
  stat(s, 9.6, 5.2, `${pct(N.pix.mean)}%`, "pixels\npaper: 35.9", D.MUTED);
}

function collapse() {
  const prL = N.prLpl.mean.toFixed(0);
  const prP = N.prPred.mean.toFixed(0);
  const s = content(D.SEC_C, "My reproduction · CIFAR-10", "Removing a term gives a specific failure: complete or dimensional collapse",
    `[1:15] Why the ablations fail. Left, the dimensionality of the last layer, the ` +
    `participation ratio. Without decorrelation it is ${N.prDec.mean.toFixed(1)}: every unit ` +
    `codes the same direction. That is dimensional collapse, and activity is still high. ` +
    `Without the Hebbian term, the middle panel: activity drops by three orders of magnitude ` +
    `from block 2 on, half the units are dead, and the rest no longer vary across images, so ` +
    `the dimensionality is undefined. That is complete collapse. Two things did not match the ` +
    `paper. My LPL dimensionality is ${prL}, the paper reads about 14.5, so Pred. off at ${prP} ` +
    `is below LPL rather than above it. I measured it exactly as the paper's code does, on ` +
    `the test images in batches of 256, and the gap stays. And block 1 of Hebb. off keeps 6 ` +
    `percent of LPL's activity, which fails the strict cutoff I had written down. I report ` +
    `both as failed predictions rather than adjusting the cutoffs.`);
  addFitted(s, path.join(D.CONV, "collapse_diagnostics.png"), { x: 0.4, y: 1.6, w: 12.5, h: 4.4 },
    "my collapse diagnostics");
  card(s, { x: 0.6, y: 6.0, w: 5.9, h: 0.85 }, "Matches the paper",
    "Decorr. off → 1 dimension; Hebb. off → silent, readout at chance", D.DECORR, "match card");
  card(s, { x: 6.8, y: 6.0, w: 5.9, h: 0.85 }, "Does not match",
    `LPL dimensionality ${prL} vs ≈ 14.5, so Pred. off (${prP}) < LPL`, D.HEBB, "mismatch card");
}

function testTable() {
  const s = content(D.SEC_C, "My reproduction · CIFAR-10", "Final test-set numbers next to the paper's",
    "[0:35] The final test evaluation, last layer, next to the paper. Every condition " +
    "lands within about one to two points of the paper's value, and the supervised and pixel " +
    "references agree to a few tenths of a point. Twelve of my fourteen pre-registered " +
    "pass/fail criteria held, and the descriptive comparison agrees; the two failures are the " +
    "collapse-size ones on the previous slide.");
  const rows = [
    [tableCell("Condition (last layer)", TABLE_HEAD), tableCell("Mine, % (mean ± s.e.m., n = 4)", TABLE_HEAD),
      tableCell("Mine, s.d.", TABLE_HEAD), tableCell("Paper, % (± s.e.m., n = 4)", TABLE_HEAD)],
  ];
  const lines = [
    ["LPL", N.lpl, "59.4 ± 0.4", true],
    ["Supervised (layer-local)", N.sup, "81.7 ± 0.2"],
    ["Pixels", N.pix, "35.9"],
    ["LPL shuffled", N.shuf, "≈ 36 (read off ED 9b)"],
    ["Pred. off", N.pred, "≈ 21 (read off ED 9a)"],
    ["Decorr. off", N.dec, "≈ 21 (read off ED 9a)"],
    ["Hebb. off", N.hebb, "≈ 10, chance"],
  ];
  for (const [name, a, paper, bold] of lines) {
    const extra = bold ? { bold: true, color: D.LPL } : {};
    rows.push([tableCell(name, extra), tableCell(pm(a), extra),
      tableCell(pct(a.sd)), tableCell(paper)]);
  }
  s.addTable(rows, { x: 0.6, y: 1.8, w: 12.1, colW: [3.6, 3.4, 1.8, 3.3],
    border: { type: "solid", pt: 0.75, color: "D0D4D8" }, rowH: 0.52, valign: "middle" });
  caption(s, "Source: runs/test-eval (seeds 0–2) and runs/test-eval-s3 (seed 3), aggregated in convnet_aggregates.csv. Paper: Table 1 / Table S1 and ED Fig. 9.", 0.6, 6.15, 12.1);
}

// ---------- swap experiment: recorded aggregates ----------
const SWAP = path.join(D.CONV, "..", "..", "swap", "figures");
function loadSwap(dir) {
  const [header, ...lines] = fs.readFileSync(path.join(dir, "swap_aggregates.csv"), "utf8")
    .trim().split(/\r?\n/);
  const keys = header.split(",");
  const table = {};
  for (const line of lines) {
    const cells = line.split(",");
    const row = Object.fromEntries(keys.map((k, i) => [k, cells[i]]));
    table[`${row.rule}|${row.metric}`] = row;
  }
  return (rule, metric) => {
    const row = table[`${rule}|${metric}`];
    if (!row) throw new Error(`no swap aggregate ${rule} ${metric} in ${dir}`);
    return { mean: +row.mean, sem: +row.sem, min: +row.min, max: +row.max };
  };
}
const swapPlanned = loadSwap(SWAP);
const swapDense100 = loadSwap(path.join(SWAP, "diagnose-dense100"));
const swapDense400 = loadSwap(path.join(SWAP, "diagnose-dense400"));
const NOTEBOOK_DIR = path.join(SWAP, "notebook-protocol");
const swapNotebook = loadSwap(NOTEBOOK_DIR);
const STL10_DIR = path.join(SWAP, "stl10-notebook-protocol");
const swapStl10 = loadSwap(STL10_DIR);
const f2 = (v) => v.toFixed(2);
const sel = (get, rule, curve) => {
  const a = get(rule, `selectivity_end/${curve}`);
  // A third decimal where two would print the s.e.m. as 0.00.
  const sem = a.sem < 0.005 ? a.sem.toFixed(3) : f2(a.sem);
  return `${f2(a.mean)} ± ${sem}`;
};

// The slide says W1–W4 are met by both notebook-protocol runs; refuse to build if the recorded
// verdicts say otherwise.
function requireAllMet(dir) {
  const lines = fs.readFileSync(path.join(dir, "swap_verdicts.csv"), "utf8").trim().split(/\r?\n/);
  const failed = lines.slice(1).filter((line) => line.split(",")[1] !== "True");
  if (lines.length !== 5 || failed.length > 0) {
    throw new Error(`swap verdicts in ${dir} are not all supported: ${failed.join("; ")}`);
  }
}
requireAllMet(NOTEBOOK_DIR);
requireAllMet(STL10_DIR);

// One row of the paper-vs-mine swap table, read from a run's recorded aggregates.
function swapRow(label, status, get, verdict, extra = {}) {
  const cell = (text) => tableCell(text, { fontSize: 12, ...extra });
  return [cell(label), cell(status), cell(sel(get, "lpl", "swap")), cell(sel(get, "lpl", "nonswap")),
    cell(sel(get, "lpl", "control")), cell(sel(get, "pred_off", "swap")), cell(verdict)];
}

function mySwap() {
  const planned = swapPlanned("lpl", "selectivity_end/swap");
  const d100 = swapDense100("lpl", "selectivity_end/swap");
  const d400 = swapDense400("lpl", "selectivity_end/swap");
  const ported = swapNotebook("lpl", "selectivity_end/swap");
  const stl10 = swapStl10("lpl", "selectivity_end/swap");
  const s = content(D.SEC_C, "My reproduction · swap experiment (Fig. 4)",
    "Swap experiment: my pre-registered run failed; post hoc, the authors' notebook protocol meets every criterion, on CIFAR-10 and on STL-10",
    "[0:40] My swap experiment: four seeds, criteria fixed in advance. As pre-registered, on " +
    "CIFAR-10 with the added layer trained as I read the Methods, selectivity rose at the swap " +
    "position: a failure, and it stands. The authors' own notebook trains that layer " +
    `differently. Ported, it meets every criterion in every seed: ${f2(ported.mean)} on the ` +
    `same CIFAR-10 networks, ${f2(stl10.mean)} on STL-10, shown here. The predictive term is ` +
    "needed. Both runs are post hoc, and the drop is smaller than the paper's 0.3.");
  addFitted(s, path.join(STL10_DIR, "swap_selectivity.png"),
    { x: 0.5, y: 1.6, w: 12.3, h: 3.2 }, "my swap figure, STL-10, authors' notebook protocol");
  const head = (text) => tableCell(text, { ...TABLE_HEAD, fontSize: 12 });
  const paper = (text) => tableCell(text, { fontSize: 12, color: D.MUTED });
  const rows = [
    [head("Run (mean ± s.e.m., n = 4)"), head("Status"), head("Swap position (≤ 0.8)"),
      head("Non-swap (≥ 0.9)"), head("Control (≥ 0.9)"), head("Pred. off, swap"), head("W1–W4")],
    swapRow("CIFAR-10, my reading of the Methods", "pre-registered", swapPlanned,
      "W1, W4 falsified", { color: D.HEBB }),
    swapRow("CIFAR-10, authors' notebook protocol", "post hoc", swapNotebook, "all met, 4 of 4 seeds"),
    swapRow("STL-10, authors' notebook protocol (shown)", "post hoc", swapStl10,
      "all met, 4 of 4 seeds", { bold: true, color: D.LPL }),
    [paper("Paper, STL-10 (Fig. 4b, read by eye)"), paper(""), paper("≈ 0.3"), paper("≈ 1.03"),
      paper("≈ 0.93"), paper("not in the paper"), paper("")],
  ];
  s.addTable(rows, { x: 0.6, y: 4.9, w: 12.1, colW: [3.5, 1.2, 1.75, 1.45, 1.35, 1.3, 1.55],
    border: { type: "solid", pt: 0.75, color: "D0D4D8" }, rowH: 0.3, valign: "middle",
    margin: [0.02, 0.06, 0.02, 0.06] });
  caption(s, `The pre-registered verdict stands. Highest seed at the swap position: ${f2(planned.max)} (pre-registered), ${f2(ported.max)} (CIFAR-10, notebook), ${f2(stl10.max)} (STL-10). Post hoc, Methods protocol with 100 / 400 dense epochs: ${f2(d100.mean)} / ${f2(d400.mean)}. Cutoffs in the header. Source: swap/figures/.`, 0.6, 6.48, 12.1);
}

function limitations() {
  const s = content(D.SEC_D, "Wrap-up", "Limitations of the paper and of my reproduction",
    "[0:45] Limitations. Of the paper: augmentations stand in for time; a video stream would " +
    "be the stronger test. Layer-local LPL is about 11 points below end-to-end. Decorrelation " +
    "needs a whole layer's covariance, so it is not synapse-local. And the deep-net code " +
    "differs from the methods in places. Of mine: readout on CIFAR-10, layer-local only; the " +
    "swap experiment meets its criteria only post hoc, with a smaller drop than the paper's; " +
    "no spiking results yet; and my dimensionality disagrees with the paper's figure, though " +
    "it matches the authors' saved notebook output.");
  card(s, { x: 0.6, y: 1.8, w: 5.9, h: 4.8 }, "The paper",
    "• Augmented image pairs stand in for temporal sequences\n" +
    "• Layer-local LPL is ~11 pp below end-to-end on CIFAR-10, and below contrastive (67.4) and supervised (81.7)\n" +
    "• Decorrelation needs a layer's covariance: local to the layer, not the synapse\n" +
    "• Code vs methods: no stop-gradient in the deep-net loss; online probe scored on the test set",
    D.PRED, "paper limitations");
  card(s, { x: 6.8, y: 1.8, w: 5.9, h: 4.8 }, "My reproduction",
    "• Readout: CIFAR-10 and layer-local only; different GPUs and library versions from the paper\n" +
    "• Swap experiment: fails as pre-registered (CIFAR-10, my reading of the Methods). It meets the criteria only post hoc, " +
    `with the authors' notebook protocol: ${f2(swapNotebook("lpl", "selectivity_end/swap").mean)} on CIFAR-10, ` +
    `${f2(swapStl10("lpl", "selectivity_end/swap").mean)} on STL-10, a smaller drop than the paper's ≈ 0.3\n` +
    "• Spiking network in progress, no results yet\n" +
    `• My LPL dimensionality (${N.prLpl.mean.toFixed(0)}) disagrees with the published ≈ 14.5, also when measured as the paper's code; ` +
    `the output saved in the authors' notebook shows ≈ 34 (read by eye)\n` +
    "• Random-init floor is probe-limited in the deepest blocks (tiny activity, raw features)",
    D.HEBB, "my limitations");
}

function takeaways() {
  const s = content(D.SEC_D, "Wrap-up", "Each term prevents one failure, and together they learn without labels",
    `[1:00] Three takeaways, one per term. The predictive term makes neurons slow, and that is ` +
    `what makes them invariant: without it, readout falls below pixels. The Hebbian term, ` +
    `scaled by one over the variance, prevents complete collapse. Decorrelation prevents ` +
    `dimensional collapse. Together, applied layer by layer with no backprop between layers, ` +
    `they learn features a linear readout classifies at about 60 percent on CIFAR-10. My ` +
    `reproduction confirms the paper's readout numbers and ablations closely, ` +
    `${pct(N.lpl.mean)} against 59.4, and the single-neuron results fully. It does not confirm ` +
    `the dimensionality ordering between LPL and Pred. off. The swap experiment failed as I ` +
    `pre-registered it and meets its criteria post hoc with the authors' own protocol, on ` +
    `CIFAR-10 and on STL-10. ` +
    `Thank you, I'm happy to take questions.`);
  addFitted(s, path.join(D.ASSETS, "schematics", "lpl_rule_takeaways.png"),
    { x: 0.4, y: 1.65, w: 7.6, h: 4.9 }, "takeaways schematic");
  card(s, { x: 8.3, y: 1.8, w: 4.4, h: 4.6 }, "My reproduction",
    `✓ Fig. 2 and ED Fig. 8: all single-neuron tests\n✓ ED Fig. 9a–b: LPL ${pct(N.lpl.mean)} % vs 59.4 %, ` +
    `ablations on the paper's curves\n✓ Decorr. off → 1 dimension; Hebb. off → chance\n` +
    `✗ Dimensionality: LPL ${N.prLpl.mean.toFixed(0)} vs ≈ 14.5\n` +
    `✗ Fig. 4 swap as pre-registered: ${f2(swapPlanned("lpl", "selectivity_end/swap").mean)} (it rose)\n` +
    `(✓) post hoc, authors' protocol: ${f2(swapNotebook("lpl", "selectivity_end/swap").mean)} (CIFAR-10), ` +
    `${f2(swapStl10("lpl", "selectivity_end/swap").mean)} (STL-10) vs ≈ 0.3\n\nQuestions?`,
    D.LPL, "reproduction summary");
}

function backupCrossover() {
  const s = content(D.SEC_X, "Backup B1", "With crossovers, LPL follows whichever feature is predictable (ED Fig. 8)",
    "Backup. Left, ED Fig. 8a: with 20 percent crossover transitions, LPL stays selective up to " +
    "sigma_y about 20 and partly loses it at the highest noise, as in the paper. Right, ED Fig. " +
    "8b: sweeping the crossover probability P, LPL tracks x until P passes 0.5, where x stops " +
    "being the more predictable feature.");
  addFitted(s, path.join(D.TOY, "ed8a_selectivity_vs_noise_crossover.png"), { x: 0.4, y: 1.8, w: 6.2, h: 4.6 }, "my ED 8a");
  addFitted(s, path.join(D.TOY, "ed8b_selectivity_vs_crossover.png"), { x: 6.8, y: 1.8, w: 6.2, h: 4.6 }, "my ED 8b");
}

function backupTraining() {
  const s = content(D.SEC_X, "Backup B2", "Training curves: LPL is still rising slowly at epoch 800",
    // Epoch values from the supervised and Pred. off runs' validation monitoring (results.md §2.6).
    "Backup. Block-8 readout during training, on the validation split only. Supervised rises " +
    "fastest and keeps improving slowly: 80.16 percent at epoch 300, 82.51 at epoch 800. LPL " +
    "climbs through the whole run and is still rising slowly at 800 epochs, so a longer run " +
    "might add a little. Pred. off reaches 32.43 percent at epoch 25 and then falls; Hebb. off " +
    "collapses immediately.");
  addFitted(s, path.join(D.CONV, "training_curves.png"), D.CONTENT_BOX, "training curves");
}

function backupDifferences() {
  const s = content(D.SEC_X, "Backup B3", "Where the paper and its code differ, and what I followed",
    "Backup. The differences between the methods section and the official code that matter, " +
    "and which one I followed. In each case the published numbers come from the code, so I " +
    "followed the code, except where it scores the test set during training. The last row is " +
    "the swap experiment: I wrote its protocol from the methods before finding the notebook.");
  const rows = [
    [tableCell("Topic", TABLE_HEAD), tableCell("Paper", TABLE_HEAD), tableCell("Code", TABLE_HEAD), tableCell("Mine", TABLE_HEAD)],
    [tableCell("Predictive term"), tableCell("stop-gradient on the past"), tableCell("symmetric MSE, both views"), tableCell("code (toy keeps SG)")],
    [tableCell("Decorrelation"), tableCell("Eq. 6/7 (wrong, erratum)"), tableCell("mean squared off-diagonal cov."), tableCell("code / erratum")],
    [tableCell("Variance ε"), tableCell("1e-6"), tableCell("1e-4 (net), 1e-8 (toy)"), tableCell("code")],
    [tableCell("Learning rate"), tableCell("cosine to 0"), tableCell("10-epoch warmup, cosine to 1e-6"), tableCell("code")],
    [tableCell("Online probe"), tableCell("–"), tableCell("scored on the test set each epoch"), tableCell("validation split only")],
    [tableCell("Pixel line, ED 9a"), tableCell("≈ 0.36"), tableCell("notebook hard-codes 0.32 (STL-10)"), tableCell("measured: 0.359")],
    [tableCell("Swap, dense layer (Fig. 4)"), tableCell("10 epochs; its optimiser is not stated"), tableCell("notebook: Adam 1e-3, 128 per step, bias"), tableCell("planned: SGD 0.02, 1 024, no bias; post hoc: notebook")],
  ];
  s.addTable(rows, { x: 0.6, y: 1.8, w: 12.1, colW: [2.4, 3.0, 3.8, 2.9],
    border: { type: "solid", pt: 0.75, color: "D0D4D8" }, rowH: 0.55, valign: "middle" });
}

function backupCompute() {
  const s = content(D.SEC_X, "Backup B4", "Compute and hyperparameters",
    "Backup. Hyperparameters are the paper's code values; nothing was tuned. Compute: the " +
    "single neuron runs on a laptop CPU; the conv net ran on Hugging Face H200 GPUs, three " +
    "seconds per epoch.");
  bullets(s, [
    "VGG-11 conv stack (8 blocks, no BN, ~9.2 M parameters); loss on each block's global-average-pooled output, detached between blocks",
    "Adam (0.9, 0.999), lr 1e-3, 10-epoch warmup, cosine to 1e-6; weight decay 1.5e-6 on weights; batch 1 024 pairs; 800 epochs",
    "λ_Hebb = 1, λ_decorr = 10, ε = 1e-4; SimCLR-style augmentations (crop, flip, jitter, grayscale, blur)",
    "Probe: logistic regression, Adam 1e-3, 20 epochs, batch 512, raw features; fitted on 10k validation, scored on 10k test in one completed evaluation at the end",
    "Compute: seeds 0–2 on NVIDIA H200 (Hugging Face Jobs, 3 s/epoch); seed 3 on an A100 MIG slice (Bocconi HPC, 12 s/epoch); toy: 3 530 runs on a laptop CPU; STL-10 swap networks: about 16 h per seed on the A100 slice",
    "Seeds 0–3 for every conv condition (Python, NumPy, torch, loader workers); toy seeds 0–9",
  ], { x: 0.6, y: 1.8, w: 12.1, h: 4.9 }, 16);
}

function references() {
  const s = content(D.SEC_X, "References", "References",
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
  bullets(s, refs, { x: 0.6, y: 1.7, w: 12.1, h: 5.2 }, 12);
}

module.exports = {
  addResultSlides() {
    for (const make of [whatIReproduced, mySingleNeuron, mySingleNeuronCollapse, myReadout, collapse, testTable,
      mySwap, limitations, takeaways, backupCrossover, backupTraining, backupDifferences,
      backupCompute, references]) {
      make();
    }
  },
};
