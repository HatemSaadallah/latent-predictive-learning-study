// Backup slides for questions, not timed. Numbered in the order of BACKUP_ORDER, so the main
// slides can point at a backup by key (bref) and the numbers never go stale. Every number of
// ours comes from the loaders in build_deck.js and deck_data.js.
"use strict";
const path = require("path");
const D = require("./build_deck");
const {
  pm, TABLE_HEAD, tableCell, GRID, zebra, range, PAPER_MORE, NOTEBOOK_PR, TABLE1, VIC10K, VIC,
  VIC40K, STL, stlAcc, STL_PROTOCOL, SHAPES, SHAPES_FIGURES, D1_CUTOFF, MNIST_RUN, MNIST_VERDICTS,
  MNIST_SUPPORTED, SPIKING_FIGURES, SPK,
} = require("./deck_data");

const { content, takeaway, statements, bullets, addFitted, mathBox, credit, N, agg, pct, f2,
  PAPER, TOYN, SWAPS, swapAt } = D;
const A = (...p) => path.join(D.ASSETS, ...p);

const BACKUP_ORDER = [
  "hebbian", "ssl", "lplRule", "derivation", "mapping", "paperFig2", "paperDeep", "paperSwap",
  "collapseToy", "crossover", "testTable", "collapse", "vicreg", "training", "swapTable",
  "spiking", "stdpFreq", "stdpWindows", "phaseMap", "stl10", "shapes", "mnist", "differences",
  "compute", "methods",
];

function bref(key) {
  const index = BACKUP_ORDER.indexOf(key);
  if (index < 0) throw new Error(`no backup slide called ${key}`);
  return `B${index + 1}`;
}

function backup(key, title, notes) {
  return content(D.SEC_X, `${bref(key)} · ${title}`, notes);
}

// ---------- background and theory ----------
function backupHebbian() {
  const s = backup("hebbian", "Hebbian learning, Oja and BCM",
    "Backup. Plain Hebb, Δw = η x z, grows without bound. Oja's rule adds a decay term and " +
    "converges to the first principal component. BCM makes the sign of the change depend on " +
    "whether activity is above or below a sliding threshold θ_M, which tracks recent activity " +
    "(for example E[z²]). Slide 6 shows that LPL is BCM-like, with a threshold shifted by dz/dt.");
  addFitted(s, A("schematics", "hebbian_bcm.png"), D.HERO, "Oja and BCM schematic");
}

function backupSsl() {
  const s = backup("ssl", "Two-view learning: complete and dimensional collapse",
    "Backup. Two augmented views, one shared encoder, outputs pulled together. Complete " +
    "collapse: every image maps to one point. Dimensional collapse: the embeddings use only " +
    "one or a few directions. SimCLR avoids collapse with negatives; VICReg with variance and " +
    "covariance terms (Bardes et al. 2022; Jing et al. 2022).");
  addFitted(s, A("schematics", "ssl_collapse.png"), D.HERO, "SSL collapse schematic");
}

function backupLplRule() {
  const s = backup("lplRule", "The LPL rule on one neuron",
    "Backup. The single-neuron form of the rule (Eq. 1), the three terms with their losses, and " +
    "the full objective. Every quantity is local to the neuron or its layer: x_j, z_i, " +
    "z_i(t − Δt), the running mean and variance, and the neighbours' outputs.");
  addFitted(s, A("schematics", "lpl_rule.png"), D.HERO, "LPL rule schematic");
}

function backupMethods() {
  const s = backup("methods", "How we tested it: criteria first, labels only at the end",
    "Backup. Our pipeline is the paper's: two augmented views of one image stand in for two " +
    "moments in time, LPL trains the network without labels, then the network is frozen and " +
    "only a linear probe sees labels. Before every experiment we wrote down pass or fail " +
    "criteria; three or four seeds wherever runs are random; choices on validation data, the " +
    `test set scored once. Where text and code differ we followed the code (${bref("differences")}); ` +
    `setup, seeds and compute: ${bref("compute")}. Nothing was tuned; STL-10 and 3D Shapes used ` +
    "modified protocols and are reported as exploratory.");
  addFitted(s, A("schematics", "methods_pipeline.png"), { x: 0.4, y: 1.35, w: 12.53, h: 2.7 }, "methods pipeline");
  statements(s, ["Pass or fail criteria written down before every run",
    "3–4 seeds wherever runs are random"], { x: 0.8, y: 4.35, w: 5.8, h: 2.0 }, 20);
  statements(s, ["Choices on validation data; the test set scored once",
    `Where text and code differ, we followed the code (${bref("differences")})`],
  { x: 6.9, y: 4.35, w: 5.8, h: 2.0 }, 20);
  takeaway(s, "Augmentations stand in for time: two views of one image are \"now\" and \"a moment ago\".");
}

function backupDerivation() {
  const s = backup("derivation", "From the LPL rule to a BCM threshold",
    "Backup. Start from the single-neuron rule, Eq. 1: the predictive term −dz/dt plus the " +
    "Hebbian term (λ/σ_z²)(z − z̄), times the input x_j and the gain f′(a). Factor out λ/σ_z². " +
    "What is left in the brackets is z minus a threshold Θ = z̄ + (σ_z²/λ) dz/dt. So LPL is a " +
    "BCM-type rule, Eq. 2. Two differences from BCM: the threshold is linear in the mean z̄ " +
    "(BCM's is supralinear), and it is shifted by the rate of change of the output. The sign " +
    "statement (above Θ potentiates) assumes f′ > 0 and λ > 0. Source: the paper's Eq. 1–2; " +
    "research/papers/halvagal-zenke-2023-notes.md.");
  mathBox(s, { x: 0.6, y: 1.3, w: 7.6, h: 5.25 }, {
    equation: A("schematics", "eq_derivation.png"), eqHeight: 3.9, accent: D.HEBB,
    name: "LPL to BCM derivation",
    symbols: "Line 1: Eq. 1 · line 2: factor out λ/σ² · line 3: Eq. 2 · line 4: the threshold",
    meaning: "LPL is BCM with a threshold at the mean output, shifted by how fast z changes.",
  });
  statements(s, [
    "Threshold linear in z̄; BCM's is supralinear (e.g. E[z²])",
    "Output rising fast → Θ rises → depression → the neuron slows down",
    "Above Θ potentiates if f′ > 0 and λ > 0",
  ], { x: 8.6, y: 1.5, w: 4.3, h: 4.9 }, 18);
}

function backupMapping() {
  const s = backup("mapping", "LPL, SFA and VICReg: the same three ingredients",
    "Backup. Rearranged, LPL is a BCM rule whose threshold moves with dz/dt. Term by term it " +
    "lines up with slow feature analysis (slowness, unit variance, decorrelation) and with " +
    "VICReg (invariance, variance, covariance). The difference is locality: LPL computes each " +
    "term from the neuron or its layer.");
  addFitted(s, A("schematics", "lpl_mapping.png"), D.HERO, "LPL mapping schematic");
}

// ---------- the paper's own figures ----------
function backupPaperFig2() {
  const s = backup("paperFig2", "Paper: a single LPL neuron picks the slow feature",
    "Backup. The paper's Fig. 2a–c. In the paper's figures LPL is orange; in ours it is pink. " +
    `Panel b: LPL χ ≈ ${PAPER.chi} at every noise level; Pred. off and Oja flip to the fast ` +
    "feature near σ_y ≈ 1. Panel c: predictive-only activity collapses.");
  addFitted(s, A("paper", "paper_fig2abc_single_neuron.png"), D.HERO, "paper Fig 2a-c");
  credit(s, "Fig. 2a–c");
}

function backupPaperDeep() {
  const s = backup("paperDeep", "Paper: layer-local LPL on CIFAR-10, readout by layer",
    `Backup. The paper's ED Fig. 9b. Layer-local LPL reaches ${PAPER.lpl} % at the last layer, ` +
    `pixels ${PAPER.pix} %, supervised layer-local ${PAPER.sup} %. Ablations: Hebb. off falls ` +
    "to chance, Decorr. off collapses dimensionally, Pred. off falls below pixels with depth, " +
    "shuffled pairs lose most of the gain.");
  addFitted(s, A("paper", "paper_edfig9b_cifar10_readout_by_layer.png"), D.HERO, "paper ED Fig 9b");
  credit(s, "Extended Data Fig. 9b");
}

function backupPaperSwap() {
  const s = backup("paperSwap", "Paper: the swap protocol in the model and in monkey IT",
    "Backup. The paper's Fig. 4a–c: the STL-10 network with one added dense layer, trained with " +
    "LPL during the swap exposure. Selectivity P − N falls at the swap position only, as in " +
    `monkey IT (right), to about ${PAPER.swapEnd} of its start; the preferred response falls ` +
    "and the non-preferred rises.");
  addFitted(s, A("paper", "paper_fig4_swap.png"), D.HERO, "paper Fig 4");
  credit(s, "Fig. 4a–c");
}

// ---------- our results in detail ----------
function backupCollapseToy() {
  const s = backup("collapseToy", "Single neuron: without the Hebbian term, activity collapses",
    `Backup. Our Fig. 2c, at σ_y = 1. LPL's activity settles at ${f2(TOYN.actLpl)}; ` +
    "Hebbian-only stays active; predictive-only falls towards zero, ending at about " +
    `${TOYN.actHebbOff.toExponential(1)} after ${TOYN.lastStep} steps. Selectivity is ` +
    "scale-free, so the collapsed neuron can still score high on χ.");
  addFitted(s, path.join(D.TOY, "fig2c_activity_over_training.png"), D.HERO, "our Fig 2c");
}

function backupStdpFrequency() {
  const s = backup("stdpFreq", "STDP: frequency dependence and the initial mean",
    "Backup. Left: weight change against pairing frequency, as in Fig. 6 (replicates). Right: " +
    "dependence on the initial mean estimate. One deterministic run: the seeds give identical " +
    "curves.");
  D.heroRow(s, [
    [path.join(D.STDP, "fig6_frequency.png"), "our Fig 6 frequency dependence"],
    [path.join(D.STDP, "fig6_initial_mean.png"), "our Fig 6 initial mean"],
  ], 1.4, 4.4);
}

function backupStdpWindows() {
  const s = backup("stdpWindows", "STDP windows across initial variances and means",
    "Backup. Windows across initial variance and initial mean estimates, as in ED Fig. 7. At " +
    "the pre-registered variance, low initial means give a positive causal peak; at the " +
    "pre-registered mean the peak stays just below zero, which is why the window criterion fails.");
  addFitted(s, path.join(D.STDP, "ed7_sigma2_windows.png"), D.HERO, "our ED 7 windows");
}

function backupPhaseMap() {
  const s = backup("phaseMap", "STDP phase map: 56 settings sorted by the sign of the weight change",
    "Backup, post hoc and descriptive. Every setting of the authors' sweep, coloured by regime: " +
    "green classic Hebbian, orange all potentiation, blue all depression, pink anti-Hebbian. " +
    "Cells give the causal and anti-causal weight change. The S1 box is the pre-registered " +
    "point that failed; the dashed box a Fig. 6a-like point. Across most variance settings, " +
    "10–15 Hz is classic Hebbian; the top row is anti-Hebbian throughout.");
  addFitted(s, path.join(D.STDP, "stdp_phase_diagram.png"), D.HERO, "our STDP phase diagram");
}

function backupCrossover() {
  const s = backup("crossover", "With crossovers, LPL follows whichever feature is predictable",
    "Backup. Left, ED Fig. 8a: with crossover transitions, LPL stays selective over most of the " +
    "noise range and partly loses it at the highest noise, as in the paper. Right, ED Fig. 8b: " +
    "sweeping the crossover probability, LPL tracks x until x stops being the more predictable " +
    "feature.");
  addFitted(s, path.join(D.TOY, "ed8a_selectivity_vs_noise_crossover.png"), D.HERO_LEFT, "our ED 8a");
  addFitted(s, path.join(D.TOY, "ed8b_selectivity_vs_crossover.png"), D.HERO_RIGHT, "our ED 8b");
}

function backupTestTable() {
  const s = backup("testTable", "CIFAR-10 last-layer test readout, every condition, next to Table 1",
    "Backup. The completed test evaluations, last layer, next to the paper. Every row's probe is " +
    "fitted on the same 10 000 validation images and scored on the 10 000 test images. Sources: " +
    "runs/test-eval (seeds 0–2) and runs/test-eval-s3 (seed 3), aggregated in " +
    "convnet_aggregates.csv; runs/test-eval-e2e and runs/test-eval-contrastive for the Table 1 " +
    "baselines; table_s2/runs/test-eval-vicreg-val10k for VICReg, seeds 0–2, apples to apples " +
    "with LPL. The six scores of the aborted CPU evaluation in runs/test-eval-aborted are " +
    "excluded. Paper: Table 1 and Table S1; the ablation values are read off ED Fig. 9a–b by eye.");
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 13, ...extra });
  const rows = [[cell("Condition (last layer)", TABLE_HEAD),
    cell("Ours, % (mean ± s.e.m.)", TABLE_HEAD), cell("Seeds", TABLE_HEAD), cell("Paper, %", TABLE_HEAD)]];
  const lines = [
    ["LPL, layer-local", N.lpl, `${PAPER.lpl} ± ${PAPER.lplSem}`, true],
    ["LPL, end-to-end", TABLE1.lplE2e, PAPER.endToEnd],
    ["Supervised, end-to-end", TABLE1.supE2e, `${PAPER_MORE.supE2e} ± ${PAPER_MORE.supE2eSem}`],
    ["Supervised, layer-local", N.sup, `${PAPER.sup} ± ${PAPER.supSem}`],
    ["Contrastive, layer-local", TABLE1.contrastive, PAPER.contrastive],
    ["VICReg (25, 25, 1), layer-local, same 10k probe", VIC, "not in the paper"],
    ["Pixels", N.pix, PAPER.pix],
    ["LPL shuffled", N.shuf, `≈ ${PAPER.shuf} (ED 9b)`],
    ["Pred. off", N.pred, `≈ ${PAPER.pred} (ED 9a)`],
    ["Decorr. off", N.dec, `≈ ${PAPER.dec} (ED 9a)`],
    ["Hebb. off", N.hebb, `≈ ${PAPER.hebb}, chance`],
  ];
  for (const [name, a, paper, bold] of lines) {
    const extra = bold ? { bold: true, color: D.LPL } : {};
    rows.push([cell(name, extra), cell(pm(a), extra), cell(String(a.n)), cell(paper)]);
  }
  s.addTable(zebra(rows), { x: 0.6, y: 1.4, w: 12.1, colW: [4.9, 3.3, 1.0, 2.9], border: GRID, rowH: 0.42,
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
  const s = backup("swapTable", "Only the authors' notebook protocol meets the swap criteria",
    "Backup. The three swap runs next to the paper, read from the recorded CSVs in swap/figures. " +
    "Cutoffs are in the header. The verdict of the run fixed in advance stands.");
  const head = (text) => tableCell(text, { ...TABLE_HEAD, fontSize: 13 });
  const paper = (text) => tableCell(text, { fontSize: 13, color: D.MUTED });
  const rows = [
    [head(`Run (mean ± s.e.m., n = ${swapAt("planned").n})`), head("Status"), head("Swap (≤ 0.8)"),
      head("Non-swap (≥ 0.9)"), head("Control (≥ 0.9)"), head("Pred. off, swap"), head("Criteria")],
    swapRow("CIFAR-10, our reading of the Methods", "fixed in advance", SWAPS.planned,
      `${D.SWAP_PLANNED_FAILED.split(" and ").length} of 4 falsified`, { color: D.MISMATCH }),
    swapRow("CIFAR-10, authors' notebook protocol", "post hoc", SWAPS.notebook, "all met"),
    swapRow("STL-10, authors' notebook protocol", "post hoc", SWAPS.stl10, "all met",
      { bold: true, color: D.LPL }),
    [paper("Paper, STL-10 (Fig. 4b, by eye)"), paper(""), paper(`≈ ${PAPER.swapEnd}`),
      paper(`≈ ${PAPER.swapNonswap}`), paper(`≈ ${PAPER.swapControl}`), paper("not in the paper"), paper("")],
  ];
  s.addTable(zebra(rows), { x: 0.6, y: 1.5, w: 12.1, colW: [3.3, 1.5, 1.6, 1.6, 1.6, 1.4, 1.1],
    border: GRID, rowH: 0.5, valign: "middle" });
  bullets(s, [
    `Highest seed at the swap position: ${f2(swapAt("planned").max)} (fixed in advance), ` +
      `${f2(swapAt("notebook").max)} (CIFAR-10, notebook), ${f2(swapAt("stl10").max)} (STL-10)`,
    `Post hoc, Methods protocol with 100 / 400 dense epochs: ${f2(swapAt("dense100").mean)} / ` +
      `${f2(swapAt("dense400").mean)}`,
  ], { x: 0.6, y: 4.6, w: 12.1, h: 1.5 }, 16);
}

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
  const s = backup("spiking", `Fig. 5 network: all ${SPK.total} criteria hold in all ${SPK.nSeeds} seeds`,
    "Backup. Our Fig. 5d–h from the 20 runs with the authors' simulator, last 100 s of 100 000 s; " +
    "bars are means, dots the seeds 123 to 126. The table gives each cutoff and the range over " +
    "seeds, read from spiking_aggregates.csv; verdicts from spiking_verdicts.csv. The cutoffs " +
    "are our reading of a qualitative figure, written before any simulation, and reviewed and " +
    "adopted by both of us on 2026-12-11. Seed 123, the paper's only seed, sits inside the " +
    "others' range on selectivity and rates.");
  addFitted(s, path.join(SPIKING_FIGURES, "spiking_summary.png"), { x: 0.4, y: 1.2, w: 12.53, h: 3.1 },
    "our Fig 5d-h spiking summary");
  const verdictOf = Object.fromEntries(SPK.verdicts.map((row) => [row.criterion, row.supported === "True"]));
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 12, ...extra });
  const rows = [[cell("#", TABLE_HEAD), cell("Cutoff, every seed", TABLE_HEAD),
    cell(`Measured, range over ${SPK.nSeeds} seeds`, TABLE_HEAD), cell("Verdict", TABLE_HEAD)]];
  // The criterion keys stay internal: the slide face numbers the rows plainly.
  spikingCriteriaRows().forEach(([id, cutoff, measured], index) => {
    const ok = verdictOf[id];
    rows.push([cell(String(index + 1)), cell(cutoff), cell(measured),
      cell(ok ? "supported" : "falsified", { bold: true, color: ok ? D.LPL : D.MISMATCH })]);
  });
  s.addTable(zebra(rows), { x: 0.6, y: 4.45, w: 12.1, colW: [0.6, 4.4, 5.6, 1.5], border: GRID,
    rowH: 0.3, valign: "middle" });
}

function backupCollapse() {
  const lplAct = (b) => agg("test/mean_act", "lpl", b).mean;
  const hebbAct = (b) => agg("test/mean_act", "hebb_off", b).mean;
  const s = backup("collapse", "CIFAR-10: two ablations collapse; Pred. off stays below LPL in dimensionality",
    "Backup, the CIFAR-10 collapse diagnostics on the test images. Decorr. off has a last-layer " +
    `participation ratio of ${N.prDec.mean.toFixed(1)}. Hebb. off is ` +
    `${Math.round(lplAct(8) / hebbAct(8))} times less active than LPL at block 8, with ` +
    `${pct(agg("test/dead_frac", "hebb_off", 8).mean)} percent dead units. Two pre-registered ` +
    `criteria fail: the dimensionality ordering, because Pred. off (${N.prPred.mean.toFixed(0)}) sits below LPL ` +
    `(${N.prLpl.mean.toFixed(0)}) where the paper reads about ${PAPER_MORE.dimPred} against ${PAPER.dimLpl}; and the block-1 activity drop, ` +
    `because block 1 of Hebb. off keeps ${pct(hebbAct(1) / lplAct(1))} percent of LPL's activity. ` +
    "We measured both exactly as the paper's code does, and both match the output saved in the " +
    `authors' notebook. On STL-10 (${bref("stl10")}) the paper's ordering holds.`);
  addFitted(s, path.join(D.CONV, "collapse_diagnostics.png"), { x: 0.4, y: 1.2, w: 12.53, h: 4.0 },
    "our collapse diagnostics");
  addFitted(s, A("schematics", "eq_participation_ratio.png"), { x: 0.6, y: 5.25, w: 2.2, h: 1.3 },
    "participation ratio");
  statements(s, ["μ_k: eigenvalues of the covariance of block-8 features over the test images (Eq. 11).",
    "PR = 1 if one direction carries all the variance; PR = M if all M are equal."],
  { x: 3.1, y: 5.3, w: 9.6, h: 1.25 }, 15);
  takeaway(s, [
    { text: "Matches: ", options: { color: D.DECORR, bold: true } },
    { text: `Decorr. off PR ${N.prDec.mean.toFixed(1)}, Hebb. off silent   ` },
    { text: "Mismatch: ", options: { color: D.MISMATCH, bold: true } },
    { text: `LPL PR ${N.prLpl.mean.toFixed(0)}, notebook ≈ ${NOTEBOOK_PR.lpl}, paper ≈ ${PAPER.dimLpl}` },
  ]);
}

function backupStl10() {
  const n = stlAcc("lpl").n;
  const s = backup("stl10", "STL-10, exploratory, modified protocol: each ablation fails its own way",
    `Backup, exploratory. STL-10 layer-local under a modified protocol: batch ${STL_PROTOCOL.batch} ` +
    `(paper ${PAPER_MORE.stl10Batch}), the full 100 000 unlabelled images, ${STL_PROTOCOL.epochs} ` +
    `epochs (paper ${PAPER_MORE.stl10Epochs}), seeds 0–2; probe fitted on 4 000 labelled training ` +
    "images, 1 000 held out for validation, scored once on the 8 000 test images. Source: " +
    "stl10/config.yaml, stl10/figures/summary.csv and verdicts.json. Paper: Table 1 and the Fig. 3 " +
    "text. Because the protocol differs, the LPL value is not claimed as a match or a difference. " +
    "Hebb. off's participation ratio is undefined because its units do not vary across images. " +
    `Pred. off is lower than the paper's (${pct(stlAcc("pred_off").mean)} against ` +
    `${PAPER_MORE.stl10Pred} percent) and far more dimensional (PR ` +
    `${STL.at("pred_off", "dim_pr").mean.toFixed(0)} against about 50); only the direction is claimed.`);
  addFitted(s, STL.figure, { x: 0.4, y: 1.2, w: 12.53, h: 2.8 }, "our STL-10 Fig 3 summary");
  statements(s, [`Modified protocol: batch ${STL_PROTOCOL.batch} (paper ${PAPER_MORE.stl10Batch}), ` +
    `100k unlabelled images, 4k-image probe, ${STL_PROTOCOL.epochs} epochs (paper ` +
    `${PAPER_MORE.stl10Epochs}), ${n} seeds.`], { x: 0.6, y: 4.08, w: 12.1, h: 0.35 }, 15);
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 12, ...extra });
  const prOf = (condition) => (condition === "hebb_off" || condition === "pixels"
    ? "–" : STL.at(condition, "dim_pr").mean.toFixed(1));
  const accOf = (condition) => {
    const block = condition === "pixels" ? "pixels" : "8";
    const a = stlAcc(condition, block);
    return `${pct(a.mean)} ± ${pct(a.sem)}`;
  };
  const rows = [[cell("Condition", TABLE_HEAD), cell(`Block 8, % (mean ± s.e.m., n = ${n})`, TABLE_HEAD),
    cell("Block-8 PR", TABLE_HEAD), cell("Paper (its own protocol)", TABLE_HEAD)]];
  const lines = [
    ["LPL", "lpl", `${PAPER_MORE.stl10Lpl} ± ${PAPER_MORE.stl10LplSem} %; PR ≈ 15`, true],
    ["Supervised, layer-local", "supervised_ll", `${PAPER_MORE.stl10Sup} %`],
    ["Pixels", "pixels", `${PAPER_MORE.stl10Pix} %`],
    ["Decorr. off", "decorr_off", "PR ≈ 1"],
    ["Pred. off", "pred_off", `${PAPER_MORE.stl10Pred} %; PR ≈ 50`],
    ["Hebb. off", "hebb_off", "chance"],
    ["Random init", "random_init", "not in the paper"],
  ];
  for (const [name, condition, paper, bold] of lines) {
    const extra = bold ? { bold: true, color: D.LPL } : {};
    rows.push([cell(name, extra), cell(accOf(condition), extra), cell(prOf(condition)), cell(paper)]);
  }
  s.addTable(zebra(rows), { x: 0.6, y: 4.5, w: 12.1, colW: [3.2, 3.6, 1.6, 3.7], border: GRID,
    rowH: 0.29, valign: "middle" });
}

function shapesRows() {
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 13, ...extra });
  const both = (get) => `${pct(get("validation").mean)} / ${pct(get("test").mean)}`;
  const rho = (condition) => ["validation", "test"]
    .map((split) => SHAPES.hueRho(condition, split).mean.toFixed(3)).join(" / ");
  const rows = [[cell("Condition", TABLE_HEAD), cell("Shape readout, %, val / test", TABLE_HEAD),
    cell("Hue-only ρ, val / test", TABLE_HEAD), cell("Kim & Mnih, val", TABLE_HEAD), cell("Paper", TABLE_HEAD)]];
  const lines = [
    ["LPL", "lpl", `shape ≈ 100 %; K&M ${PAPER_MORE.shapesKmLpl}`, { bold: true, color: D.LPL }],
    ["Pixels", "pixels", `K&M ${PAPER_MORE.shapesKmPix}`, {}],
    ["Pred. off", "pred_off", "", {}],
    ["Random", "random_init", "", {}],
  ];
  for (const [name, condition, paper, extra] of lines) {
    rows.push([cell(name, extra), cell(both((split) => SHAPES.shape(condition, split)), extra),
      cell(rho(condition), extra), cell(f2(SHAPES.km(condition).mean), extra), cell(paper)]);
  }
  return rows;
}

function backupShapes() {
  const s = backup("shapes", "3D Shapes, exploratory: LPL tracks hue order, but pixels read shape best",
    "Backup, exploratory, 78 epochs (the notebook trains 400), 4 seeds, 16 of 16 runs. Left: " +
    "shape readout on validation, now with the pixel bar. Right: LPL's cosine similarity " +
    "matrices per factor (validation). Table: validation and test rows of every run, from " +
    "shapes3d_summary.csv. The shape cutoff fixed in advance (LPL at least 0.95 in every seed) " +
    "is falsified on both splits: pixels read shape better than LPL. LPL is more disentangled " +
    "than pixels and both controls in every seed. The hue-only rank correlation is descriptive: " +
    "it covers the three hue factors only, while the planned topology test averaged all six " +
    "factors, so that test stays unjudged. The Kim & Mnih estimator differs from the notebook's, " +
    "so only the ordering is compared with the paper.");
  addFitted(s, path.join(SHAPES_FIGURES, "edfig4c.png"), { x: 0.4, y: 1.2, w: 4.3, h: 3.0 }, "our 3D Shapes shape readout");
  addFitted(s, path.join(SHAPES_FIGURES, "edfig5c.png"), { x: 4.85, y: 1.2, w: 8.08, h: 3.0 }, "our 3D Shapes LPL RSMs");
  s.addTable(zebra(shapesRows()), { x: 0.6, y: 4.35, w: 12.1, colW: [1.7, 3.0, 2.6, 1.8, 3.0],
    border: GRID, rowH: 0.36, valign: "middle" });
  statements(s, [`${SHAPES.runs} of 16 runs · shape cutoff ${D1_CUTOFF} missed · ` +
    "disentanglement ordering holds · six-factor topology test not judged"],
    { x: 0.6, y: 6.3, w: 12.1, h: 0.4 }, 16);
}

function backupMnist() {
  const s = backup("mnist", "MNIST toy digits, sound: LPL follows whichever feature is slow",
    "Backup, sound: a qualitative match to the paper's Supplementary Note S4, which states " +
    "no numbers. One linear neuron on 56 × 56 canvases holding a 5 or a 6 in one of two " +
    "quadrants; in one sequence the quadrant is slow, in the other the digit. LPL becomes " +
    "selective for whichever feature is slow, although every single frame has the same " +
    "distribution in both sequences. Without the predictive term, and with Oja's rule, the " +
    "neuron picks location, the higher-variance feature, either way. " +
    `${MNIST_SUPPORTED} of ${MNIST_VERDICTS.length} criteria fixed in advance hold, 4 seeds, run ` +
    "mnist-s4-815120.");
  addFitted(s, path.join(MNIST_RUN, "figures", "selectivity.png"), D.HERO, "our MNIST selectivity");
}

function vicregSeedRows() {
  const cell = (text, extra = {}) => tableCell(text, { fontSize: 15, ...extra });
  const rows = [[cell("Seed", TABLE_HEAD), cell("VICReg, %", TABLE_HEAD), cell("LPL, %", TABLE_HEAD),
    cell("LPL − VICReg, pp", TABLE_HEAD)]];
  for (const s of VIC10K.seeds) {
    rows.push([cell(String(s.seed)), cell(s.vicreg.toFixed(2)), cell(s.lpl.toFixed(2)), cell(`+${s.gap.toFixed(2)}`)]);
  }
  const bold = { bold: true, color: D.LPL };
  rows.push([cell("Mean, n = 3", bold), cell(VIC10K.vicregPct.toFixed(2), bold),
    cell(VIC10K.lplPct.toFixed(2), bold), cell(`+${VIC10K.gapPp.toFixed(2)}`, bold)]);
  return rows;
}

function backupVicreg() {
  const s = backup("vicreg", "Per seed: VICReg at (25, 25, 1) reads out below LPL",
    "Backup. VGG-11, CIFAR-10, 800 epochs, seeds 0–2, every block trained layer-locally with " +
    "VICReg at Bardes et al.'s default coefficients (25, 25, 1), no expander, and the same Adam " +
    "schedule as LPL. Block 8, probe fitted on the same 10 000 validation images as LPL and " +
    "scored on the 10 000 test images (test-eval-vicreg-val10k; summary_tables/" +
    "vicreg_val10k_vs_lpl.csv). Our first harness fitted VICReg's probe on the 40 000 training " +
    `images and gave ${pct(VIC40K.mean)} percent; re-scored on the identical 10k probe it is ` +
    `${VIC10K.vicregPct.toFixed(2)}, which is the number we use. VICReg peaks at block ` +
    `${VIC10K.peakBlock.replace("L", "")} (${VIC10K.peakPct.toFixed(1)} percent) and falls after ` +
    "it. n = 3 and untuned: this is a statement about this setting, not about VICReg. The paper " +
    "has no VICReg result.");
  s.addTable(zebra(vicregSeedRows()), { x: 0.6, y: 1.5, w: 7.4, colW: [1.6, 1.9, 1.9, 2.0], border: GRID,
    rowH: 0.5, valign: "middle" });
  statements(s, [
    "Same 10k validation probe as LPL, scored on the 10k test images.",
    `First harness (probe fitted on 40k training images): ${pct(VIC40K.mean)} %, superseded.`,
    `VICReg peaks at block ${VIC10K.peakBlock.replace("L", "")} (${VIC10K.peakPct.toFixed(1)} %), then falls.`,
    "Untuned, no expander, n = 3: about this setting, not VICReg in general.",
  ], { x: 8.3, y: 1.5, w: 4.5, h: 4.8 }, 17);
}

function backupTraining() {
  const s = backup("training", "Training curves: LPL is still rising slowly at epoch 800",
    // Epoch-level values are in results.md §2.6; they are not in a recorded CSV, so not quoted here.
    "Backup. Block-8 readout during training, on the validation split only. Supervised rises " +
    "fastest and keeps improving slowly to the end. LPL climbs through the whole run and is " +
    "still rising slowly at the last epoch, so a longer run might add a little. Pred. off peaks " +
    "early and then falls; Hebb. off collapses immediately.");
  addFitted(s, path.join(D.CONV, "training_curves.png"), D.HERO, "training curves");
}

function backupDifferences() {
  const s = backup("differences", "Where text and code differ, we followed the code",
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
  const s = backup("compute", "Nothing was tuned; where we left the paper's settings, we say so",
    "Backup. Setup, splits and compute. Hyperparameters are the paper's code values and nothing " +
    "was tuned. The protocol has two exceptions. The exploratory STL-10 Fig. 3 runs used " +
    `batch ${STL_PROTOCOL.batch} instead of ${PAPER_MORE.stl10Batch}, the full 100 000 unlabelled ` +
    `images and ${STL_PROTOCOL.epochs} epochs instead of ${PAPER_MORE.stl10Epochs}, because of the ` +
    "GPU budget. 3D Shapes ran 78 epochs instead of the notebook's 400. Every reported readout " +
    "comes from the one completed test evaluation, at the end. An earlier CPU evaluation was " +
    "aborted after scoring six checkpoints; it is kept in test-eval-aborted and none of its " +
    "scores is used.");
  bullets(s, [
    "CIFAR-10: 40k / 10k train / validation split; readouts from the one completed test evaluation (6 aborted CPU scores excluded)",
    "VGG-11 conv stack (8 blocks, no BN, ~9.2 M parameters); loss on each block's global-average-pooled output; the unpooled feature map is detached before the next block",
    "Adam (0.9, 0.999), lr 1e-3, 10-epoch warmup, cosine to 1e-6; weight decay 1.5e-6; batch 1 024 pairs; 800 epochs",
    `Exceptions: STL-10 Fig. 3 (exploratory): batch ${STL_PROTOCOL.batch}, 100k unlabelled images, 4k-image probe, ${STL_PROTOCOL.epochs} epochs; 3D Shapes (exploratory): 78 epochs`,
    "λ_Hebb = 1, λ_decorr = 10, ε = 1e-4; SimCLR-style augmentations (crop, flip, jitter, grayscale, blur); VICReg at its published defaults (25, 25, 1), untuned",
    "Probe: logistic regression, Adam 1e-3, 20 epochs, batch 512, raw features; fitted on validation, scored on test",
    "Compute: conv seeds 0–2 on NVIDIA H200, everything later on A100 MIG slices of the HPC; toy on a laptop CPU; MNIST, STDP and spiking runs on HPC CPUs; ImageNet-1k not run (disk quota)",
    "Seeds recorded for Python, NumPy, torch and loader workers in every run",
  ], { x: 0.6, y: 1.4, w: 12.1, h: 5.5 }, 15);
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

const BUILDERS = {
  hebbian: backupHebbian, ssl: backupSsl, lplRule: backupLplRule, derivation: backupDerivation,
  mapping: backupMapping, methods: backupMethods, paperFig2: backupPaperFig2, paperDeep: backupPaperDeep,
  paperSwap: backupPaperSwap, collapseToy: backupCollapseToy, crossover: backupCrossover,
  testTable: backupTestTable, collapse: backupCollapse, vicreg: backupVicreg,
  training: backupTraining, swapTable: backupSwapTable, spiking: backupSpiking,
  stdpFreq: backupStdpFrequency, stdpWindows: backupStdpWindows, phaseMap: backupPhaseMap,
  stl10: backupStl10, shapes: backupShapes, mnist: backupMnist, differences: backupDifferences,
  compute: backupCompute,
};

module.exports = {
  bref,
  addSlides() {
    for (const key of BACKUP_ORDER) BUILDERS[key]();
    references();
  },
};
