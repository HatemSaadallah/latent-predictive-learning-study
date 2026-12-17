// Section C (our reproduction: four core pillars), section D (wrap-up), backup slides and
// references. Every number of ours comes from build_deck's loaders or the loaders below
// (recorded CSVs, verdict files, test records and run metrics); the paper's values come from
// build_deck's PAPER and PAPER_MORE below. Main slides: one hero figure, one takeaway line.
"use strict";
const fs = require("fs");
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

// Paper values used only by the later workstreams, quoted (not ours). Sources: Table 1 (CIFAR-10
// end-to-end supervised; STL-10 layer-local LPL and supervised, pixels), the Fig. 3 text (STL-10
// Pred. off), N§4 (3D Shapes Kim & Mnih scores); research/papers/halvagal-zenke-2023-notes.md.
const PAPER_MORE = {
  supE2e: "87.1",
  supE2eSem: "0.2",
  stl10Lpl: "63.2",
  stl10LplSem: "0.3",
  stl10Sup: "70.8 ± 0.3",
  stl10Pred: "27.0 ± 0.2",
  stl10Pix: "31.6",
  stl10Batch: "1 024",
  stl10Epochs: "800",
  shapesKmLpl: "95.0 ± 0.8 %",
  shapesKmPix: "93.0 %",
  // ED Fig. 9c, Pred. off block-8 dimensionality, read by eye.
  dimPred: "27",
};
// The saved output of the authors' notebook "3 - Deep nets.ipynb" (dimensionality cell,
// CIFAR-10, one run, log axis), read by eye; results.md §2.5. Not ours and not the paper's figure.
const NOTEBOOK_PR = { lpl: "34", pred: "23" };

// ---------- recorded files of the later workstreams ----------
const EXPERIMENTS = path.join(__dirname, "..", "research", "experiments");
const CONV_RUNS = path.join(EXPERIMENTS, "convnet", "runs");
const SUMMARY_TABLES = path.join(EXPERIMENTS, "summary_tables");

function requireFile(file, writer) {
  if (!fs.existsSync(file)) throw new Error(`missing recorded file ${file} (written by ${writer})`);
  return file;
}

function readJsonl(file) {
  return fs.readFileSync(file, "utf8").split(/\r?\n/).filter((line) => line.trim())
    .map((line) => JSON.parse(line));
}

// Mean, s.d. and s.e.m. over seeds, one value per seed.
function seedStats(values) {
  const n = values.length;
  if (n < 2) throw new Error(`need at least two seeds, got ${n}`);
  const mean = values.reduce((sum, v) => sum + v, 0) / n;
  const sd = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (n - 1));
  return { mean, sd, sem: sd / Math.sqrt(n), min: Math.min(...values), max: Math.max(...values), n };
}

// Block-8 test readout of one condition from a single test-evaluation record.
function testBlock8(record, condition, seeds = null) {
  const rows = readJsonl(path.join(CONV_RUNS, record, "metrics.jsonl"))
    .filter((row) => row.condition === condition && (seeds === null || seeds.includes(row.seed)));
  if (rows.length === 0) throw new Error(`no ${condition} rows in ${record}`);
  return seedStats(rows.map((row) => row["test/probe_acc_l8"]));
}
const TABLE1 = {
  lplE2e: testBlock8("test-eval-e2e", "lpl_e2e"),
  supE2e: testBlock8("test-eval-e2e", "supervised_e2e"),
  contrastive: testBlock8("test-eval-contrastive", "contrastive"),
  // A3's frozen reference: layer-local LPL, seeds 0-2 (reproduction-plan.md §1.11, D-A5).
  lplSeeds012: testBlock8("test-eval", "lpl", [0, 1, 2]),
};

// Table 1 rows of slide 15, from the summary table, checked against the raw test records.
function loadTable1Summary() {
  const file = requireFile(path.join(SUMMARY_TABLES, "e2e_contrastive_summary.csv"),
    "the summary-table script");
  const byCondition = Object.fromEntries(D.readCsv(file).map((row) => [row.condition, row]));
  const at = (condition) => {
    const row = byCondition[condition];
    if (!row) throw new Error(`no ${condition} row in ${file}`);
    return { mean: +row.mean_pct, sem: +row.sem_pct, n: +row.n_seeds };
  };
  const rows = {
    lpl: at("lpl"), lplE2e: at("lpl_e2e"), contrastive: at("contrastive"), supE2e: at("supervised_e2e"),
  };
  const raw = { lpl: N.lpl, lplE2e: TABLE1.lplE2e, contrastive: TABLE1.contrastive, supE2e: TABLE1.supE2e };
  for (const [key, row] of Object.entries(rows)) {
    if (Math.abs(row.mean - 100 * raw[key].mean) > 0.01) {
      throw new Error(`${file}: ${key} ${row.mean} disagrees with the test record (${100 * raw[key].mean})`);
    }
  }
  return rows;
}
const T1 = loadTable1Summary();

// Extension #2, the apples-to-apples numbers: VICReg's probe fitted on the same 10k validation
// images as LPL's, scored on the 10k test images (test-eval-vicreg-val10k), next to LPL.
function loadVicregVal10k() {
  const record = requireFile(path.join(EXPERIMENTS, "table_s2", "runs", "test-eval-vicreg-val10k",
    "metrics.jsonl"), "the VICReg val-10k test evaluation");
  const rows = readJsonl(record).filter((row) => row.condition === "vgg11_vicreg_ll" &&
    row.probe_fit_split === "val_10k");
  const stats = seedStats(rows.map((row) => row["test/probe_acc_l8"]));
  const file = requireFile(path.join(SUMMARY_TABLES, "vicreg_val10k_vs_lpl.csv"), "the summary-table script");
  const byBlock = Object.fromEntries(D.readCsv(file).map((row) => [row.block, row]));
  const l8 = byBlock.L8;
  if (!l8) throw new Error(`no L8 row in ${file}`);
  if (Math.abs(+l8.vicreg_mean_n3_pct - 100 * stats.mean) > 0.01) {
    throw new Error(`${file} disagrees with ${record} on VICReg block 8`);
  }
  if (Math.abs(+l8.lpl_mean_n3_pct - 100 * TABLE1.lplSeeds012.mean) > 0.01) {
    throw new Error(`${file} disagrees with test-eval on LPL seeds 0-2`);
  }
  const seeds = [0, 1, 2].map((s) => ({
    seed: s, vicreg: +l8[`vicreg_s${s}_pct`], lpl: +l8[`lpl_s${s}_pct`], gap: +l8[`lpl_minus_vicreg_s${s}_pp`],
  }));
  const peak = Object.values(byBlock).reduce((best, row) =>
    (+row.vicreg_mean_n3_pct > +best.vicreg_mean_n3_pct ? row : best));
  return {
    stats, seeds, vicregPct: +l8.vicreg_mean_n3_pct, lplPct: +l8.lpl_mean_n3_pct,
    gapPp: +l8.lpl_minus_vicreg_mean_pp, peakBlock: peak.block, peakPct: +peak.vicreg_mean_n3_pct,
  };
}
const VIC10K = loadVicregVal10k();
const VIC = VIC10K.stats;
const VIC_FIGURE = requireFile(path.join(EXPERIMENTS, "table_s2", "figures", "vicreg_vs_lpl.png"),
  "table_s2_figures.py");

// The first VICReg harness fitted its probe on the 40k training images; kept only for backup
// B10, which says it was superseded by the identical 10k probe above.
function loadVicregTrain40k() {
  const runs = path.join(EXPERIMENTS, "table_s2", "runs");
  const rows = fs.readdirSync(runs)
    .map((dir) => path.join(runs, dir, "metrics.jsonl"))
    .filter((file) => fs.existsSync(file))
    .flatMap(readJsonl)
    .filter((row) => row.phase === "test" && row.condition === "vgg11_vicreg_ll");
  return seedStats(rows.map((row) => row["test/probe_acc_l8"]));
}
const VIC40K = loadVicregTrain40k();

// STL-10 Fig. 3: aggregates and verdicts written by stl10_ablation_figures.py.
function loadStl10() {
  const figures = path.join(EXPERIMENTS, "stl10", "figures");
  const table = {};
  for (const row of D.readCsv(path.join(figures, "summary.csv"))) {
    table[`${row.condition}|${row.block}|${row.metric}`] = row;
  }
  const at = (condition, metric, block = "8") => {
    const row = table[`${condition}|${block}|${metric}`];
    if (!row || row.mean === "") throw new Error(`no STL-10 ${metric} for ${condition} block ${block}`);
    return { mean: +row.mean, sem: +row.sem, n: +row.n };
  };
  const verdicts = JSON.parse(fs.readFileSync(path.join(figures, "verdicts.json"), "utf8")).verdicts;
  return {
    at, figure: requireFile(path.join(figures, "stl10_summary.png"), "stl10_ablation_figures.py"),
    supported: verdicts.filter((row) => row.status === "supported").length, total: verdicts.length,
  };
}
const STL = loadStl10();
const stlAcc = (condition, block) => STL.at(condition, "probe_acc", block);

// The STL-10 protocol as run (frozen config), so backups B7 and B13 state it from the file.
function loadStl10Protocol() {
  const config = fs.readFileSync(path.join(EXPERIMENTS, "stl10", "config.yaml"), "utf8");
  const value = (key) => {
    const match = new RegExp(`^${key}:\\s*(\\S+)`, "m").exec(config);
    if (!match) throw new Error(`no ${key} in stl10/config.yaml`);
    return match[1];
  };
  return { batch: value("batch_size"), epochs: value("epochs") };
}
const STL_PROTOCOL = loadStl10Protocol();

// 3D Shapes: validation and test rows of every run, with the hue-only rank correlations,
// as written to shapes3d_summary.csv; cross-checked against shapes3d_val_test.csv.
function loadShapes() {
  const file = requireFile(path.join(EXPERIMENTS, "shapes3d", "figures", "shapes3d_summary.csv"),
    "shapes3d_figures.py");
  const rows = D.readCsv(file);
  const stat = (split, condition, key) => {
    const picked = rows.filter((row) => row.split === split && row.condition === condition);
    if (picked.length === 0) throw new Error(`no 3D Shapes ${split} rows for ${condition} in ${file}`);
    return seedStats(picked.map((row) => +row[key]));
  };
  const check = requireFile(path.join(SUMMARY_TABLES, "shapes3d_val_test.csv"), "the summary-table script");
  for (const row of D.readCsv(check)) {
    if (Math.abs(stat(row.split, row.condition, "shape_linear_probe_accuracy").mean - +row.shape_mean) > 1e-4) {
      throw new Error(`${check} disagrees with ${file} for ${row.split} ${row.condition}`);
    }
  }
  return {
    runs: rows.filter((row) => row.split === "validation").length,
    shape: (condition, split = "validation") => stat(split, condition, "shape_linear_probe_accuracy"),
    km: (condition, split = "validation") => stat(split, condition, "disentanglement_score"),
    hueRho: (condition, split = "validation") => stat(split, condition, "mean_hue_rho"),
  };
}
const SHAPES = loadShapes();
const SHAPES_FIGURES = path.join(EXPERIMENTS, "shapes3d", "figures");

// MNIST toy digits (Supp. S4): verdicts written by mnist_figures.py.
const MNIST_RUN = path.join(EXPERIMENTS, "mnist", "runs", "mnist-s4-815120");
const MNIST_VERDICTS = JSON.parse(fs.readFileSync(path.join(MNIST_RUN, "verdicts.json"), "utf8"));
const MNIST_SUPPORTED = MNIST_VERDICTS.filter((row) => row.verdict === "supported").length;

// Extension #1: regime counts, and where the causal band changes sign on S1's σ² slice.
function loadPhase() {
  const cells = D.readCsv(path.join(D.STDP, "stdp_phase_diagram.csv"));
  const s1 = JSON.parse(fs.readFileSync(path.join(path.dirname(D.STDP), "config.resolved.json"), "utf8"))
    .analysis.s1;
  const count = (regime) => cells.filter((cell) => cell.regime === regime).length;
  const slice = cells.filter((cell) => +cell.initial_sigma2 === s1.initial_sigma2)
    .sort((a, b) => +a.initial_mean - +b.initial_mean);
  const flip = slice.findIndex((cell) => +cell.dw_causal_band < 0);
  if (flip < 1) throw new Error("the causal band does not change sign on the S1 slice");
  const topSigma2 = Math.max(...cells.map((cell) => +cell.initial_sigma2));
  const topRow = cells.filter((cell) => +cell.initial_sigma2 === topSigma2);
  const regimeOnSlice = (mean) => {
    const cell = slice.find((c) => +c.initial_mean === mean);
    if (!cell) throw new Error(`no phase cell at initial mean ${mean} on the S1 slice`);
    return cell.regime;
  };
  return {
    cells: cells.length, hebbian: count("CLASSIC_HEBBIAN"), ltp: count("ALL_LTP"),
    ltd: count("ALL_LTD"), anti: count("ANTI_HEBBIAN"),
    lastPositive: +slice[flip - 1].initial_mean, firstNegative: +slice[flip].initial_mean,
    topSigma2, topRowAllAnti: topRow.every((cell) => cell.regime === "ANTI_HEBBIAN"),
    regimeOnSlice,
  };
}
const PHASE = loadPhase();

// Fig. 5 spiking network: the K1-K7 verdicts and the per-condition aggregates over seeds, as
// written by spiking_figures.py.
const SPIKING_FIGURES = path.join(EXPERIMENTS, "spiking", "figures");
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

// ---------- guards: the slides state these outcomes ----------
// The spiking slide says every run finished and every criterion held in every seed.
if (SPIKES.done !== SPIKES.planned || SPK.supported !== SPK.total) {
  throw new Error("Fig. 5 runs or K1-K7 verdicts changed: rewrite the spiking slide before building");
}
// The STDP slide's wording assumes this pattern of verdicts, a depressing window that peaks
// just below zero, and seeds that give identical curves (one deterministic run).
if (STDPN.S1 !== "falsified" || STDPN.S2 !== "supported" || STDPN.S3 !== "supported" ||
  STDPN.causal >= 0 || STDPN.anticausal >= 0 || STDPN.windowMax >= 0 || !STDPN.identical ||
  !(STDPN.s3LowWindowMean > 0 && STDPN.s3HighWindowMean < 0)) {
  throw new Error("STDP verdicts changed: rewrite the STDP slide before building");
}
// The phase-diagram slide says: S1's point is the first cell past the sign change, 10-15 Hz on
// that slice is classic Hebbian, and the whole top-variance row is anti-Hebbian.
if (PHASE.firstNegative !== STDPN.s1Mean || !PHASE.topRowAllAnti ||
  ![10, 12, 15].every((mean) => PHASE.regimeOnSlice(mean) === "CLASSIC_HEBBIAN")) {
  throw new Error("STDP phase map changed: rewrite the phase-diagram slide before building");
}
// The VICReg slide says Pred. off < LPL in every seed-mean, the opposite of ED Fig. 9c.
if (!(N.prPred.mean < N.prLpl.mean)) throw new Error("slide 16 says Pred. off < LPL in dimensionality");
// The Table 1 slide says every row is within 1.5 points of the paper.
const TABLE1_PAPER = { lpl: PAPER.lpl, lplE2e: PAPER.endToEnd, contrastive: PAPER.contrastive,
  supE2e: PAPER_MORE.supE2e };
const TABLE1_TOLERANCE = 1.5;
for (const [key, paper] of Object.entries(TABLE1_PAPER)) {
  if (Math.abs(T1[key].mean - Number(paper)) > TABLE1_TOLERANCE) {
    throw new Error(`Table 1 row ${key} is more than ${TABLE1_TOLERANCE} points from the paper`);
  }
}
// The swap slide says our drops are smaller than the paper's, at roughly half its size.
const swapDrop = (value) => 1 - value;
const PAPER_SWAP_DROP = swapDrop(Number(PAPER.swapEnd));
for (const run of ["notebook", "stl10"]) {
  const ratio = swapDrop(swapAt(run).mean) / PAPER_SWAP_DROP;
  if (!(ratio > 0.4 && ratio < 0.7)) throw new Error(`swap slide says "about half": ${run} ratio ${ratio}`);
}
// Backup B7 says every STL-10 criterion held and Pred. off is the more dimensional.
if (STL.supported !== STL.total ||
  !(STL.at("pred_off", "dim_pr").mean > STL.at("lpl", "dim_pr").mean)) {
  throw new Error("STL-10 verdicts or the Pred. off > LPL ordering changed: rewrite backup B7");
}
// Extension #2: slide 16 says LPL is ahead in every seed on the 10k probe, and VICReg learns.
if (!(VIC10K.seeds.every((s) => s.gap > 0) && VIC.min > N.pix.mean + 0.05)) {
  throw new Error("Extension #2 outcome changed: rewrite the VICReg wording");
}
// 3D Shapes: backup B8 says D1 misses its 0.95 cutoff, pixels read shape best, D2 holds, and
// LPL's hue-only rank correlation is far above both controls on both splits.
const D1_CUTOFF = 0.95;
const shapesLpl = SHAPES.shape("lpl");
const shapesPix = SHAPES.shape("pixels");
const hueAhead = ["validation", "test"].every((split) => ["pred_off", "pixels"].every((c) =>
  SHAPES.hueRho("lpl", split).min > SHAPES.hueRho(c, split).max + 0.5));
if (!(shapesLpl.max < D1_CUTOFF && shapesPix.min > shapesLpl.max &&
  SHAPES.km("lpl").min > SHAPES.km("pixels").mean + 0.01 && hueAhead)) {
  throw new Error("3D Shapes outcome changed: rewrite backup B8");
}
// Backup B9 says every MNIST criterion held.
if (MNIST_SUPPORTED !== MNIST_VERDICTS.length) throw new Error("MNIST verdicts changed: rewrite backup B9");

// ---------- main slides ----------
function mySingleNeuron() {
  const s = content(D.SEC_C, "Our LPL neuron stays selective at every noise level",
    "[1:05] Now our own results. We rebuilt four core pieces of the paper, each with pass or fail " +
    "criteria written before running. First, the single neuron. This is our Figure 2b: " +
    `selectivity against noise, with ${TOYN.seeds} seeds per point, and the paper's digitized ` +
    `curve as hollow markers. LPL, in pink, stays between ${f2(TOYN.chiMin)} and ` +
    `${f2(TOYN.chiMax)} across ${Math.round(Math.log10(TOYN.sigmaMax / TOYN.sigmaMin))} orders ` +
    "of magnitude of noise. The Hebbian-only rule and Oja drop near zero above sigma y of about " +
    "one, where the variance of y passes that of x, right on top of the paper's squares. One LPL " +
    "seed dips at a high noise level, which the paper doesn't show. Otherwise, this panel " +
    "reproduces the paper's figure almost point for point. The extended data version with " +
    "crossover transitions, Extended Data Figure 8, also reproduces; it's in backup B1. That's " +
    "the first check passed.");
  hero(s, path.join(D.TOY, "fig2b_selectivity_vs_noise.png"), "our Fig 2b");
  takeaway(s, [
    { text: `LPL χ ${f2(TOYN.chiMin)}–${f2(TOYN.chiMax)} at every σ`, options: { color: D.LPL, bold: true } },
    { text: "y", options: { color: D.LPL, bold: true, subscript: true } },
    { text: ` (paper ≈ ${PAPER.chi})  ·  Hebbian-only rules flip near σ` },
    { text: "y", options: { subscript: true } },
    { text: " ≈ 1" },
  ]);
}

function mySingleNeuronCollapse() {
  const s = content(D.SEC_C, "Without the Hebbian term, the neuron goes silent",
    `[0:40] Figure 2c, at sigma y equal to one. LPL's activity settles at ${f2(TOYN.actLpl)}. ` +
    "Hebbian-only stays active. Predictive-only collapses towards zero, ending at about " +
    `${sci(TOYN.actHebbOff)} after ${TOYN.lastStep} steps. So without the Hebbian term, the ` +
    "neuron simply switches itself off. Every single-neuron prediction we wrote down in advance " +
    "held, including the crossover sweep. One lesson for us: the selectivity measure is " +
    "scale-free, so the collapsed neuron still scores well on selectivity. You have to look at " +
    "activity to see the collapse. That's why we always report both.");
  hero(s, path.join(D.TOY, "fig2c_activity_over_training.png"), "our Fig 2c");
  takeaway(s, [
    { text: `Predictive-only activity → ${sci(TOYN.actHebbOff)}`, options: { color: D.PRED, bold: true } },
    { text: ` (LPL ${f2(TOYN.actLpl)}): collapse shows in activity, not in selectivity` },
  ]);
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

function myTable1() {
  const lplSem = T1.lpl.sem;
  const gap = Math.abs(T1.lpl.mean - Number(PAPER.lpl));
  const inside = gap <= 2 * Math.hypot(lplSem, Number(PAPER.lplSem)) ? "inside" : "outside";
  const s = content(D.SEC_C, "CIFAR-10: all four Table 1 rows land within 1.5 points of the paper",
    "[1:05] Second, the deep network: a VGG-11 trained on CIFAR-10, four seeds per " +
    "condition, every number scored once on the test set. On the left is linear readout at every " +
    "layer; the hollow circles are the paper's LPL values, and they sit on our pink curve. On the " +
    `right is Table 1. Trained layer by layer with LPL, we reach ${T1.lpl.mean.toFixed(1)} percent; ` +
    `the paper reports ${PAPER.lpl}. That gap is ${inside} the seed noise. Trained end to end, LPL ` +
    `reaches ${T1.lplE2e.mean.toFixed(1)} against ${PAPER.endToEnd}. Layer-local contrastive ` +
    `learning reaches ${T1.contrastive.mean.toFixed(1)} against ${PAPER.contrastive}, and it sits ` +
    "above LPL, as in the paper. Supervised end-to-end training is the ceiling, at " +
    `${T1.supE2e.mean.toFixed(1)} against ${PAPER_MORE.supE2e}. So all four rows of the table land ` +
    "within about one and a half points of the published values, and the ordering between them " +
    "is the same.");
  hero(s, path.join(D.CONV, "readout_by_layer.png"), "our readout by layer", D.HERO_LEFT);
  s.addTable(table1Rows(), { x: 6.9, y: 2.0, w: 6.0, colW: [3.2, 1.4, 1.4], rowH: 0.75,
    fontFace: D.BODY, border: { type: "none" }, valign: "middle", margin: 0 });
  statements(s, [`Mean of ${T1.lpl.n} seeds, test set; paper values from its Table 1.`],
    { x: 6.9, y: 5.9, w: 6.0, h: 0.4 }, 14);
  takeaway(s, [
    { text: `LPL ${T1.lpl.mean.toFixed(1)} %`, options: { color: D.LPL, bold: true } },
    { text: ` (paper ${PAPER.lpl})  ·  same ordering as Table 1, every row within ${TABLE1_TOLERANCE} points` },
  ]);
}

function myCifarFindings() {
  const prLpl = N.prLpl.mean.toFixed(1);
  const prPred = N.prPred.mean.toFixed(1);
  const vic = VIC10K.vicregPct.toFixed(1);
  const lpl = VIC10K.lplPct.toFixed(1);
  const gap = VIC10K.gapPp.toFixed(2);
  const s = content(D.SEC_C, "Default layer-local VICReg reads out below LPL, block by block and at L8",
    "[1:15] Beyond the table, our own extension on CIFAR-10, in the figure. We swapped LPL's " +
    "loss for VICReg, its closest machine-learning cousin, under the same layer-local " +
    "constraint, and read out every block with a linear probe. On the left, the readout " +
    "curves; on the right, block 8. At VICReg's default coefficients, it scores " +
    `${vic} percent at block 8, against ${lpl} for LPL on the same three seeds and the same ` +
    `10,000-image probe, a gap of ${gap} points, and every seed agrees. VICReg was not tuned, ` +
    "so this is about this setting only. One mismatch to flag, shown in backup B6. The paper's " +
    "Extended Data Figure 9c gives LPL's last layer a dimensionality of about " +
    `${PAPER.dimLpl}, below the network without the predictive term, at about ` +
    `${PAPER_MORE.dimPred}. We measure ${prLpl} and ${prPred}: the opposite order, in every ` +
    `seed. The authors' own notebook shows about ${NOTEBOOK_PR.lpl} and ${NOTEBOOK_PR.pred}, ` +
    "as we do. So we reproduce the released code, not the published panel.");
  hero(s, VIC_FIGURE, "VICReg against LPL, CIFAR-10");
  // Non-breaking spaces keep each unit on the line of its number.
  takeaway(s, [
    { text: "VICReg (25, 25, 1): ", options: { color: D.VICREG, bold: true } },
    { text: `${vic} % vs LPL ${lpl} %, +${gap} pp   ·   ` },
    { text: "Dimensionality (B6): ", options: { color: D.MISMATCH, bold: true } },
    { text: `ours ${prLpl}, paper ≈ ${PAPER.dimLpl}` },
  ]);
}

function mySwap() {
  const planned = swapAt("planned");
  const dropPct = (run) => Math.round(100 * swapDrop(swapAt(run).mean));
  const s = content(D.SEC_C, "Swap: our planned protocol failed; the authors' works, post hoc",
    "[1:05] Third, the link to biology, the swap experiment. We fixed the protocol and " +
    "the pass criteria before running, reading the training of the added layer from the paper's " +
    `Methods. That run failed: selectivity at the swap position ended at ${f2(planned.mean)} of ` +
    `its starting value, where the paper shows about ${PAPER.swapEnd}. That verdict stands. ` +
    "Afterwards, we found the authors' own notebook, which trains the added layer differently. " +
    `Ported over, it meets every criterion in every seed: ${f2(swapAt("notebook").mean)} on ` +
    `CIFAR-10, and ${f2(swapAt("stl10").mean)} on STL-10, the paper's dataset, shown here. ` +
    "Without the predictive term, selectivity stays near " +
    `${f2(SWAPS.stl10("pred_off", "selectivity_end/swap").mean)}. But two caveats. These passing ` +
    "runs are post hoc, chosen after we saw the failure. And the drop is only about half the " +
    `paper's: we lose ${dropPct("notebook")} to ${dropPct("stl10")} percent of selectivity, the ` +
    `paper about ${Math.round(100 * PAPER_SWAP_DROP)}.`);
  hero(s, path.join(D.SWAP_STL10_DIR, "swap_selectivity.png"),
    "our swap figure, STL-10, authors' notebook protocol");
  takeaway(s, [
    { text: "Fixed in advance: ", options: { color: D.MISMATCH, bold: true } },
    { text: `${f2(planned.mean)}, failed   ·   ` },
    { text: "Authors' protocol, post hoc: ", options: { color: D.LPL, bold: true } },
    { text: `${f2(swapAt("notebook").mean)} / ${f2(swapAt("stl10").mean)}   ·   paper ≈ ${PAPER.swapEnd}` },
  ]);
}

// Figures of one height side by side, centred as a group, so no gap opens between them.
function heroRow(slide, figures, y, h, gap = 0.3) {
  const widths = figures.map(([file]) => {
    const { w, h: pixelH } = D.pngSize(file);
    return (w / pixelH) * (h - 2 * D.MAT_PAD) + 2 * D.MAT_PAD;
  });
  const total = widths.reduce((sum, w) => sum + w, 0) + gap * (figures.length - 1);
  let x = (D.W - total) / 2;
  figures.forEach(([file, name], i) => {
    hero(slide, file, name, { x, y, w: widths[i], h });
    x += widths[i] + gap;
  });
}

function mySpikingStdp() {
  const lplRate = SPK.at("lpl", "rate/exc_mean").mean;
  const rateRatio = Math.round(SPK.at("inhib_off", "rate/exc_mean").mean / lplRate);
  const s = content(D.SEC_C, "The spiking network reproduces; STDP replicates two effects of three",
    "[1:10] Fourth: does the rule still work with spikes? We ran both of the paper's " +
    "spiking experiments with the authors' own simulator, unchanged. On top is the Figure 5 " +
    `network: ${SPIKES.done} runs, five conditions times four seeds, and all ${SPK.total} criteria ` +
    "we fixed in advance hold in every seed. With LPL, the weights prefer the slow input signals. " +
    "Without the Hebbian term, the network falls silent. Without inhibition, it fires " +
    `${rateRatio} times faster and loses dimensionality. Below is the STDP protocol, Figure 6, ` +
    `from one deterministic run: the ${STDPN.nSeeds} seeds give identical curves, so it counts ` +
    "once. Frequency dependence and metaplasticity both replicate. The timing window does not. " +
    `At the default initial rate estimate of ${STDPN.s1Mean} hertz, both causal and anti-causal ` +
    "pairings depress the synapse, so the window we predicted is falsified. On the left is that " +
    `window: its peak sits at ${STDPN.peakMs} milliseconds, still just below zero.`);
  hero(s, path.join(SPIKING_FIGURES, "spiking_summary.png"), "our Fig 5d-h spiking summary",
    { x: 0.4, y: 1.2, w: 12.53, h: 3.0 });
  heroRow(s, [
    [path.join(D.STDP, "fig6a_stdp_window.png"), "our Fig 6a STDP window"],
    [path.join(D.STDP, "fig6_frequency.png"), "our Fig 6 frequency dependence"],
  ], 4.3, 2.25);
  takeaway(s, [
    { text: "Spiking network: ", options: { color: D.LPL, bold: true } },
    { text: `${SPK.supported} of ${SPK.total} criteria, ${SPK.nSeeds} seeds   ·   STDP: frequency, metaplasticity ✓   ·   ` },
    { text: `window at ${STDPN.s1Mean} Hz ✗`, options: { color: D.MISMATCH, bold: true } },
  ]);
}

function myPhaseDiagram() {
  const s = content(D.SEC_C, "Extension: the STDP window flips sign with the initial rate estimate",
    "[1:00] So we asked why the window fails, and this became our first extension. No new " +
    `simulations: we sorted all ${PHASE.cells} settings of the authors' own sweep by the sign of ` +
    "the weight change for causal and anti-causal pairings. Green is classic Hebbian, orange all " +
    "potentiation, blue all depression, pink anti-Hebbian. Along the slice on the right, the " +
    "causal change falls as the initial rate estimate rises, and crosses zero between " +
    `${PHASE.lastPositive} and ${PHASE.firstNegative} hertz. Between 10 and 15 hertz we get the ` +
    `textbook biphasic window. The default of ${STDPN.s1Mean} sits just past the boundary. And at ` +
    `an initial variance estimate of ${PHASE.topSigma2}, the whole top row flips to anti-Hebbian. ` +
    "Our reading, a hypothesis: it acts like a BCM sliding threshold. This map is post hoc and " +
    "descriptive, so the falsified verdict stands.");
  hero(s, path.join(D.STDP, "stdp_phase_diagram.png"), "our STDP phase diagram (Extension 1)");
  takeaway(s, [
    { text: "10–15 Hz: biphasic Hebbian", options: { color: D.DECORR, bold: true } },
    { text: `   ·   ${STDPN.s1Mean} Hz: just past the boundary   ·   ` },
    { text: `σ² = ${PHASE.topSigma2}: anti-Hebbian`, options: { color: D.LPL, bold: true } },
  ]);
}

function takeaways() {
  const s = content(D.SEC_D, "What reproduced, what diverged, and what is in backup",
    "[1:00] To sum up. What reproduced cleanly: the single neuron picks the slow feature, and " +
    "each term prevents its own failure. The deep network matches Table 1, within about a point " +
    "and a half on all four rows. And the spiking network passes all seven of its criteria. What " +
    "diverged, and we've shown you each: the dimensionality of LPL's last layer matches the " +
    "authors' notebook but not their published figure. The STDP window fails at the default " +
    "setting, which our phase map explains only after the fact. And the swap effect appears only " +
    "with the authors' protocol, post hoc, at about half the size. Three smaller studies are in " +
    "backup, with their own caveats: MNIST is sound; STL-10 and 3D Shapes are exploratory. " +
    "Augmentations still stand in for time. Thank you; we're happy to take questions.");
  summaryColumn(s, 0, "Reproduced", D.LPL, [
    ["Single neuron", `χ ${f2(TOYN.chiMin)}–${f2(TOYN.chiMax)} at every noise level`],
    ["Table 1, CIFAR-10", `all four rows within ${TABLE1_TOLERANCE} points`],
    ["Spiking network", `${SPK.supported} of ${SPK.total} criteria, ${SPK.nSeeds} seeds`],
  ]);
  summaryColumn(s, 1, "Diverged", D.MISMATCH, [
    ["Dimensionality", `ours ${N.prLpl.mean.toFixed(0)}, notebook ≈ ${NOTEBOOK_PR.lpl}, paper ≈ ${PAPER.dimLpl}`],
    ["STDP window", `falsified at ${STDPN.s1Mean} Hz; post hoc map explains it`],
    ["Swap", "authors' protocol only, post hoc, about half the paper's drop"],
  ]);
  summaryColumn(s, 2, "In backup", D.MUTED, [
    ["MNIST", "sound"],
    ["STL-10, 3D Shapes", "exploratory"],
    ["B1–B13", "every table, protocol and difference"],
  ]);
  s.addText("Thanks, questions?", {
    x: 0.6, y: 5.75, w: 12.1, h: 0.9, fontFace: D.HEAD, fontSize: 36, bold: true, color: D.INK,
    align: "center", valign: "middle", margin: 0, isTextBox: true,
  });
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
    x: 0.6 + index * (width + 0.275), y: 1.5, w: width, h: 4.0, fontFace: D.BODY, margin: 0,
    valign: "top", isTextBox: true,
  });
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
  const s = content(D.SEC_X, "B2 · CIFAR-10 last-layer test readout, every condition, next to Table 1",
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
  const s = content(D.SEC_X, "B3 · Only the authors' notebook protocol meets the swap criteria",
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

function backupStdp() {
  const s = content(D.SEC_X, "B4 · The STDP window turns positive at lower initial means",
    "Backup. Left: dependence on the initial mean estimate. Right: windows across initial " +
    "variances and initial means, as in ED Fig. 7. At the pre-registered variance, low initial " +
    "means give a positive causal peak; at the pre-registered mean the peak stays just below " +
    "zero, which is why the window criterion fails. One deterministic run: the three seeds give " +
    "identical curves.");
  addFitted(s, path.join(D.STDP, "fig6_initial_mean.png"), { x: 0.4, y: 1.3, w: 4.6, h: 5.4 }, "our Fig 6 initial mean");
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
  const s = content(D.SEC_X, `B5 · Fig. 5 network: all ${SPK.total} criteria hold in all ${SPK.nSeeds} seeds`,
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
  const s = content(D.SEC_X, "B6 · CIFAR-10: two ablations collapse; Pred. off stays below LPL in dimensionality",
    "Backup, the CIFAR-10 collapse diagnostics on the test images. Decorr. off has a last-layer " +
    `participation ratio of ${N.prDec.mean.toFixed(1)}. Hebb. off is ` +
    `${Math.round(lplAct(8) / hebbAct(8))} times less active than LPL at block 8, with ` +
    `${pct(agg("test/dead_frac", "hebb_off", 8).mean)} percent dead units. Two pre-registered ` +
    `criteria fail: the dimensionality ordering, because Pred. off (${N.prPred.mean.toFixed(0)}) sits below LPL ` +
    `(${N.prLpl.mean.toFixed(0)}) where the paper reads about ${PAPER_MORE.dimPred} against ${PAPER.dimLpl}; and the block-1 activity drop, ` +
    `because block 1 of Hebb. off keeps ${pct(hebbAct(1) / lplAct(1))} percent of LPL's activity. ` +
    "We measured both exactly as the paper's code does, and both match the output saved in the " +
    "authors' notebook. On STL-10 (B7) the paper's ordering holds.");
  addFitted(s, path.join(D.CONV, "collapse_diagnostics.png"), D.HERO, "our collapse diagnostics");
  takeaway(s, [
    { text: "Matches: ", options: { color: D.DECORR, bold: true } },
    { text: `Decorr. off PR ${N.prDec.mean.toFixed(1)}, Hebb. off silent   ` },
    { text: "Mismatch: ", options: { color: D.MISMATCH, bold: true } },
    { text: `LPL PR ${N.prLpl.mean.toFixed(0)}, notebook ≈ ${NOTEBOOK_PR.lpl}, paper ≈ ${PAPER.dimLpl}` },
  ]);
}

function backupStl10() {
  const n = stlAcc("lpl").n;
  const s = content(D.SEC_X, "B7 · STL-10, exploratory, modified protocol: each ablation fails its own way",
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
  const s = content(D.SEC_X, "B8 · 3D Shapes, exploratory: LPL tracks hue order, but pixels read shape best",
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
  const s = content(D.SEC_X, "B9 · MNIST toy digits, sound: LPL follows whichever feature is slow",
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
  const s = content(D.SEC_X, "B10 · Extension #2: VICReg at default coefficients (25, 25, 1) scores lower",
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
  const s = content(D.SEC_X, "B11 · Training curves: LPL is still rising slowly at epoch 800",
    // Epoch-level values are in results.md §2.6; they are not in a recorded CSV, so not quoted here.
    "Backup. Block-8 readout during training, on the validation split only. Supervised rises " +
    "fastest and keeps improving slowly to the end. LPL climbs through the whole run and is " +
    "still rising slowly at the last epoch, so a longer run might add a little. Pred. off peaks " +
    "early and then falls; Hebb. off collapses immediately.");
  addFitted(s, path.join(D.CONV, "training_curves.png"), D.HERO, "training curves");
}

function backupDifferences() {
  const s = content(D.SEC_X, "B12 · Where text and code differ, we followed the code",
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
  const s = content(D.SEC_X, "B13 · Nothing was tuned; where we left the paper's settings, we say so",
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

module.exports = {
  addResultSlides() {
    for (const make of [mySingleNeuron, mySingleNeuronCollapse, myTable1, myCifarFindings,
      mySwap, mySpikingStdp, myPhaseDiagram, takeaways, backupCrossover, backupTestTable,
      backupSwapTable, backupStdp, backupSpiking, backupCollapse, backupStl10, backupShapes,
      backupMnist, backupVicreg, backupTraining, backupDifferences, backupCompute, references]) {
      make();
    }
  },
};
