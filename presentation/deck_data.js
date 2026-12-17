// Every recorded number the results and backup slides use: loaders for the later workstreams
// (recorded CSVs, verdict files, test records and run metrics) and the guards that stop the
// build when an outcome the slides state no longer matches the data. The paper's values come
// from build_deck's PAPER and PAPER_MORE below.
"use strict";
const fs = require("fs");
const path = require("path");
const D = require("./build_deck");

const { N, pct } = D;
const { PAPER, STDPN, SPIKES, swapAt } = D;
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

// Table 1 rows of the CIFAR-10 slide, from the summary table, checked against the raw test records.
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
  // Slide 11 says LPL is ahead in every seed.
  if (seeds.some((row) => !(row.gap > 0))) throw new Error(`LPL is not ahead of VICReg in every seed: ${file}`);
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

// The first VICReg harness fitted its probe on the 40k training images; kept only for the
// VICReg backup, which says it was superseded by the identical 10k probe above.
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

// The STL-10 protocol as run (frozen config), so the backups state it from the file.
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
    sliceHebbian: slice.filter((cell) => cell.regime === "CLASSIC_HEBBIAN").map((cell) => +cell.initial_mean),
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
if (!(N.prPred.mean < N.prLpl.mean)) throw new Error("the VICReg and summary slides say Pred. off < LPL in dimensionality");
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
// The STL-10 backup says every STL-10 criterion held and Pred. off is the more dimensional.
if (STL.supported !== STL.total ||
  !(STL.at("pred_off", "dim_pr").mean > STL.at("lpl", "dim_pr").mean)) {
  throw new Error("STL-10 verdicts or the Pred. off > LPL ordering changed: rewrite the STL-10 backup");
}
// Extension #2: the VICReg slide says LPL is ahead in every seed on the 10k probe, and VICReg learns.
if (!(VIC10K.seeds.every((s) => s.gap > 0) && VIC.min > N.pix.mean + 0.05)) {
  throw new Error("Extension #2 outcome changed: rewrite the VICReg wording");
}
// 3D Shapes: the backup says D1 misses its 0.95 cutoff, pixels read shape best, D2 holds, and
// LPL's hue-only rank correlation is far above both controls on both splits.
const D1_CUTOFF = 0.95;
const shapesLpl = SHAPES.shape("lpl");
const shapesPix = SHAPES.shape("pixels");
const hueAhead = ["validation", "test"].every((split) => ["pred_off", "pixels"].every((c) =>
  SHAPES.hueRho("lpl", split).min > SHAPES.hueRho(c, split).max + 0.5));
if (!(shapesLpl.max < D1_CUTOFF && shapesPix.min > shapesLpl.max &&
  SHAPES.km("lpl").min > SHAPES.km("pixels").mean + 0.01 && hueAhead)) {
  throw new Error("3D Shapes outcome changed: rewrite the 3D Shapes backup");
}
// The MNIST backup says every MNIST criterion held.
if (MNIST_SUPPORTED !== MNIST_VERDICTS.length) throw new Error("MNIST verdicts changed: rewrite the MNIST backup");
const range = (a, digits = 2) => `${a.min.toFixed(digits)}–${a.max.toFixed(digits)}`;

// The single-neuron fixed point (slide 8), from the toy config. In expectation the loss is
// c_u‖w‖² − log(v_u‖w‖²) + (η_w/2)‖w‖² along a unit direction u, so the weights point where
// (c_u + η_w/2)/v_u is least and ‖w‖² = 1/(c_u + η_w/2). For the slow input x (clusters ±1,
// jitter σ_x) c = σ_x², v = 1 + σ_x²; for the fast noise y, c = v = σ_y². Mean |z| ≈ ‖w‖, so
// the predicted LPL activity must match the measured Fig. 2c plateau.
function loadToyTheory() {
  const config = fs.readFileSync(path.join(EXPERIMENTS, "toy", "config.yaml"), "utf8");
  const value = (key) => {
    const match = config.match(new RegExp(`^\\s*${key}:\\s*([0-9.eE+-]+)`, "m"));
    if (!match) throw new Error(`toy config has no ${key}`);
    return Number(match[1]);
  };
  const centre = value("cluster_centre");
  const sigmaX = value("sigma_x");
  const decay = value("weight_decay");
  const half = decay / 2;
  const theory = {
    sigmaX, decay, half,
    changeX: sigmaX ** 2,
    varX: centre ** 2 + sigmaX ** 2,
    costX: (sigmaX ** 2 + half) / (centre ** 2 + sigmaX ** 2),
    norm: 1 / Math.sqrt(sigmaX ** 2 + half),
    flipSigma: Math.sqrt(centre ** 2 + sigmaX ** 2),
  };
  if (Math.abs(theory.norm - D.TOYN.actLpl) / D.TOYN.actLpl > 0.02) {
    throw new Error(`predicted LPL activity ${theory.norm} is not within 2 % of the measured ${D.TOYN.actLpl}`);
  }
  return theory;
}
const TOY_THEORY = loadToyTheory();

module.exports = {
  TOY_THEORY,
  pm, sci, TABLE_HEAD, tableCell, GRID, zebra, range, PAPER_MORE, NOTEBOOK_PR, EXPERIMENTS,
  TABLE1, T1, TABLE1_TOLERANCE, VIC10K, VIC, VIC40K, VIC_FIGURE, STL, stlAcc, STL_PROTOCOL,
  SHAPES, SHAPES_FIGURES, D1_CUTOFF, MNIST_RUN, MNIST_VERDICTS, MNIST_SUPPORTED, PHASE,
  SPIKING_FIGURES, SPK, swapDrop, PAPER_SWAP_DROP,
};
