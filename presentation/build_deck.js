// Builds the 20-minute talk deck (card r0020): presentation/lpl_talk.pptx, and the speaker
// script presentation/script.md.
// Usage, from presentation/: npm install && node build_deck.js
// Slide order follows outline.md; timings and speakers come from each slide's script object. Every number of ours is read at build time from a
// recorded file (aggregate CSVs, verdict CSVs, run configs); the paper's published values live
// in one place, PAPER below, each with its source.
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const SCRIPT = require("./deck_script");

const ROOT = path.resolve(__dirname, "..");
const ASSETS = path.join(__dirname, "assets");
const EXPERIMENTS = path.join(ROOT, "research/experiments");
const TOY = path.join(EXPERIMENTS, "toy/figures");
const CONV = path.join(EXPERIMENTS, "convnet/figures");
const SWAP = path.join(EXPERIMENTS, "swap/figures");
const STDP_RUN = path.join(EXPERIMENTS, "stdp/runs/stdp-fig6-813941");
const STDP = path.join(STDP_RUN, "figures");
const SPIKING = path.join(EXPERIMENTS, "spiking");
const OUT = path.join(__dirname, "lpl_talk.pptx");
const SCRIPT_OUT = path.join(__dirname, "script.md");

// Dark mode: one slate canvas on every master, off-white text, and brightened Okabe-Ito
// accents so each term keeps the colour it has in the schematics while staying legible.
const BG = "0F172A";
const INK = "F8FAFC";
const MUTED = "94A3B8";
const RULE = "334155";
const DARK = BG;
const LPL = "F472B6";
const PRED = "38BDF8";
const HEBB = "FB923C";
const DECORR = "34D399";
const MISMATCH = "F87171";
// VICReg is brown in its figure; a lighter tan of it reads on the dark canvas.
const VICREG = "D4A373";
// The figures have white backgrounds; a tight light mat frames them on the dark canvas.
const MAT = "FFFFFF";
const MAT_PAD = 0.06;
const TABLE_HEAD_FILL = "1E293B";
const TABLE_ROW_FILLS = [BG, "162033"];
const TABLE_TEXT = "E2E8F0";
const HEAD = "Cambria";
const BODY = "Calibri";
const W = 13.333;
const H = 7.5;
const PAPER_CREDIT = "Halvagal & Zenke 2023, Nat. Neurosci.";

// The paper's published values, quoted (not ours, so not in our CSVs). Sources: Table 1 and
// Table S1 (readout, s.e.m., n = 4), ED Fig. 9a-b (ablations, dimensionality, read by eye),
// Fig. 2b (single-neuron selectivity), Fig. 4b (swap, read by eye); see
// research/papers/halvagal-zenke-2023-notes.md.
// Values read off a figure by eye are marked with "≈" where they are shown.
const PAPER = {
  lpl: "59.4",
  lplSem: "0.4",
  sup: "81.7",
  supSem: "0.2",
  pix: "35.9",
  endToEnd: "70.4",
  contrastive: "67.4",
  shuf: "36",
  pred: "21",
  dec: "21",
  hebb: "10",
  dimLpl: "14.5",
  chi: "0.73",
  swapEnd: "0.3",
  swapNonswap: "1.03",
  swapControl: "0.93",
};

// ---------- recorded files ----------
// Splits one CSV line, keeping commas inside double-quoted cells (the verdict details).
function parseCsvLine(line) {
  const cells = [];
  let cell = "";
  let quoted = false;
  for (const ch of line) {
    if (ch === '"') {
      quoted = !quoted;
    } else if (ch === "," && !quoted) {
      cells.push(cell);
      cell = "";
    } else {
      cell += ch;
    }
  }
  cells.push(cell);
  return cells;
}

function readCsv(file) {
  const [header, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = parseCsvLine(header);
  return lines.map((line) => {
    const cells = parseCsvLine(line);
    return Object.fromEntries(keys.map((k, i) => [k, cells[i]]));
  });
}

function loadAggregates() {
  const table = {};
  for (const row of readCsv(path.join(CONV, "convnet_aggregates.csv"))) {
    table[`${row.metric}|${row.condition}|${row.block}`] = row;
  }
  return (metric, condition, block) => {
    const row = table[`${metric}|${condition}|${block}`];
    if (!row) throw new Error(`no aggregate ${metric} ${condition} ${block}`);
    return { mean: +row.mean, sd: +row.sd, min: +row.min, max: +row.max, n: +row.n_seeds };
  };
}
const agg = loadAggregates();
const pct = (v) => (100 * v).toFixed(1);
const f2 = (v) => v.toFixed(2);
const test8 = (c) => agg("test/probe_acc", c, 8);
const N = {
  lpl: test8("lpl"),
  sup: test8("supervised"),
  pred: test8("pred_off"),
  hebb: test8("hebb_off"),
  dec: test8("decorr_off"),
  shuf: test8("lpl_shuffled"),
  rand: test8("random_init"),
  pix: agg("test/probe_acc_pixels", "pixels", 1),
  prLpl: agg("test/dim_pr", "lpl", 8),
  prPred: agg("test/dim_pr", "pred_off", 8),
  prDec: agg("test/dim_pr", "decorr_off", 8),
};

function loadSwap(dir) {
  const table = {};
  for (const row of readCsv(path.join(dir, "swap_aggregates.csv"))) {
    table[`${row.rule}|${row.metric}`] = row;
  }
  return (rule, metric) => {
    const row = table[`${rule}|${metric}`];
    if (!row) throw new Error(`no swap aggregate ${rule} ${metric} in ${dir}`);
    return { mean: +row.mean, sem: +row.sem, min: +row.min, max: +row.max, n: +row.n };
  };
}

// The slides say W1-W4 are met by both notebook-protocol runs; refuse to build if the recorded
// verdicts say otherwise.
function requireAllMet(dir) {
  const verdicts = readCsv(path.join(dir, "swap_verdicts.csv"));
  const failed = verdicts.filter((row) => row.supported !== "True");
  if (verdicts.length !== 4 || failed.length > 0) {
    throw new Error(`swap verdicts in ${dir} are not all supported: ${JSON.stringify(failed)}`);
  }
}
const SWAP_STL10_DIR = path.join(SWAP, "stl10-notebook-protocol");
const SWAP_NOTEBOOK_DIR = path.join(SWAP, "notebook-protocol");
requireAllMet(SWAP_NOTEBOOK_DIR);
requireAllMet(SWAP_STL10_DIR);
const SWAPS = {
  planned: loadSwap(SWAP),
  dense100: loadSwap(path.join(SWAP, "diagnose-dense100")),
  dense400: loadSwap(path.join(SWAP, "diagnose-dense400")),
  notebook: loadSwap(SWAP_NOTEBOOK_DIR),
  stl10: loadSwap(SWAP_STL10_DIR),
};
const swapAt = (run) => SWAPS[run]("lpl", "selectivity_end/swap");
// Criteria the pre-registered (planned) swap run falsified, e.g. "W1 and W4".
const SWAP_PLANNED_FAILED = readCsv(path.join(SWAP, "swap_verdicts.csv"))
  .filter((row) => row.supported !== "True").map((row) => row.criterion).join(" and ");

function loadToy() {
  const chi = readCsv(path.join(TOY, "fig2b_selectivity_vs_noise.csv"));
  const lplChi = chi.filter((row) => row.series === "lpl").map((row) => +row.mean);
  if (lplChi.length === 0) throw new Error("no LPL rows in fig2b_selectivity_vs_noise.csv");
  const sigmas = chi.map((row) => +row.sigma_y);
  const activity = readCsv(path.join(TOY, "fig2c_activity_over_training.csv"));
  const lastStep = Math.max(...activity.map((row) => +row.step));
  const finalActivity = (series) => {
    const row = activity.find((r) => r.series === series && +r.step === lastStep);
    if (!row) throw new Error(`no fig2c activity for ${series} at step ${lastStep}`);
    return +row.mean;
  };
  return {
    chiMin: Math.min(...lplChi), chiMax: Math.max(...lplChi), seeds: +chi[0].n_seeds,
    sigmaMin: Math.min(...sigmas), sigmaMax: Math.max(...sigmas), lastStep,
    actLpl: finalActivity("lpl"), actHebbOff: finalActivity("hebb_off"),
  };
}
const TOYN = loadToy();

// Three seeds that give bit-identical curves are one result, not three; the slides say which.
function stdpSeedsIdentical(curves) {
  const bySetting = new Map();
  for (const row of curves) {
    const key = [row.grid, row.frequency_hz, row.initial_mean, row.initial_sigma2, row.input].join("|");
    if (!bySetting.has(key)) bySetting.set(key, { seeds: new Set(), values: new Set() });
    bySetting.get(key).seeds.add(row.seed);
    bySetting.get(key).values.add(row.dw_relative);
  }
  const compared = [...bySetting.values()].filter((setting) => setting.seeds.size > 1);
  return compared.length > 0 && compared.every((setting) => setting.values.size === 1);
}

// Signed relative weight change averaged over every pairing offset, every frequency and every
// seed of the S3 grid at one initial mean: the stdp_measure.window_mean the S3 judge compares.
function s3WindowMean(curves, s3, initialMean) {
  const rows = curves.filter((row) => row.grid === s3.grid && +row.initial_mean === initialMean &&
    +row.initial_sigma2 === s3.initial_sigma2);
  if (rows.length === 0) throw new Error(`no S3 window rows at initial mean ${initialMean}`);
  return rows.reduce((sum, row) => sum + Number(row.dw_relative), 0) / rows.length;
}

function loadStdp() {
  const verdicts = readCsv(path.join(STDP, "stdp_verdicts.csv"));
  const perSeed = (c) => verdicts.filter((row) => row.criterion === c && row.seed !== "all");
  const overall = (c) => {
    const row = verdicts.find((r) => r.criterion === c && r.seed === "all");
    if (!row) throw new Error(`no overall STDP verdict for ${c}`);
    return row.verdict;
  };
  const supportedSeeds = (c) => perSeed(c).filter((row) => row.verdict === "supported").length;
  const s1Detail = /^causal (-?[\d.]+), anti-causal (-?[\d.]+), peak at ([+-]?[\d.]+) ms/
    .exec(perSeed("S1")[0].detail);
  if (!s1Detail) throw new Error("cannot read the S1 window numbers from stdp_verdicts.csv");
  const criteria = JSON.parse(fs.readFileSync(path.join(STDP_RUN, "config.resolved.json"), "utf8"))
    .analysis;
  const curves = readCsv(path.join(STDP, "stdp_curves.csv"));
  const s1Curve = curves.filter((row) => row.grid === criteria.s1.grid &&
    +row.frequency_hz === criteria.s1.frequency_hz && +row.initial_mean === criteria.s1.initial_mean &&
    +row.initial_sigma2 === criteria.s1.initial_sigma2);
  if (s1Curve.length === 0) throw new Error("no S1 window rows in stdp_curves.csv");
  return {
    s3LowWindowMean: s3WindowMean(curves, criteria.s3, criteria.s3.low_mean),
    s3HighWindowMean: s3WindowMean(curves, criteria.s3, criteria.s3.high_mean),
    windowMax: Math.max(...s1Curve.map((row) => +row.dw_relative)),
    nSeeds: perSeed("S1").length, S1: overall("S1"), S2: overall("S2"), S3: overall("S3"),
    s2Seeds: supportedSeeds("S2"), s3Seeds: supportedSeeds("S3"),
    causal: +s1Detail[1], anticausal: +s1Detail[2], peakMs: s1Detail[3],
    s1Mean: criteria.s1.initial_mean, s1Hz: criteria.s1.frequency_hz,
    lowMean: criteria.s3.low_mean, highMean: criteria.s3.high_mean,
    identical: stdpSeedsIdentical(curves),
  };
}
const STDPN = loadStdp();

// Fig. 5 spiking network: planned runs are conditions x seeds in its frozen config; a run is
// done when its exit_code file says 0.
function loadSpikingStatus() {
  const config = fs.readFileSync(path.join(SPIKING, "config.yaml"), "utf8");
  const seeds = /^seeds:\s*\[([^\]]*)\]/m.exec(config)[1].split(",").length;
  const conditionBlock = /^conditions:\r?\n((?:[ \t]+\w+:.*\r?\n)+)/m.exec(config)[1];
  const conditions = conditionBlock.trim().split(/\r?\n/).length;
  const runs = path.join(SPIKING, "runs");
  const done = fs.readdirSync(runs).filter((dir) => {
    const exitFile = path.join(runs, dir, "exit_code");
    return fs.existsSync(exitFile) && fs.readFileSync(exitFile, "utf8").trim() === "0";
  }).length;
  return { done, planned: seeds * conditions };
}
const SPIKES = loadSpikingStatus();

// ---------- deck frame ----------
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Hatem Saadallah, Nour Jennane";
pres.title = "Hebbian + predictive plasticity (Halvagal & Zenke 2023): paper and reproduction";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

const SLIDE_NUMBER = { x: 12.2, y: 7.1, w: 0.6, h: 0.3, fontFace: BODY, fontSize: 12, color: MUTED,
  align: "right" };
const TITLE_PLACEHOLDER = { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3,
  w: 12.1, h: 0.85, fontFace: HEAD, fontSize: 26, bold: true, color: INK, margin: 0, valign: "top",
  align: "left" }, text: "" } };

pres.defineSlideMaster({ title: "TITLE", background: { color: BG }, objects: [],
  slideNumber: SLIDE_NUMBER });
// No kicker, no running footer, no boxes: an assertion title, the figure, the slide number.
pres.defineSlideMaster({ title: "CONTENT", background: { color: BG },
  objects: [TITLE_PLACEHOLDER], slideNumber: SLIDE_NUMBER });
pres.defineSlideMaster({ title: "BACKUP", background: { color: BG },
  objects: [TITLE_PLACEHOLDER], slideNumber: SLIDE_NUMBER });

const declaredSections = new Set();
// pptxgenjs needs a section declared before the first slide that names it.
function inSection(section) {
  if (!declaredSections.has(section)) {
    pres.addSection({ title: section });
    declaredSections.add(section);
  }
  return section;
}

// Every slide's notes and figure share, in deck order, for the timing check and build report.
// Main slides pass a script object (deck_script.js); backup slides pass plain notes.
const recordedNotes = [];
function addNotes(slide, section, notes, title) {
  const script = typeof notes === "string" ? null : notes;
  if (script) SCRIPT.checkScript(script, title);
  const text = script ? SCRIPT.formatNotes(script) : notes;
  slide.addNotes(text);
  recordedNotes.push({ section, title, notes: text, script, heroShare: 0 });
}

function content(section, title, notes) {
  const masterName = section === SEC_X ? "BACKUP" : "CONTENT";
  const slide = pres.addSlide({ masterName, sectionTitle: inSection(section) });
  slide.addText(title, { placeholder: "title" });
  addNotes(slide, section, notes, title);
  return slide;
}

// ---------- layout ----------
const HERO = { x: 0.4, y: 1.25, w: 12.53, h: 5.35 };
const HERO_LEFT = { x: 0.4, y: 1.25, w: 6.17, h: 5.35 };
const HERO_RIGHT = { x: 6.76, y: 1.25, w: 6.17, h: 5.35 };
const CONTENT_BOX = { x: 0.6, y: 1.35, w: 12.1, h: 5.5 };

function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}

// Fit an image inside a box, keeping its aspect ratio, centred in both directions, on a light
// mat cut to the fitted image. The image is fitted inside the box less the mat's padding, so the
// mat never spills past the box onto the title or the takeaway line.
function addFitted(slide, file, box, name) {
  const { w, h } = pngSize(file);
  const innerW = box.w - 2 * MAT_PAD;
  const innerH = box.h - 2 * MAT_PAD;
  const scale = Math.min(innerW / w, innerH / h);
  const fw = w * scale;
  const fh = h * scale;
  const x = box.x + (box.w - fw) / 2;
  const y = box.y + (box.h - fh) / 2;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: x - MAT_PAD, y: y - MAT_PAD, w: fw + 2 * MAT_PAD, h: fh + 2 * MAT_PAD,
    fill: { color: MAT }, line: { color: RULE, width: 1 }, rectRadius: 0.06,
    objectName: `${name} mat`,
  });
  slide.addImage({ path: file, x, y, w: fw, h: fh, altText: name, objectName: name });
  return { x, y, w: fw, h: fh };
}

// A figure that counts towards the slide's hero share in the build report.
function hero(slide, file, name, box = HERO) {
  const placed = addFitted(slide, file, box, name);
  recordedNotes[recordedNotes.length - 1].heroShare += (placed.w * placed.h) / (W * H);
  return placed;
}

// The one takeaway line under a figure. Runs may carry their own colour or bold.
function takeaway(slide, runs) {
  const items = typeof runs === "string" ? [{ text: runs }] : runs;
  slide.addText(items.map((run) => ({ text: run.text, options: { color: INK, ...run.options } })), {
    x: 0.6, y: 6.62, w: 12.1, h: 0.45, fontFace: BODY, fontSize: 20, margin: 0, valign: "middle",
    isTextBox: true, objectName: "takeaway",
  });
}

// Source credit for a paper figure: one short line at footer size, bottom left.
function credit(slide, label) {
  slide.addText(`${PAPER_CREDIT}, ${label} (CC BY 4.0)`, {
    x: 0.6, y: 7.1, w: 10, h: 0.3, fontFace: BODY, fontSize: 12, color: MUTED, margin: 0,
    isTextBox: true,
  });
}

// Figures of one height side by side, centred as a group, so no gap opens between them.
function heroRow(slide, figures, y, h, gap = 0.3) {
  const widths = figures.map(([file]) => {
    const { w, h: pixelH } = pngSize(file);
    return (w / pixelH) * (h - 2 * MAT_PAD) + 2 * MAT_PAD;
  });
  const total = widths.reduce((sum, w) => sum + w, 0) + gap * (figures.length - 1);
  let x = (W - total) / 2;
  figures.forEach(([file, name], i) => {
    hero(slide, file, name, { x, y, w: widths[i], h });
    x += widths[i] + gap;
  });
}

// Text runs from a string in which "_{...}" marks a subscript, e.g. "η_{w}: weight decay".
function subscriptRuns(text, options) {
  return text.split(/(_\{[^}]*\})/).filter((part) => part !== "").map((part) => {
    const sub = part.match(/^_\{([^}]*)\}$/);
    return sub
      ? { text: sub[1], options: { ...options, subscript: true } }
      : { text: part, options: { ...options } };
  });
}

// A math box: a white card with an accent border holding an equation image, a line that
// defines the symbols, and a one-sentence reading. Text on the card is dark, like the figures.
const CARD_INK = "1E293B";
const CARD_MUTED = "475569";
function mathBox(slide, box, { equation, eqHeight, symbols, meaning, accent = MUTED, name }) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    ...box, fill: { color: MAT }, line: { color: accent, width: 2.5 }, rectRadius: 0.1,
    objectName: `${name} card`,
  });
  const inner = { x: box.x + 0.25, w: box.w - 0.5 };
  const { w, h } = pngSize(equation);
  const eqWidth = Math.min(inner.w, (w / h) * eqHeight);
  slide.addImage({ path: equation, x: box.x + (box.w - eqWidth) / 2, y: box.y + 0.2, w: eqWidth,
    h: eqWidth * (h / w), altText: name, objectName: name });
  const textTop = box.y + 0.3 + eqWidth * (h / w);
  const symbolRuns = subscriptRuns(symbols, { color: CARD_MUTED, fontSize: 14 });
  symbolRuns[symbolRuns.length - 1].options.breakLine = true;
  symbolRuns[symbolRuns.length - 1].options.paraSpaceAfter = 6;
  slide.addText([
    ...symbolRuns,
    { text: meaning, options: { color: CARD_INK, fontSize: 17, bold: true } },
  ], { x: inner.x, y: textTop, w: inner.w, h: box.y + box.h - textTop - 0.1, fontFace: BODY,
    valign: "top", margin: 0, isTextBox: true });
}

// Short statements in open space, no bullets and no boxes.
function statements(slide, items, box, size = 22) {
  const runs = items.flatMap((item, i) => {
    const parts = subscriptRuns(item, {});
    const last = parts[parts.length - 1];
    last.options.breakLine = i < items.length - 1;
    last.options.paraSpaceAfter = 18;
    return parts;
  });
  slide.addText(runs, {
    ...box, fontFace: BODY, fontSize: size, color: INK, valign: "top", margin: 0, isTextBox: true,
  });
}

function bullets(slide, items, box, size = 16) {
  const runs = items.map((item, i) => ({
    text: item,
    options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 },
  }));
  slide.addText(runs, {
    ...box, fontFace: BODY, fontSize: size, color: INK, valign: "top", margin: 0.05, isTextBox: true,
  });
}

const SEC_A = "Background";
const SEC_B = "The paper";
const SEC_C = "Our reproduction";
const SEC_D = "Wrap-up";
const SEC_X = "Backup";

// ---------- checks ----------
// The talk has a fixed 20-minute slot. The script fills 18:30 of it, so 1:30 is left for Zoom
// screen-sharing, the speaker handover and pauses. Every main slide carries a script whose
// times add up to exactly 18:30. Backup slides are not timed.
const TALK_SECONDS = 18 * 60 + 30;
// Spoken pace the notes are written for; outside the hard band a slide's notes do not fit its time.
const PACE_TARGET = [120, 136];
const PACE_LIMIT = [105, 150];

const mainSlides = () => recordedNotes.filter(({ section }) => section !== SEC_X);

function checkTiming() {
  let total = 0;
  mainSlides().forEach(({ script }, i) => {
    if (!script) throw new Error(`main slide ${i + 1} has no script object`);
    total += SCRIPT.seconds(script.time);
  });
  if (total !== TALK_SECONDS) {
    const { clock } = SCRIPT;
    throw new Error(`main-slide times add up to ${clock(total)} (${total} s), not ${clock(TALK_SECONDS)} (${TALK_SECONDS} s)`);
  }
  SCRIPT.checkSpeakers(mainSlides());
  return total;
}

// Prints words per minute and figure share per main slide; refuses notes that cannot be spoken
// in their time.
function checkPace() {
  const rows = [];
  mainSlides().forEach(({ script, heroShare }, i) => {
    const seconds = SCRIPT.seconds(script.time);
    const words = SCRIPT.spokenWords(script);
    const wpm = Math.round((60 * words) / seconds);
    if (wpm < PACE_LIMIT[0] || wpm > PACE_LIMIT[1]) {
      throw new Error(`slide ${i + 1}: ${words} words in ${seconds} s is ${wpm} wpm`);
    }
    const flag = wpm < PACE_TARGET[0] || wpm > PACE_TARGET[1] ? "  (off target pace)" : "";
    rows.push(`slide ${String(i + 1).padStart(2)}  ${script.speaker}  ${String(seconds).padStart(3)} s  ` +
      `${String(words).padStart(3)} words  ${wpm} wpm  figure ${Math.round(100 * heroShare)} %${flag}`);
  });
  console.log(rows.join("\n"));
  return rows.length;
}

module.exports = {
  pres, content, addNotes, checkTiming, checkPace, recordedNotes, inSection,
  bullets, statements, takeaway, credit, hero, heroRow, addFitted, mathBox, pngSize,
  N, agg, pct, f2, PAPER, TOYN, STDPN, SPIKES, SWAPS, swapAt, SWAP_PLANNED_FAILED, readCsv,
  ASSETS, TOY, CONV, SWAP, SWAP_STL10_DIR, STDP, OUT, W, H, HERO, HERO_LEFT, HERO_RIGHT,
  CONTENT_BOX, PAPER_CREDIT, MAT_PAD, MAT, CARD_INK, CARD_MUTED,
  BG, INK, MUTED, RULE, DARK, LPL, PRED, HEBB, DECORR, MISMATCH, VICREG, HEAD, BODY,
  TABLE_HEAD_FILL, TABLE_ROW_FILLS, TABLE_TEXT,
  SEC_A, SEC_B, SEC_C, SEC_D, SEC_X,
};

if (require.main === module) {
  require("./deck_background").addSlides();
  require("./deck_results").addSlides();
  require("./deck_backup").addSlides();
  const total = checkTiming();
  const slideCount = checkPace();
  SCRIPT.writeScript(mainSlides(), SCRIPT_OUT, total);
  console.log(`${slideCount} main slides, ${total} s of time tags; wrote ${SCRIPT_OUT}`);
  pres.writeFile({ fileName: OUT }).then((file) => {
    // Folder entries in the zip break some cloud viewers; PowerPoint does not need them.
    require("child_process").execFileSync("python", ["strip_zip_dirs.py", file], { cwd: __dirname });
    console.log(`wrote ${file}`);
  });
}
