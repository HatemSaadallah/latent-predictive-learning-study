// Builds the 20-minute talk deck (card r0020): presentation/lpl_talk.pptx.
// Usage, from presentation/: npm install && node build_deck.js
// Slide order and timings follow outline.md. Every number of mine is read from a recorded
// aggregate file at build time (research/experiments/convnet/figures/convnet_aggregates.csv)
// or quoted from research/experiments/results.md, never typed from memory.
"use strict";
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const ASSETS = path.join(__dirname, "assets");
const TOY = path.join(ROOT, "research/experiments/toy/figures");
const CONV = path.join(ROOT, "research/experiments/convnet/figures");
const OUT = path.join(__dirname, "lpl_talk.pptx");

const INK = "1F1F1F";
const MUTED = "6B6B6B";
const DARK = "1E2A33";
const CARD = "F3F4F6";
const LPL = "CC79A7";
const PRED = "0072B2";
const HEBB = "D55E00";
const DECORR = "009E73";
const HEAD = "Cambria";
const BODY = "Calibri";
const W = 13.333;
const H = 7.5;
const PAPER_CREDIT = "Halvagal & Zenke 2023, Nat. Neurosci.";

// ---------- recorded numbers ----------
function loadAggregates() {
  const file = path.join(CONV, "convnet_aggregates.csv");
  const [header, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const keys = header.split(",");
  const table = {};
  for (const line of lines) {
    const cells = line.split(",");
    const row = Object.fromEntries(keys.map((k, i) => [k, cells[i]]));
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

// ---------- image helpers ----------
function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}

// Fit an image inside a box, keeping its aspect ratio, centred horizontally.
function addFitted(slide, file, box, name) {
  const { w, h } = pngSize(file);
  const scale = Math.min(box.w / w, box.h / h);
  const fw = w * scale;
  const fh = h * scale;
  const x = box.x + (box.w - fw) / 2;
  slide.addImage({ path: file, x, y: box.y, w: fw, h: fh, altText: name, objectName: name });
  return { x, y: box.y, w: fw, h: fh };
}

function caption(slide, text, x, y, w) {
  slide.addText(text, {
    x, y, w, h: 0.3, fontFace: BODY, fontSize: 10, color: MUTED, margin: 0, isTextBox: true,
  });
}

// ---------- deck frame ----------
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Hatem Saadallah, Nour Jennane";
pres.title = "Hebbian + predictive plasticity (Halvagal & Zenke 2023): paper and reproduction";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { text: { text: "Halvagal & Zenke (2023) · paper and reproduction", options: {
      x: 0.6, y: 7.05, w: 8, h: 0.3, fontFace: BODY, fontSize: 10, color: MUTED, margin: 0 } } },
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.32, w: 12.1, h: 0.3,
      fontFace: BODY, fontSize: 12, color: LPL, bold: true, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.9,
      fontFace: HEAD, fontSize: 24, bold: true, color: INK, margin: 0, valign: "top",
      align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.35, fontFace: BODY, fontSize: 11, color: MUTED,
    align: "right" },
});

pres.defineSlideMaster({
  title: "DARK",
  background: { color: DARK },
  objects: [],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.35, fontFace: BODY, fontSize: 11, color: "AAB4BC",
    align: "right" },
});

const declaredSections = new Set();
// pptxgenjs needs a section declared before the first slide that names it.
function inSection(section) {
  if (!declaredSections.has(section)) {
    pres.addSection({ title: section });
    declaredSections.add(section);
  }
  return section;
}

// Every slide's notes, in deck order, so the build can check the talk's timing.
const recordedNotes = [];
function addNotes(slide, section, notes) {
  slide.addNotes(notes);
  recordedNotes.push({ section, notes });
}

function content(section, kicker, title, notes) {
  const slide = pres.addSlide({ masterName: "CONTENT", sectionTitle: inSection(section) });
  slide.addText(kicker, { placeholder: "kicker" });
  slide.addText(title, { placeholder: "title" });
  addNotes(slide, section, notes);
  return slide;
}

// The talk has a fixed 20-minute slot: every main slide's notes must open with an [m:ss] tag,
// and the tags must add up to exactly 20:00. Backup slides are not timed.
const TALK_SECONDS = 20 * 60;
function checkTiming() {
  let total = 0;
  recordedNotes.forEach(({ section, notes }, i) => {
    if (section === SEC_X) {
      return;
    }
    const tag = /^\[(\d+):([0-5]\d)\]/.exec(notes);
    if (!tag) {
      throw new Error(`slide ${i + 1}: speaker notes do not start with an [m:ss] time tag`);
    }
    total += 60 * Number(tag[1]) + Number(tag[2]);
  });
  if (total !== TALK_SECONDS) {
    const clock = `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
    throw new Error(`main-slide time tags add up to ${clock} (${total} s), not 20:00 (${TALK_SECONDS} s)`);
  }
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

function card(slide, box, heading, body, colour, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    ...box, fill: { color: CARD }, line: { color: CARD }, rectRadius: 0.08, objectName: name,
  });
  slide.addText([
    { text: heading, options: { bold: true, color: colour, fontSize: 17, breakLine: true } },
    { text: body, options: { color: INK, fontSize: 14 } },
  ], {
    x: box.x + 0.2, y: box.y + 0.15, w: box.w - 0.4, h: box.h - 0.3, fontFace: BODY,
    valign: "top", margin: 0, paraSpaceAfter: 6, isTextBox: true,
  });
}

function stat(slide, x, y, value, label, colour) {
  slide.addText(value, { x, y, w: 3.2, h: 0.9, fontFace: HEAD, fontSize: 48, bold: true,
    color: colour, margin: 0, isTextBox: true });
  slide.addText(label, { x, y: y + 0.9, w: 3.2, h: 0.6, fontFace: BODY, fontSize: 13,
    color: MUTED, margin: 0, valign: "top", isTextBox: true });
}

const CONTENT_BOX = { x: 0.6, y: 1.65, w: 12.1, h: 5.1 };
const SEC_A = "Background";
const SEC_B = "The paper";
const SEC_C = "My reproduction";
const SEC_D = "Wrap-up";
const SEC_X = "Backup";

module.exports = {
  pres, content, addNotes, checkTiming, recordedNotes, inSection, bullets, card, stat, caption, addFitted, pngSize,
  N, agg, pct, ASSETS, TOY, CONV, OUT, W, H, CONTENT_BOX, PAPER_CREDIT,
  INK, MUTED, DARK, CARD, LPL, PRED, HEBB, DECORR, HEAD, BODY,
  SEC_A, SEC_B, SEC_C, SEC_D, SEC_X,
};

if (require.main === module) {
  require("./deck_slides").addAllSlides();
  checkTiming();
  pres.writeFile({ fileName: OUT }).then((file) => {
    // Folder entries in the zip break some cloud viewers; PowerPoint does not need them.
    require("child_process").execFileSync("python", ["strip_zip_dirs.py", file], { cwd: __dirname });
    console.log(`wrote ${file}`);
  });
}
