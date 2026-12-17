// The speaker script. Every main slide carries one structured script object:
//   { speaker: "H" | "N", time: "m:ss", say, next, math, graph, optional }
// `say` and `next` are what is spoken (they alone count towards the pace check); `math`,
// `graph` and `optional` are reference notes. From this one source the build writes the
// PowerPoint speaker notes and presentation/script.md, so the two can never drift apart.
"use strict";
const fs = require("fs");

const SPEAKERS = { H: "Hatem", N: "Nour" };
// Hatem presents slides 1-8, Nour 9-16: one handover, at the start of our results.
const HANDOVER_SLIDE = 9;
const SECTIONS = [
  ["say", "SAY"],
  ["next", "→ NEXT"],
  ["math", "MATH BOX (reference)"],
  ["graph", "GRAPH: what to point at"],
  ["optional", "OPTIONAL: if asked"],
];
const REQUIRED = ["speaker", "time", "say", "next"];

function checkScript(script, where) {
  for (const key of REQUIRED) {
    if (!script[key]) throw new Error(`${where}: script has no ${key}`);
  }
  if (!SPEAKERS[script.speaker]) throw new Error(`${where}: unknown speaker ${script.speaker}`);
  if (!/^\d+:[0-5]\d$/.test(script.time)) throw new Error(`${where}: time ${script.time} is not m:ss`);
}

function seconds(time) {
  const [minutes, secs] = time.split(":").map(Number);
  return 60 * minutes + secs;
}

const clock = (total) => `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;

// Spoken words only: a number inserted at build time counts as one word.
function spokenWords(script) {
  return `${script.say} ${script.next}`.split(/\s+/).filter(Boolean).length;
}

// PowerPoint notes: the time tag and speaker first, then one labelled block per section.
function formatNotes(script) {
  const blocks = SECTIONS.filter(([key]) => script[key]).map(([key, label]) => `${label}\n${script[key]}`);
  return `[${script.time}] ${SPEAKERS[script.speaker]}\n\n${blocks.join("\n\n")}`;
}

function checkSpeakers(records) {
  records.forEach(({ script }, i) => {
    const expected = i + 1 < HANDOVER_SLIDE ? "H" : "N";
    if (script.speaker !== expected) {
      throw new Error(`slide ${i + 1}: speaker ${script.speaker}, expected ${expected} (handover at slide ${HANDOVER_SLIDE})`);
    }
  });
}

function timingTable(records) {
  const rows = ["| # | Slide | Speaker | Time | Ends at | Spoken words | wpm |", "|---|---|---|---|---|---|---|"];
  let elapsed = 0;
  records.forEach(({ title, script }, i) => {
    const secs = seconds(script.time);
    elapsed += secs;
    const words = spokenWords(script);
    rows.push(`| ${i + 1} | ${title} | ${SPEAKERS[script.speaker]} | ${script.time} | ${clock(elapsed)} | ` +
      `${words} | ${Math.round((60 * words) / secs)} |`);
  });
  const bySpeaker = Object.entries(SPEAKERS).map(([key, name]) => {
    const total = records.filter(({ script }) => script.speaker === key)
      .reduce((sum, { script }) => sum + seconds(script.time), 0);
    return `${name} ${clock(total)}`;
  });
  rows.push(`| | **Total** | ${bySpeaker.join(", ")} | **${clock(elapsed)}** | | | |`);
  return rows.join("\n");
}

function slideSection({ title, script }, i) {
  const head = `## ${i + 1}. ${title}\n\n**${SPEAKERS[script.speaker]}**, ${script.time}`;
  const blocks = SECTIONS.filter(([key]) => script[key]).map(([key, label]) => {
    const body = key === "say" ? script[key].replace(/^/gm, "> ") : script[key];
    return `**${label}**\n\n${body}`;
  });
  return [head, ...blocks].join("\n\n");
}

// presentation/script.md: header, timing table, then every main slide's script.
function writeScript(records, file, talkSeconds) {
  const text = [
    "# Speaker script",
    "",
    "Written by `node build_deck.js` from the script objects in `deck_background.js` and",
    "`deck_results.js`; edit those, not this file. The same text is in the PowerPoint speaker notes.",
    "",
    `Main talk: ${records.length} slides, ${clock(talkSeconds)} of the 20-minute slot. The rest is`,
    "for Zoom, the handover and pauses. Only SAY and → NEXT are spoken; the build checks their pace",
    "(105–150 words per minute). MATH BOX, GRAPH and OPTIONAL are for reference and questions.",
    "",
    "## Timing",
    "",
    timingTable(records),
    "",
    ...records.map((record, i) => `${slideSection(record, i)}\n`),
  ].join("\n");
  fs.writeFileSync(file, text);
}

module.exports = {
  SPEAKERS, checkScript, seconds, clock, spokenWords, formatNotes, checkSpeakers, writeScript,
};
