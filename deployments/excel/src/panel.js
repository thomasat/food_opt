/* global Office */
import * as book_ from "./book.js";
import { createEngine } from "./engine.js";
import * as importing from "./import.js";
import { makePrint } from "./print.js";
import { makeReview } from "./review.js";
import { PILOT_SHOWN, burger, pilotRounds, yogurt } from "./setups.js";
import { number as numberIn, same } from "./read.js";
import { guideStep, openRows, view, weighed } from "./views.js";
import { readFile } from "./xlsx.js";

const $ = id => document.getElementById(id);
const S = { form: null, busy: 0, err: "", n: 4, engine: "loading", check: null, replaceable: 0 };
let book = null, engine = null, shown = null, asked = "";

// ---- showing

let held = false, late = false, letGo;      // a button is down: a new view now would swallow the click
function hold() { held = true; clearTimeout(letGo); letGo = setTimeout(release, 3000); }
function release() { clearTimeout(letGo); held = false; if (late) draw(); }
function draw() {
  const html = view(book, S);
  if (held && html !== shown) { late = true; return; }
  late = false;
  if (html !== shown) {                      // so that nothing typed here is lost when the sheet changes
    const was = document.activeElement?.id;
    $("view").innerHTML = shown = html;
    if (was) $(was)?.focus();
  }
  if ($("err")) $("err").textContent = S.err;
  for (const b of $("view").querySelectorAll("button")) b.disabled = working;
}
function progress(part) {                    // work really done, from 0 to 1; 100% is for when it is finished
  const percent = Math.min(99, Math.floor(part * 100));
  $("wait").hidden = false;
  $("bar").firstElementChild.style.transform = `scaleX(${percent / 100})`;
  $("bar").setAttribute("aria-valuenow", percent);
  $("percent").textContent = `${percent}%`;
}
function waiting(text) { $("doing").textContent = text; progress(0); }
function done() { $("wait").hidden = true; $("doing").textContent = ""; }
function trouble(reason, again) {
  done();
  S.engine = "failed";
  $("trouble").hidden = false;
  $("problem").textContent = "Could not load. Check your connection.";
  $("detail").textContent = reason;
  $("retry").onclick = () => { $("trouble").hidden = true; again(); };
}

// ---- keeping up with the workbook

// Suggestions that are no longer on the sheet as they were given: weighed out differently, or deleted.
const changed = ({ record, rows }) => (record.given ?? []).filter(([n, was]) => { const r = rows.find(r => r.number === n); return !r || Object.entries(was).some(([k, v]) => k in r.amounts && r.amounts[k] !== null && Math.abs(r.amounts[k] - v) > 1e-6); }).map(g => g[1]);
const question = (what, more = {}) => {
  const { setup: { place, yellow, waiting: _, partsNote, apart: _apart, unused, ...setup }, rows, record, next } = book;
  return { do: what, setup, next, seed: record.seed, retired: [...(record.retired ?? []), ...changed(book)], ranges: record.ranges ?? {},
    rows: rows.map(({ number, round, amounts, scores, state, without }) => ({ number, round, amounts, scores, state, ...(without ? { without } : {}) })), ...more };
};
const usable = () => book && !book.gone && !book.problems.length;

let running = null, again = false, working = false;
// One at a time; a change that comes in meanwhile is read right after.
function refresh() {
  again = true;
  return running ??= (async () => {
    await null;                              // so that `running` is set before this can finish
    try { while (again && !working) { again = false; await follow(); } } finally { running = null; }
  })();
}
async function follow() {
  try {
    const now = await book_.readBook();
    if (!now && book?.record && await book_.stillThere(book)) { setTimeout(refresh, 700); return; }
    book = now;
    if (book && !book.gone) book = await book_.settle();
    if (book && !book.gone) await scale();
    if (S.form?.kind === "paste" && book?.rows?.length) close();          // it has been done
    S.replaceable = book && !book.gone ? book_.replaceable(book).length : 0;
    if (!usable()) S.check = null;
    if (S.stuck) S.err = S.stuck = "";                           // it was reading that went wrong, and now it went right
    if (S.check || !usable() || S.engine !== "ready") draw();     // otherwise the scores are a moment away: one new view, not two
    await check();
  } catch (e) {
    if (/Finish typing/.test(e.message)) { setTimeout(refresh, 700); return; }        // somebody is in a cell
    S.err = S.stuck = e.message;
    draw();
  }
}
// Just after a workbook opens, Excel may not show the project yet, and it does not say when it does: look again for a minute.
async function lookAgain(times = 30) {
  if (book || !times) return;
  if (!working && !S.form && await book_.readBook().catch(() => null)) return refresh();
  setTimeout(lookAgain, 2000, times - 1);
}
async function check() {
  if (!usable() || S.engine !== "ready") return;
  const q = question("check"), text = JSON.stringify(q);
  if (text === asked && S.check) return;
  const got = await engine.ask(q);
  asked = text;
  S.check = got;
  if (got.filled?.length || (got.decimals && got.decimals > (book.record.places ?? 1))) {
    book = await book_.settle({ filled: got.filled, places: got.decimals });
    if (got.filled.length) { S.check = await engine.ask(question("check")); asked = JSON.stringify(question("check")); }
  }
  if (S.check?.scores) await book_.writeScores(S.check.scores);
  draw();
}

// ---- what the buttons do

const number = id => { const text = $(id).value.trim(); if (!text) return null; const v = numberIn(text); if (/^\d{1,3},\d{3}$/.test(text) && Number.isNaN(v)) throw new Error(`"${text}" can mean ${text.replace(",", "")} or ${text.replace(",", ".")}. Enter one of those.`); if (Number.isNaN(v)) throw new Error(`"${text}" is not a number. Enter only a number, like 2.5.`); return v; };
const blankSetup = () => ({ size: null, ingredients: [], measurements: [], limits: [], parts: [], properties: [] });
const form = (kind, more = {}) => { S.form = { kind, ...more }; };
const close = () => { S.form = null; };

async function generate(replace = false) {
  S.busy = book.newest + (replace ? 0 : 1);
  draw();
  try {
    if (S.engine === "failed") throw new Error("Food Optimizer did not load. Click Try again below.");
    let rows, places = book.record.places;
    if (book.record.example) rows = pilotRounds(book.newest + 1).map(r => r.amounts);
    else {
      if (S.engine === "ready") waiting(`Generating…`);
      const count = replace ? S.replaceable : S.n, got = await engine.ask(question("ask", { count }));
      if (got.problem) { if (got.problem.about) S.check = got; else S.err = got.problem.message; return; }      // shown with a button to its cell, until something changes
      [rows, places] = [got.rows, got.decimals];
    }
    $("doing").textContent = "Adding to the sheet…";
    book = await book_.writeRound(rows, book, { places, replace });
  } finally { S.busy = 0; done(); }
}

const ACTS = {
  start: async () => { book = await book_.createSheets({ setup: blankSetup(), more: { guide: 1 } }); },
  example: async () => { book = await book_.createSheets({ setup: yogurt, rows: pilotRounds(1, PILOT_SHOWN), places: 2, more: { example: true }, show: "forms" }); },
  go: d => book_.goTo(d),
  next: async () => {
    const step = guideStep(book) + 1, { place } = book.setup;
    await book_.guide(step);
    await book_.goTo({ sheet: book.sheets.setup, cell: step === 2 ? `${column(place.columns.measurement)}${place.free.measurement + 1}` : "B3" });
  },
  skip: () => book_.guide(0),
  generate: async () => {
    S.n = Math.min(12, Math.max(1, Math.round(Number($("n")?.value ?? S.n)) || 4));
    book = await book_.settle();
    if (usable() && !openRows(book).length) await generate();
  },
  none: async ({ name }) => {
    const rows = book.rows.filter(r => r.amounts[name] === null && !r.notScored && r.state !== "unscored");
    await book_.fillIn(rows.map(r => ({ number: r.number, name, value: 0 })));
  },
  renamed: d => book_.renamed(d.from, d.to),
  fresh: async d => { for (const n of JSON.parse(d.names)) await book_.notRenamed(n); },
  replace: () => form("replace", { numbers: book_.replaceable(book).map(r => r.number) }),
  "save-replace": async () => { close(); await generate(true); },
  read: () => form("read"),
  parts: () => form("parts", { of: book.setup.parts.at(-1)?.of ?? weighed(book).at(-1).name }),
  "save-part": async () => {
    const of = $("mix").value, name = $("part").value.trim(), percent = number("percent-of");
    if (!name) throw new Error("Enter a part, such as Salt.");
    if (percent !== null && (percent < 0 || percent > 100)) throw new Error("Enter a percentage from 0 to 100, or leave it blank.");
    if (book.setup.parts.some(p => p.of === of && same(p.name) === same(name))) throw new Error(`${name} is already in ${of}.`);
    await book_.addToSetup("parts", { "Pre-mix": of, Part: name, "Composition (%)": percent });
    book = await book_.readBook();
    S.form = { kind: "parts", of, next: true };                  // most have more than one
  },
  limit: () => form("limit"),
  "save-limit": async () => {
    const on = chosen(), [low, high] = ends();
    await book_.addToSetup("limits", { "Limit on": on.length > 2 && on.length === weighed(book).length ? "All ingredients" : on.join(" + "), "At least": low, "At most": high });
    close();
  },
  calculation: () => { const at = weighed(book).find(i => !i.calculation) ?? weighed(book)[0]; form("calculation", { of: at.name, how: weighed(book).some(i => FILL.test(i.calculation)) ? "of" : "fill" }); },
  insert: d => {
    const input = $("calc"), [from, to] = [input.selectionStart ?? input.value.length, input.selectionEnd ?? input.value.length];
    const before = input.value.slice(0, from), glue = before && !/[\s(]$/.test(before) && d.text !== ")" ? " " : "";
    S.form.text = before + glue + d.text + (d.text === "(" ? "" : " ") + input.value.slice(to).trimStart();
    S.form.at = (before + glue + d.text).length + (d.text === "(" ? 0 : 1);
  },
  "save-calculation": async () => {
    const { of, how } = S.form;
    let text = "Fill to total";
    if (how === "own") {
      text = $("calc").value.trim();
      S.form = { ...S.form, text };
      if (!text) throw new Error("Enter a calculation, like 2.2 * Butter.");
    } else if (how !== "fill") {
      const n = number("calc-n");
      if (n === null || n <= 0) throw new Error(how === "with" ? `Enter how many ${book.setup.unit} they make together.` : "Enter a percentage above 0.");
      const from = how === "batch" ? [] : chosen();
      text = how === "batch" ? `${n}% of batch size` : how === "with" ? [n, ...from].join(" - ") : `${n}% of ${from.length > 1 ? `(${from.join(" + ")})` : from[0]}`;
    }
    if (S.engine === "ready") {
      const got = await engine.ask(question("calculation", { name: of, text }));
      if (got.problem) throw new Error(got.problem.message);
    }
    await book_.setCalculation(of, text);
    close();
  },
  property: () => form("property", { use: "limit" }),
  // The column, and what it is for, in one go. An older column can be put to use the same way.
  "save-property": async () => {
    const typed = $("property").value.trim(), { use } = S.form, { setup } = book;
    if (!typed) throw new Error("Enter a name, like Cost ($/kg).");
    const had = [...setup.properties, ...setup.waiting.map(w => w.name)].find(p => same(p) === same(typed)), name = had ?? typed;
    if (!had && (book.formsPlace.column(name) >= 0 || setup.measurements.some(m => same(m.name) === same(name)))) throw new Error(`${name} is already a column. Choose another name.`);
    if (had && use === "show") throw new Error(`${name} is already shown on Formulations.`);
    if (use === "limit" && setup.limits.some(l => same(l.text) === same(name))) throw new Error(`${name} already has a limit. Change it on Setup.`);
    if (use === "score" && setup.measurements.some(m => same(m.name) === same(name))) throw new Error(`${name} is already scored. Change it on Setup.`);
    const [low, high] = use === "limit" ? ends() : [], goal = use === "score" && $("score-goal").value;
    if (!had) await book_.addProperty(name);
    if (use === "limit") await book_.addToSetup("limits", { "Limit on": name, "At least": low, "At most": high });
    if (use === "score") await book_.addToSetup("measurements", { Measurement: name, Scoring: goal });      // its scale follows once every value is there
    book = await book_.readBook();
    const first = book.setup.waiting.find(w => same(w.name) === same(name));
    if (first) await book_.goTo({ sheet: book.sheets.setup, cell: first.cell });
    close();
  },
  paste: async () => { await book_.goTo({ sheet: book.sheets.forms, cell: `${column(book.formsPlace.column(book.setup.ingredients[0].name))}${book.formsPlace.last + 2}` }); form("paste"); },
  pilot: async () => {
    const own = pilotRounds(1, 10);
    await book_.fillIn(openRows(book).flatMap(r => r.missing.map(name => ({ number: r.number, name, value: own.find(p => p.number === r.number)?.scores[name] ?? "" }))));
  },
  mine: () => form("mine"),
  "remove-example": async () => { await book_.removeExample(); book = null; close(); },
  another: () => form("another"),
  copy: () => form("copy", { from: "yogurt" }),
  "save-copy": async () => {
    let content = { yogurt: { setup: yogurt, places: 2 }, burger: { setup: burger } }[S.form.from];
    if (!content) {
      const file = $("file").files[0], rows = $("with-rows").checked;
      if (!file) throw new Error("Choose a workbook first");
      content = await readFile(file, rows);
    }
    book = await book_.createSheets(content);
    close();
  },
  review: () => makeReview(book, S.check.scores),
  print: () => form("print"),
  "save-print": async () => { const size = number("print-size"); if (size !== null && size <= 0) throw new Error("Enter an amount above 0"); const print = await makePrint(book, size); book.record.print = print; close(); },
  import: async () => { const found = await importing.look(); form("import", found); await importing.paint(S.form); },
  selected: async () => { S.form = { kind: "import", ...await importing.look({ selected: true }) }; await importing.paint(S.form); },
  "save-import": async () => { const content = importing.content(S.form); await importing.unpaint(); book = await book_.createSheets(content); close(); },
  cancel: async () => { if (S.form?.kind === "import") await importing.unpaint(); close(); },
};
const column = n => (n >= 26 ? column(Math.floor(n / 26) - 1) : "") + String.fromCharCode(65 + n % 26);
const FILL = /^=?\s*(fill to total|rest)$/i;
const chosen = () => { const all = [...document.querySelectorAll("[name=chosen]:checked")].map(c => c.value); if (!all.length) throw new Error("Choose at least one ingredient"); return all; };
function ends() {
  const low = number("limit-low"), high = number("limit-high");
  if (low === null && high === null) throw new Error("Enter At least, At most or both.");
  if (low !== null && high !== null && low > high) throw new Error("At least is above At most. Change one.");
  return [low, high];
}
// A scored cost has no usual scale: it is what the ingredients can come out at.
let scaled = "";
async function scale() {
  const p = book?.problems?.[0];
  if (p?.kind !== "scale" || S.engine !== "ready") return;
  const q = question("reach", { property: p.name }), text = JSON.stringify(q);
  if (text === scaled) return;
  scaled = text;
  const got = await engine.ask(q);
  if (got.problem) return;                                       // the panel asks for the scale instead
  const [low, high] = [Math.floor(got.low * 100 + 1e-6) / 100, Math.ceil(got.high * 100 - 1e-6) / 100];
  await book_.writeScale(p.name, low, high > low ? high : low + 1);
  book = await book_.settle();
}

async function act(name, data) {
  if (working) return;
  working = true;
  S.err = "";
  const held = "Waiting for Excel. If you were typing in a cell, click another cell.", slow = setTimeout(async () => { if (await book_.typing() && working) { S.err = held; draw(); } }, 1200);
  try { draw(); await ACTS[name](data); } catch (e) { S.err = e.message; } finally { clearTimeout(slow); working = false; if (S.err === held) S.err = ""; draw(); }
  if (S.form?.at !== undefined) { $("calc").focus(); $("calc").setSelectionRange(S.form.at, S.form.at); delete S.form.at; }
  if (S.form?.next) { delete S.form.next; $("part").focus(); }
  if (S.form?.kind !== "import") await refresh();
}
$("view").addEventListener("pointerdown", hold);
for (const over of ["pointerup", "pointercancel"]) addEventListener(over, () => setTimeout(release));      // after the click itself
$("view").addEventListener("click", e => { held = false; const b = e.target.closest("[data-do]"); if (b) act(b.dataset.do, { ...b.dataset }); });
$("view").addEventListener("keydown", e => { if (e.key === "Enter" && e.target.matches("input:not([type=checkbox])")) { e.preventDefault(); if (e.target.id === "range") e.target.blur(); else $("view").querySelector("button.p")?.click(); } });
$("view").addEventListener("change", async e => {
  const t = e.target;
  if (t.id === "n") { S.n = t.value; return; }                    // no redraw: the next click may already be on its way
  if (t.id === "use") S.form = { ...S.form, use: t.value, name: $("property").value };
  else if (t.id === "mix") S.form = { ...S.form, of: t.value };
  else if (t.id === "copy-from") S.form.from = t.value;
  else if (["calc-of", "calc-how"].includes(t.id)) S.form = { ...S.form, of: $("calc-of").value, how: $("calc-how").value, n: $("calc-n")?.value ?? S.form.n, text: $("calc")?.value ?? S.form.text };
  else if (["range", "flip"].includes(t.id) || t.dataset.role) {
    S.err = "";
    try {
      S.form = { kind: "import", ...await importing.change(S.form, t.id === "range" ? { range: t.value } : t.id === "flip" ? { flip: t.checked } : { role: Number(t.dataset.role), to: t.value }) };
      await importing.paint(S.form);
    } catch (x) { S.err = x.message; }
  } else return;
  draw();
});

// ---- starting

function excel() {
  if (!globalThis.Office) throw new Error("Office.js did not load");
  return Promise.race([Office.onReady(), new Promise((_, no) => setTimeout(() => no(new Error("Excel did not answer in 15 seconds")), 15000))]);
}
// Excel can be light on a computer set to dark, so ask Excel.
function matchExcel() {
  const color = Office.context?.officeTheme?.bodyBackgroundColor ?? "#ffffff";
  const [r, g, b] = color.match(/[\da-f]{2}/gi).map(v => parseInt(v, 16));
  document.documentElement.classList.toggle("dark", r + g + b < 384);
}
function loadEngine() {
  S.engine = "loading";
  waiting("Getting ready… You can use the sheet.");
  const on = { onReady: () => { S.engine = "ready"; S.busy ? waiting("Generating…") : done(); draw(); refresh(); }, onStep: progress,
    onError: reason => { trouble(reason, () => { S.engine = "loading"; waiting("Getting ready… You can use the sheet."); engine.retry(); }); draw(); } };
  engine = createEngine(on);
}
try {
  const { host } = await excel();
  if (host !== "Excel") $("view").innerHTML = "<p>Open this in Excel.</p>";
  else {
    matchExcel();
    loadEngine();
    await importing.unpaint().catch(() => {});               // colours left from a panel closed half-way
    await refresh();
    await book_.watch(() => { if (S.form?.kind !== "import") refresh(); });
    lookAgain();
  }
} catch (e) { trouble(e.message, () => location.reload()); }
