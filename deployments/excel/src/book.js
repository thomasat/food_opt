// All reading and writing of the workbook. Only ever changes sheets made here.
/* global Excel */
import { GOALS, TITLES, shownGoal, at, blank, inUnit, unitIn, letter, read, same } from "./read.js";

const RECORD = "_FoodOptimizer", ROOM = 500;                     // rows prepared under each table
const COLOR = { fill: "#FFF6D6", ours: "#EEF0EE", head: "#EEF0EE", quiet: "#616161" };
const PLAIN = {
  AccessDenied: "This workbook is protected. Unprotect it, then try again.",
  InvalidOperationInCellEditMode: "Finish typing in the cell, then try again.",
};
// Excel refuses changes while a cell is being typed in. With `wait`, it holds them until then.
export const inExcel = (work, wait = false) => Excel.run({ delayForCellEdit: wait }, work).catch(e => {
  if (!e.code) throw e;
  throw new Error(PLAIN[e.code] ?? `Excel could not do that. Try again. Its message: ${e.message}`, { cause: e });
});

// True while a cell is being typed in: Excel refuses, and on the web it does not answer.
export const typing = () => Promise.race([inExcel(context => context.sync()).then(() => false, e => e.message === PLAIN.InvalidOperationInCellEditMode), new Promise(r => setTimeout(r, 1500, true))]);

// ---- reading

export async function find(context, { id, name } = {}) {
  for (const key of [id, name].filter(Boolean)) {
    const sheet = context.workbook.worksheets.getItemOrNullObject(key);
    sheet.load("isNullObject, id, name");
    await context.sync();
    if (!sheet.isNullObject) return sheet;
  }
  return null;
}
// A sheet made here earlier, not somebody's own that took its name: `cell` still says what was written there.
export async function findOurs(context, was, cell, text) {
  const sheet = was && await find(context, was);
  if (!sheet) return null;
  const mark = sheet.getRange(cell);
  mark.load("values");
  await context.sync();
  return text.test(mark.values[0][0]) ? sheet : null;
}
export const REVIEW = ["A2", /^(As of Round \d+|Past formulations)\. Score is/], PRINT = ["A1", /^Round \d+ to make$/];
export async function valuesOf(context, sheet) {
  const used = sheet.getUsedRangeOrNullObject(true);
  used.load("isNullObject, rowIndex, columnIndex, rowCount, columnCount");
  await context.sync();
  if (used.isNullObject) return [[""]];
  const all = sheet.getRange(`A1:${at(used.rowIndex + used.rowCount - 1, used.columnIndex + used.columnCount - 1)}`);
  all.load("values");
  await context.sync();
  return all.values;
}
export async function open(context) {
  const hidden = await find(context, { name: RECORD });
  if (!hidden) return null;
  let record;
  try { record = JSON.parse((await valuesOf(context, hidden)).map(r => r[0]).join("")); } catch { return null; }
  const setup = await find(context, record.setup), forms = await find(context, record.forms);
  if (!setup && !forms) return null;                             // both deleted: no project here any more
  for (const [sheet, was] of [[setup, record.setup], [forms, record.forms]])
    if (!sheet) return { record, gone: was.name };
  const names = { setup: setup.name, forms: forms.name }, now = context.workbook.worksheets.getActiveWorksheet();
  now.load("name");
  record.setup = { id: setup.id, name: setup.name };
  record.forms = { id: forms.id, name: forms.name };
  const setupGrid = await valuesOf(context, setup), formsGrid = await valuesOf(context, forms);
  return { record, sheets: names, active: now.name === names.setup ? "setup" : now.name === names.forms ? "forms" : "other", on: { setup, forms, hidden }, setupGrid, formsGrid, ...read(setupGrid, formsGrid, record, names) };
}
const public_ = book => { if (book) delete book.on; return book; };
// True when the project's sheets are there after all: Excel sometimes cannot read the record for a moment, such as while its own message is open.
export const stillThere = book => inExcel(async context => {
  const sheets = context.workbook.worksheets;
  sheets.load("items/id");
  await context.sync();
  return !sheets.items.length || sheets.items.some(s => [book.record.setup.id, book.record.forms.id].includes(s.id));
});
export const readBook = () => inExcel(async context => public_(await open(context)));

export function keep(hidden, record) {
  const text = JSON.stringify(record), parts = text.match(/[^]{1,30000}/g);        // a cell holds 32,767 characters
  hidden.getRange("A1:A200").clear("Contents");
  hidden.getRange(`A1:A${parts.length}`).numberFormat = "@";
  hidden.getRange(`A1:A${parts.length}`).values = parts.map(p => [p]);
}
// Names as they are now, and which measurements came after which formulation.
function upToDate(book) {
  const { record, setup, rows } = book, typed = setup.measurements.filter(m => !m.property);
  const now = [...setup.ingredients.map(i => i.name), ...setup.properties, ...typed.map(m => m.name)], properties = record.properties ?? [];
  // A name that is gone from Setup but still heads a filled column stays known: it may be on its way to a new name.
  const columns = [...now, ...(record.columns ?? []).filter(c => !now.some(n => same(n) === same(c)) && !properties.some(p => same(p) === same(c)) && book.own.some(o => same(o) === same(c)))];
  record.properties = setup.properties;
  record.worked = setup.measurements.filter(m => m.property).map(m => m.name);
  record.others = book.own.filter(o => o !== TITLES.notes && !columns.some(c => same(c) === same(o)));
  record.since ??= {};
  for (const m of typed) if (!(record.columns ?? []).some(c => same(c) === same(m.name)) && (record.columns ?? []).length && rows.length) record.since[m.name] = book.next;
  record.ranges ??= {};
  for (const i of setup.ingredients) if (i.low !== null && i.high !== null && i.low < i.high) record.ranges[i.name] = [i.low, i.high];
  record.columns = columns;
  return record;
}

// ---- making the two sheets

export async function addSheet(context, wanted) {
  const sheets = context.workbook.worksheets;
  sheets.load("items/name");
  await context.sync();
  const taken = new Set(sheets.items.map(s => s.name.toLowerCase()));
  let name = wanted;
  for (let n = 1; taken.has(name.toLowerCase()); n++) {
    const ours = `${wanted} (Food Optimizer${n > 1 ? ` ${n}` : ""})`;
    name = ours.length <= 31 ? ours : `${wanted} (${n + 1})`;       // Excel allows 31 characters
  }
  const sheet = sheets.add(name);
  sheet.load("id, name");
  await context.sync();
  return sheet;
}
const TOP = 5;                                                   // the headings on Setup are in row 6
const TITLE = "Ingredients and process settings";
const CALC = "Calculation";                                     // only there once an ingredient has one
const HEADS = { ingredients: ["Name", "Unit", "Lowest", "Highest"], measurements: ["Measurement", "Scoring", "Target value", "Share of score", "Scale minimum", "Scale maximum"],
  limits: ["Limit on", "At least", "At most"], parts: ["Pre-mix", "Part", "Composition (%)"] };
const NAMES = new Map([[HEADS.limits, "Limits"], [HEADS.measurements, "Measurements"], [HEADS.parts, "Pre-mix parts"]]);
const WIDTH = { Name: 120, Unit: 62, Lowest: 62, Highest: 62, Calculation: 130, Measurement: 110, Scoring: 152, "Target value": 76, "Share of score": 88, "Scale minimum": 88, "Scale maximum": 92,
  "Limit on": 170, "At least": 62, "At most": 62, "Pre-mix": 96, Part: 120, "Composition (%)": 100 };
const NOTE = "Add ingredients or measurements in the next empty row", YELLOW = "Yellow = fill in", OPTIONAL = "Optional", NEEDED = "Needed for ";
const cellOf = v => v === null || v === undefined ? "" : v;

// The tables of Setup, from left to right: [headings, rows, title]. Only what this project uses.
function tables(s) {
  const properties = s.properties ?? [], all = s.ingredients ?? [], calc = all.some(i => i.calculation), unit = i => i.unit || unitIn(i.name) || (i.type === "Process setting" ? "" : s.unit ?? "g");
  const out = [[[...HEADS.ingredients, ...(calc ? [CALC] : []), ...properties], all.map(i => [i.name, unit(i), i.low, i.high, ...(calc ? [i.calculation] : []), ...properties.map(p => i.properties?.[p])]), TITLE]];
  if (!all.length) out[0][1].push(["", s.unit ?? "g"]);           // the first row shows what goes there
  const add = (heads, rows) => out.push([heads, rows, NAMES.get(heads)]);
  if (s.limits?.length) add(HEADS.limits, s.limits.map(l => [l.text, l.low, l.high]));
  add(HEADS.measurements, (s.measurements ?? []).map(m => [m.name, shownGoal(m.goal), m.target, m.share, m.min ?? 0, m.max ?? 10]));
  if (s.parts?.length) add(HEADS.parts, s.parts.map(p => [p.of, p.name, p.percent]));
  return out;
}
function setupGrid(s) {
  const blocks = tables(s);
  const width = blocks.reduce((t, b) => t + b[0].length + 1, -1), deep = Math.max(...blocks.map(b => b[1].length));
  const grid = Array.from({ length: TOP + 1 + deep }, () => Array(width).fill(""));
  grid[0][0] = NOTE;
  grid[2].splice(0, 3, inUnit(TITLES.size, s.unit ?? "g"), cellOf(s.size), OPTIONAL);
  let from = 0;
  blocks.forEach(([heads, rows, title]) => {
    grid[TOP - 1][from] = title;
    heads.forEach((h, j) => { grid[TOP][from + j] = h; });
    rows.forEach((row, i) => row.forEach((v, j) => { grid[TOP + 1 + i][from + j] = cellOf(v); }));
    from += heads.length + 1;
  });
  return grid;
}
// Text from people and files goes in as text: Excel would take "+ crisp" for a formula, and "1-1" for a date.
const FORMULA = /^[=+\-@']/, DATE = /^\d+\s*[-/.:]\s*\w|^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ ./-]*\d/i;
export const asText = v => typeof v === "string" && (FORMULA.test(v) || DATE.test(v)) && Number.isNaN(Number(v)) ? `'${v}` : v;
const write = (sheet, row, column, grid) => { sheet.getRange(`${at(row, column)}:${at(row + grid.length - 1, column + grid[0].length - 1)}`).values = grid.map(r => r.map(asText)); };
const down = (column, from, to = from + ROOM - 1) => `${at(from, column)}:${at(to, column)}`;

function shadeWhen(sheet, address, formula, color) {
  const rule = sheet.getRange(address).conditionalFormats.add("Custom");
  rule.custom.rule.formula = formula;
  rule.custom.format.fill.color = color;
  return rule.custom.format;
}
// Not used: gray, and a number in it crossed out.
function crossOut(sheet, address, formula) {
  const { font } = shadeWhen(sheet, address, formula, COLOR.ours);
  font.color = "#8A8A8A";
  font.strikethrough = true;
}
const shadeSize = (sheet, size, beside) => shadeWhen(sheet, size, `=AND(${size}="",LEFT(${beside},${NEEDED.length})="${NEEDED}")`, COLOR.fill);
function hint(range, message, rule = null, refusal = "") {
  if (rule) {
    range.dataValidation.rule = rule;
    range.dataValidation.errorAlert = { title: "Food Optimizer", message: refusal, showAlert: true, style: "Stop" };
  }
  range.dataValidation.prompt = { title: "", message, showPrompt: true };
}
// A new column takes over its neighbour's looks and checks; start plain.
function clean(range) { range.clear("Formats"); range.dataValidation.clear(); range.conditionalFormats.clearAll(); }
const list = values => ({ list: { inCellDropDown: true, source: values.join(",") } });
const ANY = { decimal: { formula1: -1e9, formula2: 1e9, operator: "Between" } };
const atLeast = n => ({ decimal: { formula1: n, operator: "GreaterThanOrEqualTo" } });

function headings(sheet, row, column, count) {
  const range = sheet.getRange(`${at(row, column)}:${at(row, column + count - 1)}`);
  range.format.font.bold = true;
  range.format.fill.color = COLOR.head;
}
// Hints, checks and shading for one block of Setup, whose first heading is in `column`.
function dressSetup(sheet, heads, column, top = TOP) {
  const first = top + 1, is = Object.fromEntries(heads.map((h, i) => [h, letter(column + i)])), range = h => sheet.getRange(down(column + heads.indexOf(h), first));
  const row = first + 1;                                         // as Excel counts
  headings(sheet, top, column, heads.length);
  heads.forEach((h, i) => { if (WIDTH[h]) sheet.getRange(`${letter(column + i)}:${letter(column + i)}`).format.columnWidth = WIDTH[h]; });
  for (const h of heads) if (!["Name", "Unit", CALC, "Measurement", "Scoring", "Limit on", "Pre-mix", "Part"].includes(h)) sheet.getRange(at(top, column + heads.indexOf(h))).format.horizontalAlignment = "Right";
  if (is.Name) {
    const when = (h, formula) => shadeWhen(sheet, down(column + heads.indexOf(h), first), formula, COLOR.fill);
    when("Name", `=AND($${is.Name}${row}="",COUNTA($${is.Name}$${row}:$${is.Name}$${row + ROOM - 1})<2,ROW()=${row}+COUNTA($${is.Name}$${row}:$${is.Name}$${row + ROOM - 1}))`);
    shadeAmounts(sheet, column, [is.Lowest, is.Highest], is[CALC], first);
    when("Unit", `=AND($${is.Name}${row}<>"",$${is.Unit}${row}="")`);
    hint(range("Name"), "Such as Flour, or Baking time");
    hint(range("Unit"), "Such as g, %, min or °C");
    for (const h of ["Lowest", "Highest"]) hint(range(h), `${h} to try`, ANY, "Enter a number");
    if (is[CALC]) dressCalculation(sheet, column + heads.indexOf(CALC), first);
    heads.forEach((h, i) => { if (![...HEADS.ingredients, CALC].includes(h)) dressProperty(sheet, column + i, h, column, { unit: column + 1, size: "$A$3" }, top); });
  }
  if (is.Measurement) {
    shadeWhen(sheet, down(column, first, first), `=COUNTA($${is.Measurement}$${row}:$${is.Measurement}$${row + ROOM - 1})=0`, COLOR.fill);
    shadeWhen(sheet, down(column + 1, first), `=AND($${is.Measurement}${row}<>"",$${is.Scoring}${row}="")`, COLOR.fill);
    shadeWhen(sheet, down(column + 2, first), `=AND(ISNUMBER(SEARCH("target",$${is.Scoring}${row})),$${is["Target value"]}${row}="")`, COLOR.fill);
    crossOut(sheet, down(column + 2, first), `=AND($${is.Scoring}${row}<>"",ISERROR(SEARCH("target",$${is.Scoring}${row})))`);
    // A property such as cost, scored: worked out from the amounts, so it needs a scale of its own.
    for (const h of ["Scale minimum", "Scale maximum"]) if (is[h]) shadeWhen(sheet, down(column + heads.indexOf(h), first), `=AND($${is.Measurement}${row}<>"",$${is[h]}${row}="",COUNTIF($${top + 1}:$${top + 1},$${is.Measurement}${row})>0)`, COLOR.fill);
    hint(range("Measurement"), "What you score, such as Crispness");
    hint(range("Scoring"), "Choose one", list(GOALS.map(shownGoal)), "Choose from the list");
    hint(range("Target value"), `The score you want. Only used with ${shownGoal("Target")}`, ANY, "Enter a number");
    hint(range("Share of score"), "Out of 100. Blanks share the rest", { decimal: { formula1: 0, operator: "GreaterThan" } }, "Enter a number above 0");
    hint(range("Scale minimum"), "Lowest possible score. Blank means 0", ANY, "Enter a number");
    hint(range("Scale maximum"), "Highest possible score. Blank means 10", ANY, "Enter a number");
  }
  if (is["Limit on"]) {
    hint(range("Limit on"), "Such as Flour + Butter, All ingredients, or Cost ($/kg)");
    for (const h of ["At least", "At most"]) hint(range(h), "Blank means no limit", atLeast(0), "Enter a number, 0 or more");
  }
  if (is.Part) {
    hint(range("Pre-mix"), "The pre-mix this is part of");
    hint(range("Composition (%)"), "Optional. Parts add up to 100", { decimal: { formula1: 0, formula2: 100, operator: "Between" } }, "Enter 0 to 100");
  }
}
// Yellow until filled in, unless a calculation gives the amount: then gray, as only Fill to total uses them.
function shadeAmounts(sheet, name, amounts, calculation, first) {
  for (const k of amounts) shadeWhen(sheet, `${k}${first + 1}:${k}${first + ROOM}`, `=AND($${letter(name)}${first + 1}<>"",$${k}${first + 1}=""${calculation ? `,$${calculation}${first + 1}=""` : ""})`, COLOR.fill);
  const text = `TRIM(SUBSTITUTE($${calculation}${first + 1},"=",""))`;
  if (calculation) for (const k of amounts) crossOut(sheet, `${k}${first + 1}:${k}${first + ROOM}`, `=AND($${calculation}${first + 1}<>"",${text}<>"Fill to total",${text}<>"rest")`);
}
function dressCalculation(sheet, column, first) {
  const range = sheet.getRange(down(column, first));
  range.numberFormat = "@";                                      // so "= 2.2 * Protein" stays as typed
  hint(range, "Such as 50% of Butter, 2.2 * Protein, or Fill to total");
}
// Yellow only beside what is added up: its unit is the one in the heading of the batch size.
function dressProperty(sheet, column, name, names, { type = -1, unit = -1, size }, top) {
  const row = top + 2, own = `$${letter(unit)}${row}`;
  shadeWhen(sheet, down(column, top + 1), `=AND($${letter(names)}${row}<>"",${letter(column)}${row}=""${type < 0 ? "" : `,$${letter(type)}${row}<>"Process setting"`}${unit < 0 || !size ? "" : `,OR(${own}="",RIGHT(${size},LEN(${own})+2)="("&${own}&")")`})`, COLOR.fill);
  headings(sheet, top, column, 1);
  sheet.getRange(at(top, column)).format.horizontalAlignment = "Right";
  sheet.getRange(`${letter(column)}:${letter(column)}`).format.columnWidth = Math.max(70, 6.5 * name.length);
  hint(sheet.getRange(down(column, top + 1)), `${name} of this ingredient`, atLeast(0), "Enter a number, 0 or more");
}

const KEY = ["Fill in", "Filled in for you", "Add your own formulations below, and your own columns anywhere"];
const OLD_KEY = ["Add your own formulations in the next empty row", "Add your own formulations in the next empty row, and your own columns anywhere"];                    // in projects made earlier
function writeKey(sheet) {
  sheet.getRange("A1:C1").values = [KEY];
  [COLOR.fill, COLOR.ours].forEach((color, i) => { sheet.getRange(at(0, i)).format.fill.color = color; });
}

// The columns of Formulations, in order: [heading, kind, name].
const columnsOf = s => [["Round", "round"], ["Formulation", "number"],
  ...s.ingredients.map(i => [i.name, i.type === "Process setting" ? "setting" : "ingredient"]),
  ...(s.ingredients.length ? [[TITLES.total, "total"]] : []), ...(s.properties ?? []).map(p => [p, "property"]),
  ...s.measurements.filter(m => !m.property).map(m => [m.name, "measurement"]), ...(s.measurements.length ? [[TITLES.score, "score"]] : []), [TITLES.notScored, "not scored"], [TITLES.notes, "notes"]];

export const digits = n => `0.${"0".repeat(n)}`;
function dressForms(sheet, setup, heads, top, only, places = 1) {
  const first = top + 1, row = first + 1, kind = new Map(columnsOf(setup).map(([h, k]) => [same(h), k])), c = h => heads.findIndex(x => same(x) === same(h));
  const no = letter(c("Formulation")), round = letter(c("Round")), out = c(TITLES.notScored);
  for (const h of only) {
    const k = kind.get(same(h)), column = c(h), here = letter(column), range = sheet.getRange(down(column, first));
    headings(sheet, top, column, 1);
    const gray = ["round", "number", "total", "property", "score"].includes(k), numeric = !["not scored", "notes"].includes(k);
    if (gray) range.format.fill.color = COLOR.ours;
    if (numeric) { sheet.getRange(at(top, column)).format.horizontalAlignment = "Right"; range.format.horizontalAlignment = "Right"; }
    sheet.getRange(`${here}:${here}`).format.columnWidth = k === "round" ? 62 : k === "notes" ? 160 : Math.max(62, 6.2 * h.length + 14);
    const wanted = ["ingredient", "setting", "measurement"].includes(k), off = out < 0 ? "" : `$${letter(out)}${row}`;
    if (wanted) shadeWhen(sheet, down(column, first), `=AND($${no}${row}<>"",${here}${row}=""${off && `,${off}=""`})`, COLOR.fill);
    if (k === "ingredient") { range.numberFormat = digits(places); hint(range, "Change it if you weighed out something else", atLeast(0), "Enter a number, 0 or more"); }
    if (k === "setting") { const { unit } = setup.ingredients.find(i => same(i.name) === same(h)); hint(range, `What was used${unit ? `, in ${unit}` : ""}`); }
    if (k === "total") range.numberFormat = digits(places);
    if (k === "property") range.numberFormat = "0.00";
    if (k === "score") { range.numberFormat = "0.0"; hint(range, "Filled in while Food Optimizer is open"); }
    if (k === "round" || k === "number") hint(range, "Leave blank. Filled in for you");
    if (k === "not scored") hint(range, "Choose x if it failed or was not made", list(["x"]), "Choose x, or leave it blank");
  }
  scoreChecks(sheet, setup, heads, top);
}
function scoreChecks(sheet, setup, heads, top) {
  for (const m of setup.measurements) {
    const column = heads.findIndex(x => same(x) === same(m.name));
    if (m.property || column < 0) continue;
    hint(sheet.getRange(down(column, top + 1)), `${m.min} to ${m.max}${m.goal === "Target" && m.target !== null ? `, target ${m.target}` : m.goal ? `, ${m.goal.toLowerCase()}` : ""}`,
      { decimal: { formula1: m.min, formula2: m.max, operator: "Between" } }, `Enter a number from ${m.min} to ${m.max}`);
  }
}
const weights = setup => setup.ingredients.filter(i => i.type !== "Process setting").length;      // how many were there at the last Round, to notice a new one
// What is in the total, and the unit of what is not.
const partsOf = setup => Object.fromEntries(setup.ingredients.map(i => [i.name, i.type === "Process setting" ? i.unit : null]));
const checksOf = setup => JSON.stringify(setup.measurements.map(m => [m.name, m.min, m.max, m.goal, m.target]));

// Total and property columns, as ordinary Excel formulas that stay right without the plugin.
function formulasFor(book, heads, line) {
  const { setup } = book, r = line + 1, c = h => heads.findIndex(x => same(x) === same(h)), weighed = setup.ingredients.filter(i => i.type !== "Process setting");
  const columns = weighed.map(i => c(i.name)).filter(k => k >= 0).sort((a, b) => a - b), runs = [];
  for (const k of columns) if (runs.length && runs.at(-1)[1] === k - 1) runs.at(-1)[1] = k; else runs.push([k, k]);
  if (!runs.length) return {};
  const amounts = runs.map(([a, b]) => `${letter(a)}${r}:${letter(b)}${r}`), all = amounts.join(","), place = setup.place, head = place.head;
  const out = { [TITLES.total]: `=IF(COUNT(${all})=0,"",SUM(${all}))` }, there = `'${book.sheets.setup.replace(/'/g, "''")}'!`;
  const block = k => `${there}$${letter(k)}$${place.top + 2}:$${letter(k)}$${place.top + 1 + ROOM}`;
  for (const p of setup.properties) {
    const names = block(place.columns.name), values = block(place.properties[p]), h = runs.map(([a, b]) => `${letter(a)}$${head}:${letter(b)}$${head}`);
    const known = h.map(x => `SUMPRODUCT(COUNTIFS(${names},${x},${values},"<>"))`).join("+"), sum = h.map((x, i) => `SUMPRODUCT(${amounts[i]},SUMIF(${names},${x},${values}))`).join("+");
    out[p] = `=IFERROR(IF(OR(COUNT(${all})<${columns.length},${known}<${columns.length}),"",(${sum})/SUM(${all})),"")`;
  }
  return out;
}
function writeFormulas(sheet, book, heads, lines) {
  book.setup.place.head = book.formsPlace.top + 1;
  for (const [from, to] of together(lines)) {
    const rows = [];
    for (let line = from; line <= to; line++) rows.push(formulasFor(book, heads, line));
    for (const h of Object.keys(rows[0] ?? {})) {
      const k = heads.findIndex(x => same(x) === same(h));
      if (k >= 0) sheet.getRange(`${at(from, k)}:${at(to, k)}`).formulas = rows.map(f => [f[h]]);
    }
  }
}
const together = lines => { const out = []; for (const n of [...lines].sort((a, b) => a - b)) if (out.length && out.at(-1)[1] === n - 1) out.at(-1)[1] = n; else out.push([n, n]); return out; };

// Makes Setup and Formulations. `content`: {setup, rows?, places?, more?}; rows are {round, number, amounts, scores, note}.
export async function createSheets(content) {
  const made = [];
  try { return await makeSheets(content, made); } catch (e) {
    if (made.length) await inExcel(async context => {            // Excel keeps what it did before it refused: take it away again
      const sheets = made.map(id => context.workbook.worksheets.getItemOrNullObject(id));
      sheets.forEach(s => s.load("isNullObject"));
      await context.sync();
      for (const s of sheets.filter(s => !s.isNullObject)) { s.visibility = "Visible"; s.delete(); }
      await context.sync();
    }, true).catch(() => {});
    throw e;
  }
}
const makeSheets = ({ setup: given, rows = [], places = 1, more = {}, show = "setup" }, made) => inExcel(async context => {
  const setup = { ...given, measurements: given.measurements.map(m => ({ ...m, min: m.min ?? 0, max: m.max ?? 10 })),
    ingredients: given.ingredients.map(i => ({ ...i, calculation: String(i.calculation ?? "").replace(/^\s*=\s*/, "") })) };      // Excel would take "= 2.2 * Protein" for a formula
  const unit = setup.unit ?? "g";
  if (await open(context)) throw new Error("This workbook already has a project. Start the new one in a new workbook.");
  const old = await find(context, { name: RECORD });
  const s = await addSheet(context, "Setup");
  made.push(s.id);
  const f = await addSheet(context, "Formulations");
  made.push(f.id);
  const grid = setupGrid(setup), widest = grid[0].length;
  write(s, 0, 0, grid);
  let from = 0;
  for (const [heads] of tables(setup)) {
    dressSetup(s, heads, from);
    from += heads.length + 1;
  }
  shadeWhen(s, "A2", `=$A$2="${YELLOW}"`, COLOR.fill);
  shadeSize(s, "B3", "C3");
  s.getRange("C3").format.font.color = COLOR.quiet;
  s.getRange(`A${TOP}:${at(TOP - 1, widest - 1)}`).format.font.bold = true;
  s.getRange("A3").format.font.bold = true;
  s.getRange("A3").format.columnWidth = 140;
  hint(s.getRange("B3"), "What the ingredients add up to", { decimal: { formula1: 0, operator: "GreaterThan" } }, "Enter a number above 0");
  s.freezePanes.freezeRows(TOP + 1);

  const heads = columnsOf(setup).map(h => h[0]), c = h => heads.indexOf(h);
  writeKey(f);
  write(f, 1, 0, [heads.map(h => h === TITLES.total ? inUnit(h, unit) : h)]);
  dressForms(f, setup, heads, 1, heads, places);
  f.getRange("B:B").format.columnWidth = 100;
  if (rows.length) {
    write(f, 2, 0, rows.map((r, i) => { const out = heads.map(h => cellOf(r.amounts[h] ?? r.scores?.[h]));
      out[c("Round")] = r.round || "Past"; out[c("Formulation")] = r.number ?? i + 1; out[c(TITLES.notes)] = r.note ?? ""; if (r.notScored) out[c(TITLES.notScored)] = "x"; return out; }));
  }
  f.freezePanes.freezeAt(f.getRange("A1:B2"));

  const hidden = old ?? context.workbook.worksheets.add(RECORD);
  hidden.visibility = "VeryHidden";
  const record = { version: 1, seed: Math.floor(Math.random() * 2 ** 31), next: 1 + Math.max(0, ...rows.map((r, i) => r.number ?? i + 1)), retired: [], since: {}, ranges: {}, places, unit,
    setup: { id: s.id, name: s.name }, forms: { id: f.id, name: f.name }, columns: heads.filter(h => ![...Object.values(TITLES), "Round", "Formulation"].includes(h)), checks: checksOf(setup), sizeRule: true, known: weights(setup), settings: setup.ingredients.filter(i => i.type === "Process setting" && !i.unit && !unitIn(i.name)).map(i => i.name), ...more };
  keep(hidden, record);
  await context.sync();
  const book = await open(context);
  if (rows.length && book.formsPlace) writeFormulas(f, book, heads, book.rows.map(r => r.line));
  const first = show === "setup" ? s : f;
  first.activate();
  first.getRange(show === "setup" ? at(TOP + 1, 0) : "A1").select();
  await context.sync();
  return public_(await open(context));
}, true);

// Takes the example away again, with its Review and its sheet to print. Every other sheet stays.
export const removeExample = () => inExcel(async context => {
  const book = await open(context), sheets = context.workbook.worksheets;
  if (!book?.record.example || book.gone) throw new Error("This is not the example.");
  const { record, on } = book, gone = [on.setup, on.forms, on.hidden];
  for (const [was, mark] of [[record.review, REVIEW], [record.print, PRINT]]) {
    const sheet = await findOurs(context, was, ...mark);
    if (sheet) gone.push(sheet);
  }
  gone.forEach(s => s.load("id"));
  sheets.load("items/id, items/visibility");
  await context.sync();
  const ids = gone.map(s => s.id), rest = sheets.items.find(s => s.visibility === "Visible" && !ids.includes(s.id));
  (rest ? sheets.getItem(rest.id) : await addSheet(context, "Sheet1")).activate();        // Excel needs one sheet that can be seen
  on.hidden.visibility = "Visible";                              // it refuses to delete a very hidden one
  gone.forEach(s => s.delete());
  await context.sync();
}, true);

// What another project would need to start from this one.
export function createSheetsContent({ setup, rows, problems, record: _ }, record, withRows) {
  if (!setup) throw new Error("The Setup sheet in that workbook could not be read. Open it there and put back any missing headings.");
  if (withRows && problems.length) throw new Error(`Correct this in that workbook first, then save it and choose it again. ${problems[0].message}`);
  return { setup, places: record.places ?? 1,
    rows: withRows ? rows.map(r => ({ number: r.number, round: r.round, amounts: r.amounts, scores: r.scores, notScored: r.notScored })) : [],
    more: withRows ? { retired: record.retired ?? [], since: record.since ?? {}, made: record.made ?? [] } : {} };
}

// ---- changes while a project runs

// Everything the sheets need after the user changed Setup: new columns, numbers, checks and the record. Changes nothing else.
export const settle = (known = {}) => inExcel(async context => {
  let book = await open(context);
  if (!book?.setup || !book.formsPlace || book.asks) return public_(book);
  const { setup, record, on } = book, before = JSON.stringify(record);
  let heads = [...book.formsPlace.heads], changed = false;
  const top = book.formsPlace.top, c = h => heads.findIndex(x => same(x) === same(h)), wanted = columnsOf(setup).map(h => h[0]);
  const key = [...book.formsGrid[0]];
  // A cost column that left Setup or was renamed there: it goes from here too, unless somebody typed into it.
  const gone = (record.properties ?? []).filter(p => c(p) >= 0 && !setup.properties.some(q => same(q) === same(p)) && !book.emptied.some(e => same(e) === same(p)) && book.own.some(o => same(o) === same(p)));
  const cells = gone.map(p => on.forms.getRange(`${at(top + 1, c(p))}:${at(Math.max(top + 1, book.formsGrid.length - 1), c(p))}`));
  if (gone.length) { cells.forEach(r => r.load("formulas")); await context.sync(); }
  const emptied = [...book.emptied, ...gone.filter((p, i) => cells[i].formulas.every(([f]) => f === "" || String(f).startsWith("=")))];
  for (const name of emptied) {                             // ours, unused, and gone from Setup: a name that was still being typed
    const column = c(name);
    on.forms.getRange(`${letter(column)}:${letter(column)}`).delete("Left");
    heads.splice(column, 1);
    key.splice(column, 1);
  }
  if (book.toAdd.length || emptied.length) {
    for (const { name } of [...book.toAdd, ...(c(TITLES.total) < 0 && setup.ingredients.length ? [{ name: TITLES.total }] : []), ...(c(TITLES.score) < 0 && setup.measurements.length ? [{ name: TITLES.score }] : [])]) {
      // after the nearest of our columns that comes before it in the usual order
      const before = wanted.slice(0, wanted.indexOf(name)).reverse().find(h => c(h) >= 0), column = before === undefined ? heads.length : c(before) + 1;
      if (column < heads.length) on.forms.getRange(`${letter(column)}:${letter(column)}`).insert("Right");
      heads.splice(column, 0, name);
      key.splice(column, 0, "");
      const fresh = on.forms.getRange(`${letter(column)}:${letter(column)}`);
      clean(fresh);
      on.forms.getRange(at(top, column)).values = [[asText(name === TITLES.total ? inUnit(name, setup.unit) : name)]];
      dressForms(on.forms, setup, heads, top, [name], record.places ?? 1);
    }
    if (top > 0 && KEY.some(k => key.includes(k))) {             // the key stays in the first four cells
      key.forEach((v, i) => { if ([...KEY, ...OLD_KEY].includes(v)) { on.forms.getRange(at(0, i)).clear("Contents"); on.forms.getRange(at(0, i)).clear("Formats"); } });
      writeKey(on.forms);
    }
    writeFormulas(on.forms, book, heads, book.rows.map(r => r.line));
    changed = true;
  }
  if (book.unnumbered.length) {
    for (const row of book.unnumbered) {
      on.forms.getRange(at(row.line, c("Formulation"))).values = [[row.number]];
      if (!row.label) on.forms.getRange(at(row.line, c("Round"))).values = [[book.newest ? "Own" : "Past"]];
    }
    changed = true;
  }
  const noTotal = book.rows.filter(r => c(TITLES.total) >= 0 && blank(book.formsGrid[r.line][c(TITLES.total)]) && Object.values(r.amounts).some(v => v !== null));
  if (!book.toAdd.length && noTotal.length) { writeFormulas(on.forms, book, heads, noTotal.map(r => r.line)); }
  if (known.places && known.places !== record.places) {
    record.places = known.places;
    for (const h of [...setup.ingredients.filter(i => i.type !== "Process setting").map(i => i.name), TITLES.total]) if (c(h) >= 0) on.forms.getRange(down(c(h), top + 1)).numberFormat = digits(known.places);
  }
  for (const [number, name, value] of known.filled ?? []) {
    const cell = book.blanks.find(b => b.number === number && b.name === name);
    if (cell) { on.forms.getRange(cell.cell).values = [[value]]; changed = true; }
  }
  if (setup.unit !== (record.unit ?? "g")) {                     // only the headings follow
    const [r, k] = setup.sizeAt ?? [];
    if (setup.sizeAt) on.setup.getRange(at(r, k - 1)).values = [[inUnit(TITLES.size, setup.unit)]];
    if (c(TITLES.total) >= 0) on.forms.getRange(at(top, c(TITLES.total))).values = [[inUnit(TITLES.total, setup.unit)]];
    if (setup.unit === "%" && setup.size === null && setup.sizeAt) on.setup.getRange(at(r, k)).values = [[100]];
    changed = true;
  }
  record.unit = setup.unit;
  const { columns } = setup.place, parts = partsOf(setup);
  for (const i of setup.ingredients) if (columns.unit >= 0 && i.unit && i.columns.name === columns.name && blank(book.setupGrid[i.line][columns.unit])) on.setup.getRange(at(i.line, columns.unit)).values = [[asText(i.unit)]];
  // "Flour " is Flour here, but not to the formulas of the cost columns.
  for (const i of setup.ingredients) if (typeof book.setupGrid[i.line][i.columns.name] === "string" && book.setupGrid[i.line][i.columns.name] !== i.name) on.setup.getRange(at(i.line, i.columns.name)).values = [[asText(i.name)]];
  // In or out of the total since the last time, because its unit changed.
  const moved = Object.keys(parts).filter(n => record.parts && n in record.parts && record.parts[n] !== parts[n] && c(n) >= 0);
  if (moved.length) {
    for (const n of moved) if ((record.parts[n] === null) !== (parts[n] === null)) clean(on.forms.getRange(down(c(n), top + 1)));
    dressForms(on.forms, setup, heads, top, moved, record.places ?? 1);
    writeFormulas(on.forms, book, heads, book.rows.map(r => r.line));
    changed = true;
  }
  record.parts = parts;
  const was = book.setupGrid[1]?.[0] ?? "", said = setup.yellow ? YELLOW : "";
  if (book.setupGrid[0]?.[0] === NOTE && ["", YELLOW].includes(was) && was !== said) on.setup.getRange("A2").values = [[said]];
  if (setup.sizeAt) {                                            // beside the batch size: whether it can stay blank
    const [r, k] = setup.sizeAt, beside = String(book.setupGrid[r][k + 1] ?? ""), wanted = setup.needsSize ? NEEDED + setup.needsSize : OPTIONAL;
    if (beside !== wanted && (beside === OPTIONAL || beside.startsWith(NEEDED))) on.setup.getRange(at(r, k + 1)).values = [[wanted]];
    if (setup.needsSize && !record.sizeRule) { shadeSize(on.setup, at(r, k), at(r, k + 1)); record.sizeRule = true; }
  }
  if (record.checks !== checksOf(setup)) { scoreChecks(on.forms, setup, heads, top); record.checks = checksOf(setup); }
  upToDate(book);
  record.next = Math.max(record.next ?? 1, book.next);
  if (JSON.stringify(record) !== before) keep(on.hidden, record);
  await context.sync();
  if (changed) book = await open(context);
  return public_(book);
});

// What a Round is made from.
const madeFrom = ({ setup: s }) => JSON.stringify([s.unit, s.size, s.ingredients.map(i => [i.name, i.type, i.unit, i.low, i.high, i.calculation, i.properties]), s.measurements.map(m => [m.name, m.goal, m.target, m.share, m.min, m.max]), s.limits.map(l => [l.on, l.property, l.low, l.high])]);
// Adds a Round under the last formulation. `seen` is the book it was made from: if somebody added a Round or changed Setup since, nothing is written.
export const writeRound = (rows, seen, { places = 1, replace = false } = {}) => inExcel(async context => {
  let book = await open(context);
  if (!book?.formsPlace) throw new Error("The Formulations sheet has just changed. Try again.");
  // A formulation of one's own typed meanwhile is no reason to throw the Round away.
  const made = b => JSON.stringify(b.record.made ?? []);
  if (book.newest !== seen.newest || made(book) !== made(seen) || (replace && book.next !== seen.next)) throw new Error(`Round ${book.newest} was added by someone else, so nothing was changed. Score that Round first.`);
  if (!book.setup || madeFrom(book) !== madeFrom(seen)) throw new Error("Setup changed while this was generating, so nothing was added. Generate again.");
  const { record, on } = book, round = replace ? book.newest : book.newest + 1;
  if (replace) {
    const gone = replaceable(book);
    record.retired = [...record.retired, ...gone.map(r => r.amounts).filter(a => !Object.values(a).includes(null))].slice(-200);
    const end = letter(book.formsPlace.heads.findLastIndex(h => h));                              // cells beside the table stay
    for (const row of [...gone].sort((a, b) => b.line - a.line)) on.forms.getRange(`A${row.line + 1}:${end}${row.line + 1}`).delete("Up");
    record.next = book.next;
    keep(on.hidden, record);
    await context.sync();
    book = { ...await open(context) };
  }
  const { heads, last } = book.formsPlace, c = h => heads.findIndex(x => same(x) === same(h)), from = last + 1, to = last + rows.length;
  if (book.formsGrid.slice(from, to + 1).some(r => r.some(v => !blank(v)))) on.forms.getRange(`${from + 1}:${to + 1}`).insert("Down");      // a note is in the way: move it down
  const put = (h, values) => { if (c(h) >= 0) on.forms.getRange(`${at(from, c(h))}:${at(to, c(h))}`).values = values.map(v => [v]); };
  const first = Math.max(seen.next, book.next);
  put("Round", rows.map(() => round));
  put("Formulation", rows.map((_, i) => first + i));
  for (const i of book.setup.ingredients) put(i.name, rows.map(r => r[i.name]));
  writeFormulas(on.forms, book, heads, rows.map((_, i) => from + i));
  upToDate(book);
  record.next = first + rows.length;
  record.known = weights(book.setup);
  record.mixes = Object.fromEntries([...new Set(book.setup.parts.map(p => p.of))].map(of => [of, book.setup.parts.filter(p => p.of === of).map(p => [p.name, p.percent])]));
  record.made = [...(replace ? record.made ?? [] : []), ...rows.map((_, i) => first + i)];
  record.given = [...(record.given ?? []), ...rows.map((r, i) => [first + i, r])].slice(-40);
  places = record.places = Math.max(places, record.places ?? 1);
  for (const h of [...book.setup.ingredients.filter(i => i.type !== "Process setting").map(i => i.name), TITLES.total]) if (c(h) >= 0) on.forms.getRange(`${at(from, c(h))}:${at(to, c(h))}`).numberFormat = digits(places);
  keep(on.hidden, record);
  const score = book.setup.measurements.find(m => !m.property);
  on.forms.activate();
  on.forms.getRange(at(from, score ? c(score.name) : c("Formulation"))).select();
  await context.sync();
  return public_(await open(context));
}, true);
// Made by the plugin, in the newest Round, without a single score, and with nothing written in the user's own columns.
export const replaceable = book => book.rows.filter(r => r.state === "open" && (book.record.made ?? []).includes(r.number) && !book.own.some(h => !blank(book.formsGrid[r.line][book.formsPlace.column(h)])) && !Object.values(r.scores).some(v => v !== null));

// The score of each formulation, for sorting, filtering and charts in Excel. The same scores again change nothing.
export const writeScores = scores => inExcel(async context => {
  const book = await open(context), column = book?.formsPlace?.column(TITLES.score) ?? -1, now = new Map(scores);
  if (column < 0) return;
  for (const { number, line } of book.rows) {
    const value = now.has(number) ? Math.round(now.get(number) * 10) / 10 : "", was = book.formsGrid[line][column] ?? "";
    if (value !== was) book.on.forms.getRange(at(line, column)).values = [[value]];
  }
  await context.sync();
});

// The step of setting up that the panel is on; 0 when there are no steps any more.
export const guide = step => inExcel(async context => {
  const { record, on } = await open(context);
  record.guide = step;
  keep(on.hidden, record);
  await context.sync();
}, true);

// Fills in blank cells of formulations: [{number, name, value}]. Found again now, as somebody may have sorted since.
export const fillIn = cells => inExcel(async context => {
  const { rows, on, formsGrid, formsPlace } = await open(context);
  for (const { number, name, value } of cells) {
    const row = rows.find(r => r.number === number), k = formsPlace.column(name);
    if (row && k >= 0 && blank(formsGrid[row.line][k])) on.forms.getRange(at(row.line, k)).values = [[value]];
  }
  await context.sync();
}, true);

export const goTo = ({ sheet, cell }) => inExcel(async context => {
  const there = context.workbook.worksheets.getItem(sheet);
  there.activate();
  there.getRange(cell).select();
  await context.sync();
}, true);

// "It is a new one": the old column stays, as the user's own.
export const notRenamed = name => inExcel(async context => {
  const book = await open(context);
  book.record.columns = (book.record.columns ?? []).filter(c => same(c) !== same(name));
  book.record.others = [...(book.record.others ?? []), name];
  keep(book.on.hidden, book.record);
  await context.sync();
}, true);
export const renamed = (from, to) => inExcel(async context => {
  const book = await open(context), { formsPlace: { top, heads }, record, setup, on } = book, k = heads.findIndex(h => same(h) === same(from));
  on.forms.getRange(at(top, k)).values = [[asText(to)]];
  record.columns = (record.columns ?? []).map(c => same(c) === same(from) ? to : c);
  for (const map of [record.since, record.ranges]) if (map && from in map) { map[to] = map[from]; delete map[from]; }
  const again = r => Object.fromEntries(Object.entries(r).map(([n, v]) => [same(n) === same(from) ? to : n, v]));
  record.retired = (record.retired ?? []).map(again);
  record.given = (record.given ?? []).map(([n, r]) => [n, again(r)]);
  keep(on.hidden, record);
  await context.sync();
  return setup;
}, true);

export const addProperty = name => inExcel(async context => {
  const { on, record, setup: { place, properties, sizeAt } } = await open(context), known = Object.values(place.properties), c = place.columns;
  const column = 1 + Math.max(c.name, c.unit, c.type, c.low, c.high, c.calculation, ...known);
  if (properties.some(p => same(p) === same(name))) throw new Error(`${name} is already a column on Setup. Choose another name.`);
  on.setup.getRange(`${letter(column)}:${letter(column)}`).insert("Right");
  const fresh = on.setup.getRange(`${letter(column)}:${letter(column)}`);
  clean(fresh);
  on.setup.getRange(at(place.top, column)).values = [[asText(name)]];
  dressProperty(on.setup, column, name, c.name, { type: c.type, unit: c.unit, size: sizeAt && `$${letter(sizeAt[1] - 1)}$${sizeAt[0] + 1}` }, place.top);
  keep(on.hidden, { ...record, added: [...new Set([...(record.added ?? []), name])] });
  on.setup.activate();
  on.setup.getRange(at(place.top + 1, column)).select();
  await context.sync();
}, true);

// A row at the end of one of Setup's tables; the table is made when it is not there yet.
export const addToSetup = (which, row) => inExcel(async context => {
  const { on, setup: { place } } = await open(context), { line, column } = putRow(on.setup, place, which, row);
  on.setup.activate();
  on.setup.getRange(at(line, column)).select();
  await context.sync();
}, true);
function putRow(sheet, place, which, row) {
  const c = place.columns, heads = HEADS[which];
  const own = { limits: [c.on, c.least, c.most], parts: [c.mix, c.part, c.percent], measurements: [c.measurement, c.goal, c.target, c.share, c.min, c.max] }[which];
  let column = { limits: c.on, parts: c.mix, measurements: c.measurement }[which], line = place.free[{ limits: "limit", parts: "part", measurements: "measurement" }[which]];
  if (column < 0) {
    // limits go next to the ingredients, pre-mix parts at the end
    const beside = which === "limits" ? [c.set, c.setLow, c.setHigh] : Object.values(c);
    column = 2 + Math.max(place.end, ...beside);
    if (which === "limits") {
      const room = `${letter(column)}:${letter(column + heads.length)}`;
      sheet.getRange(room).insert("Right");
      clean(sheet.getRange(room));
    }
    sheet.getRange(at(place.top - 1, column)).values = [[NAMES.get(heads)]];
    sheet.getRange(at(place.top - 1, column)).format.font.bold = true;
    write(sheet, place.top, column, [heads]);
    dressSetup(sheet, heads, column, place.top);
    write(sheet, place.top + 1, column, [heads.map(h => cellOf(row[h]))]);
    return { line: place.top + 1, column };
  }
  // Each under its own heading: people may have put columns between them.
  const filled = heads.map((h, i) => [h, own[i], cellOf(row[h])]).filter(([, , v]) => v !== ""), lost = filled.find(([, k]) => k < 0);
  if (lost) throw new Error(`The heading ${lost[0]} is missing on Setup. Type it back, then try again.`);
  for (const [, k, v] of filled) write(sheet, line, k, [[v]]);
  return { line, column };
}

// An ingredient's calculation; the column is made for the first one. Only Fill to total keeps Lowest and Highest.
export const setCalculation = (name, text) => inExcel(async context => {
  const { on: { setup: sheet }, setup: { place, ingredients } } = await open(context), c = place.columns, { line } = ingredients.find(i => i.name === name), first = place.top + 1;
  let column = c.calculation;
  if (column < 0) {
    column = 1 + Math.max(c.name, c.unit, c.low, c.high);
    sheet.getRange(`${letter(column)}:${letter(column)}`).insert("Right");
    clean(sheet.getRange(`${letter(column)}:${letter(column)}`));
    sheet.getRange(at(place.top, column)).values = [[CALC]];
    headings(sheet, place.top, column, 1);
    sheet.getRange(`${letter(column)}:${letter(column)}`).format.columnWidth = WIDTH[CALC];
    dressCalculation(sheet, column, first);
    for (const k of [c.low, c.high]) sheet.getRange(down(k, first)).conditionalFormats.clearAll();
    shadeAmounts(sheet, c.name, [letter(c.low), letter(c.high)], letter(column), first);
  }
  sheet.getRange(at(line, column)).values = [[text]];
  if (!/^=?\s*(fill to total|rest)$/i.test(text)) for (const k of [c.low, c.high]) sheet.getRange(at(line, k)).values = [[""]];
  sheet.activate();
  sheet.getRange(at(line, column)).select();
  await context.sync();
}, true);

// The scale of a scored cost, worked out by the panel.
export const writeScale = (name, low, high) => inExcel(async context => {
  const { on, setup: { place: { columns: c }, measurements } } = await open(context), m = measurements.find(m => m.name === name);
  if (!m) return;
  on.setup.getRange(at(m.line, c.min)).values = [[low]];
  on.setup.getRange(at(m.line, c.max)).values = [[high]];
  await context.sync();
});

// Calls back, a moment after the last change, when anything in the workbook changes.
export function watch(changed) {
  let clock;
  // Somebody else's panel gets to add the columns for their own change before this one looks.
  const soon = async e => { clearTimeout(clock); clock = setTimeout(changed, e?.source === "Remote" ? 2500 : 250); };
  return inExcel(async context => {
    context.workbook.worksheets.onChanged.add(soon);
    context.workbook.worksheets.onActivated.add(soon);
    context.workbook.worksheets.onDeleted.add(soon);
    await context.sync();
  });
}
