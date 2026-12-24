import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import "./fake-excel.js";
import { burger } from "../src/setups.js";
import { makePrint } from "../src/print.js";
import { makeReview } from "../src/review.js";
import { addProperty, addToSetup, createSheets, fillIn, goTo, notRenamed, readBook, removeExample, renamed, replaceable, settle, setCalculation, watch, writeScale, writeRound, writeScores } from "../src/book.js";

const { book } = globalThis, start = JSON.stringify({ sheets: [] });
beforeEach(() => { Object.assign(book, JSON.parse(start), { active: null, refuse: null, refuseChecks: null, editing: false, selected: null, events: {}, calls: 0 }); });
const ing = (name, low, high, more = {}) => ({ name, type: "Ingredient", low, high, calculation: "", properties: {}, ...more });
const mea = (name, more = {}) => ({ name, goal: "Higher is better", target: null, share: null, min: 0, max: 10, ...more });
const COOKIE = { size: 100, ingredients: [ing("Flour", 40, 60), ing("Butter", 20, 30), ing("Sugar", 10, 30)], measurements: [mea("Crispness"), mea("Sweetness", { goal: "Target", target: 6 })] };
const ROWS = [{ Flour: 50, Butter: 25, Sugar: 25 }, { Flour: 45, Butter: 30, Sugar: 25 }];
const cookie = more => createSheets({ setup: { ...COOKIE, ...more } });
const v = (a, sheet = "Formulations") => book.value(sheet, a), type = (a, x, sheet = "Formulations") => { book.sheet(sheet).cells[a] = x; };
const rule = (sheet, a) => book.check(sheet, a);

test("a workbook without a project, or without our record, is left alone", async () => {
  assert.equal(await readBook(), null);
  book.addSheet("Setup", { A1: "mine" });
  assert.equal(await readBook(), null);
  assert.deepEqual(book.sheet("Setup").cells, { A1: "mine" });
});

test("starting from scratch: empty tables, ready to type in", async () => {
  const b = await createSheets({ setup: { size: null, ingredients: [], measurements: [] } });
  assert.equal(b.problems[0].message, "Enter your first ingredient");
  assert.deepEqual([b.problems[0].sheet, b.problems[0].cell, book.active, book.selected], ["Setup", "A7", "Setup", "A7"]);
  await settle();
  assert.deepEqual([v("A1", "Setup"), v("A2", "Setup"), v("A3", "Setup"), v("B3", "Setup"), v("C3", "Setup")], ["Add ingredients or measurements in the next empty row", "Yellow = fill in", "Default batch size (g)", "", "Optional"]);
  assert.deepEqual([v("A5", "Setup"), v("B7", "Setup")], ["Ingredients and process settings", "g"]);
  assert.deepEqual(book.grid("Setup")[5], ["Name", "Unit", "Lowest", "Highest", "", "Measurement", "Scoring", "Target value", "Share of score", "Scale minimum", "Scale maximum"]);
  assert.deepEqual([v("J6", "Setup"), v("K6", "Setup"), book.sheet("Setup").frozen, book.sheet("Formulations").frozen], ["Scale minimum", "Scale maximum", 6, "A1:B2"]);
  assert.ok(!Object.values(book.sheet("Setup").hidden ?? {}).some(Boolean), "nothing is hidden");
  assert.deepEqual(book.grid("Formulations")[0].slice(0, 3), ["Fill in", "Filled in for you", "Add your own formulations below, and your own columns anywhere"]);
  assert.equal(rule("Formulations", "B3").prompt.message, "Leave blank. Filled in for you");
  assert.equal(book.sheet("_FoodOptimizer").visibility, "VeryHidden");
});

test("typing a set-up makes the columns of Formulations, in order", async () => {
  await createSheets({ setup: { size: null, ingredients: [], measurements: [] } });
  for (const [a, x] of Object.entries({ A7: "Flour", C7: 40, D7: 60, A8: "Butter", C8: 20, D8: 30, F7: "Crispness", G7: "Higher is better" })) type(a, x, "Setup");
  const b = await settle();
  assert.deepEqual(b.problems, []);
  assert.deepEqual(b.formsPlace.heads, ["Round", "Formulation", "Flour", "Butter", "Total (g)", "Crispness", "Score (out of 100)", "Not scored", "Notes"]);
  type("F8", "Sweetness", "Setup"); type("G8", "Higher is better", "Setup");
  await settle();
  for (const [a, x] of [["A9", "Bake time (min)"], ["C9", 5], ["D9", 9]]) type(a, x, "Setup");
  assert.deepEqual((await settle()).formsPlace.heads, ["Round", "Formulation", "Flour", "Butter", "Bake time (min)", "Total (g)", "Crispness", "Sweetness", "Score (out of 100)", "Not scored", "Notes"]);
  const calls = book.calls, before = JSON.stringify(book.sheets);
  await settle();
  assert.equal(JSON.stringify(book.sheets), before, "nothing to do, nothing written");
  assert.ok(book.calls - calls < 14);
});

test("hints, lists and checks on the cells", async () => {
  await cookie();
  assert.equal(rule("Setup", "C7").prompt.message, "Lowest to try");
  assert.equal(rule("Setup", "B7").prompt.message, "Such as g, %, min or °C");
  assert.equal(rule("Setup", "G7").rule.list.source, "Higher is better,Lower is better,Closer to target is better");
  assert.equal(rule("Formulations", "H3").prompt.message, "0 to 10, target 6");
  assert.deepEqual(rule("Formulations", "H3").rule.decimal, { formula1: 0, formula2: 10, operator: "Between" });
  assert.equal(rule("Formulations", "H3").errorAlert.message, "Enter a number from 0 to 10");
  type("K8", 15, "Setup"); type("H8", 12, "Setup");               // another scale on Setup changes the check on Formulations
  await settle();
  assert.equal(rule("Formulations", "H3").prompt.message, "0 to 15, target 12");
});

test("a Round goes under the last formulation, with its total, and the first score selected", async () => {
  const b = await cookie();
  const after = await writeRound(ROWS, b, { places: 1 });
  assert.deepEqual(book.grid("Formulations").slice(2).map(r => r.slice(0, 6)), [[1, 1, 50, 25, 25, 100], [1, 2, 45, 30, 25, 100]]);
  assert.deepEqual([book.active, book.selected, after.newest, after.next], ["Formulations", "G3", 1, 3]);
  assert.equal(book.look("Formulations", "C3", "numberFormat"), "0.0");
  for (const [a, x] of Object.entries({ G3: 5, H3: 6, G4: 7, H4: 6 })) type(a, x);
  const second = await writeRound([{ Flour: 41.25, Butter: 28.75, Sugar: 30 }], await readBook(), { places: 2 });
  assert.deepEqual(book.grid("Formulations")[4].slice(0, 6), [2, 3, 41.25, 28.75, 30, 100]);
  assert.equal(book.look("Formulations", "C5", "numberFormat"), "0.00");
  assert.deepEqual(second.rows.map(r => r.state), ["scored", "scored", "open"]);
});

test("a Round still lands in the right columns after sorting, moving and adding columns", async () => {
  await writeRound(ROWS, await cookie());
  const f = book.sheet("Formulations"), old = book.grid("Formulations");
  f.cells = {};
  const order = [0, 4, 1, 2, null, 3, 5, 6, 7, 8, 9];             // Sugar first, and a column of one's own between
  [old[0], old[1], old[3], old[2]].forEach((row, r) => order.forEach((k, c) => { const x = k === null ? ["", "Vendor", "A", "B"][r] : row[k]; if (x !== undefined && x !== "") f.cells[String.fromCharCode(65 + c) + (r + 1)] = x; }));
  Object.assign(f.cells, { H3: 6, I3: 6, H4: 5, I4: 5 });
  await writeRound([{ Flour: 60, Butter: 20, Sugar: 20 }], await readBook());
  assert.deepEqual(book.grid("Formulations")[4].slice(0, 7), [2, 20, 3, 60, "", 20, 100]);
});

test("a note in the way moves down; nobody's cells are overwritten", async () => {
  const b = await cookie();
  type("C3", "Remember to order flour");
  type("K4", "x");
  await writeRound(ROWS, b);
  assert.equal(v("C3"), 50);
  assert.equal(v("C5"), "Remember to order flour");
});

test("two people at once: the second Round is refused, nothing is overwritten", async () => {
  const seen = await cookie();
  await writeRound(ROWS, seen);
  const before = JSON.stringify(book.sheets);
  await assert.rejects(writeRound(ROWS, seen), /^Error: Round 1 was added by someone else, so nothing was changed\. Score that Round first\.$/);
  assert.equal(JSON.stringify(book.sheets), before);
});

test("properties: an average by weight, asked for only as an Excel formula", async () => {
  const b = await createSheets({ setup: { ...COOKIE, properties: ["Cost ($/kg)"], ingredients: [ing("Flour", 40, 60, { properties: { "Cost ($/kg)": 1 } }), ing("Butter", 20, 30, { properties: { "Cost ($/kg)": 9 } }), ing("Sugar", 10, 30, { properties: { "Cost ($/kg)": 1 } })] } });
  await writeRound(ROWS, b);
  assert.deepEqual([v("F2"), v("G2"), v("G3"), v("G4")], ["Total (g)", "Cost ($/kg)", 3, 3.4]);
  type("E8", "", "Setup");
  assert.equal(v("G3"), "", "blank, not a number that leaves one out");
  await addProperty("Protein (%)");
  assert.deepEqual([v("F6", "Setup"), book.selected, v("H6", "Setup")], ["Protein (%)", "F7", "Measurement"]);
  for (const a of ["F7", "F8", "F9"]) type(a, 10, "Setup");
  assert.deepEqual((await settle()).formsPlace.heads.slice(5, 9), ["Total (g)", "Cost ($/kg)", "Protein (%)", "Crispness"]);
  assert.equal(v("H3"), 10);
  await assert.rejects(addProperty("protein (%)"), /already a column on Setup/);
});

test("Replace unscored keeps every row with a score and every row of one's own, and numbering goes on", async () => {
  await writeRound([...ROWS, { Flour: 41, Butter: 29, Sugar: 30 }], await cookie());
  for (const [a, x] of Object.entries({ C6: 50, D6: 20, E6: 30, G4: 8 })) type(a, x);
  const b = await settle();
  assert.deepEqual([v("A6"), v("B6"), v("F6")], ["Own", 4, 100], "typed under the Round, numbered and added up");
  assert.deepEqual(replaceable(b).map(r => r.number), [1, 3]);
  const after = await writeRound([{ Flour: 55, Butter: 25, Sugar: 20 }, { Flour: 52, Butter: 28, Sugar: 20 }], b, { replace: true });
  assert.deepEqual(after.rows.map(r => [r.round, r.number]), [[1, 2], [0, 4], [1, 5], [1, 6]]);
  assert.deepEqual(after.record.retired, [ROWS[0], { Flour: 41, Butter: 29, Sugar: 30 }]);
  assert.equal(v("F4"), 100);
});

test("existing sheets called Setup and Formulations stay as they are", async () => {
  book.addSheet("Setup", { A1: "mine" });
  book.addSheet("formulations", { A1: "mine too" });
  const b = await cookie();
  assert.deepEqual(b.sheets, { setup: "Setup (Food Optimizer)", forms: "Formulations (Food Optimizer)" });
  assert.deepEqual([book.sheet("Setup").cells, book.sheet("formulations").cells], [{ A1: "mine" }, { A1: "mine too" }]);
  await writeRound(ROWS, b);
  assert.equal(v("C3", "Formulations (Food Optimizer)"), 50);
});

test("one project per workbook; renamed sheets are still found, deleted ones are named", async () => {
  await cookie();
  await assert.rejects(cookie(), /already has a project/);
  book.sheet("Setup").name = "Cookie set-up";
  assert.equal((await readBook()).sheets.setup, "Cookie set-up");
  await settle();
  book.sheet("Cookie set-up").id = "{another computer}";
  assert.equal((await readBook()).sheets.setup, "Cookie set-up");
  const kept = book.sheets.splice(1, 1);
  assert.equal((await readBook()).gone, "Formulations");
  book.sheets.splice(0, 1);
  assert.equal(await readBook(), null, "both gone: a new start is possible");
  await cookie();
  assert.ok(kept);
});

test("renaming an ingredient: the same one under a new name, or a new one", async () => {
  await writeRound(ROWS, await cookie());
  type("A7", "Oat flour", "Setup");
  assert.equal((await settle()).problems[0].kind, "renamed");
  assert.equal(v("C2"), "Flour", "nothing is guessed");
  await renamed("Flour", "Oat flour");
  assert.deepEqual([(await settle()).problems, v("C2"), v("C3")], [[], "Oat flour", 50]);
  type("A7", "Rye flour", "Setup");
  await notRenamed("Oat flour");
  const b = await settle();
  assert.deepEqual(b.formsPlace.heads.slice(0, 6), ["Round", "Formulation", "Rye flour", "Oat flour", "Butter", "Sugar"]);
  assert.deepEqual([v("D3"), v("C3"), b.own], [50, "", ["Oat flour", "Notes"]]);
});

test("a name corrected while setting up asks nothing and leaves no column behind", async () => {
  await cookie();
  type("A9", "Suger", "Setup");
  await settle();
  type("A9", "Cane sugar", "Setup");
  const b = await settle();
  assert.deepEqual([b.problems, b.formsPlace.heads], [[], ["Round", "Formulation", "Flour", "Butter", "Cane sugar", "Total (g)", "Crispness", "Sweetness", "Score (out of 100)", "Not scored", "Notes"]]);
  assert.deepEqual(book.grid("Formulations")[0].slice(0, 6), ["Fill in", "Filled in for you", "Add your own formulations below, and your own columns anywhere", "", "", ""]);
  type("A7", "", "Setup"); type("C7", "", "Setup"); type("D7", "", "Setup");
  assert.deepEqual((await settle()).formsPlace.heads.slice(0, 4), ["Round", "Formulation", "Butter", "Cane sugar"]);
  assert.deepEqual(book.grid("Formulations")[0].slice(0, 6), ["Fill in", "Filled in for you", "Add your own formulations below, and your own columns anywhere", "", "", ""]);
});

test("a measurement added later: older formulations are remembered as made without it", async () => {
  await writeRound(ROWS, await cookie());
  for (const [a, x] of Object.entries({ G3: 5, H3: 6, G4: 7, H4: 6 })) type(a, x);
  type("F9", "Smell", "Setup"); type("G9", "Higher is better", "Setup");
  const b = await settle();
  assert.deepEqual([b.record.since.Smell, b.rows.map(r => r.state)], [3, ["scored", "scored"]]);
});

test("pasted formulations get a number, Past, and a total", async () => {
  await cookie();
  for (const [a, x] of Object.entries({ C3: 50, D3: 25, E3: 25, G3: 5, H3: 6, C4: 44, D4: 28, E4: 28, G4: 5, H4: 6 })) type(a, x);
  const b = await settle();
  assert.deepEqual(book.grid("Formulations").slice(2).map(r => r.slice(0, 6)), [["Past", 1, 50, 25, 25, 100], ["Past", 2, 44, 28, 28, 100]]);
  assert.deepEqual([b.next, b.newest, b.rows.map(r => r.state)], [3, 0, ["scored", "scored"]]);
});

test("calculated amounts are written only where the cell is blank", async () => {
  await createSheets({ setup: { ...COOKIE, ingredients: [ing("Flour", 40, 60), ing("Butter", null, null, { calculation: "50% of Flour" })] } });
  for (const [a, x] of Object.entries({ C3: 50, C4: 40, D4: 22 })) type(a, x);
  await settle({ filled: [[1, "Butter", 25], [2, "Butter", 20]] });
  assert.deepEqual([v("D3"), v("D4")], [25, 22]);
});

test("limits: the table appears with the first one, rows can be taken out again", async () => {
  await cookie();
  await addToSetup("limits", { "Limit on": "Flour + Butter", "At most": 80 });
  await addToSetup("limits", { "Limit on": "All ingredients", "At least": 99 });
  let b = await readBook();
  assert.deepEqual(b.problems, []);
  assert.deepEqual(b.setup.limits.map(l => [l.text, l.low, l.high]), [["Flour + Butter", null, 80], ["All ingredients", 99, null]]);
  assert.deepEqual([v("F5", "Setup"), v("F6", "Setup"), v("F7", "Setup"), v("J6", "Setup"), v("J7", "Setup")], ["Limits", "Limit on", "Flour + Butter", "Measurement", "Crispness"], "beside the ingredients");
  type("F7", "", "Setup"); type("H7", "", "Setup");               // a limit is taken out by emptying its cells
  b = await readBook();
  assert.deepEqual([b.setup.limits.map(l => l.text), b.setup.ingredients.length, b.setup.measurements.length], [["All ingredients"], 3, 2]);
});

test("Go to cell goes there", async () => {
  await cookie();
  await goTo({ sheet: "Formulations", cell: "C3" });
  assert.deepEqual([book.active, book.selected], ["Formulations", "C3"]);
});

test("a protected workbook and a cell being typed in are explained", async () => {
  book.refuse = "AccessDenied";
  await assert.rejects(cookie(), /^Error: This workbook is protected. Unprotect it, then try again.$/);
  book.refuse = null;
  await cookie();
  book.editing = true;
  await assert.rejects(readBook(), /Finish typing in the cell/);
  setTimeout(() => { book.editing = false; }, 60);
  await goTo({ sheet: "Setup", cell: "A7" });                    // waits instead
});

test("a set-up that leaves the score scale blank gets 0 to 10", async () => {
  const b = await createSheets({ setup: burger });
  assert.deepEqual(b.problems, []);
  const column = b.formsPlace.column("Firmness");
  assert.equal(book.check("Formulations", `${String.fromCharCode(65 + column)}3`).prompt.message, "0 to 10, target 6");
});

test("when Excel refuses halfway, no half-made sheets are left behind", async () => {
  book.addSheet("My data", { A1: 1 });
  book.refuseChecks = "Formulations";
  await assert.rejects(cookie(), /Parameter out of range/);
  assert.deepEqual(book.sheets.map(s => s.name), ["My data"]);
  book.refuseChecks = null;
  assert.deepEqual((await cookie()).problems, []);
  assert.deepEqual(book.sheets.map(s => s.name), ["My data", "Setup", "Formulations", "_FoodOptimizer"]);
});

const AB = [{ Flour: 50, Butter: 25, Sugar: 25 }, { Flour: 45, Butter: 30, Sugar: 25 }];
const scored = async () => { let b = await writeRound(AB, await cookie()); for (const [a, x] of Object.entries({ G3: 5, H3: 6, G4: 7, H4: 5 })) type(a, x); return settle(); };

test("a pre-mix part goes under the other parts, never over one", async () => {
  const mix = (name, low, high) => ing(name, low, high);
  await cookie({ ingredients: [mix("Mix A", 40, 60), mix("Mix B", 20, 30), ing("Sugar", 10, 30)], parts: [{ of: "Mix A", name: "Wheat", percent: 70 }, { of: "Mix A", name: "Oat", percent: 30 }] });
  const parts = () => book.grid("Setup").slice(6).map(r => r.slice(-3)).filter(r => r[0]);
  await addToSetup("parts", { "Pre-mix": "Mix B" });
  assert.deepEqual(parts(), [["Mix A", "Wheat", 70], ["Mix A", "Oat", 30], ["Mix B", "", ""]]);
});

test("a name cleared first and typed again later is still asked about", async () => {
  await scored();
  for (const [cell, name, was] of [["F7", "Crunch", "Crispness"], ["A7", "Wheat flour", "Flour"]]) {
    type(cell, "", "Setup"); await settle();
    type(cell, name, "Setup");
    const b = await settle();
    assert.deepEqual([b.problems[0].kind, b.problems[0].maybe], ["renamed", [was]]);
    assert.ok(!b.formsPlace.heads.includes(name));
    await renamed(was, name);
    assert.deepEqual((await settle()).problems, []);
  }
});

test("renamed while something else on Setup is wrong: no column is added before the question", async () => {
  await scored();
  type("A7", "Wheat flour", "Setup"); type("D8", "", "Setup");
  assert.ok(!(await settle()).formsPlace.heads.includes("Wheat flour"));
  type("D8", 30, "Setup");
  assert.equal((await settle()).problems[0].kind, "renamed");
});

test("a property typed beside Calculation does not swallow the measurements table", async () => {
  await cookie();
  for (const [a, x] of Object.entries({ E6: "Cost ($/kg)", E7: 1.2, E8: 5, E9: .9 })) type(a, x, "Setup");
  const b = await settle();
  assert.deepEqual([b.problems, b.setup.properties], [[], ["Cost ($/kg)"]]);
  assert.deepEqual(b.formsPlace.heads, ["Round", "Formulation", "Flour", "Butter", "Sugar", "Total (g)", "Cost ($/kg)", "Crispness", "Sweetness", "Score (out of 100)", "Not scored", "Notes"]);
});

test("a heading renamed on Formulations only is asked about; no is remembered", async () => {
  await scored();
  type("C2", "Wheat flour");
  let b = await settle();
  assert.deepEqual([b.problems[0].kind, b.problems[0].name, b.problems[0].maybe], ["heading", "Flour", ["Wheat flour"]]);
  assert.equal(b.formsPlace.heads.filter(h => h === "Flour").length, 0);
  await renamed("Wheat flour", "Flour");
  b = await settle();
  assert.deepEqual([b.problems, v("C2"), b.rows[0].amounts.Flour], [[], "Flour", 50]);
  type("C2", "Wheat flour");
  await settle();
  await notRenamed("Wheat flour");
  b = await settle();
  assert.equal(b.problems[0].kind, "none-before");
  assert.ok(b.own.includes("Wheat flour"));
});

test("Replace unscored leaves rows people typed or wrote a note in, and cells beside the table", async () => {
  await writeRound([...AB, { Flour: 48, Butter: 27, Sugar: 25 }], await cookie());
  for (const [a, x] of Object.entries({ A6: 1, C6: 41, D6: 29, E6: 30, K6: "family recipe", K4: "too dry", N3: "beside" })) type(a, x);
  let b = await settle();
  assert.deepEqual(replaceable(b).map(r => r.number), [1, 3]);
  b = await writeRound([{ Flour: 51, Butter: 24, Sugar: 25 }], b, { replace: true });
  assert.deepEqual(b.rows.map(r => r.number), [2, 4, 5]);
  assert.ok(book.grid("Formulations").flat().includes("beside"));
});

test("a calculation copied with its = sign arrives as text", async () => {
  const b = await cookie({ ingredients: [ing("Flour", 40, 60), ing("Butter", null, null, { calculation: "= 0.5 * Flour" }), ing("Sugar", 10, 30)] });
  assert.equal(b.setup.ingredients[1].calculation, "0.5 * Flour");
});

test("the score of each formulation is on the sheet, to sort, filter and chart; the same again writes nothing", async () => {
  const b = await scored();
  assert.equal(v("I2"), "Score (out of 100)");
  await writeScores([[1, 61.26], [2, 70]]);
  assert.deepEqual([v("I3"), v("I4"), (await readBook()).problems], [61.3, 70, []]);
  const calls = JSON.stringify(book.sheets);
  await writeScores([[1, 61.26], [2, 70]]);
  assert.equal(JSON.stringify(book.sheets), calls);
  await writeScores([[2, 70]]);
  assert.equal(v("I3"), "", "no longer scored");
  assert.ok(!b.own.includes("Score (out of 100)"));
});

test("a set-up with limits has them beside the ingredients", async () => {
  await cookie({ limits: [{ text: "Flour + Butter", low: null, high: 80 }] });
  assert.deepEqual([v("F6", "Setup"), v("F7", "Setup"), v("H7", "Setup"), v("J6", "Setup"), (await readBook()).problems], ["Limit on", "Flour + Butter", 80, "Measurement", []]);
});

test("a suggestion that was weighed out differently is remembered as it was given", async () => {
  await writeRound(ROWS, await cookie());
  assert.deepEqual((await readBook()).record.given, [[1, ROWS[0]], [2, ROWS[1]]]);
  type("A2", "Round");
  await renamed("Flour", "Oat flour");
  assert.equal((await readBook()).record.given[0][1]["Oat flour"], 50);
});

test("a price still to fill in is yellow", async () => {
  await cookie();
  await addProperty("Cost ($/kg)");
  const rule_ = book.sheet("Setup").rules.find(r => r.address.startsWith("E7:"));
  assert.deepEqual([rule_["rule.formula"], rule_["format.fill.color"]], ['=AND($A7<>"",E7="",OR($B7="",RIGHT($A$3,LEN($B7)+2)="("&$B7&")"))', "#FFF6D6"]);
  assert.equal(rule("Setup", "E7").prompt.message, "Cost ($/kg) of this ingredient");
});

test("Setup explains yellow only while something on it is yellow", async () => {
  await cookie();
  const key = async () => { await settle(); return v("A2", "Setup"); };
  assert.equal(v("A2", "Setup"), "");
  type("A10", "Salt", "Setup");
  assert.equal(await key(), "Yellow = fill in");
  type("C10", 0, "Setup"); type("D10", 2, "Setup");
  assert.equal(await key(), "");
  type("F9", "Color", "Setup");
  assert.equal(await key(), "Yellow = fill in", "no Scoring yet");
  type("G9", "Closer to target is better", "Setup");
  assert.equal(await key(), "Yellow = fill in", "no Target value yet");
  type("H9", 5, "Setup");
  assert.equal(await key(), "");
  await addProperty("Cost ($/kg)");
  for (const a of ["E7", "E8", "E9"]) type(a, 2, "Setup");
  assert.equal(await key(), "Yellow = fill in", "one price to go");
  type("E10", 2, "Setup");
  assert.equal(await key(), "");
});

test("the key of Setup leaves a cell somebody has used alone", async () => {
  await cookie();
  type("A2", "Trial 12, winter milk", "Setup"); type("A10", "Salt", "Setup");
  await settle();
  assert.equal(v("A2", "Setup"), "Trial 12, winter milk");
});

test("a project made before the hint got longer keeps one hint, the new one", async () => {
  await cookie();
  book.sheet("Formulations").cells.C1 = "Add your own formulations in the next empty row";
  type("A10", "Salt", "Setup"); type("C10", 0, "Setup"); type("D10", 2, "Setup");
  await settle();
  assert.deepEqual(book.grid("Formulations")[0].filter(x => x !== ""), ["Fill in", "Filled in for you", "Add your own formulations below, and your own columns anywhere"]);
});

test("a note that starts like a formula stays text", async () => {
  await createSheets({ setup: { size: null, ingredients: [{ name: "Flour", type: "Ingredient", low: 1, high: 2, calculation: "", properties: {} }], properties: [], limits: [], parts: [], measurements: [{ name: "Taste", goal: "Higher is better" }] },
    rows: ["+ crisp", "= dry", "-", "12", "fine"].map((note, i) => ({ number: i + 1, round: 0, note, amounts: { Flour: 1 }, scores: { Taste: 3 } })) });
  const notes = book.grid("Formulations")[1].indexOf("Notes");
  assert.deepEqual([3, 4, 5, 6, 7].map(r => book.sheet("Formulations").cells[String.fromCharCode(65 + notes) + r]), ["'+ crisp", "'= dry", "'-", "12", "fine"]);
});

test("removing the example takes away what the plugin made, and nothing else", async () => {
  const example = { setup: { size: null, ingredients: [], measurements: [] }, more: { example: true } }, names = () => book.sheets.map(s => s.name);
  book.addSheet("My trials", { A1: "mine" });
  await createSheets(example);
  await removeExample();
  assert.deepEqual([names(), book.sheet("My trials").cells, book.active, await readBook()], [["My trials"], { A1: "mine" }, "My trials", null]);
  book.sheets.length = 0;
  await createSheets(example);
  const hidden = book.sheet("_FoodOptimizer"), record = JSON.parse(hidden.cells.A1);
  book.addSheet("Review", { A1: "my own review" });                    // ours was deleted, and somebody made their own
  hidden.cells.A1 = JSON.stringify({ ...record, review: { id: "{gone}", name: "Review" }, print: { id: "{gone too}", name: "Round 7 to make" } });
  book.addSheet("Round 7 to make", { A1: "Round 7 to make" });
  await removeExample();
  assert.deepEqual(names(), ["Review"]);
  book.sheets.length = 0;
  await createSheets(example);
  await removeExample();
  assert.deepEqual(names(), ["Sheet1"], "Excel needs one sheet");
  book.sheets.length = 0;
  await createSheets({ setup: example.setup });
  await assert.rejects(removeExample(), /not the example/);
  assert.equal(names().length, 3, "a project of one's own is never removed");
});

test("the batch size is optional until an ingredient needs it, and says for which", async () => {
  await cookie({ size: null });
  const yellow = () => book.sheet("Setup").rules.filter(r => /^B3(:B3)?$/.test(r.address)).length;
  assert.deepEqual([(await settle()).problems, v("C3", "Setup")], [[], "Optional"]);
  await setCalculation("Sugar", "Fill to total");
  const b = await settle();
  assert.deepEqual([b.problems[0].message, b.problems[0].cell], ["Enter a Default batch size for Sugar to fill up to.", "B3"]);
  assert.deepEqual([v("C3", "Setup"), v("A2", "Setup"), yellow()], ["Needed for Sugar", "Yellow = fill in", 1]);
  type("B3", 100, "Setup");
  assert.deepEqual([(await settle()).problems, v("C3", "Setup"), v("A2", "Setup")], [[], "Needed for Sugar", ""]);
  type("E9", "10% of batch size", "Setup"); type("B3", "", "Setup");
  assert.equal((await settle()).problems[0].message, "Enter a Default batch size. Sugar is worked out from it.");
  type("E9", "", "Setup"); type("C9", 10, "Setup"); type("D9", 30, "Setup");
  assert.deepEqual([(await settle()).problems, v("C3", "Setup"), yellow()], [[], "Optional", 1]);
  type("C3", "my note", "Setup"); type("E9", "rest", "Setup");
  await settle();
  assert.equal(v("C3", "Setup"), "my note");
});

test("a project made before that gets the yellow cell once", async () => {
  await cookie({ size: null });
  const setup = book.sheet("Setup"), hidden = book.sheet("_FoodOptimizer"), record = JSON.parse(hidden.cells.A1);
  setup.rules = setup.rules.filter(r => r.address !== "B3"); delete record.sizeRule; hidden.cells.A1 = JSON.stringify(record);
  await setCalculation("Sugar", "Fill to total");
  await settle(); await settle();
  assert.equal(book.sheet("Setup").rules.filter(r => /^B3(:B3)?$/.test(r.address)).length, 1);
});

test("a scored cost needs its own scale: its cells are yellow while blank", async () => {
  await cookie();
  await addProperty("Cost ($/kg)");
  const c = Object.fromEntries(book.grid("Setup")[5].map((h, i) => [h, String.fromCharCode(65 + i)]));
  for (const [i, x] of [1, 9, .8].entries()) type(`${c["Cost ($/kg)"]}${7 + i}`, x, "Setup");
  type(`${c.Measurement}9`, "Cost ($/kg)", "Setup"); type(`${c.Scoring}9`, "Lower is better", "Setup");
  await settle();
  assert.equal(v("A2", "Setup"), "Yellow = fill in");
  type(`${c["Scale minimum"]}9`, 0, "Setup"); type(`${c["Scale maximum"]}9`, 9, "Setup");
  await settle();
  assert.equal(v("A2", "Setup"), "");
  book.sheets.length = 0;
  await cookie();
  const rules = book.sheet("Setup").rules.filter(r => /COUNTIF/.test(r["rule.formula"]));
  assert.deepEqual(rules.map(r => [r.address.split(":")[0], r["rule.formula"]]), [["J7", '=AND($F7<>"",$J7="",COUNTIF($6:$6,$F7)>0)'], ["K7", '=AND($F7<>"",$K7="",COUNTIF($6:$6,$F7)>0)']]);
});

async function priced() {
  await writeRound(ROWS, await cookie());
  await addProperty("Cost ($/kg)");
  for (const a of ["E7", "E8", "E9"]) type(a, 2, "Setup");
  assert.equal((await settle()).formsPlace.heads[6], "Cost ($/kg)");
}
const heads = async () => (await settle()).formsPlace.heads.slice(5, 9);

test("a renamed cost column is renamed on Formulations too, not doubled", async () => {
  await priced();
  type("E6", "Price ($/kg)", "Setup");
  assert.deepEqual(await heads(), ["Total (g)", "Price ($/kg)", "Crispness", "Sweetness"]);
  assert.equal(v("G3"), 2);
  type("E6", "", "Setup");
  assert.deepEqual(await heads(), ["Total (g)", "Crispness", "Sweetness", "Score (out of 100)"], "a cleared heading takes the column away");
});

test("a cost column somebody typed numbers into stays when its heading goes", async () => {
  await priced();
  type("G3", 7.5);
  type("E6", "", "Setup");
  assert.deepEqual(await heads(), ["Total (g)", "Cost ($/kg)", "Crispness", "Sweetness"]);
  assert.equal(v("G3"), 7.5);
});

test("a scored cost whose column is gone is not taken for something to score by hand", async () => {
  await priced();
  for (const [a, x] of Object.entries({ G9: "Cost ($/kg)", H9: "Lower is better", K9: 1, L9: 5 })) type(a, x, "Setup");
  assert.deepEqual((await settle()).problems, []);
  type("E6", "", "Setup"); for (const a of ["E7", "E8", "E9"]) type(a, "", "Setup");
  for (const again of [1, 2]) {
    const b = await settle();
    assert.equal(b.problems[0]?.message, "Cost ($/kg) is scored, but its column is no longer on Setup. Add it back, or clear this row.", `time ${again}`);
    assert.equal(b.problems[0].cell, "G9");
  }
});

const shades = k => book.sheet("Setup").rules.filter(r => r.address.startsWith(`${k}7:`) && r["format.fill.color"] === "#FFF6D6").map(r => r["rule.formula"]);

test("the first calculation makes its column; only Fill to total keeps Lowest and Highest", async () => {
  await cookie();
  await addProperty("Cost ($/kg)");
  assert.deepEqual(shades("C"), ['=AND($A7<>"",$C7="")']);
  await setCalculation("Sugar", "Fill to total");
  assert.deepEqual(book.grid("Setup")[5].slice(0, 8), ["Name", "Unit", "Lowest", "Highest", "Calculation", "Cost ($/kg)", "", "Measurement"]);
  assert.deepEqual([book.grid("Setup")[8].slice(0, 5), book.selected], [["Sugar", "g", 10, 30, "Fill to total"], "E9"]);
  assert.deepEqual([shades("C"), shades("D")], [['=AND($A7<>"",$C7="",$E7="")'], ['=AND($A7<>"",$D7="",$E7="")']]);
  assert.equal(book.look("Setup", "E7", "numberFormat"), "@");
  await setCalculation("Butter", "50% of Flour");
  assert.deepEqual([book.grid("Setup")[7].slice(0, 5), book.grid("Setup")[5].filter(h => h === "Calculation").length], [["Butter", "g", "", "", "50% of Flour"], 1]);
  assert.deepEqual((await settle()).problems, []);
});

test("the scale of a scored cost is written beside it", async () => {
  await cookie();
  await addProperty("Cost ($/kg)");
  for (const [a, x] of [["E7", 1], ["E8", 9], ["E9", 1]]) type(a, x, "Setup");
  await addToSetup("measurements", { Measurement: "Cost ($/kg)", Scoring: "Lower is better" });
  assert.equal((await settle()).problems[0].kind, "scale");
  await writeScale("Cost ($/kg)", 1.2, 5.6);
  const b = await settle();
  assert.deepEqual([b.problems, b.setup.measurements.at(-1).min, b.setup.measurements.at(-1).max], [[], 1.2, 5.6]);
});

test("a project made with the column Type goes on working, and can be added to", async () => {
  await cookie();
  const s = book.sheet("Setup");
  for (const a of Object.keys(s.cells)) if (Number(a.slice(1)) > 4) delete s.cells[a];
  [["Name", "Type", "Lowest", "Highest", "Calculation", "", "Measurement", "Goal", "Target", "Share of score", "Scale minimum", "Scale maximum"],
    ["Flour", "Pre-mix", 40, 60, "", "", "Crispness", "Higher is better"], ["Butter", "Ingredient", 20, 30, "", "", "Sweetness", "Target", 6], ["Sugar", "", 10, 30], ["Oven time", "Process setting", 5, 9], ["Rest time", "Ingredient", 1, 2]]
    .forEach((row, r) => row.forEach((x, k) => { if (x !== "") type(String.fromCharCode(65 + k) + (6 + r), x, "Setup"); }));
  let b = await settle();
  assert.deepEqual([b.problems, b.setup.ingredients.map(i => i.type)], [[], ["Ingredient", "Ingredient", "Ingredient", "Process setting", "Ingredient"]]);
  await addProperty("Cost ($/kg)");
  await setCalculation("Sugar", "50% of Flour");
  await addToSetup("parts", { "Pre-mix": "Flour", Part: "Wheat" });
  b = await settle();
  assert.deepEqual([b.problems, b.setup.ingredients.filter(i => i.type === "Process setting").map(i => [i.name, i.low]), b.setup.parts.length], [[], [["Oven time", 5]], 1]);
  assert.deepEqual(book.grid("Setup")[5].slice(0, 6), ["Name", "Type", "Lowest", "Highest", "Calculation", "Cost ($/kg)"]);
});

const unit = (...of) => of.forEach((x, i) => type("B" + (7 + i), x, "Setup"));
test("the unit most rows have is what the amounts are in: headings follow, and no number changes", async () => {
  await writeRound(ROWS, await cookie({ size: null }));
  assert.deepEqual([v("A5", "Setup"), v("B7", "Setup"), v("F2")], ["Ingredients and process settings", "g", "Total (g)"]);
  unit("%", "%", "%");
  let b = await settle();
  assert.deepEqual([v("A3", "Setup"), v("B3", "Setup"), v("F2"), v("F3"), v("C3")], ["Default batch size (%)", 100, "Total (%)", 100, 50]);
  assert.deepEqual([b.problems, b.setup.unit, b.setup.size, b.formsPlace.heads.filter(h => /^Total/.test(h)).length], [[], "%", 100, 1]);
  const before = JSON.stringify(book.sheets);
  await settle();
  assert.equal(JSON.stringify(book.sheets), before, "once");
  type("B3", "", "Setup");
  assert.equal((await settle()).setup.size, null, "100 can be taken out again");
  unit("parts", "parts", "parts");
  b = await settle();
  assert.deepEqual([v("A3", "Setup"), v("B3", "Setup"), v("F2")], ["Default batch size (parts)", "", "Total (parts)"], "any unit will do; only % adds up to 100 by itself");
  await writeRound(ROWS, b);
  assert.deepEqual([v("F6"), (await settle()).problems], [100, []]);
});

test("a new row gets the unit of the others; a time or temperature is left to fill in", async () => {
  await cookie();
  unit("%", "%", "%");
  await settle();
  for (const [r, name] of [[10, "Salt"], [11, "Oven time"], [12, "Rest (min)"], [13, "Spice (mild)"]]) for (const [c, x] of [["A", name], ["C", 1], ["D", 2]]) type(c + r, x, "Setup");
  let b = await settle();
  assert.deepEqual(["B10", "B11", "B12", "B13"].map(a => v(a, "Setup")), ["%", "", "min", "%"]);
  assert.deepEqual([b.problems[0].message, b.problems[0].cell, v("A2", "Setup")], ["Oven time: enter a Unit, such as min", "B11", "Yellow = fill in"]);
  type("B11", "min", "Setup");
  b = await settle();
  assert.deepEqual([b.problems, b.setup.ingredients.map(i => i.type === "Process setting")], [[], [false, false, false, false, true, true, false]]);
});

test("a unit that changes takes a column in or out of the total", async () => {
  await cookie();
  for (const [a, x] of [["A10", "Milk"], ["C10", 5], ["D10", 9]]) type(a, x, "Setup");
  let b = await writeRound(ROWS.map(r => ({ ...r, Milk: 7 })), await settle());
  const total = () => v(String.fromCharCode(65 + b.formsPlace.heads.indexOf("Total (g)")) + "3");
  assert.equal(total(), 107);
  type("B10", "mL", "Setup");
  b = await settle();
  assert.deepEqual([total(), v("F3")], [100, 7]);
  assert.match(rule("Formulations", "F3").prompt.message, /in mL/);
  type("B10", "g", "Setup");
  b = await settle();
  assert.equal(total(), 107);
});

test("limits and new columns go beside the one table", async () => {
  await cookie();
  await addToSetup("limits", { "Limit on": "Flour + Butter", "At most": 80 });
  await addProperty("Cost ($/kg)");
  await setCalculation("Sugar", "Fill to total");
  const b = await settle();
  assert.deepEqual(book.grid("Setup")[5].slice(0, 10), ["Name", "Unit", "Lowest", "Highest", "Calculation", "Cost ($/kg)", "", "Limit on", "At least", "At most"]);
  assert.deepEqual([b.problems, b.setup.limits.map(l => l.high)], [[], [80]]);
});

test("a set-up that is copied keeps its units, and asks for one that is not known", async () => {
  const setting = (name, more) => ing(name, 5, 9, { type: "Process setting", ...more });
  let b = await cookie({ unit: "%", ingredients: [...COOKIE.ingredients, ing("Milk", 1, 5, { unit: "mL" }), setting("Bake time (min)"), setting("Kneading")] });
  assert.deepEqual([7, 8, 9, 10, 11, 12].map(r => v("B" + r, "Setup")), ["%", "%", "%", "mL", "min", ""]);
  b = await settle();
  assert.deepEqual([b.problems[0].message, v("B12", "Setup")], ["Kneading: enter a Unit, such as min", ""]);
});

test("a project made with one unit for everything goes on as it was", async () => {
  await cookie();
  const s = book.sheet("Setup");
  for (const a of Object.keys(s.cells)) if (Number(a.slice(1)) > 3) delete s.cells[a];
  [["Unit", "%"], ["Ingredients (%)"], ["Name", "Lowest", "Highest", "", "Setting", "Lowest", "Highest", "", "Measurement", "Goal", "Target"],
    ["Flour", 40, 60, "", "Oven time", 5, 9, "", "Crispness", "Higher is better"], ["Butter", 20, 30, "", "", "", "", "", "Sweetness", "Target", 6], ["Sugar", 10, 30]]
    .forEach((row, r) => row.forEach((x, k) => { if (x !== "") type(String.fromCharCode(65 + k) + (4 + r), x, "Setup"); }));
  const b = await settle();
  assert.deepEqual([b.problems, b.setup.unit, b.setup.ingredients.at(-1).type, v("A3", "Setup"), v("B7", "Setup")], [[], "%", "Process setting", "Default batch size (%)", 40]);
});

test("cells that are not used are gray: a Target value without that scoring, and amounts beside a calculation", async () => {
  await cookie();
  const gray = k => book.sheet("Setup").rules.filter(r => r.address.startsWith(`${k}7:`) && r["format.fill.color"] === "#EEF0EE").map(r => r["rule.formula"]);
  assert.deepEqual(gray("H"), ['=AND($G7<>"",ISERROR(SEARCH("target",$G7)))']);
  assert.deepEqual(gray("C"), []);
  await setCalculation("Sugar", "50% of Flour");
  const formula = '=AND($E7<>"",TRIM(SUBSTITUTE($E7,"=",""))<>"Fill to total",TRIM(SUBSTITUTE($E7,"=",""))<>"rest")';
  assert.deepEqual([gray("C"), gray("D")], [[formula], [formula]]);
  const off = book.sheet("Setup").rules.filter(r => r["format.fill.color"] === "#EEF0EE");
  assert.ok(off.length === 3 && off.every(r => r["format.font.strikethrough"] === true && r["format.font.color"] === "#8A8A8A"), "a number in one is crossed out");
  assert.equal(rule("Setup", "I7").prompt.message, "The score you want. Only used with Closer to target is better");
});

test("Setup says how a measurement is scored in words, and reads it back as a target", async () => {
  await cookie();
  const grid = book.grid("Setup");
  assert.deepEqual(grid[6].slice(5, 8), ["Crispness", "Higher is better", ""]);
  assert.deepEqual(grid[7].slice(5, 8), ["Sweetness", "Closer to target is better", 6]);
  assert.deepEqual((await readBook()).setup.measurements.map(m => [m.name, m.goal, m.target]), [["Crispness", "Higher is better", null], ["Sweetness", "Target", 6]]);
});

// ---- found in the last review

const afterRound1 = async () => { await cookie(); await writeRound(ROWS, await settle()); for (const [a, x] of Object.entries({ G3: 5, H3: 6, G4: 7, H4: 6 })) type(a, x); return settle(); };

test("Setup that changes while a Round is generated: nothing is added, and the new name is still asked about", async () => {
  const seen = await afterRound1();
  type("A7", "Bread flour", "Setup");
  await assert.rejects(writeRound(ROWS, seen), /Setup changed while this was generating, so nothing was added\. Generate again\./);
  assert.equal(book.grid("Formulations").length, 4);
  assert.equal((await settle()).problems[0].message, "Is Bread flour the new name of Flour?");
  type("A7", "Flour", "Setup"); type("D7", 55, "Setup");
  await assert.rejects(writeRound(ROWS, seen), /Setup changed/);
  type("D7", 60, "Setup");
  assert.equal((await writeRound(ROWS, seen)).newest, 2);
});

test("a formulation of one's own, typed while a Round is generated, does not throw the Round away", async () => {
  const seen = await afterRound1();
  for (const [a, x] of Object.entries({ C5: 47, D5: 28, E5: 25 })) type(a, x);
  const b = await writeRound(ROWS, seen);
  assert.equal(b.newest, 2);
  const after = await settle(), numbers = after.rows.map(r => r.number);
  assert.equal(new Set(numbers).size, 5, "every row has a number of its own");
  assert.deepEqual(after.rows[2].amounts, { Flour: 47, Butter: 28, Sugar: 25 });
});

test("filling in goes by formulation number, and only into blank cells", async () => {
  await cookie(); await writeRound(ROWS, await settle());
  type("E3", ""); 
  const cells = book.sheet("Formulations").cells;
  for (const c of "ABCDEF") [cells[`${c}3`], cells[`${c}4`]] = [cells[`${c}4`], cells[`${c}3`]];          // sorted, unnoticed
  await fillIn([{ number: 1, name: "Sugar", value: 0 }, { number: 2, name: "Sugar", value: 0 }]);
  assert.deepEqual([v("B3"), v("E3"), v("B4"), v("E4")], [2, 25, 1, 0]);
});

test("a label somebody typed under Round stays, and a line of averages is no formulation", async () => {
  await afterRound1();
  for (const [a, x] of Object.entries({ A5: "Bench trial", C5: 47, D5: 28, E5: 25, A7: "Average", C7: 47.5, D7: 27.5, E7: 25, G7: 6, B8: "Total:", C8: 95 })) type(a, x);
  const b = await settle();
  assert.deepEqual([v("A5"), v("B5"), v("A7"), v("B7"), v("B8")], ["Bench trial", 3, "Average", "", "Total:"]);
  assert.deepEqual([b.rows.map(r => r.number), b.problems.filter(p => /number/.test(p.message))], [[1, 2, 3], []]);
  type("A9", "Max’s trial"); type("C9", 50);
  assert.equal((await settle()).rows.length, 4, "a name that begins like one is a formulation");
});

test("a row goes under its own headings, whatever columns are between them", async () => {
  await cookie({ limits: [{ text: "Flour", low: null, high: 55 }] });
  const at = book.grid("Setup")[5].indexOf("At least"), up = s => s.replace(/^[A-Z]+/, c => letterOf(numberOf(c) + 1)), old = book.sheet("Setup").cells;
  const numberOf = c => [...c].reduce((t, x) => t * 26 + x.charCodeAt(0) - 64, 0) - 1, letterOf = n => String.fromCharCode(65 + n);
  book.sheet("Setup").cells = Object.fromEntries(Object.entries(old).map(([k, x]) => [numberOf(k.replace(/\d+/, "")) >= at ? up(k) : k, x]));
  type(`${letterOf(at)}6`, "Reason", "Setup"); type(`${letterOf(at)}7`, "too dry", "Setup");
  await addToSetup("limits", { "Limit on": "Flour + Butter", "At least": null, "At most": 80 });
  assert.deepEqual((await readBook()).setup.limits.map(l => [l.text, l.low, l.high]), [["Flour", null, 55], ["Flour + Butter", null, 80]]);
  type(`${letterOf(at + 2)}6`, "Most", "Setup");
  await assert.rejects(addToSetup("limits", { "Limit on": "Sugar", "At least": null, "At most": 20 }), /The heading At most is missing on Setup\. Type it back, then try again\./);
});

test("nothing from a file or a form becomes a formula", async () => {
  const bad = '=WEBSERVICE("http://x")';
  await cookie({ ingredients: [ing(bad, 1, 2, { unit: "g", properties: { "+Cost": 1 } }), ...COOKIE.ingredients], properties: ["+Cost"], limits: [{ text: "@Flour", low: null, high: 5 }], parts: [{ of: "Flour", name: "-Salt", percent: 5 }], measurements: [mea("=Taste")] });
  await addToSetup("parts", { "Pre-mix": "Flour", Part: "+ Salt", "Composition (%)": 5 });
  await addToSetup("limits", { "Limit on": "=1+1", "At least": 1 });
  const raw = ["Setup", "Formulations"].flatMap(s => Object.values(book.sheet(s).cells)).filter(x => typeof x === "string" && /^[=+@-]/.test(x));
  assert.deepEqual(raw.filter(x => !/^=IF(ERROR)?\(/.test(x)), []);
});

test("a trial code such as 1-1 stays a code", async () => {
  await createSheets({ setup: COOKIE, rows: [{ number: 1, round: 0, note: "1-1", amounts: ROWS[0], scores: { Crispness: 5, Sweetness: 6 } }] });
  assert.ok(Object.values(book.sheet("Formulations").cells).includes("'1-1"), "or Excel makes it a date");
});

test("a space after a name on Setup does not leave its cost blank", async () => {
  await cookie({ properties: ["Cost"], ingredients: COOKIE.ingredients.map(i => ({ ...i, properties: { Cost: 2 } })) });
  type("A7", "Flour\u00a0", "Setup");
  await settle();
  assert.equal(v("A7", "Setup"), "Flour");
});

test("a change by somebody else waits longer, so that two panels do not both add a column", async () => {
  let n = 0;
  await watch(() => { n += 1; });
  await Promise.all(book.events.onChanged.map(f => f({ source: "Remote" })));
  await new Promise(r => setTimeout(r, 600));
  assert.equal(n, 0);
  await new Promise(r => setTimeout(r, 2400));
  assert.equal(n, 1);
  await book.tell("onChanged");
  await new Promise(r => setTimeout(r, 400));
  assert.equal(n, 2);
});

test("a sheet of the user's own called Review, or a renamed print sheet, is left alone", async () => {
  let b = await afterRound1();
  await makeReview(b, [[1, 50], [2, 60]]);
  book.sheets.splice(book.sheets.findIndex(s => s.name === "Review"), 1);
  book.addSheet("Review", { A1: "My notes", B60: "important" });
  await makeReview(await readBook(), [[1, 50], [2, 60]]);
  assert.deepEqual(book.sheet("Review").cells, { A1: "My notes", B60: "important" });
  await makeReview(await readBook(), [[1, 50], [2, 60]]);
  assert.equal(book.sheets.filter(s => /^Review/.test(s.name)).length, 2, "ours is found again");
  await makePrint(await readBook(), null);
  book.sheets.at(-1).name = "Round 1 as made";
  await makePrint(await readBook(), null);
  await makePrint(await readBook(), null);
  assert.deepEqual(book.sheets.filter(s => /^Round/.test(s.name)).map(s => s.name), ["Round 1 as made", "Round 1 to make"]);
});

test("small amounts are printed with enough decimals", async () => {
  await cookie({ ingredients: [ing("Flour", 40, 60), ing("Water", 20, 60), ing("Salt", 0.2, 2)], parts: [{ of: "Salt", name: "KCl", percent: 10 }] });
  await writeRound([{ Flour: 50, Water: 49.7, Salt: 0.3 }], await settle());
  const looks = async size => { await makePrint(await readBook(), size); const { name } = book.sheets.at(-1); return Object.fromEntries(book.grid(name).slice(4, 9).map((r, i) => [r[0].trim(), book.look(name, `B${5 + i}`, "numberFormat")])); };
  assert.deepEqual(await looks(null), { Flour: "0.0", Water: "0.0", Salt: "0.0", KCl: "0.00", Total: "0.0" });
  assert.deepEqual(await looks(10), { Flour: "0.0", Water: "0.00", Salt: "0.00", KCl: "0.000", Total: "0.0" });
});
