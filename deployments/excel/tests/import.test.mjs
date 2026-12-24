import assert from "node:assert/strict";
import { test } from "node:test";
import "./fake-excel.js";
import { change, content, findTable, guessColumns, leftOut, look, paint, parseRange, table, unpaint } from "../src/import.js";

const { book } = globalThis;
const COOKIES = [["Cookie trials, autumn"], [], ["Trial", "Flour", "Butter", "Sugar", "Egg", "Bake time (min)", "Crispness", "Sweetness", "Date"],
  ["C-01", 48, 26, 14, 12, 11, 4, 5, "Sep 3"], ["C-02", 44, 28, 18, 10, 12, 6, 7, "Sep 3"], ["C-03", 50, 22, 18, 10, 13, 7, 7, "Sep 10"], ["C-04", 46, 30, 12, 12, 10, 3, 4, "Sep 10"],
  ["C-05", 42, 30, 18, 10, 14, 8, 8, "Sep 17"], ["C-06", 46, 28, 16, 10, 16, "burnt", 6, "Sep 17"], ["Average", 46, 27.3, 16, 10.7, 12.7, 5.6, 6.2, ""]];
const full = g => { const w = Math.max(...g.map(r => r.length)); return g.map(r => Array.from({ length: w }, (_, i) => r[i] ?? "")); };
const sheet = (name, rows) => { const s = book.addSheet(name); rows.forEach((r, i) => r.forEach((v, j) => { if (v !== "") s.cells[String.fromCharCode(65 + j) + (i + 1)] = v; })); book.active = name; book.selected = "A1"; return s; };
const open = async (rows, options) => { book.sheets.length = 0; const s = sheet("Trials", rows); return [await look(options), s]; };
const reasons = f => f.left.map(l => l.reason);

test("finds the table past a title and blank rows, reads each column, and says what is left out", async () => {
  const [f] = await open(COOKIES);
  assert.deepEqual([f.range, f.flip, f.kept], ["A3:I10", false, 5]);
  assert.deepEqual(f.roles, ["Ignore", "Ingredient", "Ingredient", "Ingredient", "Ingredient", "Process setting", "Measurement", "Measurement", "Ignore"]);
  assert.deepEqual(reasons(f), ['Row 9, C-06: Crispness is "burnt"', "Row 10: Average, not a formulation"]);
});

test("the new sheets hold what was used, nothing guessed", async () => {
  const [f] = await open(COOKIES), c = content(f);
  assert.equal(c.setup.size, 100);
  assert.deepEqual(c.setup.ingredients.map(i => [i.name, i.type, i.low, i.high]), [["Flour", "Ingredient", 42, 50], ["Butter", "Ingredient", 22, 30], ["Sugar", "Ingredient", 12, 18], ["Egg", "Ingredient", 10, 12], ["Bake time (min)", "Process setting", 10, 14]]);
  assert.deepEqual(c.setup.measurements.map(m => [m.name, m.goal, m.min, m.max]), [["Crispness", "", 0, 10], ["Sweetness", "", 0, 10]]);
  assert.deepEqual(c.rows[1], { number: 2, round: 0, note: "C-02", amounts: { Flour: 44, Butter: 28, Sugar: 18, Egg: 10, "Bake time (min)": 12 }, scores: { Crispness: 6, Sweetness: 7 } });
  assert.deepEqual(c.places, 1);
});

test("a units row, blank cells, text and summaries made by formulas", async () => {
  const rows = [["Flour", "Butter", "Firmness"], ["g", "g", "0-100"], [50, 20, 61], [48, "", 70], [47, 25, 80], [{ f: "=AVERAGE(A3:A5)", v: 48.3 }, { f: "=AVERAGE(B3:B5)", v: 22.5 }, { f: "=AVERAGE(C3:C5)", v: 70 }]];
  const [f] = await open(rows);
  assert.deepEqual([f.range, f.kept, reasons(f)], ["A1:C6", 2, ['Row 2: Flour is "g"', "Row 4: Butter is blank", "Row 6: a summary, not a formulation"]]);
  const c = content(f);
  assert.deepEqual([c.setup.measurements[0].max, c.setup.size], [100, null]);
});

test("formulations that run across", async () => {
  const [f] = await open([["", "", ""], ["Name", 1, 2, 3], ["Flour", 50, 48, 46], ["Butter", 20, 22, 24], ["Crunchiness", 5, 6, "?"]]);
  assert.deepEqual([f.range, f.flip, f.heads, f.kept, reasons(f)], ["A2:D5", true, ["Name", "Flour", "Butter", "Crunchiness"], 2, ['Column D, 3: Crunchiness is "?"']]);
  assert.deepEqual(content(f).rows.map(r => r.amounts), [{ Flour: 50, Butter: 20 }, { Flour: 48, Butter: 22 }]);
});

test("two tables: the bigger one is proposed, another can be typed or selected", async () => {
  const rows = [["Flour", "Butter", "Taste", "", "Lot", "Price", "Left"], [50, 20, 5, "", "A", 1, 2], [48, 22, 6, "", "B", 3, 4], [46, 24, 7], [44, 26, 7]];
  const [f] = await open(rows);
  assert.equal(f.range, "A1:C5");
  assert.deepEqual((await change(f, { range: "$e$1:g3" })).heads, ["Lot", "Price", "Left"]);
  await assert.rejects(change(f, { range: "somewhere" }), /^Error: Enter the cells of your table with its headings, like A3:I10\.$/);
  await assert.rejects(change(f, { range: "A1:A9" }), /Enter the cells of your table/);
  book.selected = "A1:C3";
  assert.equal((await look({ selected: true })).kept, 2);
  book.selected = "A1:C1048576";
  assert.equal((await look({ selected: true })).range, "A1:C5");
});

test("no table, one heading twice, no heading, too few columns", async () => {
  const [none] = await open([["Shopping"], ["Milk"], ["Eggs"]]);
  assert.deepEqual([none.range, none.heads], ["", null]);
  const [twice] = await open([["Flour", "Flour", "Taste"], [1, 2, 3], [2, 3, 4]]);
  assert.throws(() => content(twice), /Two columns are headed Flour. Choose Ignore for one./);
  const [few] = await open([["Flour", "Butter", "Taste"], [1, 2, 3], [2, 3, 4]]);
  assert.throws(() => content({ ...few, roles: ["Ingredient", "Ignore", "Measurement"] }), /Set at least two columns to Ingredient or Process setting./);
  assert.throws(() => content({ ...few, roles: ["Ingredient", "Ingredient", "Ignore"] }), /Set at least one column to Measurement/);
  const merged = await change({ ...few, grid: full([["Dry", "", "Taste"], [1, 2, 3], [2, 3, 4]]), roles: null }, { range: "A1:C3" });
  assert.deepEqual(merged.roles, ["Ingredient", "Ignore", "Measurement"]);
});

test("changing what a column is changes what is left out", async () => {
  const [f] = await open(COOKIES), next = await change(f, { role: 6, to: "Ignore" });
  assert.deepEqual([next.kept, reasons(next)], [6, ["Row 10: Average, not a formulation"]]);
});

test("odd scales, decimals and numbers typed as text", async () => {
  const [f] = await open([["Oil", "Water", "Viscosity"], ["2,25", 40, 3400], ["2.5", 41, 2100]]), c = content(f);
  assert.deepEqual([c.setup.ingredients[0].low, c.places, c.setup.measurements[0].max], [2.25, 2, 5000]);
});

test("200 rows by 40 columns is quick", () => {
  const g = [Array.from({ length: 40 }, (_, i) => i > 35 ? `Taste ${i}` : `Ingredient ${i}`), ...Array.from({ length: 200 }, () => Array.from({ length: 40 }, () => 2.5))], t = performance.now();
  const { range } = findTable(g), form = { grid: g, box: parseRange(range), flip: false }, cut = table(form), roles = guessColumns(cut);
  assert.deepEqual([range, leftOut(cut, roles).length], ["A1:AN201", 0]);
  assert.ok(performance.now() - t < 150);
});

test("the person's sheet: coloured for a moment, otherwise untouched, also when the panel was closed half-way", async () => {
  const [f, s] = await open(COOKIES);
  s.rules.push({ address: "B4:B9", type: "Custom", "rule.formula": "=B4>45" });
  const before = JSON.stringify(s);
  await paint(f);
  assert.equal(s.rules.length, 1 + 7 + 2);
  await paint(await change(f, { role: 1, to: "Ignore" }));
  assert.equal(s.rules.length, 1 + 6 + 2, "the old colours go first");
  await unpaint();                                               // what the panel does on Cancel, when finished, and at the next opening
  assert.equal(JSON.stringify(s), before);
  assert.deepEqual(book.settings, {});
  await unpaint();
});

test("comments come along as Notes, after the trial's own name, and never leave a row out", async () => {
  const [f] = await open([["Trial", "Flour", "Butter", "Crispness", "Comments"], ["C-01", 48, 26, 4, "greasy"], ["C-02", 44, 28, 6, ""], ["C-03", 50, 22, 7, " a  bit dry"]]);
  assert.deepEqual(f.roles, ["Ignore", "Ingredient", "Ingredient", "Measurement", "Notes"]);
  assert.deepEqual([f.kept, reasons(f)], [3, []]);
  assert.deepEqual(content(f).rows.map(r => r.note), ["C-01; greasy", "C-02", "C-03; a bit dry"]);
  const both = await change(f, { role: 0, to: "Notes" });
  assert.deepEqual(content(both).rows.map(r => r.note), ["C-01; greasy", "C-02", "C-03; a bit dry"]);
  const none = await change(f, { role: 4, to: "Ignore" });
  assert.deepEqual(content(none).rows.map(r => r.note), ["C-01", "C-02", "C-03"]);
});

test("which headings are notes: words, not scores", async () => {
  const [f] = await open([["Flour", "Butter", "Fruity notes", "Tasting notes", "Remarks", "Observations", "Vendor"], [48, 26, 4, "good", "", "x", "Acme"], [44, 28, 6, "bad", "", "", "Acme"]]);
  assert.deepEqual(f.roles.slice(3), ["Notes", "Notes", "Notes", "Ignore"]);
  assert.notEqual(f.roles[2], "Notes");
});

test("a table headed in % makes a project in %", () => {
  const grid = [["Flour (%)", "Butter (%)", "Crispness"], [60, 40, 5], [55, 45, 6]], box = { top: 0, left: 0, bottom: 2, right: 2 };
  const form = { grid, box, flip: false, left: [], roles: ["Ingredient", "Ingredient", "Measurement"] };
  assert.equal(content(form).setup.unit, "%");
  assert.equal(content({ ...form, grid: [["Flour", "Butter", "Crispness"], ...grid.slice(1)] }).setup.unit, "g");
});

test("units in the headings of a table go into the column Unit, and one in another unit stays out of the total", () => {
  const grid = [["Flour (g)", "Butter (g)", "Milk (mL)", "Bake time (min)", "Mixing", "Crispness"], [60, 40, 12, 9, 2, 5], [55, 45, 15, 8, 3, 6]];
  const c = content({ grid, box: { top: 0, left: 0, bottom: 2, right: 5 }, flip: false, left: [], roles: ["Ingredient", "Ingredient", "Ingredient", "Process setting", "Process setting", "Measurement"] });
  assert.deepEqual([c.setup.unit, c.setup.size, c.setup.ingredients.map(i => i.unit)], ["g", 100, ["g", "g", "mL", "min", ""]]);
});

test("a small batch in kg keeps its size", async () => {
  const [f] = await open([["Trial", "Flour (kg)", "Butter (kg)", "Sugar (kg)", "Crispness"], ["A", .125, .0625, .0625, 4], ["B", .12, .07, .06, 6], ["C", .13, .06, .06, 7]]);
  assert.deepEqual([content(f).setup.size, content(f).setup.unit], [.25, "kg"]);
  const [g] = await open([["Trial", "Flour (kg)", "Butter (kg)", "Sugar (kg)", "Crispness"], ["A", .125, .0625, .0625, 4], ["B", .12, .07, .08, 6], ["C", .13, .06, .06, 7]]);
  assert.equal(content(g).setup.size, null, "0.25 and 0.27 are not the same");
});
