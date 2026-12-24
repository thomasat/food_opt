import assert from "node:assert/strict";
import { test } from "node:test";
import { read } from "../src/read.js";

const SETUP = () => [
  ["Fill in", "Edit anything"], [],
  ["Default batch size (g)", 100], [],
  ["Ingredients", "", "", "", "", "", "", "Measurements"],
  ["Name", "Type", "Lowest", "Highest", "Calculation", "Cost ($/kg)", "", "Measurement", "Goal", "Target", "Share of score", "Scale minimum", "Scale maximum",
    "", "Limit on", "At least", "At most"],
  ["Flour", "Ingredient", 40, 60, "", 1.2, "", "Crispness", "Higher is better", "", 60, "", "", "", "Flour + Butter", "", 80],
  ["Butter", "Ingredient", 20, 30, "", 9, "", "Sweetness", "Target", 6, 40, 0, 15, "", "Cost ($/kg)", "", 4],
  ["Sugar", "Ingredient", "", "", "Fill to total", 0.8],
  ["Bake time (min)", "Process setting", 10, 16],
];
const FORMS = () => [
  ["Fill in", "Filled in for you", "Newest Round", "Edit anything not gray"],
  ["Round", "Formulation", "Flour", "Butter", "Sugar", "Bake time (min)", "Total (g)", "Cost ($/kg)", "Crispness", "Sweetness", "Not scored", "Notes"],
  [1, 1, 50, 25, 25, 12, 100, 3, 5, 7, "", "crumbly"],
  [1, 2, 45, 30, 25, 14, 100, 3.4, 8, 6, "", ""],
  [2, 3, 55, 20, 25, 11, 100, 2.7, "", "", "", ""],
];
const RECORD = () => ({ version: 1, columns: ["Flour", "Butter", "Sugar", "Bake time (min)", "Cost ($/kg)", "Crispness", "Sweetness"], since: {} });
const book = (change = () => {}) => {
  const b = { setup: SETUP(), forms: FORMS(), record: RECORD() };
  change(b);
  const full = g => Array.from(g, r => Array.from(r ?? [], v => v ?? ""));
  return read(full(b.setup), full(b.forms), b.record, { setup: "Setup", forms: "Formulations" });
};
const only = r => { assert.equal(r.problems.length, 1, JSON.stringify(r.problems)); return r.problems[0]; };
const says = (r, message, cell, sheet = "Setup") => { const p = only(r); assert.deepEqual([p.message, p.cell, p.sheet], [message, cell, sheet]); };
const plain = r => r.rows.map(({ cell, line, ...rest }) => rest);

test("reads the set-up and the formulations", () => {
  const r = book();
  assert.deepEqual(r.problems, []);
  assert.equal(r.setup.size, 100);
  assert.deepEqual(r.setup.ingredients.map(i => [i.name, i.type, i.low, i.high, i.calculation]), [
    ["Flour", "Ingredient", 40, 60, ""], ["Butter", "Ingredient", 20, 30, ""], ["Sugar", "Ingredient", null, null, "Fill to total"],
    ["Bake time (min)", "Process setting", 10, 16, ""]]);
  assert.deepEqual(r.setup.properties, ["Cost ($/kg)"]);
  assert.deepEqual(r.setup.ingredients[0].properties, { "Cost ($/kg)": 1.2 });
  assert.deepEqual(r.setup.measurements.map(({ name, goal, target, share, min, max }) => [name, goal, target, share, min, max]), [
    ["Crispness", "Higher is better", null, 60, 0, 10], ["Sweetness", "Target", 6, 40, 0, 15]]);
  assert.deepEqual(r.setup.limits.map(({ on, property, low, high }) => ({ on, property, low, high })), [
    { on: ["Flour", "Butter"], property: null, low: null, high: 80 }, { on: null, property: "Cost ($/kg)", low: null, high: 4 }]);
  assert.deepEqual(plain(r)[0], { number: 1, round: 1, label: "1", amounts: { Flour: 50, Butter: 25, Sugar: 25, "Bake time (min)": 12 },
    scores: { Crispness: 5, Sweetness: 7 }, notScored: false, state: "scored", missing: [] });
  assert.deepEqual(r.rows[2].missing, ["Crispness", "Sweetness"]);
  assert.equal(r.rows[2].state, "open");
  assert.equal(r.rows[2].cell, "I5");          // where the next score goes
  assert.deepEqual(r.own, ["Notes"]);
});

test("sorted rows, moved columns and columns of your own between ours change nothing", () => {
  const before = plain(book());
  const after = plain(book(b => {
    const order = [11, 9, 1, 0, 3, 2, 5, 4, 8, 7, 6, 10];
    const mix = row => { const out = order.map(i => row[i] ?? ""); out.splice(4, 0, "own"); return out; };
    b.forms = [b.forms[0], ...[b.forms[1], b.forms[4], b.forms[2], b.forms[3]].map(mix)];
  }));
  assert.deepEqual(after.sort((a, b) => a.number - b.number), before);
});

test("rows above the headings and notes beside or below the tables are left alone", () => {
  const r = book(b => {
    b.forms.unshift(["My trials, spring"], []);
    b.forms[4][15] = "ask Ana";
    b.forms[30] = ["", "", "Remember to order flour"];
    b.setup[25] = ["Prices from the June list"];
  });
  assert.deepEqual(r.problems, []);
  assert.deepEqual([r.rows.length, r.setup.ingredients.length], [3, 4]);
});

test("names a missing cell, one at a time and in reading order", () => {
  says(book(b => { b.setup[6][2] = ""; b.setup[7][3] = ""; }), "Flour: enter Lowest", "C7");
  says(book(b => { b.setup[7][3] = ""; }), "Butter: enter Highest", "D8");
  says(book(b => { b.setup[6][2] = 70; }), "Flour: Lowest 70 is above Highest 60. Change one.", "C7");
  says(book(b => { b.setup[6][2] = -1; }), "Flour: Lowest is below 0. Enter 0 or more.", "C7");
  says(book(b => { b.setup[6][8] = ""; }), "Crispness: choose how it’s scored", "I7");
  says(book(b => { b.setup[7][9] = ""; }), "Sweetness: enter a Target", "J8");
  says(book(b => { b.setup[7][9] = 16; }), "Sweetness: Target 16 is outside the scale, 0 to 15. Change the Target or the scale.", "J8");
  says(book(b => { b.setup[7][11] = 20; }), "Sweetness: Scale minimum must be below Scale maximum. Change one.", "L8");
  says(book(b => { b.setup[6][10] = 0; }), "Crispness: Share of score must be above 0, or blank.", "K7");
  says(book(b => { b.setup[2][1] = "lots"; }), 'Default batch size is "lots". Enter only a number.', "B3");
  says(book(b => { b.setup.splice(6); b.forms.splice(2); }), "Enter your first ingredient", "A7");
  says(book(b => { b.setup.splice(7); b.forms.splice(2); }), "Enter a second ingredient", "A8");
  says(book(b => { b.setup[6][7] = b.setup[7][7] = ""; }), "Enter your first measurement", "H7");
});

test("a value beside an empty name is asked about, not dropped", () => {
  says(book(b => { b.setup[8][0] = ""; }), "This row has no name. Enter one, or clear the row.", "A9");
});

test("a process setting may be below 0", () => {
  assert.deepEqual(book(b => { b.setup[9][2] = -20; }).problems, []);
});

test("names that would be confused are refused", () => {
  says(book(b => { b.setup[7][0] = "flour "; }), "Flour is entered twice. Rename or remove one.", "A8");
  says(book(b => { b.setup[6][7] = "Butter"; }), "Butter is both an ingredient and a measurement. Rename one.", "H7");
  says(book(b => { b.setup[7][0] = "Notes"; }), "Notes is a name Food Optimizer uses itself. Choose another.", "A8");
});

test("limits name something that exists", () => {
  says(book(b => { b.setup[6][14] = "Flour + Buter"; }), '"Buter" is not an ingredient or a column on Setup. Correct it, or clear this row.', "O7");
  says(book(b => { b.setup[6][14] = "Flour Butter"; }), 'This limit is on "Flour Butter". Put + between the names.', "O7");
  says(book(b => { b.setup[6][16] = ""; }), "Limit on Flour + Butter: enter At least, At most or both.", "P7");
  says(book(b => { b.setup[6][15] = 90; }), "Limit on Flour + Butter: At least 90 is above At most 80. Change one.", "P7");
  says(book(b => { b.setup[7][5] = ""; }), "Enter Cost ($/kg) for Butter. A limit or score uses it.", "F8");           // it is limited, so it is needed
  assert.deepEqual(book(b => { b.setup[7][5] = ""; b.setup[7].splice(14); }).problems, []);
  const all = book(b => { b.setup[6][14] = "All ingredients"; }).setup.limits[0];
  assert.deepEqual(all.on, ["Flour", "Butter", "Sugar"]);
  const names = book(b => { b.setup[6][0] = "Oil + water mix"; b.forms[1][2] = "Oil + water mix"; b.record.columns[0] = "Oil + water mix"; b.setup[6][14] = "Oil + water mix + Butter"; });
  assert.deepEqual(names.setup.limits[0].on, ["Oil + water mix", "Butter"]);
});

test("a blank amount is named, never read as 0", () => {
  const r = book(b => { b.forms[2][3] = ""; });
  says(r, "Formulation 1: enter Butter", "D3", "Formulations");
  assert.equal(r.rows[0].amounts.Butter, null);
  // a new ingredient nobody has amounts for: one question for all of them
  const added = book(b => { for (const row of b.forms.slice(2)) row[3] = ""; });
  assert.deepEqual([only(added).kind, only(added).ingredient, only(added).numbers], ["none-before", "Butter", [1, 2, 3]]);
});

test("a calculated amount left blank is filled in later, not asked for", () => {
  const r = book(b => { b.forms[3][4] = ""; });
  assert.deepEqual(r.problems, []);
  assert.deepEqual(r.blanks, [{ number: 2, name: "Sugar", cell: "E4" }]);
});

test("text, percentages, dates, commas and errors in number cells", () => {
  says(book(b => { b.forms[2][2] = "about 50"; }), 'Formulation 1: Flour is "about 50". Enter only a number.', "C3", "Formulations");
  assert.equal(book(b => { b.forms[2][2] = "50,5"; }).rows[0].amounts.Flour, 50.5);
  assert.equal(book(b => { b.forms[2][2] = " 50.5 "; }).rows[0].amounts.Flour, 50.5);
  assert.equal(book(b => { b.setup[6][3] = "60,5"; }).setup.ingredients[0].high, 60.5);
  says(book(b => { b.forms[2][2] = "1,234.5"; }), 'Formulation 1: Flour is "1,234.5". Enter only a number.', "C3", "Formulations");
  says(book(b => { b.forms[2][2] = "#REF!"; }), 'Formulation 1: Flour is "#REF!". Enter only a number.', "C3", "Formulations");
  says(book(b => { b.forms[2][2] = true; }), 'Formulation 1: Flour is "TRUE". Enter only a number.', "C3", "Formulations");
  says(book(b => { b.forms[2][2] = -1; }), "Formulation 1: Flour is below 0. Enter 0 or more.", "C3", "Formulations");
  says(book(b => { b.forms[2][8] = 11; }), "Formulation 1: Crispness 11 is outside 0 to 10. Correct it, or change the scale on Setup.", "I3", "Formulations");
  says(book(b => { b.forms[2][8] = "burnt"; }), 'Formulation 1: Crispness is "burnt". Enter only a number, or put x under Not scored.', "I3", "Formulations");
});

test("Not scored: tick, x, yes or TRUE; the row then needs nothing", () => {
  for (const v of [true, "x", "Yes", "✓", 1]) {
    const r = book(b => { b.forms[4][10] = v; b.forms[4][2] = ""; });
    assert.deepEqual([r.problems.length, r.rows[2].notScored, r.rows[2].state], [0, true, "not scored"], String(v));
  }
  for (const v of ["", false, "no", 0]) assert.equal(book(b => { b.forms[4][10] = v; }).rows[2].notScored, false, String(v));
});

test("formulation numbers: a blank is given one, a duplicate is named", () => {
  says(book(b => { b.forms[3][1] = 1; }), "Two rows are Formulation 1. Clear one of the two numbers to get a new one.", "B4", "Formulations");
  says(book(b => { b.forms[3][1] = "two"; }), 'This formulation number is "two". Enter a whole number, or clear it to get one.', "B4", "Formulations");
  const r = book(b => { b.forms[5] = ["", "", 44, 28, 28, 12, "", "", 6, 6]; b.forms[6] = ["", "", 46, 26, 28, 12, "", "", 7, 6]; });
  assert.deepEqual(r.problems, []);
  assert.deepEqual(r.rows.slice(3).map(x => [x.number, x.round, x.state]), [[4, 0, "scored"], [5, 0, "scored"]]);
  assert.deepEqual(r.unnumbered.map(u => u.number), [4, 5]);
});

test("numbers go on after the highest ever used, also when those rows were deleted", () => {
  const r = book(b => { b.record.next = 20; b.forms[5] = ["", "", 44, 28, 28, 12, "", "", 6, 6]; });
  assert.equal(r.rows[3].number, 20);
  assert.equal(r.next, 21);
});

test("headings: missing, doubled, renamed, added", () => {
  says(book(b => { b.forms[1][2] = "Butter"; }), "Two columns are headed Butter. Rename or remove one.", "D2", "Formulations");
  says(book(b => { b.setup[5][3] = "Max"; }), "The heading Highest is missing on Setup. Type it back, or use Undo.", "A6");
  says(book(b => { b.forms[1][1] = "Sample"; }), "The heading Formulation is missing on Formulations. Type it back, or use Undo.", "A2", "Formulations");
  says(book(b => { b.forms = [["nothing here"]]; }), "The heading Formulation is missing on Formulations. Type it back, or use Undo.", "A1", "Formulations");

  const renamed = only(book(b => { b.setup[6][0] = "Oat flour"; b.setup[6][14] = "Butter"; }));
  assert.deepEqual([renamed.kind, renamed.name, renamed.maybe, renamed.message], ["renamed", "Oat flour", ["Flour"], "Is Oat flour the new name of Flour?"]);

  const added = book(b => { b.setup[10] = ["Egg", "Ingredient", 0, 5, "", 4]; });
  assert.deepEqual(added.problems, []);
  assert.deepEqual(added.toAdd, [{ name: "Egg", kind: "ingredient" }]);

  const deleted = book(b => { for (const row of b.forms.slice(1)) row.splice(3, 1); });
  assert.deepEqual(deleted.toAdd.map(a => a.name), ["Butter"]);
});

test("an ingredient taken out of Setup keeps its column, as one of your own", () => {
  const r = book(b => { b.setup[6].splice(14); b.setup.splice(7, 1); b.setup[6][7] = "Crispness"; b.setup[7][7] = "Sweetness"; b.setup[7][8] = "Target"; b.setup[7][9] = 6; b.setup[7][10] = 40; b.setup[7][11] = 0; b.setup[7][12] = 15; });
  assert.deepEqual(r.problems, []);
  assert.deepEqual(r.own, ["Butter", "Notes"]);
});

test("a measurement added later is not missing from older formulations", () => {
  const add = b => { b.setup[8][7] = "Smell"; b.setup[8][8] = "Higher is better"; b.forms[1].push("Smell"); b.record.columns.push("Smell"); };
  const r = book(b => { add(b); b.record.since = { Smell: 3 }; });
  assert.deepEqual(r.rows.map(x => x.state), ["scored", "scored", "open"]);
  assert.deepEqual(r.rows[0].without, ["Smell"]);
  assert.deepEqual(book(add).rows.map(x => x.state), ["part scored", "part scored", "open"]);
});

test("a scored property needs no typing", () => {
  const r = book(b => { b.setup[8][7] = "Cost ($/kg)"; b.setup[8][8] = "Lower is better"; b.setup[8][10] = 10; b.setup[8][11] = 0; b.setup[8][12] = 9; });
  assert.deepEqual(r.problems, []);
  assert.equal(r.setup.measurements[2].property, true);
  assert.deepEqual(r.rows.map(x => x.state), ["scored", "scored", "open"]);
  says(book(b => { b.setup[8][7] = "Cost ($/kg)"; b.setup[8][8] = "Lower is better"; b.setup[8][10] = 10; b.setup[8][11] = 0; b.setup[8][12] = 9; b.setup[7].splice(14); b.setup[7][5] = ""; }), "Enter Cost ($/kg) for Butter. A limit or score uses it.", "F8");
});

test("pre-mix parts are only for the record: whatever is wrong there is mentioned, and holds nothing up", () => {
  const parts = (b, ...rows) => { b.setup[5].push("", "Pre-mix", "Part", "Composition (%)"); rows.forEach((r, i) => { const row = b.setup[6 + i]; while (row.length < 18) row.push(""); row.push(...r); }); };
  const note = (...rows) => { const b = book(b => parts(b, ...rows)); assert.deepEqual(b.problems, []); return b.setup.partsNote && [b.setup.partsNote.message, b.setup.partsNote.cell]; };
  assert.deepEqual(book(b => parts(b, ["Flour", "Wheat", 70], ["Flour", "Oat", 30])).setup.parts.map(({ of, name, percent }) => [of, name, percent]), [["Flour", "Wheat", 70], ["Flour", "Oat", 30]]);
  assert.equal(note(["Flour", "Wheat", 70], ["Flour", "Oat", 30]), null);
  assert.equal(note(["Flour", "Wheat", ""], ["Flour", "Oat", ""]), null, "names alone are fine");
  assert.equal(note(["Flour", "Wheat", 70], ["Flour", "Oat", ""]), null, "nothing to add up yet");
  assert.deepEqual(note(["Flour", "Wheat", 70], ["Flour", "Oat", 20]), ["The parts of Flour add up to 90 %, not 100 %.", "U8"]);
  assert.deepEqual(note(["Flour", "Wheat", 70], ["Rye", "Oat", 30]), ["Pre-mix parts: Rye is not an ingredient on Setup.", "S8"]);
  assert.deepEqual(note(["Flour", "Wheat", "lots"]), ["Pre-mix parts: enter a number for Wheat, or leave it blank.", "U7"]);
});

test("a pre-mix whose parts changed since the last Round is pointed out", () => {
  const now = (was, ...rows) => book(b => { b.setup[5].push("", "Pre-mix", "Part", "Composition (%)"); rows.forEach((r, i) => { const row = b.setup[6 + i]; while (row.length < 18) row.push(""); row.push(...r); }); b.record.mixes = was; }).setup.partsNote?.message;
  const said = "You changed what is in Flour. For a new blend, add a new ingredient instead.";
  assert.equal(now({ Flour: [["Wheat", 70], ["Oat", 30]] }, ["Flour", "Wheat", 70], ["Flour", "Oat", 30]), undefined);
  assert.equal(now({ Flour: [["Wheat", null], ["Oat", null]] }, ["Flour", "Wheat", 70], ["Flour", "Oat", 30]), undefined, "a percentage filled in later is no new blend");
  assert.equal(now({ Flour: [["Wheat", 70], ["Oat", 30]] }, ["Flour", "Wheat", 60], ["Flour", "Oat", 40]), said);
  assert.equal(now({ Flour: [["Wheat", 70], ["Oat", 30]] }, ["Flour", "Wheat", 70], ["Flour", "Rye", 30]), said);
  assert.equal(now({ Butter: [["Milk", 100]] }, ["Flour", "Wheat", 100]), undefined, "new parts for a mix that had none");
});

// Setup as it was for a while: process settings in a table of their own, and one unit for everything.
const NOW = () => [["Add ingredients"], [], ["Default batch size (g)", 100], [], ["Ingredients (g)"],
  ["Name", "Lowest", "Highest", "", "Setting", "Lowest", "Highest", "", "Measurement", "Goal", "Target", "Share of score", "Scale minimum", "Scale maximum"],
  ["Flour", 40, 60, "", "Bake time (min)", 10, 16, "", "Crispness", "Higher is better"],
  ["Butter", 20, 30, "", "", "", "", "", "Sweetness", "Target", 6],
  ["Sugar", 10, 30]];
const today = (change = () => {}) => book(b => { b.setup = NOW(); change(b.setup, b); });

test("process settings are read from a table of their own", () => {
  const b = today();
  assert.deepEqual(b.problems, []);
  assert.deepEqual(b.setup.ingredients.map(i => [i.name, i.type, i.low, i.high]), [["Flour", "Ingredient", 40, 60], ["Butter", "Ingredient", 20, 30], ["Sugar", "Ingredient", 10, 30], ["Bake time (min)", "Process setting", 10, 16]]);
  says(today(s => { s[6][6] = ""; }), "Bake time (min): enter Highest", "G7");
  says(today(s => { s[6][5] = 20; }), "Bake time (min): Lowest 20 is above Highest 16. Change one.", "F7");
  says(today(s => { s[7][4] = "flour"; }), "Flour is both an ingredient and a process setting. Rename one.", "E8");
  says(today(s => { s[5][6] = "Top"; }), "The heading Highest is missing next to Setting on Setup. Type it back, or use Undo.", "E6");
  assert.deepEqual(today(s => { s[6][5] = -18; }).problems, [], "a freezer is below 0");
});

test("a cost that is scored: its values first, then its scale", () => {
  const cost = change => today(s => { s[5][3] = "Cost ($/kg)"; s[8][8] = "Cost ($/kg)"; s[8][9] = "Lower is better"; for (const r of [6, 7, 8]) s[r][3] = 2; while (s[8].length < 14) s[8].push(""); change(s); }).problems[0];
  assert.equal(cost(s => { s[7][3] = ""; }).message, "Enter Cost ($/kg) for Butter. A limit or score uses it.");
  assert.equal(cost(() => {}).kind, "scale");
});

test("shares of the score: blanks share what is left, if anything is", () => {
  assert.deepEqual(today(s => { s[6][11] = 60; }).problems, []);
  says(today(s => { s[6][11] = 100; }), "Sweetness: the other shares already add up to 100. Lower one, or enter a share here.", "L8");
  assert.deepEqual(today(s => { s[6][11] = 100; s[7][11] = 100; }).problems, [], "all given: only their proportion counts");
});


test("reading a big project is quick", () => {
  const b = { setup: SETUP(), forms: FORMS(), record: RECORD() };
  for (let i = 4; i <= 600; i++) b.forms.push([i, i, 50, 25, 25, 12, 100, 3, 5, 7, "", ""]);
  const t = performance.now(), r = read(b.setup, b.forms, b.record, { setup: "Setup", forms: "Formulations" });
  assert.equal(r.rows.length, 600);
  assert.ok(performance.now() - t < 200);
});

test("a cost or nutrition column that is partly filled in says what it waits for", () => {
  const waits = change => book(b => { b.setup.forEach(r => r.splice(14)); change(b); }).setup.waiting;
  assert.deepEqual(waits(() => {}), []);
  assert.deepEqual(waits(b => { b.setup[7][5] = ""; }), [{ name: "Cost ($/kg)", for: ["Butter"], cell: "F8" }]);
  const empty = b => { for (const r of [6, 7, 8]) b.setup[r][5] = ""; };
  assert.deepEqual(waits(empty), [], "an empty column of the user's own is not ours to ask about");
  assert.deepEqual(waits(b => { empty(b); b.record.added = ["Cost ($/kg)"]; }), [{ name: "Cost ($/kg)", for: ["Flour", "Butter", "Sugar"], cell: "F7" }]);
});

test("one unit for everything, in a cell above the tables", () => {
  const unit = x => today(s => { s[3] = ["Unit", x]; });
  for (const [x, u] of [["%", "%"], ["percent", "%"], ["Grams", "g"], ["KG", "kg"], ["ml", "mL"], ["", "g"], ["cups", "cups"]]) assert.deepEqual([unit(x).problems, unit(x).setup.unit], [[], u]);
});

// Setup as it is made now: one table, and a unit on every row.
const ONE = () => [["Add ingredients"], [], ["Default batch size (g)", 100], [], ["Ingredients and process settings"],
  ["Name", "Unit", "Lowest", "Highest", "", "Measurement", "Goal", "Target"],
  ["Flour", "g", 40, 60, "", "Crispness", "Higher is better"],
  ["Butter", "g", 20, 30, "", "Sweetness", "Target", 6],
  ["Sugar", "g", 10, 30],
  ["Bake time (min)", "min", 10, 16]];
const one = (change = () => {}) => book(b => { b.setup = ONE(); change(b.setup, b); });
const kinds = b => b.setup.ingredients.map(i => i.type === "Process setting" ? (i.apart ? "apart" : "setting") : "in").join(" ");

test("the unit says what counts toward the total", () => {
  const b = one();
  assert.deepEqual([b.problems, b.setup.unit, kinds(b), b.setup.ingredients.map(i => i.unit)], [[], "g", "in in in setting", ["g", "g", "g", "min"]]);
  assert.deepEqual([b.setup.properties, b.setup.place.columns.unit, b.setup.apart], [[], 1, null]);
  const units = (...u) => one(s => u.forEach((x, i) => { s[6 + i][1] = x; }));
  for (const [u, unit, k] of [
    [["%", "%", "%"], "%", "in in in setting"], [["grams", "Gram", "G"], "g", "in in in setting"], [["mL", "ml", "milliliters"], "mL", "in in in setting"],
    [["g", "mL", "g"], "g", "in apart in setting"], [["kg", "g", "g"], "g", "apart in in setting"], [["%", "g", "g"], "g", "apart in in setting"],
    [["parts", "Parts", "parts"], "parts", "in in in setting"], [["g", "°C", "rpm"], "g", "in setting setting setting"], [["notch", "g", "notch"], "g", "setting in setting setting"],
    [["g", "", "g"], "g", "in in in setting"], [["", "", ""], "g", "in in in setting"],
  ]) assert.deepEqual([units(...u).problems, units(...u).setup.unit, kinds(units(...u))], [[], unit, k], u.join());
  assert.equal(one(s => { s[6][1] = "%"; s.splice(8, 1); }).setup.unit, "%", "one each: the first");
});

test("an ingredient in another unit: said once, and never in the way", () => {
  const apart = one(s => { s[7][1] = "mL"; }).setup.apart;
  assert.deepEqual(apart, { name: "Butter", message: "Butter is in mL, so it isn’t in the total (g).", cell: "B8" });
  says(one(s => { s[7][1] = "mL"; s[7][2] = -1; }), "Butter: Lowest is below 0. Enter 0 or more.", "C8");
  assert.deepEqual(one(s => { s[9][2] = -18; }).problems, [], "a freezer is below 0");
  const limit = on => s => { s[7][1] = "mL"; s[5].push("", "Limit on", "At least", "At most"); while (s[6].length < 9) s[6].push(""); s[6].push(on, "", 80); };
  says(one(limit("Flour + Butter")), "Butter is in mL, so it can’t be in a limit with Flour. Enter it in g, or clear this row.", "J7");
  const calc = (row, text) => s => { s[7][1] = "mL"; s[5][4] = "Calculation"; s.forEach((r, i) => { if (i > 4 && r.length > 4 && i !== 5) r[4] = ""; }); s[5].splice(5, 0, ""); s.forEach((r, i) => { if (i > 5) r.splice(5, 0, ""); }); s[row][4] = text; };
  says(one(calc(7, "Fill to total")), "Butter is in mL, so it can’t have a calculation. Enter it in g, or clear the calculation.", "E8");
  says(one(calc(9, "Fill to total")), "Bake time (min) is in min, so it can’t have a calculation. Clear the calculation.", "E10");
  says(one(calc(8, "50% of Butter")), "Butter is in mL, so Sugar can’t be worked out from it. Enter Butter in g.", "E9");
});

test("a name that is probably a time, a temperature or a speed needs its unit", () => {
  const named = (name, more = () => {}) => one((s, b) => { s.push([name]); more(b); }).problems[0];
  for (const [name, such] of [["Bake temp", "°C"], ["Mixing speed", "rpm"], ["Rest time", "min"], ["Oven temperature", "°C"]]) assert.deepEqual([named(name).message, named(name).cell], [`${name}: enter a Unit, such as ${such}`, "B11"]);
  for (const name of ["Thyme", "Minced beef", "Barley", "Salt"]) assert.equal(named(name).message, `${name}: enter Lowest`);
  assert.equal(named("Kneading", b => { b.record.settings = ["Kneading"]; }).message, "Kneading: enter a Unit, such as min");
  assert.equal(one(s => { s.push(["", "g"]); }).problems.length, 0, "a unit alone is not a row");
});

test("what is typed but not used is said, and holds nothing up", () => {
  const unused = change => { const b = one(change); assert.deepEqual(b.problems, []); return b.setup.unused && [b.setup.unused.message, b.setup.unused.cell]; };
  assert.equal(unused(() => {}), null);
  assert.deepEqual(unused(s => { s[6][7] = 7; }), ["Crispness: Target isn’t used with Higher is better. To aim for 7, choose Target.", "H7"]);
  assert.deepEqual(unused(s => { s[6][6] = "Lower is better"; s[6][7] = 2; }), ["Crispness: Target isn’t used with Lower is better. To aim for 2, choose Target.", "H7"]);
  const calc = text => s => { s[5][4] = "Calculation"; s[5].splice(5, 0, ""); s.forEach((r, i) => { if (i > 5 && r.length > 4) r.splice(5, 0, ""); }); s[8][4] = text; };
  assert.deepEqual(unused(calc("50% of Butter")), ["Sugar has a calculation, so its Lowest and Highest aren’t used.", "C9"]);
  assert.equal(unused(calc("Fill to total")), null, "that one keeps its range");
  assert.equal(unused(s => { calc("50% of Butter")(s); s[8][2] = s[8][3] = ""; }), null);
  const shares = (a, b) => s => { s[5].push("Share of score"); s[6].push("", a); s[7].push(b); };
  assert.deepEqual(unused(shares(60, 60)), ["The shares of the score add up to 120, not 100. They’ll be scaled to fit.", "I8"]);
  assert.equal(unused(shares(33.4, 66.7)), null);
  assert.equal(unused(shares(60, "")), null, "a blank takes the rest");
});

test("an ingredient that is not in the total is not in the cost either, once it has one", () => {
  const b = one(s => { s[5][4] = "Cost ($/kg)"; s[5].splice(5, 0, ""); s.forEach((r, i) => { if (i > 5 && r.length > 4) r.splice(5, 0, ""); }); s[7][1] = "mL"; s[6][4] = s[7][4] = s[8][4] = 2; });
  assert.equal(b.setup.apart.message, "Butter is in mL, so it isn’t in the total (g) or in Cost ($/kg).");
});

test("something other than x under Not scored is asked about, not passed over", () => {
  const k = FORMS()[1].findIndex(h => h === "Not scored"), marked = x => book(b => { b.forms[2][k] = x; }).problems;
  assert.equal(marked("failed")[0].message, 'Formulation 1: Not scored is "failed". Enter x, or clear it.');
  for (const x of ["x", "", "no", false, 0]) assert.deepEqual(marked(x), [], String(x));
});

test("Scoring and Target value, or Goal and Target in projects made earlier", () => {
  const now = change => one(s => { s[5][6] = "Scoring"; s[5][7] = "Target value"; s[7][6] = "Closer to target is better"; change?.(s); });
  const b = now();
  assert.deepEqual(b.problems, []);
  assert.deepEqual(b.setup.measurements.map(m => [m.name, m.goal, m.target]), one(() => {}).setup.measurements.map(m => [m.name, m.goal, m.target]));
  assert.equal(now(s => { s[7][6] = "Target"; }).setup.measurements[1].goal, "Target", "pasted from an earlier project");
  assert.equal(now(s => { s[7][7] = ""; }).problems[0].message, "Sweetness: enter a Target value");
  assert.equal(now(s => { s[7][7] = 16; }).problems[0].message, "Sweetness: Target value 16 is outside the scale, 0 to 10. Change the Target value or the scale.");
  assert.equal(now(s => { s[6][7] = 7; }).setup.unused.message, "Crispness: Target value isn’t used with Higher is better. To aim for 7, choose Closer to target is better.");
  assert.match(now(s => { s[5][6] = ""; }).problems[0].message, /^The heading Scoring is missing/);
  assert.match(one(s => { s[5][6] = ""; }).problems[0].message, /^The heading Goal is missing/);
});
