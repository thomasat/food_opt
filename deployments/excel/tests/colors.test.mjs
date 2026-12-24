import assert from "node:assert/strict";
import { test } from "node:test";
import "./fake-excel.js";
import { createSheets } from "../src/book.js";

const { book } = globalThis, YELLOW = "#FFF6D6";
const flour = { name: "Flour", type: "Ingredient", low: 40, high: 60, calculation: "", properties: {} };
const crisp = { name: "Crispness", goal: "Higher is better", target: null, share: null, min: 0, max: 10 };
// Round A, Formulation B, Flour C, Butter D, Total E, Crispness F, Score G, Not scored H, Notes I
const setup = { size: 100, ingredients: [flour, { ...flour, name: "Butter" }], measurements: [crisp] };

// Works out a rule for row 3 when the newest Round is 2.
function applies(formula, cells) {
  const js = formula.slice(1)
    .replace(/MAX\([^)]*\)/g, "2")
    .replace(/<>/g, "!==")
    .replace(/([^!=])=([^=])/g, "$1===$2")
    .replace(/\$?\b([A-Z])\$?3\b/g, (_, k) => `(cells.${k} ?? "")`);
  const and = (...x) => x.every(Boolean), or = (...x) => x.some(Boolean), number = x => typeof x === "number";
  return new Function("cells", "AND", "OR", "ISNUMBER", `return ${js}`)(cells, and, or, number);
}
const colors = (column, cells) => book.sheet("Formulations").rules
  .filter(r => r.address.startsWith(`${column}3:`) && applies(r["rule.formula"], cells))
  .map(r => r["format.fill.color"]);

// One color, one meaning: yellow is still to fill in.
test("an empty cell to fill in is yellow, and nothing else is", async () => {
  await createSheets({ setup });
  for (const column of ["C", "F"]) {
    assert.deepEqual(colors(column, { A: 2, B: 5 }), [YELLOW], `${column} empty, newest Round`);
    assert.deepEqual(colors(column, { A: 2, B: 5, [column]: 7 }), [], `${column} filled in, newest Round`);
    assert.deepEqual(colors(column, { A: 2, B: 5, H: "x" }), [], `${column} empty, Not scored ticked`);
    assert.deepEqual(colors(column, { A: 1, B: 1 }), [YELLOW], `${column} empty, older Round`);
    assert.deepEqual(colors(column, { A: 1, B: 1, [column]: 7 }), [], `${column} filled in, older Round`);
  }
  for (const column of ["G", "H", "I"]) assert.deepEqual(colors(column, { A: 2, B: 5 }), [], `${column} may stay empty`);
});
