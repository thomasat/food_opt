// Starting from a table in somebody's own sheet. That sheet is read and coloured for a moment, never changed.
/* global Excel */
import { inExcel, valuesOf } from "./book.js";
import { UNITS, at, blank, letter, number, same, unitIn } from "./read.js";

const ROLES = ["Ingredient", "Process setting", "Measurement", "Notes", "Ignore"], COLOR = { Ingredient: "#E4F3EA", "Process setting": "#DCEBFB", Measurement: "#EFE6FB" };
const LABEL = /^(#|name|no\.?|nr\.?|number|trial|sample|batch|id|run|round|iteration|formulation|recipe|code|date|day|total|sum|cost|price)\b/i;
const NOTE = /\b(notes?|comments?|remarks?|observations?)\b/i;
const SETTING = /\b(time|temp|temperature|speed|rpm|min|mins|minutes|sec|seconds|hours?|°c|°f|pressure|bar|ph)\b|°/i;
const RATED = /crisp|crunch|sweet|sour|firm|soft|hard|chew|cream|tang|bitter|salti|juic|moist|flavou?r|taste|aroma|odou?r|smell|texture|colou?r|liking|score|rating|viscos|consisten|uniform|smooth|grain|beany|accept|appear|overall/i;
const SUMMARY = /^(average|avg|mean|median|total|sum|min|max|minimum|maximum|std|stdev|sd|count)\b/i;
const isNumber = v => { const n = number(v); return n !== null && !Number.isNaN(n); };
const clean = v => String(v ?? "").trim().replace(/\s+/g, " ");

// The biggest block with a row of headings over numbers, or with names down the side and numbers across.
export function findTable(grid) {
  let best = null;
  const offer = (r1, c1, r2, c2, flip, size) => { if (size > (best?.size ?? 0)) best = { range: `${at(r1, c1)}:${at(r2, c2)}`, flip, size }; };
  const filled = (r, a, b) => (grid[r] ?? []).slice(a, b + 1).filter(v => !blank(v));
  for (let r = 0; r < Math.min(grid.length, 300); r++) {
    const row = grid[r];
    for (let a = 0; a < row.length; a++) {
      if (blank(row[a])) continue;
      let b = a;
      while (b + 1 < row.length && !blank(row[b + 1])) b += 1;
      const heads = row.slice(a, b + 1);
      if (heads.length > 1) {
        let end = r;
        while (end + 1 < grid.length && filled(end + 1, a, b).length) end += 1;
        const count = q => filled(q, a, b).filter(isNumber).length, numbers = Array.from({ length: end - r }, (_, i) => count(r + 1 + i));
        const size = numbers.reduce((x, y) => x + y, 0), enough = Math.min(2, heads.length);
        if (heads.every(h => !isNumber(h)) && Math.max(numbers[0] ?? 0, numbers[1] ?? 0) >= enough) offer(r, a, end, b, false, size + .5);
        else if (!isNumber(heads[0]) && heads.slice(1).every(isNumber) && end > r && Array.from({ length: end - r + 1 }, (_, i) => grid[r + i][a]).every(v => !blank(v) && !isNumber(v))) offer(r, a, end, b, true, size + heads.length - 1);
      }
      a = b;
    }
  }
  return best && { range: best.range, flip: best.flip };
}

export function parseRange(text) {
  const m = /^\s*\$?([a-z]{1,3})\$?(\d+)\s*:\s*\$?([a-z]{1,3})\$?(\d+)\s*$/i.exec(String(text).split("!").pop());
  if (!m) return null;
  const c = s => [...s.toUpperCase()].reduce((t, x) => t * 26 + x.charCodeAt() - 64, 0) - 1;
  const [a, b, x, y] = [c(m[1]), m[2] - 1, c(m[3]), m[4] - 1];
  return { left: Math.min(a, x), top: Math.min(b, y), right: Math.max(a, x), bottom: Math.max(b, y) };
}

// The chosen cells as headings and rows, whichever way they run.
export function table({ grid, formulas, box, flip }) {
  const cut = g => { const t = g.slice(box.top, box.bottom + 1).map(r => Array.from({ length: box.right - box.left + 1 }, (_, i) => r[box.left + i] ?? "")); return flip ? t[0].map((_, i) => t.map(r => r[i])) : t; };
  const [heads, ...rows] = cut(grid), [, ...made] = cut(formulas ?? grid);
  return { heads: heads.map(clean), rows, made, line: i => flip ? box.left + 1 + i : box.top + 1 + i };
}
export function guessColumns({ heads, rows }) {
  return heads.map((h, i) => {
    const values = rows.map(r => r[i]).filter(v => !blank(v));
    const words = values.filter(isNumber).length * 2 <= values.length;
    if (words && NOTE.test(h)) return "Notes";
    if (!h || words || LABEL.test(h)) return "Ignore";
    return RATED.test(h) ? "Measurement" : SETTING.test(h) ? "Process setting" : "Ingredient";
  });
}
export function leftOut({ heads, rows, made, line }, roles, flip = false) {
  const out = [];
  rows.forEach((row, i) => {
    const where = flip ? `Column ${letter(line(i))}` : `Row ${line(i) + 1}`, label = clean(row.find((v, j) => roles[j] === "Ignore" && !blank(v)) ?? ""), say = reason => out.push({ row: i, reason });
    if (SUMMARY.test(clean(row[0])) || SUMMARY.test(label)) return say(`${where}: ${SUMMARY.test(label) ? label : clean(row[0])}, not a formulation`);
    const used = roles.flatMap((r, j) => ["Ignore", "Notes"].includes(r) ? [] : [j]);
    if (used.length && used.every(j => /^=\s*(AVERAGE|MEDIAN|SUM|MIN|MAX|STDEV)[.\w]*\(/i.test(String(made?.[i]?.[j] ?? "")))) return say(`${where}: a summary, not a formulation`);
    if (used.every(j => blank(row[j]))) return say(`${where}: empty`);
    const bad = used.find(j => !isNumber(row[j]) || (roles[j] === "Ingredient" && number(row[j]) < 0));
    if (bad !== undefined) say(`${where}${label ? `, ${label}` : ""}: ${heads[bad]} is ${blank(row[bad]) ? "blank" : isNumber(row[bad]) ? "below 0" : `"${clean(row[bad]).slice(0, 30)}"`}`);
  });
  return out;
}

const nice = v => { const k = 10 ** Math.floor(Math.log10(v)); return [1, 1.5, 2, 3, 5, 10].map(m => Number((m * k).toPrecision(3))).find(m => m >= v - 1e-9); };
const places = v => Math.min(3, (String(v).split(/[.e]/)[1] ?? "").length);

// The new Setup and Formulations. Lowest and Highest are what was used so far; goals are left for the person to choose.
export function content(form) {
  const t = table(form), out = new Set(form.left.map(l => l.row)), kept = t.rows.filter((_, i) => !out.has(i));
  const of = (...wanted) => form.roles.flatMap((r, i) => wanted.includes(r) ? [i] : []), variables = of("Ingredient", "Process setting"), measured = of("Measurement");
  if (variables.length < 2) throw new Error("Set at least two columns to Ingredient or Process setting.");
  if (!measured.length) throw new Error("Set at least one column to Measurement, such as a taste score.");
  if (!kept.length) throw new Error("No row has a number in every column. Set the columns with gaps to Ignore.");
  const names = new Map();
  for (const i of [...variables, ...measured]) {
    const h = t.heads[i];
    if (!h) throw new Error(`${form.flip ? `Row ${form.box.top + i + 1}` : `Column ${letter(form.box.left + i)}`} has no heading. Add one in your table, or choose Ignore for it.`);
    if (["round", "formulation", "total (g)", "score (out of 100)", "not scored", "notes"].includes(same(h))) throw new Error(`${h} is a name Food Optimizer uses itself. Rename it in your table, or choose Ignore for it.`);
    if (names.has(same(h))) throw new Error(`Two columns are headed ${h}. Choose Ignore for one.`);
    names.set(same(h), i);
  }
  const values = i => kept.map(r => number(r[i])), weighed = of("Ingredient");
  const unit = UNITS.find(u => weighed.filter(i => t.heads[i].toLowerCase().includes(u === "%" ? "%" : `(${u.toLowerCase()})`)).length * 2 > weighed.length) ?? "g";
  const added = weighed.filter(i => [unit, ""].includes(unitIn(t.heads[i])));
  const sums = kept.map(r => added.reduce((s, i) => s + number(r[i]), 0)), level = added.length > 1 && sums.every(s => Math.abs(s - sums[0]) < Math.min(.05, .01 * sums[0]));
  const scale = i => { const v = values(i), [lo, hi] = [Math.min(...v), Math.max(...v)]; return { min: lo < 0 ? -nice(-lo) : 0, max: hi <= 10 ? 10 : nice(hi) }; };
  // Notes: the trial's own name, then the comments.
  const label = form.roles.findIndex((r, i) => r === "Ignore" && kept.some(k => !blank(k[i]))), notes = form.roles.flatMap((r, i) => i === label || r === "Notes" ? [i] : []).sort((a, b) => (b === label) - (a === label));
  const measurements = measured.map(i => ({ name: t.heads[i], goal: "", target: null, share: null, ...scale(i) }));
  return {
    setup: { unit, size: level ? Number(sums[0] < 10 ? sums[0].toPrecision(3) : sums[0].toFixed(1)) : null, properties: [], limits: [], parts: [], measurements,
      ingredients: variables.map(i => ({ name: t.heads[i], type: form.roles[i], unit: unitIn(t.heads[i]) || (form.roles[i] === "Ingredient" ? unit : ""), low: Math.min(...values(i)), high: Math.max(...values(i)), calculation: "", properties: {} })) },
    rows: kept.map((r, n) => ({ number: n + 1, round: 0, note: notes.map(i => clean(r[i])).filter(Boolean).join("; "), amounts: Object.fromEntries(variables.map(i => [t.heads[i], number(r[i])])), scores: Object.fromEntries(measured.map(i => [t.heads[i], number(r[i])])) })),
    more: { imported: true }, places: Math.max(1, ...weighed.flatMap(i => values(i).map(places))),
  };
}

// ---- with Excel

function described(form) {
  const box = parseRange(form.range);
  if (!box || box.bottom - box.top < 1 || box.right - box.left < 1) return { ...form, heads: null, left: [], kept: 0 };
  const t = table({ ...form, box }), roles = form.roles?.length === t.heads.length ? form.roles : guessColumns(t), left = leftOut(t, roles, form.flip);
  return { ...form, box, heads: t.heads, roles, left, kept: t.rows.length - left.length };
}
export const look = ({ selected = false } = {}) => inExcel(async context => {
  const sheet = context.workbook.worksheets.getActiveWorksheet(), chosen = context.workbook.getSelectedRange();
  sheet.load("id, name");
  chosen.load("address, rowCount, columnCount");
  await context.sync();
  const grid = await valuesOf(context, sheet), all = sheet.getRange(`A1:${at(grid.length - 1, grid[0].length - 1)}`);
  all.load("formulas");
  await context.sync();
  const box = parseRange(chosen.address), found = (selected || (chosen.rowCount > 2 && chosen.columnCount > 1)) && box
    ? { range: `${at(box.top, box.left)}:${at(Math.min(box.bottom, grid.length - 1), Math.min(box.right, grid[0].length - 1))}`, flip: false } : findTable(grid);
  return described({ sheet: sheet.name, id: sheet.id, grid, formulas: all.formulas, range: found?.range ?? "", flip: found?.flip ?? false });
});
export async function change(form, { range, flip, role, to }) {
  if (range !== undefined) {
    const next = described({ ...form, range: range.trim().toUpperCase(), roles: null });
    if (!next.heads) throw new Error("Enter the cells of your table with its headings, like A3:I10.");
    return next;
  }
  if (flip !== undefined) return described({ ...form, flip, roles: null });
  return described({ ...form, roles: form.roles.map((r, i) => i === role ? to : r) });
}

// Colours are conditional formats of ours, so the sheet's own colours are still there underneath.
const OURS = '=ISTEXT("Food Optimizer")', KEY = "FoodOptimizerColours";
export const unpaint = () => inExcel(async context => {
  const marked = context.workbook.settings.getItemOrNullObject(KEY);
  marked.load("isNullObject, value");
  await context.sync();
  if (marked.isNullObject) return;
  const sheet = context.workbook.worksheets.getItemOrNullObject(marked.value);
  sheet.load("isNullObject");
  await context.sync();
  if (!sheet.isNullObject) {
    const rules = sheet.getRange().conditionalFormats;
    rules.load("items/type");
    await context.sync();
    const custom = rules.items.filter(r => r.type === "Custom");
    custom.forEach(r => r.custom.rule.load("formula"));
    await context.sync();
    for (const r of custom.filter(r => r.custom.rule.formula === OURS).reverse()) r.delete();      // last first: Excel finds them by position
  }
  marked.delete();
  await context.sync();
}, true);
export async function paint(form) {
  await unpaint();
  if (!form.heads) return;
  await inExcel(async context => {
    const sheet = context.workbook.worksheets.getItem(form.id), { box, flip } = form;
    const mark = address => { const rule = sheet.getRange(address).conditionalFormats.add("Custom"); rule.custom.rule.formula = OURS; return rule.custom.format; };
    context.workbook.settings.add(KEY, form.id);
    form.roles.forEach((role, i) => {
      if (COLOR[role]) mark(flip ? `${at(box.top + i, box.left)}:${at(box.top + i, box.right)}` : `${at(box.top, box.left + i)}:${at(box.bottom, box.left + i)}`).fill.color = COLOR[role];
    });
    for (const { row } of form.left.slice(0, 200)) {
      const n = (flip ? box.left : box.top) + 1 + row, look_ = mark(flip ? `${at(box.top, n)}:${at(box.bottom, n)}` : `${at(n, box.left)}:${at(n, box.right)}`);
      look_.fill.color = "#FFFFFF";
      look_.font.color = "#8A8A8A";
      look_.font.strikethrough = true;
    }
    await context.sync();
  }, true);
}
export { ROLES };
