// The Review sheet: three ordinary Excel charts, and the numbers behind them. Changes only when asked for.
import { REVIEW, addSheet, asText, findOurs, inExcel, keep, open } from "./book.js";
import { at, letter } from "./read.js";

const NAMES = ["Best so far", "Against targets", "Amounts"], BLUE = "#1F6FD6", INK = "#242424", GRAY = "#9A9A9A", HEAD = 48, FAR = 26;      // the numbers start in row 48; chart positions in column AA
const short = v => Number(Number(v).toFixed(2));

function figures(book, scores) {
  const row = n => book.rows.find(r => r.number === n), known = scores.filter(([n]) => row(n)), order = [...known].sort((a, b) => a[0] - b[0]), top = [...known].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([n]) => row(n));
  let run = -Infinity;
  const all = order.map(([n, v]) => [n, row(n).round || row(n).label || "Past", v, run = Math.max(run, v)]), weighed = book.setup.ingredients.filter(i => i.type !== "Process setting");
  const average = (r, p) => weighed.reduce((t, i) => t + i.properties[p] * r.amounts[i.name], 0) / weighed.reduce((t, i) => t + r.amounts[i.name], 0);
  const measured = book.setup.measurements.map(m => ({ name: m.name, low: m.min, high: m.max, target: m.goal === "Target" ? m.target : null, goal: m.goal, values: [m.property ? average(top[0], m.name) : top[0].scores[m.name]] }));
  const amounts = book.setup.ingredients.map(i => {
    const values = top.map(r => r.amounts[i.name]), seen = i.calculation ? book.rows.map(r => r.amounts[i.name]).filter(v => v !== null) : [];
    return { name: i.name, low: Math.min(i.low ?? Infinity, ...seen, ...values), high: Math.max(i.high ?? -Infinity, ...seen, ...values), values };
  });
  return { all, best: Math.max(...order.map(o => o[1])), top, measured, amounts };
}
// Where a value sits between the ends of its own line, 0 to 1.
const part = (line, v) => v === null || v === undefined ? "" : line.high > line.low ? Math.min(1, Math.max(0, (v - line.low) / (line.high - line.low))) : .5;

export const makeReview = (seen, scores) => inExcel(async context => {
  const book = await open(context), { record, on } = book, f = figures(book, scores);
  let sheet = await findOurs(context, record.review, ...REVIEW);
  if (!sheet) sheet = await addSheet(context, "Review");
  const charts = NAMES.map(n => sheet.charts.getItemOrNullObject(n));
  charts.forEach(c => c.load("isNullObject"));
  await context.sync();

  const put = (row, column, grid) => { const r = sheet.getRange(`${at(row, column)}:${at(row + grid.length - 1, column + grid[0].length - 1)}`); r.values = grid.map(row => row.map(asText)); return r; };
  const newest = Math.max(0, ...f.all.map(r => typeof r[1] === "number" ? r[1] : 0)), first = HEAD + 1, rows = f.all.length;
  sheet.showGridlines = false;
  put(0, 0, [["Review"], [`${newest ? `As of Round ${newest}` : "Past formulations"}. Score is out of 100.`]]);
  sheet.getRange("A1").format.font.bold = true;
  sheet.getRange("A1").format.font.size = 14;
  sheet.getRange("A2").format.font.color = "#616161";
  sheet.getRange(`A${HEAD}:R${HEAD + 1000}`).clear("Contents");
  sheet.getRange(`${letter(FAR)}${HEAD}:${letter(FAR + 14)}${HEAD + 1000}`).clear("Contents");
  const heads = (column, names) => { const r = put(HEAD - 1, column, [names]); r.format.font.bold = true; r.format.horizontalAlignment = "Right"; sheet.getRange(at(HEAD - 1, column)).format.horizontalAlignment = "Left"; };
  heads(0, ["Formulation", "Round", "Score", "Best so far", "Best"]);
  put(HEAD, 0, f.all.map(r => [...r, f.best - r[2] < 1e-6 ? r[2] : ""]));
  sheet.getRange(`C${first}:E${first + rows - 1}`).numberFormat = "0.0";
  sheet.getRange(`A${first}:A${first + rows - 1}`).format.horizontalAlignment = "Left";
  heads(6, ["Measurement", "Lowest", "Highest", "Target", `Formulation ${f.top[0].number}`]);
  put(HEAD, 6, f.measured.map(m => [m.name, m.low, m.high, m.target ?? (m.goal === "Lower is better" ? "Lower" : "Higher"), short(m.values[0])]));
  sheet.getRange(`J${first}:J${first + f.measured.length - 1}`).format.horizontalAlignment = "Right";
  heads(12, ["Ingredient", "Lowest", "Highest", ...f.top.map(r => `Formulation ${r.number}`)]);
  put(HEAD, 12, f.amounts.map(a => [a.name, short(a.low), short(a.high), ...a.values.map(short)]));
  sheet.getRange("A:F").format.columnWidth = 78;
  sheet.getRange("G:G").format.columnWidth = sheet.getRange("M:M").format.columnWidth = 120;
  sheet.getRange("K:K").format.columnWidth = sheet.getRange("P:R").format.columnWidth = 96;

  // Positions for the two charts of lines, out of the way to the right.
  const place = (column, lines, more) => {
    const n = lines.length, y = i => n - i;
    put(HEAD - 1, column, [["Chart position", "Line", ...more.map(m => m[0])]]);
    put(HEAD, column, lines.map((l, i) => ["", y(i), ...more.map(m => m[1](l))]));
    put(HEAD + n, column, lines.flatMap((_, i) => [[0, y(i)], [1, y(i)], ["", ""]]));                  // the lines themselves, with gaps
    return { ys: `${letter(column + 1)}${first}:${letter(column + 1)}${first + n - 1}`, xs: k => `${letter(column + 2 + k)}${first}:${letter(column + 2 + k)}${first + n - 1}`,
      line: k => `${letter(column + k)}${first + n}:${letter(column + k)}${first + 4 * n - 1}`, n };
  };
  const p2 = place(FAR, f.measured, [["Target", m => part(m, m.target)], ["Best", m => part(m, m.values[0])]]);
  const p3 = place(FAR + 6, f.amounts, f.top.map((r, k) => [`Formulation ${r.number}`, a => part(a, a.values[k])]));
  sheet.getRange(`${letter(FAR)}${HEAD}:${letter(FAR + 12)}${HEAD + 200}`).format.font.color = "#A0A0A0";

  scored(sheet, charts[0], first, rows, f);
  const shape = [f.measured.length, f.measured.some(m => m.target !== null), f.amounts.length, f.top.length].join(), same = record.review?.shape === shape;
  lines(sheet, charts[1], same, NAMES[1], `Formulation ${f.top[0].number} against its targets`, ["A24", "F45"], f.measured, p2, [[`Formulation ${f.top[0].number}`, p2.xs(1), DOTS[0]], ...(f.measured.some(m => m.target !== null) ? [["Target", p2.xs(0), DOTS[3]]] : [])]);
  lines(sheet, charts[2], same, NAMES[2], f.top.length > 1 ? `Amounts in the ${f.top.length} best formulations` : "Amounts in the best formulation", ["G24", "L45"], f.amounts, p3, f.top.map((r, k) => [`Formulation ${r.number}`, p3.xs(k), DOTS[k]]));

  sheet.activate();
  sheet.getRange("A1").select();
  record.review = { id: sheet.id, name: sheet.name, shape };
  keep(on.hidden, record);
  await context.sync();
}, true);

const DOTS = [["Circle", BLUE, BLUE, 10], ["Square", "#FFFFFF", INK, 8], ["Triangle", "#FFFFFF", INK, 9], ["Diamond", INK, INK, 9]];
function dots(series, [style, inside, edge, size]) {
  series.format.line.lineStyle = "None";
  series.markerStyle = style;
  series.markerSize = size;
  series.markerBackgroundColor = inside;
  series.markerForegroundColor = edge;
}
// Existing charts only get new numbers, so people's own styling stays.
function scored(sheet, old, first, rows, f) {
  const last = first + rows - 1, isNew = old.isNullObject, chart = isNew ? sheet.charts.add("Line", sheet.getRange(`C${HEAD}:E${last}`), "Columns") : old;
  [..."CDE"].forEach((c, i) => {
    const series = chart.series.getItemAt(i);
    if (!isNew) series.setValues(sheet.getRange(`${c}${first}:${c}${last}`));
    series.setXAxisValues(sheet.getRange(`A${first}:A${last}`));
  });
  const lowest = Math.min(...f.all.map(r => r[2])), step = f.best - lowest > 40 ? 20 : f.best - lowest > 20 ? 10 : 5;
  chart.axes.valueAxis.minimum = Math.min(step * Math.floor(lowest / step), 95);
  chart.axes.valueAxis.maximum = f.best > 98.5 ? 101 : 100;         // room for the best one's dot
  if (!isNew) return;
  chart.name = NAMES[0];
  chart.title.text = "Best so far";
  chart.title.format.font.size = 12;
  chart.setPosition("A4", "L22");
  chart.legend.position = "Top";
  chart.axes.valueAxis.title.text = "Score, out of 100";
  chart.axes.valueAxis.majorUnit = step;
  chart.axes.valueAxis.numberFormat = "0";
  chart.axes.valueAxis.majorGridlines.format.line.color = "#E6E6E6";
  chart.axes.categoryAxis.title.text = "Formulation";
  const [each, soFar, best] = [0, 1, 2].map(i => chart.series.getItemAt(i));
  dots(each, ["Circle", GRAY, GRAY, 8]);
  dots(best, DOTS[0]);
  soFar.format.line.color = INK;
  soFar.format.line.weight = 2;
  soFar.markerStyle = "None";
  best.hasDataLabels = true;
  best.dataLabels.position = "Top";
  best.dataLabels.format.font.bold = true;
}
// One line per measurement or ingredient, each on its own scale, with its name and ends written beside it.
function lines(sheet, old, same, name, title, [from, to], items, p, marks) {
  const range = a => sheet.getRange(a), labels = base => items.forEach((l, i) => [[`${l.name}   ${short(l.low)}`, "Left"], [`${short(l.high)}`, "Right"]].forEach(([text, position], k) => {
    const label = base.points.getItemAt(3 * i + k).dataLabel;
    label.text = text;
    label.position = position;
  }));
  if (!old.isNullObject && same) {                                // the same cells hold the new numbers; only the words change
    labels(old.series.getItemAt(0));
    marks.forEach(([label], k) => { old.series.getItemAt(k + 1).name = label; });
    old.title.text = title;
    return;
  }
  if (!old.isNullObject) old.delete();                            // another number of lines or marks: draw it again
  const chart = sheet.charts.add("XYScatterLinesNoMarkers", range(p.line(1)), "Columns");
  chart.name = name;
  chart.title.text = title;
  chart.title.format.font.size = 12;
  chart.setPosition(from, to);
  const base = chart.series.getItemAt(0);
  base.name = "Lowest to highest";
  base.setXAxisValues(range(p.line(0)));
  base.setValues(range(p.line(1)));
  base.format.line.color = "#C8C8C8";
  base.format.line.weight = 2;
  base.markerStyle = "None";
  base.hasDataLabels = true;
  base.dataLabels.format.font.color = "#616161";
  labels(base);
  for (const [label, xs, look] of marks) {
    const series = chart.series.add(label);
    series.setXAxisValues(range(xs));
    series.setValues(range(p.ys));
    dots(series, look);
  }
  const { valueAxis, categoryAxis } = chart.axes;
  categoryAxis.minimum = -.75;
  categoryAxis.maximum = 1.2;
  valueAxis.minimum = .4;
  valueAxis.maximum = p.n + .6;
  valueAxis.majorGridlines.visible = categoryAxis.majorGridlines.visible = false;
  valueAxis.visible = categoryAxis.visible = false;
  chart.legend.position = "Top";
}
