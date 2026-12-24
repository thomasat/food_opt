// One sheet to take to the kitchen or lab: the newest Round, scaled, with what goes into each pre-mix.
import { PRINT, addSheet, asText, digits, findOurs, inExcel, keep, open } from "./book.js";
import { at, unitIn } from "./read.js";

// Decimals that keep every amount of a line within half a percent: 0.03 is no 0.0.
const enough = (amounts, places) => { let n = places; while (n < 4 && amounts.some(v => typeof v === "number" && Math.abs(Number(v.toFixed(n)) - v) > .005 * Math.abs(v))) n += 1; return n; };

export const makePrint = (seen, size) => inExcel(async context => {
  const book = await open(context), { record, on, setup, newest } = book, places = record.places ?? 1;
  const rows = book.rows.filter(r => r.round === newest && !r.notScored && Object.values(r.amounts).some(v => v !== null)), weighed = setup.ingredients.filter(i => i.type !== "Process setting"), settings = setup.ingredients.filter(i => i.type === "Process setting" && !i.apart), named = i => i.unit && !unitIn(i.name) ? `${i.name} (${i.unit})` : i.name;
  const unit = size && setup.unit === "%" ? "g" : setup.unit;       // a share is weighed out in g
  const old = await findOurs(context, record.print, ...PRINT);
  if (old && old.name === record.print.name) old.delete();         // a renamed one is being kept
  await context.sync();
  const sheet = await addSheet(context, `Round ${newest} to make`), total = r => weighed.reduce((t, i) => t + (r.amounts[i.name] ?? 0), 0), factor = r => size && total(r) ? size / total(r) : 1;
  const amount = (r, name, part = 1) => r.amounts[name] === null ? "" : Number((r.amounts[name] * factor(r) * part).toFixed(6));
  const grid = [[`Round ${newest} to make`, ...rows.map(() => "")], [size ? `${size} ${unit} of each` : "Amounts as planned", ...rows.map(() => "")], ["", ...rows.map(() => "")], [`Ingredient (${unit})`, ...rows.map(r => `Formulation ${r.number}`)]], indent = [], bold = [0, 3];
  for (const i of setup.ingredients.filter(i => !settings.includes(i))) {   // one in mL is weighed out too, though not added up
    grid.push([i.apart ? named(i) : i.name, ...rows.map(r => amount(r, i.name))]);
    for (const p of setup.parts.filter(p => p.of === i.name)) { indent.push(grid.length); grid.push([`    ${p.name}`, ...rows.map(r => p.percent === null ? "" : amount(r, i.name, p.percent / 100))]); }
  }
  bold.push(grid.length);
  grid.push(["Total", ...rows.map(r => Number((total(r) * factor(r)).toFixed(6)))]);
  const weights = [4, grid.length - 1];
  if (settings.length) {
    grid.push(["", ...rows.map(() => "")]);
    bold.push(grid.length);
    grid.push(["Process settings", ...rows.map(() => "")]);
    for (const s of settings) grid.push([named(s), ...rows.map(r => r.amounts[s.name] ?? "")]);
  }
  const scores = setup.measurements.filter(m => !m.property), first = grid.length + 2, wide = rows.length;
  grid.push(["", ...rows.map(() => "")]);
  bold.push(grid.length);
  grid.push(["Scores", ...rows.map(() => "")], ...scores.map(m => [`${m.name} (${m.min} to ${m.max})`, ...rows.map(r => r.scores[m.name] ?? "")]), ["Notes", ...rows.map(() => "")]);
  sheet.getRange(`A1:${at(grid.length - 1, wide)}`).values = grid.map(r => r.map(asText));
  for (let r = weights[0]; r <= weights[1]; r++) sheet.getRange(`B${r + 1}:${at(r, wide)}`).numberFormat = digits(enough(grid[r].slice(1), places));
  for (const r of bold) sheet.getRange(`${at(r, 0)}:${at(r, wide)}`).format.font.bold = true;
  for (const r of indent) sheet.getRange(`${at(r, 0)}:${at(r, wide)}`).format.font.color = "#616161";
  sheet.getRange(`B4:${at(grid.length - 1, wide)}`).format.horizontalAlignment = "Right";
  const write = sheet.getRange(`B${first + 1}:${at(grid.length - 1, wide)}`).format;                // room for a pen
  for (const edge of ["EdgeTop", "EdgeBottom", "EdgeLeft", "EdgeRight", "InsideHorizontal", "InsideVertical"]) Object.assign(write.borders.getItem(edge), { style: "Continuous", color: "#A6A6A6" });
  sheet.getRange(`A${first + 1}:${at(grid.length - 1, 0)}`).format.rowHeight = 24;
  sheet.getRange(`A${grid.length}`).format.rowHeight = 72;
  sheet.getRange(`A${first + 1}:${at(grid.length - 1, 0)}`).format.verticalAlignment = "Center";
  sheet.getRange("A:A").format.columnWidth = 170;
  sheet.getRange(`B1:${at(0, wide)}`).format.columnWidth = 92;
  sheet.pageLayout.orientation = wide > 5 ? "Landscape" : "Portrait";
  sheet.pageLayout.zoom = { horizontalFitToPages: 1 };
  sheet.activate();
  sheet.getRange("A1").select();
  record.print = { id: sheet.id, name: sheet.name, round: newest };
  keep(on.hidden, record);
  await context.sync();
  return record.print;
}, true);
