// What the two sheets say. Values in, project out; nothing here talks to Excel.
// Columns are found by heading and rows by formulation number, so sorting and moving change nothing.
const TYPES = ["Ingredient", "Pre-mix", "Process setting"];      // the column Type, in projects made earlier
// A name that is probably a time, a temperature or a speed: those are not weighed.
const SETTING = /\b(time|temp|temperature|speed|rpm|minutes|mins|seconds|secs|hours?|pressure|humidity|power)\b|°|\((min|s|sec|h|hr|bar|c|f)\)/i;
export const GOALS = ["Higher is better", "Lower is better", "Target"];
const CLOSER = "Closer to target is better";                    // how Setup says the last one; "Target" in projects made earlier
export const shownGoal = goal => goal === "Target" ? CLOSER : goal;
export const TITLES = { size: "Default batch size (g)", total: "Total (g)", score: "Score (out of 100)", notScored: "Not scored", notes: "Notes" };
export const UNITS = ["g", "%", "kg", "mg", "oz", "lb", "mL", "L"];
const SPOONS = /^(cups?|tbsp|tsp|parts?|fl\.? ?oz|dl|cl)$/i;       // amounts too, though nothing is known about them
const APPLIED = /^(s|secs?|seconds?|min|mins|minutes?|h|hrs?|hours?|days?|(°|deg(rees)?) ?[cf]?|c|f|celsius|fahrenheit|rpm|bar|mbar|psi|k?pa|ph|hz|k?w|mm|cm)$/i;       // never an amount
const WORDS = { gram: "g", grams: "g", milligram: "mg", milligrams: "mg", liter: "L", liters: "L", litre: "L", litres: "L", percent: "%", percentage: "%", kilogram: "kg", kilograms: "kg", ounce: "oz", ounces: "oz", pound: "lb", pounds: "lb", lbs: "lb", milliliters: "mL", millilitres: "mL" };
// People may use any unit; the usual ones are written one way.
const unitOf = v => UNITS.find(u => same(u) === same(v)) ?? WORDS[same(v)] ?? String(v ?? "").trim();
const isAmount = u => UNITS.includes(u) || SPOONS.test(u);
// The unit in a name such as "Bake time (min)", or "".
export const unitIn = name => { const u = unitOf(/\(([^()]+)\)\s*$/.exec(name)?.[1]); return isAmount(u) || APPLIED.test(u) ? u : ""; };
// The unit is part of two headings on the sheets. In here they always go by the names in TITLES.
export const inUnit = (title, unit) => title.replace("(g)", `(${unit})`);
const OURS = ["Round", "Formulation", TITLES.total, TITLES.score, TITLES.notScored, TITLES.notes];

export const same = v => String(v ?? "").trim().replace(/\s+/g, " ").toLowerCase();
export const blank = v => same(v) === "";
export const letter = c => (c >= 26 ? letter(Math.floor(c / 26) - 1) : "") + String.fromCharCode(65 + c % 26);
export const at = (row, column) => `${letter(column)}${row + 1}`;
const show = v => typeof v === "boolean" ? String(v).toUpperCase() : String(v).trim();

// Excel's own number, or a number that arrived as text: 50.5 or 50,5. null when blank, NaN when it is something else.
export function number(v) {
  if (typeof v === "number") return v;
  if (blank(v)) return null;
  const text = show(v).replace("−", "-");
  if (/^[-+]?[1-9]\d{0,2},\d{3}$/.test(text)) return NaN;          // 1,234 can mean two things
  return /^[-+]?\d+([.,]\d+)?$/.test(text) ? Number(text.replace(",", ".")) : NaN;
}
const ticked = v => v === true || (typeof v === "number" ? v !== 0 : /^(true|x|yes|y|✓|✔)$/i.test(String(v ?? "").trim()));

// The row that holds most of these headings, or -1.
const headingRow = (grid, wanted, must) => {
  let best = -1, most = 0;
  grid.slice(0, 200).forEach((row, i) => {
    const found = new Set(row.map(same).filter(h => wanted.includes(h)));
    if (must.some(m => found.has(m)) && found.size > most) [best, most] = [i, found.size];
  });
  return best;
};

export function read(setupGrid, formsGrid, record, sheets) {
  const problems = [];
  const say = (sheet, row, column, message, more = {}) => {
    if (!problems.length) problems.push({ message, sheet: sheets[sheet], cell: at(row, column), ...more });
  };
  const setup = readSetup(setupGrid, (...a) => say("setup", ...a), sheets.setup, record);
  if (!setup) return { setup: null, rows: [], problems, own: [], toAdd: [], emptied: [], blanks: [], unnumbered: [], asks: false, next: record.next ?? 1 };
  const forms = readForms(formsGrid, setup, record, (...a) => say("forms", ...a), sheets.forms);
  return { setup, ...forms, problems };
}

function readSetup(grid, say, sheet, record) {
  const wanted = ["name", "type", "lowest", "highest", "calculation", "measurement", "scoring", "target value", "goal", "target"];
  const top = headingRow(grid, wanted, ["name", "lowest", "highest"]);
  if (top < 0) return void say(0, 0, `The heading Name is missing on ${sheet}. Type it back, or use Undo.`);
  const heads = grid[top].map(same), set = heads.indexOf("setting"), beside = h => set < 0 ? -1 : heads.indexOf(same(h), set);
  // Process settings have a Lowest and Highest of their own, to the right of Setting.
  const own = { setLow: beside("Lowest"), setHigh: beside("Highest") }, col = h => heads.findIndex((x, i) => x === same(h) && i !== own.setLow && i !== own.setHigh);
  if (set >= 0) for (const [k, h] of [["setLow", "Lowest"], ["setHigh", "Highest"]]) if (own[k] < 0) return void say(top, set, `The heading ${h} is missing next to Setting on ${sheet}. Type it back, or use Undo.`);
  // Projects made earlier say Goal and Target.
  const either = (h, was) => col(h) < 0 && col(was) >= 0 ? was : h, targetHead = either("Target value", "Target"), scoring = either("Scoring", "Goal");
  for (const h of ["Name", "Lowest", "Highest", "Measurement", col(scoring) < 0 && targetHead === "Target" ? "Goal" : scoring])
    if (col(h) < 0) return void say(top, 0, `The heading ${h} is missing on ${sheet}. Type it back, or use Undo.`);
  const c = { set, ...own, name: col("Name"), type: col("Type"), unit: -1, low: col("Lowest"), high: col("Highest"), calculation: col("Calculation"),
    measurement: col("Measurement"), goal: col(scoring), target: col(targetHead), share: col("Share of score"), min: col("Scale minimum"), max: col("Scale maximum"),
    on: col("Limit on"), least: col("At least"), most: col("At most"), mix: col("Pre-mix"), part: col("Part"), percent: col("Composition (%)") };
  const cell = (r, k) => k < 0 ? "" : grid[r]?.[k] ?? "";
  // A number, or null after saying what is wrong with it.
  const num = (r, k, what) => {
    const v = number(cell(r, k));
    if (Number.isNaN(v)) { say(r, k, `${what} is "${show(cell(r, k))}". Enter only a number.`); return null; }
    return v;
  };

  // Properties are the other headings joined to the ingredients table.
  const known = new Set([c.name, c.type, c.low, c.high, c.calculation]);
  let from = c.name, to = c.name;
  const other = new Set(Object.values(c).filter(k => k >= 0 && !known.has(k)));       // where another table begins
  while (from > 0 && heads[from - 1] && !other.has(from - 1)) from -= 1;
  while (heads[to + 1] && !other.has(to + 1)) to += 1;
  const others = [];
  for (let k = from; k <= to; k++) if (heads[k] === "unit" && c.unit < 0) c.unit = k; else if (!known.has(k)) others.push([String(grid[top][k]).trim(), k]);

  let size = null, sizeAt = null;
  for (let r = 0; r < grid.length; r++) {
    const k = grid[r].findIndex(v => /^default batch size( \(.+\))?$/.test(same(v)));
    if (k >= 0) { sizeAt = [r, k + 1]; size = num(r, k + 1, "Default batch size"); if (size !== null && size <= 0) say(r, k + 1, "Default batch size must be above 0."); break; }
  }

  // The rows of one table. After an empty row, a line with only its first cell filled is a note.
  const table = columns => {
    const rows = [], used = columns.filter(k => k >= 0);
    let gap = false, free = null;
    for (let r = top + 1; r < Math.max(grid.length, top + 2); r++) {
      const filled = used.filter(k => !blank(cell(r, k)));
      if (!filled.length) { free ??= r; gap = true; }
      else if (!(gap && filled.length === 1)) rows.push(r);
    }
    return { rows, free: free ?? grid.length };
  };

  const list = table([c.name, c.low, c.high, c.calculation, ...others.map(o => o[1])]);
  const named = list.rows.filter(r => !blank(cell(r, c.name)));
  // What the amounts are in: the unit most rows have, of those that are amounts. That is what gets added up.
  const units = (named.length ? named : [top + 1]).map(r => unitOf(cell(r, c.unit))).filter(u => u && !APPLIED.test(u)), sure = units.filter(isAmount), votes = sure.length ? sure : units;
  const count = u => votes.filter(x => same(x) === same(u)).length;
  let unit = votes.reduce((best, u) => count(u) > count(best) ? u : best, votes[0]) ?? record.unit ?? "g";
  if (c.unit < 0) for (let r = 0; r < top; r++) {                // one for everything, in projects made earlier
    const k = grid[r].findIndex(v => same(v) === "unit");
    if (k >= 0) { unit = unitOf(cell(r, k + 1)) || unit; break; }
  }
  if (!named.length) say(top + 1, c.name, "Enter your first ingredient");
  const seen = new Map();                   // every name, so that no two are confused
  const claim = (r, k, name, kind) => {
    const key = same(name), had = seen.get(key);
    if (OURS.some(o => same(o) === key)) say(r, k, `${name} is a name Food Optimizer uses itself. Choose another.`);
    else if (had?.kind === kind) say(r, k, `${had.name} is entered twice. Rename or remove one.`);
    else if (had) say(r, k, `${had.name} is both ${had.kind} and ${kind}. Rename one.`);
    else seen.set(key, { name, kind });
  };
  const ingredients = [], settings = table([c.set, c.setLow, c.setHigh]);
  const add = (r, k, type, calculation = "") => {
    const name = String(cell(r, k.name)).trim();
    if (!name) { say(r, k.name, "This row has no name. Enter one, or clear the row."); return; }
    let own = k.name === c.name && c.unit >= 0 ? unitOf(cell(r, c.unit)) || unitIn(name) : type === "Process setting" ? unitIn(name) : unit;
    const bare = !own && !type;                                  // no unit yet: the others' one, unless it is a time or so
    if (bare) {
      if (SETTING.test(name) || (record.settings ?? []).some(n => same(n) === same(name))) { say(r, c.unit, `${name}: enter a Unit, such as ${/temp|oven(?!.*time)|°/i.test(name) ? "°C" : /speed|rpm/i.test(name) ? "rpm" : "min"}`); type = "Process setting"; }
      else own = unit;
    }
    const setting = type === "Process setting" || same(own) !== same(unit), apart = !type && setting && isAmount(own) && !SETTING.test(name);
    if (setting && !type && calculation) say(r, c.calculation, `${name} is in ${own}, so it can’t have a calculation. ${apart ? `Enter it in ${unit}, or clear` : "Clear"} the calculation.`);
    claim(r, k.name, name, setting ? "a process setting" : "an ingredient");
    const low = num(r, k.low, `${name}: Lowest`), high = num(r, k.high, `${name}: Highest`);
    if (!calculation) {
      if (low === null) say(r, k.low, `${name}: enter Lowest`);
      if (high === null) say(r, k.high, `${name}: enter Highest`);
    }
    if (low !== null && low < 0 && (!setting || apart)) say(r, k.low, `${name}: Lowest is below 0. Enter 0 or more.`);
    if (low !== null && high !== null && low > high) say(r, k.low, `${name}: Lowest ${low} is above Highest ${high}. Change one.`);
    ingredients.push({ name, type: setting ? "Process setting" : TYPES[0], unit: own, ...(apart ? { apart } : {}), low, high, calculation: setting ? "" : calculation, properties: {}, line: r, columns: k });
  };
  for (const r of list.rows) {
    const type = TYPES.find(t => same(t) === same(cell(r, c.type))) ?? (blank(cell(r, c.type)) ? c.unit < 0 ? TYPES[0] : "" : null);
    if (type === null) say(r, c.type, `${String(cell(r, c.name)).trim()}: "${show(cell(r, c.type))}" is not a Type. Choose one from the list.`);
    add(r, { name: c.name, low: c.low, high: c.high }, type, type === "Process setting" ? "" : String(cell(r, c.calculation)).trim());
  }
  for (const r of settings.rows) add(r, { name: c.set, low: c.setLow, high: c.setHigh }, "Process setting");
  if (ingredients.length === 1) say(list.free, c.name, "Enter a second ingredient");
  const weighed = ingredients.filter(i => i.type !== "Process setting"), odd = ingredients.filter(i => i.apart);
  for (const i of weighed) for (const o of odd)
    if (same(i.calculation).includes(same(o.name)) && !weighed.some(w => same(w.name).includes(same(o.name)))) say(i.line, c.calculation, `${o.name} is in ${o.unit}, so ${i.name} can’t be worked out from it. Enter ${o.name} in ${unit}.`);

  const goals = table([c.measurement, c.goal, c.target, c.share, c.min, c.max]);
  if (!goals.rows.some(r => !blank(cell(r, c.measurement)))) say(top + 1, c.measurement, "Enter your first measurement");
  const asProperty = new Set(goals.rows.map(r => same(cell(r, c.measurement))));
  for (const r of table([c.on, c.least, c.most]).rows) asProperty.add(same(cell(r, c.on)));
  // A column of words joined to the table, such as Supplier, is the user's own.
  const properties = others.filter(([name, k]) => asProperty.has(same(name)) || weighed.some(i => typeof number(cell(i.line, k)) === "number" && !Number.isNaN(number(cell(i.line, k)))));
  for (const [name, k] of properties) {
    claim(top, k, name, "a property");
    for (const i of weighed) { const v = number(cell(i.line, k)); i.properties[name] = Number.isNaN(v) ? null : v; }
  }
  const needs = (name, k) => { for (const i of weighed) {
    if (blank(cell(i.line, k))) say(i.line, k, `Enter ${name} for ${i.name}. A limit or score uses it.`);
    else num(i.line, k, `${i.name}: ${name}`);
  } };

  // Typed, but without any effect: said, and never in the way.
  let unused = null;
  const idle = (r, k, message) => { unused ??= { message, cell: at(r, k) }; };
  const measurements = [];
  for (const r of goals.rows) {
    const name = String(cell(r, c.measurement)).trim();
    if (!name) { say(r, c.measurement, "This row has no name. Enter one, or clear the row."); continue; }
    const property = properties.find(p => same(p[0]) === same(name));
    const gone = !property && (record.worked ?? []).some(p => same(p) === same(name));       // not something to score by hand, all of a sudden
    if (gone) say(r, c.measurement, `${name} is scored, but its column is no longer on Setup. Add it back, or clear this row.`);
    if (measurements.some(m => same(m.name) === same(name))) say(r, c.measurement, `${name} is entered twice. Rename or remove one.`);
    else if (!property) claim(r, c.measurement, name, "a measurement");
    const goal = GOALS.find(g => [g, shownGoal(g)].some(x => same(x) === same(cell(r, c.goal)))) ?? "";
    if (!goal) say(r, c.goal, `${name}: choose how it’s scored`);
    const scale = [["min", "Scale minimum", 0], ["max", "Scale maximum", 10]].map(([k, what, usual]) => {
      const v = num(r, c[k], `${name}: ${what}`);
      return v ?? usual;
    });
    const [min, max] = scale;
    if (min >= max) say(r, c.min, `${name}: Scale minimum must be below Scale maximum. Change one.`);
    const target = goal === "Target" ? num(r, c.target, `${name}: ${targetHead}`) : null;
    const extra = goal && goal !== "Target" ? number(cell(r, c.target)) : null;
    if (typeof extra === "number" && !Number.isNaN(extra)) idle(r, c.target, `${name}: ${targetHead} isn’t used with ${goal}. To aim for ${extra}, choose ${scoring === "Goal" ? "Target" : CLOSER}.`);
    if (goal === "Target" && target === null) say(r, c.target, `${name}: enter a ${targetHead}`);
    if (target !== null && (target < min || target > max)) say(r, c.target, `${name}: ${targetHead} ${target} is outside the scale, ${min} to ${max}. Change the ${targetHead} or the scale.`);
    const share = num(r, c.share, `${name}: Share of score`);
    if (share !== null && share <= 0) say(r, c.share, `${name}: Share of score must be above 0, or blank.`);
    if (property) {
      needs(...property);
      for (const [k, what] of [["min", "Scale minimum"], ["max", "Scale maximum"]]) if (blank(cell(r, c[k]))) say(r, c[k], `${name}: enter ${what}`, { kind: "scale", name });
    }
    measurements.push({ name: property?.[0] ?? name, goal, target, share, min, max, property: Boolean(property) || gone, line: r });
  }

  const shares = measurements.filter(m => m.share !== null).reduce((t, m) => t + m.share, 0), unshared = measurements.find(m => m.share === null);
  if (measurements.length && !unshared && Math.abs(shares - 100) > .5) idle(measurements.at(-1).line, c.share, `The shares of the score add up to ${Number(shares.toFixed(1))}, not 100. They’ll be scaled to fit.`);
  if (unshared && shares >= 100) say(unshared.line, c.share, `${unshared.name}: the other shares already add up to 100. Lower one, or enter a share here.`);

  const limits = [];
  for (const r of table([c.on, c.least, c.most]).rows) {
    const text = String(cell(r, c.on)).trim(), property = properties.find(p => same(p[0]) === same(text));
    if (!text) { say(r, c.on, "This limit is on nothing yet. Enter an ingredient, such as Flour, or clear the row."); continue; }
    let on = null;
    if (property) needs(...property);
    else if (same(text) === "all ingredients") on = weighed.map(i => i.name);
    else {
      const found = namesIn(text, weighed.map(i => i.name)), other = found.unknown && odd.find(i => same(i.name) === same(found.unknown));
      if (other) { say(r, c.on, `${other.name} is in ${other.unit}, so it can’t be in a limit${same(text) === same(other.name) ? "" : ` with ${namesIn(text, ingredients.map(i => i.name)).names?.filter(n => n !== other.name).join(" + ") || "others"}`}. Enter it in ${unit}, or clear this row.`); continue; }
      if (found.unknown && weighed.some(i => same(found.unknown).includes(same(i.name)))) { say(r, c.on, `This limit is on "${found.unknown}". Put + between the names.`); continue; }
      if (found.unknown) { say(r, c.on, `"${found.unknown}" is not an ingredient or a column on Setup. Correct it, or clear this row.`); continue; }
      on = found.names;
    }
    const low = num(r, c.least, `Limit on ${text}: At least`), high = num(r, c.most, `Limit on ${text}: At most`);
    if (low === null && high === null) say(r, c.least, `Limit on ${text}: enter At least, At most or both.`);
    if (low !== null && high !== null && low > high) say(r, c.least, `Limit on ${text}: At least ${low} is above At most ${high}. Change one.`);
    limits.push({ text, on, property: property?.[0] ?? null, low, high, line: r });
  }

  // Only for the record and for print: whatever is wrong here is mentioned, and holds nothing up.
  const parts = [];
  let partsNote = null;
  const note = (r, k, message) => { partsNote ??= { message, cell: at(r, k) }; };
  for (const r of table([c.mix, c.part, c.percent]).rows) {
    const text = String(cell(r, c.mix)).trim(), name = String(cell(r, c.part)).trim(), mix = [...weighed, ...odd].find(i => same(i.name) === same(text)), percent = number(cell(r, c.percent));
    if (!text) note(r, c.mix, `Pre-mix parts: enter which pre-mix ${name || "this"} is in.`);
    else if (!mix) note(r, c.mix, `Pre-mix parts: ${text} is not an ingredient on ${sheet}.`);
    else if (name) {
      if (Number.isNaN(percent)) note(r, c.percent, `Pre-mix parts: enter a number for ${name}, or leave it blank.`);
      parts.push({ of: mix.name, name, percent: Number.isNaN(percent) ? null : percent, line: r });
    }
  }
  for (const of of new Set(parts.map(p => p.of))) {
    const mine = parts.filter(p => p.of === of), sum = mine.reduce((t, p) => t + p.percent, 0), was = (record.mixes ?? {})[of];
    if (mine.every(p => p.percent !== null) && Math.abs(sum - 100) > .05) note(mine.at(-1).line, c.percent, `The parts of ${of} add up to ${Number(sum.toFixed(1))} %, not 100 %.`);
    if (was && (was.length !== mine.length || was.some(([name, percent]) => { const p = mine.find(p => same(p.name) === same(name)); return !p || (percent !== null && p.percent !== null && p.percent !== percent); })))
      note(mine[0].line, c.mix, `You changed what is in ${of}. For a new blend, add a new ingredient instead.`);
  }
  // The batch size is optional, unless a calculation works from it.
  const fills = i => /^=?\s*(fill to total|rest)$/i.test(i.calculation ?? ""), ranged = weighed.find(i => i.calculation && !fills(i) && (i.low !== null || i.high !== null)), needsSize = weighed.find(i => fills(i) || /\bbatch size\b/i.test(i.calculation ?? "")) ?? null;
  if (needsSize && size === null && sizeAt) say(...sizeAt, fills(needsSize) ? `Enter a Default batch size for ${needsSize.name} to fill up to.` : `Enter a Default batch size. ${needsSize.name} is worked out from it.`);
  if (ranged) idle(ranged.line, ranged.low !== null ? c.low : c.high, `${ranged.name} has a calculation, so its Lowest and Highest aren’t used.`);
  // Whether anything on Setup is still yellow.
  const empty = (r, k) => blank(cell(r, k)), costs = others.filter(([name, k]) => properties.some(p => p[1] === k) || weighed.every(i => empty(i.line, k)));
  const yellow = named.length < 2 || !measurements.length || ingredients.some(i => !i.unit && i.columns.name === c.name && c.unit >= 0 || (!i.calculation && (empty(i.line, i.columns.low) || empty(i.line, i.columns.high))) || (i.type !== "Process setting" && costs.some(([, k]) => empty(i.line, k))))
    || measurements.some(m => !m.goal || (m.goal === "Target" && empty(m.line, c.target)) || (m.property && (empty(m.line, c.min) || empty(m.line, c.max)))) || Boolean(needsSize && size === null);
  // Columns of cost or nutrition that stay blank on Formulations until the rest is filled in.
  const waiting = others.filter(([name, k]) => properties.some(p => p[1] === k) || (record.added ?? []).some(a => same(a) === same(name)))
    .map(([name, k]) => ({ name, k, of: weighed.filter(i => { const v = number(cell(i.line, k)); return v === null || Number.isNaN(v); }) }))
    .filter(w => w.of.length).map(w => ({ name: w.name, for: w.of.map(i => i.name), cell: at(w.of[0].line, w.k) }));
  const [first] = odd, given = first ? properties.filter(([, k]) => !blank(cell(first.line, k))).map(p => p[0]) : [], apart = first ? { name: first.name, message: `${first.name} is in ${first.unit}, so it isn’t in the total (${unit})${given.length ? ` or in ${given.join(" or ")}` : ""}.`, cell: at(first.line, c.unit) } : null;
  return { size, sizeAt, unit, apart, unused, waiting, partsNote, needsSize: needsSize?.name ?? null, ingredients, measurements, limits, parts, yellow, properties: properties.map(p => p[0]),
    place: { top, end: to, columns: c, properties: Object.fromEntries(properties), free: { ingredient: list.free, setting: settings.free, measurement: goals.free, limit: table([c.on, c.least, c.most]).free, part: table([c.mix, c.part, c.percent]).free } } };
}

// "Oil + water mix + Butter" with the ingredients "Oil + water mix" and "Butter": longest names first.
function namesIn(text, names) {
  const known = [...names].sort((a, b) => b.length - a.length), out = [];
  let rest = text.trim();
  while (rest) {
    const hit = known.find(n => same(rest).startsWith(same(n)) && /^\s*(\+|$)/.test(rest.replace(/\s+/g, " ").slice(n.trim().length)));
    if (!hit) return { unknown: rest.split("+")[0].trim() || rest };
    if (!out.includes(hit)) out.push(hit);
    rest = rest.replace(/\s+/g, " ").slice(hit.trim().length).replace(/^\s*\+?\s*/, "");
  }
  return { names: out };
}

// A line people add under the table; a trial called "Max’s" is not one.
const SUMMARY = /^(averages?|avg|mean|median|totals?|sum|min|max|minimum|maximum|std|stdev|sd|count)\.?:?$/i;
function readForms(grid, setup, record, say, sheet) {
  const nothing = { rows: [], own: [], toAdd: [], emptied: [], blanks: [], unnumbered: [], asks: false, next: record.next ?? 1, place: null };
  const variables = setup.ingredients, typed = setup.measurements.filter(m => !m.property);
  const wanted = [...variables.map(v => [v.name, v.type === "Process setting" ? "setting" : "ingredient"]),
    ...setup.properties.map(p => [p, "property"]), ...typed.map(m => [m.name, "measurement"])];
  const top = headingRow(grid, ["round", "formulation", ...wanted.map(w => same(w[0]))], ["round", "formulation"]);
  if (top < 0) { say(0, 0, `The heading Formulation is missing on ${sheet}. Type it back, or use Undo.`); return nothing; }
  if (!grid[top].some(h => same(h) === same(TITLES.total)))         // under its name in here, whatever the unit
    grid = grid.map((row, i) => i !== top ? row : row.map(h => [record.unit ?? "g", setup.unit].some(u => same(h) === same(inUnit(TITLES.total, u))) ? TITLES.total : h));
  const heads = grid[top].map(same);
  for (const h of ["Formulation", "Round"]) if (!heads.includes(same(h))) { say(top, 0, `The heading ${h} is missing on ${sheet}. Type it back, or use Undo.`); return nothing; }
  const ours = [...OURS, ...wanted.map(w => w[0])];
  for (const h of ours) {
    const first = heads.indexOf(same(h)), again = heads.indexOf(same(h), first + 1);
    if (first >= 0 && again >= 0) { say(top, again, `Two columns are headed ${h}. Rename or remove one.`); return nothing; }
  }
  const col = h => heads.indexOf(same(h)), names = new Set(ours.map(same));
  const toAdd = wanted.filter(([name]) => col(name) < 0).map(([name, kind]) => ({ name, kind }));
  // Ours the last time, on this sheet still, but no longer in Setup: perhaps under a new name.
  const gone = (record.columns ?? []).filter(h => !names.has(same(h)) && col(h) >= 0);
  const left = gone.filter(h => grid.slice(top + 1).some(r => !blank(r[col(h)]))), emptied = gone.filter(h => !left.includes(h));
  const maybe = left.filter(h => !(record.properties ?? []).some(p => same(p) === same(h)));        // a cost column is only formulas: nothing to carry over
  const fresh = toAdd.find(a => a.kind !== "property" && !(record.columns ?? []).some(h => same(h) === same(a.name)));
  if (fresh && maybe.length) {
    say(top, col(maybe[0]), maybe.length === 1 ? `Is ${fresh.name} the new name of ${maybe[0]}?` : `Is ${fresh.name} a new name?`,
      { kind: "renamed", name: fresh.name, maybe });
  }
  let asks = Boolean(fresh && maybe.length);                       // columns stay as they are until this is answered
  // Ours the last time and still in Setup, but gone from this sheet: perhaps its heading was changed or cleared here.
  const lost = toAdd.find(a => a.kind !== "property" && (record.columns ?? []).some(h => same(h) === same(a.name)));
  if (lost && !asks) {
    const users = new Set([...(record.others ?? []), ...left, ...OURS].map(same));
    const numbers = Array.from({ length: Math.max(...grid.map(r => r.length)) }, (_, k) => k).filter(k => !names.has(heads[k]) && !users.has(heads[k]) && grid.slice(top + 1).some(r => typeof r[k] === "number"));
    const bare = numbers.find(k => !heads[k]), maybe = numbers.filter(k => heads[k]).map(k => String(grid[top][k]).trim());
    asks = numbers.length > 0;
    if (maybe.length) say(top, numbers.find(k => heads[k]), maybe.length === 1 ? `Is ${maybe[0]} still ${lost.name}?` : `Which column is ${lost.name}?`, { kind: "heading", name: lost.name, maybe });
    else if (asks) say(top, bare, `Column ${letter(bare)} has lost its heading. If it was ${lost.name}, type ${lost.name} there again.`);
  }
  const own = grid[top].filter((h, i) => !blank(h) && !emptied.some(e => same(e) === heads[i]) && (!names.has(heads[i]) || heads[i] === same(TITLES.notes))).map(h => String(h).trim());

  const c = Object.fromEntries(OURS.map(h => [h, col(h)])), cell = (r, k) => k < 0 ? "" : grid[r][k] ?? "";
  const rows = [], byNumber = new Map(), filledIn = [...variables, ...typed].map(v => col(v.name)).filter(k => k >= 0);
  for (let r = top + 1; r < grid.length; r++) {
    const no = cell(r, c.Formulation);
    if (blank(no) && !filledIn.some(k => { const v = number(cell(r, k)); return v !== null && !Number.isNaN(v); })) continue;
    if ([no, cell(r, c.Round)].some(v => SUMMARY.test(show(v)))) continue;
    const n = number(no);
    if (n !== null && !(Number.isInteger(n) && n > 0)) { say(r, c.Formulation, `This formulation number is "${show(no)}". Enter a whole number, or clear it to get one.`); continue; }
    if (n !== null && byNumber.has(n)) { say(r, c.Formulation, `Two rows are Formulation ${n}. Clear one of the two numbers to get a new one.`); continue; }
    const round = number(cell(r, c.Round)), row = { number: n, round: Number.isInteger(round) && round > 0 ? round : 0, label: show(cell(r, c.Round)), line: r };
    if (n !== null) byNumber.set(n, row);
    rows.push(row);
  }
  let next = Math.max(record.next ?? 1, 1, ...rows.map(r => (r.number ?? 0) + 1));
  const unnumbered = rows.filter(r => r.number === null);
  for (const row of unnumbered) row.number = next++;

  const newest = Math.max(0, ...rows.map(r => r.round)), blanks = [], gaps = new Map();
  for (const row of rows) {
    const r = row.line, what = name => `Formulation ${row.number}: ${name}`;
    row.notScored = ticked(cell(r, c[TITLES.notScored]));
    if (!row.notScored && !/^(|no|n|false|0)$/i.test(show(cell(r, c[TITLES.notScored])))) say(r, c[TITLES.notScored], `${what("Not scored")} is "${show(cell(r, c[TITLES.notScored]))}". Enter x, or clear it.`);
    row.amounts = {};
    row.scores = {};
    row.missing = [];
    const value = (name, check, else_ = "") => {
      const k = col(name), v = number(cell(r, k));
      if (Number.isNaN(v)) { if (!row.notScored) say(r, k, `${what(name)} is "${show(cell(r, k))}". Enter only a number${else_}.`); return null; }
      if (v !== null && !row.notScored) check(v, k);
      return v;
    };
    for (const v of variables) row.amounts[v.name] = value(v.name, (x, k) => { if (x < 0 && v.type !== "Process setting") say(r, k, `${what(v.name)} is below 0. Enter 0 or more.`); });
    for (const m of typed) {
      const x = row.scores[m.name] = value(m.name, (x, k) => { if (x < m.min || x > m.max) say(r, k, `${what(m.name)} ${x} is outside ${m.min} to ${m.max}. Correct it, or change the scale on Setup.`); }, ", or put x under Not scored");
      if (x !== null) continue;
      if (row.number < (record.since?.[m.name] ?? 0)) (row.without ??= []).push(m.name);
      else row.missing.push(m.name);
    }
    const scored = typed.some(m => row.scores[m.name] !== null);
    if (!scored && row.without) { row.missing.push(...row.without); delete row.without; }
    row.state = row.notScored ? "not scored" : !row.missing.length && (scored || !typed.length) ? "scored"
      : row.round === newest && newest > 0 ? "open" : scored ? "part scored" : "unscored";
    row.cell = at(r, row.missing.length && col(row.missing[0]) >= 0 ? col(row.missing[0]) : Math.max(0, c.Formulation));
    if (row.notScored) continue;
    for (const v of variables) {
      if (row.amounts[v.name] !== null || col(v.name) < 0 || !["", undefined].includes(String(cell(r, col(v.name))).trim())) continue;
      if (v.calculation) blanks.push({ number: row.number, name: v.name, cell: at(r, col(v.name)) });
      else if (row.state !== "unscored") gaps.set(v, [...(gaps.get(v) ?? []), row]);
    }
  }
  for (const [v, missing] of gaps) {
    const numbers = missing.map(r => r.number), setting = v.type === "Process setting";
    say(missing[0].line, col(v.name), numbers.length === 1 ? `Formulation ${numbers[0]}: enter ${v.name}` : `${v.name}: ${numbers.length} formulations have no amount`,
      setting ? {} : { kind: "none-before", ingredient: v.name, numbers });
  }
  return { rows, own, toAdd, emptied, blanks, unnumbered, asks, next, newest,
    formsPlace: { top, last: rows.length ? Math.max(...rows.map(r => r.line)) : top, column: h => col(h), heads: grid[top].map(h => String(h ?? "").trim()) } };
}
