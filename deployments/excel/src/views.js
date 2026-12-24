// What the panel shows, as HTML, from the workbook as read and the panel's own state. Nothing here changes anything.
import { GOALS, TITLES, inUnit, letter } from "./read.js";
import { PILOT_ROUNDS, PILOT_SHOWN } from "./setups.js";

export const esc = v => String(v ?? "").replace(/[&<>"']/g, c => `&#${c.charCodeAt()};`);
const button = (text, act, look = "", data = {}) => `<button class="${look}" data-do="${act}" ${Object.entries(data).map(([k, v]) => `data-${k}="${esc(v)}"`).join(" ")}>${text}</button>`;
const options = (all, chosen) => all.map(o => { const [value, text] = [o].flat(); return `<option value="${esc(value)}" ${value === chosen ? "selected" : ""}>${esc(text ?? value)}</option>`; }).join("");
const PATHS = { import: "M2.5 3.5h11v9h-11zM2.5 6.5h11M6.5 3.5v9", start: "M4 2.5h5l3 3v8H4zM9 2.5v3h3", example: "M6 2.5h4M7 2.5v4l-3.5 6a.7.7 0 0 0 .6 1h7.8a.7.7 0 0 0 .6-1L9 6.5v-4M5.2 10h5.6", copy: "M5.5 5.5h8v8h-8zM10.5 5.5v-3h-8v8h3", chevron: "M6 3.5l4.5 4.5L6 12.5" };
const icon = (n, w = 16) => `<svg aria-hidden="true" width="${w}" height="${w}" viewBox="0 0 16 16"><path d="${PATHS[n]}"/></svg>`;
const line = (text, act) => button(`${icon(act)}<span>${text}</span>${icon("chevron", 12)}`, act);
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const error = () => `<p class="err" id="err" role="alert"></p>`;             // filled in by the panel, so a mistake never clears a form
const acts = (...all) => `<div class="acts">${all.join("")}</div>`;
const cancel = (text = "Cancel") => button(text, "cancel");

export const weighed = book => book.setup.ingredients.filter(i => i.type !== "Process setting");
// Neither added up nor an amount. One in another unit than the rest is an ingredient still.
const settings = book => book.setup.ingredients.filter(i => i.type === "Process setting" && !i.apart);
export const typed = book => book.setup.measurements.filter(m => !m.property);
export const openRows = book => book.rows.filter(r => r.state === "open");
const go = (sheet, cell) => ({ sheet, cell });
const amount = (book, r) => weighed(book).reduce((t, i) => t + r.amounts[i.name], 0), full = r => !r.notScored && !Object.values(r.amounts).includes(null);

const counts = (book, measured = book.setup.measurements.length) => [[settings(book).length, "process setting"], [measured, "measurement"]].reduce((t, [n, what]) => n ? `${t}, ${plural(n, what)}` : t, plural(book.setup.ingredients.length - settings(book).length, "ingredient"));
// A formulation far from the batch size, or with an amount far above its range: probably a slip. Not when it is most of them.
function slip(book) {
  const from = Math.min(...book.rows.filter(r => r.round === book.newest).map(r => r.number)), rows = book.rows.filter(r => full(r) && r.number >= from), size = book.setup.size;
  const off = rows.flatMap(r => {
    const total = amount(book, r), high = book.setup.ingredients.find(i => i.high > 0 && !i.calculation && r.amounts[i.name] > 2 * i.high), first = high ?? weighed(book)[0];
    const text = size && Math.abs(total - size) > .05 * size ? `adds up to ${Number(total.toFixed(1))} ${esc(book.setup.unit)}, not ${size} ${esc(book.setup.unit)}.` : high ? `has ${r.amounts[high.name]} for ${esc(high.name)}. Highest is ${high.high}.` : "";
    return text ? [{ r, text, cell: `${letter(book.formsPlace.column(first.name))}${r.line + 1}` }] : [];
  });
  return off.length && off.length <= Math.max(1, rows.length / 2) ? off[0] : null;
}
// Outside a limit, with room for rounding.
function outside(book, r) {
  if (!full(r) || !amount(book, r)) return false;
  return book.setup.limits.some(l => {
    const v = l.property ? weighed(book).reduce((t, i) => t + (i.properties[l.property] ?? 0) * r.amounts[i.name], 0) / amount(book, r) : l.on.reduce((t, n) => t + r.amounts[n], 0);
    const room = b => l.property ? .005 * Math.abs(b) : .51 / 10 ** (book.record.places ?? 1);
    return (l.low !== null && v < l.low - room(l.low)) || (l.high !== null && v > l.high + room(l.high));
  });
}

// Where on the sheets a refusal of the engine belongs.
function placeOf(book, about) {
  const { columns: c, top } = book.setup.place, setup = book.sheets.setup;
  if (!about) return null;
  const [what, which] = about, ingredient = book.setup.ingredients.find(i => i.name === which);
  if (what === "size") { return go(setup, "B3"); }
  if (what === "calculation" && ingredient) return go(setup, `${letter(c.calculation)}${ingredient.line + 1}`);
  if (what === "ingredient" && ingredient) return go(setup, `${letter(ingredient.columns.low)}${ingredient.line + 1}`);
  if (what === "limit") { const l = book.setup.limits.find(x => x.text === which); if (l) return go(setup, `${letter(c.on)}${l.line + 1}`); }
  if (what === "row") { const r = book.rows.find(x => x.number === which); if (r) return go(book.sheets.forms, r.cell); }
  return go(setup, `A${top + 2}`);
}

// Setting up from scratch goes in steps. Somebody who has already typed everything is at the last one.
const STEPS = [["Ingredients", "List what you can change, and the lowest and highest to try.", "Such as Salt, {unit}, 0 to 2, or Baking time, min, 10 to 16."],
  ["Measurements", "List what you’ll score, and which way is better.", "Such as Crispness, higher is better. Scores run from 0 to 10."],
  ["Batch size", "Only needed if your ingredients always add up to the same amount.", "Such as 100 {unit}"]];
export function guideStep(book) {
  if (!book.record.guide || book.rows.length || !book.setup) return 0;
  const problem = book.problems[0];
  if (!problem || (book.setup.measurements.length && problem.sheet === book.sheets.setup && stepOf(book, problem.cell) === 3)) return book.record.guide === 2 ? 2 : 3;
  return problem.kind || problem.sheet !== book.sheets.setup || extra(book, problem.cell) ? 0 : Math.max(book.record.guide, book.setup.measurements.length ? 2 : 1);
}
// Costs and limits are not part of the steps.
const extra = ({ setup: { place: { columns: c, properties } } }, cell) => [c.on, c.least, c.most, ...Object.values(properties)].some(k => k >= 0 && letter(k) === cell.replace(/\d+/, ""));
// Which step a cell of Setup belongs to.
function stepOf(book, cell) {
  const { columns: c } = book.setup.place, column = cell.replace(/\d+/, "");
  return cell === "B3" ? 3 : [c.measurement, c.goal, c.target, c.share, c.min, c.max].some(k => k >= 0 && letter(k) === column) ? 2 : 1;
}
const stepHead = (book, n, lead = STEPS[n - 1][1]) => `<h1>Step ${n} of 3: ${STEPS[n - 1][0]}</h1><p>${lead}</p><p class="q">${STEPS[n - 1][2].replace("{unit}", esc(book.setup.unit))}</p>`;
function step(book, n) {
  const problem = book.problems[0], now = problem && stepOf(book, problem.cell) <= n;
  const added = n === 1 ? counts(book, 0) : plural(book.setup.measurements.length, "measurement");
  return `${stepHead(book, n)}<p>${now ? esc(problem.message) : `${added} added`}</p>${now ? button("Go to cell", "go", "p", go(problem.sheet, problem.cell)) : button("Next", "next", "p")}${error()}${n === 1 ? apart(book) : now ? "" : idle(book)}${button("Skip the steps", "skip", "l")}`;
}
// The ingredients must add up to something, and there are more of them than at the last Round.
function fixedTotal(book) {
  const { size, limits, place } = book.setup, all = weighed(book);
  if (!book.record.known || all.length <= book.record.known) return "";
  const l = limits.find(l => l.on && all.every(i => l.on.includes(i.name)));
  const must = size ? size : !l ? null : l.low === null ? `at most ${l.high}` : l.high === null ? `at least ${l.low}` : `${l.low} to ${l.high}`;
  return must === null ? "" : `<p>Total must stay ${must} ${esc(book.setup.unit)}.</p>${button("Change the total", "go", "l", go(book.sheets.setup, size ? "B3" : `${letter(place.columns.on)}${l.line + 1}`))}`;
}

// Why a cost or nutrition column is still blank on Formulations.
const waiting = book => book.setup.waiting.map(w => `<p>${esc(w.name)} needs a number for ${w.for.length > 2 ? plural(w.for.length, "ingredient") : w.for.map(esc).join(" and ")}. Enter 0 where there is none.</p>${button(`Fill in ${esc(w.name)}`, "go", "l", go(book.sheets.setup, w.cell))}`).join("");
const apart = ({ setup: { apart: a }, sheets }) => a ? `<p>${esc(a.message)}</p>${button(`Go to ${esc(a.name)}`, "go", "l", go(sheets.setup, a.cell))}` : "";
const idle = ({ setup: { unused: u }, sheets }) => u ? `<p>${esc(u.message)}</p>${button("Go to cell", "go", "l", go(sheets.setup, u.cell))}` : "";
const mixNote = ({ setup: { partsNote: n }, sheets }) => n ? `<p>${esc(n.message)}</p>${button("Go to pre-mix parts", "go", "l", go(sheets.setup, n.cell))}` : "";

export function view(book, S) {
  if (S.form) return FORMS[S.form.kind](book, S);
  if (!book) return `<p>Suggests what to make next, from your results.</p><h1>New here?</h1>${button("See an example", "example", "p")}<h1>Start your project</h1><div class="list start">${line("Use my existing data", "import")}${line("Start from scratch", "start")}${line("Copy a set-up", "copy")}</div>${error()}<p>To continue a project, open its workbook.</p><p class="q">Food Optimizer doesn’t send your data anywhere.</p>`;
  if (book.gone) return `<p>The sheet ${esc(book.gone)} is missing.</p><p class="q">Bring it back with Undo or Version history. To start again, delete the other sheet too.</p>`;
  if (S.busy) return `<h1>Generating Round ${S.busy}</h1><p class="q">${S.engine === "ready" ? "You can keep using the sheet." : "Starts when ready."}</p>`;
  const n = guideStep(book);
  return n === 1 || n === 2 ? step(book, n) : main(book, S, n === 3);
}

function main(book, S, last = false) {
  const example = book.record.example, problem = book.problems[0] ?? null, refused = !problem && S.check?.problem, setup = book.active === "setup";
  const open = openRows(book), ranks = (S.check?.scores ?? []).filter(([n]) => book.rows.some(r => r.number === n && r.state === "scored")).sort((a, b) => b[1] - a[1]), blocked = problem || refused;
  const own = look => button("Start my own project", "mine", look), played = example && book.newest > PILOT_SHOWN && !open.length && !blocked;
  const print = !example && !blocked && open.length > 0 && book.record.print?.round !== book.newest && !book.rows.some(r => r.round === book.newest && Object.values(r.scores).some(v => v !== null));
  let h = "";
  if (problem?.kind === "renamed") h = `<h1>${esc(problem.message)}</h1><p class="q">Formulations still has the old name.</p>${problem.maybe.map(m => button(problem.maybe.length === 1 ? "Yes, same one" : `It was ${esc(m)}`, "renamed", problem.maybe.length === 1 ? "p" : "", { from: m, to: problem.name })).join("")}${button("No, it is new", "fresh", "", { names: JSON.stringify(problem.maybe) })}`;
  else if (problem?.kind === "heading") h = `<h1>${esc(problem.message)}</h1><p class="q">To rename it, change it on Setup.</p>${problem.maybe.map(m => button(problem.maybe.length === 1 ? "Yes, same one" : esc(m), "renamed", problem.maybe.length === 1 ? "p" : "", { from: m, to: problem.name })).join("")}${button("No, it is my own column", "fresh", "", { names: JSON.stringify(problem.maybe) })}`;
  else if (problem?.kind === "none-before") h = `<h1>${esc(problem.ingredient)}</h1><p>${problem.numbers.length === 1 ? `Formulation ${problem.numbers[0]} has` : `${problem.numbers.length} formulations have`} no amount</p>${acts(button("Enter amounts", "go", "p", go(problem.sheet, problem.cell)), button(problem.numbers.length === 1 ? "It had none" : "They had none", "none", "", { name: problem.ingredient }))}`;
  else if (blocked) {
    const place = problem ?? placeOf(book, refused.about);
    h = `<p>${esc(blocked.message)}</p>${place ? button("Go to cell", "go", "p", go(place.sheet, place.cell)) : ""}`;
  } else if (open.length) {
    const left = open.reduce((n, r) => n + r.missing.length, 0);
    h = `<h1>Round ${book.newest}</h1><p>${plural(left, "score")} left</p>${example ? button("Fill in the pilot’s scores", "pilot", "p") : print ? acts(button(`Print Round ${book.newest}`, "print", "p"), button("Next empty score", "go", "", go(book.sheets.forms, open[0].cell))) : button("Next empty score", "go", "p", go(book.sheets.forms, open[0].cell))}${book.newest === 1 && !example && !book.rows.some(r => r.round === 1 && Object.values(r.scores).some(v => v !== null)) ? "<p>Make these, then score them. Several tasters? Enter the average.</p>" : ""}${example ? "" : `<p class="q">Batch failed? Put x under Not scored.</p>`}${ranks.length ? button(`Best so far: Formulation ${ranks[0][0]}, ${ranks[0][1].toFixed(1)}`, "go", "l", go(book.sheets.forms, `B${book.rows.find(r => r.number === ranks[0][0]).line + 1}`)) : ""}`;
    const over = open.filter(r => outside(book, r)).length;
    if (over) h += `<p>${plural(over, "unscored formulation is", "unscored formulations are")} outside a limit.</p>`;
  } else {
    const best = ranks.slice(0, 3).map(([n, v]) => button(`<span>Formulation ${n}${outside(book, book.rows.find(r => r.number === n)) ? ", outside a limit" : ""}</span><span>${v.toFixed(1)}</span>`, "go", "", go(book.sheets.forms, `B${book.rows.find(r => r.number === n).line + 1}`)));
    h = best.length ? `<h1>Best so far, out of 100</h1><div class="list best">${best.join("")}</div>` : `${last ? stepHead(book, 3, book.setup.needsSize ? `${esc(book.setup.needsSize)} is worked out from this amount.` : undefined) : ""}<p class="q">${counts(book)}</p>`;
    if (book.newest === 1 && !example && ranks.length) h += "<p>Round 2 will use these scores.</p>";
    if (example && !played) h = `<p>A real yogurt pilot, six Rounds in. See what it suggested next.</p>${h}`;
    if (played) h += own("p");
    if (example && book.newest >= PILOT_ROUNDS) h += "<p>The pilot ended at Round 10.</p>";
    else h += `${example ? "" : `<div class="row"><label for="n">How many to make</label><input id="n" type="number" min="1" max="12" value="${esc(S.n)}"></div>`}${button(`Generate Round ${book.newest + 1}`, "generate", played ? "" : "p")}`;
  }
  const odd = !blocked && !example && book.rows.length ? slip(book) : null;
  if (odd) h += `<p>Formulation ${odd.r.number} ${odd.text}</p>${button(`Go to Formulation ${odd.r.number}`, "go", "l", go(book.sheets.forms, odd.cell))}`;
  if (!blocked) h += fixedTotal(book);
  if (!blocked) h += waiting(book) + idle(book) + mixNote(book) + (setup || !book.rows.length ? apart(book) : "");
  if (book.record.imported && !book.newest && !blocked) h += `<p class="q">Ranges come from your trials. Widen them on Setup to try more.</p>`;
  h += error();
  if (example) h += `<p class="q">${setup ? "The pilot’s own limits and targets." : "Rated by 5 trained panelists."}</p>${played ? "" : own("l")}`;
  const older = book.rows.filter(r => r.state === "part scored");
  if (!blocked && older.length) h += `<p>${older.length} earlier not counted: ${esc(older[0].missing[0])} missing</p>${button(`Go to Formulation ${older[0].number}`, "go", "l", go(book.sheets.forms, older[0].cell))}`;
  return h + links(book, S, { setup, problem, ranks, print });
}

function links(book, S, { setup, problem, ranks, print }) {
  const named = book.setup.ingredients.length && book.setup.measurements.length, l = (text, act) => button(text, act, "l"), more = [], out = [];
  if (!book.formsPlace || ["renamed", "heading"].includes(problem?.kind)) return "";
  if (setup) {
    if (book.setup.ingredients.length > 1) out.push(button("Add an ingredient or setting", "go", "l", go(book.sheets.setup, `${letter(book.setup.place.columns.name)}${book.setup.place.free.ingredient + 1}`)));
    if (weighed(book).length > 1) more.push(l("Calculation", "calculation"), l("Limit", "limit"), l("Cost or nutrition", "property"), l("Pre-mix parts", "parts"));
  } else {
    if (ranks.length) out.push(l(book.newest ? `Review Round ${Math.max(0, ...book.rows.filter(r => r.state === "scored").map(r => r.round)) || book.newest}` : "Review past formulations", "review"));
    if (book.newest && !print) out.push(l(`Print Round ${book.newest}`, "print"));
    if (S.replaceable && !problem && !book.record.example) out.push(l("Replace unscored", "replace"));
  }
  if (!setup && !book.record.example) out.push(button("Add cost, limits or ingredients", "go", "l", go(book.sheets.setup, `A${book.setup.place.top + 2}`)));
  if (named && !book.rows.length) out.push(l("Paste past results", "paste"));
  if (named) out.push(l("See what’s being used", "read"));
  if (!book.record.example) out.push(l("New project", "another"));
  const group = (all, title = "") => all.length ? `<div class="links">${title}${all.join("")}</div>` : "";
  return group(more, "<h1>Optional</h1>") + group(out);
}

const said = m => m.goal === "Target" ? `target ${m.target}` : (m.goal || "no scoring yet").toLowerCase();
const range = i => i.calculation ? `${i.name}: ${/^=?\s*(fill to total|rest)$/i.test(i.calculation) ? "fill to total" : i.calculation}` : `${i.name}: ${i.low ?? "?"} to ${i.high ?? "?"}`;
const limitText = (l, unit) => `${l.text}: ${l.low !== null && l.high !== null ? l.low === l.high ? `exactly ${l.low}` : `${l.low} to ${l.high}` : l.low !== null ? `at least ${l.low}` : `at most ${l.high}`}${l.property ? "" : unit}`;
const boxes = all => all.map(i => `<label class="c"><input type="checkbox" name="chosen" value="${esc(i.name)}">${esc(i.name)}</label>`).join("");
const between = (unit = "") => `<div class="two"><label>At least${unit}<input id="limit-low" inputmode="decimal" autocomplete="off"></label><label>At most${unit}<input id="limit-high" inputmode="decimal" autocomplete="off"></label></div>`;
const FORMS = {
  read(book) {
    const group = (one, many, all) => all.length ? `<div><h1>${plural(all.length, one, many)}</h1><p class="q">${all.map(esc).join("<br>")}</p></div>` : "";
    const used = book.rows.filter(r => r.state === "scored").length, not = book.rows.filter(r => r.state !== "scored");
    const why = r => { const blank = book.setup.ingredients.find(i => r.amounts[i.name] === null); return r.notScored ? "marked under Not scored" : blank ? `${blank.name} is blank` : `${r.missing[0]} is blank`; };
    return `${group("ingredient", "ingredients", book.setup.ingredients.filter(i => !settings(book).includes(i)).map(i => range(i) + (i.calculation ? "" : ` ${i.unit}`)))}${group("process setting", "process settings", settings(book).map(i => `${range(i)} ${i.unit}`))}${book.setup.size ? `<div><h1>Default batch size</h1><p class="q">${book.setup.size} ${esc(book.setup.unit)}</p></div>` : ""}${group("limit", "limits", book.setup.limits.map(l => limitText(l, ` ${book.setup.unit}`)))}${group("measurement", "measurements", book.setup.measurements.map(m => `${m.name}: ${said(m)}, scale ${m.min} to ${m.max}`))}<div><h1>${plural(used, "scored formulation")} used</h1></div>${not.length ? `<div><h1>${not.length} not used</h1><div class="list">${not.map(r => button(`<span>Formulation ${r.number}</span><span>${esc(why(r))}</span>`, "go", "", go(book.sheets.forms, r.cell))).join("")}</div></div>` : ""}${group("column of your own, left alone", "columns of your own, left alone", book.own.filter(o => o !== TITLES.notes))}${button("Done", "cancel", "p")}`;
  },
  limit: (book) => `<h1>Limit</h1><div class="fm"><div>${boxes(weighed(book))}</div>${between(` (${esc(book.setup.unit)})`)}<p class="q">For one ingredient, use Lowest and Highest.</p>${error()}${acts(button("Add", "save-limit", "p"), cancel())}</div>`,
  calculation(book, S) {
    const all = weighed(book).map(i => i.name), { of, how, n = "", text = "" } = S.form, others = all.filter(x => x !== of);
    const amount = label => `<label>${label}<input id="calc-n" inputmode="decimal" autocomplete="off" value="${esc(n)}"></label>`, from = `<div>${boxes(others.map(name => ({ name })))}</div>`;
    const fields = { fill: "", batch: amount("% of the batch"), of: amount("% of these together") + from, with: amount(`Together, in ${esc(book.setup.unit)}`) + from,
      own: `<label>Calculation<input id="calc" value="${esc(text)}" placeholder="e.g. 2.2 * ${esc(others[0] ?? "Butter")}" autocomplete="off"></label><div class="chips">${others.concat("batch size", "+", "−", "×", "÷", "% of", "(", ")").map(t => button(esc(t), "insert", "", { text: t })).join("")}</div>` }[how];
    return `<h1>Calculation</h1><div class="fm"><label>Ingredient<select id="calc-of">${options(all, of)}</select></label><label>Amount<select id="calc-how">${options([["fill", "Fill to total"], ["batch", "% of batch"], ["of", "% of ingredients"], ["with", "Fixed amount together"], ["own", "Write my own"]], how)}</select></label>${fields}<p class="q">${how === "fill" ? "Makes up the rest of the batch." : "Replaces its Lowest and Highest."}</p>${error()}${acts(button("Add", "save-calculation", "p"), cancel())}</div>`;
  },
  property(book, S) {
    const { use, name = "" } = S.form, had = [...new Set([...book.setup.properties, ...book.setup.waiting.map(w => w.name)])];
    return `<h1>Cost or nutrition</h1><div class="fm"><label>Name and unit<input id="property" list="usual" value="${esc(name)}" placeholder="e.g. Cost ($/kg)" autocomplete="off"><datalist id="usual">${(had.length ? had : ["Cost ($/kg)"]).map(p => `<option>${esc(p)}</option>`).join("")}</datalist></label><label>Use it to<select id="use">${options([["limit", "Set a limit"], ["score", "Score it"], ["show", "Just show it"]], use)}</select></label>${{ limit: between(), score: `<label>Scoring<select id="score-goal">${options([GOALS[1], GOALS[0]])}</select></label>`, show: "" }[use]}<p class="q">Average by weight.</p>${error()}${acts(button("Add", "save-property", "p"), cancel())}</div>`;
  },
  parts(book, S) {
    const { of } = S.form, mine = book.setup.parts.filter(p => p.of === of);
    return `<h1>Pre-mix parts</h1><div class="fm"><label>Pre-mix<select id="mix">${options(weighed(book).map(i => i.name), of)}</select></label>${mine.length ? `<p class="q">${mine.map(p => esc(p.name) + (p.percent === null ? "" : ` ${p.percent} %`)).join("<br>")}</p>` : ""}<div class="two"><label>Part<input id="part" placeholder="e.g. Salt" autocomplete="off"></label><label>% (optional)<input id="percent-of" inputmode="decimal" autocomplete="off"></label></div><p class="q">For your records only.</p>${error()}${acts(button("Add", "save-part", "p"), cancel(mine.length ? "Done" : "Cancel"))}</div>`;
  },
  paste: (book) => { const heads = book.formsPlace.heads, from = heads.indexOf(book.setup.ingredients[0].name), last = Math.max(...book.setup.measurements.filter(m => !m.property).map(m => heads.indexOf(m.name)));
    return `<h1>Paste past results</h1><p>One formulation per row, with columns in this order:</p><p class="q">${heads.slice(from, last + 1).map(h => esc(h === TITLES.total ? inUnit(h, book.setup.unit) : h) + (h === TITLES.total || book.setup.properties.includes(h) ? " (can be blank)" : "")).join("<br>")}</p>${button("Done", "cancel", "p")}`; },
  replace: (book, S) => `<h1>Replace ${S.replaceable} unscored?</h1><p>${S.form.numbers.map(n => `Formulation ${n}`).join(", ")}</p><p class="q">Any with a score stay.</p>${acts(button("Replace", "save-replace", "p"), cancel("Keep them"))}`,
  copy: (book, S) => `<h1>Copy a set-up</h1><div class="fm"><label>From<select id="copy-from">${options([["yogurt", "Yogurt pilot"], ["burger", "Plant-based burger"], ["file", "Another workbook"]], S.form.from)}</select></label>${S.form.from === "file" ? `<label>Workbook (.xlsx)<input id="file" type="file" accept=".xlsx"></label><label class="c"><input type="checkbox" id="with-rows">Bring its formulations and scores</label><p class="q">Read only on this computer.</p>` : `<p class="q">Copies the set-up, not the results.</p>`}${error()}${acts(button("Copy into this workbook", "save-copy", "p"), cancel())}</div>`,
  mine: () => `<h1>Start my own project</h1><p>Removes the example. Your other sheets stay.</p>${error()}${acts(button("Remove example and start", "remove-example", "p"), cancel("Keep the example"))}`,
  another: () => `<h1>New project</h1><p>Each workbook holds one project.</p><ol><li>Open a new workbook.</li><li>Click <b>Food Optimizer</b> on Home.</li></ol><p class="q">To reuse this set-up, save this workbook on your computer (.xlsx). Then choose <b>Copy a set-up</b> in the new one.</p>${button("Done", "cancel", "p")}`,
  print: (book, S) => `<h1>Print Round ${book.newest}</h1><div class="fm"><label>Batch size to weigh out (${esc(book.setup.unit === "%" ? "g" : book.setup.unit)})<input id="print-size" inputmode="decimal" placeholder="as planned" autocomplete="off"></label><p class="q">Makes one sheet to print. An older one is replaced.</p>${error()}${acts(button("Make the sheet", "save-print", "p"), cancel())}</div>`,
  import: (book, S) => {
    const f = S.form, skipped = f.left ?? [], sample = `<table class="eg"><caption>Your table should look like this</caption><tr><th class="ri">Flour</th><th class="ri">Butter</th><th class="rm">Crispness</th></tr><tr><td class="ri">48</td><td class="ri">26</td><td class="rm">4</td></tr><tr><td class="ri">44</td><td class="ri">28</td><td class="rm">6</td></tr><tr class="role"><td>Ingredient</td><td>Ingredient</td><td>Measurement</td></tr></table>`;
    const roles = f.heads ? `<label class="c"><input type="checkbox" id="flip" ${f.flip ? "checked" : ""}>Each column is a formulation</label><div><p><b>${plural(f.kept, "formulation")} to use</b></p>${skipped.length ? `<p class="q">${skipped.length} left out<br>${skipped.slice(0, 8).map(s => esc(s.reason)).join("<br>")}${skipped.length > 8 ? `<br>and ${skipped.length - 8} more` : ""}</p>` : ""}</div><div class="map">${f.heads.map((h, i) => `<label for="role${i}"><i class="${{ Ingredient: "ri", "Process setting": "rs", Measurement: "rm" }[f.roles[i]] ?? ""}"></i>${esc(h || "(no heading)")}</label><select id="role${i}" data-role="${i}">${options(["Ingredient", "Process setting", "Measurement", "Notes", "Ignore"], f.roles[i])}</select>`).join("")}</div>` : "";
    return `<h1>Check what each column is</h1>${f.heads ? "" : sample}<p class="q">Your sheet stays as it is.</p><div class="fm"><label>Table on ${esc(f.sheet)}<input id="range" value="${esc(f.range)}" autocomplete="off" spellcheck="false"></label>${button("Use the selected cells", "selected", "l")}</div>${roles}${error()}${acts(f.heads ? button("Use this data", "save-import", "p") : "", cancel())}`;
  },
};
