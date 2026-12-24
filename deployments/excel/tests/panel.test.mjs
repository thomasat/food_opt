import assert from "node:assert/strict";
import { test } from "node:test";
import { inBothBrowsers, openPanel } from "./browsers.mjs";
import { makeXlsx } from "./make-xlsx.mjs";

const SETUP = "Setup", FORMS = "Formulations";
const button = (page, name) => page.getByRole("button", { name, exact: true });
const press = (page, name) => button(page, name).click();
const says = (page, text) => page.getByText(text, { exact: true }).first().waitFor();
const value = (page, a, sheet = FORMS) => page.evaluate(([s, a]) => book.value(s, a), [sheet, a]);
const grid = (page, sheet = FORMS) => page.evaluate(s => book.grid(s), sheet);
const at = page => page.evaluate(() => `${book.active}!${book.selected}`);
const type = (page, sheet, cells) => page.evaluate(async ([s, cells]) => { Object.assign(book.sheet(s).cells, cells); await book.tell("onChanged"); }, [sheet, cells]);
const show = (page, sheet) => page.evaluate(async s => { book.active = s; await book.tell("onActivated"); }, sheet);
const questions = (page, what) => page.evaluate(w => questions.filter(q => q.do === w), what);
const buttons = page => page.locator("main button").allInnerTexts();
const COOKIE = { B3: 100, A7: "Flour", C7: 40, D7: 60, A8: "Butter", C8: 20, D8: 30, A9: "Sugar", C9: 10, D9: 30, F7: "Crispness", G7: "Higher is better", F8: "Sweetness", G8: "Closer to target is better", H8: 6 };
async function cookie(t, options) {
  const page = await openPanel(t, options);
  await press(page, "Start from scratch");
  await says(page, "Enter your first ingredient");
  await type(page, SETUP, COOKIE);
  await button(page, "Generate Round 1").waitFor();
  return page;
}
async function round1(t, options) {
  const page = await cookie(t, options);
  await press(page, "Generate Round 1");
  await says(page, "Round 1");
  return page;
}
const SCORES = { G3: 5, H3: 6, G4: 7, H4: 6, G5: 3, H5: 5, G6: 9, H6: 4 };

inBothBrowsers(t => {
  test("first opening: an example to try, three ways to start, and what happens to the data", async () => {
    const page = await openPanel(t);
    assert.deepEqual(await buttons(page), ["See an example", "Use my existing data", "Start from scratch", "Copy a set-up"]);
    await says(page, "To continue a project, open its workbook.");
    await says(page, "Food Optimizer doesn’t send your data anywhere.");
    assert.equal(await page.evaluate(() => book.sheets.length), 0);
  });

  test("setting up: one missing thing at a time, and a button to its cell", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await says(page, "Enter your first ingredient");
    assert.equal(await at(page), "Setup!A7");
    await type(page, SETUP, { A7: "Flour", C7: 40 });
    await says(page, "Flour: enter Highest");
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!D7");
    await type(page, SETUP, COOKIE);
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual((await grid(page))[1], ["Round", "Formulation", "Flour", "Butter", "Sugar", "Total (g)", "Crispness", "Sweetness", "Score (out of 100)", "Not scored", "Notes"]);
  });

  test("Start from scratch goes in three steps, and is still there after closing", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await says(page, "Step 1 of 3: Ingredients");
    await says(page, "Enter your first ingredient");
    assert.deepEqual(await buttons(page), ["Go to cell", "Skip the steps"]);
    await type(page, SETUP, { A7: "Flour", C7: 40, D7: 60, A8: "Butter", C8: 20 });
    await says(page, "Butter: enter Highest");
    await type(page, SETUP, { D8: 30 });
    await says(page, "2 ingredients added");
    await type(page, SETUP, { A9: "Oven time", C9: 5, D9: 9 });
    await says(page, "Oven time: enter a Unit, such as min");
    await type(page, SETUP, { B9: "min" });
    await says(page, "2 ingredients, 1 process setting added");
    assert.deepEqual(await buttons(page), ["Next", "Skip the steps"]);
    await press(page, "Next");
    await says(page, "Step 2 of 3: Measurements");
    assert.equal(await at(page), "Setup!F7");
    await says(page, "Enter your first measurement");
    const saved = await page.evaluate(() => JSON.stringify({ sheets: book.sheets, active: book.active }));
    await says(await openPanel(t, { saved }), "Step 2 of 3: Measurements");
    await type(page, SETUP, { F7: "Crispness" });
    await says(page, "Crispness: choose how it’s scored");
    await type(page, SETUP, { G7: "Higher is better" });
    await says(page, "1 measurement added");
    await press(page, "Next");
    await says(page, "Step 3 of 3: Batch size");
    assert.equal(await at(page), "Setup!B3");
    await type(page, SETUP, { B3: -5 });
    await says(page, "Default batch size must be above 0.");
    await type(page, SETUP, { B3: 80 });
    await press(page, "Generate Round 1");
    await says(page, "Round 1");
    assert.equal(await page.getByText("of 3").count(), 0);
  });

  test("Fill to total in the steps: the batch size is asked for in its own step", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await type(page, SETUP, { A7: "Flour", C7: 40, D7: 60, E6: "Calculation", A8: "Sugar", E8: "Fill to total" });
    await says(page, "2 ingredients added");
    await press(page, "Next");
    await type(page, SETUP, { G6: "Measurement", G7: "Crispness", F6: "", H6: "Scoring", I6: "Target value", F7: "", H7: "Higher is better" });
    await says(page, "1 measurement added");
    await press(page, "Next");
    await says(page, "Enter a Default batch size for Sugar to fill up to.");
    assert.equal(await at(page), "Setup!B3");
    assert.equal(await page.getByText("Only needed if").count(), 0);
    await type(page, SETUP, { B3: 100 });
    await button(page, "Generate Round 1").waitFor();
    await says(page, "Sugar is worked out from this amount.");
    assert.equal(await page.getByText("Only needed if").count(), 0);
  });

  test("a Round that cannot be made says why, with a button to the limit, until something changes", async () => {
    const page = await cookie(t);
    await type(page, SETUP, { M6: "Limit on", N6: "At least", O6: "At most", M7: "Flour + Butter", N7: 60 });
    await page.waitForTimeout(500);
    const why = "No formulation can meet all the limits together. Loosen one, or widen a range.";
    await page.evaluate(why => { window.answer = { ask: { problem: { message: why, about: ["limit", "Flour + Butter"] } } }; }, why);
    await press(page, "Generate Round 1");
    await says(page, why);
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!M7");
    await says(page, why);
    await page.evaluate(() => { window.answer = null; });
    await type(page, SETUP, { N7: 50 });
    await button(page, "Generate Round 1").waitFor();
    assert.equal(await page.getByText(why).count(), 0);
  });

  test("typed ahead of the steps, a missing batch size is still what the panel asks for", async () => {
    const page = await cookie(t);
    await type(page, SETUP, { B3: "", C9: "", D9: "", E6: "Calculation", E9: "Fill to total" });
    await says(page, "Enter a Default batch size for Sugar to fill up to.");
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!B3");
  });

  test("the steps can be skipped, and somebody who types ahead is not held back", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await press(page, "Skip the steps");
    await page.getByText("Step 1 of 3").waitFor({ state: "detached" });
    await says(page, "Enter your first ingredient");
    const ahead = await cookie(t);
    await says(ahead, "Step 3 of 3: Batch size");
    await type(ahead, SETUP, { F9: "Color" });
    await says(ahead, "Color: choose how it’s scored");
    await says(ahead, "Step 2 of 3: Measurements");
    await type(ahead, SETUP, { G9: "Lower is better", A10: "Salt" });
    await says(ahead, "Salt: enter Lowest");
    assert.equal(await ahead.getByText("Step 1 of 3").count(), 0);
  });

  test("a mistake in an earlier step is named in a later one", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await type(page, SETUP, { A7: "Flour", C7: 40, D7: 60, A8: "Butter", C8: 20, D8: 30 });
    await press(page, "Next");
    await says(page, "Step 2 of 3: Measurements");
    await type(page, SETUP, { D8: 10 });
    await says(page, "Butter: Lowest 20 is above Highest 10. Change one.");
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!C8");
  });

  test("one line of help the first time: after Round 1, and before Round 2", async () => {
    const page = await round1(t), first = "Make these, then score them. Several tasters? Enter the average.", second = "Round 2 will use these scores.";
    await says(page, first);
    await type(page, FORMS, { G3: 5, H3: 6 });          // one of them completely
    await says(page, "6 scores left");
    assert.equal(await page.getByText(first).count(), 0);
    await type(page, FORMS, SCORES);
    await says(page, second);
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
    assert.equal(await page.getByText(first).count() + await page.getByText(second).count(), 0);
  });

  test("Add an ingredient goes to the next empty row; a fixed total is pointed out until the next Round", async () => {
    const page = await openPanel(t);
    await press(page, "Copy a set-up");
    await press(page, "Copy into this workbook");
    await press(page, "Add an ingredient or setting");
    await page.waitForFunction(() => book.selected === "A14");
    assert.equal(await page.getByText("Total must stay").count(), 0);
    await type(page, SETUP, { A14: "Sugar", C14: 0, D14: 3 });
    await says(page, "Total must stay 97.69 to 98.69 g.");
    await press(page, "Change the total");
    assert.equal(await at(page), "Setup!F7");
    await press(page, "Generate Round 1");
    await says(page, "Round 1");
    assert.equal(await page.getByText("Total must stay").count(), 0);
  });

  test("an ingredient added to a project with a batch size: the total is pointed out", async () => {
    const page = await round1(t);
    assert.equal(await page.getByText("Total must stay").count(), 0);
    await show(page, SETUP);
    await type(page, SETUP, { A10: "Salt", C10: 0, D10: 2 });
    await button(page, "They had none").waitFor();
    await press(page, "They had none");
    await says(page, "Total must stay 100 g.");
    await press(page, "Change the total");
    assert.equal(await at(page), "Setup!B3");
  });

  test("a Round: generate, count down while scoring, best three, the next Round", async () => {
    const page = await round1(t);
    assert.deepEqual((await grid(page)).slice(2).map(r => r.slice(0, 6)), [0, 1, 2, 3].map(i => [1, i + 1, 40 + i, 20 + i, 10 + i, 70 + 3 * i]));
    assert.equal(await at(page), "Formulations!G3");
    assert.deepEqual((await buttons(page)).filter(b => /Print|Next/.test(b)), ["Print Round 1", "Next empty score"]);
    await says(page, "Make these, then score them. Several tasters? Enter the average.");
    await says(page, "8 scores left");
    await says(page, "Batch failed? Put x under Not scored.");
    await type(page, FORMS, { G3: 5, H3: 6, G4: 7 });
    await says(page, "5 scores left");
    assert.equal((await buttons(page))[0], "Next empty score", "scoring has begun");
    assert.equal((await buttons(page)).filter(b => b === "Print Round 1").length, 1);
    await press(page, "Next empty score");
    assert.equal(await at(page), "Formulations!H4");
    await type(page, FORMS, SCORES);
    await says(page, "Best so far, out of 100");
    await page.waitForFunction(() => book.value("Formulations", "I6") === 13);
    assert.deepEqual((await buttons(page)).slice(0, 4), ["Formulation 2\n13.0", "Formulation 4\n13.0", "Formulation 1\n11.0", "Generate Round 2"]);
    await page.getByLabel("How many to make").fill("2");
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
    assert.deepEqual((await grid(page)).slice(6).map(r => r.slice(0, 2)), [[2, 5], [2, 6]]);
    const [, q] = await questions(page, "ask");
    assert.deepEqual([q.count, q.next, q.rows.length, q.rows[0].scores], [2, 5, 4, { Crispness: 5, Sweetness: 6 }]);
  });

  test("the panel does not jump: no half-ready view between an answer and the scores", async () => {
    const page = await round1(t);
    await type(page, FORMS, SCORES);
    await says(page, "Best so far, out of 100");
    await type(page, SETUP, { A10: "Salt", C10: 0, D10: 2 });
    await button(page, "They had none").waitFor();
    await page.evaluate(() => { window.seen = []; new MutationObserver(() => seen.push(document.getElementById("view").innerText)).observe(document.getElementById("view"), { childList: true }); });
    await press(page, "They had none");
    await says(page, "Best so far, out of 100");
    const jumps = (await page.evaluate(() => seen)).filter(x => x.includes("Generate Round 2") && !x.includes("Best so far"));
    assert.deepEqual(jumps, []);
  });

  test("a click counts even when the panel has news between press and release", async () => {
    const page = await round1(t);
    await type(page, FORMS, SCORES);
    await says(page, "Best so far, out of 100");
    await page.waitForTimeout(400);
    const box = await button(page, "Generate Round 2").boundingBox();
    await page.mouse.move(box.x + 20, box.y + 10);
    await page.mouse.down();
    await type(page, FORMS, { G3: 10, H3: 10 });
    await page.waitForTimeout(700);
    await page.mouse.up();
    await says(page, "Round 2");
  });

  test("Print works when a sheet of that name is already there, such as one brought back by Undo", async () => {
    const page = await round1(t);
    await page.evaluate(() => { book.addSheet("Round 1 to make", { A1: "mine" }); });
    for (const again of [1, 2]) {
      await press(page, "Print Round 1");
      await press(page, "Make the sheet");
      await button(page, "Make the sheet").waitFor({ state: "detached" });
      assert.deepEqual(await page.evaluate(() => book.sheets.map(s => s.name).filter(n => n.startsWith("Round"))), ["Round 1 to make", "Round 1 to make (2)"], `time ${again}`);
    }
    assert.equal(await value(page, "A1", "Round 1 to make"), "mine");
    assert.equal(await value(page, "A1", "Round 1 to make (2)"), "Round 1 to make");
  });

  test("New project says how, and changes nothing", async () => {
    const page = await round1(t), before = await page.evaluate(() => JSON.stringify(book.sheets));
    assert.equal((await buttons(page)).at(-1), "New project");
    await press(page, "New project");
    await says(page, "Each workbook holds one project.");
    await says(page, "Open a new workbook.");
    await press(page, "Done");
    await says(page, "Round 1");
    assert.equal(await page.evaluate(() => JSON.stringify(book.sheets)), before);
    await show(page, SETUP);
    await button(page, "Add an ingredient or setting").waitFor();
    assert.equal((await buttons(page)).at(-1), "New project");
    const example = await openPanel(t);
    await press(example, "See an example");
    await button(example, "Start my own project").waitFor();
    assert.ok(!(await buttons(example)).includes("New project"), "the example has its own way out");
  });

  test("closed and opened again, also elsewhere: the same step", async () => {
    const page = await round1(t);
    await type(page, FORMS, { G3: 5, H3: 6 });
    const saved = await page.evaluate(() => JSON.stringify({ sheets: book.sheets, active: book.active }));
    const other = await openPanel(t, { saved });
    await says(other, "Round 1");
    await says(other, "6 scores left");
  });

  test("Not scored lets a Round finish; a partly scored older one is named", async () => {
    const page = await round1(t);
    await type(page, FORMS, { ...SCORES, H6: "", J6: "x" });
    await button(page, "Generate Round 2").waitFor();
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
    await type(page, FORMS, { H4: "" });
    await says(page, "1 earlier not counted: Sweetness missing");
    await press(page, "Go to Formulation 2");
    assert.equal(await at(page), "Formulations!H4");
  });

  test("a changed amount is learned from; a mistake names its cell", async () => {
    const page = await round1(t);
    await type(page, FORMS, { ...SCORES, C3: 41.5 });
    await button(page, "Generate Round 2").waitFor();
    assert.equal((await questions(page, "check")).at(-1).rows[0].amounts.Flour, 41.5);
    await type(page, FORMS, { C3: "lots" });
    await says(page, 'Formulation 1: Flour is "lots". Enter only a number.');
    await press(page, "Go to cell");
    assert.equal(await at(page), "Formulations!C3");
  });

  test("an ingredient added later: one question for all older formulations", async () => {
    const page = await round1(t);
    await type(page, FORMS, SCORES);
    await type(page, SETUP, { A10: "Vanilla", C10: 0, D10: 2 });
    await says(page, "4 formulations have no amount");
    await press(page, "They had none");
    await button(page, "Generate Round 2").waitFor();
    assert.deepEqual([await value(page, "F2"), await value(page, "F3"), await value(page, "F6")], ["Vanilla", 0, 0]);
  });

  test("a measurement added later keeps the older formulations", async () => {
    const page = await round1(t);
    await type(page, FORMS, SCORES);
    await button(page, "Generate Round 2").waitFor();
    await type(page, SETUP, { F9: "Smell", G9: "Higher is better" });
    await page.waitForFunction(() => questions.at(-1).setup.measurements.length === 3);
    await button(page, "Generate Round 2").waitFor();
    assert.deepEqual((await questions(page, "check")).at(-1).rows.map(r => [r.state, r.without]), Array(4).fill(["scored", ["Smell"]]));
  });

  test("a renamed ingredient: asked, and either answer works", async () => {
    const page = await round1(t);
    await type(page, SETUP, { A7: "Oat flour" });
    await says(page, "Is Oat flour the new name of Flour?");
    await press(page, "Yes, same one");
    await says(page, "Round 1");
    assert.deepEqual([await value(page, "C2"), await value(page, "C3")], ["Oat flour", 40]);
    await type(page, SETUP, { A7: "Rye" });
    await press(page, "No, it is new");
    await says(page, "4 formulations have no amount");
    assert.deepEqual((await grid(page))[1].slice(2, 4), ["Rye", "Oat flour"]);
  });

  test("deleting or renumbering one of the best formulations does not stop the panel", async () => {
    const page = await round1(t);
    await type(page, FORMS, SCORES);
    await button(page, "Generate Round 2").waitFor();
    await page.evaluate(async () => { const c = book.sheet("Formulations").cells; for (const k of Object.keys(c)) if (/^[A-Z]6$/.test(k)) delete c[k]; c.B4 = 9; await book.tell("onChanged"); });
    await page.waitForFunction(() => /Formulation 9/.test(document.body.innerText) && !/Formulation 4/.test(document.body.innerText));
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
  });

  test("a moment when Excel cannot read the project does not bring back the start screen", async () => {
    const page = await round1(t), record = await page.evaluate(() => { const c = book.sheet("_FoodOptimizer").cells, was = c.A1; c.A1 = ""; return was; });
    await page.evaluate(() => book.tell("onChanged"));
    await page.waitForTimeout(600);
    assert.ok(!(await buttons(page)).includes("Start from scratch"));
    await page.evaluate(r => { book.sheet("_FoodOptimizer").cells.A1 = r; }, record);
    await type(page, FORMS, SCORES);
    await button(page, "Generate Round 2").waitFor();
  });

  test("a heading renamed on Formulations only: asked in the panel", async () => {
    const page = await round1(t);
    await type(page, FORMS, { C2: "Wheat flour" });
    await says(page, "Is Wheat flour still Flour?");
    await press(page, "Yes, same one");
    await says(page, "Round 1");
    assert.equal(await value(page, "C2"), "Flour");
  });

  test("own formulation, past formulations, Replace unscored", async () => {
    const page = await round1(t);
    assert.ok(!(await buttons(page)).some(b => /Add my own|past/.test(b)));
    await type(page, FORMS, { C7: 50, D7: 25, E7: 25, G4: 8 });
    await page.waitForFunction(() => book.value("Formulations", "B7") === 5 && book.value("Formulations", "A7") === "Own");
    await button(page, "Replace unscored").waitFor();
    await press(page, "Replace unscored");
    await says(page, "Formulation 1, Formulation 3, Formulation 4");
    await press(page, "Keep them");
    assert.equal((await grid(page)).length, 7);
    await press(page, "Replace unscored");
    await press(page, "Replace");
    await page.waitForFunction(() => book.grid("Formulations").some(r => r[1] === 8));
    assert.deepEqual((await grid(page)).slice(2).map(r => r[1]), [2, 5, 6, 7, 8]);
  });

  test("pasted past formulations count before Round 1", async () => {
    const page = await cookie(t);
    await press(page, "Paste past results");
    assert.equal(await at(page), "Formulations!C3");
    await type(page, FORMS, { C3: 50, D3: 25, E3: 25, G3: 5, H3: 6, C4: 44, D4: 28, E4: 28, G4: 6, H4: 6 });
    await says(page, "Best so far, out of 100");
    assert.deepEqual((await grid(page)).slice(2).map(r => r.slice(0, 2)), [["Past", 1], ["Past", 2]]);
    assert.ok(!(await buttons(page)).includes("Paste past results"), "only until there are some");
    await button(page, "Generate Round 1").waitFor();
  });

  test("two people at once: nothing is written over", async () => {
    const page = await cookie(t, { mode: "thinking" });
    await press(page, "Generate Round 1");
    await says(page, "Generating Round 1");
    await page.waitForFunction(() => questions.some(q => q.do === "ask"));
    await page.evaluate(() => Object.assign(book.sheet("Formulations").cells, { A3: 1, B3: 1, C3: 50, D3: 25, E3: 25 }));
    await says(page, "Round 1 was added by someone else, so nothing was changed. Score that Round first.");
    assert.equal((await grid(page)).length, 3);
  });

  test("limits that leave nothing: the engine's words, and a button to the cell", async () => {
    const page = await cookie(t);
    await page.evaluate(() => { window.answer = { check: { problem: { message: "Default batch size 100 is out of reach", about: ["size"] } } }; });
    await type(page, SETUP, { B3: 100.5 });
    await says(page, "Default batch size 100 is out of reach");
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!B3");
    await page.evaluate(() => { window.answer = { ask: { problem: { message: "No formulation meets all the limits", about: null } } }; });
    await type(page, SETUP, { B3: 100 });
    await press(page, "Generate Round 1");
    await says(page, "No formulation meets all the limits");
    await button(page, "Generate Round 1").waitFor();
  });

  const calculated = (page, name, text) => page.waitForFunction(([n, t]) => { const g = book.grid("Setup"), k = g[5].indexOf("Calculation"); return k > 0 && g.find(r => r[0] === n)[k] === t; }, [name, text]);

  test("amounts in %: chosen in Step 1, used everywhere, and weighed out in g on the print sheet", async () => {
    const page = await openPanel(t);
    await press(page, "Start from scratch");
    await type(page, SETUP, { B7: "%" });
    await says(page, "Such as Salt, %, 0 to 2, or Baking time, min, 10 to 16.");
    await type(page, SETUP, { A7: "Flour", C7: 40, D7: 60, A8: "Butter", C8: 20, D8: 30, A9: "Sugar", C9: 10, D9: 30, F7: "Crispness", G7: "Higher is better" });
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual([await value(page, "B3", SETUP), await value(page, "F2")], [100, "Total (%)"]);
    await show(page, SETUP);
    await press(page, "Limit");
    await page.getByLabel("At most (%)").waitFor();
    await press(page, "Cancel");
    await press(page, "See what’s being used");
    assert.match(await page.locator("main").innerText(), /Flour: 40 to 60 %/);
    await press(page, "Done");
    await press(page, "Generate Round 1");
    await press(page, "Print Round 1");
    await page.getByLabel("Batch size to weigh out (g)").fill("500");
    await press(page, "Make the sheet");
    await page.waitForFunction(() => book.active === "Round 1 to make");
    const sheet = await grid(page, "Round 1 to make");
    assert.deepEqual([sheet[1][0], sheet[3][0], Math.round(sheet[7][1])], ["500 g of each", "Ingredient (g)", 500]);
    await show(page, FORMS);
    await press(page, "Print Round 1");
    await press(page, "Make the sheet");
    await page.waitForFunction(() => book.grid("Round 1 to make")[3][0] === "Ingredient (%)");
  });

  test("a calculation: the usual ones by choice, and one's own built from names", async () => {
    const page = await cookie(t), how = x => page.locator("#calc-how").selectOption({ label: x }), of = x => page.locator("#calc-of").selectOption(x);
    await show(page, SETUP);
    await press(page, "Calculation");
    await says(page, "Makes up the rest of the batch.");
    await of("Sugar");
    await press(page, "Add");
    await calculated(page, "Sugar", "Fill to total");
    assert.deepEqual((await grid(page, SETUP))[8].slice(0, 4), ["Sugar", "g", 10, 30]);
    await press(page, "Calculation");
    await says(page, "Replaces its Lowest and Highest.");
    await of("Butter");
    await press(page, "Add");
    await says(page, "Enter a percentage above 0.");
    await page.getByLabel("% of these together").fill("2,5");
    await press(page, "Add");
    await says(page, "Choose at least one ingredient");
    await page.getByRole("checkbox", { name: "Flour" }).check();
    await press(page, "Add");
    await calculated(page, "Butter", "2.5% of Flour");
    assert.deepEqual((await grid(page, SETUP))[7].slice(0, 4), ["Butter", "g", "", ""]);
    for (const [choice, label, n, names, text] of [["% of ingredients", "% of these together", "5", ["Flour", "Sugar"], "5% of (Flour + Sugar)"], ["% of batch", "% of the batch", "1.5", [], "1.5% of batch size"], ["Fixed amount together", "Together, in g", "80", ["Flour"], "80 - Flour"]]) {
      await press(page, "Calculation");
      await of("Butter"); await how(choice);
      await page.getByLabel(label).fill(n);
      for (const name of names) await page.getByRole("checkbox", { name }).check();
      await press(page, "Add");
      await calculated(page, "Butter", text);
    }
    await press(page, "Calculation");
    await of("Butter"); await how("Write my own");
    for (const b of ["Flour", "×"]) await press(page, b);
    await page.keyboard.type("0.5");
    assert.equal(await page.getByLabel("Calculation").inputValue(), "Flour × 0.5");
    await page.evaluate(() => { window.answer = { calculation: { problem: { message: "Butter: not like this", about: null } } }; });
    await press(page, "Add");
    await says(page, "Butter: not like this");
    assert.equal(await page.getByLabel("Calculation").inputValue(), "Flour × 0.5", "still there to correct");
    await page.evaluate(() => { window.answer = null; });
    await press(page, "Add");
    await calculated(page, "Butter", "Flour × 0.5");
  });

  test("cost or nutrition, just shown: which values it waits for, on both sheets, without holding up a Round", async () => {
    const page = await cookie(t);
    await show(page, SETUP);
    await press(page, "Cost or nutrition");
    await page.getByLabel("Name and unit").fill("Protein (%)");
    await page.getByLabel("Use it to").selectOption("show");
    assert.equal(await page.getByLabel("Name and unit").inputValue(), "Protein (%)", "kept");
    await press(page, "Add");
    await says(page, "Protein (%) needs a number for 3 ingredients. Enter 0 where there is none.");
    await type(page, SETUP, { E7: 12 });
    await says(page, "Protein (%) needs a number for Butter and Sugar. Enter 0 where there is none.");
    await show(page, FORMS);
    await press(page, "Fill in Protein (%)");
    assert.equal(await at(page), "Setup!E8");
    await type(page, SETUP, { E8: 1, E9: 0 });
    await page.getByText("needs a number for").waitFor({ state: "detached" });
    await button(page, "Generate Round 1").waitFor();
    await press(page, "Cost or nutrition");
    await page.getByLabel("Name and unit").fill("protein (%)");
    await page.getByLabel("At least").fill("5");
    await press(page, "Add");
    await page.waitForFunction(() => questions.at(-1).setup.limits.length === 1);
    assert.equal((await grid(page, SETUP))[5].filter(h => h === "Protein (%)").length, 1, "the column it has is put to use");
  });

  test("a limit on ingredients, a limit on cost, and a scored cost with a scale of its own", async () => {
    const page = await cookie(t);
    await show(page, SETUP);
    await press(page, "Limit");
    await press(page, "Add");
    await says(page, "Choose at least one ingredient");
    await page.getByLabel("Flour").check(); await page.getByLabel("Butter").check();
    await page.getByLabel("At most").fill("80");
    await press(page, "Add");
    await press(page, "Cost or nutrition");
    await page.getByLabel("Name and unit").fill("Cost ($/kg)");
    await press(page, "Add");
    await says(page, "Enter At least, At most or both.");
    await page.getByLabel("At most").fill("4");
    await press(page, "Add");
    await says(page, "Enter Cost ($/kg) for Flour. A limit or score uses it.");
    assert.equal(await page.getByText(" of 3: ").count(), 0, "not back to a step it has nothing to do with");
    assert.equal(await at(page), "Setup!E7");
    await type(page, SETUP, { E7: 1, E8: 9 });
    await says(page, "Enter Cost ($/kg) for Sugar. A limit or score uses it.");
    await type(page, SETUP, { E9: 1 });
    await button(page, "Generate Round 1").waitFor();
    await press(page, "Cost or nutrition");
    await page.getByLabel("Name and unit").fill("Cost ($/kg)");
    await page.getByLabel("Use it to").selectOption("score");
    await page.getByLabel("Scoring").selectOption("Lower is better");
    await press(page, "Add");
    await page.waitForFunction(() => questions.at(-1).do === "check" && questions.at(-1).setup.measurements.length === 3);
    const q = (await questions(page, "check")).at(-1);
    assert.deepEqual(q.setup.limits.map(l => [l.on ?? l.property, l.high]), [[["Flour", "Butter"], 80], ["Cost ($/kg)", 4]]);
    const { line, ...m } = q.setup.measurements[2];
    assert.deepEqual(m, { name: "Cost ($/kg)", goal: "Lower is better", target: null, share: null, min: 1.23, max: 5.68, property: true });
    await button(page, "Generate Round 1").waitFor();
  });

  test("an ingredient in another unit is pointed out, and holds nothing up", async () => {
    const page = await cookie(t);
    await type(page, SETUP, { A10: "Milk", B10: "mL", C10: 10, D10: 25 });
    await says(page, "Milk is in mL, so it isn’t in the total (g).");
    await says(page, "4 ingredients, 2 measurements");
    await press(page, "Go to Milk");
    assert.equal(await at(page), "Setup!B10");
    await press(page, "Generate Round 1");
    await says(page, "Round 1");
    const heads = (await grid(page))[1], row = (await grid(page))[2], n = h => row[heads.indexOf(h)];
    assert.ok(n("Total (g)") === 70 && n("Milk") === 10, "made, but not added up");
    await show(page, FORMS);
    await page.getByText("Milk is in mL").waitFor({ state: "detached" });
    await press(page, "Print Round 1");
    await page.getByLabel("Batch size to weigh out (g)").fill("200");
    await press(page, "Make the sheet");
    await page.waitForFunction(() => book.active === "Round 1 to make");
    const made = await grid(page, "Round 1 to make");
    assert.deepEqual([made[3][0], made[7][0], made[8].slice(0, 2)], ["Ingredient (g)", "Milk (mL)", ["Total", 200]]);
    assert.ok(Math.abs(made[7][1] - 10 * 200 / 70) < .1, "weighed out for the same batch");
  });

  test("a Target value that is not used is pointed out, with a way to it", async () => {
    const page = await cookie(t);
    await type(page, SETUP, { H7: 7 });
    await says(page, "Crispness: Target value isn’t used with Higher is better. To aim for 7, choose Closer to target is better.");
    await button(page, "Generate Round 1").waitFor();
    await press(page, "Go to cell");
    assert.equal(await at(page), "Setup!H7");
    await type(page, SETUP, { G7: "Closer to target is better" });
    await page.getByText("isn’t used").waitFor({ state: "detached" });
  });

  test("an amount with a comma that can mean two things is not guessed", async () => {
    const page = await round1(t);
    await press(page, "Print Round 1");
    await page.getByLabel("Batch size to weigh out (g)").fill("1,000");
    await press(page, "Make the sheet");
    await says(page, "\"1,000\" can mean 1000 or 1.000. Enter one of those.");
    assert.equal(await page.evaluate(() => book.sheets.some(s => /to make/.test(s.name))), false);
  });

  test("a unit is shown as text, never as part of the page", async () => {
    const page = await cookie(t), bad = "<a href=//x id=bad>g</a>";
    await type(page, SETUP, { B7: bad, B8: bad, B9: bad });
    for (const [open, back] of [["See what’s being used", "Done"], ["Limit", "Cancel"], ["Calculation", "Cancel"]]) {
      await press(page, open);
      assert.equal(await page.locator("#bad").count(), 0, open);
      await press(page, back);
    }
    await press(page, "Generate Round 1");
    await says(page, "Round 1");
    await press(page, "Print Round 1");
    assert.equal(await page.locator("#bad").count(), 0, "print");
  });

  test("a project that Excel cannot read at first is found by itself, without a change in the workbook", async () => {
    const saved = await (await cookie(t)).evaluate(() => { const s = book.sheets.find(s => s.name === "_FoodOptimizer"); s.later = s.cells; s.cells = {}; return JSON.stringify({ sheets: book.sheets, active: book.active }); });
    const page = await openPanel(t, { saved });
    await says(page, "New here?");
    await page.waitForTimeout(300);
    await page.evaluate(() => { const s = book.sheets.find(s => s.name === "_FoodOptimizer"); s.cells = s.later; });
    await button(page, "Generate Round 1").waitFor();
  });

  test("pre-mix parts: one after another, with or without percentages, and never in the way", async () => {
    const page = await cookie(t);
    await show(page, SETUP);
    await press(page, "Pre-mix parts");
    await page.getByLabel("Pre-mix").selectOption("Sugar");
    await press(page, "Add");
    await says(page, "Enter a part, such as Salt.");
    await page.getByLabel("Part").fill("Cane");
    await press(page, "Add");
    await page.getByText("Cane").waitFor();
    assert.equal(await page.evaluate(() => document.activeElement.id), "part");
    await page.getByLabel("Part").fill("Vanilla"); await page.getByLabel("% (optional)").fill("5");
    await press(page, "Add");
    await page.getByText("Vanilla 5 %").waitFor();
    await press(page, "Done");
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual((await grid(page, SETUP)).slice(6, 8).map(r => r.slice(-3)), [["Sugar", "Cane", ""], ["Sugar", "Vanilla", 5]]);
  });

  test("Paste past results says how the columns must run, and what is optional has a heading", async () => {
    const page = await cookie(t);
    await show(page, SETUP);
    await says(page, "Optional");
    await press(page, "Paste past results");
    await says(page, "One formulation per row, with columns in this order:");
    assert.match(await page.locator("main").innerText(), /Flour\nButter\nSugar\nTotal \(g\) \(can be blank\)\nCrispness\nSweetness/);
    assert.equal(await at(page), "Formulations!C3");
    await press(page, "Done");
  });

  test("Check what was read lists everything, with a way to what was not used", async () => {
    const page = await round1(t);
    await type(page, FORMS, { G3: 5, H3: 6, L2: "Vendor", L3: "Acme" });
    await press(page, "See what’s being used");
    const text = await page.locator("main").innerText();
    for (const part of ["3 ingredients", "Flour: 40 to 60 g", "2 measurements", "Sweetness: target 6, scale 0 to 10", "1 scored formulation used", "3 not used", "Crispness is blank", "1 column of your own, left alone", "Vendor", "Default batch size"]) assert.ok(text.includes(part), part);
    await press(page, "Formulation 2 Crispness is blank");
    assert.equal(await at(page), "Formulations!G4");
  });

  test("the example: the real pilot, its own next Rounds, and its end", async () => {
    const page = await openPanel(t);
    await press(page, "See an example");
    await button(page, "Generate Round 7").waitFor();
    assert.deepEqual([(await grid(page)).length, await value(page, "C3"), await value(page, "Q3"), await value(page, "A20")], [20, 53.13, "Random start", 6]);
    await says(page, "A real yogurt pilot, six Rounds in. See what it suggested next.");
    await says(page, "Rated by 5 trained panelists.");
    const main = page => page.locator("main button.p").allInnerTexts();
    assert.deepEqual(await main(page), ["Generate Round 7"]);
    for (let r = 7; r <= 10; r++) {
      await press(page, `Generate Round ${r}`);
      await button(page, "Fill in the pilot’s scores").waitFor();
      assert.deepEqual(await main(page), ["Fill in the pilot’s scores"]);
      assert.ok(!(await buttons(page)).includes("Next empty score"));
      await press(page, "Fill in the pilot’s scores");
      await button(page, "Fill in the pilot’s scores").waitFor({ state: "detached" });
      await button(page, "Start my own project").waitFor();
      assert.deepEqual(await main(page), ["Start my own project"]);
      assert.equal((await buttons(page)).filter(b => b === "Start my own project").length, 1);
    }
    await says(page, "The pilot ended at Round 10.");
    assert.deepEqual((await grid(page)).at(-1).slice(0, 14), [10, 30, 50.38, 42, 1.28, 0, 1.29, 2.6, .15, 97.7, 11.5, 4, 3.5, 13].map(v => v));
    assert.equal((await questions(page, "ask")).length, 0, "nothing made up");
  });

  test("from the example to a project of one's own, in the same workbook", async () => {
    const page = await openPanel(t);
    await page.evaluate(() => { book.addSheet("My trials", { A1: "mine" }); });
    await press(page, "See an example");
    await press(page, "Start my own project");
    await says(page, "Removes the example. Your other sheets stay.");
    await press(page, "Keep the example");
    await press(page, "Review Round 6");
    await page.waitForFunction(() => book.active === "Review");
    await press(page, "Start my own project");
    await press(page, "Remove example and start");
    await button(page, "Start from scratch").waitFor();
    assert.deepEqual(await page.evaluate(() => book.sheets.map(s => s.name)), ["My trials"]);
    await press(page, "Start from scratch");
    await says(page, "Step 1 of 3: Ingredients");
  });

  test("the sheet to print has room for scores and notes; printed once, scoring comes first", async () => {
    const page = await round1(t);
    await press(page, "Print Round 1");
    await page.evaluate(() => { window.mains = []; new MutationObserver(() => mains.push(document.querySelector("main button.p")?.innerText)).observe(document.getElementById("view"), { childList: true }); });
    await press(page, "Make the sheet");
    await page.waitForFunction(() => book.active === "Round 1 to make");
    assert.deepEqual((await grid(page, "Round 1 to make")).slice(-5).map(r => r.slice(0, 3)), [["Total", 70, 73], ["", "", ""], ["Scores", "", ""], ["Crispness (0 to 10)", "", ""], ["Sweetness (0 to 10)", "", ""], ["Notes", "", ""]].slice(1));
    assert.ok(await page.evaluate(() => { const rows = book.grid("Round 1 to make"), n = rows.findIndex(r => r[0] === "Notes") + 1; return book.look("Round 1 to make", `B${n}`, "borders.EdgeBottom.style"); }), "lines to write on");
    await page.waitForFunction(() => document.querySelector("main button.p")?.innerText === "Next empty score");
    assert.equal((await buttons(page)).filter(b => b === "Print Round 1").length, 1, "it can be printed again");
    assert.ok(!(await page.evaluate(() => mains)).includes("Print Round 1"), "not even for a moment");
    await type(page, FORMS, SCORES);
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
    assert.equal((await buttons(page))[0], "Print Round 2");
  });

  test("Copy a set-up: from the examples without results, or from a workbook", async () => {
    const page = await openPanel(t);
    await press(page, "Copy a set-up");
    await page.getByLabel("From").selectOption("burger");
    await press(page, "Copy into this workbook");
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual([(await grid(page)).length, (await grid(page, SETUP))[6].slice(0, 6), await value(page, "E8", SETUP)], [2, ["Textured protein", "g", 9, 14, "", 5.2], "2.2 * Textured protein"]);
    const other = await openPanel(t);
    await press(other, "Copy a set-up");
    await other.getByLabel("From").selectOption("file");
    await press(other, "Copy into this workbook");
    await says(other, "Choose a workbook first");
    await other.getByLabel("Workbook (.xlsx)").setInputFiles({ name: "x.xlsx", mimeType: "", buffer: Buffer.from("not a zip at all, but longer than twenty-two bytes") });
    await press(other, "Copy into this workbook");
    await says(other, "This is not an .xlsx file. Open it in Excel and save it as Excel Workbook (.xlsx).");
  });

  test("Review and a sheet to print", async () => {
    const page = await openPanel(t);
    await press(page, "See an example");
    await press(page, "Review Round 6");
    await page.waitForFunction(() => book.active === "Review");
    const charts = await page.evaluate(() => book.sheet("Review").charts.map(c => c.name));
    assert.deepEqual(charts, ["Best so far", "Against targets", "Amounts"]);
    assert.deepEqual([await value(page, "A2", "Review"), (await grid(page, "Review"))[48].slice(0, 3)], ["As of Round 6. Score is out of 100.", [1, 1, 29.5]]);
    await show(page, FORMS);
    await press(page, "Print Round 6");
    await page.getByLabel("Batch size to weigh out (g)").fill("500");
    await press(page, "Make the sheet");
    await page.waitForFunction(() => book.active === "Round 6 to make");
    const made = await grid(page, "Round 6 to make");
    assert.deepEqual([made[1][0], made[3], made.find(r => r[0] === "Total")], ["500 g of each", ["Ingredient (g)", "Formulation 16", "Formulation 17", "Formulation 18"], ["Total", 500, 500, 500]]);
  });

  test("a weight typed wrong is pointed out, and does not stop anything", async () => {
    const page = await round1(t);
    await type(page, FORMS, { ...SCORES, C3: 40, D3: 30, E3: 30, C4: 466, D4: 24, E4: 30, C5: 45, D5: 25, E5: 30, C6: 50, D6: 25, E6: 25 });
    await says(page, "Formulation 2 adds up to 520 g, not 100 g.");
    await button(page, "Generate Round 2").waitFor();
    await press(page, "Go to Formulation 2");
    assert.equal(await at(page), "Formulations!C4");
    await type(page, FORMS, { C4: 46 });
    await page.waitForFunction(() => !/adds up to/.test(document.body.innerText));
  });

  test("a new limit shows which formulations are outside it", async () => {
    const page = await round1(t);
    await type(page, FORMS, { G3: 5, H3: 6, C3: 60, C4: 45, C5: 45, C6: 45, D3: 25, D4: 30, D5: 30, D6: 22 });
    await type(page, SETUP, { F7: "Crispness" });
    await show(page, SETUP);
    await press(page, "Limit");
    await page.getByLabel("Flour").check(); await page.getByLabel("Butter").check();
    await page.getByLabel("At most").fill("70");
    await press(page, "Add");
    await show(page, FORMS);
    await says(page, "2 unscored formulations are outside a limit.");
    await button(page, "Best so far: Formulation 1, 11.0").waitFor();
    await type(page, FORMS, { G4: 7, H4: 6, G5: 3, H5: 5, G6: 9, H6: 4 });
    await says(page, "Best so far, out of 100");
    assert.ok((await buttons(page)).some(b => /^Formulation 2, outside a limit\n13.0/.test(b)));
    await press(page, "Add cost, limits or ingredients");
    assert.equal(await page.evaluate(() => book.active), "Setup");
  });

  test("a suggestion changed at the bench is not suggested again as it was", async () => {
    const page = await round1(t);
    await type(page, FORMS, { ...SCORES, C3: 47 });
    await button(page, "Generate Round 2").waitFor();
    await press(page, "Generate Round 2");
    await says(page, "Round 2");
    assert.deepEqual((await questions(page, "ask")).at(-1).retired, [{ Flour: 40, Butter: 20, Sugar: 10 }]);
  });

  test("the engine: honest progress, a click before it is ready, and trouble explained", async () => {
    const page = await cookie(t, { mode: "slow" });
    await page.evaluate(() => engineStep(.42));
    assert.deepEqual([await page.locator("#percent").innerText(), await page.locator("#doing").innerText()], ["42%", "Getting ready… You can use the sheet."]);
    await press(page, "Generate Round 1");
    await says(page, "Starts when ready.");
    await page.evaluate(() => engineReady());
    await says(page, "Round 1");
    assert.equal(await page.locator("#wait").isVisible(), false);

    const broken = await openPanel(t, { mode: "broken" });
    await says(broken, "Could not load. Check your connection.");
    await says(broken, "egbo.zip is missing");
    await button(broken, "Start from scratch").waitFor();
    await broken.evaluate(() => { window.engineMode = ""; });
    await press(broken, "Try again");
    await broken.locator("#trouble").waitFor({ state: "hidden" });
  });

  test("typing in a cell holds the panel back, without a message", async () => {
    const page = await cookie(t);
    await page.evaluate(() => { book.editing = true; Object.assign(book.sheet("Setup").cells, { D7: "" }); book.tell("onChanged"); });
    await page.waitForTimeout(500);
    assert.equal(await page.locator(".err:visible").count(), 0);
    await page.evaluate(() => { book.editing = false; });
    await says(page, "Flour: enter Highest");
  });

  test("a click while a cell is still being typed in says what to do, then carries on by itself, on the web and on a computer", async () => {
    for (const how of ["web", true]) {
      const page = await round1(t);
      await press(page, "Print Round 1");
      await page.waitForTimeout(400);
      await page.evaluate(how => { book.editing = how; }, how);
      await press(page, "Make the sheet");
      await says(page, "Waiting for Excel. If you were typing in a cell, click another cell.");
      await page.evaluate(() => { book.editing = false; });
      await page.waitForFunction(() => book.active === "Round 1 to make");
      await button(page, "Make the sheet").waitFor({ state: "detached" });
      assert.equal(await page.getByText("Waiting for Excel. If you were typing in a cell, click another cell.").count(), 0);
    }
  });

  test("a protected workbook and a page outside Excel are explained", async () => {
    const page = await openPanel(t);
    await page.evaluate(() => { book.refuse = "AccessDenied"; });
    await press(page, "Start from scratch");
    await says(page, "This workbook is protected. Unprotect it, then try again.");
    const outside = await openPanel(t, { host: null });
    await says(outside, "Open this in Excel.");
  });

  test("one main button at a time, labels for everything, light and dark", async () => {
    const page = await round1(t);
    assert.equal(await page.locator("button.p:visible").count(), 1);
    await page.evaluate(() => { document.documentElement.classList.add("dark"); });
    assert.notEqual(await page.evaluate(() => getComputedStyle(document.body).backgroundColor), "rgb(255, 255, 255)");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "nothing wider than the panel");
  });
});

const COOKIES = [["Cookie trials"], [], ["Trial", "Flour", "Butter", "Crispness"], ["C-01", 60, 40, 4], ["C-02", 55, 45, 6], ["C-03", 58, 42, "burnt"]];
const workbook = rows => JSON.stringify({ active: "Trials", selected: "A1", sheets: [{ id: "{mine}", name: "Trials", formats: [], checks: [], rules: [], hidden: {}, charts: [],
  cells: Object.fromEntries(rows.flatMap((r, i) => r.map((v, j) => [String.fromCharCode(65 + j) + (i + 1), v]))) }] });
inBothBrowsers(t => {
  test("Use my existing data: check each column, then go on with a new Setup", async () => {
    const page = await openPanel(t, { saved: workbook(COOKIES) }), mine = () => page.evaluate(() => JSON.stringify(book.sheets[0])), before = await mine();
    await press(page, "Use my existing data");
    await says(page, "2 formulations to use");
    await page.getByText('Row 6, C-03: Crispness is "burnt"').waitFor();
    assert.deepEqual(await page.locator(".map label").allInnerTexts(), ["Trial", "Flour", "Butter", "Crispness"]);
    assert.notEqual(await mine(), before, "coloured");
    await press(page, "Cancel");
    await button(page, "Use my existing data").waitFor();
    assert.equal(await mine(), before);
    await press(page, "Use my existing data");
    await page.getByLabel("Crispness").selectOption("Ignore");
    await says(page, "3 formulations to use");
    await press(page, "Use this data");
    await says(page, "Set at least one column to Measurement, such as a taste score.");
    await page.getByLabel("Crispness").selectOption("Measurement");
    await press(page, "Use this data");
    await says(page, "Crispness: choose how it’s scored");
    assert.equal(await mine(), before, "the sheet itself is as it was");
    await type(page, SETUP, { G7: "", F7: "Crispness" });
    await page.evaluate(() => { const s = book.sheet("Setup"), k = Object.keys(s.cells).find(a => s.cells[a] === "Scoring"); s.cells[k.replace("6", "7")] = "Higher is better"; return book.tell("onChanged"); });
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual((await grid(page)).slice(2).map(r => [r[0], r[1], r[2], r[4], r[5], r[8]]), [["Past", 1, 60, 100, 4, "C-01"], ["Past", 2, 55, 100, 6, "C-02"]]);
  });

  test("a typed range, and a sheet without a table", async () => {
    const page = await openPanel(t, { saved: workbook([["Milk"], ["Eggs"]]) });
    await press(page, "Use my existing data");
    await says(page, "Your table should look like this");
    await page.getByLabel(/^Table on Trials/).fill("nonsense");
    await page.keyboard.press("Enter");
    await says(page, "Enter the cells of your table with its headings, like A3:I10.");
  });
});

inBothBrowsers(t => {
  test("Copy a set-up from another workbook: read here, with or without its formulations", async () => {
    const from = await round1(t);
    await type(from, FORMS, SCORES);
    await button(from, "Generate Round 2").waitFor();
    const sheets = await from.evaluate(() => Object.fromEntries(book.sheets.map(s => [s.name, book.grid(s.name)])));
    const file = { name: "cookies.xlsx", mimeType: "", buffer: makeXlsx(sheets) };
    const copy = async (page, rows) => {
      await press(page, "Copy a set-up");
      await page.getByLabel("From").selectOption("file");
      if (rows) await page.getByLabel("Bring its formulations and scores").check();
      await page.getByLabel("Workbook (.xlsx)").setInputFiles(file);
      await press(page, "Copy into this workbook");
    };
    const page = await openPanel(t);
    await copy(page, false);
    await button(page, "Generate Round 1").waitFor();
    assert.deepEqual([(await grid(page, SETUP))[7].slice(0, 5), (await grid(page)).length], [["Butter", "g", 20, 30, ""], 2]);
    const both = await openPanel(t);
    await copy(both, true);
    await button(both, "Generate Round 2").waitFor();
    assert.deepEqual((await grid(both)).slice(2).map(r => r.slice(0, 8)), (await grid(from)).slice(2).map(r => r.slice(0, 8)));
    const none = await openPanel(t);
    file.buffer = makeXlsx({ Sheet1: [["hello"]] });
    await copy(none, false);
    await says(none, "That workbook has no Food Optimizer project. To use a plain table, open it and choose Use my existing data.");
    file.buffer = Buffer.concat([Buffer.from("d0cf11e0a1b11ae1", "hex"), Buffer.alloc(600)]);
    await press(none, "Cancel");
    await copy(none, false);
    await says(none, "This file is password-protected or an old .xls. In Excel, remove any password and save it as Excel Workbook (.xlsx).");
  });
});
