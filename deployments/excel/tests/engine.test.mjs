import assert from "node:assert/strict";
import { readdir, readFile } from "node:fs/promises";
import { test } from "node:test";
import { SECURITY_POLICY, serve } from "../scripts/serve.mjs";
import { PILOT, burger, pilotRounds, yogurt } from "../src/setups.js";
import { inBothBrowsers } from "./browsers.mjs";

const request = { do: "ask", seed: 7, retired: [], ranges: {}, count: 4, next: 19,
  setup: { ...yogurt, measurements: yogurt.measurements.map(m => ({ ...m, property: false })), limits: yogurt.limits.map(l => ({ ...l, property: null, on: yogurt.ingredients.map(i => i.name) })) },
  rows: pilotRounds(1, 6).map(r => ({ ...r, state: "scored" })) };

async function barePage(t) {
  const page = await t.newPage();
  await page.route("**/bare.html", r => r.fulfill({ contentType: "text/html", body: "<!DOCTYPE html>",
    headers: { "Content-Security-Policy": SECURITY_POLICY } }));
  await page.goto(t.site.url + "bare.html");
  return page;
}
const start = page => page.evaluate(async () => {
  const { createEngine } = await import("/engine.js");
  window.events = [];
  window.steps = [];
  window.engine = createEngine({ onReady: s => events.push(["ready", s]), onStep: part => steps.push(part), onError: m => events.push(["error", m]) });
});
const event = (page, n, timeout) => page.waitForFunction(n => window.events[n], n, { timeout }).then(h => h.jsonValue());
const ask = (page, question) => page.evaluate(q => window.engine.ask(q), question);

test("the example is the pilot as recorded", async () => {
  const pilot = name => readFile(new URL(`../../../data/samples/yogurt_pilot/${name}`, import.meta.url), "utf8").then(t => t.trim().split(/\r?\n/).slice(1).map(l => l.split(",").map(Number)));
  const amounts = await pilot("yogurt_ingredient_data.csv"), ratings = await pilot("yogurt_sensory_data.csv");
  assert.deepEqual([PILOT.length, amounts.length, ratings.length], [30, 30, 30]);
  PILOT.forEach((p, i) => {
    p.slice(1, 8).forEach((v, j) => assert.ok(Math.abs(v - amounts[i][2 + j]) <= .0051, `${i} ${j}`));
    assert.deepEqual(p.slice(8), ratings[i].slice(2, 6));
  });
  assert.deepEqual(yogurt.measurements.map(m => m.target), ratings[0].slice(6));
});

test("the plugin runs the egbo package itself, without its PyTorch and Claude parts", async () => {
  const text = (await readFile(new URL("../src/py/egbo.zip", import.meta.url))).toString("latin1");
  for (const part of ["__init__", "optimizer", "_limits", "_formulas", "_model_light"]) assert.ok(text.includes(`egbo/${part}.pyc`), part);
  for (const part of ["_model.", "_engine_torch", "mcp_server", "_claude_setup", "_projects"]) assert.ok(!text.includes(`egbo/${part}`), part);
});

test("the Python files are translated in advance, so the browser does not do it at every start", async () => {
  const py = new URL("../src/py/", import.meta.url);
  const files = (await readdir(py)).filter(f => /\.whl$|\.zip$/.test(f));
  assert.equal(files.length, 4);
  for (const f of files) {
    const text = (await readFile(new URL(f, py))).toString("latin1");
    assert.match(text, /__init__\.pyc/, f);
    assert.doesNotMatch(text, /__init__\.py(?![ci])/, f);
  }
});

inBothBrowsers(t => {
  test("the next four yogurts are inside the ranges and total, and the best is the pilot's best", async () => {
    const page = await barePage(t);
    await start(page);
    const [checked, { rows, decimals, seconds }] = [await ask(page, { ...request, do: "check" }), await ask(page, request)];
    const scores = (await readFile(new URL("../../../data/samples/yogurt_pilot/yogurt_utility_per_recipe.csv", import.meta.url), "utf8")).trim().split(/\r?\n/).slice(1, 19).map(l => 100 * Number(l.split(",")[2]));
    checked.scores.forEach(([n, v]) => assert.ok(Math.abs(v - scores[n - 1]) < 1e-6, `${n}: ${v} ${scores[n - 1]}`));
    assert.deepEqual([rows.length, decimals], [4, 2]);
    for (const r of rows) {
      for (const i of yogurt.ingredients) assert.ok(r[i.name] >= i.low && r[i.name] <= i.high, `${i.name} ${r[i.name]}`);
      const total = Object.values(r).reduce((a, b) => a + b, 0);
      assert.ok(total >= 97.69 - 1e-9 && total <= 98.69 + 1e-9, `total ${total}`);
    }
    assert.equal(new Set(rows.map(r => JSON.stringify(r))).size, 4);
    assert.ok(seconds > 0);
    const [kind, ready] = await event(page, 0);
    assert.equal(kind, "ready");
    assert.ok(ready > 0);
    // Loading counts up from 0 to 1, then generating does, in small real steps.
    const steps = await page.evaluate(() => window.steps), again = steps.findIndex((v, i) => i && v < steps[i - 1]);
    for (const [what, part, most] of [["loading", steps.slice(0, again), .25], ["generating", steps.slice(again), .1]]) {
      assert.ok(part.length > 20, `${what}: ${part.length} steps`);
      assert.ok(part.every((v, i) => !i || v >= part[i - 1]), `${what} never goes back`);
      assert.ok(part.at(-1) > .97 && part.at(-1) <= 1, `${what} ends at ${part.at(-1)}`);
      assert.ok(part.every((v, i) => v - (part[i - 1] ?? 0) <= most), `${what} has no big jump`);
    }
  });

  test("on a slow first download the progress counts what has arrived, and loading does not give up while it moves", async () => {
    const slow = await serve({ port: 0, speed: 2.5e6 });
    try {
      const page = await t.newPage();
      await page.goto(`${slow.url}bare.html`);
      const { times, end } = await page.evaluate(async () => {
        const { createEngine } = await import("/engine.js"), started = performance.now(), times = [], now = () => performance.now() - started;
        await new Promise((ok, no) => createEngine({ limit: 2, onReady: ok, onStep: part => times.push([now(), part]), onError: m => no(new Error(m)) }));
        return { times, end: now() };
      });
      const at = share => times.findLast(([ms]) => ms <= share * end)?.[1] ?? 0;
      assert.ok(end > 2500, `${end} ms`);
      // The work itself is weighed as on an ordinary computer; this one may be faster.
      for (const share of [.3, .5, .7]) assert.ok(Math.abs(at(share) - share) < .3, `after ${share} of the time: ${at(share)}`);
      assert.ok(times.every(([, v], i) => !i || v >= times[i - 1][1]), "never goes back");
    } finally { await slow.close(); }
  });

  test("a browser that cannot pause Python, such as today's Safari, answers all the same", async () => {
    const page = await barePage(t);
    await page.route("**/engine-worker.mjs", async r => { const reply = await r.fetch(); await r.fulfill({ response: reply, body: `delete WebAssembly.Suspending; delete WebAssembly.promising; delete WebAssembly.SuspendError;\n${await reply.text()}` }); });
    await start(page);
    assert.equal((await ask(page, { ...request, do: "check" })).scores.length, 18);
    assert.equal((await ask(page, request)).rows.length, 4);
  });

  test("once loaded, it works without a connection", async () => {
    const page = await barePage(t);
    await start(page);
    await event(page, 0);
    await page.context().setOffline(true);
    assert.equal((await ask(page, request)).rows.length, 4);
  });

  test("same data and seed give the same formulations, also when asked twice at once", async () => {
    const page = await barePage(t);
    await start(page);
    const [first, second] = await page.evaluate(q => Promise.all([window.engine.ask(q), window.engine.ask(q)]), request);
    assert.deepEqual(first.rows, second.rows);
  });

  test("a refusal is an answer, and the next question still runs", async () => {
    const page = await barePage(t);
    await start(page);
    const wrong = { ...request, setup: { ...request.setup, size: 500 } };
    assert.match((await ask(page, wrong)).problem.message, /^Default batch size is 500 g, but the ingredients add up to/);
    assert.equal((await ask(page, request)).rows.length, 4);
  });

  test("the burger set-up gives a first Round: calculations, a pre-mix, a cost limit and a setting", async () => {
    const page = await barePage(t);
    await start(page);
    const setup = { ...burger, size: 100, limits: [{ ...burger.limits[0], on: null, property: burger.limits[0].text }], measurements: burger.measurements.map(m => ({ min: 0, max: 10, property: false, ...m })) };
    const { rows, problem } = await ask(page, { ...request, setup, rows: [], next: 1 });
    assert.equal(problem, undefined);
    for (const r of rows) {
      const { "Mixing time": mixing, ...amounts } = r;
      assert.ok(Number.isInteger(mixing) && mixing >= 45 && mixing <= 150);
      assert.ok(Math.abs(Object.values(amounts).reduce((a, b) => a + b, 0) - 100) < 1e-6);
      assert.ok(Math.abs(r["Hydration water"] - 2.2 * r["Textured protein"]) <= .0501);
      assert.ok(burger.ingredients.reduce((t, i) => t + (i.properties["Cost ($/kg)"] ?? 0) * r[i.name], 0) / 100 <= 2.4 + 1e-9);
    }
  });

  test("a missing engine file reports an error, and retry works", async () => {
    const page = await barePage(t);
    const missing = r => r.fulfill({ status: 404, body: "" });
    await page.context().route("**/py/**", missing);
    await start(page);
    assert.equal((await event(page, 0, 5000))[0], "error");
    await page.context().unroute("**/py/**", missing);
    await page.evaluate(() => window.engine.retry());
    assert.equal((await event(page, 1))[0], "ready");
  });

  test("an engine file that never arrives reports an error after a minute", async () => {
    const page = await barePage(t);
    await page.clock.install();
    await page.context().route("**/py/pyodide.mjs", () => {});
    await start(page);
    await page.clock.fastForward(61000);
    assert.deepEqual(await event(page, 0, 5000), ["error", "Loading stood still for 60 seconds"]);
  });
});
