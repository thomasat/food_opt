import assert from "node:assert/strict";
import { test } from "node:test";
import { inBothBrowsers, openPanel } from "./browsers.mjs";
import { built } from "./built.mjs";
import { makeXlsx } from "./make-xlsx.mjs";

const OFFICE = "https://officeapis.public.onecdn.static.microsoft/", MARK = /zebra|7\.123/i;

inBothBrowsers(t => {
  test("everything the plugin does, with the real engine: nothing from the workbook is sent anywhere", async () => {
    const seen = [], wait = { timeout: 30000 };
    const page = await openPanel(t, { engine: "real", watch: r => seen.push(r) }), press = name => page.getByRole("button", { name, exact: true }).click(wait);
    const type = (sheet, cells) => page.evaluate(async ([s, c]) => { Object.assign(book.sheet(s).cells, c); await book.tell("onChanged"); }, [sheet, cells]), show = s => page.evaluate(async s => { book.active = s; await book.tell("onActivated"); }, s);
    await press("Start from scratch");
    await page.getByText("Enter your first ingredient").waitFor();
    await type("Setup", { B3: 100, A7: "Zebra flour", C7: 40, D7: 60, A8: "Zebra butter", C8: 20, D8: 30, A9: "Zebra sugar", C9: 1, D9: 90, F7: "Zebra crunch", G7: "Higher is better" });
    await page.getByRole("button", { name: "Generate Round 1", exact: true }).waitFor(wait);
    await show("Setup");
    await press("Calculation");
    await page.locator("#calc-of").selectOption("Zebra butter");
    await page.locator("#calc-how").selectOption("of");
    await page.getByLabel("% of these together").fill("50"); await page.getByRole("checkbox", { name: "Zebra flour" }).check();
    await press("Add");
    await press("Calculation");
    await page.locator("#calc-of").selectOption("Zebra sugar");
    await page.locator("#calc-how").selectOption("fill");
    await press("Add");
    await press("Cost or nutrition");
    await page.getByLabel("Name and unit").fill("Zebra cost");
    await page.getByLabel("At most").fill("6.5");
    await press("Add");
    await page.waitForFunction(() => book.value("Setup", "F6") === "Zebra cost");
    await type("Setup", { F7: 7.123, F8: 2, F9: 1 });
    await press("Cost or nutrition");
    await page.getByLabel("Name and unit").fill("Zebra cost");
    await page.getByLabel("Use it to").selectOption("score");
    await press("Add");
    await page.waitForFunction(() => book.grid("Setup").some(r => r.includes("Lower is better") && r.at(-1) > 0), null, wait);
    await press("Generate Round 1");
    await page.getByRole("button", { name: "Next empty score", exact: true }).waitFor(wait);
    const rows = await page.evaluate(() => book.grid("Formulations").slice(2));
    for (const [, , flour, butter, sugar, total] of rows) assert.ok(Math.abs(butter - flour / 2) <= .0501 && Math.abs(flour + butter + sugar - 100) < 1e-6 && Math.abs(total - 100) < 1e-6);
    await type("Formulations", { H3: 5, H4: 7.123, H5: 6, H6: 3 });
    await press("Review Round 1");
    await page.waitForFunction(() => book.active === "Review");
    await press("Print Round 1");
    await press("Make the sheet");
    await page.waitForFunction(() => book.active === "Round 1 to make");
    await press("Generate Round 2");
    await page.getByRole("button", { name: "Next empty score", exact: true }).waitFor(wait);
    const saved = makeXlsx(await page.evaluate(() => Object.fromEntries(book.sheets.map(s => [s.name, book.grid(s.name)]))));

    await page.evaluate(() => { book.sheets.length = 0; const s = book.addSheet("Zebra trials", { A1: "Zebra", B1: "Water", C1: "Taste", A2: 1, B2: 2, C2: 3, A3: 7.123, B3: 3, C3: 4 }); book.active = s.name; book.selected = "A1"; return book.tell("onDeleted"); });
    await press("Use my existing data");
    await press("Use this data");
    await page.getByText("Taste: choose how it’s scored").waitFor();
    await page.evaluate(() => { book.sheets.length = 0; book.addSheet("Sheet1"); return book.tell("onDeleted"); });      // Excel always keeps one sheet
    await press("Copy a set-up");
    await page.getByLabel("From").selectOption("file");
    await page.getByLabel("Workbook (.xlsx)").setInputFiles({ name: "zebra.xlsx", mimeType: "", buffer: saved });
    await press("Copy into this workbook");
    await page.getByRole("button", { name: "Generate Round 1", exact: true }).waitFor(wait);

    assert.ok(seen.some(r => r.url().endsWith("/py/pyodide.asm.wasm")), "the worker's requests are watched too");
    for (const r of seen) {
      const url = r.url();
      if (url.startsWith(`blob:${new URL(t.site.url).origin}/`)) continue;                 // made and read on this page: how the worker starts
      assert.ok(url.startsWith(t.site.url) || url.startsWith(OFFICE), url);
      assert.equal(r.method(), "GET", url);
      assert.equal(r.postData(), null, url);
      assert.equal(new URL(url).search, "", url);
      assert.doesNotMatch(decodeURIComponent(url), MARK);
    }
    // Even code inside the engine cannot contact another address.
    const [worker] = page.workers();
    for (const place of [page, worker])
      assert.equal(await place.evaluate(() => fetch("https://example.com/", { mode: "no-cors" }).then(() => "sent", () => "blocked")), "blocked");
    // And nothing is kept in the browser.
    assert.deepEqual(await page.evaluate(async () => [localStorage.length, sessionStorage.length, document.cookie, (await indexedDB.databases()).length]), [0, 0, "", 0]);
  });
}, built);                                   // the folder that people get, served as GitHub serves it
