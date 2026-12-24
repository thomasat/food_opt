import { after, before, describe } from "node:test";
import * as playwright from "playwright";
import { serve } from "../scripts/serve.mjs";

// Runs the same tests in Chromium (Windows, Edge, Chrome) and WebKit (Mac, Safari).
// `site`: {root, under} to serve another folder than src/, such as a built one.
export function inBothBrowsers(tests, site = null) {
  const one = name => describe(name, () => {
    const t = {};
    before(async () => {
      t.site = await serve({ port: 0, ...(site ? { root: (await site()).root } : {}) });
      if (site) t.site.url += (await site()).under;
      t.browser = await playwright[name].launch();
      t.newPage = async () => (await t.browser.newContext({ viewport: { width: 340, height: 700 } })).newPage();
    });
    after(async () => { await t.browser?.close(); await t.site?.close(); });
    tests(t);
  });
  describe("both browsers", { concurrency: 2 }, () => { one("chromium"); one("webkit"); });
}

const here = name => new URL(name, import.meta.url).pathname;

// The real panel page, with Excel (and, unless engine is "real", the engine) replaced.
export async function openPanel(t, { engine = "fake", mode = "", host = "Excel", watch = null, office = "", before = null, saved = null } = {}) {
  const page = await t.newPage();
  page.setDefaultTimeout(4000);
  if (watch) page.context().on("request", watch);
  await page.addInitScript(([m, h, o]) => { window.engineMode = m; window.fakeHost = h; window.officeMode = o; }, [mode, host, office]);
  await page.route("https://officeapis.public.onecdn.static.microsoft/**", r => r.fulfill({ path: here("fake-excel.js"), contentType: "text/javascript" }));
  if (saved) await page.addInitScript(s => { let set; Object.defineProperty(window, "book", { configurable: true, get: () => set, set(b) { set = Object.assign(b, JSON.parse(s)); } }); }, saved);
  if (engine === "fake") await page.route("**/engine.js", r => r.fulfill({ path: here("fake-engine.js"), contentType: "text/javascript" }));
  await before?.(page);
  await page.goto(t.site.url + "panel.html");
  return page;
}
