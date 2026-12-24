import assert from "node:assert/strict";
import { cp, mkdtemp, readdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { build } from "../scripts/build-site.mjs";
import { built } from "./built.mjs";

const HOME = "https://food-intelligence-lab.github.io/excel/";
const list = async (folder, from = folder) => (await Promise.all((await readdir(folder, { withFileTypes: true })).map(e => e.isDirectory() ? list(path.join(folder, e.name), from) : path.relative(from, path.join(folder, e.name))))).flat();
const site = async () => { const { root, under } = await built(); return path.join(root, under); };

test("the plugin file names only the permanent address, and every file it names is there", async () => {
  const folder = await site(), manifest = await readFile(path.join(folder, "manifest.xml"), "utf8"), files = await list(folder);
  assert.doesNotMatch(manifest, /localhost|test/i);
  const named = [...manifest.matchAll(/DefaultValue="(https:[^"]+)"/g)].map(m => m[1]).filter(u => !u.startsWith("https://github.com/thomasat/food_opt"));
  assert.ok(named.length >= 6);
  for (const url of named) { assert.ok(url.startsWith(HOME), url); assert.ok(files.includes(url.slice(HOME.length)), url); }
  const dev = await readFile(new URL("../manifest.dev.xml", import.meta.url), "utf8"), id = text => /<Id>(.+)<\/Id>/.exec(text)[1];
  assert.notEqual(id(manifest), id(dev));
  // Same buttons and names in both, apart from the address and that one is for testing.
  const plain = text => text.replace(/<!--[\s\S]*?-->\s*/g, "").replace(/<Id>.*<\/Id>/, "").replace(/<(Version|DisplayName|Description)\b.*/g, "").replaceAll(HOME, "/").replaceAll("https://localhost:3000/", "/");
  assert.equal(plain(manifest), plain(dev));
});

test("the page asks only for files beside it, all of one version", async () => {
  const folder = await site(), page = await readFile(path.join(folder, "panel.html"), "utf8"), files = await list(folder);
  const asked = [...page.matchAll(/(?:src|href)="([^"]+)"/g)].map(m => m[1]).filter(u => !u.startsWith("https://officeapis."));
  const [version] = new Set(asked.map(u => u.split("/")[0]));
  assert.match(version, /^v-[0-9a-f]{12}$/);
  for (const u of asked) { assert.ok(u.startsWith(`${version}/`), u); assert.ok(files.includes(u), u); }
  // everything but the page, the plugin file and the icons is in that folder, so an old page never gets new files
  assert.deepEqual(files.filter(f => !f.startsWith(version) && !f.startsWith("icons")).sort(), ["licenses.txt", "manifest.xml", "panel.html"]);
  for (const f of ["panel.js", "engine-worker.mjs", "python/project.py", "py/egbo.zip", "py/pyodide.asm.wasm", "py/files.mjs"]) assert.ok(files.includes(`${version}/${f}`), f);
  for (const f of files.filter(f => /\.(js|mjs|css)$/.test(f) && !f.includes("/py/"))) assert.doesNotMatch(await readFile(path.join(folder, f), "utf8"), /localhost/, f);
});

test("a changed file gets a new version folder, an unchanged build the same", async () => {
  const work = await mkdtemp(path.join(tmpdir(), "food-optimizer-src-")), from = path.join(work, "src"), name = async out => (await readdir(path.join(out, "excel"))).find(f => f.startsWith("v-"));
  await cp(new URL("../src/", import.meta.url), from, { recursive: true });
  const builds = [];
  for (const k of [1, 2, 3]) { if (k === 3) await writeFile(path.join(from, "panel.css"), "main{}"); await build(path.join(work, `${k}`), from); builds.push(await name(path.join(work, `${k}`))); }
  assert.equal(builds[0], builds[1]);
  assert.notEqual(builds[1], builds[2]);
});
