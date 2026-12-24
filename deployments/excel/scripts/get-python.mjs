// Puts the browser Python files in src/py: the core from the pyodide npm package,
// NumPy and SciPy from its CDN, each checked against the hash in the lock file.
// and egbo from this repository, without the parts a browser cannot use.
// They come as Python source, which every opening of the panel would have to translate first,
// so this translates them once, here. That more than halves the time to get ready.
import { createHash } from "node:crypto";
import { copyFile, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const from = new URL("../node_modules/pyodide/", import.meta.url);
const kept = new URL("../node_modules/.cache/food-optimizer/", import.meta.url);   // the files as downloaded
const to = new URL("../src/py/", import.meta.url);
const { version } = JSON.parse(await readFile(new URL("package.json", from)));
const lock = JSON.parse(await readFile(new URL("pyodide-lock.json", from)));

await mkdir(to, { recursive: true });
await mkdir(kept, { recursive: true });
for (const f of ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm"])
  await copyFile(new URL(f, from), new URL(f, to));

const wanted = new Set(), queue = ["numpy", "scipy"];
while (queue.length) {
  const name = queue.pop();
  if (wanted.has(name)) continue;
  wanted.add(name);
  queue.push(...lock.packages[name].depends);
}
const sha = data => createHash("sha256").update(data).digest("hex");
async function download(name) {
  const { file_name, sha256 } = lock.packages[name], target = new URL(file_name, kept);
  const have = await readFile(target).catch(() => null);
  if (have && sha(have) === sha256) return have;
  const reply = await fetch(`https://cdn.jsdelivr.net/pyodide/v${version}/full/${file_name}`);
  if (!reply.ok) throw new Error(`${file_name}: download failed (${reply.status})`);
  const data = Buffer.from(await reply.arrayBuffer());
  if (sha(data) !== sha256) throw new Error(`${file_name}: the hash does not match the lock file`);
  await writeFile(target, data);
  return data;
}

// The same Python that will run them does the translating.
const python = await loadPyodide({ indexURL: fileURLToPath(from) });
python.runPython(`
import importlib._bootstrap_external as external, zipfile

# A tenth of the download, and parts the loader would start for nothing.
unused = ["/scipy/%s/" % n for n in ("cluster", "datasets", "differentiate", "fftpack", "io", "odr", "signal")] + ["/tests/", ".pyi", ".pxd"]

def translate():
    with zipfile.ZipFile("/tmp/in.zip") as old, zipfile.ZipFile("/tmp/out.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as new:
        for item in old.infolist():
            if any(part in "/" + item.filename for part in unused):
                continue
            data = old.read(item)
            if item.filename.endswith(".py"):
                try:
                    data = bytes(external._code_to_timestamp_pyc(compile(data, item.filename, "exec", dont_inherit=True)))
                    item = zipfile.ZipInfo(item.filename + "c", (1980, 1, 1, 0, 0, 0))
                except SyntaxError:        # a few files are templates, not Python
                    pass
            new.writestr(item, data, zipfile.ZIP_DEFLATED)
`);
async function translate(name, data) {
  python.FS.writeFile("/tmp/in.zip", data);
  python.runPython("translate()");
  const made = python.FS.readFile("/tmp/out.zip");
  await writeFile(new URL(name, to), made);
  return sha(made);
}
await translate("python_stdlib.zip", await readFile(new URL("python_stdlib.zip", from)));
for (const name of wanted)
  lock.packages[name].sha256 = await translate(lock.packages[name].file_name, await download(name));

const egbo = new URL("../../../python-package/src/egbo/", import.meta.url);
const leftOut = ["_model.py", "_engine_torch.py", "mcp_server.py", "_claude_setup.py", "_projects.py"];
const sources = {};
for (const file of (await readdir(egbo)).sort())
  if (file.endsWith(".py") && !leftOut.includes(file)) sources[`egbo/${file}`] = await readFile(new URL(file, egbo), "utf8");
python.globals.set("sources", JSON.stringify(sources));
python.runPython(`
import json
with zipfile.ZipFile("/tmp/in.zip", "w") as made:
    for name, text in json.loads(sources).items():
        made.writestr(name, text)
translate()
`);
await writeFile(new URL("egbo.zip", to), python.FS.readFile("/tmp/out.zip"));
await writeFile(new URL("pyodide-lock.json", to), JSON.stringify(lock));
// What the panel counts while it downloads.
const files = {};
for (const name of ["pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip", "egbo.zip", ...[...wanted].map(n => lock.packages[n].file_name)])
  files[name] = (await readFile(new URL(name, to))).length;
await writeFile(new URL("files.mjs", to), `export const files = ${JSON.stringify(files)};\n`);
console.log(`Python files ready: ${[...wanted].join(", ")}, egbo`);
