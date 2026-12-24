// Makes the folder that GitHub Pages serves. Everything the page loads sits in a folder named after its contents,
// so a page a browser kept never gets another version's files.
//   node scripts/build-site.mjs <folder>
import { createHash } from "node:crypto";
import { cp, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE = fileURLToPath(new URL("../src/", import.meta.url)), HERE = fileURLToPath(new URL("../", import.meta.url));
const LICENSES = `Food Optimizer for Excel runs these programs, unchanged apart from leaving out unused parts and translating Python source to bytecode.

Pyodide        MPL-2.0        source: https://github.com/pyodide/pyodide
Python         PSF-2.0        https://docs.python.org/3/license.html
NumPy          BSD-3-Clause   https://github.com/numpy/numpy/blob/main/LICENSE.txt
SciPy          BSD-3-Clause   https://github.com/scipy/scipy/blob/main/LICENSE.txt
OpenBLAS       BSD-3-Clause   https://github.com/OpenMathLib/OpenBLAS/blob/develop/LICENSE

The full NumPy and SciPy licenses are inside their .whl files, which open as zip files.
`;

export async function build(to, from = SOURCE) {
  const out = path.join(to, "excel"), hash = createHash("sha256");
  const files = (await readdir(from, { recursive: true, withFileTypes: true })).filter(e => e.isFile() && !e.name.startsWith("."))
    .map(e => path.relative(from, path.join(e.parentPath, e.name)).split(path.sep).join("/")).filter(f => !f.includes("__pycache__")).sort();
  for (const f of files) hash.update(f).update(createHash("sha256").update(await readFile(path.join(from, f))).digest());
  const version = `v-${hash.digest("hex").slice(0, 12)}`;
  await mkdir(out, { recursive: true });
  for (const f of files.filter(f => f !== "panel.html")) await cp(path.join(from, f), path.join(out, f.startsWith("icons/") ? "" : version, f), { recursive: true });
  const page = await readFile(path.join(from, "panel.html"), "utf8");
  await writeFile(path.join(out, "panel.html"), page.replace(/(src|href)="(?!https:)/g, `$1="${version}/`));
  await cp(path.join(HERE, "manifest.xml"), path.join(out, "manifest.xml"));
  await writeFile(path.join(out, "licenses.txt"), LICENSES);
  return version;
}
if (process.argv[1] === fileURLToPath(import.meta.url)) console.log(await build(path.resolve(process.argv[2] ?? "dist")));
