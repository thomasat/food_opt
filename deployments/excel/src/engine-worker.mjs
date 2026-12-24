// Python in the background, so the sheet stays responsive. Everything loads from our own files.
import { files } from "./py/files.mjs";                          // name: bytes
const started = performance.now();

// How much is done, from 0 to 1. Every step is finished work; the numbers are each part's share of
// the time, measured in Excel. Measure them again when Python, NumPy, SciPy or egbo changes.
const step = part => postMessage({ kind: "step", part });
// While loading, `worked` is that share; the files are fetched all at once and their bytes counted. How the two
// weigh against each other follows from the speed they arrive at. Kept files arrive at once and weigh next to nothing.
const WORK = 5;                                                  // seconds, on an ordinary computer
let worked = 0, bytes = 0, arrived = 0, shown = 0;
const total = Object.values(files).reduce((a, b) => a + b, 0);
function loading(part = worked) {
  worked = part;
  const got = Math.min(1, bytes / total), seconds = got < 1 ? got && (performance.now() - started) / 1000 / got : arrived ||= (performance.now() - started) / 1000;
  shown = Math.max(shown, (seconds * got + WORK * worked) / (seconds + WORK));
  step(shown);
}
const coming = new Map(Object.keys(files).map(name => {
  const url = new URL(`./py/${name}`, import.meta.url).href;
  let last = 0;
  const counted = () => new TransformStream({ transform(chunk, out) {
    bytes += chunk.length;
    out.enqueue(chunk);
    if (performance.now() - last > 100 || bytes >= total) { last = performance.now(); loading(); }
  } }, undefined, { highWaterMark: Infinity });                  // so a file nobody reads yet keeps arriving
  const reply = fetch(url).then(r => r.ok ? new Response(r.body.pipeThrough(counted()), { headers: { "Content-Type": r.headers.get("Content-Type") ?? "" } }) : r);
  reply.catch(() => {});                                         // whoever asks for it gets the error
  return [url, reply];
}));
const fetched = self.fetch.bind(self);
self.fetch = (what, how) => {                                    // the loader's own requests get the files already on their way
  const url = new URL(what.url ?? what, import.meta.url).href, reply = coming.get(url);
  coming.delete(url);
  return reply ?? fetched(what, how);
};
const PYTHON = .1, NUMPY = [.13, 13], SCIPY = [.22, .5, 92], MODULES = 693;

// NumPy is 13 compiled parts and SciPy 92. The loader starts them one after another; SciPy is unpacked in between.
async function countingParts(work) {
  const { instantiate } = WebAssembly;
  let started = 0;
  WebAssembly.instantiate = async (...given) => {
    const part = await instantiate.apply(WebAssembly, given);
    const [numpy, parts] = NUMPY, [from, to, more] = SCIPY;
    started += 1;
    loading(started <= parts ? PYTHON + (numpy - PYTHON) * started / parts
      : from + (to - from) * Math.min(1, (started - parts) / more));
    return part;
  };
  try { await work(); } finally { WebAssembly.instantiate = instantiate; }
}

const ready = (async () => {
  const { loadPyodide } = await import("./py/pyodide.mjs");
  const python = await loadPyodide({ indexURL: new URL("./py/", import.meta.url).href });
  loading(PYTHON);
  await countingParts(() => python.loadPackage(["numpy", "scipy"], { messageCallback() {} }));
  for (const file of ["py/egbo.zip", "python/project.py"]) {
    const name = file.split("/")[1], reply = await fetch(new URL(file, import.meta.url));
    if (!reply.ok) throw new Error(`${name} is missing`);
    python.FS.writeFile(name, new Uint8Array(await reply.arrayBuffer()));
  }
  let loaded = 0;
  // Squared, because the later modules take longer.
  const count = () => { if (++loaded % 7 === 0) loading(SCIPY[1] + (1 - SCIPY[1]) * Math.min(1, loaded / MODULES) ** 2); };
  // Python asks each finder for every module it loads; this one only counts.
  python.runPython(`
import sys
sys.path[:0] = [".", "egbo.zip"]
class Counter:
    def find_spec(self, *_): count()
counter = Counter()
sys.meta_path.insert(0, counter)
import project
sys.meta_path.remove(counter)
`, { globals: python.toPy({ count }) });
  return python.pyimport("project").run;
})();

ready.then(
  () => postMessage({ kind: "ready", seconds: (performance.now() - started) / 1000 }),
  e => postMessage({ kind: "failed", message: String(e.message ?? e) }));

onmessage = async ({ data: request }) => {
  try {
    const run = await ready;
    // "Promising" lets long work rest; a browser that cannot do that runs it in one go.
    const given = [JSON.stringify(request), request.do === "ask" ? step : () => {}];
    const answer = typeof WebAssembly.Suspending === "function" ? await run.callPromising(...given) : run(...given);
    postMessage({ kind: "done", result: JSON.parse(answer) });
  } catch (e) {
    // Python errors arrive as a traceback; its last line holds the message.
    const last = String(e.message ?? e).trim().split("\n").pop();
    postMessage({ kind: "refused", message: last.replace(/^\w+(\.\w+)*: /, "") });
  }
};
