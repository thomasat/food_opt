// Starts the Python worker and gives it one question at a time.
const LIMIT = 60;                            // seconds without any progress before giving up

export function createEngine({ onReady, onStep, onError, limit = LIMIT }) {
  let worker, waiting = null, clock;

  const settle = (how, value) => { const w = waiting; waiting = null; w?.[how](value); };
  const fail = message => {
    clearTimeout(clock);
    worker?.terminate();
    worker = null;
    settle("reject", new Error(message));
    onError(message);
  };
  const start = () => {
    worker?.terminate();
    let loading = true;
    const moving = () => { clearTimeout(clock); if (loading) clock = setTimeout(() => fail(`Loading stood still for ${limit} seconds`), limit * 1000); };
    moving();
    // Started from a line of our own text, the worker keeps to this page's rule to contact no one else; started from its file it would not.
    const line = URL.createObjectURL(new Blob([`import ${JSON.stringify(new URL("./engine-worker.mjs", import.meta.url).href)};`], { type: "text/javascript" }));
    worker = new Worker(line, { type: "module" });
    worker.onerror = e => { e.preventDefault(); fail(e.message || "The engine stopped"); };
    worker.onmessage = ({ data }) => {
      if (data.kind === "ready") { loading = false; moving(); onReady(data.seconds); }
      else if (data.kind === "step") { moving(); onStep(data.part); }
      else if (data.kind === "failed") fail(data.message);
      else if (data.kind === "done") settle("resolve", data.result);
      else settle("reject", new Error(data.message));
    };
  };
  start();

  let last = Promise.resolve();
  return {
    // One after another: a question asked while another is being answered waits for it.
    ask: request => last = last.catch(() => {}).then(() => new Promise((resolve, reject) => {
      if (!worker) return reject(new Error("The engine is not loaded"));
      waiting = { resolve, reject };
      worker.postMessage(request);
    })),
    retry: start,
  };
}
