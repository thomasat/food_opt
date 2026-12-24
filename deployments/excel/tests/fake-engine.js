// Answers at once in plain JavaScript, and remembers each question. In "slow" mode it waits for engineReady().
window.questions = [];
export function createEngine({ onReady, onStep, onError }) {
  let up, down, loaded;
  const ready = () => { up(); onReady(3.14); };
  const start = () => {
    loaded = new Promise((yes, no) => { up = yes; down = no; });
    loaded.catch(() => {});
    setTimeout(() => { if (window.engineMode === "broken") engineFails(); else if (window.engineMode !== "slow") ready(); });
  };
  window.engineReady = ready;
  window.engineStep = part => onStep(part);
  window.engineFails = () => { down(new Error("egbo.zip is missing")); onError("egbo.zip is missing"); };
  start();
  // Not the real scores: the sum of what was typed.
  const answers = {
    check: q => ({ scores: q.rows.filter(r => r.state === "scored").map(r => [r.number, Object.values(r.scores).reduce((a, b) => a + (b ?? 0), 0)]), filled: [], decimals: 1 }),
    ask: q => ({ rows: Array.from({ length: q.count }, (_, i) => Object.fromEntries(q.setup.ingredients.map(x => [x.name, (x.low ?? 5) + i]))), decimals: 1, seconds: .84 }),
    calculation: () => ({}), reach: () => ({ low: 1.234, high: 5.678 }),
  };
  return {
    async ask(q) {
      window.questions.push(q);
      await loaded;
      await new Promise(r => setTimeout(r, window.engineMode === "thinking" && q.do === "ask" ? 1500 : 5));
      return window.answer?.[q.do] ?? answers[q.do](q);
    },
    retry: start,
  };
}
