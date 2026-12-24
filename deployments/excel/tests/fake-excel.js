// A stand-in for the parts of Office.js the plugin uses. As in Excel, changes happen at sync(), a value can be read
// only after load() and sync(), and a refused change stops everything after it. Tests look at globalThis.book.
(() => {
  const book = globalThis.book = { sheets: [], active: null, refuse: null, editing: false, selected: null, events: {}, calls: 0, log: [] };
  const letters = c => (c >= 26 ? letters(Math.floor(c / 26) - 1) : "") + String.fromCharCode(65 + c % 26);
  const index = s => [...s].reduce((t, x) => t * 26 + x.charCodeAt(0) - 64, 0) - 1;
  const ROWS = 1048576, COLUMNS = 16384, key = (r, c) => `${letters(c)}${r + 1}`;
  const box = a => {
    a = a.replace(/\$/g, "");
    let m = /^([A-Z]+)(\d+)(?::([A-Z]+)(\d+))?$/.exec(a);
    if (m) return [m[2] - 1, index(m[1]), (m[4] ?? m[2]) - 1, index(m[3] ?? m[1])];
    if (m = /^([A-Z]+):([A-Z]+)$/.exec(a)) return [0, index(m[1]), ROWS - 1, index(m[2])];
    if (m = /^(\d+):(\d+)$/.exec(a)) return [m[1] - 1, 0, m[2] - 1, COLUMNS - 1];
    throw new Refused("InvalidArgument", a);
  };
  class Refused extends Error { constructor(code, what = "") { super(`${code} ${what}`.trim()); this.code = code; } }
  const place = k => { const [r, c] = box(k); return [r, c]; };
  const isBlank = v => v === undefined || v === "";

  // Our own formulas only: the total, and an average by weight. Rows are the formula's own, as after a sort.
  function show(sheet, r, c) {
    let v = sheet.cells[key(r, c)];
    if (v && typeof v === "object") v = v.v;
    if (typeof v === "string" && v.startsWith("'")) return v.slice(1);      // as Excel: the rest is text, whatever it looks like
    if (typeof v !== "string" || !v.startsWith("=")) return v ?? "";
    const areas = text => text.split(",").flatMap(a => { const [, c1, , c2] = box(a); return Array.from({ length: c2 - c1 + 1 }, (_, i) => c1 + i); });
    const count = /COUNT\(([^)]*)\)/.exec(v), columns = count ? areas(count[1]) : [];
    const amounts = columns.map(k => show(sheet, r, k)), numbers = amounts.filter(a => typeof a === "number");
    const total = numbers.reduce((a, b) => a + b, 0);
    if (/^=IF\(COUNT/.test(v)) return numbers.length ? total : "";
    const there = /COUNTIFS\('((?:[^']|'')+)'!(\S+?),([A-Z]+)\$(\d+):[A-Z]+\$\d+,'(?:[^']|'')+'!(\S+?),"<>"\)/.exec(v);
    if (!there) throw new Error(`fake-excel cannot work out ${v}`);
    const setup = book.sheets.find(s => s.name === there[1].replace(/''/g, "'")), [r1, names, r2] = box(there[2]), [, values] = box(there[5]);
    if (numbers.length < columns.length) return "";
    let sum = 0;
    for (const [i, k] of columns.entries()) {
      const name = String(show(sheet, there[4] - 1, k)).toLowerCase();
      let row = -1;
      for (let q = r1; q <= r2; q++) if (String(setup.cells[key(q, names)] ?? "").toLowerCase() === name) row = q;
      const value = row < 0 ? "" : setup.cells[key(row, values)];
      if (isBlank(value)) return "";
      sum += amounts[i] * value;
    }
    return total ? sum / total : "";
  }
  let made = 0;
  book.addSheet = (name, cells = {}) => { const s = { id: `{${++made}}`, name, cells, formats: [], checks: [], rules: [], hidden: {}, visibility: "Visible", charts: [], frozen: null }; book.sheets.push(s); return s; };
  book.sheet = name => book.sheets.find(s => s.name === name);
  book.value = (name, a) => show(book.sheet(name), ...place(a));
  book.grid = name => { const s = book.sheet(name), all = Object.keys(s.cells).filter(k => !isBlank(s.cells[k])).map(place); if (!all.length) return [];
    return Array.from({ length: 1 + Math.max(...all.map(p => p[0])) }, (_, r) => Array.from({ length: 1 + Math.max(...all.map(p => p[1])) }, (_, c) => show(s, r, c))); };
  const inside = (a, r, c) => { const b = box(a); return r >= b[0] && r <= b[2] && c >= b[1] && c <= b[3]; };
  book.look = (name, a, what) => book.sheet(name).formats.findLast(f => f.what === what && inside(f.address, ...place(a)))?.value;
  book.check = (name, a) => Object.assign({}, ...book.sheet(name).checks.filter(f => inside(f.address, ...place(a))).map(f => f.value));
  // A person typing: Excel tells the plugin about it.
  book.type = (name, a, v) => { book.sheet(name).cells[a] = v; return book.tell("onChanged"); };
  book.tell = what => Promise.all((book.events[what] ?? []).map(f => f({ type: what, source: "Local" })));

  // Moves everything on a sheet when rows or columns are put in or taken out.
  function shift(sheet, address, by, drop) {
    const [r1, c1, r2, c2] = box(address), rows = by === "Down" || by === "Up", n = rows ? r2 - r1 + 1 : c2 - c1 + 1, sign = drop ? -1 : 1;
    const move = (r, c) => rows ? (c < c1 || c > c2 || r < r1 ? [r, c] : drop && r <= r2 ? null : [r + sign * n, c])
      : (r < r1 || r > r2 || c < c1 ? [r, c] : drop && c <= c2 ? null : [r, c + sign * n]);
    const cells = {};
    for (const [k, v] of Object.entries(sheet.cells)) { const to = move(...place(k)); if (to) cells[key(...to)] = v; }
    sheet.cells = cells;
    const whole = rows ? c1 === 0 && c2 === COLUMNS - 1 : r1 === 0 && r2 === ROWS - 1;
    if (whole && !rows) for (const list of [sheet.formats, sheet.checks, sheet.rules]) for (const f of list) {
      const b = box(f.address); if (b[1] >= c1) b[1] += sign * n; if (b[3] >= c1) b[3] += sign * n;
      f.address = b[2] === ROWS - 1 ? `${letters(b[1])}:${letters(b[3])}` : `${key(b[0], b[1])}:${key(b[2], b[3])}`;
    }
  }

  function context() {
    let queue = [];
    const later = f => queue.push(f);
    const change = f => later(() => { if (book.refuse) throw new Refused(book.refuse); f(); });
    const loadable = (target, read) => {
      const got = {};
      for (const k of Object.keys(read)) Object.defineProperty(target, k, { configurable: true, get() {
        if (!(k in got)) throw new Refused("PropertyNotLoaded", k);
        return got[k];
      } });
      target.load = names => { for (const n of [names].flat().flatMap(s => s.split(","))) {
        const k = n.trim().split("/")[0];
        if (!(k in read)) throw new Error(`fake-excel has no ${k}`);
        later(() => { got[k] = read[k](); });
      } return target; };
      return target;
    };
    // Anything set below this object is kept under its path, such as "fill.color".
    const setter = (put, path = "") => new Proxy({}, { get: (_, k) => k === "getItem" ? name => setter(put, `${path}${name}.`) : setter(put, `${path}${String(k)}.`), set: (_, k, v) => { change(() => put(`${path}${String(k)}`, v)); return true; } });
    const range = (sheet, address, missing = () => false) => {
      const area = () => box(address());
      const write = grid => change(() => {
        const [r1, c1, r2, c2] = area(), list = Array.isArray(grid) ? grid : null;
        if (list && (list.length !== r2 - r1 + 1 || list.some(g => g.length !== c2 - c1 + 1))) throw new Refused("InvalidArgument", address());
        if (!list) throw new Error("fake-excel: write a grid");
        for (const v of list.flat()) if (v === null || v === undefined || Number.isNaN(v)) throw new Error(`fake-excel: ${v} written to ${address()}`);
        list.forEach((row, i) => row.forEach((v, j) => { sheet().cells[key(r1 + i, c1 + j)] = v; }));
      });
      const format = (what, value) => sheet().formats.push({ address: address(), what, value });
      const it = {
        format: Object.assign(setter(format), {}),
        clear(what) { change(() => { const [r1, c1, r2, c2] = area();
          if (what === "Contents") for (const k of Object.keys(sheet().cells)) { const [r, c] = place(k); if (r >= r1 && r <= r2 && c >= c1 && c <= c2) delete sheet().cells[k]; }
          else if (what === "Formats") sheet().formats = sheet().formats.filter(f => { const b = box(f.address); return !(b[1] >= c1 && b[3] <= c2 && b[0] >= r1 && b[2] <= r2); });
          else throw new Refused("InvalidArgument", what); }); },
        insert(by) { change(() => shift(sheet(), address(), by, false)); },
        delete(by) { change(() => shift(sheet(), address(), by, true)); },
        select() { later(() => { sheet(); book.selected = address(); }); },
        conditionalFormats: {
          add(type) { const rule = { address: null, type }; change(() => { rule.address = address(); sheet().rules.push(rule); });
            return { custom: setter((what, v) => { rule[what] = v; }) }; },
          load() { later(() => { this.items = sheet().rules.map((rule, i) => ({ type: rule.type, delete: () => change(() => { if (i >= sheet().rules.length) throw new Refused("InvalidArgument", "Parameter out of range"); sheet().rules.splice(i, 1); }),
            custom: { rule: { load() { later(() => { this.formula = rule["rule.formula"]; }); } } } })); }); },
          clearAll() { change(() => { const [r1, c1, r2, c2] = area(); sheet().rules = sheet().rules.filter(f => { const b = box(f.address); return !(b[1] >= c1 && b[3] <= c2 && b[0] >= r1 && b[0] <= r2); }); }); },
        },
      };
      const checks = setter((what, value) => {
        if (what === "rule") { const [kind, r] = Object.entries(value)[0]; if (kind === "list" && r.source.length > 255) throw new Refused("InvalidArgument", "list"); }
        if (what === "prompt" && value.message.length > 255) throw new Refused("InvalidArgument", "prompt");
        const rule = what === "rule" && Object.values(value)[0];                // a limit left undefined, as real Excel says it
        if (rule && ("formula1" in rule && rule.formula1 === undefined || rule.operator?.endsWith("Between") && rule.formula2 === undefined))
          throw new Refused("InvalidArgument", "The argument is invalid or missing or has an incorrect format.");
        if (book.refuseChecks === sheet().name) throw new Refused("InvalidArgument", "Parameter out of range");
        sheet().checks.push({ address: address(), value: { [what]: value } });
      });
      it.dataValidation = new Proxy({}, { get: (_, k) => k === "clear" ? () => change(() => { sheet().checks = sheet().checks.filter(f => { const b = box(f.address), a = area(); return !(b[1] >= a[1] && b[3] <= a[3]); }); }) : checks[k],
        set: (_, k, v) => { checks[k] = v; return true; } });
      loadable(it, { isNullObject: missing, address: () => `${sheet().name}!${address()}`,
        values: () => { const [r1, c1, r2, c2] = area(); return Array.from({ length: r2 - r1 + 1 }, (_, i) => Array.from({ length: c2 - c1 + 1 }, (_, j) => show(sheet(), r1 + i, c1 + j))); },
        formulas: () => { const [r1, c1, r2, c2] = area(); return Array.from({ length: r2 - r1 + 1 }, (_, i) => Array.from({ length: c2 - c1 + 1 }, (_, j) => { const v = sheet().cells[key(r1 + i, c1 + j)]; return v?.f ?? v ?? ""; })); },
        rowIndex: () => area()[0], columnIndex: () => area()[1], rowCount: () => area()[2] - area()[0] + 1, columnCount: () => area()[3] - area()[1] + 1 });
      Object.defineProperty(it, "values", { get: Object.getOwnPropertyDescriptor(it, "values").get, set: write });
      Object.defineProperty(it, "formulas", { get: Object.getOwnPropertyDescriptor(it, "formulas").get, set: write });
      Object.defineProperty(it, "numberFormat", { set: v => change(() => format("numberFormat", v)) });
      Object.defineProperty(it, "columnHidden", { set: v => change(() => { const [, c1, , c2] = area(); for (let c = c1; c <= c2; c++) sheet().hidden[letters(c)] = v; }) });
      return it;
    };
    const chartProxy = find => {
      const must = () => { const c = find(); if (!c) throw new Refused("ItemNotFound"); return c; };
      const node = path => new Proxy({}, {
        get: (_, k) => k === "getItemAt" ? i => node(`${path} ${i}`)
          : k === "add" ? name => { let i; change(() => { const c = must(); i = c.count = (c.count ?? 0) + 1; c[`series ${i - 1}.name`] = name; }); return new Proxy({}, {
              get: (_, q) => ["setValues", "setXAxisValues"].includes(q) ? r => change(() => { must()[`series ${i - 1} ${q === "setValues" ? "values" : "x"}`] = r.addressNow(); }) : setter((w, v) => { must()[`series ${i - 1}.${String(q)}.${w}`] = v; }),
              set: (_, q, v) => { change(() => { must()[`series ${i - 1}.${String(q)}`] = v; }); return true; } }); }
          : k === "setValues" || k === "setXAxisValues" ? r => change(() => { must()[`${path} ${k === "setValues" ? "values" : "x"}`] = r.addressNow(); })
          : node(`${path}.${String(k)}`),
        set: (_, k, v) => { change(() => { must()[`${path}.${String(k)}`] = v; }); return true; },
      });
      const base = loadable({ delete() { change(() => { const c = must(); for (const s of book.sheets) if (s.charts.includes(c)) s.charts.splice(s.charts.indexOf(c), 1); }); }, setPosition(a, b) { change(() => { must().at = `${a}:${b}`; }); } }, { isNullObject: () => !find() });
      return new Proxy(base, { get: (t, k) => k in t ? t[k] : node(String(k)), set: (_, k, v) => { change(() => { must()[k] = v; }); return true; } });
    };
    const sheetProxy = find => {
      const must = () => { const s = find(); if (!s) throw new Refused("ItemNotFound"); return s; };
      const area = f => { const r = range(must, f); r.addressNow = f; return r; };
      const used = valuesOnly => { const all = Object.entries(must().cells).filter(([, v]) => !isBlank(v)).map(([k]) => place(k));
        if (!valuesOnly) all.push(...must().formats.filter(f => f.what === "fill.color").map(f => box(f.address).slice(0, 2)));
        if (!all.length) return null; const r = all.map(p => p[0]), c = all.map(p => p[1]);
        return `${key(Math.min(...r), Math.min(...c))}:${key(Math.max(...r), Math.max(...c))}`; };
      const it = loadable({
        getRange: a => area(() => a ?? "A1:XFD1048576"),
        getUsedRangeOrNullObject: valuesOnly => range(must, () => used(valuesOnly) ?? "A1", () => !used(valuesOnly)),
        freezePanes: { freezeRows(n) { change(() => { must().frozen = n; }); }, freezeAt(r) { change(() => { must().frozen = r.addressNow(); }); } },
        activate() { later(() => { book.active = must().name; }); },
        delete() { change(() => { const s = must(); if (s.visibility === "Visible" && book.sheets.filter(x => x.visibility === "Visible").length < 2) throw new Refused("InvalidOperation", "the last sheet"); if (s.visibility === "VeryHidden") throw new Refused("InvalidOperation", "very hidden"); if (book.active === s.name) book.active = book.sheets.find(x => x !== s && x.visibility === "Visible").name; book.sheets.splice(book.sheets.indexOf(s), 1); }); },
        charts: { getItemOrNullObject: name => chartProxy(() => must().charts.find(c => c.name === name)),
          add(type, source, by) { const chart = { type, source: source.addressNow(), by, count: 1 }; change(() => { must().charts.push(chart); }); return chartProxy(() => chart); } },
      }, { name: () => find()?.name, id: () => find()?.id, isNullObject: () => !find() });
      Object.defineProperty(it, "visibility", { set: v => change(() => { must().visibility = v; }) });
      it.pageLayout = setter((what, v) => { (must().page ??= {})[what] = v; });
      Object.defineProperty(it, "showGridlines", { set: v => change(() => { must().gridlines = v; }) });
      return it;
    };
    const event = what => ({ add(f) { later(() => { (book.events[what] ??= []).push(f); }); } });
    const byName = name => () => book.sheets.find(s => s.name.toLowerCase() === String(name).toLowerCase() || s.id === name);
    return {
      workbook: { worksheets: Object.assign(loadable({}, { items: () => book.sheets.map(s => ({ name: s.name, id: s.id, visibility: s.visibility })) }), {
        add(name) { let one; change(() => {
          if (name.length > 31) throw new Refused("InvalidArgument");          // as Excel does
          if (byName(name)()) throw new Refused("ItemAlreadyExists");
          one = book.addSheet(name); }); return sheetProxy(() => one); },
        getItem: name => sheetProxy(byName(name)), getItemOrNullObject: name => sheetProxy(byName(name)), getActiveWorksheet: () => sheetProxy(byName(book.active)),
        onChanged: event("onChanged"), onActivated: event("onActivated"), onDeleted: event("onDeleted"), onSelectionChanged: event("onSelectionChanged"),
      }), getSelectedRange: () => range(byName(book.active), () => book.selected ?? "A1"),
        settings: { add(k, v) { change(() => { (book.settings ??= {})[k] = v; }); }, getItemOrNullObject: k => loadable({ delete() { change(() => { delete book.settings[k]; }); } }, { isNullObject: () => !(k in (book.settings ??= {})), value: () => book.settings[k] }) } },
      async sync() { book.calls += 1; await null; const now = queue; queue = []; for (const f of now) f(); },
    };
  }
  // As in Excel: refused while a cell is being typed in, unless the caller asked to wait. On the web ("web") every call just waits.
  const typing = async options => { while (book.editing) {
    if (!options?.delayForCellEdit && book.editing !== "web") throw new Refused("InvalidOperationInCellEditMode");
    await new Promise(r => setTimeout(r, 20));
  } };
  globalThis.Excel = { run: async (...given) => { const f = given.pop(); await typing(given[0]); const c = context(), out = await f(c); await c.sync(); return out; } };
  if (globalThis.officeMode !== "blocked") globalThis.Office = { context: { officeTheme: globalThis.officeTheme }, onReady: async f => { if (globalThis.officeMode === "silent") await new Promise(() => {}); const info = { host: globalThis.fakeHost === undefined ? "Excel" : globalThis.fakeHost }; f?.(info); return info; } };
})();
