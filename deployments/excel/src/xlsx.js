// Reads Setup and Formulations out of a chosen .xlsx, on this computer, with the browser's own zip and XML readers.
import { createSheetsContent } from "./book.js";
import { read } from "./read.js";

const NOT_OURS = "That workbook has no Food Optimizer project. To use a plain table, open it and choose Use my existing data.";

async function unzip(buffer) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer);
  let end = buffer.byteLength - 22;
  while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end -= 1;
  if (end < 0) throw new Error(view.byteLength > 8 && view.getUint32(0) === 0xd0cf11e0 ? "This file is password-protected or an old .xls. In Excel, remove any password and save it as Excel Workbook (.xlsx)." : "This is not an .xlsx file. Open it in Excel and save it as Excel Workbook (.xlsx).");
  const files = new Map();
  for (let i = 0, p = view.getUint32(end + 16, true); i < view.getUint16(end + 10, true); i++) {
    const [how, size, name, extra, comment, at] = [view.getUint16(p + 10, true), view.getUint32(p + 20, true), view.getUint16(p + 28, true), view.getUint16(p + 30, true), view.getUint16(p + 32, true), view.getUint32(p + 42, true)];
    files.set(new TextDecoder().decode(bytes.subarray(p + 46, p + 46 + name)), { how, size, at });
    p += 46 + name + extra + comment;
  }
  return async name => {
    const f = files.get(name);
    if (!f) return null;
    const from = f.at + 30 + view.getUint16(f.at + 26, true) + view.getUint16(f.at + 28, true), packed = bytes.subarray(from, from + f.size);
    const text = await new Response(f.how ? new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate-raw")) : packed).text();
    return new DOMParser().parseFromString(text, "application/xml");
  };
}
const all = (node, tag) => [...node.getElementsByTagNameNS("*", tag)];

export async function sheetsOf(file) {
  const open = await unzip(await file.arrayBuffer()), workbook = await open("xl/workbook.xml"), links = await open("xl/_rels/workbook.xml.rels");
  if (!workbook || !links) throw new Error("This is not an .xlsx file. Open it in Excel and save it as Excel Workbook (.xlsx).");
  const shared = await open("xl/sharedStrings.xml"), words = shared ? all(shared, "si").map(s => all(s, "t").filter(t => t.parentNode.localName !== "rPh").map(t => t.textContent).join("")) : [];
  const target = new Map(all(links, "Relationship").map(r => [r.getAttribute("Id"), r.getAttribute("Target").replace(/^\/?(xl\/)?/, "xl/")])), out = new Map();
  for (const s of all(workbook, "sheet")) {
    const id = s.getAttributeNS("http://schemas.openxmlformats.org/officeDocument/2006/relationships", "id") ?? s.getAttribute("r:id");
    out.set(s.getAttribute("name"), async () => {
      const grid = [], xml = await open(target.get(id));
      for (const c of all(xml, "c")) {
        const [, letters, row] = /^([A-Z]+)(\d+)$/.exec(c.getAttribute("r")), column = [...letters].reduce((t, x) => t * 26 + x.charCodeAt() - 64, 0) - 1, type = c.getAttribute("t"), v = all(c, "v")[0]?.textContent;
        const value = type === "s" ? words[v] : type === "inlineStr" ? all(c, "t").map(t => t.textContent).join("") : v === undefined ? "" : type === "b" ? v === "1" : type === "str" || type === "e" ? v : Number(v);
        const line = grid[row - 1] ??= [];
        line[column] = value;
      }
      const width = Math.max(1, ...Array.from(grid, r => r?.length ?? 0));
      return Array.from({ length: Math.max(1, grid.length) }, (_, r) => Array.from({ length: width }, (_, c) => grid[r]?.[c] ?? ""));
    });
  }
  return out;
}

export async function readFile(file, withRows) {
  const sheets = await sheetsOf(file), hidden = sheets.get("_FoodOptimizer");
  if (!hidden) throw new Error(NOT_OURS);
  let record;
  try { record = JSON.parse((await hidden()).map(r => r[0]).join("")); } catch { throw new Error(NOT_OURS); }
  const setup = sheets.get(record.setup?.name), forms = sheets.get(record.forms?.name);
  if (!setup || !forms) throw new Error(`The sheet ${setup ? record.forms?.name : record.setup?.name} is missing in that workbook. Bring it back there, then save it and choose it again.`);
  return createSheetsContent(read(await setup(), await forms(), record, { setup: record.setup.name, forms: record.forms.name }), record, withRows);
}
