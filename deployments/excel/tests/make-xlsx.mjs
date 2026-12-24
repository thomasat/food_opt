// The smallest .xlsx that Excel itself would open, from {sheet name: grid}. Compressed, as Excel's own files are.
import { deflateRawSync } from "node:zlib";

const xml = s => String(s).replace(/[&<>"]/g, c => `&#${c.charCodeAt()};`), letter = c => (c >= 26 ? letter(Math.floor(c / 26) - 1) : "") + String.fromCharCode(65 + c % 26);
export function makeXlsx(sheets) {
  const words = [], names = Object.keys(sheets), word = s => { if (!words.includes(s)) words.push(s); return words.indexOf(s); };
  const files = Object.fromEntries(names.map((n, i) => [`xl/worksheets/sheet${i + 1}.xml`, `<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>${sheets[n].map((row, r) => `<row r="${r + 1}">${row.map((v, c) =>
    v === "" || v === null ? "" : typeof v === "number" ? `<c r="${letter(c)}${r + 1}"><v>${v}</v></c>` : `<c r="${letter(c)}${r + 1}" t="s"><v>${word(v)}</v></c>`).join("")}</row>`).join("")}</sheetData></worksheet>`]));
  files["xl/sharedStrings.xml"] = `<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">${words.map(w => `<si><r><t>${xml(w.slice(0, 1))}</t></r><r><t xml:space="preserve">${xml(w.slice(1))}</t></r></si>`).join("")}</sst>`;
  files["xl/workbook.xml"] = `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>${names.map((n, i) => `<sheet name="${xml(n)}" sheetId="${i + 1}" r:id="rId${i + 1}"/>`).join("")}</sheets></workbook>`;
  files["xl/_rels/workbook.xml.rels"] = `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">${names.map((_, i) => `<Relationship Id="rId${i + 1}" Type="x" Target="worksheets/sheet${i + 1}.xml"/>`).join("")}</Relationships>`;
  const local = [], central = [];
  let at = 0;
  for (const [name, text] of Object.entries(files)) {
    const plain = Buffer.from(text), packed = deflateRawSync(plain), title = Buffer.from(name), head = Buffer.alloc(30), entry = Buffer.alloc(46);
    head.writeUInt32LE(0x04034b50, 0); head.writeUInt16LE(8, 8); head.writeUInt32LE(packed.length, 18); head.writeUInt32LE(plain.length, 22); head.writeUInt16LE(title.length, 26);
    entry.writeUInt32LE(0x02014b50, 0); entry.writeUInt16LE(8, 10); entry.writeUInt32LE(packed.length, 20); entry.writeUInt32LE(plain.length, 24); entry.writeUInt16LE(title.length, 28); entry.writeUInt32LE(at, 42);
    local.push(head, title, packed);
    central.push(entry, title);
    at += head.length + title.length + packed.length;
  }
  const list = Buffer.concat(central), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(Object.keys(files).length, 8); end.writeUInt16LE(Object.keys(files).length, 10); end.writeUInt32LE(list.length, 12); end.writeUInt32LE(at, 16);
  return Buffer.concat([...local, list, end]);
}
