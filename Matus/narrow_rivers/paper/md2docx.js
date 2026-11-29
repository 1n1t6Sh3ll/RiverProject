// Markdown (the subset paper_draft.md uses) -> Word .docx with docx-js.
// Headings #/##/###, paragraphs, "- " bullets, "1. " numbered lists, pipe tables,
// **bold**, *italic*, `code`. "---" lines are dropped.
//
// Run from Matus/ (docx is installed globally):
//   set NODE_PATH=%APPDATA%\..\..\..\..\nvm4w\nodejs\node_modules   (or: npm root -g)
//   node narrow_rivers\paper\md2docx.js narrow_rivers\paper\paper_draft.md narrow_rivers\paper\paper_draft.docx

const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, LevelFormat, BorderStyle, Footer, PageNumber,
} = require("docx");

const [, , src, out] = process.argv;
const lines = fs.readFileSync(src, "utf8").replace(/\r/g, "").split("\n");
const FONT = "Calibri";
const PAGE_W = 12240, MARGIN = 1440, CONTENT_W = PAGE_W - 2 * MARGIN;

function runs(text, base = {}) {
  // **bold**, *italic*, `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

function table(rows) {
  const cells = rows.map(r => r.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim()));
  const head = cells[0], body = cells.slice(2);          // row 1 = separator
  const n = head.length;
  const len = Array.from({ length: n }, (_, i) =>
    Math.max(...[head, ...body].map(r => Math.min((r[i] || "").length, 40)), 11));
  const tot = len.reduce((a, b) => a + b, 0);
  const widths = len.map(l => Math.floor(CONTENT_W * l / tot));
  widths[n - 1] += CONTENT_W - widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const mk = (r, isHead) => new TableRow({
    tableHeader: isHead,
    children: Array.from({ length: n }, (_, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders,
      shading: isHead ? { type: ShadingType.CLEAR, fill: "E8EDF2", color: "auto" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ spacing: { before: 0, after: 0 },
        children: runs(r[i] || "", { size: 19, bold: isHead || undefined }) })],
    })),
  });
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [mk(head, true), ...body.map(r => mk(r, false))] });
}

const children = [];
let para = [], listInstance = 0, i = 0;
const flush = () => {
  if (para.length) children.push(new Paragraph({ children: runs(para.join(" ")),
    spacing: { after: 140, line: 276 }, alignment: AlignmentType.JUSTIFIED }));
  para = [];
};
let inList = null;
while (i < lines.length) {
  const l = lines[i];
  if (/^\s*$/.test(l) || l.trim() === "---") { flush(); inList = null; i++; continue; }
  if (l.startsWith("|")) {
    flush();
    const rows = [];
    while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    continue;
  }
  let m;
  if ((m = l.match(/^(#{1,3}) (.*)$/))) {
    flush();
    const lvl = m[1].length;
    children.push(new Paragraph({ style: lvl === 1 ? "Title" : lvl === 2 ? "Heading1" : "Heading2",
      children: runs(m[2]) }));
    i++; continue;
  }
  if ((m = l.match(/^- (.*)$/)) || (m = l.match(/^\d+\. (.*)$/))) {
    flush();
    const numbered = /^\d+\./.test(l);
    if (inList !== (numbered ? "num" : "bul")) { inList = numbered ? "num" : "bul"; listInstance++; }
    // continuation lines (indented) belong to the item
    let text = m[1]; i++;
    while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*- /.test(lines[i])) text += " " + lines[i++].trim();
    children.push(new Paragraph({ children: runs(text), spacing: { after: 60, line: 276 },
      numbering: { reference: numbered ? "num" : "bul", level: 0, instance: listInstance } }));
    continue;
  }
  para.push(l.trim()); i++;
}
flush();

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 34, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2E5A88" },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 15840 },
      margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log(`wrote ${out}`); });
