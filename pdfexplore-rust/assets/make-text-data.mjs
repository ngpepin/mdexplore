// Writes text-data.txt: the encodings, glyph names and standard widths that
// pdf.js uses to turn PDF character codes into text. Text positions stored in
// .pdfexplore-highlighting.json depend on them, so they come from the bundled
// copy. Run after updating it:
//   node make-text-data.mjs ../../pdfexplore/vendor/pdfjs/build/pdf.worker.mjs
import fs from "node:fs";

const source = fs.readFileSync(process.argv[2], "utf8");
const from = (start, end) => {
  const a = source.indexOf(start);
  const b = source.indexOf(end, a);
  if (a < 0 || b < 0) throw new Error(`not found: ${start}`);
  return source.slice(a, b);
};
const code = [
  "const shadow = 0;",
  from("function getLookupTableFactory(", "\nclass "),
  from("const ISOAdobeCharset = ", ";// CONCATENATED MODULE: ./src/core/encodings.js"),
  from("const ExpertEncoding = ", "function getEncoding("),
  from("const getGlyphsUnicode = ", ";// CONCATENATED MODULE"),
  from("const getStdFontMap = ", "function getStandardFontName("),
  from("const getMetrics = ", ";// CONCATENATED MODULE"),
];
const names = ["ISOAdobeCharset", "ExpertCharset", "ExpertSubsetCharset",
  "ExpertEncoding", "MacExpertEncoding", "MacRomanEncoding", "StandardEncoding",
  "WinAnsiEncoding", "SymbolSetEncoding", "ZapfDingbatsEncoding",
  "getGlyphsUnicode", "getStdFontMap", "getNonStdFontMap", "getSerifFonts",
  "getSymbolsFonts", "getGlyphMapForStandardFonts",
  "getSupplementalGlyphMapForArialBlack", "getSupplementalGlyphMapForCalibri", "getMetrics"];
const t = new Function(`${code.join("\n")}\nreturn {${names.join(",")}};`)();
const strings = (() => {
  const text = from("const CFFStandardStrings = ", ";\n");
  return new Function(`${text}; return CFFStandardStrings;`)();
})();

const bidi = new Function(`${from("const baseTypes = ", "function isOdd(")}; return [baseTypes, arabicTypes];`)();

const out = [];
const line = (kind, name, pairs) => out.push([kind, name, ...pairs].join(" "));
const pairs = o => Object.entries(o).map(([k, v]) => `${k}=${v}`);
const coded = a => a.map((n, i) => [i, n]).filter(([, n]) => n).map(([i, n]) => `${i}=${n}`);
for (const n of names.filter(n => n.endsWith("Encoding"))) line("encoding", n, coded(t[n]));
for (const n of names.filter(n => n.endsWith("Charset"))) line("list", n, t[n]);
line("list", "CFFStandardStrings", strings);
line("map", "glyphs", pairs(t.getGlyphsUnicode()));
line("map", "standard", pairs(t.getStdFontMap()));
line("map", "similar", pairs(t.getNonStdFontMap()));
line("list", "serif", Object.keys(t.getSerifFonts()).map(n => n.replaceAll(" ", "_")));
line("list", "symbols", Object.keys(t.getSymbolsFonts()).map(n => n.replaceAll(" ", "_")));
line("map", "glyph-ids", pairs(t.getGlyphMapForStandardFonts()));
line("map", "glyph-ids-arial-black", pairs(t.getSupplementalGlyphMapForArialBlack()));
line("map", "glyph-ids-calibri", pairs(t.getSupplementalGlyphMapForCalibri()));
for (const [name, value] of Object.entries(t.getMetrics()))
  line("widths", name, typeof value === "number" ? [`*=${value}`] : pairs(value()));
bidi.forEach((types, i) => line("list", ["bidi-latin", "bidi-arabic"][i], types.map(t => t || "L")));
fs.writeFileSync(new URL("text-data.txt", import.meta.url), out.join("\n") + "\n");
