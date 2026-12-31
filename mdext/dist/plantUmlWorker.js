"use strict";

// src/plantUmlWorker.js
var fs = require("node:fs");
var path = require("node:path");
var vm = require("node:vm");
var zlib = require("node:zlib");
var { parentPort, workerData } = require("node:worker_threads");
var read = (...names) => fs.readFileSync(path.join(workerData.renderers, ...names), "utf8");
var font = JSON.parse(read("mermaid", "noto-sans.json"));
function textWidth(text, family, size, bold) {
  const table = bold ? font.bold : font.regular;
  const mono = /mono|courier/i.test(family);
  let width = 0;
  let known = true;
  for (const letter of text) {
    const code = letter.codePointAt(0);
    const at = (code - 32) * 2;
    const listed = at >= 0 && at + 2 <= table.length;
    known &&= listed;
    width += listed ? mono ? 600 : Number.parseInt(table.slice(at, at + 2), 36) : code < 4352 ? 600 : 1e3;
  }
  return { width: width / 1e3 * size, known };
}
function measure(text, family, size, bold) {
  const { width } = textWidth(String(text), String(family), size, bold);
  return [width, font.ascent / 1e3 * size, font.descent / 1e3 * size];
}
function png(bytes, width, height) {
  const pixels = Buffer.from(String(bytes), "latin1");
  const line = width * 4;
  if (pixels.length !== line * height) {
    return "data:,";
  }
  const lines = Buffer.alloc((line + 1) * height);
  for (let row = 0; row < height; row += 1) {
    pixels.copy(lines, row * (line + 1) + 1, row * line, (row + 1) * line);
  }
  const chunk = (name, data) => {
    const out = Buffer.alloc(data.length + 12);
    out.writeUInt32BE(data.length, 0);
    out.write(name, 4, "latin1");
    data.copy(out, 8);
    let sum = 4294967295;
    for (const byte of out.subarray(4, data.length + 8)) {
      sum ^= byte;
      for (let bit = 0; bit < 8; bit += 1) {
        sum = sum >>> 1 ^ (sum & 1 ? 3988292384 : 0);
      }
    }
    out.writeUInt32BE((sum ^ 4294967295) >>> 0, data.length + 8);
    return out;
  };
  const head = Buffer.from([0, 0, 0, 0, 0, 0, 0, 0, 8, 6, 0, 0, 0]);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const file = [signature, chunk("IHDR", head), chunk("IDAT", zlib.deflateSync(lines)), chunk("IEND", Buffer.alloc(0))];
  return `data:image/png;base64,${Buffer.concat(file).toString("base64")}`;
}
function start() {
  const readPart = (name) => {
    try {
      return read("plantuml", path.basename(String(name)));
    } catch {
      return null;
    }
  };
  const context = vm.createContext({ measure, png, readPart });
  const run = (code, filename) => vm.runInContext(code, context, { filename });
  run(read("host.js"), "host.js");
  run(read("plantuml", "host.js"), "plantuml-host.js");
  const library = read("plantuml", "plantuml.js").replace(/export\s*\{([^{}]*)\}\s*;?\s*$/, (_, names) => {
    const parts = names.split(",").map((name) => name.trim().split(/\s+as\s+/));
    return `globalThis.library = {${parts.map(([own, shown = own]) => `${shown}: ${own}`).join(", ")}};`;
  });
  run(library, "plantuml.js");
  return { context, run };
}
var unescape = (text) => text.replace(/&(lt|gt|quot|amp);/g, (_, name) => ({ lt: "<", gt: ">", quot: '"', amp: "&" })[name]);
var PREFIX = "mdext-diagram-0-";
function prepare(svg) {
  const attribute = (tag, name) => new RegExp(`\\s${name}="([^"]*)"`).exec(tag)?.[1] || "";
  return svg.replace(/<text\b([^>]*)>([^<]+)<\/text>/g, (whole, tag, text) => {
    const size = Number.parseFloat(attribute(tag, "font-size"));
    const bold = /^(bold|[6-9]00)$/.test(attribute(tag, "font-weight"));
    const { width, known } = textWidth(unescape(text), attribute(tag, "font-family"), size, bold);
    return known && width > 0 && !/\stextLength=/.test(tag) ? `<text${tag} textLength="${width.toFixed(2)}" lengthAdjust="spacingAndGlyphs">${text}</text>` : whole;
  }).replace(/(\sid="|url\(#|\shref="#|\sxlink:href="#)/g, `$1${PREFIX}`);
}
var engine = null;
async function draw(code) {
  engine ||= start();
  const { context, run } = engine;
  context.code = code;
  run("draw(code, 'light')", "draw.js");
  while (context.state === "busy") {
    await new Promise(setImmediate);
    if (context.state === "busy" && !run("tick()", "tick.js")) {
      throw new Error("PlantUML gave no answer.");
    }
  }
  if (context.state !== "done") {
    throw new Error(context.output);
  }
  return prepare(context.output);
}
parentPort.on("message", async (code) => {
  try {
    parentPort.postMessage({ svg: await draw(code), error: "" });
  } catch (error) {
    engine = null;
    parentPort.postMessage({ svg: "", error: String(error?.message || error) });
  }
});
