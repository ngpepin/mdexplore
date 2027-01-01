// Draws with the official PlantUML. It builds its picture as a document.
'use strict';
const escaped = (text, quote) => {
  const plain = text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return quote ? plain.replace(/"/g, '&quot;') : plain;
};
class Leaf {
  constructor(text) { this.text = text; this.parentNode = null; }
  get textContent() { return this.text; }
  get outerHTML() { return escaped(this.text); }
}
class Note extends Leaf {
  get textContent() { return ''; }
  get outerHTML() { return ''; }
}
// A picture in SVG inside the diagram; it is only passed on.
class Drawing extends Leaf {
  constructor(text) { super(text.replace(/^[^]*?(?=<svg)/i, '')); this.tagName = /^<svg/i.test(this.text) ? 'svg' : 'parsererror'; }
  get textContent() { return ''; }
  get outerHTML() { return this.text; }
}
class Element {
  constructor(name) {
    this.tagName = this.nodeName = this.localName = name;
    this.names = new Map();
    this.childNodes = [];
    this.parentNode = null;
    this.style = {};
  }
  get ownerDocument() { return document; }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  setAttribute(name, value) { this.names.set(name, String(value)); }
  setAttributeNS(space, name, value) { this.setAttribute(name, value); }
  getAttribute(name) { return this.names.has(name) ? this.names.get(name) : null; }
  hasAttribute(name) { return this.names.has(name); }
  removeAttribute(name) { this.names.delete(name); }
  insertBefore(child, next) {
    if (child.parentNode) child.parentNode.removeChild(child);
    const at = next ? this.childNodes.indexOf(next) : -1;
    if (at < 0) this.childNodes.push(child); else this.childNodes.splice(at, 0, child);
    child.parentNode = this;
    return child;
  }
  appendChild(child) { return this.insertBefore(child, null); }
  removeChild(child) {
    const at = this.childNodes.indexOf(child);
    if (at >= 0) this.childNodes.splice(at, 1);
    child.parentNode = null;
    return child;
  }
  get textContent() { return this.childNodes.map((child) => child.textContent).join(''); }
  set textContent(text) {
    this.childNodes = [];
    if (text !== '') this.appendChild(new Leaf(String(text)));
  }
  get outerHTML() {
    const names = [...this.names].map(([name, value]) => ` ${name}="${escaped(value, true)}"`).join('');
    const inside = this.childNodes.map((child) => child.outerHTML).join('');
    return `<${this.tagName}${names}>${inside}</${this.tagName}>`;
  }
  getBBox() {
    const [width, ascent, descent] = measure(this.textContent, this.getAttribute('font-family') || '', parseFloat(this.getAttribute('font-size')) || 12, false, false);
    return { x: 0, y: -ascent, width, height: ascent + descent };
  }
  toDataURL() {
    let bytes = '';
    const { data, width, height } = this.pixels;
    for (let at = 0; at < data.length; at += 4096) bytes += String.fromCharCode(...data.subarray(at, at + 4096));
    return png(bytes, width, height);
  }
  getContext() {
    const canvas = this;
    return {
      font: '',
      createImageData: (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) }),
      putImageData(pixels) { canvas.pixels = pixels; },
      measureText(text) {
        // "italic bold 14px Family"
        const [, style, size, family] = /^(.*?)\s*([\d.]+)px\s+(.*)$/.exec(this.font) || [null, '', '12', 'sans-serif'];
        const [width, ascent, descent] = measure(String(text), family, +size, /bold|[6-9]00/i.test(style), /italic|oblique/i.test(style));
        return {
          width,
          actualBoundingBoxAscent: ascent, actualBoundingBoxDescent: descent,
          fontBoundingBoxAscent: ascent, fontBoundingBoxDescent: descent,
        };
      },
    };
  }
}
globalThis.document = {
  createElement: (name) => new Element(name),
  createElementNS: (space, name) => {
    const element = new Element(name);
    if (name === 'svg') {
      element.setAttribute('xmlns', space);
      element.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
    }
    return element;
  },
  importNode: (node) => node,
  createTextNode: (text) => new Leaf(String(text)),
  createComment: () => new Note(''),
  createProcessingInstruction: () => new Note(''),
  getElementById: () => null,
  body: new Element('body'),
  head: new Element('head'),
};
globalThis.DOMParser = class { parseFromString(text) { return { documentElement: new Drawing(text) }; } };
globalThis.XMLSerializer = class { serializeToString(node) { return node.outerHTML; } };
// Themes, icons and the C4 macros are read when a diagram first uses them.
globalThis.PLANTUML_STDLIB_LOADER = (name, loaded, failed) => {
  const text = readPart(name.toLowerCase());
  if (text === null) return failed(name + ' is not part of this application');
  (0, eval)(text);
  loaded();
};
globalThis.draw = (code, theme) => {
  state = 'busy';
  output = '';
  library.renderToString(code.split('\n'), finish, fail, { dark: theme === 'dark', maxSvgSize: 0 });
};
