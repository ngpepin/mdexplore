'use strict';

// Static ATLAS recovery, paired with mdexplore_app/atlas.py. This deliberately
// parses a small data/arithmetic vocabulary; it never evaluates JavaScript.
const { escapeHtml } = require('./utils');
class AtlasError extends Error {}
const own = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
function bounded(value) {
  if (typeof value === 'number' && (!Number.isFinite(value) || Math.abs(value) > 1e9)) throw new AtlasError('Numeric limit');
  if ((typeof value === 'string' || Array.isArray(value)) && value.length > 20000) throw new AtlasError('Value limit');
  return value;
}
function braced(source, start) {
  let depth = 1, quote = '', escaped = false;
  for (let pos = start + 1; pos < source.length; pos++) {
    const char = source[pos];
    if (quote) {
      if (escaped) escaped = false;
      else if (char === '\\') escaped = true;
      else if (char === quote) quote = '';
    } else if ('\'"`'.includes(char)) quote = char;
    else if (char === '{') depth++;
    else if (char === '}' && --depth === 0) return [source.slice(start + 1, pos), pos + 1];
  }
  throw new AtlasError('Unclosed expression');
}
const valueText = value => typeof value === 'object' ? JSON.stringify(value) : String(value);

function expression(source, values = Object.create(null), depth = 0) {
  if (depth > 24 || source.length > 10000) throw new AtlasError('Expression limit');
  source = source.trim();
  const repeat = /^Array\.from\(\{\s*length\s*:\s*(.+)\s*\}\)$/.exec(source);
  if (repeat) {
    const count = expression(repeat[1], values, depth + 1);
    if (!Number.isInteger(count) || count < 0 || count > 256) throw new AtlasError('Repeat limit');
    return Array(count).fill(null);
  }
  const array = /^Array\.from\(\{length:(\d+)\},\((\w+),(\w+)\)=>\s*(`.*`)\)\.join\(" "\)$/.exec(source);
  if (array) {
    const count = Number(array[1]);
    if (count > 256) throw new AtlasError('Path limit');
    return Array.from({ length: count }, (_, i) => expression(array[4], { ...values, [array[3]]: i }, depth + 1)).join(' ');
  }
  const fixed = /^\((.+)\)\.toFixed\(([0-6])\)$/.exec(source);
  if (fixed) {
    const value = expression(fixed[1], values, depth + 1);
    if (typeof value !== 'number') throw new AtlasError('Expected number');
    return value.toFixed(Number(fixed[2]));
  }
  if (source.startsWith('`') && source.endsWith('`')) {
    const inner = source.slice(1, -1);
    let result = '', pos = 0;
    while (pos < inner.length) {
      const start = inner.indexOf('${', pos);
      if (start < 0) return bounded(result + inner.slice(pos));
      const [part, end] = braced(inner, start + 1);
      result += inner.slice(pos, start) + valueText(expression(part, values, depth + 1));
      pos = end;
    }
    return bounded(result);
  }
  // Tokenization is complete: unknown characters and trailing tokens fail closed.
  const tokens = [];
  const pattern = /\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|===|==|<=|>=|\|\||&&|[+*/%<>()\[\]{},.:?\-])/y;
  let cursor = 0;
  while (cursor < source.length) {
    pattern.lastIndex = cursor;
    const match = pattern.exec(source);
    if (!match || tokens.length >= 512) throw new AtlasError('Unsupported expression');
    tokens.push(match[1]); cursor = pattern.lastIndex;
  }
  let pos = 0;
  const take = token => {
    if (tokens[pos] !== token) throw new AtlasError('Unexpected token');
    pos++;
  };
  function string(token) {
    if (token.startsWith('"')) return JSON.parse(token);
    // Decode single-quoted literal data without Function/eval.
    return token.slice(1, -1).replace(/\\(u[\da-fA-F]{4}|[\\'"nrtbf/])/g, (_, escape) =>
      escape[0] === 'u' ? String.fromCharCode(parseInt(escape.slice(1), 16)) : ({ n: '\n', r: '\r', t: '\t', b: '\b', f: '\f' }[escape] ?? escape));
  }
  const precedence = { '||': 1, '&&': 2, '===': 3, '==': 3, '<': 3, '<=': 3, '>': 3, '>=': 3, '+': 4, '-': 4, '*': 5, '/': 5, '%': 5 };
  function read(min = 0, level = 0) {
    if (level > 32) throw new AtlasError('Expression depth limit');
    const token = tokens[pos++];
    let value;
    if (token === '(') { value = read(0, level + 1); take(')'); }
    else if (token === '-' || token === '+') {
      value = read(6, level + 1);
      if (typeof value !== 'number') throw new AtlasError('Expected number');
      value = token === '-' ? -value : value;
    } else if (token === '[') {
      value = [];
      while (tokens[pos] !== ']') {
        if (value.length >= 256) throw new AtlasError('List limit');
        value.push(read(0, level + 1));
        if (tokens[pos] !== ',') break;
        pos++;
      }
      take(']');
    } else if (token === '{') {
      value = Object.create(null);
      while (tokens[pos] !== '}') {
        if (Object.keys(value).length >= 32) throw new AtlasError('Object limit');
        const key = tokens[pos++];
        if (!key || !/^(?:[A-Za-z_]\w*|".*"|'.*')$/.test(key)) throw new AtlasError('Invalid key');
        take(':'); value[/^["']/.test(key) ? string(key) : key] = read(0, level + 1);
        if (tokens[pos] !== ',') break;
        pos++;
      }
      take('}');
    } else if (token && /^["']/.test(token)) value = string(token);
    else if (token && /^(?:\d|\.\d)/.test(token)) value = Number(token);
    else if (token === 'true' || token === 'false' || token === 'null') value = { true: true, false: false, null: null }[token];
    else if (token === 'Math' && tokens[pos] === '.' && tokens[pos + 1] === 'pow') {
      pos += 2; take('(');
      const a = read(0, level + 1); take(','); const b = read(0, level + 1); take(')');
      if (typeof a !== 'number' || typeof b !== 'number' || Math.abs(b) > 1024) throw new AtlasError('Power limit');
      value = Math.pow(a, b);
    } else if (token === 'Math' && tokens[pos] === '.' && tokens[pos + 1] === 'floor') {
      pos += 2; take('('); const number = read(0, level + 1); take(')');
      if (typeof number !== 'number') throw new AtlasError('Expected number');
      value = Math.floor(number);
    } else if (token && own(values, token)) value = values[token];
    else throw new AtlasError('Unsupported expression');
    bounded(value);
    while (tokens[pos] === '.') {
      pos++; const key = tokens[pos++];
      if (!value || typeof value !== 'object' || Array.isArray(value) || !own(value, key)) throw new AtlasError('Unsupported property');
      value = value[key];
    }
    while (own(precedence, tokens[pos]) && precedence[tokens[pos]] >= min) {
      const op = tokens[pos++];
      const right = read(precedence[op] + 1, level + 1);
      if ('+-*/%'.includes(op)) {
        if (typeof value !== 'number' || typeof right !== 'number') throw new AtlasError('Expected numeric operands');
        value = { '+': () => value + right, '-': () => value - right, '*': () => value * right, '/': () => value / right, '%': () => value % right }[op]();
      } else value = { '===': () => value === right, '==': () => value === right, '<': () => value < right, '<=': () => value <= right, '>': () => value > right, '>=': () => value >= right, '||': () => Boolean(value || right), '&&': () => Boolean(value && right) }[op]();
      bounded(value);
    }
    if (min === 0 && tokens[pos] === '?') {
      pos++; const yes = read(0, level + 1); take(':'); const no = read(0, level + 1);
      value = value ? yes : no;
    }
    return value;
  }
  const value = read();
  if (pos !== tokens.length) throw new AtlasError('Trailing expression');
  return value;
}

function expand(source, values = Object.create(null), depth = 0) {
  if (depth > 8 || source.length > 100000) throw new AtlasError('Template limit');
  values = Object.assign(Object.create(null), values);
  let output = '', pos = 0;
  while (pos < source.length) {
    const start = source.indexOf('{', pos);
    if (start < 0) { output += source.slice(pos); break; }
    output += source.slice(pos, start);
    const [inner, end] = braced(source, start);
    const loop = /^#each\s+(.+)\s+as\s+(\w+)(?:\s*,\s*(\w+))?$/s.exec(inner);
    if (loop) {
      let nesting = 1, cursor = end, close;
      while (nesting) {
        const marker = /\{#each\b|\{\/each\}/.exec(source.slice(cursor));
        if (!marker) throw new AtlasError('Unclosed loop');
        close = cursor + marker.index;
        nesting += marker[0].startsWith('{#') ? 1 : -1;
        cursor = close + marker[0].length;
      }
      const items = expression(loop[1], values);
      if (!Array.isArray(items) || items.length > 256) throw new AtlasError('Loop limit');
      items.forEach((item, index) => {
        const scope = { ...values, [loop[2]]: item };
        if (loop[3]) scope[loop[3]] = index;
        output += expand(source.slice(end, close), scope, depth + 1);
        if (output.length > 200000) throw new AtlasError('Output limit');
      });
      pos = cursor; continue;
    }
    const state = /^@body\s+const\s+\[(\w+),\s*\w+\]\s*=\s*DIL\.useState\((.+)\)\s*;?$/.exec(inner);
    if (state) values[state[1]] = expression(state[2], values);
    else {
      const event = /\s+on[A-Z]\w*=\s*$/.exec(output);
      if (event) output = output.slice(0, event.index);
      else {
        const value = escapeHtml(valueText(expression(inner, values)));
        output += output.endsWith('=') ? `"${value}"` : value;
      }
    }
    if (output.length > 200000) throw new AtlasError('Output limit');
    pos = end;
  }
  return output;
}
const svgAttributes = { fillOpacity: 'fill-opacity', strokeOpacity: 'stroke-opacity', strokeWidth: 'stroke-width', strokeDasharray: 'stroke-dasharray', strokeLinecap: 'stroke-linecap', strokeLinejoin: 'stroke-linejoin', textAnchor: 'text-anchor', fontSize: 'font-size', fontWeight: 'font-weight', dominantBaseline: 'dominant-baseline', clipPath: 'clip-path' };
function normalizeSvgAttributes(source) {
  return source.replace(new RegExp('\\b(' + Object.keys(svgAttributes).join('|') + ')(?=\\s*=)', 'g'), name => svgAttributes[name]);
}
function unescape(value) {
  return value.replace(/&(quot|#039|lt|gt|amp);/g, (_, entity) => ({ quot: '"', '#039': "'", lt: '<', gt: '>', amp: '&' }[entity]));
}
function renderCard(source, svg, inline) {
  const svgs = [];
  const expanded = expand(source).replace(/<svg\b[\s\S]*?<\/svg\s*>/g, source => {
    svgs.push(svg(normalizeSvgAttributes(source)));
    return `ATLASGRAPHIC${svgs.length - 1}END`;
  });
  const tags = { card: 'section', row: 'div', box: 'div', grid: 'div', 'grid-item': 'div', caption: 'div', text: 'span', title: 'strong' };
  const stack = [];
  let output = '';
  for (const piece of expanded.split(/(<\/?[A-Za-z][^>]*>)/)) {
    if (!piece.startsWith('<')) { output += piece.trim() ? inline(piece.trim()) : ' '; continue; }
    const match = /^<(\/?)([\w-]+)\b([^>]*?)(\/?)>$/.exec(piece);
    if (!match) throw new AtlasError('Invalid tag');
    const [, close, name, raw, selfclose] = match;
    if (!own(tags, name) && !['divider', 'spacer', 'slider'].includes(name)) throw new AtlasError('Unsupported component');
    if (close) {
      if (stack.pop() !== name) throw new AtlasError('Unbalanced component');
      output += `</${tags[name]}>`; continue;
    }
    const attrs = Object.fromEntries([...raw.matchAll(/([\w-]+)="([^"]*)"/g)].map(m => [m[1], m[2]]));
    const styles = [];
    if (name === 'divider') { output += '<hr>'; continue; }
    if (name === 'spacer') { output += '<span style="flex:1"></span>'; continue; }
    if (name === 'slider') {
      const value = attrs.value || '';
      const [min, max, current] = [Number(attrs.min ?? 0), Number(attrs.max ?? 100), Number(attrs.value ?? 0)];
      if (![min, max, current].every(Number.isFinite) || max <= min) throw new AtlasError('Invalid slider bounds');
      const position = Math.max(0, Math.min(100, 100 * (current - min) / (max - min)));
      const marks = JSON.parse(unescape(attrs.marks || '[]'));
      if (!Array.isArray(marks) || marks.length > 32) throw new AtlasError('Invalid slider marks');
      const labels = marks.filter(mark => mark && own(mark, 'label')).map(mark => `<span>${escapeHtml(mark.label)}</span>`).join('');
      output += `<div class="atlas-slider" role="img" aria-label="Saved slider value: ${escapeHtml(value)}"><div class="atlas-slider-track"><span style="left:${position}%"></span></div><div class="atlas-slider-marks">${labels}</div></div><div class="atlas-static-state">Initial state: ${escapeHtml(value)} (static export)</div>`;
      continue;
    }
    if (['card', 'box', 'row', 'grid'].includes(name)) {
      if (name === 'grid') {
        const columns = attrs.columns || '1';
        if (!/^[1-6]$/.test(columns)) throw new AtlasError('Grid column limit');
        styles.push('display:grid', `grid-template-columns:repeat(${columns},minmax(0,1fr))`);
      } else styles.push('display:flex', `flex-direction:${name === 'row' ? 'row' : 'column'}`);
      if (/^\d{1,2}$/.test(attrs.gap)) styles.push(`gap:${Number(attrs.gap) * 4}px`);
    }
    for (const [key, property] of [['width', 'width'], ['height', 'height'], ['size', 'width']]) {
      const value = attrs[key] || '';
      if (/^\d+(?:\.\d+)?(?:px|%)?$/.test(value)) {
        styles.push(`${property}:${value}${/(?:px|%)$/.test(value) ? '' : 'px'}`);
        if (key === 'size') styles.push(`height:${value}`);
      }
    }
    if (/^#[\da-fA-F]{3,8}$/.test(attrs.background)) styles.push(`background:${attrs.background}`);
    else if (attrs.background === 'surface-tertiary') styles.push('background:#e3e5e8');
    if (attrs.radius === 'full') styles.push('border-radius:999px');
    if (attrs.align === 'center') styles.push('align-items:center');
    if (attrs.justify === 'center') styles.push('justify-content:center');
    if (attrs.wrap === 'wrap') styles.push('flex-wrap:wrap');
    output += `<${tags[name]} class="atlas-${name}" style="${styles.join(';')}">`;
    if (selfclose) output += `</${tags[name]}>`;
    else stack.push(name);
  }
  if (stack.length) throw new AtlasError('Unclosed component');
  svgs.forEach((graphic, index) => { output = output.replaceAll(`ATLASGRAPHIC${index}END`, graphic); });
  return output.replaceAll('\n', ' ');
}
function renderAtlasCards(source, svg, inline, finish = value => value) {
  const lines = source.match(/[^\n]*\n|[^\n]+$/g) || [];
  let fence = null;
  for (let index = 0; index < lines.length; index++) {
    const mark = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(lines[index].replace(/[\r\n]+$/, ''));
    if (mark) {
      if (fence === null) fence = mark[1];
      else if (mark[1][0] === fence[0] && mark[1].length >= fence.length && !mark[2].trim()) fence = null;
    }
    if (fence === null && /^ {0,3}<card\b/.test(lines[index])) {
      let end = index;
      while (end < lines.length && end - index < 500 && !lines[end].includes('</card>')) end++;
      if (end < lines.length && lines[end].includes('</card>')) {
        try {
          let rendered = renderCard(lines.slice(index, end + 1).join(''), svg, inline);
          rendered = rendered.replace('<section ', `<section data-md-line-start="${index}" data-md-line-end="${end + 1}" `);
          lines[index] = finish(rendered) + (lines[index].endsWith('\n') ? '\n' : '');
          for (let pos = index + 1; pos <= end; pos++) lines[pos] = lines[pos].endsWith('\n') ? '\n' : '';
        } catch (error) {
          if (!(error instanceof AtlasError || error instanceof SyntaxError || error instanceof TypeError || error instanceof RangeError)) throw error;
        }
        index = end;
      }
    }
  }
  return lines.join('');
}
module.exports = { AtlasError, expression, expand, normalizeSvgAttributes, renderAtlasCards };
