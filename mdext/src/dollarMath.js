'use strict';

const { escapeHtml } = require('./utils');

const COMMAND = /\\[a-zA-Z]/;
// The same rules as `mistaken` in mdexplore-rust/src/formula.rs.
const CODE = new RegExp([
  // Names, options, paths and assignments.
  String.raw`[A-Za-z]{2,}_[A-Za-z]{2,}|[A-Za-z]{2}\]?<?=$|[A-Za-z]{2,}-$|\w/$|\s--?[a-z]+\s|(?:^|\s)/[a-z]{3,}|/\w+[/.]\w`,
  String.raw`^\{[A-Za-z_]\w+\}|^[A-Za-z]{4,}[:,;.)\]]|[a-z]\.[A-Z][a-z]+`,
  // Punctuation of scripts and of quotations.
  String.raw`//|::|;;|&&|\[\[\s|\s\]\]|\)\)[;\n]|[#@][A-Za-z]|'\s+(?:[a-z]{2,}\s|')|\n[^\n]*\n`,
  // Words one after the other, or the start of a quotation.
  String.raw`\b[a-z]{3,}\s+[a-z]{4,}\b|\s'$`,
  // A price, and what is said about it.
  String.raw`^\d[\d,.]*(?:[kKmMbB]\b|\s*[A-Za-z]{3,})`,
].join('|'));
// What TeX does not accept: a loose #, & or %, an index without a value and
// two indices for one letter. Then a line end written for a programming
// language, and names of classes such as `Symfony\Component`.
const BROKEN = /(?<!\\)[#%]|[_^]\s*$|_[A-Za-z0-9]_|\\\\[nrt]$/;
const CAPITAL_COMMAND = new RegExp(String.raw`\\(?!(?:Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega|Re|Im|Pr|Bbb|Vert|Tiny|Large|LARGE|Huge|TeX|LaTeX` +
  String.raw`|Big{1,2}[lmr]?|(?:Up|Down|Left|Right|Updown|Leftright|Longleft|Longright|Longleftright)arrow)(?![a-z]))[A-Z][a-z]`);

function count(text, pattern) {
  return (text.match(pattern) || []).length;
}

/** Whether the text between two dollar signs is a piece of a script or of a
 * sentence with prices, not a formula.
 */
function isMistakenMath(tex) {
  const bare = tex.replace(/\\[{}]/g, '');
  if (/["`“”]|\*\*/.test(tex) || count(bare, /\{/g) !== count(bare, /\}/g)) {
    return true;
  }
  if (BROKEN.test(tex) || CAPITAL_COMMAND.test(tex) || (/(?<!\\)&/.test(tex) && !tex.includes('\\begin'))) {
    return true;
  }
  return !COMMAND.test(tex) && (CODE.test(tex) || count(tex, /[([]/g) !== count(tex, /[)\]]/g));
}

const DISPLAY = /(?:^|[^\\])\$\$(?:[^]+?[^\\]|[^\\])\$\$/;

/** Whether a document may contain formulas. The other programs then leave its
 * quotes, dots and dashes as they were typed, and the places of highlights
 * depend on it. The same test as `math_hint` in mdexplore-rust/src/markdown.rs.
 */
function mayHaveFormulas(text) {
  if (DISPLAY.test(text)) {
    return true;
  }
  for (const { index } of text.matchAll(/(?<![\\\p{N}])\$(?!\$)/gu)) {
    const [, tex, next] = /^\$((?:\\\$|[^$\n])*)(?<!\\)\$([^]?)/u.exec(text.slice(index, index + 850)) || [];
    if (tex && Array.from(tex).length <= 401 && !/\p{N}/u.test(next)) {
      return true;
    }
  }
  return false;
}

function findUnescaped(source, mark, from) {
  for (let at = source.indexOf(mark, from); at >= 0; at = source.indexOf(mark, at + 1)) {
    let slashes = 0;
    while (source[at - 1 - slashes] === '\\') {
      slashes += 1;
    }
    if (slashes % 2 === 0) {
      return at;
    }
  }
  return -1;
}

function inlineMath(state, silent) {
  const { src, pos } = state;
  if (src[pos] !== '$') {
    return false;
  }
  const mark = src[pos + 1] === '$' ? '$$' : '$';
  const start = pos + mark.length;
  const end = findUnescaped(src, mark, start);
  if (end < 0 || end >= state.posMax) {
    return false;
  }
  const tex = src.slice(start, end);
  const next = src[end + mark.length] || '';
  if (!tex.trim() || next === '$') {
    return false;
  }
  if (mark === '$' && (/^\s|\s$/.test(tex) || /\d/.test(next) || /[A-Za-z0-9]/.test(src[pos - 1] || ''))) {
    return false;
  }
  // `$DAY$(date)` in a script, `$anonfun$main` in the name of a class.
  if ((/[({]/.test(next) && /^\w{2,}$/.test(tex)) || (/[A-Za-z]/.test(next) && /^[A-Za-z]{4,}$/.test(tex))) {
    return false;
  }
  if (isMistakenMath(mark === '$' ? tex : tex.trim().replace(/\n/g, ' '))) {
    return false;
  }
  if (!silent) {
    const token = state.push('mdext_math_inline', 'math', 0);
    token.content = tex;
    token.markup = mark;
  }
  state.pos = end + mark.length;
  return true;
}

// `$$` at the start of a line. Its text must not reach the other rules, which
// would take `_`, `*` and `\\` for Markdown.
function blockMath(state, startLine, endLine, silent) {
  const start = state.bMarks[startLine] + state.tShift[startLine];
  if (state.sCount[startLine] - state.blkIndent >= 4 || !state.src.startsWith('$$', start)) {
    return false;
  }
  const first = state.src.slice(start + 2, state.eMarks[startLine]).trimEnd();
  let last = startLine;
  let tex = '';
  if (first.includes('$$')) {
    if (first.indexOf('$$') !== first.length - 2) {
      return false;
    }
    tex = first.slice(0, -2);
  } else {
    let line = '';
    do {
      last += 1;
      if (last >= endLine || state.sCount[last] < state.blkIndent) {
        return false;
      }
      line = state.src.slice(state.bMarks[last] + state.tShift[last], state.eMarks[last]).trimEnd();
    } while (!line.endsWith('$$'));
    const body = state.getLines(startLine + 1, last, state.blkIndent, false);
    tex = [first, body, line.slice(0, -2)].filter((part) => part.trim()).join('\n');
  }
  // Two paragraphs without a single command are no formula, but a script.
  if (!tex.trim() || (/\n\s*\n/.test(tex) && !COMMAND.test(tex))) {
    return false;
  }
  if (!silent) {
    const token = state.push('mdext_math_block', 'math', 0);
    token.block = true;
    token.content = tex.trim();
    token.map = [startLine, last + 1];
    state.line = last + 1;
  }
  return true;
}

function installDollarMath(md) {
  md.inline.ruler.before('escape', 'mdext_math_inline', inlineMath);
  md.block.ruler.before('fence', 'mdext_math_block', blockMath, { alt: ['paragraph', 'blockquote', 'list'] });

  // Explicit delimiters, so that MathJax never looks at other dollar signs.
  md.renderer.rules.mdext_math_inline = (tokens, index) => {
    const { content, markup } = tokens[index];
    return markup === '$$'
      ? `<span class="mdext-math-display">\\[${escapeHtml(content)}\\]</span>`
      : `<span class="mdext-math-inline">\\(${escapeHtml(content)}\\)</span>`;
  };
  md.renderer.rules.mdext_math_block = (tokens, index) => {
    const { content, map } = tokens[index];
    return `<div class="mdext-math-block" data-md-line-start="${map[0]}" data-md-line-end="${map[1]}">` +
      `\\[${escapeHtml(content)}\\]</div>\n`;
  };
}

module.exports = { installDollarMath, isMistakenMath, mayHaveFormulas };
