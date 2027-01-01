'use strict';

const MarkdownIt = require('markdown-it');
const { prepareForms, finishForms } = require('./formFields');
const { renderAtlasCards } = require('./atlas');
const { normalizeDilMarkdown } = require('./dilMarkdown');
const { renderKnownDilWidgets } = require('./dilWidgets');
const taskLists = require('markdown-it-task-lists');
const hljs = require('highlight.js');
const { detectLanguage } = require('./codeLanguage');
const sanitizeHtml = require('sanitize-html');
const { installCallouts } = require('./callouts');
const { installDollarMath, mayHaveFormulas } = require('./dollarMath');
const { normalizeExportArtifacts } = require('./exportArtifacts');
const { escapeHtml, sha1, textToBase64 } = require('./utils');

// Tags whose content browsers do not show as text. GitHub and mdexplore write
// such tags out, so that nothing of a pasted web page disappears.
const HIDING_TAGS = 'script|style|title|textarea|xmp|iframe|noembed|noframes|plaintext';
const HIDDEN_ELEMENT = new RegExp(`<(${HIDING_TAGS})(?=[\\s/>])[^>]*>[\\s\\S]*?</\\1\\s*>`, 'gi');
const HIDING_TAG = new RegExp(`<(?=!doctype\\s|/?(?:${HIDING_TAGS})(?:[\\s/>]|$))`, 'gi');

// The title of a ChatGPT card, which has attributes, unlike that of a page.
const CARD_TITLE = /<title(?=\s+[A-Za-z])[^>]*>([\s\S]*?)<\/title\s*>/gi;

function showHidingTags(html) {
  return html.replace(CARD_TITLE, '<div><strong>$1</strong></div>').replace(HIDDEN_ELEMENT, (element) => escapeHtml(element)).replace(HIDING_TAG, '&lt;');
}

/** Dashes and ellipses only: markdown-it would also turn the item `(c)` of a
 * list into a copyright sign, and the path `../a` into `…/a`.
 */
function replaceDashesAndEllipses(state) {
  if (!state.md.options.typographer) {
    return;
  }
  for (const { type, children } of state.tokens) {
    let inAutolink = false;
    for (const token of type === 'inline' ? children : []) {
      if (token.type === 'link_open' || token.type === 'link_close') {
        inAutolink = token.type === 'link_open' && token.info === 'auto';
      } else if (token.type === 'text' && !inAutolink) {
        token.content = token.content
          .replace(/(^|[^.])\.{3}(?![./\\])/g, '$1…')
          .replace(/(^|[^-])---(?=[^-]|$)/gm, '$1—')
          .replace(/(^|\s)--(?=\s|$)/gm, '$1–')
          .replace(/(^|[^-\s])--(?=[^-\s]|$)/gm, '$1–');
      }
    }
  }
}

function createMarkdownRenderer() {
  const md = new MarkdownIt({
    html: true,
    linkify: true,
    typographer: true,
    highlight(code, language) {
      const requested = String(language || '').trim() || detectLanguage(code);
      try {
        if (hljs.getLanguage(requested)) {
          return hljs.highlight(code, { language: requested, ignoreIllegals: true }).value;
        }
      } catch {
        // Plain text is better than none.
      }
      return escapeHtml(code);
    },
  }).enable(['table', 'strikethrough']);
  md.core.ruler.at('replacements', replaceDashesAndEllipses);
  // Its labels would repeat the text of an item that has formatting in it.
  md.use(taskLists, { enabled: true });
  installDollarMath(md);
  installCallouts(md);
  md.renderer.rules.html_inline = (tokens, index) => showHidingTags(tokens[index].content);
  return md;
}

function addSourceLineMetadata(md) {
  const original = md.renderer.renderToken.bind(md.renderer);
  md.renderer.renderToken = (tokens, index, options) => {
    const token = tokens[index];
    if (token.nesting === 1 && Array.isArray(token.map) && token.map.length === 2) {
      token.attrSet('data-md-line-start', String(token.map[0]));
      token.attrSet('data-md-line-end', String(token.map[1]));
    }
    return original(tokens, index, options);
  };
}

function sanitizeRenderedMarkdown(body, atlas = false, resolveSource = (source) => source) {
  const allowedStyles = { '*': {
    display: [/^(?:flex|grid)$/], 'flex-direction': [/^(?:row|column)$/],
    'grid-template-columns': [/^repeat\([1-6],\s*minmax\(0,\s*1fr\)\)$/],
    gap: [/^\d{1,3}px$/], width: [/^\d+(?:\.\d+)?(?:px|%)$/],
    height: [/^\d+(?:\.\d+)?px$/], background: [/^#[\da-fA-F]{3,8}$/],
    'border-radius': [/^999px$/], 'align-items': [/^center$/],
    'justify-content': [/^center$/], 'flex-wrap': [/^wrap$/],
    flex: [/^1$/], left: [/^\d+(?:\.\d+)?%$/],
  } };
  const size = [/^\d+(?:\.\d+)?(?:px|em|%)$/];
  const cell = ['style', 'align', 'valign', 'width', 'colspan', 'rowspan', 'scope'];
  return sanitizeHtml(body, {
    allowedTags: sanitizeHtml.defaults.allowedTags.concat([
      'img', 'details', 'summary', 'mark', 'kbd', 's', 'del', 'ins', 'sub', 'sup',
      'aside', 'section', 'input', 'button',
    ]),
    allowedAttributes: {
      '*': ['class', 'id', 'title', 'aria-label', 'aria-pressed', 'role', 'tabindex', 'data-*', ...(atlas ? ['style'] : [])],
      a: ['href', 'title', 'data-mdext-href', 'data-mdext-external'],
      img: ['src', 'alt', 'title', 'width', 'height', 'align', 'style', 'loading'],
      code: ['class'],
      ol: ['start', 'type', 'reversed'],
      ...Object.fromEntries(['p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'caption', 'tr'].map((tag) => [tag, ['align']])),
      table: ['align', 'width', 'style'],
      th: cell,
      td: cell,
      col: ['span', 'width', 'style'],
      colgroup: ['span', 'width'],
      input: ['type', 'checked', 'disabled'],
      details: ['open'],
      button: ['type', 'aria-pressed', 'class', 'data-*'],
    },
    allowedStyles: atlas ? allowedStyles : {
      th: { 'text-align': [/^(?:left|right|center)$/], width: size },
      td: { 'text-align': [/^(?:left|right|center)$/], width: size },
      table: { width: size },
      img: { width: size, height: size, 'max-width': size },
      col: { width: size },
    },
    // Pictures and links in HTML need the same care as those in Markdown.
    transformTags: {
      img: (tagName, attribs) => ({
        tagName,
        attribs: attribs.src ? { ...attribs, src: resolveSource(attribs.src) || attribs.src } : attribs,
      }),
      a: (tagName, attribs) => ({
        tagName,
        attribs: /^(?:(?:https?|mailto|tel):|(?!#|[a-z][a-z0-9+.-]*:).)/i.test(attribs.href || '') && !attribs['data-mdext-href']
          ? { ...attribs, href: '#', 'data-mdext-href': attribs.href }
          : attribs,
      }),
    },
    // `<div />` is an empty element and `<Card />` hides nothing after it.
    parser: { recognizeSelfClosing: true },
    nonTextTags: ['script', 'style', 'textarea', 'noscript'],
    allowedSchemes: ['http', 'https', 'mailto', 'tel', 'data'],
    allowedSchemesByTag: {
      img: ['http', 'https', 'data'],
    },
    allowProtocolRelative: false,
    disallowedTagsMode: 'discard',
  });
}

function embeddedSvgShell({ dataUri, error, source, lineStart, lineEnd }) {
  const lineAttrs = Number.isInteger(lineStart) && Number.isInteger(lineEnd)
    ? ` data-md-line-start="${lineStart}" data-md-line-end="${lineEnd}"`
    : '';
  if (dataUri) {
    return `<div class="mdext-svg-fence"${lineAttrs}>` +
      `<img class="mdext-embedded-svg" src="${dataUri}" alt="Embedded SVG image">` +
      '</div>';
  }
  return `<div class="mdext-svg-error"${lineAttrs}>${escapeHtml(error || 'Embedded SVG rendering failed.')}` +
    `${source ? `<pre><code class="language-svg">${escapeHtml(source)}</code></pre>` : ''}</div>`;
}

/** The frame of a diagram, which the page draws or lets the extension draw. */
function diagramShell({ id, kind, source, renderer, choice }) {
  const toggle = choice
    ? `<button class="diagram-button renderer-toggle">${renderer === 'rust' ? 'R' : 'J'}</button>`
    : '';
  const content = `<div class="diagram-loading">Rendering ${kind === 'mermaid' ? 'Mermaid' : 'PlantUML'}…</div>`;

  return `<section class="diagram-shell ${kind}-shell" data-diagram-id="${id}" data-kind="${kind}" ` +
    `data-renderer="${renderer}" data-source-b64="${textToBase64(source)}">` +
    `<div class="diagram-toolbar">${toggle}` +
    '<button class="diagram-button fit-button">Fit</button>' +
    '<button class="diagram-button zoom-out-button" aria-label="Zoom out">−</button>' +
    '<button class="diagram-button zoom-in-button" aria-label="Zoom in">+</button>' +
    '<button class="diagram-button pan-left-button" aria-label="Pan left">←</button>' +
    '<button class="diagram-button pan-right-button" aria-label="Pan right">→</button>' +
    '<button class="diagram-button pan-up-button" aria-label="Pan up">↑</button>' +
    '<button class="diagram-button pan-down-button" aria-label="Pan down">↓</button>' +
    '<span class="diagram-zoom-label">100%</span></div>' +
    `<div class="diagram-viewport" tabindex="0"><div class="diagram-canvas">${content}</div></div></section>`;
}

/** Extract standalone SVGs even inside a custom HTML wrapper such as <box>.
 * Leave fenced source-code SVGs untouched. The normal rendering path then
 * converts placeholders to sanitized SVG data URI images.
 */
function extractRawSvgBlocks(markdown, embeddedSvgs) {
  const lines = String(markdown).match(/[^\n]*\n|[^\n]+$/g) || [];
  const output = [];
  let fenceChar = '';
  let fenceLength = 0;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const content = line.replace(/[\r\n]+$/, '');
    const fence = /^[ \t]{0,3}(`{3,}|~{3,})(.*)$/.exec(content);
    if (fenceChar) {
      output.push(line);
      if (fence && fence[1][0] === fenceChar && fence[1].length >= fenceLength && !fence[2].trim()) {
        fenceChar = '';
        fenceLength = 0;
      }
      continue;
    }
    if (fence) {
      fenceChar = fence[1][0];
      fenceLength = fence[1].length;
      output.push(line);
      continue;
    }
    if (!/^[ \t]{0,3}<svg\b/i.test(content)) {
      output.push(line);
      continue;
    }
    let end = i;
    while (end < lines.length && !/<\/svg\s*>/i.test(lines[end])) end++;
    if (end >= lines.length) {
      output.push(line);
      continue;
    }
    const source = lines.slice(i, end + 1).join('').trim();
    const id = `svg-${embeddedSvgs.length}-${sha1(source).slice(0, 12)}`;
    embeddedSvgs.push({ id, source, lineStart: i, lineEnd: end + 1 });
    output.push(`<div class="mdext-svg-placeholder" data-svg-placeholder="${id}"></div>\n`);
    for (let consumed = i + 1; consumed <= end; consumed++) {
      if (lines[consumed].endsWith('\n')) output.push('\n');
    }
    i = end;
  }
  return output.join('');
}

async function renderMarkdown({ markdown, documentPath, resolveAsset, diagramRenderers }) {
  const md = createMarkdownRenderer();
  // Some older exports label actual raster images as application/octet-stream.
  // Inspect only the small signature before letting Markdown parse the image.
  const normalizeLink = md.normalizeLink.bind(md);
  md.normalizeLink = value => {
    const prefix = /^data:application\/octet-stream;base64,/i.exec(value);
    if (prefix) {
      const data = value.slice(prefix[0].length);
      const bytes = Buffer.from(data.slice(0, 32), 'base64');
      let mime = '';
      if (bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))) mime = 'image/png';
      else if (bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) mime = 'image/jpeg';
      else if (/^GIF8[79]a/.test(bytes.toString('ascii'))) mime = 'image/gif';
      else if (bytes.toString('ascii', 0, 4) === 'RIFF' && bytes.toString('ascii', 8, 12) === 'WEBP') mime = 'image/webp';
      if (mime) return normalizeLink(`data:${mime};base64,${data}`);
    }
    return normalizeLink(value);
  };
  addSourceLineMetadata(md);
  const diagrams = [];
  const embeddedSvgs = [];

  const defaultFence = md.renderer.rules.fence.bind(md.renderer.rules);
  md.renderer.rules.fence = (tokens, index, options, env, self) => {
    const token = tokens[index];
    const language = String(token.info || '').trim().split(/\s+/, 1)[0].toLowerCase();
    if (language === 'mermaid' || ['plantuml', 'puml', 'uml'].includes(language)) {
      const kind = language === 'mermaid' ? 'mermaid' : 'plantuml';
      const source = String(token.content || '');
      const id = `${kind}-${diagrams.length}-${sha1(source).slice(0, 12)}`;
      diagrams.push({ id, kind, source });
      return `<div class="mdext-diagram-placeholder" data-diagram-placeholder="${id}"></div>`;
    }
    if (language === 'svg') {
      const source = String(token.content || '');
      const id = `svg-${embeddedSvgs.length}-${sha1(source).slice(0, 12)}`;
      const lineStart = Array.isArray(token.map) ? token.map[0] : null;
      const lineEnd = Array.isArray(token.map) ? token.map[1] : null;
      embeddedSvgs.push({ id, source, lineStart, lineEnd });
      return `<div class="mdext-svg-placeholder" data-svg-placeholder="${id}"></div>`;
    }
    return defaultFence(tokens, index, options, env, self);
  };

  md.renderer.rules.html_block = (tokens, index) => {
    const token = tokens[index];
    const source = String(token.content || '').trim();
    if (/^<svg\b/i.test(source) && /<\/svg\s*>$/i.test(source)) {
      const id = `svg-${embeddedSvgs.length}-${sha1(source).slice(0, 12)}`;
      const lineStart = Array.isArray(token.map) ? token.map[0] : null;
      const lineEnd = Array.isArray(token.map) ? token.map[1] : null;
      embeddedSvgs.push({ id, source, lineStart, lineEnd });
      return `<div class="mdext-svg-placeholder" data-svg-placeholder="${id}"></div>`;
    }
    return showHidingTags(token.content);
  };

  const defaultImage = md.renderer.rules.image;
  md.renderer.rules.image = (tokens, index, options, env, self) => {
    const token = tokens[index];
    const srcIndex = token.attrIndex('src');
    if (srcIndex >= 0) {
      const original = token.attrs[srcIndex][1];
      const resolved = resolveAsset(documentPath, original);
      if (resolved) {
        token.attrs[srcIndex][1] = resolved;
      }
      token.attrSet('loading', 'lazy');
      const lineOf = (from, step) => {
        const line = [];
        for (let at = from + step; tokens[at] && !['softbreak', 'hardbreak'].includes(tokens[at].type); at += step) {
          line.push(tokens[at]);
        }
        return line;
      };
      // A picture between words, or a row of badges, stays in its line.
      if ([...lineOf(index, -1), ...lineOf(index, 1)].some((other) => other.type === 'image' || other.content.trim())) {
        token.attrJoin('class', 'mdext-inline-picture');
      }
    }
    return defaultImage(tokens, index, options, env, self);
  };

  const defaultLinkOpen = md.renderer.rules.link_open || ((tokens, index, options, _env, self) => self.renderToken(tokens, index, options));
  md.renderer.rules.link_open = (tokens, index, options, env, self) => {
    const token = tokens[index];
    const hrefIndex = token.attrIndex('href');
    if (hrefIndex >= 0) {
      const href = token.attrs[hrefIndex][1];
      if (!String(href).startsWith('#')) {
        token.attrSet('data-mdext-href', href);
        token.attrSet('href', '#');
      }
    }
    return defaultLinkOpen(tokens, index, options, env, self);
  };

  const forms = prepareForms(String(markdown || ''));
  const cards = [];
  const cardSource = renderAtlasCards(normalizeExportArtifacts(forms.source), source => {
    // Static recovered cards have their own light surface in either VS Code theme.
    const result = diagramRenderers.renderEmbeddedSvg(source.replace(/<svg\b([^>]*)>/, (tag, attributes) =>
      /\scolor\s*=/.test(attributes) ? tag : `<svg color="#222"${attributes}>`));
    return embeddedSvgShell({ ...result, source });
  }, source => md.renderInline(source), card => {
    const id = `atlas-${cards.length}-${sha1(card).slice(0, 12)}`;
    cards.push({ id, body: sanitizeRenderedMarkdown(card, true) });
    return `<div data-atlas-placeholder="${id}"></div>`;
  });
  const text = normalizeDilMarkdown(extractRawSvgBlocks(renderKnownDilWidgets(cardSource), embeddedSvgs));
  md.set({ typographer: !mayHaveFormulas(text) });
  let body = md.render(text);

  for (const embeddedSvg of embeddedSvgs) {
    const result = typeof diagramRenderers?.renderEmbeddedSvg === 'function'
      ? diagramRenderers.renderEmbeddedSvg(embeddedSvg.source)
      : { dataUri: '', error: 'Embedded SVG renderer is unavailable.' };
    const placeholder = `<div class="mdext-svg-placeholder" data-svg-placeholder="${embeddedSvg.id}"></div>`;
    body = body.replace(placeholder, () => embeddedSvgShell({
      ...embeddedSvg,
      dataUri: result.dataUri,
      error: result.error,
    }));
  }

  body = sanitizeRenderedMarkdown(body, false, (source) => resolveAsset(documentPath, source));
  for (const card of cards) {
    body = body.replace(`<div data-atlas-placeholder="${card.id}"></div>`, () => card.body);
  }

  for (const diagram of diagrams) {
    const placeholder = `<div class="mdext-diagram-placeholder" data-diagram-placeholder="${diagram.id}"></div>`;
    const renderer = diagram.kind === 'mermaid' ? diagramRenderers.mermaidChoice() : { renderer: 'plantuml' };
    body = body.replace(placeholder, () => diagramShell({ ...diagram, ...renderer }));
  }

  body = finishForms(body, forms);
  return { formFieldCount: forms.fields.length, formRevision: forms.revision, formError: forms.error, body, diagramCount: diagrams.length, embeddedSvgCount: embeddedSvgs.length + cards.reduce((count, card) => count + (card.body.match(/class="mdext-embedded-svg"/g) || []).length, 0) };
}

module.exports = {
  renderMarkdown,
  diagramShell,
};
