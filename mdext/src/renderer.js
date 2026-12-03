'use strict';

const MarkdownIt = require('markdown-it');
const { prepareForms, finishForms } = require('./formFields');
const { renderAtlasCards } = require('./atlas');
const { normalizeDilMarkdown } = require('./dilMarkdown');
const { renderKnownDilWidgets } = require('./dilWidgets');
const taskLists = require('markdown-it-task-lists');
const hljs = require('highlight.js');
const sanitizeHtml = require('sanitize-html');
const { escapeHtml, sha1, textToBase64 } = require('./utils');

const CALLOUTS = {
  NOTE: ['note', 'ℹ', 'Note'],
  TIP: ['tip', '✓', 'Tip'],
  IMPORTANT: ['important', '!', 'Important'],
  WARNING: ['warning', '⚠', 'Warning'],
  CAUTION: ['caution', '⛔', 'Caution'],
};

function installDollarMath(md) {
  md.inline.ruler.before('escape', 'mdext_dollar_math', (state, silent) => {
    const start = state.pos;
    if (state.src[start] !== '$' || state.src[start + 1] === '$' || state.src[start - 1] === '\\') {
      return false;
    }

    const first = state.src[start + 1];
    if (!first || /\s|\d/.test(first)) {
      return false;
    }

    let end = start + 1;
    while ((end = state.src.indexOf('$', end)) >= 0) {
      if (state.src[end - 1] === '\\') {
        end += 1;
        continue;
      }
      if (state.src[end + 1] === '$' || /\s/.test(state.src[end - 1] || '')) {
        end += 1;
        continue;
      }
      break;
    }
    if (end < 0) {
      return false;
    }

    if (!silent) {
      const token = state.push('mdext_math_inline', 'math', 0);
      token.content = state.src.slice(start + 1, end);
    }
    state.pos = end + 1;
    return true;
  });

  md.renderer.rules.mdext_math_inline = (tokens, index) => {
    return `<span class="mdext-math-inline">\\(${escapeHtml(tokens[index].content)}\\)</span>`;
  };
}

function createMarkdownRenderer() {
  const md = new MarkdownIt({
    html: true,
    linkify: true,
    typographer: true,
    highlight(code, language) {
      const requested = String(language || '').trim();
      try {
        if (requested && hljs.getLanguage(requested)) {
          return hljs.highlight(code, { language: requested, ignoreIllegals: true }).value;
        }
        return hljs.highlightAuto(code).value;
      } catch {
        return escapeHtml(code);
      }
    },
  }).enable(['table', 'strikethrough']);
  md.use(taskLists, { enabled: true, label: true, labelAfter: true });
  installDollarMath(md);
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

function sanitizeRenderedMarkdown(body, atlas = false) {
  const allowedStyles = { '*': {
    display: [/^(?:flex|grid)$/], 'flex-direction': [/^(?:row|column)$/],
    'grid-template-columns': [/^repeat\([1-6],\s*minmax\(0,\s*1fr\)\)$/],
    gap: [/^\d{1,3}px$/], width: [/^\d+(?:\.\d+)?(?:px|%)$/],
    height: [/^\d+(?:\.\d+)?px$/], background: [/^#[\da-fA-F]{3,8}$/],
    'border-radius': [/^999px$/], 'align-items': [/^center$/],
    'justify-content': [/^center$/], 'flex-wrap': [/^wrap$/],
    flex: [/^1$/], left: [/^\d+(?:\.\d+)?%$/],
  } };
  return sanitizeHtml(body, {
    allowedTags: sanitizeHtml.defaults.allowedTags.concat([
      'img', 'details', 'summary', 'mark', 'kbd', 's', 'del', 'ins', 'sub', 'sup',
      'aside', 'section', 'input', 'button',
    ]),
    allowedAttributes: {
      '*': ['class', 'id', 'title', 'aria-label', 'aria-pressed', 'role', 'tabindex', 'data-*', ...(atlas ? ['style'] : [])],
      a: ['href', 'title', 'data-mdext-href', 'data-mdext-external'],
      img: ['src', 'alt', 'title', 'width', 'height', 'loading'],
      code: ['class'],
      ol: ['start'],
      input: ['type', 'checked', 'disabled'],
      button: ['type', 'aria-pressed', 'class', 'data-*'],
    },
    ...(atlas ? { allowedStyles } : {}),
    allowedSchemes: ['http', 'https', 'mailto', 'tel', 'data'],
    allowedSchemesByTag: {
      img: ['http', 'https', 'data'],
    },
    allowProtocolRelative: false,
    disallowedTagsMode: 'discard',
  });
}

function transformCallouts(body) {
  return body.replace(
    /<blockquote([^>]*)>\s*<p([^>]*)>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*([^\r\n<]*)(?:\r?\n)?([\s\S]*?)<\/p>([\s\S]*?)<\/blockquote>/gi,
    (_match, blockAttrs, pAttrs, type, customTitle, firstParagraph, rest) => {
      const [cssKind, icon, defaultTitle] = CALLOUTS[String(type).toUpperCase()] || CALLOUTS.NOTE;
      const title = String(customTitle || '').trim() || defaultTitle;
      return `<aside class="mdext-callout mdext-callout-${cssKind}"${blockAttrs}>` +
        `<div class="mdext-callout-title"><span class="mdext-callout-icon">${icon}</span>${escapeHtml(title)}</div>` +
        `<div class="mdext-callout-content">${firstParagraph.trim() ? `<p${pAttrs}>${firstParagraph}</p>` : ''}${rest}</div></aside>`;
    },
  );
}

function embeddedSvgShell({ dataUri, error, lineStart, lineEnd }) {
  const lineAttrs = Number.isInteger(lineStart) && Number.isInteger(lineEnd)
    ? ` data-md-line-start="${lineStart}" data-md-line-end="${lineEnd}"`
    : '';
  if (dataUri) {
    return `<div class="mdext-svg-fence"${lineAttrs}>` +
      `<img class="mdext-embedded-svg" src="${dataUri}" alt="Embedded SVG image">` +
      '</div>';
  }
  return `<div class="mdext-svg-error"${lineAttrs}>${escapeHtml(error || 'Embedded SVG rendering failed.')}</div>`;
}

function diagramShell({ id, kind, source, renderedSvg, renderer, error }) {
  const rustSvgB64 = renderedSvg ? textToBase64(renderedSvg) : '';
  const sourceB64 = textToBase64(source);
  const rendererLabel = kind === 'mermaid' ? (renderer === 'rust' ? 'R' : 'J') : '';
  const toggle = kind === 'mermaid'
    ? `<button class="diagram-button renderer-toggle" title="Toggle Rust/JavaScript renderer" ${rustSvgB64 ? '' : 'data-rust-unavailable="1"'}>${rendererLabel}</button>`
    : '';
  const content = renderedSvg
    ? renderedSvg
    : kind === 'mermaid'
      ? '<div class="diagram-loading">Rendering Mermaid…</div>'
      : `<div class="diagram-error">${escapeHtml(error || 'Diagram rendering failed.')}</div>`;
  const errorNote = error
    ? `<div class="diagram-notice" title="${escapeHtml(error)}">${escapeHtml(error)}</div>`
    : '';

  return `<section class="diagram-shell ${kind}-shell" data-diagram-id="${id}" data-kind="${kind}" ` +
    `data-renderer="${renderer}" data-source-b64="${sourceB64}" data-rust-svg-b64="${rustSvgB64}">` +
    `<div class="diagram-toolbar">${toggle}` +
    '<button class="diagram-button fit-button">Fit</button>' +
    '<button class="diagram-button zoom-out-button" aria-label="Zoom out">−</button>' +
    '<button class="diagram-button zoom-in-button" aria-label="Zoom in">+</button>' +
    '<button class="diagram-button pan-left-button" aria-label="Pan left">←</button>' +
    '<button class="diagram-button pan-right-button" aria-label="Pan right">→</button>' +
    '<button class="diagram-button pan-up-button" aria-label="Pan up">↑</button>' +
    '<button class="diagram-button pan-down-button" aria-label="Pan down">↓</button>' +
    '<span class="diagram-zoom-label">100%</span></div>' +
    `${errorNote}<div class="diagram-viewport" tabindex="0"><div class="diagram-canvas">${content}</div></div></section>`;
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

  const defaultHtmlBlock = md.renderer.rules.html_block || ((tokens, index) => tokens[index].content);
  md.renderer.rules.html_block = (tokens, index, options, env, self) => {
    const token = tokens[index];
    const source = String(token.content || '').trim();
    if (/^<svg\b/i.test(source) && /<\/svg\s*>$/i.test(source)) {
      const id = `svg-${embeddedSvgs.length}-${sha1(source).slice(0, 12)}`;
      const lineStart = Array.isArray(token.map) ? token.map[0] : null;
      const lineEnd = Array.isArray(token.map) ? token.map[1] : null;
      embeddedSvgs.push({ id, source, lineStart, lineEnd });
      return `<div class="mdext-svg-placeholder" data-svg-placeholder="${id}"></div>`;
    }
    return defaultHtmlBlock(tokens, index, options, env, self);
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
  const cardSource = renderAtlasCards(forms.source, source => {
    // Static recovered cards have their own light surface in either VS Code theme.
    const result = diagramRenderers.renderEmbeddedSvg(source.replace(/<svg\b([^>]*)>/, (tag, attributes) =>
      /\scolor\s*=/.test(attributes) ? tag : `<svg color="#222"${attributes}>`));
    return embeddedSvgShell(result);
  }, source => md.renderInline(source), card => {
    const id = `atlas-${cards.length}-${sha1(card).slice(0, 12)}`;
    cards.push({ id, body: sanitizeRenderedMarkdown(card, true) });
    return `<div data-atlas-placeholder="${id}"></div>`;
  });
  let body = md.render(normalizeDilMarkdown(extractRawSvgBlocks(renderKnownDilWidgets(cardSource), embeddedSvgs)));
  body = transformCallouts(body);

  for (const embeddedSvg of embeddedSvgs) {
    const result = typeof diagramRenderers?.renderEmbeddedSvg === 'function'
      ? diagramRenderers.renderEmbeddedSvg(embeddedSvg.source)
      : { dataUri: '', error: 'Embedded SVG renderer is unavailable.' };
    const placeholder = `<div class="mdext-svg-placeholder" data-svg-placeholder="${embeddedSvg.id}"></div>`;
    body = body.replace(placeholder, embeddedSvgShell({
      ...embeddedSvg,
      dataUri: result.dataUri,
      error: result.error,
    }));
  }

  body = sanitizeRenderedMarkdown(body);
  for (const card of cards) {
    body = body.replace(`<div data-atlas-placeholder="${card.id}"></div>`, card.body);
  }

  const rendered = await Promise.all(diagrams.map(async (diagram) => {
    if (diagram.kind === 'mermaid') {
      const result = await diagramRenderers.renderMermaid(diagram.source);
      return {
        ...diagram,
        renderedSvg: result.svg,
        renderer: result.renderer,
        error: result.error,
      };
    }
    const result = await diagramRenderers.renderPlantUml(diagram.source);
    return {
      ...diagram,
      renderedSvg: result.svg,
      renderer: 'plantuml',
      error: result.error,
    };
  }));

  for (const diagram of rendered) {
    const placeholder = `<div class="mdext-diagram-placeholder" data-diagram-placeholder="${diagram.id}"></div>`;
    body = body.replace(placeholder, diagramShell(diagram));
  }

  body = finishForms(body, forms);
  return { formFieldCount: forms.fields.length, formRevision: forms.revision, formError: forms.error, body, diagramCount: diagrams.length, embeddedSvgCount: embeddedSvgs.length + cards.reduce((count, card) => count + (card.body.match(/class="mdext-embedded-svg"/g) || []).length, 0) };
}

module.exports = {
  renderMarkdown,
  transformCallouts,
  diagramShell,
};
