'use strict';

const { escapeHtml } = require('./utils');

const CALLOUTS = {
  note: ['ℹ', 'Note'],
  tip: ['✓', 'Tip'],
  important: ['!', 'Important'],
  warning: ['⚠', 'Warning'],
  caution: ['⛔', 'Caution'],
};
const MARKER = /^\s*\[!([A-Za-z0-9_-]+)\]\s*[+-]?(?:\s+(\S.*?))?\s*$/;

function isBlank(token) {
  return ['softbreak', 'hardbreak'].includes(token.type)
    || (token.type === 'text' && !token.content.trim())
    || (token.type === 'html_inline' && /^(?:<\/?span\b|<!--)/i.test(token.content));
}

/** Turn quotes that start with `[!NOTE]` into boxes. As in mdexplore, a kind
 * that is not known, such as `[!USER]`, looks like a note with that title.
 */
function installCallouts(md) {
  md.core.ruler.push('mdext_callouts', (state) => {
    const { tokens } = state;
    for (let index = 0; index + 2 < tokens.length; index += 1) {
      const [quote, paragraph, inline] = tokens.slice(index, index + 3);
      if (quote.type !== 'blockquote_open' || paragraph.type !== 'paragraph_open' || !inline.content.startsWith('[!')) {
        continue;
      }
      const lineEnd = inline.children.findIndex((token) => ['softbreak', 'hardbreak'].includes(token.type));
      const firstLine = lineEnd < 0 ? inline.children : inline.children.slice(0, lineEnd);
      const text = firstLine.filter((token) => ['text', 'text_special', 'code_inline'].includes(token.type));
      const marker = MARKER.exec(text.map((token) => token.content).join(''));
      if (!marker) {
        continue;
      }
      const type = marker[1].toLowerCase();
      const kind = CALLOUTS[type] ? type : 'note';
      const [icon, title] = CALLOUTS[type] || [CALLOUTS.note[0], type[0].toUpperCase() + type.slice(1)];

      inline.children = [
        ...firstLine.filter((token) => token.type === 'html_inline' || token.type === 'image'),
        ...(lineEnd < 0 ? [] : inline.children.slice(lineEnd + 1)),
      ];
      if (inline.children.every(isBlank)) {
        paragraph.hidden = true;
        tokens[index + 3].hidden = true;
      }
      const close = tokens.findIndex((token, at) => at > index && token.type === 'blockquote_close' && token.level === quote.level);
      quote.type = 'mdext_callout_open';
      quote.tag = 'aside';
      quote.attrJoin('class', `mdext-callout mdext-callout-${kind}`);
      tokens[close].type = 'mdext_callout_close';
      const header = new state.Token('mdext_callout_title', '', 0);
      header.meta = { icon, title: marker[2] || title };
      tokens.splice(index + 1, 0, header);
    }
  });
  md.renderer.rules.mdext_callout_title = (tokens, index) => {
    const { icon, title } = tokens[index].meta;
    return `<div class="mdext-callout-title"><span class="mdext-callout-icon">${icon}</span>${escapeHtml(title)}</div>` +
      '<div class="mdext-callout-content">';
  };
  md.renderer.rules.mdext_callout_close = () => '</div></aside>\n';
}

module.exports = { installCallouts };
