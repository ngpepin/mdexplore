'use strict';

/** Normalize what chat exports leave in Markdown, without changing the number
 * of lines. Mirrors `_prepare_markdown_for_render` of mdexplore.
 */
function normalizeExportArtifacts(markdown) {
  const lines = String(markdown || '').match(/[^\n]*\n|[^\n]+$/g) || [];
  const output = [...lines];
  const lonelyDollars = [];
  let fence = '';
  let writingOpen = false;
  let userCallout = false;

  lines.forEach((line, index) => {
    let content = line.replace(/[\r\n]+$/, '');
    const ending = line.slice(content.length);

    // A `>` that the user pasted, such as the prompt of a shell, is no quote
    // inside the quote that the export makes of a message.
    const quoted = /^[ \t]{0,3}>/.test(content);
    if (userCallout && quoted) {
      content = content.replace(/^([ \t]{0,3}>[ \t]?)>(?=[ \t]|$)/, '$1\\>');
      output[index] = content + ending;
    }
    userCallout = quoted && (userCallout || content.includes('cgpt-user-callout-marker'));

    const mark = /^[ \t]{0,3}(`{3,}|~{3,})(.*)$/.exec(content);
    if (fence) {
      if (mark && mark[1][0] === fence[0] && mark[1].length >= fence.length && !mark[2].trim()) {
        fence = '';
      }
      return;
    }
    if (mark) {
      fence = mark[1];
    } else if (/^[ \t]{0,3}:::writing\{[^{}\r\n]*\}[ \t]*$/.test(content)) {
      output[index] = ending;
      writingOpen = true;
    } else if (writingOpen && /^[ \t]{0,3}:::[ \t]*$/.test(content)) {
      output[index] = ending;
      writingOpen = false;
    } else if (content.trim() === '$') {
      lonelyDollars.push(index);
    }
  });

  // Some editors accept a lone `$` on the lines around a formula.
  for (let pair = 0; pair + 1 < lonelyDollars.length; pair += 2) {
    for (const index of [lonelyDollars[pair], lonelyDollars[pair + 1]]) {
      output[index] = lines[index].replace('$', () => '$$');
    }
  }
  return output.join('');
}

module.exports = { normalizeExportArtifacts };
