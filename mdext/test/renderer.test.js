'use strict';

const os = require('node:os');
const assert = require('node:assert/strict');
const test = require('node:test');
const path = require('node:path');
const fs = require('node:fs');
const { renderMarkdown, diagramShell } = require('../src/renderer');
const { DiagramRenderers } = require('../src/diagramRenderers');
const { mayHaveFormulas } = require('../src/dollarMath');
const { resolveRelativeFile, isMarkdownPath } = require('../src/utils');

// A reported document, which is not in the repository.
const aigile = path.join(__dirname, '../../issues/SVG-rendering/2026-11-02 Create AIgile Summary.md');
const noAigile = !fs.existsSync(aigile) && 'the reported document is not in the repository';

const fakeRenderers = {
  mermaidChoice: () => ({ renderer: 'javascript', choice: true }),
  renderEmbeddedSvg(source) {
    return {
      dataUri: `data:image/svg+xml;base64,${Buffer.from(source, 'utf8').toString('base64')}`,
      error: '',
    };
  },
};

test('exported callouts retain same-paragraph images and recognize mislabeled raster data', async () => {
  const png = 'iVBORw0KGgoAAAANSUhEUg==';
  const uri = `data:application/octet-stream;base64,${png}`;
  const result = await renderMarkdown({
    markdown: `> [!warning] User\n> <span class="cgpt-user-callout-marker"></span>\n> ![upload](${uri})\n> Question about the picture\n\n\`\`\`text\n![literal](${uri})\n\`\`\`\n\n![unknown](data:application/octet-stream;base64,PHNjcmlwdD4=)`,
    documentPath: '/tmp/upload.md', resolveAsset: (_, value) => value, diagramRenderers: fakeRenderers,
  });
  assert.match(result.body, /mdext-callout-warning/);
  assert.match(result.body, /<img src="data:image\/png;base64,/);
  assert.match(result.body, /Question about the picture<\/p>/);
  assert.ok(result.body.includes(`![literal](${uri})`));
  assert.doesNotMatch(result.body, /<img[^>]*alt="unknown"/);
});

test('renders Markdown, callouts, source metadata, and diagram controls', async () => {
  const markdown = [
    '# Title',
    '',
    '> [!NOTE] Read this',
    '> Body text.',
    '',
    '```mermaid',
    'flowchart LR',
    '  A --> B',
    '```',
    '',
    '```plantuml',
    'Alice -> Bob: hello',
    '```',
  ].join('\n');
  const result = await renderMarkdown({
    markdown,
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });

  assert.match(result.body, /<h1[^>]*data-md-line-start="0"/);
  assert.match(result.body, /mdext-callout-note/);
  assert.match(result.body, /renderer-toggle[^>]*>J<\/button>/);
  assert.match(result.body, />Fit<\/button>/);
  assert.match(result.body, /plantuml-shell/);
  assert.equal(result.diagramCount, 2);
});

test('renders fenced and raw embedded SVG as images while leaving SVG in code fences literal', async () => {
  const markdown = [
    '```svg',
    '<svg xmlns="http://www.w3.org/2000/svg"><text>Fenced</text></svg>',
    '```',
    '',
    '<svg xmlns="http://www.w3.org/2000/svg">',
    '<text>Raw</text>',
    '</svg>',
    '',
    '```text',
    '<svg xmlns="http://www.w3.org/2000/svg"><text>Literal</text></svg>',
    '```',
  ].join('\n');
  const result = await renderMarkdown({
    markdown,
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });

  assert.equal(result.embeddedSvgCount, 2);
  assert.equal((result.body.match(/class="mdext-embedded-svg"/g) || []).length, 2);
  assert.match(result.body, /src="data:image\/svg\+xml;base64,/);
  assert.match(result.body, /language-text/);
  assert.doesNotMatch(result.body, /mdext-svg-placeholder/);
});

test('embedded SVG sanitizer and cache reuse unchanged sources and invalidate changed sources', () => {
  const context = {
    asAbsolutePath(relativePath) {
      return path.join('/tmp/mdext-svg-test', relativePath);
    },
  };
  const configuration = { get(_key, fallback) { return fallback; } };
  const renderers = new DiagramRenderers(context, () => configuration);
  const original = '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><script>alert(2)</script><a href="javascript:alert(3)"><text>Safe</text></a></svg>';
  const changed = original.replace('Safe', 'Changed');

  const first = renderers.renderEmbeddedSvg(original);
  const second = renderers.renderEmbeddedSvg(original);
  const third = renderers.renderEmbeddedSvg(changed);
  const decoded = Buffer.from(first.dataUri.split(',', 2)[1], 'base64').toString('utf8').toLowerCase();

  assert.equal(first.error, '');
  assert.equal(first.dataUri, second.dataUri);
  assert.notEqual(first.dataUri, third.dataUri);
  assert.equal(renderers.embeddedSvgCache.size, 2);
  assert.doesNotMatch(decoded, /<script/i);
  assert.doesNotMatch(decoded, /onload=/i);
  assert.doesNotMatch(decoded, /javascript:/i);
  assert.match(decoded, />safe</);
});

test('renders both legacy SVG diagrams from the reported Markdown issue', { skip: noAigile }, async () => {
  const source = fs.readFileSync(aigile, 'utf8');
  const context = { asAbsolutePath(relativePath) { return path.join(__dirname, relativePath); } };
  const renderers = new DiagramRenderers(context, () => ({ get(_key, fallback) { return fallback; } }));
  const result = await renderMarkdown({
    markdown: source,
    documentPath: 'reported-issue.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: renderers,
  });
  const encoded = [...result.body.matchAll(/<img class="mdext-embedded-svg" src="data:image\/svg\+xml;base64,([^"\s]+)"/g)];
  assert.equal(result.embeddedSvgCount, 2);
  assert.equal(encoded.length, 2);
  assert.doesNotMatch(result.body, /mdext-svg-error/);
  const images = encoded.map((match) => Buffer.from(match[1], 'base64').toString('utf8'));
  for (const svg of images) {
    assert.match(svg, /xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
    assert.equal((svg.match(/<rect\b/g) || []).length, 4);
    assert.doesNotMatch(svg, /\{#(?:each|if)|\$\{/);
  }
  // Embedded image documents cannot inherit currentColor from the webview.
  // Verify their own light/dark foreground rules survive SVG serialization.
  for (const svg of images) {
    assert.match(svg, /<style>:root\{color:#111827\}/);
    assert.match(svg, /@media \(prefers-color-scheme:dark\)\{:root\{color:#f8fafc\}\}/);
    assert.match(svg, /fill="currentColor"/);
  }
  assert.match(images[0], /Requirements/);
  assert.match(images[0], /Code/);
  assert.match(images[1], /Intent/);
  assert.match(images[1], /Feedback revises earlier assumptions/);
});

test('legacy ChatGPT layout in reported document renders as prose and links, not code', { skip: noAigile }, async () => {
  const source = fs.readFileSync(aigile, 'utf8');
  const context = { asAbsolutePath(relativePath) { return path.join(__dirname, relativePath); } };
  const renderers = new DiagramRenderers(context, () => ({ get(_key, fallback) { return fallback; } }));
  const result = await renderMarkdown({
    markdown: source,
    documentPath: 'reported-issue.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: renderers,
  });
  const tree = result.body.split('10.1 Recommended repository organization')[1].split('10.2 Comparing the three implementation paths')[0];
  const section = result.body.split('10.2 Comparing the three implementation paths')[1].split('10.3 Representative Claude Code workflow')[0];
  // The exported CodeBlock must retain a preformatted repository tree, not
  // flatten its indentation or its nested branches into ordinary prose.
  assert.match(tree, /<pre\b/);
  assert.match(tree, /\.aigile\/\n├── constitution\.md\n├── standards\/\n│   ├── api\.md/);
  assert.doesNotMatch(tree, /<CodeBlock/);
  assert.doesNotMatch(section, /\*\*\*\*/);
  assert.match(section, /<p[^>]*>The adapter installs an extension/);
  assert.match(section, /<p[^>]*>The main advantage is process enforcement/);
  assert.match(section, /<p[^>]*>Best suited to teams wanting/);
  assert.match(section, /data-mdext-href="https:\/\/www\.goaigile\.net\/docs\/tutorials\/speckit\/"/);
  // An inline <code> is legitimate for `aigile-loop`; only code BLOCKS
  // indicate the exported DIL layout was mistakenly parsed as a fence.
  assert.doesNotMatch(section, /<pre\b|&lt;text|<Link\b|```/);
  assert.equal(result.embeddedSvgCount, 2);
  assert.doesNotMatch(result.body, /mdext-svg-error/);
});

test('exported AIgile readiness and 90-day roadmap become accessible safe HTML widgets', { skip: noAigile }, async () => {
  const source = fs.readFileSync(aigile, 'utf8');
  const result = await renderMarkdown({
    markdown: source,
    documentPath: '/tmp/docs/aigile.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });
  const body = result.body;
  assert.match(body, /data-aigile-roadmap="1"/);
  assert.match(body, /data-aigile-readiness="1"/);
  assert.equal((body.match(/class="aigile-roadmap-day"/g) || []).length, 3);
  assert.equal((body.match(/class="aigile-roadmap-phase"/g) || []).length, 3);
  assert.equal((body.match(/class="aigile-readiness-area"/g) || []).length, 7);
  assert.equal((body.match(/class="aigile-rating"/g) || []).length, 35);
  assert.match(body, /aria-pressed="false"/);
  assert.match(body, /data-aigile-prepare/);
  assert.match(body, /data-aigile-request/);
  assert.match(body, /Technical knowledge/);
  assert.match(body, /Phase 2 - Run controlled end-to-end pilots/);
  assert.doesNotMatch(body, /\{@body const dimensions|\{#each dimensions|\{#if answered/);
  assert.doesNotMatch(body, /<pressable|<title size="lg">90-day roadmap/);
});

test('unknown DIL code is not interpreted as a script by the readiness converter', () => {
  const { renderKnownDilWidgets } = require('../src/dilWidgets');
  const source = '{@body const dimensions = [{name:"<img>",detail:"evil"}]}\n';
  assert.equal(renderKnownDilWidgets(source), source);
});

test('legacy DIL layout cleanup does not consume actual fenced code', async () => {
  const result = await renderMarkdown({
    markdown: '<box gap={2}>\n\n```javascript\nconst answer = 42;\n```\n\n  Normal prose.\n</box>\n',
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });
  assert.match(result.body, /language-javascript/);
  assert.match(result.body, /hljs-keyword[^>]*>const<\/span> answer/);
  assert.match(result.body, /<p[^>]*>Normal prose\.<\/p>/);
});

test('unsupported DIL expressions fail closed instead of executing code', () => {
  const context = { asAbsolutePath(relativePath) { return path.join(__dirname, relativePath); } };
  const renderers = new DiagramRenderers(context, () => ({ get(_key, fallback) { return fallback; } }));
  const source = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 55">',
    '  {#each ["Plan", "Build"] as label,i}',
    '    <text x={eval("not safe")}>{label}</text>',
    '  {/each}',
    '</svg>',
  ].join('\n');
  const result = renderers.renderEmbeddedSvg(source);
  assert.equal(result.dataUri, '');
  assert.match(result.error, /Unsupported ChatGPT DIL/);
});

test('currency dollar signs are not interpreted as inline math', async () => {
  const result = await renderMarkdown({
    markdown: '$57,217 annual base; $2,193.23 biweekly base',
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });

  assert.match(result.body, /\$57,217 annual base; \$2,193\.23 biweekly base/);
  assert.doesNotMatch(result.body, /mdext-math-inline/);
});

test('legitimate single-dollar inline math is emitted with explicit MathJax delimiters', async () => {
  const result = await renderMarkdown({
    markdown: 'The relation $x^2 + y^2$ is useful.',
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });

  assert.match(result.body, /class="mdext-math-inline"/);
  assert.match(result.body, /\\\(x\^2 \+ y\^2\\\)/);
});

test('sanitizes executable source HTML while retaining supported structure', async () => {
  const result = await renderMarkdown({
    markdown: '<script>globalThis.pwned = true</script>\n\n<img src="javascript:alert(1)" onerror="alert(1)">',
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });
  assert.doesNotMatch(result.body, /<script/i);
  assert.doesNotMatch(result.body, /onerror/i);
  assert.doesNotMatch(result.body, /javascript:/i);
});

test('transforms GitHub and Obsidian style callouts', async () => {
  const output = await render('> [!WARNING] Careful\n>\n> Details');
  assert.match(output, /mdext-callout-warning/);
  assert.match(output, /Careful/);
  assert.match(output, /Details/);
});

test('diagrams are drawn by the page, with a choice only where there is mmdr', () => {
  const diagram = { id: 'mermaid-1', kind: 'mermaid', source: 'flowchart LR\nA-->B', renderer: 'javascript' };
  const output = diagramShell({ ...diagram, choice: true });
  const toggle = output.indexOf('renderer-toggle');
  assert.ok(toggle >= 0 && output.indexOf('fit-button') > toggle);
  assert.match(output, />J<\/button>/);
  assert.match(output, /data-renderer="javascript" data-source-b64="Zmxvd2NoYXJ0IExSCkEtLT5C"/);
  assert.match(output, /diagram-loading/);
  assert.doesNotMatch(diagramShell({ ...diagram, choice: false }), /renderer-toggle/);
  assert.match(diagramShell({ id: 'uml-1', kind: 'plantuml', source: 'A -> B', renderer: 'plantuml' }), /data-renderer="plantuml".*Rendering PlantUML/s);
});

test('resolves relative file paths and recognizes Markdown extensions', () => {
  assert.equal(resolveRelativeFile('/tmp/docs/a.md', '../img/p.png'), '/tmp/img/p.png');
  assert.equal(isMarkdownPath('README.md'), true);
  assert.equal(isMarkdownPath('notes.markdown#section'), true);
  assert.equal(isMarkdownPath('image.png'), false);
});

async function render(markdown) {
  const result = await renderMarkdown({
    markdown,
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_documentPath, value) => value,
    diagramRenderers: fakeRenderers,
  });
  return result.body;
}

test('scripts, class names and prices between dollar signs stay text', async () => {
  for (const code of [
    'cp $FILE_ONE/a-b* "$DIR"/x && echo $HOME/bin', 'echo "$(date "+%F")" and "$x"', '$WORKDIR/page-$n.png',
    '$TMP && ls -l $x', '$PATH:$HOME/bin', '$5 billion in foregone output (in 2024$)', '$10/month and $x',
    'KafkaRaftServer.$anonfun$startup$1$adapted', "$exclude = [0 => Symfony\\Component\\Loader, 1 => $x]",
    's/$DAY/$(tput setaf 2)$DAY$(tput sgr0)/', 'kill $$ and echo $$', "$state remains in state '$y'",
  ]) {
    assert.doesNotMatch(await render(code), /mdext-math/, code);
  }
});

test('formulas are found with digits, commands and brackets in them', async () => {
  for (const formula of [
    'x', 'P_{LLM}(x)', 'C_L/C_D', 'E=mc^2', 'dx/dt', 'P(spam | email)', '[0,1)', '2\\pi', '100', '44\\%', '\\Delta x',
    'SOC > SOC_{reserve}', '((a+b)c)^2', '\\text{two words here}', '2^{1.8}',
  ]) {
    const body = await render(`before $${formula}$ after`);
    assert.ok(body.includes(`mdext-math-inline">\\(${formula.replace('>', '&gt;')}\\)</span>`), `${formula}: ${body}`);
  }
});

test('display formulas reach MathJax as they were written', async () => {
  const tex = 'a_1 * b_2 * c \\\\ \\{x\\}\n= _z_';
  for (const markdown of [`$$\n${tex}\n$$`, `text\n$$\n${tex}\n$$\nmore`, `> $$\n> ${tex.replace('\n', '\n> ')}\n> $$`, `$\n${tex}\n$`]) {
    assert.ok((await render(markdown)).includes(`\\[${tex}\\]</div>`), markdown);
  }
  assert.match(await render('$$E = \\hat{D} |x\\rangle$$'), /math-block"[^>]*>\\\[E = \\hat\{D\} \|x\\rangle\\\]<\/div>/);
  assert.match(await render('so $$x_1 * y_2$$ holds'), /so <span class="mdext-math-display">\\\[x_1 \* y_2\\\]<\/span> holds/);
  assert.doesNotMatch(await render('    $$\n    x\n    $$\n\n```\n$$\nx\n$$\n```'), /mdext-math/);
});

test('callouts keep nested quotes, unknown kinds and formatted titles', async () => {
  const body = await render('> [!USER]\n> <span class="cgpt-user-callout-marker"></span>\n> > pasted prompt\n>\n> last\n\nafter');
  assert.match(body, /<aside class="mdext-callout mdext-callout-note"[^>]*data-md-line-start="0"/);
  assert.match(body, /<\/span>User<\/div>/);
  assert.match(body, /&gt; pasted prompt/);
  assert.match(body, /last<\/p>\s*<\/div><\/aside>\s*<p[^>]*>after/);
  assert.doesNotMatch(body, /\[!/);
  const nested = await render('> [!TIP]- A `b` **c**\n> one\n>\n> > two\n>\n> three');
  assert.match(nested, /mdext-callout-tip/);
  assert.match(nested, /<\/span>A b c<\/div><div class="mdext-callout-content"><p[^>]*>one<\/p>/);
  assert.match(nested, /two<\/p>\s*<\/blockquote>\s*<p[^>]*>three<\/p>\s*<\/div><\/aside>/);
  assert.match(await render('> [!NOTE]no space'), /<blockquote[^>]*>\s*<p[^>]*>\[!NOTE\]no space/);
});

test('leftovers of chat exports do not show, but the lines stay where they are', async () => {
  const body = await render(':::writing{variant="email" id="1"}\nDear all\n:::\n\n:::\n\n```\n:::writing{id="2"}\n```');
  assert.match(body, /<p data-md-line-start="1" data-md-line-end="2">Dear all<\/p>/);
  assert.match(body, /<p data-md-line-start="4"[^>]*>:::<\/p>/);
  assert.equal(body.split('writing').length, 2, 'only the one in the code block');
});

test('pasted web pages keep their text and nothing swallows what follows', async () => {
  const body = await render('<style>\n.a { b: c }\n\nif (a<b) d();\n</style>\n\nSee <script>let q = 1;</script> and <title>T</title>.');
  assert.match(body, /&lt;style&gt;[^]*\.a \{ b: c \}[^]*if \(a&lt;b\) d\(\);[^]*&lt;\/style&gt;/);
  assert.match(body, /&lt;script&gt;let q = 1;&lt;\/script&gt; and &lt;title&gt;T&lt;\/title&gt;\./);
  assert.match(await render('<Card title="x" />\n\ntext\n\n<div class="a" />\n\nend'), /<div class="a"><\/div>\s*<p[^>]*>end/);
  assert.match(await render('<title size="2xl" color="default">17</title>'), /<strong>17<\/strong>/);
});

test('tables keep alignment, joined cells and widths', async () => {
  const body = await render('| a | b |\n|---|--:|\n| 1 | 2 |');
  assert.match(body, /<td style="text-align:right">2<\/td>/);
  const html = await render('<table width="300"><tr><td colspan="2" rowspan="3" align="right" style="width:40%;position:fixed">A</td></tr></table>\n\n<p align="center">c</p>');
  assert.match(html, /<table width="300"><tr><td colspan="2" rowspan="3" align="right" style="width:40%">/);
  assert.match(html, /<p align="center">/);
});

test('an SVG that cannot be drawn is shown as source', async () => {
  const { body } = await renderMarkdown({
    markdown: '```svg\n<svg>{#each x}</svg>\n```', documentPath: '/tmp/a.md', resolveAsset: (_, value) => value,
    diagramRenderers: { renderEmbeddedSvg: () => ({ dataUri: '', error: 'Unsupported' }) },
  });
  assert.match(body, /mdext-svg-error[^]*Unsupported<pre><code class="language-svg">&lt;svg&gt;\{#each x\}/);
});

test('pictures and links in HTML work as those in Markdown', async () => {
  const { body } = await renderMarkdown({
    markdown: '<img src="a b.png" width="40"> ![](c.png) <a href="other.md">o</a> <a href="#top">t</a> <a href="javascript:alert(1)">j</a>',
    documentPath: '/tmp/docs/sample.md',
    resolveAsset: (_, value) => (value.startsWith('https:') ? value : `https://resource/${value}`),
    diagramRenderers: fakeRenderers,
  });
  assert.match(body, /<img src="https:\/\/resource\/a b\.png" width="40" \/>/);
  assert.match(body, /<img src="https:\/\/resource\/c\.png"/);
  assert.match(body, /<a href="#" data-mdext-href="other\.md">o<\/a> <a href="#top">t<\/a> <a>j<\/a>/);
});

test('a task with formatting shows its text once', async () => {
  const body = await render('- [ ] open **now** with `code`\n\n- [x] [link](a.md)');
  assert.equal(body.replace(/<[^>]*>/g, '').replace(/\s+/g, ' ').trim(), 'open now with code link');
  assert.equal(body.match(/type="checkbox"/g).length, 2);
});

test('list items and paths are not taken for typographic signs', async () => {
  const body = await render('(a) one, (c) three, (r) and (tm), ../up and ..., a -- b, x---y, +-1, --flag, https://a.b/c--d');
  const text = body.replace(/<[^>]*>/g, '').trim();
  assert.equal(text, '(a) one, (c) three, (r) and (tm), ../up and …, a – b, x—y, +-1, --flag, https://a.b/c--d');
});

test('documents with formulas keep quotes, dots and dashes as they were typed', async () => {
  const typed = 'It\'s "so"... a -- b';
  const shown = async (markdown) => (await render(markdown)).replace(/<[^>]*>/g, '').replaceAll('&quot;', '"').trim();
  assert.equal(await shown(typed), 'It’s “so”… a – b');
  assert.equal(await shown(typed + ' for $12 and $15'), 'It’s “so”… a – b for $12 and $15');
  assert.ok((await shown(typed + ' $x$')).startsWith(typed));
  assert.ok((await shown(typed + '\n\n$$\nx\n$$')).startsWith(typed));
});

test('formulas are suspected as in the Rust programs', () => {
  // The cases of `prices_are_not_math` in mdexplore-rust/src/markdown.rs, and more.
  const long = 'x'.repeat(401);
  for (const text of ['Let $x + y$ be', '$$\nE=mc^2\n$$', 'cp $T $B', 'a $b\\$c$ d', '$' + long + '$']) {
    assert.ok(mayHaveFormulas(text), text);
  }
  for (const text of ['Costs $12 and $15 today', 'From US$5 to $9.', 'a $b', 'a $b\\$ c', 'a $b\nc$ d', '$$', 'a $x$5', '$x' + long + '$']) {
    assert.ok(!mayHaveFormulas(text), text);
  }
});

test('mmdr is only an alternative, and tries a bad diagram once', async () => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'mdext-mmdr-'));
  const settings = {};
  const renderers = new DiagramRenderers({ asAbsolutePath: (name) => path.join(folder, name) }, () => ({ get: (name, value) => settings[name] ?? value }));
  try {
    assert.deepEqual(renderers.mermaidChoice(), { renderer: 'javascript', choice: false });
    if (process.platform !== 'linux' || process.arch !== 'x64') {
      return;
    }
    fs.mkdirSync(path.join(folder, 'bin', 'linux-x64'), { recursive: true });
    const log = path.join(folder, 'log');
    fs.writeFileSync(path.join(folder, 'bin', 'linux-x64', 'mmdr'), `#!/bin/sh\necho run >> '${log}'\necho 'bad diagram' >&2\nexit 1\n`, { mode: 0o755 });
    assert.deepEqual(renderers.mermaidChoice(), { renderer: 'javascript', choice: true });
    settings.mermaidBackend = 'rust';
    assert.deepEqual(renderers.mermaidChoice(), { renderer: 'rust', choice: true });
    const first = await renderers.renderWithMmdr('flowchart LR\n A -->', 'dark');
    assert.deepEqual(first, { svg: '', error: 'bad diagram' });
    const runs = fs.readFileSync(log, 'utf8');
    assert.deepEqual(await renderers.renderWithMmdr('flowchart LR\n A -->', 'dark'), first);
    assert.equal(fs.readFileSync(log, 'utf8'), runs);
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
});

test('unlabeled blocks are colored only if they look like code', async () => {
  const block = (text, language = '') => render(`\`\`\`${language}\n${text}\n\`\`\``);
  for (const text of ['no language here', '+---+     +---+\n| A | --> | B |\n+---+     +---+', 'src/\n  main.rs\n  lib.rs', 'Total 3 files in 2 folders']) {
    assert.doesNotMatch(await block(text), /hljs-/, text);
  }
  assert.match(await block('def area(width):\n    return width * 2'), /hljs-keyword">def/);
  assert.match(await block('{"name": [1, 2, true]}'), /hljs-attr/);
  assert.match(await block('SELECT name FROM people;'), /hljs-keyword">SELECT/);
  assert.match(await block('if x: pass', 'python'), /hljs-keyword">if/);
  assert.doesNotMatch(await block('if x: pass', 'no-such-language'), /hljs-/);
});
