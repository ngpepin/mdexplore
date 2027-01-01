'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const { expression, expand, renderAtlasCards } = require('../src/atlas');
const { renderMarkdown } = require('../src/renderer');
const { DiagramRenderers } = require('../src/diagramRenderers');
const root = path.resolve(__dirname, '../..');
const fixtureRoot = path.join(root, 'issues/Rendering-incl-ATLAS');
const renderers = new DiagramRenderers({ asAbsolutePath: p => p }, {});
const render = markdown => renderMarkdown({ markdown, documentPath: '/tmp/atlas.md', resolveAsset: (_, p) => p, diagramRenderers: renderers });

for (const file of ['2026-12-03 Drug Absorption Half Lives.md', '2026-12-03 Structural Analogies of Memory Leaks.md', '2026-12-02 Identify Maya Glyphs.md']) {
  const skip = !fs.existsSync(path.join(fixtureRoot, file)) && 'the exported document is not in the repository';
  test(`recovers real ATLAS export: ${file}`, { skip }, async () => {
    const result = await render(fs.readFileSync(path.join(fixtureRoot, file), 'utf8'));
    const maya = file.includes('Maya');
    assert.equal(result.embeddedSvgCount, maya ? 6 : 1);
    assert.equal((result.body.match(/class="atlas-card"/g) || []).length, 1);
    assert.doesNotMatch(result.body, /\{#each|DIL\.useState|mdext-svg-error|Cite refs/);
    assert.match(result.body, /data-md-line-start="\d+" data-md-line-end="\d+"/);
    assert.match(result.body, /display:flex;flex-direction:column;gap:12px/);
    const svg = Buffer.from(/data:image\/svg\+xml;base64,([^"\s]+)/.exec(result.body)[1], 'base64').toString();
    assert.match(svg, /xmlns="http:\/\/www.w3.org\/2000\/svg"/);
    assert.match(svg, maya ? /width="90px"/ : /width="340"/);
    assert.match(svg, /font-family="Arial, Helvetica, sans-serif"/);
    assert.doesNotMatch(svg, /prefers-color-scheme:dark/); // card is light in both themes
    if (maya) {
      assert.match(result.body, /class="mdext-callout mdext-callout-warning"/);
      assert.match(result.body, /src="data:image\/png;base64,/);
      assert.doesNotMatch(result.body, /!\[image\]\(data:/);
      assert.equal((result.body.match(/<table/g) || []).length, 1);
      assert.match(result.body, /display:grid;grid-template-columns:repeat\(3,minmax\(0,1fr\)\)/);
      const graphics = [...result.body.matchAll(/data:image\/svg\+xml;base64,([^"\s]+)/g)];
      for (const [index, n] of [12, 17, 11, 10, 13, 16].entries()) {
        const numeral = Buffer.from(graphics[index][1], 'base64').toString();
        assert.equal((numeral.match(/<rect /g) || []).length, Math.floor(n / 5));
        assert.equal((numeral.match(/<circle /g) || []).length, n % 5);
        assert.ok(result.body.includes(`${Math.floor(n / 5)} bars, ${n % 5} dots`));
      }
    } else if (file.includes('Drug')) {
      assert.equal((result.body.match(/<table/g) || []).length, 10);
      const paths = [...svg.matchAll(/<path d="([^"]+)"/g)].map(m => m[1]);
      assert.equal(paths.length, 3);
      assert.equal((paths[0].match(/L/g) || []).length, 96);
      const endpoint = Number(paths[0].split(',').at(-1));
      assert.ok(Math.abs(endpoint - (185 - 165 * .5 ** (48 / 6.3))) < 1e-9);
      for (const value of ['41.5%', '47.7%', '54.0%', 'Initial state: 8']) assert.ok(result.body.includes(value));
      assert.match(result.body, /left:16\.666/);
      assert.ok(result.body.includes(`width:${100 * .5 ** (8 / 6.3)}%`));
    } else {
      assert.equal((result.body.match(/<table/g) || []).length, 1);
      assert.equal((svg.match(/<line /g) || []).length, 6);
      assert.match(svg, /stroke-linejoin="round"/);
      assert.match(result.body, /Healthy reclamation/);
    }
  });
}

test('arithmetic and literal data agree with Python recovery', () => {
  const cases = ['185-165*Math.pow(0.5,48/6.3)', '(100*Math.pow(.5,8/6.3)).toFixed(1)', '[{name:"true: x || y",hl:6.3}]', '1===0?"M":"L"', '`width ${39+96/96*285}`'];
  const js = JSON.parse(JSON.stringify(cases.map(source => expression(source))));
  const expected = [184.1606906282407, '41.5', [{name: 'true: x || y', hl: 6.3}], 'L', 'width 324'];
  assert.deepEqual(js, expected);
});

test('rejects executable expressions and expansion bombs', () => {
  for (const source of ['process.exit()', 'globalThis', '({}).constructor', '({}).__proto__', 'Math.pow(2,10000000)', '"x" * 10000000', '1/0', 'eval("1")', 'Array.from({length:999999},(_,i)=>`x`).join(" ")']) {
    assert.throws(() => expression(source), undefined, source);
  }
  assert.throws(() => expression('('.repeat(100) + '1' + ')'.repeat(100)));
  assert.equal(expand('<text>{label}</text>', { label: '<script>&' }), '<text>&lt;script&gt;&amp;</text>');
  assert.equal(Object.prototype.polluted, undefined);
  for (const source of ['1%0', 'Array.from({length:257})', 'Array.from({length:-1})', 'Array.from({length:2.5})', 'Array.from({length:true})', 'Math.floor("2")', 'Math.floor(1,2)']) assert.throws(() => expression(source));
});

test('counted repetition and remainder match JavaScript arithmetic', () => {
  assert.equal(expression('Math.floor(-13/5)'), -3);
  assert.equal(expression('-13%5'), -3);
  assert.equal(expression('13%-5'), 3);
  assert.deepEqual(expression('Array.from({length:n%5})', {n:12}), [null, null]);
  assert.equal(expand('{#each Array.from({length:0}) as _,i}{i}{/each}'), '');
});

test('keeps code fences, unsupported cards and source line counts intact', () => {
  const card = '<card gap={2}>\n<caption>Hello</caption>\n</card>\n';
  const converted = renderAtlasCards(card, v => v, v => v);
  assert.equal(converted.split('\n').length, card.split('\n').length);
  assert.match(converted, /data-md-line-start="0" data-md-line-end="3"/);
  for (const fence of ['```', '~~~~']) {
    const source = `${fence}html\n${card}${fence}\n`;
    assert.equal(renderAtlasCards(source, v => v, v => v), source);
  }
  const unsupported = '<card>\n<text>{alert(1)}</text>\n</card>\n';
  assert.equal(renderAtlasCards(unsupported, v => v, v => v), unsupported);
});

test('keeps the ordinary HTML sanitizer restrictive and BASE64 images intact', async () => {
  const result = await render('<div class="atlas-card" style="position:fixed;background:red" onclick="alert(1)">User HTML</div>\n\n![Saved widget](data:image/png;base64,iVBORw0KGgo=)');
  assert.doesNotMatch(result.body, /style=|onclick=/);
  assert.match(result.body, /src="data:image\/png;base64,iVBORw0KGgo="/);
});

test('standalone SVG also gets dimension and camelCase fixes without loops', () => {
  const result = renderers.renderEmbeddedSvg('<svg viewBox = "0 0 340 205" width = "100%"><path strokeWidth="2" strokeLinecap="round"/></svg>');
  const svg = Buffer.from(result.dataUri.split(',')[1], 'base64').toString();
  assert.match(svg, /width="340"/);
  assert.match(svg, /height="205"/);
  assert.match(svg, /stroke-width="2" stroke-linecap="round"/);
  assert.equal(result.error, '');
});

test('webview ships the shared ATLAS stylesheet', () => {
  const shared = fs.readFileSync(path.join(root, 'assets/css/preview/atlas.css'), 'utf8');
  assert.equal(fs.readFileSync(path.join(root, 'mdext/media/atlas.css'), 'utf8'), shared.replaceAll('mdexplore-', 'mdext-'));
  const { getWebviewHtml } = require('../src/webview');
  const html = getWebviewHtml({ cspSource: 'test:', asWebviewUri: value => value.path }, {
    extensionUri: { path: '/extension', with: ({path}) => ({path}) },
  });
  assert.match(html, /href="\/extension\/media\/atlas.css"/);
});
