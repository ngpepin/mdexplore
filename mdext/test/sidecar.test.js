'use strict';

const assert = require('node:assert/strict');
const { execFileSync, spawn, spawnSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const store = require('../src/highlightStore');
const { prepareForms, finishForms } = require('../src/formFields');

function folder(t) {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'mdext-sidecar-')));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  return root;
}

const entry = (id, start, end, more = {}) => ({
  id, start, end, kind: 'normal', offset_space: 'preview_text_v2', ...more,
});

test('a symbolic link and its original share their highlights', async (t) => {
  const root = folder(t);
  const [originals, links] = ['originals', 'links'].map((name) => path.join(root, name));
  fs.mkdirSync(originals);
  fs.mkdirSync(links);
  fs.writeFileSync(path.join(originals, 'a.md'), 'text');
  fs.symlinkSync(path.join(originals, 'a.md'), path.join(links, 'other name.md'));
  fs.symlinkSync(originals, path.join(root, 'linked folder'));

  await store.saveHighlightEntries(path.join(links, 'other name.md'), [entry('h1', 0, 4, { anchor_text: 'text' })]);
  assert.deepEqual(fs.readdirSync(links), ['other name.md']);
  for (const name of ['originals/a.md', 'links/other name.md', 'linked folder/a.md']) {
    assert.equal((await store.loadHighlightEntries(path.join(root, name)))[0].id, 'h1', name);
  }
  assert.equal(store.canonicalPath(path.join(root, 'linked folder', 'new.md')), path.join(originals, 'new.md'));
});

test('entries of other documents and other programs are kept as they are', async (t) => {
  const root = folder(t);
  const sidecar = path.join(root, store.HIGHLIGHTING_FILE_NAME);
  const other = [{ id: 'x', start: 1, end: 900, kind: 'normal', anchor_start: 'long', color: 'later version' }];
  fs.writeFileSync(sidecar, JSON.stringify({ files: { 'ö.md': other, 'a.md': [entry('h1', 5, 700, { anchor_start: 'begin' })] } }));
  const file = path.join(root, 'a.md');
  await store.updateHighlightEntries(file, (current) => store.replaceHighlightRange(current, 800, 810, 'important', 'né'.repeat(3)));

  const text = fs.readFileSync(sidecar, 'utf8');
  const { files } = JSON.parse(text);
  assert.deepEqual(files['ö.md'], other);
  assert.equal(files['a.md'][0].anchor_start, 'begin');
  assert.equal(files['a.md'][1].anchor_text, 'nénéné');
  // As Python's json.dumps(…, indent=2, sort_keys=True) writes it.
  const python = 'import json,sys; sys.stdout.write(json.dumps(json.load(open(sys.argv[1])), indent=2, sort_keys=True) + "\\n")';
  if (spawnSync('python3', ['--version']).status === 0) {
    assert.equal(text, execFileSync('python3', ['-c', python, sidecar], { encoding: 'utf8' }));
  }
  await store.saveHighlightEntries(file, []);
  assert.deepEqual(Object.keys(JSON.parse(fs.readFileSync(sidecar, 'utf8')).files), ['ö.md']);
});

test('positions found by the preview do not bring back or drop highlights', async (t) => {
  const file = path.join(folder(t), 'a.md');
  await store.saveHighlightEntries(file, [entry('kept', 0, 4, { anchor_text: 'text' }), entry('added meanwhile', 10, 20)]);
  const found = [entry('kept', 5, 9, { anchor_text: 'text' }), entry('deleted meanwhile', 30, 40)];
  const moved = await store.updateHighlightEntries(file, (current) => store.moveHighlightEntries(current, found));
  assert.deepEqual(moved.map(({ id, start, anchor_text: text }) => [id, start, text]), [['kept', 5, 'text'], ['added meanwhile', 10, undefined]]);
});

test('long and joined highlights save the beginning of their text as such', () => {
  const words = 'word '.repeat(200);
  const [long] = store.replaceHighlightRange([], 0, 999, 'normal', words);
  assert.equal(long.anchor_text, undefined);
  assert.equal(long.anchor_start, words.slice(0, 480).trim());
  assert.equal(store.replaceHighlightRange([], 0, 9, 'normal', 'some text')[0].anchor_text, 'some text');
  // Saved by Python, which cuts without a sign: not changed.
  const [old] = store.normalizeHighlightEntries([entry('old', 0, 999, { anchor_text: words.slice(0, 480) })]);
  assert.deepEqual([old.anchor_start, old.anchor_text], [undefined, words.slice(0, 480).trim()]);
  const [joined] = store.normalizeHighlightEntries([entry('a', 0, 5, { anchor_text: 'first' }), entry('b', 5, 9, { anchor_text: 'next' })]);
  assert.deepEqual([joined.end, joined.anchor_text, joined.anchor_start], [9, undefined, 'first']);
});

test('saves wait for the lock of the other programs and lose nothing', async (t) => {
  const file = path.join(folder(t), 'a.md');
  const lock = `${path.join(path.dirname(file), store.HIGHLIGHTING_FILE_NAME)}.lock`;
  if (spawnSync('flock', ['--version']).error) {
    t.skip('no flock program');
    return;
  }
  const other = spawn('flock', ['-x', lock, 'sh', '-c', 'echo locked; sleep 0.4']);
  await new Promise((resolve) => { other.stdout.once('data', resolve); });
  const started = Date.now();
  await Promise.all(Array.from({ length: 5 }, (_, n) => store.updateHighlightEntries(file, (current) => [...current, entry(`h${n}`, n * 10, n * 10 + 5)])));
  assert.ok(Date.now() - started >= 300, 'waits for the other program');
  assert.equal((await store.loadHighlightEntries(file)).length, 5);
});

test('a form value with dollar patterns is shown and edited as it is', () => {
  const source = 'Pay <!-- mdform:field id="p" -->US\\$& or \\$\' $1<!-- /mdform --> now';
  const forms = prepareForms(source);
  const body = finishForms(forms.source, forms);
  assert.ok(body.includes('data-mdform-value="US$&amp; or $&#39; $1"'), body);
  assert.doesNotMatch(body, /MDFORM/);
});
