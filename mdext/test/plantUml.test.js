'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const path = require('node:path');
const { PlantUml, preparePlantUml } = require('../src/plantUml');
const { DiagramRenderers } = require('../src/diagramRenderers');

const root = path.resolve(__dirname, '..');
const worker = path.join(root, 'src', 'plantUmlWorker.js');
const files = path.join(root, '..', 'mdexplore-rust', 'assets', 'renderers');

test('PlantUML is drawn without Java, with names and widths of its own', async () => {
  const plantUml = new PlantUml(worker, files);
  try {
    const [first, second] = await Promise.all(['Alice -> Bob : Tea & <cake>', 'class Reader\nReader --> Explorer']
      .map((code) => plantUml.draw(preparePlantUml(code))));
    assert.equal(first.error + second.error, '');
    assert.match(first.svg, /^<svg\b.*<\/svg>$/s);
    // Letters of Noto Sans at 14 pixels: 0.639 + 2 * 0.258 + 0.48 + 0.564 em
    assert.match(first.svg, /textLength="30.79" lengthAdjust="spacingAndGlyphs">Alice<\/text>/);
    assert.match(first.svg, /Tea &amp; &lt;cake&gt;/);
    const names = [...(first.svg + second.svg).matchAll(/\sid="([^"]*)"/g)].map(([, name]) => name);
    assert.ok(names.length > 2 && names.every((name) => name.startsWith('mdext-diagram-0-')));
    assert.match(second.svg, /Explorer/);
  } finally {
    plantUml.stop();
  }
});

test('PlantUML knows the C4 macros, tells mistakes, and reads no other files', async () => {
  const plantUml = new PlantUml(worker, files);
  try {
    const c4 = preparePlantUml('!include https://raw.githubusercontent.com/plantuml-stdlib/C4-PlantUML/master/C4_Context.puml\nPerson(r, "Reader")');
    assert.match(c4, /^!include <C4\/C4_Context>$/m);
    assert.match((await plantUml.draw(c4)).svg, /Reader/);
    const mistake = await plantUml.draw(preparePlantUml('class A\nwhat is this'));
    assert.equal(mistake.svg, '');
    assert.match(mistake.error, /line 3/);
    const secret = await plantUml.draw(preparePlantUml(`!include ${path.join(root, 'package.json')}\nA -> B`));
    assert.equal(secret.svg, '');
  } finally {
    plantUml.stop();
  }
});

test('a diagram that takes too long does not stop the next one', async () => {
  const plantUml = new PlantUml(worker, files, 1);
  try {
    assert.match((await plantUml.draw(preparePlantUml('A -> B'))).error, /did not finish/);
    plantUml.patience = 60000;
    assert.match((await plantUml.draw(preparePlantUml('A -> B'))).svg, /^<svg/);
  } finally {
    plantUml.stop();
  }
});

test('PlantUML can be switched off, and draws equal diagrams once', async () => {
  const settings = {};
  const places = { [path.join('dist', 'plantUmlWorker.js')]: worker, [path.join('vendor', 'renderers')]: files };
  const renderers = new DiagramRenderers({ asAbsolutePath: (name) => places[name] || path.join(root, name) }, () => ({ get: (name, value) => settings[name] ?? value }));
  try {
    const [first, second] = await Promise.all([renderers.renderPlantUml('A -> B'), renderers.renderPlantUml('A -> B')]);
    assert.ok(first.svg && first.svg === second.svg);
    settings['plantUml.enabled'] = false;
    assert.match((await renderers.renderPlantUml('A -> B')).error, /disabled/);
  } finally {
    renderers.dispose();
  }
});
