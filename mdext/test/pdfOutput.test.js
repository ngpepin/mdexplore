'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {writeVersionedPdf} = require('../src/pdfOutput');
test('preserves existing PDFs and assigns distinct versions to concurrent exports', async t => {
  const directory = await fs.mkdtemp(path.join(require('node:os').tmpdir(), 'pdf-versions-'));
  t.after(() => fs.rm(directory,{recursive:true,force:true}));
  const target = path.join(directory,'doc.pdf');
  await fs.writeFile(target,'original');
  const outputs = await Promise.all(['one','two','three'].map(bytes => writeVersionedPdf(target,bytes)));
  assert.equal(new Set(outputs).size,3);
  assert.equal(await fs.readFile(target,'utf8'),'original');
  assert.deepEqual(outputs.map(p=>path.basename(p)).sort(), ['doc (1).pdf','doc (2).pdf','doc (3).pdf']);
  for (const [i,p] of outputs.entries()) assert.equal(await fs.readFile(p,'utf8'),['one','two','three'][i]);
});
