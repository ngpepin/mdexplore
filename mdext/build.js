'use strict';
// Copies the files shared with the other programs of this repository, and
// bundles the extension.
const fs = require('node:fs');
const path = require('node:path');
const { buildSync } = require('esbuild');

const root = path.resolve(__dirname, '..');
const here = (...names) => path.join(__dirname, ...names);

for (const [from, to] of [
  ['assets/js/preview/form_fields.js', 'media/formFields.js'],
  ['assets/js/preview/dil_widgets.js', 'media/dilWidgets.js'],
  ['assets/css/preview/dil_widgets.css', 'media/dilWidgets.css'],
  ['MARKDOWN-FORMS.md', 'MARKDOWN-FORMS.md'],
]) {
  fs.copyFileSync(path.join(root, from), here(to));
}
const atlas = fs.readFileSync(path.join(root, 'assets/css/preview/atlas.css'), 'utf8');
fs.writeFileSync(here('media/atlas.css'), atlas.replaceAll('mdexplore-', 'mdext-'));

// Mermaid and PlantUML with their themes and licenses, as in the Rust programs.
fs.rmSync(here('vendor/renderers'), { recursive: true, force: true });
fs.cpSync(path.join(root, 'mdexplore-rust/assets/renderers'), here('vendor/renderers'), { recursive: true });

buildSync({
  entryPoints: [here('src/extension.js'), here('src/plantUmlWorker.js')],
  outdir: here('dist'),
  bundle: true,
  platform: 'node',
  format: 'cjs',
  target: 'node18',
  external: ['vscode'],
  logLevel: 'info',
});
