'use strict';
// Use the actual renderer, CSP, scripts and styles; replace only VS Code IPC.
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { getWebviewHtml } = require('../../src/webview');
const { renderMarkdown } = require('../../src/renderer');
const { DiagramRenderers } = require('../../src/diagramRenderers');

(async () => {
  const [output, source] = process.argv.slice(2);
  const root = path.resolve(__dirname, '../..');
  const context = { extensionUri: { path: root, with: ({path}) => ({path}) }, asAbsolutePath: p => path.join(root, p) };
  let html = getWebviewHtml({ cspSource: 'file:', asWebviewUri: uri => pathToFileURL(uri.path).href }, context);
  const nonce = /nonce="([^"]+)"/.exec(html)[1];
  html = html.replace('<head>', `<head><script nonce="${nonce}">
    window.acquireVsCodeApi = () => ({
      postMessage: message => { if (message.type === 'createPdf') window.pdfSnapshot = message.html; return Promise.resolve(); },
      getState: () => ({}), setState: () => {},
    });
  </script><style>:root{--vscode-editor-background:#1e1e1e;--vscode-editor-foreground:#ddd;--vscode-font-family:Arial;--vscode-font-size:14px}</style>`);
  const result = await renderMarkdown({
    markdown: fs.readFileSync(source, 'utf8'), documentPath: source,
    resolveAsset: (_, value) => value, diagramRenderers: new DiagramRenderers(context, () => ({ get: (_, value) => value })),
  });
  fs.writeFileSync(output, html);
  fs.writeFileSync(output + '.json', JSON.stringify({ ...result, type: 'render', documentKey: source, title: path.basename(source), path: source }));
})().catch(error => { console.error(error); process.exit(1); });
