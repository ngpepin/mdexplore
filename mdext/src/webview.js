'use strict';

const path = require('node:path');
const { nonce } = require('./utils');

function resourceUri(webview, context, ...parts) {
  return webview.asWebviewUri(context.extensionUri.with({
    path: path.posix.join(context.extensionUri.path, ...parts),
  }));
}

function getWebviewHtml(webview, context) {
  const scriptNonce = nonce();
  const formScript = resourceUri(webview, context, 'media', 'formFields.js');
  const dilWidgetScript = resourceUri(webview, context, 'media', 'dilWidgets.js');
  const previewScript = resourceUri(webview, context, 'media', 'preview.js');
  const searchCompatScript = resourceUri(webview, context, 'media', 'searchCompat.js');
  const highlightCompatScript = resourceUri(webview, context, 'media', 'highlightCompat.js');
  const previewStyle = resourceUri(webview, context, 'media', 'preview.css');
  const atlasStyle = resourceUri(webview, context, 'media', 'atlas.css');
  const dilWidgetStyle = resourceUri(webview, context, 'media', 'dilWidgets.css');
  const highlightStyle = resourceUri(webview, context, 'media', 'vendor', 'highlight.css');
  const mermaidScript = resourceUri(webview, context, 'vendor', 'renderers', 'mermaid', 'mermaid.min.js');
  // Only for its table `themes`: the colors of the diagrams in the Rust programs.
  const mermaidThemes = resourceUri(webview, context, 'vendor', 'renderers', 'mermaid', 'host.js');
  const mathJaxScript = resourceUri(webview, context, 'media', 'vendor', 'tex-svg.js');
  const csp = [
    "default-src 'none'",
    `img-src ${webview.cspSource} https: data: blob:`,
    `font-src ${webview.cspSource} data: blob:`,
    `connect-src ${webview.cspSource} https: data: blob:`,
    `style-src ${webview.cspSource} 'unsafe-inline'`,
    `script-src 'nonce-${scriptNonce}' ${webview.cspSource}`,
  ].join('; ');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta http-equiv="Content-Security-Policy" content="${csp}">
  <link rel="stylesheet" href="${previewStyle}">
  <link rel="stylesheet" href="${dilWidgetStyle}">
  <link rel="stylesheet" href="${atlasStyle}">
  <link rel="stylesheet" href="${highlightStyle}">
  <script nonce="${scriptNonce}">
    window.MathJax = {
      startup: { typeset: false },
      tex: {
        // The Markdown renderer finds the formulas and emits explicit
        // delimiters. Do not let MathJax rescan prices and scripts, where
        // $$ is the number of a process, for dollar signs.
        inlineMath: [['\\\\(', '\\\\)']],
        displayMath: [['\\\\[', '\\\\]']]
      },
      svg: { fontCache: 'global', scale: 1.05 },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script nonce="${scriptNonce}" src="${mathJaxScript}"></script>
  <title>mdExt</title>
</head>
<body>
  <header class="preview-header">
    <div class="preview-header-row">
      <div class="document-identity">
        <strong id="document-title">mdExt</strong>
        <span id="document-path">Open a Markdown document to preview it.</span>
      </div>
      <div class="header-actions">
        <button id="search-toggle-button" class="search-toggle-button" title="Search this preview (Ctrl/Cmd+F)" aria-label="Search this preview" aria-expanded="false" aria-controls="preview-searchbar">
          <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
            <path d="M10.5 3a7.5 7.5 0 1 1 0 15 7.5 7.5 0 0 1 0-15Zm0 2a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11Zm6.56 10.64 3.15 3.15-1.42 1.42-3.15-3.15 1.42-1.42Z" />
          </svg>
          <span>Search</span>
        </button>
        <button id="edit-button" title="Edit this Markdown document with its configured default editor">Edit</button>
        <button id="pdf-button" title="Create a PDF from this preview">PDF</button>
        <button id="refresh-button" title="Refresh preview">Refresh</button>
      </div>
    </div>
    <div id="preview-searchbar" class="preview-searchbar" hidden>
      <input id="preview-search-input" class="preview-search-input" type="search" spellcheck="false" placeholder="Search this preview with mdexplore syntax">
      <span id="preview-search-result" class="preview-search-result"></span>
      <button id="highlight-button" title="Highlight selected text" disabled>Highlight</button>
      <button id="highlight-important-button" title="Highlight selected text as important" disabled>Important</button>
      <button id="preview-search-close-button" class="icon-button" title="Close search" aria-label="Close search">
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          <path d="M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12 5 6.4 6.4 5Z" />
        </svg>
      </button>
    </div>
  </header>
  <main id="preview-content" class="markdown-body">
    <section class="empty-state">
      <h2>mdExt Markdown Preview</h2>
      <p>Open a Markdown file, then select the mdExt Activity Bar icon or reopen the file with mdExt.</p>
    </section>
  </main>
  <div id="preview-context-menu" class="preview-context-menu" role="menu" hidden>
    <button id="context-add-field" role="menuitem">Add text field</button>
    <button id="context-add-check" role="menuitem">Add checkbox</button>
    <button id="context-add-field-column" role="menuitem">Add text field in new column</button>
    <button id="context-add-check-column" role="menuitem">Add checkbox in new column</button>
    <button id="context-copy-rendered-button" role="menuitem">Copy Rendered Text</button>
    <button id="context-copy-source-button" role="menuitem">Copy Source Markdown</button>
    <button id="context-highlight-button" role="menuitem">Highlight</button>
    <button id="context-highlight-important-button" role="menuitem">Important highlight</button>
  </div>
  <div id="render-status" role="status" aria-live="polite"></div>
  <script nonce="${scriptNonce}" src="${searchCompatScript}"></script>
  <script nonce="${scriptNonce}" src="${highlightCompatScript}"></script>
  <script nonce="${scriptNonce}" src="${formScript}"></script>
  <script nonce="${scriptNonce}" src="${dilWidgetScript}"></script>
  <script nonce="${scriptNonce}" src="${previewScript}"></script>
  <script nonce="${scriptNonce}" src="${mermaidScript}"></script>
  <script nonce="${scriptNonce}" src="${mermaidThemes}"></script>
</body>
</html>`;
}

module.exports = { getWebviewHtml };
