'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const Module = require('node:module');

function createUri(fsPath) {
  return {
    fsPath,
    path: fsPath,
    scheme: 'file',
    toString() {
      return fsPath;
    },
  };
}

function loadPreviewCoordinatorWithMockVscode() {
  const modulePath = path.join(__dirname, '..', 'src', 'previewCoordinator.js');
  const originalLoad = Module._load;

  class Position {
    constructor(line, character) {
      this.line = line;
      this.character = character;
    }
  }

  class Range {
    constructor(start, end) {
      this.start = start;
      this.end = end;
    }
  }

  class Selection extends Range {}

  const configurationValues = new Map();
  const mockVscode = {
    Position,
    Range,
    Selection,
    ViewColumn: { Active: -1, Beside: -2 },
    TextEditorRevealType: { AtTop: 'AtTop', InCenterIfOutsideViewport: 'InCenterIfOutsideViewport' },
    Uri: {
      file(fsPath) {
        return createUri(fsPath);
      },
      parse(value) {
        return { value, toString() { return value; } };
      },
    },
    commands: {
      calls: [],
      failures: new Map(),
      async executeCommand(...args) {
        this.calls.push(args);
        const key = JSON.stringify(args.slice(0, 3).map((value) => value?.toString?.() ?? value));
        if (this.failures.has(key)) {
          throw this.failures.get(key);
        }
        return undefined;
      },
    },
    env: {
      clipboard: {
        writes: [],
        async writeText(value) {
          this.writes.push(String(value));
        },
      },
      async openExternal() {
        return undefined;
      },
    },
    window: {
      activeTextEditor: null,
      visibleTextEditors: [],
      tabGroups: {
        all: [],
        closeCalls: [],
        activeTabGroup: {
          viewColumn: 1,
          activeTab: null,
        },
        async close(tab) {
          this.closeCalls.push(tab);
          return true;
        },
      },
      showInformationMessage() {},
      async showTextDocument(document) {
        return {
          document,
          visibleRanges: [{ start: { line: 0 } }],
          revealRange() {},
        };
      },
    },
    workspace: {
      workspaceFolders: [],
      fs: {
        writes: [],
        async writeFile(uri, bytes) {
          this.writes.push({ uri, bytes });
        },
      },
      configurationValues,
      getConfiguration(section = '') {
        return {
          get(name, defaultValue) {
            const key = `${section}.${name}`;
            return configurationValues.has(key) ? configurationValues.get(key) : defaultValue;
          },
        };
      },
      async openTextDocument(uri) {
        return {
          uri,
          languageId: 'markdown',
          version: 1,
          lineCount: 200,
          getText() {
            return '# Demo\n';
          },
        };
      },
    },
  };

  delete require.cache[modulePath];
  Module._load = function patchedLoad(request, parent, isMain) {
    if (request === 'vscode') {
      return mockVscode;
    }
    return originalLoad.call(this, request, parent, isMain);
  };

  try {
    const { PreviewCoordinator } = require(modulePath);
    return { PreviewCoordinator, mockVscode };
  } finally {
    Module._load = originalLoad;
    delete require.cache[modulePath];
  }
}

test('workspace zoom persistence stores, restores, broadcasts, and garbage-collects per-document font sizes', async () => {
  const { PreviewCoordinator } = loadPreviewCoordinatorWithMockVscode();
  const values = new Map();
  const context = {
    extensionUri: createUri('/extension'),
    workspaceState: {
      get(key, fallback) {
        return values.has(key) ? values.get(key) : fallback;
      },
      async update(key, value) {
        values.set(key, value);
      },
    },
  };
  const coordinator = new PreviewCoordinator(context, {});
  const uri = createUri('/workspace/doc.md');
  const posted = [];
  coordinator.customSurfaces.add({
    uri,
    disposed: false,
    webview: { postMessage(message) { posted.push(message); } },
  });

  await coordinator.savePreviewFontSize(uri, 17);

  assert.equal(coordinator.previewFontSizeForUri(uri), 17);
  assert.deepEqual(posted, [{ type: 'previewFontSize', size: 17 }]);
  const state = values.get('mdExt.previewFontSizes.v1');
  assert.equal(state[uri.toString()].size, 17);
  assert.ok(Number.isFinite(state[uri.toString()].touchedAt));

  values.set('mdExt.previewFontSizes.v1', {
    ...state,
    '/workspace/stale.md': { size: 22, touchedAt: 1 },
  });
  values.set('mdExt.previewFontSizes.lastGc.v1', 0);
  await coordinator.maybeCollectPreviewFontState(Date.now());
  assert.equal(values.get('mdExt.previewFontSizes.v1')['/workspace/stale.md'], undefined);
});

test('a document is sent only to a page that has loaded, and again to one that was loaded anew', async (t) => {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), 'mdext-ready-'));
  t.after(() => fs.rmSync(folder, { recursive: true }));
  fs.writeFileSync(path.join(folder, 'doc.md'), '# Demo\n');
  const { PreviewCoordinator } = loadPreviewCoordinatorWithMockVscode();
  const context = { extensionUri: createUri('/extension'), workspaceState: { get: (_, fallback) => fallback } };
  const coordinator = new PreviewCoordinator(context, { mermaidChoice: () => ({ renderer: 'javascript' }) });
  const posted = [];
  let receive;
  const surface = {
    uri: createUri(path.join(folder, 'doc.md')),
    disposed: false,
    webview: {
      postMessage(message) { posted.push(message.type); },
      onDidReceiveMessage(listener) { receive = listener; },
    },
  };
  const settle = () => new Promise((resolve) => setTimeout(resolve, 100));
  const sent = () => posted.filter((type) => type === 'render').length;

  coordinator.attachMessages(surface);
  const drawn = coordinator.renderSurface(surface);
  await settle();
  assert.equal(sent(), 0);

  await receive({ type: 'ready' });
  await drawn;
  assert.ok(!posted.includes('renderError'));
  assert.equal(sent(), 1);

  await receive({ type: 'ready' });
  assert.equal(sent(), 2);
});

test('previewCurrent opens mdExt beside the Markdown source editor', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  mockVscode.window.activeTextEditor = {
    document: { languageId: 'markdown', uri },
    viewColumn: 1,
    visibleRanges: [{ start: { line: 0 } }],
  };

  await coordinator.previewCurrent();

  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'mdExt.markdownEditor', mockVscode.ViewColumn.Beside],
  ]);
});

test('previewCurrent reopens VS Code Markdown surfaces with the built-in Text Editor first', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/markdown-editor.md');
  mockVscode.window.activeTextEditor = null;
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 3,
    activeTab: { input: { uri, viewType: 'vscode.markdown.editor' } },
  };

  await coordinator.previewCurrent(uri);

  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'default', 3],
    ['vscode.openWith', uri, 'mdExt.markdownEditor', mockVscode.ViewColumn.Beside],
  ]);
});

test('previewCurrent resolves Markdown from alternate active-tab input URI shapes', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/diff-markdown.md');
  mockVscode.window.activeTextEditor = null;
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 4,
    activeTab: { input: { modified: uri } },
  };

  await coordinator.previewCurrent();

  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'default', 4],
    ['vscode.openWith', uri, 'mdExt.markdownEditor', mockVscode.ViewColumn.Beside],
  ]);
});

test('previewCurrent reopens an active Markdown custom editor with the built-in text editor first', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/custom.md');
  mockVscode.window.activeTextEditor = null;
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 2,
    activeTab: { input: { uri, viewType: 'third-party.markdownEditor' } },
  };

  await coordinator.previewCurrent();

  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'default', 2],
    ['vscode.openWith', uri, 'mdExt.markdownEditor', mockVscode.ViewColumn.Beside],
  ]);
});

test('Edit always opens the built-in Text Editor from an mdExt preview', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  mockVscode.workspace.configurationValues.set('workbench.editorAssociations', {
    '*.md': 'vscode.markdown.editor',
  });
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 3,
    activeTab: { input: { uri, viewType: 'mdExt.markdownEditor' } },
  };
  let listener = null;
  const surface = {
    uri,
    disposed: false,
    webview: {
      onDidReceiveMessage(nextListener) {
        listener = nextListener;
      },
      postMessage() {},
    },
  };
  coordinator.attachMessages(surface);

  await listener({ type: 'edit' });

  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'default', 3],
  ]);
});

test('previewCurrent toggles a text-origin split back to the plain Text Editor', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  const sourceEditor = {
    document: { languageId: 'markdown', uri },
    viewColumn: 1,
    visibleRanges: [{ start: { line: 0 } }],
  };
  const textTab = { input: { uri } };
  const previewTab = { input: { uri, viewType: 'mdExt.markdownEditor' } };
  mockVscode.window.activeTextEditor = sourceEditor;
  mockVscode.window.tabGroups.all = [{ tabs: [textTab] }, { tabs: [previewTab] }];
  coordinator.splitOriginByUri.set(uri.toString(), 'text');

  await coordinator.previewCurrent();

  assert.deepEqual(mockVscode.window.tabGroups.closeCalls, [previewTab]);
  assert.deepEqual(mockVscode.commands.calls, []);
});

test('previewCurrent turns a single mdExt editor into text-left plus mdExt-right', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  const previewTab = { input: { uri, viewType: 'mdExt.markdownEditor' } };
  mockVscode.window.activeTextEditor = null;
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 2,
    activeTab: previewTab,
  };
  mockVscode.window.tabGroups.all = [{ tabs: [previewTab] }];

  await coordinator.previewCurrent();

  assert.equal(coordinator.splitOriginByUri.get(uri.toString()), 'mdext');
  assert.deepEqual(mockVscode.window.tabGroups.closeCalls, []);
  assert.deepEqual(mockVscode.commands.calls, [
    ['vscode.openWith', uri, 'default', 2],
    ['vscode.openWith', uri, 'mdExt.markdownEditor', mockVscode.ViewColumn.Beside],
  ]);
});

test('previewCurrent toggles an mdExt-origin split back to the original rendered mdExt editor', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  const originalPreviewTab = { input: { uri, viewType: 'mdExt.markdownEditor' } };
  const textTab = { input: { uri } };
  const splitPreviewTab = { input: { uri, viewType: 'mdExt.markdownEditor' } };
  mockVscode.window.activeTextEditor = null;
  mockVscode.window.tabGroups.activeTabGroup = {
    viewColumn: 2,
    activeTab: splitPreviewTab,
  };
  mockVscode.window.tabGroups.all = [
    { tabs: [originalPreviewTab, textTab] },
    { tabs: [splitPreviewTab] },
  ];
  coordinator.splitOriginByUri.set(uri.toString(), 'mdext');

  await coordinator.previewCurrent();

  assert.deepEqual(mockVscode.window.tabGroups.closeCalls, [splitPreviewTab, textTab]);
  assert.deepEqual(mockVscode.commands.calls, []);
  assert.equal(coordinator.splitOriginByUri.has(uri.toString()), false);
});

test('visible-range changes publish syncScroll to matching preview surfaces', () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  const postedMessages = [];
  coordinator.customSurfaces.add({
    uri,
    disposed: false,
    webview: {
      postMessage(message) {
        postedMessages.push(message);
      },
    },
  });

  const editor = {
    document: { languageId: 'markdown', uri },
    visibleRanges: [{ start: { line: 27 } }],
  };
  mockVscode.window.activeTextEditor = editor;
  mockVscode.window.visibleTextEditors = [editor];

  coordinator.onTextEditorVisibleRangesChanged({ textEditor: editor });

  assert.deepEqual(postedMessages, [{ type: 'syncScroll', line: 27 }]);
});

test('previewScroll messages reveal the source editor and sync peer previews', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');

  let originListener = null;
  const peerMessages = [];
  const originSurface = {
    uri,
    disposed: false,
    webview: {
      onDidReceiveMessage(listener) {
        originListener = listener;
      },
      postMessage() {},
    },
  };
  const peerSurface = {
    uri,
    disposed: false,
    webview: {
      postMessage(message) {
        peerMessages.push(message);
      },
    },
  };
  coordinator.customSurfaces.add(originSurface);
  coordinator.customSurfaces.add(peerSurface);
  coordinator.attachMessages(originSurface);

  const revealCalls = [];
  const editor = {
    document: { languageId: 'markdown', uri, lineCount: 120 },
    visibleRanges: [{ start: { line: 2 } }],
    revealRange(range, revealType) {
      revealCalls.push({ range, revealType });
    },
  };
  mockVscode.window.activeTextEditor = editor;
  mockVscode.window.visibleTextEditors = [editor];

  await originListener({ type: 'previewScroll', line: 12 });

  assert.deepEqual(peerMessages, [{ type: 'syncScroll', line: 12 }]);
  assert.equal(revealCalls.length, 1);
  assert.equal(revealCalls[0].range.start.line, 12);
  assert.equal(revealCalls[0].revealType, mockVscode.TextEditorRevealType.AtTop);

  editor.visibleRanges = [{ start: { line: 12 } }];
  coordinator.onTextEditorVisibleRangesChanged({ textEditor: editor });
  assert.deepEqual(peerMessages, [{ type: 'syncScroll', line: 12 }]);

  editor.visibleRanges = [{ start: { line: 13 } }];
  coordinator.onTextEditorVisibleRangesChanged({ textEditor: editor });
  assert.deepEqual(peerMessages, [{ type: 'syncScroll', line: 12 }]);

  editor.visibleRanges = [{ start: { line: 20 } }];
  coordinator.onTextEditorVisibleRangesChanged({ textEditor: editor });
  assert.deepEqual(peerMessages, [{ type: 'syncScroll', line: 12 }]);

  coordinator.scrollLeaderByUri.clear();
  coordinator.sourceScrollSuppressions.delete(editor);
  coordinator.onTextEditorVisibleRangesChanged({ textEditor: editor });
  assert.deepEqual(peerMessages, [
    { type: 'syncScroll', line: 12 },
    { type: 'syncScroll', line: 20 },
  ]);

  await originListener({ type: 'previewScroll', line: 18 });
  assert.deepEqual(peerMessages, [
    { type: 'syncScroll', line: 12 },
    { type: 'syncScroll', line: 20 },
  ]);
  assert.equal(revealCalls.length, 1);
});

test('preview copy messages write rendered text and mapped source markdown through the VS Code clipboard', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  const source = '# Heading\n\nAlpha **beta** gamma\n\nFinal line\n';
  mockVscode.workspace.openTextDocument = async () => ({
    uri,
    languageId: 'markdown',
    version: 1,
    lineCount: 5,
    getText() {
      return source;
    },
  });
  let listener = null;
  const postedMessages = [];
  const surface = {
    uri,
    disposed: false,
    webview: {
      onDidReceiveMessage(nextListener) {
        listener = nextListener;
      },
      postMessage(message) {
        postedMessages.push(message);
      },
    },
  };
  coordinator.attachMessages(surface);

  await listener({ type: 'copyRenderedText', text: 'Alpha beta gamma' });
  await listener({
    type: 'copySourceMarkdown',
    selectedText: 'Alpha beta gamma',
    startLine: 2,
    endLine: 3,
  });

  assert.deepEqual(mockVscode.env.clipboard.writes, [
    'Alpha beta gamma',
    'Alpha **beta** gamma\n',
  ]);
  assert.deepEqual(postedMessages, [
    { type: 'status', message: 'Copied rendered text', persistent: false },
    { type: 'status', message: 'Copied source markdown lines 3-3', persistent: false },
  ]);
});

test('source markdown copy falls back to selected source text when line metadata is unavailable', async () => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const uri = createUri('/workspace/doc.md');
  mockVscode.workspace.openTextDocument = async () => ({
    uri,
    languageId: 'markdown',
    version: 1,
    lineCount: 3,
    getText() {
      return 'First\nneedle text\nLast\n';
    },
  });
  let listener = null;
  const postedMessages = [];
  const surface = {
    uri,
    disposed: false,
    webview: {
      onDidReceiveMessage(nextListener) {
        listener = nextListener;
      },
      postMessage(message) {
        postedMessages.push(message);
      },
    },
  };
  coordinator.attachMessages(surface);

  await listener({ type: 'copySourceMarkdown', selectedText: '  needle text  ' });

  assert.deepEqual(mockVscode.env.clipboard.writes, ['needle text\n']);
  assert.deepEqual(postedMessages, [
    { type: 'status', message: 'Copied source markdown lines 2-2 (fallback)', persistent: false },
  ]);
});

test('native PDF request renders HTML through PdfExporter and writes the resulting bytes', async (t) => {
  const { PreviewCoordinator, mockVscode } = loadPreviewCoordinatorWithMockVscode();
  const coordinator = new PreviewCoordinator({ extensionUri: createUri('/extension') }, {});
  const fs = require('node:fs/promises');
  const directory = await fs.mkdtemp(path.join(require('node:os').tmpdir(), 'mdext-pdf-test-'));
  t.after(() => fs.rm(directory, {recursive:true, force:true}));
  const uri = createUri(path.join(directory, 'doc.md'));
  let listener = null;
  const postedMessages = [];
  const exportCalls = [];
  coordinator.pdfExporter.exportHtml = async (request) => {
    exportCalls.push(request);
    return Buffer.from('%PDF-1.7');
  };
  const surface = {
    uri,
    disposed: false,
    webview: {
      onDidReceiveMessage(nextListener) {
        listener = nextListener;
      },
      postMessage(message) {
        postedMessages.push(message);
      },
    },
  };

  coordinator.attachMessages(surface);
  await listener({ type: 'createPdf', html: '<!doctype html><html><body>Vector text</body></html>' });

  assert.deepEqual(exportCalls, [{
    html: '<!doctype html><html><body>Vector text</body></html>',
    sourcePath: uri.fsPath,
  }]);
  assert.equal(await fs.readFile(path.join(directory, 'doc.pdf'), 'utf8'), '%PDF-1.7');
  assert.deepEqual(postedMessages, [{ type: 'status', message: 'PDF saved: doc.pdf' }]);
});