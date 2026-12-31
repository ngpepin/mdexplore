'use strict';

const assert = require('node:assert/strict');
const fsp = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');

const {
  HIGHLIGHTING_FILE_NAME,
  PREVIEW_HIGHLIGHT_KIND_IMPORTANT,
  PREVIEW_HIGHLIGHT_KIND_NORMAL,
  PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
  loadHighlightEntries,
  saveHighlightEntries,
  replaceHighlightRange,
} = require('../src/highlightStore');

async function withTempMarkdownDocument(run) {
  const tempRoot = await fsp.mkdtemp(path.join(os.tmpdir(), 'mdext-highlights-'));
  try {
    const documentPath = path.join(tempRoot, 'doc.md');
    await fsp.writeFile(documentPath, '# Demo\n', 'utf8');
    await run({ tempRoot, documentPath, sidecarPath: path.join(tempRoot, HIGHLIGHTING_FILE_NAME) });
  } finally {
    await fsp.rm(tempRoot, { recursive: true, force: true });
  }
}

test('saveHighlightEntries writes mdexplore-compatible sidecar payloads', async () => {
  await withTempMarkdownDocument(async ({ documentPath, sidecarPath }) => {
    await saveHighlightEntries(documentPath, [
      {
        id: 'highlight-1',
        start: 4,
        end: 12,
        kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
        anchor_text: 'alpha beta',
      },
    ]);

    const payload = JSON.parse(await fsp.readFile(sidecarPath, 'utf8'));
    assert.deepEqual(payload, {
      files: {
        'doc.md': [
          {
            id: 'highlight-1',
            start: 4,
            end: 12,
            kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
            offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
            anchor_text: 'alpha beta',
          },
        ],
      },
    });
  });
});

test('loadHighlightEntries tags legacy entries without offset_space', async () => {
  await withTempMarkdownDocument(async ({ documentPath, sidecarPath }) => {
    await fsp.writeFile(
      sidecarPath,
      `${JSON.stringify({
        files: {
          'doc.md': [{ id: 'legacy-1', start: 3, end: 9, kind: PREVIEW_HIGHLIGHT_KIND_NORMAL }],
        },
      }, null, 2)}\n`,
      'utf8',
    );

    assert.deepEqual(await loadHighlightEntries(documentPath), [
      {
        id: 'legacy-1',
        start: 3,
        end: 9,
        kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
        legacy_offset_untyped: 1,
      },
    ]);
  });
});

test('replaceHighlightRange splits overlap and preserves non-overlapping segments', () => {
  const updated = replaceHighlightRange(
    [
      {
        id: 'existing',
        start: 10,
        end: 20,
        kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
        anchor_text: 'alpha',
      },
    ],
    14,
    18,
    PREVIEW_HIGHLIGHT_KIND_IMPORTANT,
    'beta',
  );

  assert.deepEqual(
    updated.map((entry) => ({
      start: entry.start,
      end: entry.end,
      kind: entry.kind,
      offset_space: entry.offset_space,
    })),
    [
      {
        start: 10,
        end: 14,
        kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
      },
      {
        start: 14,
        end: 18,
        kind: PREVIEW_HIGHLIGHT_KIND_IMPORTANT,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
      },
      {
        start: 18,
        end: 20,
        kind: PREVIEW_HIGHLIGHT_KIND_NORMAL,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
      },
    ],
  );
});