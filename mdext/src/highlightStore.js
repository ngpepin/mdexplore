'use strict';

const { spawn } = require('node:child_process');
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');

const HIGHLIGHTING_FILE_NAME = '.mdexplore-highlighting.json';
const MAX_ANCHOR_LENGTH = 480;
const LOCK_TIMEOUT_MS = 5000;
const PREVIEW_HIGHLIGHT_KIND_NORMAL = 'normal';
const PREVIEW_HIGHLIGHT_KIND_IMPORTANT = 'important';
const PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW = 'preview_text_v2';
const PREVIEW_HIGHLIGHT_OFFSET_SPACE_SOURCE = 'markdown_source_v1';
const PREVIEW_PERSISTENT_HIGHLIGHT_COLOR = 'rgba(102, 86, 178, 0.36)';
const PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_COLOR = 'rgba(225, 214, 255, 0.76)';
const PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_TEXT_COLOR = '#170534';
const PREVIEW_PERSISTENT_HIGHLIGHT_MARKER_COLOR = 'rgba(112, 90, 188, 0.92)';
const PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_MARKER_COLOR = 'rgba(154, 132, 220, 0.96)';

let nextHighlightIdToken = 0;

function normalizeHighlightKind(kind) {
  return String(kind || '').trim().toLowerCase() === PREVIEW_HIGHLIGHT_KIND_IMPORTANT
    ? PREVIEW_HIGHLIGHT_KIND_IMPORTANT
    : PREVIEW_HIGHLIGHT_KIND_NORMAL;
}

function normalizeAnchorText(value) {
  const text = String(value || '').replace(/\s+/g, ' ').trim();
  return text.length >= 3 ? text.slice(0, MAX_ANCHOR_LENGTH) : '';
}

// The text that finds a highlight again after an edit. A range longer than the
// text kept for it has `anchor_start` instead, as in the Rust programs: taking
// the beginning for the whole would shorten the highlight.
function anchorFields(text, isStart = false) {
  const anchor = normalizeAnchorText(text);
  if (!anchor) {
    return {};
  }
  const cut = String(text).replace(/\s+/g, ' ').trim().length > anchor.length;
  return isStart || cut ? { anchor_start: anchor } : { anchor_text: anchor };
}

function entryAnchorFields(entry) {
  // A text that Python or an older version cut without a sign stays as it is:
  // it may also be the source of the blocks around the highlight.
  const text = normalizeAnchorText(entry.anchor_text);
  return text ? { anchor_text: text } : anchorFields(entry.anchor_start, true);
}

function newHighlightId() {
  const token = nextHighlightIdToken;
  nextHighlightIdToken += 1;
  return `h${Date.now().toString(16)}-${token.toString(16)}`;
}

function pathDirectoryAndName(documentPath) {
  const rawPath = String(documentPath || '').trim();
  if (!rawPath) {
    return null;
  }
  const realPath = canonicalPath(rawPath);
  const fileName = path.basename(realPath);
  if (!fileName) {
    return null;
  }
  return { directory: path.dirname(realPath), fileName };
}

// A symbolic link and its original are one document, as in mdexplore, so what
// is saved with it belongs beside the original.
function canonicalPath(documentPath) {
  const absolute = path.resolve(String(documentPath || ''));
  try {
    return fs.realpathSync(absolute);
  } catch {
    try {
      return path.join(fs.realpathSync(path.dirname(absolute)), path.basename(absolute));
    } catch {
      return absolute;
    }
  }
}

function highlightingFilePath(documentPath) {
  const resolved = pathDirectoryAndName(documentPath);
  if (!resolved) {
    return null;
  }
  return path.join(resolved.directory, HIGHLIGHTING_FILE_NAME);
}

function normalizeHighlightEntries(rawEntries) {
  if (!Array.isArray(rawEntries)) {
    return [];
  }

  const sanitized = [];
  for (const item of rawEntries) {
    if (!item || typeof item !== 'object') {
      continue;
    }
    const rawId = typeof item.id === 'string' ? item.id.trim() : '';
    if (!rawId) {
      continue;
    }
    const start = Number.parseInt(item.start, 10);
    const end = Number.parseInt(item.end, 10);
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) {
      continue;
    }
    const entry = {
      id: rawId,
      start,
      end,
      kind: normalizeHighlightKind(item.kind),
      ...entryAnchorFields({ ...item, start, end }),
    };
    const offsetSpace = typeof item.offset_space === 'string'
      ? item.offset_space.trim().toLowerCase()
      : '';
    if (offsetSpace === PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW || offsetSpace === PREVIEW_HIGHLIGHT_OFFSET_SPACE_SOURCE) {
      entry.offset_space = offsetSpace;
    }
    sanitized.push(entry);
  }

  if (!sanitized.length) {
    return [];
  }

  sanitized.sort((left, right) => {
    if (left.start !== right.start) {
      return left.start - right.start;
    }
    if (left.end !== right.end) {
      return left.end - right.end;
    }
    return String(left.kind).localeCompare(String(right.kind));
  });

  const merged = [];
  for (const entry of sanitized) {
    const previous = merged[merged.length - 1];
    if (!previous) {
      merged.push(entry);
      continue;
    }
    if (previous.kind === entry.kind && entry.start <= previous.end) {
      if (entry.end > previous.end) {
        previous.end = entry.end;
        // What was the whole text is now the beginning of it.
        previous.anchor_start ??= previous.anchor_text;
        delete previous.anchor_text;
        if (!previous.anchor_start) {
          delete previous.anchor_start;
        }
      }
      continue;
    }
    merged.push(entry);
  }

  return merged;
}

function cloneEntries(entries) {
  return normalizeHighlightEntries(entries).map((entry) => ({ ...entry }));
}

async function readSidecarPayload(filePath) {
  if (!filePath) {
    return {};
  }
  try {
    const raw = await fsp.readFile(filePath, 'utf8');
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') {
      return {};
    }
    return parsed;
  } catch {
    return {};
  }
}

function payloadFilesMap(payload) {
  if (!payload || typeof payload !== 'object') {
    return {};
  }
  const files = payload.files && typeof payload.files === 'object' ? payload.files : payload;
  return files && typeof files === 'object' ? files : {};
}

function tagLegacyUntypedEntries(rawEntries, entries) {
  if (!Array.isArray(rawEntries) || !entries.length) {
    return cloneEntries(entries);
  }
  const implicitKeys = new Set();
  for (const rawEntry of rawEntries) {
    if (!rawEntry || typeof rawEntry !== 'object') {
      continue;
    }
    const rawId = typeof rawEntry.id === 'string' ? rawEntry.id.trim() : '';
    const start = Number.parseInt(rawEntry.start, 10);
    const end = Number.parseInt(rawEntry.end, 10);
    if (!rawId || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) {
      continue;
    }
    const offsetSpace = typeof rawEntry.offset_space === 'string' ? rawEntry.offset_space.trim() : '';
    if (offsetSpace) {
      continue;
    }
    implicitKeys.add(`${rawId}\u0000${start}\u0000${end}\u0000${normalizeHighlightKind(rawEntry.kind)}`);
  }

  return entries.map((entry) => {
    const tagged = { ...entry };
    const key = `${tagged.id}\u0000${tagged.start}\u0000${tagged.end}\u0000${tagged.kind}`;
    if (!Object.prototype.hasOwnProperty.call(tagged, 'offset_space') && implicitKeys.has(key)) {
      tagged.legacy_offset_untyped = 1;
    }
    return tagged;
  });
}

async function loadHighlightEntries(documentPath) {
  const resolved = pathDirectoryAndName(documentPath);
  if (!resolved) {
    return [];
  }
  const payload = await readSidecarPayload(path.join(resolved.directory, HIGHLIGHTING_FILE_NAME));
  const files = payloadFilesMap(payload);
  let rawEntries = [];
  for (const [rawName, value] of Object.entries(files)) {
    if (path.basename(String(rawName || '')) !== resolved.fileName) {
      continue;
    }
    rawEntries = Array.isArray(value) ? value : [];
    break;
  }
  return tagLegacyUntypedEntries(rawEntries, normalizeHighlightEntries(rawEntries));
}

async function atomicWriteText(filePath, text) {
  const directory = path.dirname(filePath);
  await fsp.mkdir(directory, { recursive: true });
  const temporaryPath = path.join(
    directory,
    `.${path.basename(filePath)}.tmp.${process.pid}.${Date.now()}`,
  );
  try {
    await fsp.writeFile(temporaryPath, text, 'utf8');
    await fsp.rename(temporaryPath, filePath);
  } finally {
    await fsp.unlink(temporaryPath).catch(() => undefined);
  }
}

/** Take the lock that mdexplore and docexplore use, and return its release.
 * Node.js has no flock(), so the `flock` program of util-linux holds it until
 * its input is closed, also if this process ends. Without that program, as
 * outside Linux, there is no other program to wait for.
 */
function acquireSidecarLock(filePath) {
  return new Promise((resolve, reject) => {
    const holder = spawn('flock', ['-x', `${filePath}.lock`, 'sh', '-c', 'echo locked; exec cat >/dev/null'], {
      stdio: ['pipe', 'pipe', 'ignore'],
    });
    const release = () => holder.stdin.end();
    const timer = setTimeout(() => {
      holder.kill();
      reject(new Error('Another program is saving highlights in this folder.'));
    }, LOCK_TIMEOUT_MS);
    holder.stdin.on('error', () => undefined);
    holder.once('error', (error) => {
      clearTimeout(timer);
      if (error.code === 'ENOENT') {
        resolve(() => undefined);
      } else {
        reject(error);
      }
    });
    holder.stdout.once('data', () => {
      clearTimeout(timer);
      resolve(release);
    });
    holder.once('exit', () => {
      clearTimeout(timer);
      reject(new Error(`Unable to acquire sidecar lock: ${filePath}.lock`));
    });
  });
}

// Saves of this process wait for each other even without the lock program.
let lastSave = Promise.resolve();

function withSidecarLock(filePath, work) {
  const save = lastSave.then(async () => {
    const release = await acquireSidecarLock(filePath);
    try {
      return await work();
    } finally {
      release();
    }
  });
  lastSave = save.catch(() => undefined);
  return save;
}

function comparePlain(left, right) {
  if (left === right) {
    return 0;
  }
  return left < right ? -1 : 1;
}

// The text Python writes: sorted names and ASCII only, so that the programs do
// not rewrite each other's files for nothing.
function sidecarText(files) {
  const sorted = (value) => {
    if (Array.isArray(value)) {
      return value.map(sorted);
    }
    if (!value || typeof value !== 'object') {
      return value;
    }
    return Object.fromEntries(Object.keys(value).sort(comparePlain).map((key) => [key, sorted(value[key])]));
  };
  const text = JSON.stringify(sorted({ files }), null, 2);
  return `${text.replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)}\n`;
}

/** Change the highlights of one document. `change` gets the entries that are
 * saved at that moment, so nothing another program added is lost; entries of
 * other documents stay as they are.
 */
async function updateHighlightEntries(documentPath, change) {
  const resolved = pathDirectoryAndName(documentPath);
  if (!resolved) {
    return [];
  }
  const filePath = path.join(resolved.directory, HIGHLIGHTING_FILE_NAME);
  return withSidecarLock(filePath, async () => {
    const files = payloadFilesMap(await readSidecarPayload(filePath));
    const nextFiles = {};
    let rawEntries = [];
    for (const [rawName, value] of Object.entries(files)) {
      if (path.basename(String(rawName || '')) === resolved.fileName) {
        rawEntries = Array.isArray(value) ? value : [];
      } else if (rawName) {
        nextFiles[rawName] = value;
      }
    }
    const saved = normalizeHighlightEntries(rawEntries);
    const next = cloneEntries(change(tagLegacyUntypedEntries(rawEntries, saved)));
    if (next.length ? JSON.stringify(next) === JSON.stringify(rawEntries) : !rawEntries.length) {
      return next;
    }
    if (next.length) {
      nextFiles[resolved.fileName] = next;
    }
    if (Object.keys(nextFiles).length) {
      await atomicWriteText(filePath, sidecarText(nextFiles));
    } else {
      await fsp.rm(filePath, { force: true });
    }
    return next;
  });
}

async function saveHighlightEntries(documentPath, entries) {
  return updateHighlightEntries(documentPath, () => entries);
}

/** Saved highlights at the places where the preview found them again. */
function moveHighlightEntries(entries, resolvedEntries) {
  const found = new Map(normalizeHighlightEntries(resolvedEntries).map((entry) => [entry.id, entry]));
  return entries.map((entry) => {
    const moved = found.get(entry.id);
    if (!moved || (moved.start === entry.start && moved.end === entry.end && moved.offset_space === entry.offset_space)) {
      return entry;
    }
    const { anchor_text: _text, anchor_start: _start, legacy_offset_untyped: _untyped, ...rest } = entry;
    return { ...rest, start: moved.start, end: moved.end, offset_space: moved.offset_space, ...entryAnchorFields(moved) };
  });
}

function replaceHighlightRange(entries, start, end, kind, anchorText = '') {
  const safeStart = Math.max(0, Math.floor(Number(start) || 0));
  const safeEnd = Math.max(safeStart + 1, Math.floor(Number(end) || 0));
  const normalizedKind = normalizeHighlightKind(kind);
  const existingEntries = cloneEntries(entries);
  const updated = [];

  for (const entry of existingEntries) {
    const entryStart = entry.start;
    const entryEnd = entry.end;
    const entryKind = normalizeHighlightKind(entry.kind);
    const entryAnchor = entryAnchorFields(entry);
    if (entryEnd <= safeStart || entryStart >= safeEnd) {
      const preserved = {
        id: entry.id || newHighlightId(),
        start: entryStart,
        end: entryEnd,
        kind: entryKind,
        offset_space: typeof entry.offset_space === 'string' && entry.offset_space.trim()
          ? entry.offset_space.trim().toLowerCase()
          : PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
        ...entryAnchor,
      };
      updated.push(preserved);
      continue;
    }
    if (entryStart < safeStart) {
      const leftEntry = {
        id: newHighlightId(),
        start: entryStart,
        end: safeStart,
        kind: entryKind,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
      };
      updated.push(leftEntry);
    }
    if (entryEnd > safeEnd) {
      const rightEntry = {
        id: newHighlightId(),
        start: safeEnd,
        end: entryEnd,
        kind: entryKind,
        offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
      };
      updated.push(rightEntry);
    }
  }

  const nextEntry = {
    id: newHighlightId(),
    start: safeStart,
    end: safeEnd,
    kind: normalizedKind,
    offset_space: PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
    ...anchorFields(anchorText),
  };
  updated.push(nextEntry);
  return normalizeHighlightEntries(updated);
}

module.exports = {
  HIGHLIGHTING_FILE_NAME,
  PREVIEW_HIGHLIGHT_KIND_NORMAL,
  PREVIEW_HIGHLIGHT_KIND_IMPORTANT,
  PREVIEW_HIGHLIGHT_OFFSET_SPACE_PREVIEW,
  PREVIEW_HIGHLIGHT_OFFSET_SPACE_SOURCE,
  PREVIEW_PERSISTENT_HIGHLIGHT_COLOR,
  PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_COLOR,
  PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_TEXT_COLOR,
  PREVIEW_PERSISTENT_HIGHLIGHT_MARKER_COLOR,
  PREVIEW_PERSISTENT_HIGHLIGHT_IMPORTANT_MARKER_COLOR,
  normalizeHighlightKind,
  normalizeHighlightEntries,
  pathDirectoryAndName,
  canonicalPath,
  highlightingFilePath,
  loadHighlightEntries,
  saveHighlightEntries,
  updateHighlightEntries,
  moveHighlightEntries,
  replaceHighlightRange,
  newHighlightId,
};