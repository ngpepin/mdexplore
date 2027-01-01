# pdfexplore Notes

These notes are about the Python program. [AGENTS.md](../AGENTS.md) at the root has the
layout of the repository, whose main program is docexplore, in Rust.

## Mission

- Keep `pdfexplore` read-only for source PDFs; persist only sidecar metadata.
- Maintain mdexplore-style interaction contracts where behavior maps cleanly to PDF workflows.
- Keep GUI responsive under medium/large trees by prioritizing user interaction over background cache work.

## Product Narrative

`pdfexplore` exists to make high-volume PDF triage feel as fluid as markdown exploration while preserving strict document safety. The core idea is simple:

- source PDFs are immutable,
- user intent is captured as sidecar metadata,
- expensive work is pushed off the UI thread,
- the interface always favors interaction smoothness over background throughput.

The system should feel predictable under stress: opening a new root, expanding folders, scrolling dense PDFs, and running searches should not cause behavioral surprises (lost markers, stale badges, blocked navigation) even when background workers are active.

## Non-Negotiables

- Never mutate source PDF content.
- Keep bundled `pdf.js` assets isolated under `pdfexplore/vendor/pdfjs/`.
- Sidecar failures must degrade gracefully; malformed JSON must never block browsing.
- Preserve backward compatibility for legacy sidecar payloads where currently supported.

## System Invariants

- UI responsiveness invariant:
    - User interaction has higher priority than prefetch and marker scans.
    - Background jobs may be delayed/canceled but UI actions should remain immediate.
- Metadata durability invariant:
    - Highlight and view metadata must survive file switches, refreshes, and restarts.
    - Missing/invalid sidecars must never crash or block browsing.
- Document identity invariant:
    - A symlinked PDF is the same document as its target. Every per-file sidecar
        entry (colors, views, highlights, notes) belongs in the target's
        directory, and link rows show the target's color and badges even when
        the target lies outside the active root.
- Badge continuity invariant:
    - Cache, view, and highlight badges must remain coherent across search updates,
        tree changes, and document switches.
- Scope correctness invariant:
    - Operations that are scope-dependent (search/copy/highlight actions) must use
        the same effective-scope semantics as the tree model.
- Search-marker interaction invariant:
    - Right-rail search markers should appear progressively during long scans.
    - Newly visible markers should be clickable immediately.
    - Marker build throughput may be reduced or interrupted to preserve click-to-jump responsiveness.
- Viewer-resource invariant:
    - Live per-document `QWebEngineView` pages must remain bounded by the preview
      least-recently-used cache (two by default).
    - Eviction must detach and discard the WebEngine page, not merely remove its
      lookup key while leaving browser memory resident.
- Multi-instance invariant:
    - Independent `pdfexplore` processes may browse the same tree concurrently.
    - Shared config, sidecars, extracted-text cache files, and idle background
      work must use their defined cross-process coordination paths.
    - A process must never delete a stable lock file while another process may
      hold the corresponding inode.

## Key Sidecars

- `.pdfexplore-colors.json`: tree color assignments.
- `.pdfexplore-views.json`: per-document tabs, active tab, page/layout, zoom,
  and scroll position.
- `.pdfexplore-highlighting.json`: persistent in-document text highlight ranges.

## Settings Files

- Global/shared settings: `mdexplore.settings.json`
- pdfexplore-specific settings: `pdfexplore.settings.json`

Rule: keep shared constants in `mdexplore.settings.json`; keep pdfexplore-only
runtime settings in `pdfexplore.settings.json`.

`pdfexplore.settings.json` sections currently include:

- `app`: window/runtime/cache/search/prefetch settings
- `viewer_bridge`: right-rail marker/search behavior tuning
- `tree`: file-tree PDF constants (`.pdfexplore-colors.json`, extension/icon config)

### Sidecar Philosophy

- Sidecars store intent/state, not source transformations.
- Writes should avoid noisy churn (do not persist trivial default state unless required).
- A meaningful page/scroll position, zoom, or 2-up/3-up/6-up layout makes a
  single-view PDF session nontrivial and eligible for persistence. A PDF with
  no saved entry opens in single-page-width view at the beginning.
- Multipage persistence anchors the page nearest the viewport centre; for
  two-up facing pages, persist and restore the left page on that centre row.
- View badges still mean explicit tab state (multiple views or a custom-labeled
  tab); persisting only a single view's display or position must not create one.
- Reads should be permissive:
    - tolerate partial payloads,
    - accept legacy shapes when feasible,
    - sanitize malformed entries instead of failing the pipeline.

## Multi-Instance Coordination Rules

### Sidecars

- Keep generic sidecar coordination in
  `mdexplore-python/mdexplore_app/file_coordination.py`.
- `.pdfexplore-colors.json`, `.pdfexplore-views.json`, and
  `.pdfexplore-highlighting.json` use stable `<sidecar>.lock` companions and
  process-unique temporary files followed by atomic replacement.
- For an ordinary edit, pass only the changed PDF name to
  `update_files_sidecar`. The helper locks, rereads the latest payload, merges
  that entry, and returns the exact committed mapping so stale per-instance
  caches can be refreshed. Use `None` as a tombstone for only that name.
- Concurrent changes to distinct PDF names must survive. Color and view-session
  changes to the same PDF are last-commit-wins. Persistent-highlight IDs are
  UUIDs, and same-PDF range adds/removes must use
  `transform_files_sidecar_entry` to transform the latest entry under its lock;
  never replace it from a stale complete highlight list.
- A failed transactional highlight commit must restore the viewer/cache from
  the unchanged disk payload and report failure; never display an add/remove
  success message merely because the in-lock transform callback ran.
- Reserve `replace_all=True` for intentional whole-scope clear/replace
  operations. Do not use it for a routine single-document save.

### Config

- Keep recent-root changes as ordered local events, not as an indefinitely
  authoritative in-memory snapshot. Under the config lock, reread disk and
  replay those events over the latest MRU list.
- `default_root` is deliberately last-successful-writer-wins: the process whose
  config commit most recently succeeds writes its current effective root.
- Config locking remains short and non-blocking. Contention skips the save
  without modifying the file; later navigation/shutdown may retry.
- The config advisory-lock path is permanent. Kernel locks disappear when a
  process exits, but the inode must never be unlinked or age-cleaned: a process
  may already have opened it before taking `flock`, and unlinking would split
  callers across independent lock domains.

### Extracted-text cache and idle work

- Restore persisted-cache badges through a coalesced background probe when
  QFileSystemModel publishes visible rows. The probe may check source
  signatures and cache-file existence, but must not wait for idle extraction
  prefetch or decompress cached text.
- `.pdfexplore-text-cache.lock` is the stable cache transaction lock. Open and
  identify a cache entry under shared mode, then decompress its retained file
  descriptor after releasing the lock. Use short exclusive transactions for
  commits, metadata repair, corrupt-entry cleanup, and each individual
  trim/GC deletion; never hold one exclusive transaction across a directory
  scan, sort, source-path validation batch, or gzip operation.
- Prepare compressed text and JSON metadata through process-unique temporaries
  and atomic replacement. Compression must check cancellation between bounded
  chunks and again before commit. If a gzip read fails, delete it only after an
  exclusive-lock identity check proves the current device/inode/mtime/size is
  still the file that failed; preserve a newer replacement.
- `.pdfexplore-activity` is a shared heartbeat. Touch it at startup and during
  input through the coalescing dedicated heartbeat worker, throttled by
  `multi_instance_activity_touch_interval_seconds` (`0.25` seconds by default).
  Update local idle/cancellation state before enqueueing it, and never perform
  its cache-directory `mkdir`/`touch` operations on the GUI input path.
  Read its mtime through the separate probe worker at
  `multi_instance_activity_probe_interval_seconds` (`0.5` seconds by default);
  GUI-thread prefetch/GC schedulers must use the cached observation rather than
  synchronously calling `stat()`.
  Prefetch and GC use the minimum of local and shared idle age both before
  starting and in cancellation checks.
- Every successful cache commit atomically refreshes the shared
  `.pdfexplore-trim-dirty` marker. Perform quota scans only during eligible idle
  GC, check cancellation during `scandir`, and take a non-blocking,
  identity-revalidating lock separately for each deletion. Clear the marker
  only when its identity still matches the pre-trim snapshot so a concurrent
  store cannot lose its request.
- Path-stable, hash-striped `.pdfexplore-producer-*.lock` files serialize
  extraction of the same canonical PDF path across processes and file-version
  changes. Waiters must re-stat and recheck memory/disk after acquiring the
  stripe and honor cancellation while waiting.
- `.pdfexplore-background.lock` is a non-blocking exclusive lease shared by
  prefetch and GC. Failure to acquire it means the worker exits quietly, so
  only one instance performs idle extraction/maintenance at a time.
- Running work still stops only at safe cancellation points: between candidate
  files, PDF pages, or GC entries. Never commit partially extracted text.

### Launcher, WebEngine, and refresh

- `pdfexplore.sh` serializes mutable bootstrap work (venv creation/repair,
  requirements installation, runtime import verification) with
  `${XDG_CACHE_HOME:-$HOME/.cache}/pdfexplore/bootstrap.lock` when `flock` is
  available. Release it before starting Qt; it is not an application singleton
  lock.
- Preview pages use Qt's default off-the-record WebEngine profile. Do not add a
  shared persistent profile directory without designing and testing Chromium
  profile ownership across processes. Off-record browser storage does not
  affect intentional app sidecars or extracted-text persistence.
- Cross-process sidecar observation is pull-based. `Refresh`/`F5` invalidates
  color/view/highlight disk snapshots, reloads the current PDF's persisted
  highlights, rebuilds the filesystem model, and starts a fresh marker scan
  while restoring expansion/selection where possible.
- Refresh must not silently replace the currently open document's live tab
  model. Existing tabs remain authoritative until the normal save/switch
  lifecycle; later disk reads see the refreshed sidecar state.

## C4 Context

```mermaid
C4Context
    title pdfexplore System Context

    Person(user, "User", "Browses and annotates PDFs")
    System(pdfexplore, "pdfexplore", "Qt desktop PDF explorer")
    System_Ext(filesystem, "Filesystem", "PDF files + sidecar metadata")
    System_Ext(pdfjs, "Bundled pdf.js Viewer", "Local web viewer for rendering/search overlays")

    Rel(user, pdfexplore, "Browse, search, highlight, copy metadata")
    Rel(pdfexplore, filesystem, "Read PDFs, read/write sidecars")
    Rel(pdfexplore, pdfjs, "Embed viewer and bridge commands")
```

## C4 Container

```mermaid
C4Container
    title pdfexplore Container View

    Person(user, "User")
    System_Boundary(pdfexploreBoundary, "pdfexplore") {
        Container(gui, "Qt GUI App", "PySide6", "Main window, tree, controls, orchestration")
        Container(workerPool, "Worker Pools", "QThreadPool", "Search scan, prefetch, sidecar marker scan")
        Container(modelLayer, "Tree Model/Delegate", "Shared mdexplore_app", "Icons, badges, row styling")
        Container(viewerBridge, "Viewer Bridge", "JS + QWebEngine", "State sync, highlights, search term bridge")
        Container(cacheLayer, "Text Cache", "Memory + Disk", "Extracted PDF text for search/prefetch")
    }
    System_Ext(filesystem, "Filesystem", "PDF files + sidecars")

    Rel(user, gui, "Interacts")
    Rel(gui, workerPool, "Dispatches async jobs")
    Rel(gui, modelLayer, "Updates row state + badges")
    Rel(gui, viewerBridge, "Sends viewer commands")
    Rel(gui, cacheLayer, "Reads/writes cache")
    Rel(workerPool, cacheLayer, "Warms text cache")
    Rel(cacheLayer, filesystem, "Stores/loads compressed text cache")
    Rel(gui, filesystem, "Reads/writes sidecars")
```

## C4 Component (GUI App)

```mermaid
C4Component
    title pdfexplore GUI Components

    Container_Boundary(guiBoundary, "Qt GUI App") {
        Component(window, "PdfExploreWindow", "pdfexplore/app.py", "Main orchestration and UI wiring")
        Component(treeModel, "ColorizedPdfModel + Delegate", "pdfexplore/tree.py + mdexplore_app/file_tree.py", "Tree rows, icon composition, badge visuals")
        Component(searchCtrl, "Search Controller", "pdfexplore/app.py", "Query parsing, worker fan-out, result aggregation")
        Component(prefetchCtrl, "Prefetch Controller", "pdfexplore/app.py", "Idle-aware cache warming and throttling")
        Component(markerCtrl, "Marker Sync", "pdfexplore/app.py", "Merges sidecar/live marker sets into model")
        Component(workers, "Worker Jobs", "pdfexplore/workers.py", "Search, prefetch, marker scan jobs")
        Component(viewer, "Viewer Bridge", "pdfexplore/assets/viewer_bridge.js", "Highlight/search/view state bridge")
    }

    Rel(window, searchCtrl, "Delegates")
    Rel(window, prefetchCtrl, "Delegates")
    Rel(window, markerCtrl, "Delegates")
    Rel(searchCtrl, workers, "Starts PdfSearchWorker")
    Rel(prefetchCtrl, workers, "Starts PdfTextPrefetchWorker")
    Rel(markerCtrl, workers, "Starts PdfTreeMarkerScanWorker")
    Rel(markerCtrl, treeModel, "Sets marker path keys")
    Rel(window, viewer, "Sends/receives state + highlight commands")
```

## Runtime Lifecycle (Narrative)

1. Boot

- App resolves startup root.
- Launcher bootstrap serialization has already been released before Qt starts.
- Tree model/delegate are attached.
- Viewer bridge source is loaded through an off-the-record WebEngine profile.
- Timers and worker pools are initialized.
- A shared activity-heartbeat touch is queued off the GUI thread so sibling
  instances defer idle work.

2. Root Activation

- Root path is set in the filesystem model.
- Tree state and marker caches are rebuilt.
- Marker sidecar scan is launched in background.

3. Interactive Work

- User navigates tree, opens PDFs, adds highlights, runs searches.
- Search workers evaluate visible-scope candidates in configured chunks and
  coalesce partial UI publications.
- The enabled-by-default prefetch worker waits for sustained idle, warms one PDF
  off the GUI thread, then observes an inter-batch cooldown.

4. Synchronization

- Marker sync merges scan output with live/in-memory state.
- Tree model receives merged badge sets.
- Viewer bridge applies highlight/search overlays.

5. Shutdown

- Active view state is captured.
- Sidecars/config are persisted.
- No source PDF modifications occur.

## Worker Coordination Rules

- Search workers:
    - should be cancellation-aware by request id,
    - must never manipulate widgets directly,
    - default to one extraction thread, eight candidate PDFs per job, and a
      100 ms partial-result publication interval to reduce GUI churn.
- Prefetch workers:
    - are enabled by default and remain opt-out through `prefetch_enabled`,
    - run low-priority,
    - perform source/cache probes off the GUI thread,
    - wait for 10 seconds of sustained inactivity and one second between batches
      by default,
    - combine native widget filters with the viewer bridge's throttled activity
      sentinel, remove cancelled queued runnables from active bookkeeping, and
      yield running extraction between pages,
    - must not treat the cache-badge path set as a cache-validity index,
    - should prefer current-document warmup before broader scope,
    - must obtain the non-blocking cross-process background lease and observe
      the shared activity heartbeat before and during work.
- Text-cache garbage-collection workers:
    - share the low-priority idle worker pool with prefetch,
    - are offered by an independent 30-second timer only after 10 seconds of
      sustained input idle, including while prefetch is disabled,
    - inspect and delete bounded batches off the GUI thread and stop between
      entries when user/search pressure returns,
    - receive first refusal on the shared idle pool after prefetch completion when
      their independent cadence is overdue,
    - may evict extracted text only after the source path is definitively missing,
    - must not evict on permission or transient filesystem errors,
    - must share the cross-process background lease with prefetch and take the
      exclusive cache transaction lock before disk mutation.
- Marker scan workers:
    - produce sidecar-derived marker sets,
    - must be merged with live state to avoid transient badge regressions.

## Viewer Bridge Marker Rules

- Marker generation in `pdfexplore/assets/viewer_bridge.js` should remain document-key scoped.
- Persistent text highlights must produce clickable left-gutter markers, including
  page-based fallback placement before a target page has rendered.
- Normal and important left-gutter markers must remain visually distinct and use
  the shared mdexplore marker-color settings.
- Per-page extracted text should be cached and reused for repeated searches in the same open PDF.
- Marker generation should run in bounded concurrent batches; partial right-rail
  DOM publications should be coalesced by `search_indicator_publish_interval_ms`
  (90 ms by default).
- Long builds should periodically yield to the event loop so input/paint are not starved.
- Marker click navigation should be allowed to interrupt active marker builds, then resume automatically.
- Do not block marker click handlers on build completion.
- Mutation observation must ignore bridge-owned highlight/rail DOM nodes so
  overlay painting cannot schedule another overlay paint indefinitely.
- Identical persistent-highlight and search payloads must be treated as
  idempotent; do not rebuild indexes, highlight rectangles, or rail markers.
- Delayed view-state restore callbacks must be generation-guarded so entering
  three-up or applying a newer restore invalidates stale retries.
- Ordinary scrolling must not invalidate all page-text indexes, repaint every
  overlay, or scan every page rectangle. Restrict all-page geometry work to
  layouts such as three-up that require a nearest-page calculation.
- Preserve pdf.js `#viewerContainer` as an absolute, overflow-enabled,
  viewport-bounded scroll host; a document-height relative container breaks
  navigation, restoration, and render virtualization.
- Right-gutter search highlights and markers for `NEAR(...)` queries must be
  restricted to qualifying proximity windows, matching shared variadic NEAR semantics.

## UI Performance Guardrails

- Avoid introducing filesystem `resolve()` loops inside frequently called marker-sync paths.
- Keep repaint pressure low during heavy tree mutation.
- Coalesce badge updates where practical.
- Prefer root-scoped filtering before expensive merging.
- Keep the preview widget cache bounded and update its LRU position on reuse;
  returning to an evicted PDF may reload it rather than retaining unbounded
  WebEngine processes/pages.

## Keyboard Shortcut Contract

### Current preview-layout bindings

- `Ctrl+7` toggles six-up presentation.
- `Ctrl+8` toggles three-up presentation.
- `Ctrl+9` toggles conventional two-up/facing presentation: the cover is alone,
  followed by facing pairs 2–3, 4–5, and so on.
- `Ctrl+0` restores fit-width zoom.
- The `7`, `8`, `9`, and `0` bindings above are the literal, unshifted number keys.
  Shift is not required and is not part of these chords.

### Required implementation paths

- Keep the six-up, three-up, and two-up `QAction` objects shortcut-free. Register each
  chord exactly once as an application-level `QShortcut`; assigning the same
  sequence to both a `QAction` and a `QShortcut` makes Qt report an ambiguous
  shortcut and can prevent either callback from firing.
- Mirror preview-layout shortcuts in the `PdfExploreWindow` key-event filter so
  both `QEvent.KeyPress` and `QEvent.ShortcutOverride` route correctly when a
  native child widget owns focus.
- Mirror the same literal chord in
  `pdfexplore/assets/viewer_bridge.js` because Chromium/pdf.js may own keyboard
  delivery while the preview is focused. The bridge handler must prevent the
  browser/pdf.js default and stop propagation only when it handles the exact
  chord.
- Keep modifier interpretation consistent across Qt and JavaScript: require
  Control, reject Alt and Meta, and reject Shift for an unshifted binding.
- A change is incomplete until the Qt registration, host event predicate,
  viewer-bridge predicate, `pdfexplore/README.md`, and their regression tests
  all describe the same key and modifier set. Remove superseded aliases from
  every path unless backward compatibility was explicitly requested.

### Do not repeat the shifted-symbol failure

- **Do not translate a requested number key into the symbol printed above it.**
  `Ctrl+7` is not `Ctrl+&` or `Ctrl+Shift+7`;
  `Ctrl+8` is not `Ctrl+*`, `Ctrl+Shift+8`, or `Ctrl+Key_Asterisk`;
  `Ctrl+9` is not `Ctrl+(`, `Ctrl+Shift+9`, or `Ctrl+Key_ParenLeft`.
- **Do not infer a physical key from punctuation using one keyboard layout.**
  `*` and `(` require Shift on a common US layout but may be elsewhere on other
  layouts. A symbol chord should be implemented as a symbol only when the
  requirement explicitly names that symbol; a number chord should remain the
  unshifted number.
- **Do not make Shift an undocumented requirement or permissive alias.** A
  shortcut that only works when Shift is held does not satisfy an unshifted
  binding, and accepting stale shifted variants can hide an incomplete update
  or collide with a future command.
- **Do not validate only by calling the toggle method directly.** That proves
  layout logic but not keyboard delivery, which was the source of the earlier
  failure.
- **Do not test a number-key requirement with a symbolic or shifted synthetic
  event.** For `Ctrl+7`, tests must use `Qt.Key_7` plus `ControlModifier` and a
  JavaScript event with `key: "7"`, `code: "Digit7"`, `ctrlKey: true`, and no
  Shift. Apply the corresponding rule to `Ctrl+8` and `Ctrl+9`.

### Required shortcut regression coverage

- Assert the portable Qt sequences are exactly `Ctrl+7`, `Ctrl+8`, and `Ctrl+9`, not their
  `Ctrl+Shift` variants.
- Exercise host `KeyPress` and `ShortcutOverride` routing with unshifted number
  events.
- Send real unshifted `QTest.keyClick` events to the focused WebEngine preview
  and verify the requested layout becomes active.
- Dispatch unshifted browser `KeyboardEvent` objects and verify mode toggling,
  three-up/two-up mutual exclusion, and facing-page geometry.
- Include a negative assertion that the obsolete shifted-symbol chord does not
  satisfy an unshifted-number predicate.
- Retain regression coverage for `Ctrl+0` fit-width behavior whenever adjacent
  preview shortcuts are changed.

## Contributor Playbook

When changing any of the following, update both behavior and docs in the same change:

- Search orchestration or query semantics.
- Prefetch scheduling/throttling behavior.
- Sidecar format interpretation.
- Tree badge rendering/priority rules.
- Viewer bridge highlight/search interactions.
- Keyboard shortcuts or their Qt/WebEngine routing.

Recommended validation sequence:

1. `python -m py_compile` for touched modules.
2. Ensure diagnostics are clean.
3. Manual smoke checks:
    - open root with medium file count,
    - expand/collapse multiple folders,
    - run search and clear search,
    - add/remove highlight, switch files, return,
    - with focus inside the PDF preview, verify `Ctrl+7`, `Ctrl+8`, `Ctrl+9`, and `Ctrl+0`
      without Shift,
    - verify cache and marker badges remain coherent.

## Failure Modes to Watch

- Marker disappearance after search or tab switch.
- Prefetch ignoring an explicit opt-out, failing to publish cache badges, or
  running continuously without its idle/cooldown gates.
- Unbounded growth in live WebEngine pages while opening many PDFs.
- Overlay MutationObserver feedback loops or ordinary-scroll full-document scans.
- Excessive UI stalls on root change due to marker merge overhead.
- Crash paths around viewer creation or event/filter hooks.
- Sidecar parse errors cascading into badge/model state resets.
- Lost updates caused by writing a stale whole sidecar for one changed PDF.
- Deleting/recreating a stable lock path while another process holds its old inode.
- Idle prefetch/GC continuing after a sibling instance touches the activity heartbeat.
- Launcher bootstrap locking accidentally extending across the Qt process lifetime.
- Introducing a persistent shared WebEngine profile and Chromium profile-lock contention.
- A requested number-key shortcut being registered or tested as its shifted
  punctuation symbol, or Qt and viewer-bridge handlers drifting to different
  chords.

## Change Boundaries

- Keep generic tree rendering logic in shared `mdexplore_app` (in
  `mdexplore-python/`) when possible.
- Keep PDF-specific orchestration in `pdfexplore/app.py` and `pdfexplore/workers.py`.
- Keep viewer bridge-specific behavior in JS bridge surface, not scattered widget callbacks.

## Maintenance Guidance

- Prefer sharing generic behavior through `mdexplore_app` for long-term parity.
- Keep prefetch interaction-first: one file per batch, worker-side cache probes,
  app-wide idle tracking, page-level cancellation, rotating badge validation,
  and an inter-batch cooldown are required.
- Keep extracted-text garbage collection idle-only and bounded. Disk entries use
  atomic `.txt.gz.meta.json` companions to retain their source-PDF path; legacy
  entries remain readable and gain metadata when they are next loaded.
- GC uses its own 30-second cadence timer after 10 seconds of sustained input
  idle across all instances and may share the low-priority worker pool, but it
  must remain independent of the `prefetch_enabled` setting and must not wake
  scope prefetch, traverse the visible tree, or read disk metadata on the
  GUI-thread cache-hit path. Prefetch and GC must retain their shared
  non-blocking background lease and safe-point cancellation checks.
- Keep per-file sidecar updates merge-based and atomic. Preserve the
  recent-root event-replay/default-root conflict policy and stable lock inode
  discipline when changing config or persistence code.
- Treat marker badge continuity as correctness-critical: highlight and cache badges must survive tab switches, searches, and root navigation.
- Treat marker click latency as correctness-critical in the viewer bridge: visual marker speed without click responsiveness is a regression.
- Preserve current UX contracts:
  - scope-aware operations align with visible tree behavior,
  - copy metadata merge semantics match mdexplore expectations,
  - view-tab model remains compatible with existing sidecars,
  - the top-bar `Dark`/`Light` control applies one app-wide, session-only PDF
    color mode across cached and newly loaded preview widgets,
  - preview navigation keeps persistent highlights on the left rail and active
    search hits on the right rail, with both marker types remaining clickable.
  - preview keyboard layout controls remain `Ctrl+7` for six-up, `Ctrl+8` for
    three-up, `Ctrl+9` for two-up/facing, and `Ctrl+0` for fit width, all
    without Shift.

## Documentation Contract

Any change to runtime behavior in these areas must be reflected in `pdfexplore/README.md`:

- Sidecar behavior or compatibility.
- Search/prefetch throttling semantics.
- Marker badge derivation/merge behavior.
- User-visible workflow changes in top controls or preview context menu.
- Keyboard shortcuts or modifier requirements.
