# Rust implementation parity tracking

The Rust application is a separate implementation, not a Python launcher.
The existing Python application remains the behavioral reference.
GTK 3 and WebKitGTK are native system dependencies accessed through Rust bindings.
This is not yet a full-parity implementation or an entirely Rust-only dependency stack.

## Initial implementation

- Cargo project and reproducible dependency lockfile.
- Native desktop window, expandable Markdown directory tree and rendered preview.
- Boolean query parser, quoted terms, variadic NEAR and legacy CLOSE support.
- Markdown rendering with GFM extensions and executable raw HTML neutralization.
- File timestamp/size validation and bounded preview cache.
- Atomic JSON sidecar update primitives and advisory locking.
- Release build and local executable installation script.
- Basic sibling-file PDF export through WebKitGTK, without overwriting existing PDFs.
- Preview search highlights using the existing browser-side highlighting asset.
- F5 refresh, ordinary zoom shortcuts, and initial multi-up page-layout controls.
- Direct opening of a Markdown file supplied on the command line.
- Unsafe Markdown link scheme filtering.
- Embedded offline MathJax and JavaScript Mermaid rendering assets.
- Local Markdown link navigation and external browser dispatch.
- Native Rust form parsing, validation, stale-source protection, atomic saves and first-edit backups, exposed through a GTK Forms dialog.
- Single-file clipboard copy with URI-list and GNOME file-manager MIME types.
- Atomic, non-overwriting single-file directory copy preserving file permissions.
- Persistent per-file tree colors using the original JSON sidecar format and nine-color palette.
- Recent-root selection, directory browsing, and merged root configuration persistence on exit.

## Outstanding parity requirements

- Mermaid Rust backend selection and distinct preview/PDF caches; offline JavaScript Mermaid and MathJax integration still require visual regression testing.
- Progressive PlantUML rendering, sanitized SVG, DIL widgets and syntax highlighting.
- Complete PDF export parity, including pagination, page numbering and print readiness checks; basic export is implemented but not yet verified end to end.
- Persistent document tabs, named anchors, scroll restoration and page layouts.
- Persistent highlights, preview notes, navigation markers and tree badges.
- Visible-scope asynchronous search, highlighting and automatic scope updates.
- Color and pin batch copy operations, BASE64 embedding and clipboard interoperability testing.
- Copying associated sidecar metadata and complete recent-root dwell-time behavior.
- Inline form controls, source-selection-based form insertion and complete compatibility testing; basic form editing is available through a dialog.
- Relative link navigation, image context menus and source-selection mapping.
- Settings compatibility, multi-instance behavior, keyboard shortcuts and diagnostics.
- Comparative regression tests, desktop smoke tests and performance validation.

Do not declare full parity until these requirements are implemented and validated
against the current Python application and its regression fixtures.