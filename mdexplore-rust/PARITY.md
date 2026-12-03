# Rust parity tracking

The original Python implementation is the behavioral reference. The Rust port
uses egui and native Rust document-rendering libraries instead of GTK/WebKit
and browser-side JavaScript. Native OS/display/graphics interfaces remain.

## Implemented or partially implemented

- Expandable directory tree, document selection, Markdown preview and source mode.
- GFM parsing, syntax highlighting, local images, fenced SVG, Mermaid and PlantUML.
- Native Rust equation-to-SVG rendering.
- Boolean and proximity search, result counts and source-mode highlighting.
- File-change polling, refresh, zoom and recent-root selection.
- Original JSON root configuration and file-color sidecars.
- Native form parsing, validation, atomic saves and first-edit backups.
- Copy source text and non-overwriting copy to directory.
- Basic non-overwriting, paginated text PDF export.
- Script-free HTML export and locked Cargo installer.

## Outstanding parity

- Full graphical PDF output with Unicode, diagrams, equations and page layout.
- Rendered-preview search highlights and visible-scope asynchronous search.
- Persistent document views, scroll restoration, named anchors and page layouts.
- Persistent text highlights, notes, navigation markers, tree badges and pins.
- File-manager clipboard MIME types, batch copying and metadata transfer.
- DIL widgets, inline form editing and form insertion.
- Relative link navigation, source selection mapping and image context menus.
- Base64 image handling, complete image compatibility and rendering regression tests.
- Complete root dwell-time behavior, settings and keyboard shortcut compatibility.
- Comparative visual, behavioral, performance and multi-instance validation.

Do not declare full parity until the remaining features are implemented and
validated against the original application.
