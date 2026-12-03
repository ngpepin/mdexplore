# mdexplore-rust

Independent Rust desktop Markdown explorer. The application does not use Python,
GTK, Qt, WebKit, Chromium, Java, Node.js, or an embedded JavaScript interpreter.
The original Python application remains unchanged.

## Build and install

Requires Rust 1.95 or newer, Cargo, a system linker, and a Linux graphical
session with normal X11 or Wayland and OpenGL/EGL graphics drivers.

```bash
./install-update.sh
./bin/mdexplore-rust /path/to/markdown
```

The installer runs tests and atomically installs the locked release build in
`bin/mdexplore-rust`. Use `./install-update.sh --check` for compilation checks.

## Rust architecture

- GUI: eframe and egui.
- Markdown: pulldown-cmark and egui_commonmark.
- Syntax highlighting: syntect with the Rust fancy-regex backend.
- Mermaid: mermaid-rs-renderer.
- PlantUML: plantuml-core, with no Java process.
- Equations: mathra, with no MathJax or TeX process.
- Image/SVG decoding: image and resvg.
- PDF: pdf-writer.
- Search, form editing and sidecar persistence: Rust application modules.

The application uses Rust libraries for its UI and document processing. The
window and graphics backend still interfaces with native operating-system and
GPU driver libraries, as is normal for Linux desktop applications. This is
not a guarantee that every platform dependency or system library is written
in Rust.

## Status

This is an incomplete behavioral parity port. See PARITY.md. PDF export
currently produces paginated ASCII text, not a faithful graphical preview;
non-ASCII characters are replaced with question marks. Search highlighting is
currently available in source mode. Diagram and equation coverage depends on
the native Rust libraries and has not been fully compared against the original.
