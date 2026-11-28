# mdexplore-rust

Independent Rust port of the Linux desktop Markdown explorer. No Python
interpreter or Python application process is required by this implementation.
The original application is not replaced.

**Development status:** incomplete parity port. See [PARITY.md](PARITY.md)
for the outstanding behavior and validation requirements.

## Build and install

Requires Rust 1.89 or newer, Cargo, a native compiler/linker, GTK 3 and
WebKitGTK 4.1 development packages. On Debian/Ubuntu:

```bash
sudo apt install build-essential pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev
./install-update.sh
```

The installer runs the Rust unit/integration tests, compiles a locked release
build and atomically installs the executable in `bin/mdexplore-rust`.
It does not install system packages automatically.

```bash
./bin/mdexplore-rust /path/to/markdown
./bin/mdexplore-rust --help
./bin/mdexplore-rust --render-html /path/to/document.md
./install-update.sh --check
```

The application code is Rust. GTK and WebKitGTK are native libraries written
in other languages, so this architecture is not a strictly Rust-only graphics
and rendering stack. The port reads and merges the original root configuration
and file-color sidecars but does not replace the original application's persisted
view-session state. Browser-side MathJax, Mermaid and preview scripts are reused.