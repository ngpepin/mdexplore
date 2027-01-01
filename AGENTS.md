# AGENTS.md

## Layout

- The root is the Rust program `docexplore` (`src/`, `tests/`, `Cargo.toml`,
  `install-update.sh`). It uses `mdexplore-rust/` and `pdfexplore-rust/` as
  libraries.
- `mdexplore-python/` is the original mdexplore, `pdfexplore/` the original
  pdfexplore. Follow [mdexplore-python/AGENTS.md](mdexplore-python/AGENTS.md) and
  [pdfexplore/AGENTS.md](pdfexplore/AGENTS.md) there.
- `mdext/` is the extension for Visual Studio Code. Its build copies files from
  `assets/`, `mdexplore-rust/assets/renderers/` and `MARKDOWN-FORMS.md`. It has the
  colors of the Rust programs; `mdext/test/manifest.test.js` compares them.
- Shared, at the root: `assets/`, `mdexplor-icon.png`, `mdexplore.settings.json`,
  `pdfexplore.settings.json`, `MARKDOWN-FORMS.md`, `.venv/`. `pdfexplore.sh` and
  `hfind.*` are at the root, too, and need `mdexplore_app` from
  `mdexplore-python/`. `/usr/local/bin/hfind` may link to `hfind.sh`, and mdExt
  looks for `.venv/` at the root, so neither can move.

## Rules for the Rust programs

- The toolbar, the `Recent` menu, search, keys, page layouts, image menu, forms
  and sidecar files work as the two `AGENTS.md` files for Python say. Differences
  are deliberate only if `mdexplore-rust/PARITY.md` or `pdfexplore-rust/PARITY.md`
  lists them; add new ones there.
- Python and Rust programs run side by side on the same `~/.mdexplore.cfg`,
  `~/.pdfexplore.cfg` and sidecar files: keep the formats and the locking.
- The settings files are shared, too. A setting that only Rust should follow gets
  a new key, as the highlight colours did.
- Each program stays a single executable without Python, a browser engine, Java or
  Node.js. Renderers are embedded from `mdexplore-rust/assets/renderers/`.
- Run `cargo test` in the root, `mdexplore-rust/` and `pdfexplore-rust/` after a
  change in a library, since all three programs use it.

<!-- session-control:commit-storage:start -->
## Session Control: commit saved sessions with your code

Session Control saves chat sessions under `.chat/` in this workspace. When you commit code changes, stage and include any related changes under `.chat/` in the same commit as the related code changes, so the saved session history stays with the code it describes.

Unless the user explicitly instructs otherwise for that commit, do not leave changes under `.chat/` unstaged or for a separate commit. This block is managed by Session Control; content outside the markers is not changed by it.
<!-- session-control:commit-storage:end -->
