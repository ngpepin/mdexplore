# pdfexplore-rust

pdfexplore as one Rust executable, without Python, Qt, a browser engine or
pdf.js. The Python application in `../pdfexplore` is unchanged, and both use the
same configuration and sidecar files, so they can be used side by side. PDF
files are only ever read.

[PARITY.md](PARITY.md) lists what differs from the Python application.
[docexplore](../README.md) has Markdown and PDF modes in one window.

## Build and install

Requires Rust 1.99 or newer and a system linker.

```bash
./install-update.sh                          # test, build, install in bin/
./bin/pdfexplore-rust ~/Documents/reports    # a folder, or a PDF file
```

Without a path it opens the current folder when started in a terminal, else the
folder used last. `./install-update.sh --check` only compiles. Set
`CARGO_TARGET_DIR` to build somewhere else than in `target/`.

On Linux the installer also writes a launcher,
`~/.local/share/applications/pdfexplore-rust.desktop`, to start the program from the
application menu and pin it to the dock. Its windows have the class (Wayland app
id) `pdfexplore-rust`, so the dock keeps them apart from those of the Python
pdfexplore. Run the installer again after moving the folder.

## Keys

`Ctrl` with the plain number keys, without Shift:

| Key | Action |
| --- | --- |
| `Ctrl+7`, `Ctrl+8`, `Ctrl+9` | 6-up, 3-up and 2-up (facing) pages, on and off |
| `Ctrl+0` | Page width |
| `Ctrl+Shift+0` | 100 % |
| `Ctrl` with `+`, `=` or `-` | Zoom |
| `F5` | Refresh |

With the focus in the document: arrows, `PageUp`/`PageDown`, `Space`,
`Home`/`End`, `J`/`N` and `K`/`P` for the next and previous page, `R` and
`Shift+R` to rotate, `H` for the hand tool, `S` for selecting, `Ctrl+A` and
`Ctrl+C`. `Ctrl` with the wheel zooms at the pointer.

## How it works

[hayro](https://github.com/LaurenzV/hayro) reads and draws the pages on worker
threads (`doc.rs`, `render.rs`), and `comments.rs` adds comments without an
appearance of their own; the window, tree, tabs, search and storage come
from [mdexplore-rust](../mdexplore-rust/README.md).

Highlights and notes are stored as positions in the text that pdf.js extracts
from a page. `textlayer.rs`, `font.rs`, `cmap.rs` and `bidi.rs` therefore follow
pdf.js 4.4.168 step by step, including its oddities. Do not "improve" them:
existing highlights would move. `assets/text-data.txt` holds the encodings and
font widths they need; `assets/make-text-data.mjs` writes it from the bundled
pdf.js.

## Highlight colours

Highlights are highlighter blue (cyan), bright for important ones and dimmer for
normal ones, and so are their marks on the left edge. As with a real
highlighter, only the paper is coloured: the text keeps its contrast, also on
dark pages. These keys in a `highlighter` section of `pdfexplore.settings.json`
change the colours; the file does not contain them, and the Python application
does not know them:

| Key | Default |
| --- | --- |
| `normal`, `important` | `rgba(0, 172, 200, 0.40)`, `rgba(0, 229, 255, 0.70)` |
| `dark_normal`, `dark_important` | `rgba(0, 172, 200, 0.28)`, `rgba(0, 229, 255, 0.34)` |
| `normal_marker`, `important_marker` | `rgba(0, 148, 173, 0.95)`, `rgba(0, 229, 255, 0.98)` |

## Files and settings

- `~/.pdfexplore-favorites.json` lists the
  [favourites](../mdexplore-rust/README.md#favourites) by full path. The Python
  application does not use it.
- `~/.pdfexplore.cfg`, `.pdfexplore-colors.json`, `.pdfexplore-views.json`,
  `.pdfexplore-highlighting.json` and `.pdfexplore-notes.json` have the format
  of the Python application and are written under the same locks. Views have one
  more field, `pageOffset`, which the Python application ignores.
- A symbolic link is the same document as its original: colour, views,
  highlights and notes are saved beside the original.
- Extracted text is cached in `~/.cache/mdexplore/pdfexplore-rust-text-cache`.
  It is separate from the Python cache because the texts differ slightly.
  Files are prepared, and old entries removed, only after 10 seconds without
  input, by one running program at a time.
- `pdfexplore.settings.json` is looked for beside the executable and in up to
  three folders above it. Settings about the browser engine have no effect.
- `PDFEXPLORE_SEARCH_THREADS` sets the number of search threads.

## Tests

```bash
cargo test
```

`src/app_tests.rs` and `src/viewer/tests.rs` drive the window without a screen,
with real key, mouse and wheel events.

## Licence

MIT, like the rest of the project. `textlayer.rs`, `font.rs`, `fontfile.rs`,
`fontdata.rs`, `cmap.rs`, `bidi.rs` and `assets/text-data.txt` are ports of, or
taken from, [pdf.js](https://github.com/mozilla/pdf.js), copyright Mozilla
Foundation, under the Apache License 2.0.
