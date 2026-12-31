# docexplore

> [!IMPORTANT]
> ## This repository has a new layout
>
> **docexplore is now the main program, at the root of the repository.** The
> Python version of mdexplore, which used to be here, has moved to
> [`mdexplore-python/`](mdexplore-python/README.md). The Rust version is in
> [`mdexplore-rust/`](mdexplore-rust/README.md).
>
> | Before | Now |
> | --- | --- |
> | `./mdexplore.sh`, `mdexplore.py` | `./mdexplore-python/mdexplore.sh`, `mdexplore-python/mdexplore.py` |
> | `./install-update.sh`, `setup-host.sh`, `setup-mdexplore.sh` | the same names in `mdexplore-python/`; `./install-update.sh` now installs docexplore |
> | `mdexplore_app/`, `tests/`, `vendor/`, `requirements.txt` | the same names in `mdexplore-python/` |
> | `README.md`, `USER-GUIDE.md`, `DEVELOPERS-AGENTS.md`, `UML.md`, `COURSE.md` | the same names in `mdexplore-python/` |
>
> **If you start the Python mdexplore from a menu entry or a script, change its
> path** to `mdexplore-python/mdexplore.sh`. `pdfexplore.sh`, `hfind.sh`, the
> settings files and `.venv/` are where they were.

docexplore is mdexplore and pdfexplore in one window: a single Rust executable
with a Markdown mode and a PDF mode. Only the Rust versions are used,
[mdexplore-rust](mdexplore-rust/README.md) and
[pdfexplore-rust](pdfexplore-rust/README.md); everything their documentation
says about documents, keys, search, highlights and notes holds here, too.

## What is in this repository

| Folder | Program |
| --- | --- |
| `.` (`src/`, `tests/`) | **docexplore**: Markdown and PDF in one window, Rust |
| [`mdexplore-rust/`](mdexplore-rust/README.md) | mdexplore, the Markdown explorer, in Rust |
| [`mdexplore-python/`](mdexplore-python/README.md) | mdexplore in Python, the original |
| [`pdfexplore-rust/`](pdfexplore-rust/README.md) | pdfexplore, the PDF explorer, in Rust |
| [`pdfexplore/`](pdfexplore/README.md) | pdfexplore in Python, started with `pdfexplore.sh` |
| [`mdext/`](mdext/README.md) | mdExt, a Markdown preview for Visual Studio Code |

`hfind.sh` searches files with the same search syntax in a terminal, see
[hfind CLI](mdexplore-python/README.md#hfind-cli). Several programs use
`assets/`, `mdexplor-icon.png`, `mdexplore.settings.json`,
`pdfexplore.settings.json` and [MARKDOWN-FORMS.md](MARKDOWN-FORMS.md).

## Build and install

Requires Rust 1.99 or newer and a system linker.

```bash
./install-update.sh                  # test, build, install in bin/
./bin/docexplore                     # as it was when the window was closed
./bin/docexplore ~/Documents/a.pdf   # a file opens in its own mode
./bin/docexplore --pdf ~/Documents   # a folder, in the PDF mode
```

`docexplore --export-pdf FILE.md [OUTPUT.pdf]` writes a PDF without opening a
window. `./install-update.sh --check` only compiles. Set `CARGO_TARGET_DIR` to
build somewhere else than in `target/`.

On Linux the installer also writes a launcher,
`~/.local/share/applications/docexplore.desktop`. Its `StartupWMClass` is the
class (Wayland app id) of the window, `docexplore`, so the window belongs to the
launcher when that is pinned to the dock. To pin it, find docexplore in the
application list, or start it, and choose "Add to Favorites"/"Pin to Dock" from
the icon's menu. Run the installer again after moving the folder.

## The two modes

`Markdown` and `PDF` at the left end of the toolbar switch between the modes.
Each one stays exactly as it was left:

- root folder, open and selected folders, and how far the tree is scrolled
- the document with its views, position and zoom
- the text in the search field, and the results if it was being searched for. A
  text that had not been searched for yet comes back without starting a search;
  the time until it starts by itself goes on when the mode is shown again.
- which side had the keyboard focus, copy destination, dark or light pages

The tree lists only the files of the mode, with that mode's badges and colours.
Its width belongs to the window, so a change applies to both modes. `Recent`
lists the folders used in that mode, and each mode has its own favourites. While a mode is out of sight, its searches,
copies and exports go on, and the status bar tells when one of them is finished.

The PDF export of a Markdown document is called `Export PDF` here, as `PDF` is
the name of a mode.

## Fillable fields and checkboxes

Markdown documents can hold form fields, which are filled in right in the
preview and saved in the document itself:

- **Fill in**: click a gray field, type, `Save`. A checkbox is saved with the
  click that ticks it.
- **Add**: select some text, then choose `Add text field` or `Add checkbox` in
  the menu of the right mouse button. In a table, both can go into a new column.
- **Undo everything**: the first change keeps the original as
  `name.preedit.md` beside the document.

The markers are HTML comments, which other Markdown viewers do not show:

```markdown
Call date: <!-- mdform:field id="call-date" -->____<!-- /mdform -->

<!-- mdform:check id="follow-up" -->
- [ ] Follow-up completed
<!-- /mdform -->
```

An ordinary `- [ ]` item without markers is only shown. Exported PDFs show the
answers but cannot be filled in, and neither can form fields of PDF files in the
PDF mode. [MARKDOWN-FORMS.md](MARKDOWN-FORMS.md) has all the rules, notes of
several lines, and what happens when two programs change the same file.

## Diagrams

Mermaid and PlantUML diagrams are drawn by the official programs, which are built
into the executable, and each Mermaid diagram can be drawn with mmdr instead. The
first time the Markdown mode is shown after a start, newer versions are offered.
See [Diagrams](mdexplore-rust/README.md#diagrams) for the details.

## What is saved where

| File | Content |
| --- | --- |
| `~/.docexplore.cfg` | Mode, tree width, and for each mode the root, open folders, document, and search. Written on a change, at most every 3 seconds, and when the window is closed. |
| `~/.mdexplore.cfg`, `~/.pdfexplore.cfg` | Recent folders and settings of each mode, shared with the separate programs, whether Python or Rust. |
| `~/.cache/mdexplore/` | Drawn diagrams, upgraded renderers and the text of PDF files, shared with the separate Rust programs. |
| `~/.mdexplore-favorites.json`, `~/.pdfexplore-favorites.json` | [Favourites](mdexplore-rust/README.md#favourites) of each mode, shared with the separate Rust programs. |
| `.mdexplore-*.json`, `.pdfexplore-*.json` | Colours, views, highlights and notes beside the documents, shared in the same way. |

The first start uses the folders that mdexplore and pdfexplore used last. So
does a mode whose root folder does not exist any more. Dark or light pages last
until the window is closed, as in pdfexplore. With several docexplore windows, the
last one that changes something decides what the next start shows.

The window is dark or light as the desktop asks for, also when that changes while
it is open. `GTK_THEME` overrides it.

The `Dark`/`Light` button changes only the pages of the current mode. Markdown
pages are as the window until it is used, PDF pages are light.

Settings come from `mdexplore.settings.json` and `pdfexplore.settings.json`, next
to the executable or up to three folders above.

## How it works

`src/app.rs` holds the two programs' `App`s, draws the one that is shown and lets
the other finish its work. It knows them only through the `Mode` trait in
`mdexplore-rust/src/ui/shell.rs`, which also has the mode buttons. A mode is
created when it is first shown. `src/state.rs` is the saved state.

`docexplore-icon.svg` is the source of `docexplore-icon.png`:

```bash
rsvg-convert -w 512 docexplore-icon.svg -o docexplore-icon.png
```

## Tests

`cargo test` drives the whole window without a screen, including restarts, in a
temporary home folder. `tests/export.rs` exports Markdown documents and reads the
PDF files back with the PDF mode, to find lines that are missing, cut or repeated.

## Licence and credits

MIT, see [LICENSE](LICENSE), like the rest of the project. The executable contains Mermaid, PlantUML,
C4-PlantUML, mermaid-rs-renderer and quickjs-oxide, see
[their origin and licences](mdexplore-rust/assets/renderers/README.md), and
ports of parts of pdf.js, see [pdfexplore-rust](pdfexplore-rust/README.md#licence).
