# mdexplore-rust

mdexplore as one Rust executable: no Python, Qt, browser engine, Node.js, Java
or TeX. The Python application in [mdexplore-python](../mdexplore-python/README.md) is unchanged, and both use
the same configuration and sidecar files, so they can be used side by side.

[PARITY.md](PARITY.md) lists what differs from the Python application.
[docexplore](../README.md) has Markdown and PDF modes in one window.

## Build and install

Requires Rust 1.99 or newer and a system linker.

```bash
./install-update.sh                       # test, build, install in bin/
./bin/mdexplore-rust ~/Documents/notes    # a folder, or a Markdown file
```

`./install-update.sh --check` only compiles. The first build takes a few
minutes. Set `CARGO_TARGET_DIR` to build somewhere else than in `target/`.

On Linux the installer also writes a launcher,
`~/.local/share/applications/mdexplore-rust.desktop`, to start the program from the
application menu and pin it to the dock. Its windows have the class (Wayland app
id) `mdexplore-rust`, so the dock keeps them apart from those of the Python
mdexplore. Run the installer again after moving the folder.

At run time the executable needs the C library and, for its window, the X11 or
Wayland and OpenGL libraries of the desktop. File choosers are those of the
desktop (XDG portal, else `zenity`).

Without a window:

```bash
./bin/mdexplore-rust --export-pdf file.md [output.pdf]
```

## How it works

A Markdown file becomes an HTML tree (`markdown.rs`, `dom.rs`), then boxes
(`flow.rs`), then a laid-out document (`layout.rs`) that the screen
(`paint.rs`, `preview.rs`) and the PDF writer (`pdf.rs`) both draw. Diagrams,
formulas and pictures become vector trees or bitmaps on worker threads
(`media.rs`). Mermaid and PlantUML are JavaScript programs; `script.rs` runs them
in an engine that is written in Rust, too, without access to files or the
network.

| Part | Library |
| --- | --- |
| Window | eframe/egui |
| Markdown, HTML | comrak, html5ever |
| Code colours | syntect with fancy-regex |
| Text | parley, swash |
| Mermaid | Mermaid 13, or mermaid-rs-renderer (mmdr) |
| PlantUML | PlantUML 1.2026, with C4-PlantUML |
| Script engine for these two | quickjs-oxide |
| Formulas | RaTeX |
| SVG, pictures | usvg/resvg, image |
| PDF | krilla |
| HTTPS pictures | ureq, rustls with graviola |

All of these are Rust, except Mermaid and PlantUML themselves, which are built in
as scripts. `graviola` contains assembly routines.

`ui/` and the storage modules are also used by
[pdfexplore-rust](../pdfexplore-rust/README.md).

## Diagrams

Mermaid diagrams are drawn by the official Mermaid. The button `Mermaid ⇄` above a
diagram draws this one with mmdr instead, and `mmdr ⇄` goes back; the menu of the
right mouse button has the same command. mmdr also draws some diagrams that the
official Mermaid refuses, such as those with unquoted brackets in a label. The
choice lasts until the window is closed and applies to PDF exports from it.
`--mermaid-backend rust` makes mmdr the default, also for `--export-pdf`.

PlantUML diagrams are drawn by the official PlantUML with its own layout engine,
so neither Java nor Graphviz is needed. Themes, emoji, icons and the C4 macros are
built in, also for diagrams that include the macros from GitHub. Nothing else is
included from the internet.

Diagrams are never sent anywhere. The official programs need about a second to
start, and PlantUML several seconds for a C4 diagram, so drawn diagrams are kept
in `~/.cache/mdexplore/diagrams` (up to 256 MB) and appear at once the next time.

### Newer versions

The executable contains a version of each renderer; `--version` shows the ones in
use. At each start, the program asks npm (Mermaid, PlantUML) and GitHub (mmdr) in
the background for the latest version and offers newer ones: `Upgrade`, `Not Now`,
or `Skip These Versions`. An upgrade is checked against the published checksum,
tried out with a few diagrams, and only then used, at once and without a restart.
If it does not work, the present version stays. Without a connection, nothing is
asked. mmdr is then a separate program that is run for each diagram; it is offered
on Linux and macOS.

Upgrades are kept in `~/.cache/mdexplore/renderers`. Delete that folder to return
to the versions in the executable. `"MDEXPLORE_CHECK_RENDERER_UPDATES": false` in
`mdexplore.settings.json` stops the program from asking.

## Fillable fields and checkboxes

Regions marked with `mdform:` comments can be filled in: click a gray field to
edit it, or a checkbox to tick it. `Add text field` and `Add checkbox` in the menu
of the right mouse button put a new one after the selected text, or into a new
column of a table. The document itself is changed; the first change keeps the
original as `name.preedit.md`. A file that has changed in the meantime is not
overwritten. Ordinary task lists (`- [ ]`) are only shown.

[MARKDOWN-FORMS.md](../MARKDOWN-FORMS.md) describes the markers and the rules, which
are the same in the Python application and in mdExt.

## Favourites

`Favourites` in the menu of the right mouse button marks a folder or document in
the tree, or all selected ones. Favourites are bold and come first in their
folder, before the other folders and files, in the order that the folder has
otherwise. Favourite folders have a star.

`Recent` starts with up to 10 favourite folders in bold, the last used first,
followed by those that were never the root. A line separates them from the other
recent folders.

The word is spelled `Favourites` or `Favorites` as usual in the region of the
computer (`LC_MONETARY`) or its language (`LC_MESSAGES`), else of `LANG`.

## Highlights

Highlights are highlighter blue (cyan), bright for important ones and dimmer for
normal ones, and so are their marks on the left edge of the document. Notes are
green. These keys in `mdexplore.settings.json` change the colours; the file does
not contain them, and the Python application does not know them:

| Key | Default |
| --- | --- |
| `HIGHLIGHTER_COLOR` | `rgba(0, 172, 200, 0.40)` |
| `HIGHLIGHTER_IMPORTANT_COLOR` | `rgba(0, 229, 255, 0.80)` |
| `HIGHLIGHTER_IMPORTANT_TEXT_COLOR` | `#042029` |
| `HIGHLIGHTER_MARKER_COLOR` | `rgba(0, 148, 173, 0.95)` |
| `HIGHLIGHTER_IMPORTANT_MARKER_COLOR` | `rgba(0, 229, 255, 0.98)` |

## Files and settings

- `~/.mdexplore.cfg`, `.mdexplore-colors.json`, `.mdexplore-views.json`,
  `.mdexplore-highlighting.json` and `.mdexplore-notes.json` have the format of
  the Python application and are written under the same locks.
- `~/.mdexplore-favorites.json` lists the favourites by full path. The Python
  application does not use it. Marks do not follow a file that is moved.
- A symbolic link is the same document as its original: colour, views,
  highlights and notes are saved beside the original.
- `mdexplore.settings.json` is looked for beside the executable and in up to
  three folders above it. Settings about the browser engine, MathJax, Mermaid
  or PlantUML programs have no effect.
- `MDEXPLORE_SEARCH_THREADS`, `MDEXPLORE_PREVIEW_RENDER_THREADS` and
  `MDEXPLORE_BASE64_IMAGE_THREADS` set the number of worker threads.

The window is dark or light as the desktop asks for, also when that changes while
it is open. `GTK_THEME` overrides it.

`Dark`/`Light` in the toolbar changes the Markdown pages alone, with their diagrams
and formulas, for all documents until the window is closed. Choosing what the
desktop has makes the pages follow it again. PDF exports are always light.

## Tests

```bash
cargo test
cargo test --lib -- --ignored    # downloads and tries out the newest renderers
```

`src/app_tests.rs` drives the whole window without a screen, with real key and
mouse events. `tests/layout.rs` checks where things are put on the page; the other
files in `tests/` compare search, forms and stored files with results recorded
from the Python application.

## Licence and credits

MIT, like the rest of the project. The executable contains Mermaid, PlantUML,
C4-PlantUML, mermaid-rs-renderer and quickjs-oxide, all under the MIT licence;
[assets/renderers](assets/renderers/README.md) has their origin, versions, authors
and licence texts. The licences of the fonts are in `assets/fonts`.
