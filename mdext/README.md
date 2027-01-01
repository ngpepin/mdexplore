# mdExt

`mdExt` is a Visual Studio Code Markdown preview extension derived from the rendering ideas in **mdexplore**. It looks and behaves like [docexplore](../README.md), the main program of this repository, and shares saved highlights with it. It provides a Markdown preview for `.md` and `.markdown` files. Content stays read-only except for explicitly tagged fillable form regions; see [Fillable Markdown](MARKDOWN-FORMS.md).

## Features

- **Editor toolbar preview toggle:** from the built-in Text Editor, click the mdExt preview button to open Text Editor on the left and mdExt on the right; click it again to return to the single Text Editor pane. From a single mdExt preview editor, the button places Text Editor over the original mdExt tab on the left and opens a temporary mdExt preview on the right; the next click closes that temporary preview and the Text Editor, revealing the original rendered mdExt editor again.
- **Open With support:** right-click a Markdown tab or file, choose **Reopen Editor With…**, then choose **mdExt Markdown Preview**.
- **Edit from preview:** the `Edit` button immediately to the right of `Search` always reopens the previewed document in VS Code's built-in Text Editor. mdExt deliberately does not route editing through the newer Markdown Editor or Markdown Preview.
- **Comfortable default zoom:** preview text starts two font-size steps larger than VS Code's editor font. `Alt++` and `Alt+-` still adjust it one pixel at a time.
- **Per-document zoom memory:** font-size adjustments are stored in VS Code workspace storage for each Markdown document and restored when it is previewed again. Stale zoom records are periodically garbage-collected, with a bounded retained history.
- **PDF export:** the `PDF` button creates a letter-sized **native Chromium PDF** through PySide6 Qt WebEngine, matching mdexplore's rendering architecture. Text stays selectable/searchable, SVG/MathJax/Mermaid content remains vector where Chromium supports it, and links are preserved instead of flattening each page to a screenshot.
- **Live updates:** previews refresh as the source document changes, with a configurable debounce delay.
- **Scroll sync:** when a source editor and mdExt preview are both visible, scrolling either one keeps the other aligned to the same approximate source line.
- **In-preview search:** the header magnifier opens a search line that uses mdexplore-compatible query parsing and match highlighting, including `NEAR(...)` support.
- **Preview selection copy:** select rendered preview text and right-click to choose **Copy Rendered Text** or **Copy Source Markdown**, matching mdexplore's preview copy choices. Rendered copy preserves the visible text; source copy uses the preview-to-source line mapping (with a source-text fallback) to copy the corresponding Markdown markup through VS Code's clipboard API.
- **Persistent preview highlights:** the preview can add `Highlight` and `Highlight Important` ranges, stores them in `.mdexplore-highlighting.json`, and reapplies them when the document is previewed again. They are found again by their text after an edit, also when mdexplore or docexplore made them. Labels in diagrams are not counted for their place, as in docexplore. A symbolic link shares the highlights of its original, and saves use the same file lock as those programs. Opening a preview never rewrites the file.
- **GitHub-flavoured Markdown:** tables, strikethrough, autolinks, task-list inputs, code fences, and syntax highlighting. A block without a language is colored only if it clearly looks like code.
- **Typography:** quotes become curly, `...` and `--` become `…` and `–`. Documents with formulas keep them as they were typed, as in docexplore, so that highlights are at the same place in both.
- **Colors of docexplore:** pages, callouts, code, highlights and their marks have the same light and dark colors as docexplore: dark pages are neutral dark gray, highlights cyan. mdExt takes the light or dark ones by the type of the VS Code theme.
- **MathJax:** inline and display TeX rendering using the bundled local MathJax runtime. `$…$` and `$$…$$` are read before Markdown, so `_`, `*` and `\\` in a formula stay intact. Shell variables and prices such as `$HOME/a_b` or `$5` stay text, and a formula with an error shows its source.
- **Mermaid:** drawn in the preview by the bundled official Mermaid 13, the same copy and colors as in docexplore. Diagrams follow a change of the theme, and PDFs use light ones in every theme. A mistake in a diagram is shown in its place.
- **No waiting for diagrams:** the document appears at once, with placeholders for its Mermaid and PlantUML diagrams, and can be read, scrolled, searched and highlighted while they are drawn, those in view first. An edit only draws the diagrams that it changes. The search does not look into diagrams, as in docexplore.
- **R/J renderer toggle:** on Linux x64, the first button of a Mermaid diagram draws it with `mmdr` instead (`R`), and with the official Mermaid again (`J`). A message takes the place of the diagram until it is drawn; after that, switching back and forth is immediate. `mmdr` runs only for diagrams that ask for it. The program is not in the repository: put it at `bin/linux-x64/mmdr` before packaging. Without it, there is no such button.
- **Diagram controls:** Fit, zoom, pan buttons, Ctrl/Cmd+wheel zoom, and pointer-drag panning.
- **PlantUML:** drawn by the bundled official PlantUML in its JavaScript version, without Java or the internet. The C4 macros are built in, also when a diagram includes them from GitHub. Diagrams have white paper in dark themes. As in docexplore, it has its own layout engine instead of Graphviz, and no `<math>`, `<latex>`, local or remote includes.
- **Embedded SVG:** fenced `svg` blocks and standalone raw `<svg>...</svg>` blocks render as cached SVG images instead of source markup; unchanged SVG source reuses the in-process cache while edits generate a new cache entry.
- **ChatGPT ATLAS cards:** supported exported cards recover vector charts, legends, captions, initial slider values, and progress bars in preview and PDF. Tables remain selectable text. Recovery uses a bounded data/arithmetic parser, never JavaScript execution; controls show their initial state and unsupported components retain the existing fallback. SVG normalization supplies missing intrinsic sizes and converts JSX-style attributes so charts print reliably.
- **mdexplore-style callouts:** NOTE, TIP, IMPORTANT, WARNING, and CAUTION blocks, and any other kind, such as `[!USER]` of ChatGPT exports, as a note with that title.
- **Images and links:** relative images are resolved through VS Code webview resource URIs; relative Markdown links can reopen in mdExt, also those written as HTML. Dark line drawings without a background get white paper in dark themes.
- **Tall screenshots (0.1.21):** ordinary images keep their aspect ratio and full source resolution, with display height capped at 70% of the preview viewport (up to 720 pixels) and five inches in PDFs. Older exports with raster images mislabeled as `application/octet-stream` are recognized by their file signatures. User callouts preserve images and text in the same paragraph.
- **PDF creation:** the preview header includes a `PDF` button that waits for fonts and images, switches the rendered preview to PDF-safe layout, snapshots the already-rendered DOM, then hands that HTML to PySide6 Qt WebEngine's native `printToPdf` path. The resulting `<filename>.pdf` is written beside the Markdown source; if it exists, mdExt writes `<filename> (1).pdf`, `(2).pdf`, and so on using exclusive file creation without VS Code's print dialog and without html2canvas/jsPDF rasterization.
- **Source navigation:** double-click rendered content with source-line metadata to reveal the corresponding source line.

## Development

The compiled extension (`dist/`, `vendor/`) is not in the repository, so build it first with the compile script in this directory:

```bash
./install-update.sh --check     # No changes: 0 ready, 2 needs rebuilding, 3 toolchain uncertain
./install-update.sh             # Install locked npm dependencies if needed; test and compile
./install-update.sh --package   # Package the current version as a .vsix
./install-update.sh --force     # Test, increment patch version, rebuild and create a new .vsix
```

Node.js 20+ and npm are required. Each successful `--force` invocation increments the patch version in `package.json` and `package-lock.json` and produces a new versioned `.vsix` (for example, `mdext-0.1.19.vsix` after `0.1.18`). Use `--package` to regenerate the existing version without incrementing it. Unchanged inputs and intact generated outputs are detected by hashes, so repeated runs without `--force` skip unnecessary compilation. `--no-test` skips unit tests when a rebuild is needed. The script does not install the extension in VS Code; install a generated `.vsix` using **Extensions: Install from VSIX…** or `code --install-extension mdext-VERSION.vsix`, then run **Developer: Reload Window**. To try out changes without installing, open the `mdext` directory in Visual Studio Code and press `F5` after a build. Tests that need documents from outside the repository are skipped. For manual development, `npm test`, `npm run check`, and `npm run package` remain available.

For PDF export, mdExt needs a Python runtime containing PySide6 Qt WebEngine. From the mdexplore repository root, run `./mdexplore-python/install-update.sh` once (or `./mdexplore-python/install-update.sh --check` to verify without changing anything). mdExt searches the project `.venv` automatically; `mdExt.pdfPythonPath` can point to another compatible Python executable when needed.

## Commands

- `mdExt: Preview Current Markdown`
- `mdExt: Reopen Current Markdown With mdExt`
- `mdExt: Refresh Preview`
- `mdExt: Open Markdown Source`

The default preview shortcut is `Ctrl+Shift+V` (`Cmd+Shift+V` on macOS) while a Markdown resource is active. mdExt interoperates with VS Code's built-in Text Editor: if the Markdown resource is currently shown in Markdown Preview, the newer Markdown Editor/Hybrid Markdown Editor, or another custom editor, mdExt first reopens it in the built-in Text Editor and then opens the mdExt preview to the right.

## Settings

- `mdExt.liveUpdateDelay`: live-preview debounce in milliseconds.
- `mdExt.mermaidBackend`: `javascript` (the official Mermaid, the default) or `rust` (`mmdr`).
- `mdExt.plantUml.enabled`: enables local PlantUML rendering.
- `mdExt.openRelativeMarkdownLinksIn`: opens relative Markdown links as source documents or mdExt custom editors.

## Platform notes

Mermaid and PlantUML run on every platform. `mmdr` is used on **Linux x64** only, if it was packaged; elsewhere the button and the setting for it have no effect.

## Security model

Preview HTML is sanitized before it enters the webview. The webview uses a restrictive Content Security Policy and loads Mermaid, MathJax, styles, and images only from allowed local resources, HTTPS, or embedded data images.

ATLAS recovery in `src/atlas.js` mirrors the Python viewer's static recovery, including bounded grids, counted loops, remainder arithmetic, and `Math.floor` for the Maya numeral example. Only generated cards receive a small allowlist of layout styles; ordinary source HTML keeps the existing sanitizer. Card CSS comes from `../assets/css/preview/atlas.css` and is copied into `media/atlas.css` during builds. `test/atlas.test.js` covers all three supplied ATLAS reports, calculations, unsupported expressions, source-line preservation, and SVG sizing. This remains partial ATLAS support; rendered SVG/semantic Markdown from the updated exporter is the preferred format for new captures.

From the folder `mdexplore-python`, run the actual webview/PDF regression with:

```bash
MDEXPLORE_ATLAS_ARTIFACTS=/tmp/mdext-atlas-review PYTHONPATH=.. xvfb-run -a ../.venv/bin/python -m unittest tests.test_mdext_atlas_preview -v
```

This uses mdExt's scripts and PDF helper with a stub for VS Code messaging. It checks printed chart pixels, selectable text, caption pagination, table counts, and restoration of the preview after exporting.

`tests.test_mdext_highlights` checks in the same way that saved highlights are found again.

## License

MIT. Bundled third-party components retain their own upstream licenses. The folder `vendor/renderers`, copied from `../mdexplore-rust/assets/renderers` by the build, holds Mermaid 13.0.0, PlantUML 1.2026.10 and C4-PlantUML 2.14.0 with their licenses; its `README.md` lists versions and credits. mdExt does not look for newer versions: take them over there, for docexplore and mdExt together.

## Fillable forms (0.1.18)

Gray fields opt in through hidden `mdform` HTML comments. Click to edit text or toggle a designated checkbox; saves update the original and retain its first `.preedit.md` backup. Local files in trusted workspaces only; save/discard any unsaved source-editor changes first. See the [syntax, backup contract and acceptance test](MARKDOWN-FORMS.md). Reload VS Code after installing this version.

Select ordinary preview text and right-click **Add text field** or **Add checkbox**. Within a table cell, matching **in new column** actions insert a column immediately to the right. Labels can be changed before adding; defaults are **Click to fill in** and **Done**. The selected text is preserved. Empty-field text is two points smaller.

Version 0.1.23 uses opaque light callout backgrounds and dark text for PDF export, independent of the editor theme. Older exports containing unresolved map references or business asset URL lists need re-exporting with the updated userscript or the repaired Markdown supplied alongside the comparison PDFs.
