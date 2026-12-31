# Parity with the Python application

The Python application is the reference, but its mistakes are not copied. The
features listed in its README are implemented, except for the differences
below. Where its README and its code disagree, this port follows the code:
`Edit` opens Visual Studio Code, for example, not MarkText.

## Different on purpose

- Web links open in the system browser instead of replacing the preview.
- Tables wider than the pane scroll sideways. In a PDF they are made to fit
  the page, so very wide ones become small.
- The light theme uses darker icon and text colours, for contrast.
- Saved highlights follow their text better. The Python application stores the
  Markdown source of the marked blocks with a highlight but only finds plain
  text again, so after an edit, or for highlights of older versions, it marks
  whatever is at the old position. Here the blocks are found.
- A highlight or note over more than 480 characters is saved with
  `anchor_start` instead of `anchor_text`, because the Python application would
  shorten it to the text saved there. It ignores the new name and drops it when
  it writes the file; the range itself stays.
- A saved reading position inside a collapsed section opens at that section's
  heading. Positions inside long code blocks and lists are kept exactly.
- `$…$` in shell commands, scripts and prices is shown as it was written, not as
  a formula.
- Tags that close themselves (`<div />`) contain nothing, and unknown tags such
  as those of React components do not swallow the text after them.
- Emoji are in colour, also in PDFs.
- Code and links on boxes with a colour of their own are readable in the dark
  theme. So are pictures with dark lines and no background: they get a light one.
- Widths of HTML tables and pictures, captions, and tables that follow each other
  directly are laid out as in browsers; very tall rows start at the top.
- Pictures with `align="left"` or `float` stand on a line of their own at that
  side; text does not flow around them.
- Fields without an answer are lines to write on in exported PDFs, not
  `Click to fill in`.
- Addresses are links in documents with formulas, too.
- Titles of ChatGPT cards exported without a code fence are shown; the Python
  application leaves them out.
- The text of searched files stays in memory (up to 256 MB without pictures),
  so only the first search reads them from disk.
- Mermaid and PlantUML are built in and can be upgraded from the window. The
  Python application has its own copies in `mdexplore-python/vendor/`, so versions may differ.
- The renderer of a single Mermaid diagram can be changed.
- Folders and documents can be marked as favourites.
- A `Dark`/`Light` button changes the colours of the pages. Dark pages are
  neutral dark grey (`#191919`) instead of blue-grey, and the file tree beside
  them is a little lighter (`#1f1f1f`).
- Highlights and their marks are cyan instead of violet. The Python colours,
  `PREVIEW_PERSISTENT_HIGHLIGHT_…`, have no effect.
- The C4 macros for PlantUML are built in: diagrams that include them from
  GitHub need no download. Other addresses cannot be included.
- No highlight badge is shown for a link to a file in another folder if the
  highlight was saved beside the link, where neither application reads it.
- In a narrow window the toolbar takes two rows, and it has no `Copy to:` label.
- `MDEXPLORE_MARKDOWN_ENGINE`, `MDEXPLORE_MERMAID_JS`,
  `MDEXPLORE_MERMAID_RS_BIN` and `PLANTUML_JAR` have no effect.

## Not ported

- The "GPU" label in the status bar.
- `Copy Source Markdown` does not search for similar text if a selection cannot
  be mapped to source lines; it copies the whole file, as the Python application
  does as a last resort.
- Running JavaScript. ATLAS/DIL cards from ChatGPT exports are expanded by a
  bounded interpreter, as in the Python application; a card it does not know
  stays a code block.

## Drawn by other libraries

Formulas are drawn by a Rust library instead of MathJax, so rare TeX commands may
be missing. Thai and similar scripts, which have no spaces between words, may
break inside a word at the end of a line. Mermaid and PlantUML are the official programs, but without a browser
and Graphviz: PlantUML arranges boxes with its own layout engine, and `<math>` and
`<latex>` in PlantUML diagrams are not supported. A diagram that fails shows an
error message in its place.

## Same as Python, and worth knowing

- Copying files to a folder takes colours, views and highlights along, but not
  notes.
- The `Recent` menu lists folders newest first. `AGENTS.md` describes an older
  arrangement in two groups.
