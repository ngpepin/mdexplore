# Parity with the Python application

The Python application, which shows PDF files with pdf.js, is the reference.

## Checked against it

- The text of 568 PDF files (4,379 pages) is identical to what pdf.js 4.4.168
  extracts, so stored highlights and notes stay on the same words.
- Highlights, notes and views written by either program were opened in the
  other.

## Different on purpose

- Web links open in the system browser instead of replacing the document.
- Leaving a page layout without having moved returns to exactly the view from
  before. Otherwise the page in the middle is shown; for 2-up, the left one.
- Highlights and their marks are cyan instead of violet, and colour only the
  paper. The Python colours, `persistent_highlight_…`, have no effect.
- In the dark theme the file tree is neutral dark grey (`#1f1f1f`).
- Page layouts follow the width of the window.
- Views also store their place relative to the page, so they return to it at any
  window width. The Python application uses pixels, and may land a little
  higher or lower on the same page.
- Markers for search hits are at the place of the hit, not of its page.
- Going to a hit or mark moves a page sideways only if it is wider than the
  window.
- In a narrow window the toolbar takes two rows, and it has no `Copy to:` label.
- Searches use up to 8 threads.
- Search text has a space at line ends and ligatures spelled out, so words are
  found that the Python application misses; hit counts can differ a little.

## Not ported

- Filling in forms, and JavaScript in PDF files. Form fields are drawn only if
  the file contains their appearance.
- Keys of pdf.js for controls that the Python application hides or does not
  connect, such as its find bar, sidebar and printing.
- The "GPU" label in the status bar.

## Drawn by another library

Pages are drawn by hayro instead of pdf.js. What it leaves out is added here:
comments of other programs without an appearance of their own (highlights,
underlines, shapes, ink) and frames around links, and system fonts for Chinese,
Japanese and Korean text whose font is missing in the file. Known limits:

- A page whose crop box is empty or outside the paper is blank.
- Layers meant only for printing are shown.
- On pages with highlights of other programs, stamps and text boxes let the text
  under them show through, too.
- Damaged JPEG 2000 pictures can take very long and much memory.
- Strong blue CMYK gradients can show a band.

## Same as Python, and worth knowing

- Copying files to a folder takes colours, views and highlights along, but not
  notes.
