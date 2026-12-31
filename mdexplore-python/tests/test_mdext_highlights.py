"""Run from mdexplore-python with
PYTHONPATH=.. xvfb-run -a ../.venv/bin/python -m unittest tests.test_mdext_highlights.

Checks in mdExt's real webview page that saved highlights are found again.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

os.environ.setdefault('QTWEBENGINE_CHROMIUM_FLAGS', '--disable-gpu --no-sandbox')
from PySide6.QtCore import QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView

ROOT = Path(__file__).resolve().parents[2]
LONG = ' '.join(f'word{n}' for n in range(200))
SOURCE = f"""# Title

A paragraph that was added later.

{LONG}

Short target text here.

A **bold** claim is made in this sentence. Another sentence follows it.
"""
DIAGRAM = """```mermaid
flowchart LR
  A[A label with many letters in it] --> B[Another one that is as long]
```

The same words.

The same words.
"""
SHOWN = """JSON.stringify([...document.querySelectorAll('[data-mdexplore-persistent-highlight]')].reduce((all, node) => {
  const id = node.getAttribute('data-mdexplore-persistent-highlight-id');
  all[id] = (all[id] || '') + node.textContent;
  return all;
}, {}))"""


class MdextHighlightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, predicate, seconds=30):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            QTest.qWait(20)
            if predicate():
                return
        self.fail('Timed out waiting for the webview')

    def js(self, script):
        result = []
        self.view.page().runJavaScript(script, result.append)
        self.wait(lambda: bool(result), 10)
        return result[0]

    def shown(self, *entries):
        """The text under each highlight of a document."""
        message = {**self.message, 'persistentHighlights': [
            {'kind': 'normal', 'offset_space': 'preview_text_v2', **entry} for entry in entries]}
        self.js('window.ready = false; applyRender(' + json.dumps(message) + ').then(() => { window.ready = true; }); 1')
        self.wait(lambda: self.js('window.ready'))
        return json.loads(self.js(SHOWN))

    @contextmanager
    def page(self, text):
        with tempfile.TemporaryDirectory(prefix='mdext-highlights-') as folder:
            source, html = Path(folder) / 'a.md', Path(folder) / 'page.html'
            source.write_text(text)
            subprocess.run(['node', str(ROOT / 'mdext/test/integration/atlasWebview.js'), str(html), str(source)],
                           check=True, capture_output=True, timeout=30)
            self.message = json.loads(Path(f'{html}.json').read_text())
            self.view = QWebEngineView()
            self.view.show()
            try:
                self.view.load(QUrl.fromLocalFile(str(html)))
                self.wait(lambda: self.js('typeof applyRender === "function" && !!window.MathJax?.typesetPromise'))
                yield
            finally:
                self.view.close()

    def test_labels_of_diagrams_are_not_counted(self):
        words = 'The same words.'
        with self.page(DIAGRAM):
            for number in range(2):
                start = number * len(words)
                self.assertEqual(self.shown({'id': 'a', 'start': start, 'end': start + len(words), 'anchor_text': words}), {'a': words})
                self.assertIn('Another one', self.js('document.querySelector(".mermaid-shell svg").textContent'))
                self.assertEqual(self.js('[...document.querySelectorAll("p")].findIndex((p) => p.querySelector("[data-mdexplore-persistent-highlight]"))'), number)

    def test_saved_highlights_are_found_again(self):
        with self.page(SOURCE):
            size = len(LONG)
            # The text of a short highlight, moved by an edit.
            self.assertEqual(self.shown({'id': 'a', 'start': 3, 'end': 20, 'anchor_text': 'Short target text'}),
                             {'a': 'Short target text'})
            # Only the beginning of a long one is saved; its length counts.
            for shift in (-30, 0, 25):
                start = len('TitleA paragraph that was added later.') + shift
                self.assertEqual(self.shown({'id': 'b', 'start': start, 'end': start + size, 'anchor_start': LONG[:480]}),
                                 {'b': LONG})
            # Python saves the Markdown source around a highlight.
            found = self.shown({'id': 'c', 'start': 0, 'end': 5,
                                'anchor_text': 'A **bold** claim is made in this sentence. Another sentence follows it.'})
            self.assertEqual(found, {'c': 'A bol'})
            # A text that is gone leaves the highlight where it was.
            self.assertEqual(self.shown({'id': 'd', 'start': 0, 'end': 5, 'anchor_text': 'no such text anywhere'}), {'d': 'Title'})


if __name__ == '__main__':
    unittest.main()
