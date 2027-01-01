"""Run from mdexplore-python with
PYTHONPATH=.. xvfb-run -a ../.venv/bin/python -m unittest tests.test_mdext_diagrams.

Checks in mdExt's real webview page that a document is shown at once and its
diagrams are filled in afterwards.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

os.environ.setdefault('QTWEBENGINE_CHROMIUM_FLAGS', '--disable-gpu --no-sandbox --allow-file-access-from-files')

from PySide6.QtCore import QUrl
from PySide6.QtTest import QTest
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[2]
COUNT = 6
LINES = '\n\n'.join(f'Line {number} of the text.' for number in range(60))
SOURCE = '# Title\n\nSome words to find.\n\n' + '\n\n'.join(
    f'```mermaid\nflowchart TD\n  A{n}[words {n}] --> B{n}[two] --> C{n}[three]\n```' for n in range(COUNT)
) + f'\n\n```plantuml\nA -> B\n```\n\n{LINES}\n\n## End\n\n{LINES}\n'
STATE = """JSON.stringify({
  waiting: document.querySelectorAll('.diagram-loading').length,
  drawn: document.querySelectorAll('.diagram-canvas svg').length,
  highlights: document.querySelectorAll('[data-mdexplore-persistent-highlight]').length,
  end: Math.round(document.querySelector('h2').getBoundingClientRect().top),
})"""
# Mermaid waits for `release()`; the answers for PlantUML come from the test.
HELD = """window.release = null;
const held = new Promise((resolve) => { window.release = resolve; });
const draw = drawWithMermaid;
drawWithMermaid = async (...args) => { await held; return draw(...args); };
window.asked = [];
const byExtension = drawByExtension;
drawByExtension = (...args) => { window.asked.push(args); return byExtension(...args); };
1"""
ANSWER = """for (const answer of [...diagramRequests.values()]) {
  answer({ svg: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 300" width="40" height="300"></svg>', error: '' });
}
1"""


class MdextDiagramTests(unittest.TestCase):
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

    def state(self):
        return json.loads(self.js(STATE))

    def apply(self, body=None):
        message = {**self.message, 'documentKey': 'a.md', 'persistentHighlights': [
            {'id': 'a', 'kind': 'normal', 'offset_space': 'preview_text_v2', 'start': 5, 'end': 9, 'anchor_text': 'Some'}]}
        if body:
            message['body'] = body
        self.js('window.ready = false; applyRender(' + json.dumps(message) + ').then(() => { window.ready = true; }); 1')
        self.wait(lambda: self.js('window.ready'))

    @contextmanager
    def page(self):
        with tempfile.TemporaryDirectory(prefix='mdext-diagrams-') as folder:
            source, html = Path(folder) / 'a.md', Path(folder) / 'page.html'
            source.write_text(SOURCE)
            subprocess.run(['node', str(ROOT / 'mdext/test/integration/atlasWebview.js'), str(html), str(source)],
                           check=True, capture_output=True, timeout=30)
            self.message = json.loads(Path(f'{html}.json').read_text())
            self.view = QWebEngineView()
            self.view.resize(900, 700)
            self.view.show()
            try:
                self.view.load(QUrl.fromLocalFile(str(html)))
                self.wait(lambda: self.js('typeof applyRender === "function" && !!window.MathJax?.typesetPromise && !!window.mermaid'))
                yield
            finally:
                self.view.close()

    def test_the_document_does_not_wait_for_diagrams(self):
        with self.page():
            self.js(HELD)
            self.apply()
            QTest.qWait(300)
            before = self.state()
            self.assertEqual((before['waiting'], before['drawn'], before['highlights']), (COUNT + 1, 0, 1))
            # Somebody reads on, below the diagrams, while they are drawn.
            self.js("document.querySelector('h2').scrollIntoView(); 1")
            QTest.qWait(200)
            place = self.state()['end']
            self.js('release(); 1')
            self.wait(lambda: self.state()['drawn'] == COUNT)
            self.assertEqual(self.state()['waiting'], 1)
            # PlantUML needs longer than all others.
            self.js(ANSWER)
            self.wait(lambda: self.state()['waiting'] == 0)
            QTest.qWait(200)
            self.assertLess(abs(self.state()['end'] - place), 3)

    def test_the_page_is_painted_between_diagrams(self):
        with self.page():
            self.js("""const slow = drawWithMermaid;
drawWithMermaid = async (...args) => { const end = performance.now() + 40; while (performance.now() < end); return slow(...args); };
window.seen = new Set();
const look = () => { window.seen.add(document.querySelectorAll('.mermaid-shell .diagram-loading').length); requestAnimationFrame(look); };
1""")
            self.js("setTimeout(() => requestAnimationFrame(look)); 1")
            self.apply()
            self.wait(lambda: self.state()['drawn'] == COUNT)
            seen = json.loads(self.js('JSON.stringify([...window.seen])'))
            self.assertIn(COUNT, seen)
            self.assertGreaterEqual(len(seen), COUNT - 1)

    def test_an_edit_keeps_the_diagrams_that_it_does_not_change(self):
        with self.page():
            self.apply()
            self.wait(lambda: self.state()['drawn'] == COUNT)
            self.js(ANSWER)
            self.wait(lambda: self.state()['waiting'] == 0)
            place = self.state()['end']
            self.js(HELD)
            self.apply(self.message['body'].replace('Some words', 'Some other words'))
            self.assertEqual((self.state()['waiting'], self.state()['drawn'], self.state()['end']), (0, COUNT + 1, place))
            self.assertEqual(self.js('window.asked.length'), 0)

    def test_switching_the_renderer_shows_progress_the_first_time(self):
        look = """JSON.stringify((() => { const shell = document.querySelector('.mermaid-shell'); return [
  shell.querySelector('.diagram-loading')?.textContent ?? '', shell.querySelectorAll('svg').length,
  shell.querySelector('.renderer-toggle').textContent, shell.querySelector('.renderer-toggle').disabled,
  Math.round(document.querySelector('h2').getBoundingClientRect().top)]; })())"""
        click = "document.querySelector('.mermaid-shell .renderer-toggle').click(); "
        with self.page():
            # mmdr is not in the repository, and without it there is no button.
            bar, button = '<div class="diagram-toolbar">', '<button class="diagram-button renderer-toggle">J</button>'
            self.apply(self.message['body'].replace(bar + button, bar).replace(bar, bar + button))
            self.wait(lambda: self.state()['drawn'] == COUNT)
            QTest.qWait(200)
            place = json.loads(self.js(look))[4]
            self.assertEqual(json.loads(self.js(click + look)), ['Rendering with mmdr…', 0, 'R', True, place])
            self.wait(lambda: self.js('[...diagramRequests.keys()].length') == 2)
            self.js(ANSWER)
            self.wait(lambda: json.loads(self.js(look))[:4] == ['', 1, 'R', False])
            # Both pictures are there now: no message in between.
            for letter in 'JRJ':
                self.js("""window.messages = 0; new MutationObserver(() => {
  window.messages += document.querySelectorAll('.mermaid-shell .diagram-loading').length;
}).observe(document.querySelector('.mermaid-shell .diagram-canvas'), { childList: true }); 1""")
                self.js(click + '1')
                self.wait(lambda: json.loads(self.js(look))[:4] == ['', 1, letter, False])
                self.assertEqual(self.js('window.messages'), 0)
            # The official Mermaid draws in the page, which is painted first.
            self.js('drawnDiagrams.clear(); ' + HELD)
            self.js(click + '1')
            self.js(ANSWER)
            self.js('diagramRequests.clear(); 1')
            self.wait(lambda: json.loads(self.js(look))[:4] == ['', 1, 'R', False])
            self.assertEqual(json.loads(self.js(click + look))[:4], ['Rendering with Mermaid…', 0, 'J', True])
            self.js('release(); 1')
            self.wait(lambda: json.loads(self.js(look))[:4] == ['', 1, 'J', False])

    def test_a_pdf_has_all_diagrams(self):
        with self.page():
            self.js(HELD)
            self.apply()
            self.js("window.pdfs = 0; preparePdfHtmlSnapshot = () => { window.pdfs = document.querySelectorAll('.diagram-canvas svg').length; return ''; }; createPdfFromPreview(); 1")
            QTest.qWait(300)
            self.assertEqual(self.js('window.pdfs'), 0)
            self.js('release(); 1')
            self.wait(lambda: self.state()['drawn'] == COUNT)
            self.js(ANSWER)
            self.wait(lambda: self.js('window.pdfs') == COUNT + 1)

    def test_search_leaves_labels_alone(self):
        with self.page():
            self.apply()
            self.wait(lambda: self.state()['drawn'] == COUNT)
            found = self.js("""applySearchState({ query: 'words', terms: [{ text: 'words', caseSensitive: false }], nearTermGroups: [] });
JSON.stringify([document.querySelectorAll('[data-mdexplore-search-mark]').length, document.querySelectorAll('svg [data-mdexplore-search-mark]').length])""")
            self.assertEqual(json.loads(found), [1, 0])


if __name__ == '__main__':
    unittest.main()
