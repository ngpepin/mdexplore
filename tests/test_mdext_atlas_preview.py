"""Run with xvfb-run -a .venv/bin/python -m unittest tests.test_mdext_atlas_preview.

Exercises mdExt's real webview scripts and PDF helper, with only VS Code IPC
stubbed. Set MDEXPLORE_ATLAS_ARTIFACTS to retain the PDF and preview images.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

os.environ.setdefault('QTWEBENGINE_CHROMIUM_FLAGS', '--disable-gpu --no-sandbox')
from PySide6.QtCore import QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView
from PIL import Image
from pypdf import PdfReader
from tests.test_atlas_preview import upload_image_pages

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'issues/Rendering-incl-ATLAS'
DOCUMENTS = ('2026-12-03 Drug Absorption Half Lives.md',
             '2026-12-03 Structural Analogies of Memory Leaks.md',
             '2026-12-02 Identify Maya Glyphs.md')


class MdextAtlasPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def js(self, script):
        result = []
        self.view.page().runJavaScript(script, result.append)
        self.wait(lambda: bool(result), 10)
        return result[0]

    def wait(self, predicate, seconds=45):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            QTest.qWait(30)
            if predicate():
                return
        self.fail('Timed out waiting for webview/PDF snapshot')

    def test_reported_charts_print_and_restore(self):
        with tempfile.TemporaryDirectory(prefix='mdext-atlas-') as folder:
            root = Path(folder)
            self.view = QWebEngineView()
            self.view.resize(1050, 1100)
            self.view.show()
            try:
                for name in DOCUMENTS:
                    with self.subTest(document=name):
                        maya = 'Maya' in name
                        source = FIXTURES / name
                        html = root / 'webview.html'
                        subprocess.run(['node', str(ROOT / 'mdext/test/integration/atlasWebview.js'), str(html), str(source)], check=True, capture_output=True, timeout=30)
                        self.view.load(QUrl.fromLocalFile(str(html)))
                        self.wait(lambda: self.js('typeof applyRender === "function" && !!window.MathJax.typesetPromise'))
                        message = Path(str(html) + '.json').read_text()
                        self.js('window.mdextReady=false;applyRender(' + message + ').then(()=>window.mdextReady=true)')
                        self.wait(lambda: self.js('window.mdextReady && document.querySelector(".atlas-card img")?.naturalWidth>0'))
                        probe = 'JSON.stringify({width:document.querySelector(".atlas-card img").getBoundingClientRect().width,height:document.querySelector(".atlas-card img").getBoundingClientRect().height,tables:document.querySelectorAll("table").length})'
                        before = json.loads(self.js(probe))
                        self.assertGreater(before['height'], 60 if maya else 200)
                        self.assertEqual(before['tables'], 10 if 'Drug' in name else 1)
                        if maya:
                            upload_probe = 'JSON.stringify({height:document.querySelector(".mdext-callout img").getBoundingClientRect().height,width:document.querySelector(".mdext-callout img").getBoundingClientRect().width})'
                            upload_before = json.loads(self.js(upload_probe))
                            self.assertLessEqual(upload_before['height'], 720)
                            self.assertGreater(upload_before['height'], 350)
                            self.assertAlmostEqual(upload_before['width']/upload_before['height'], 788/1536, delta=.01)
                            self.assertEqual(self.js('document.querySelectorAll(".atlas-grid-item").length'), 6)
                            self.assertEqual(self.js('getComputedStyle(document.querySelector(".atlas-grid")).display'), 'grid')
                        self.js('document.querySelector(".atlas-card").scrollIntoView({block:"center",behavior:"instant"})')
                        QTest.qWait(100)
                        preview = root / (source.stem + '.png')
                        self.view.grab().save(str(preview))
                        self.js('window.pdfSnapshot=null;createPdfFromPreview()')
                        self.wait(lambda: self.js('!!window.pdfSnapshot && !document.getElementById("pdf-button").disabled'))
                        snapshot = root / 'snapshot.html'
                        snapshot.write_text(self.js('window.pdfSnapshot'))
                        after = json.loads(self.js(probe))
                        self.assertAlmostEqual(before['width'], after['width'], delta=1)
                        self.assertAlmostEqual(before['height'], after['height'], delta=1)
                        if maya:
                            upload_after = json.loads(self.js(upload_probe))
                            self.assertAlmostEqual(upload_before['height'], upload_after['height'], delta=1)
                            self.assertAlmostEqual(upload_before['width'], upload_after['width'], delta=1)
                        pdf = root / (source.stem + '.pdf')
                        subprocess.run([sys.executable, str(ROOT / 'mdext/python/pdf_export.py'), '--html', str(snapshot), '--output', str(pdf)], check=True, capture_output=True, timeout=90)
                        reader = PdfReader(pdf)
                        pages = [p.extract_text() for p in reader.pages]
                        self.assertNotIn('{#each', '\n'.join(pages))
                        self.assertIn('2 bars, 2 dots' if maya else ('Pregabalin' if 'Drug' in name else 'Lysosomal enzymes'), '\n'.join(pages))
                        label = '2 bars, 2 dots' if maya else ('Hours into elimination' if 'Drug' in name else 'Healthy reclamation')
                        chart_page = next(i + 1 for i, text in enumerate(pages) if label in text)
                        if maya:
                            self.assertEqual(len(upload_image_pages(reader)), 1)
                            self.assertLessEqual(len(pages), 4)
                            for caption in ('3 bars, 2 dots', '2 bars, 1 dots', '2 bars, 0 dots', '2 bars, 3 dots', '3 bars, 1 dots'):
                                self.assertIn(caption, pages[chart_page - 1])
                        if 'Drug' in name:
                            self.assertIn('This simplified model', pages[chart_page - 1], 'Card caption should fit on chart page')
                        if not maya and shutil.which('pdftoppm'):
                            raster = root / 'printed-chart'
                            subprocess.run(['pdftoppm', '-f', str(chart_page), '-l', str(chart_page), '-scale-to', '1400', '-png', '-singlefile', str(pdf), str(raster)], check=True, capture_output=True, timeout=30)
                            with Image.open(raster.with_suffix('.png')) as image:
                                colorful = sum(max(pixel) - min(pixel) > 65 for pixel in image.convert('RGB').getdata())
                            self.assertGreater(colorful, 3000, 'Chart missing from printed PDF')
                        destination = os.environ.get('MDEXPLORE_ATLAS_ARTIFACTS')
                        if destination:
                            target = Path(destination)
                            target.mkdir(parents=True, exist_ok=True)
                            for artifact in (pdf, preview):
                                shutil.copy2(artifact, target / artifact.name)
            finally:
                self.view.close()


if __name__ == '__main__':
    unittest.main()
