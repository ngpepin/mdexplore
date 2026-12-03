"""Python Qt preview -> real PDF -> restored preview, using the reported exports.

Run under xvfb-run. Set MDEXPLORE_ATLAS_ARTIFACTS to retain reviewable results.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

os.environ.setdefault('QTWEBENGINE_CHROMIUM_FLAGS', '--disable-gpu --no-sandbox')
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from PIL import Image
from pypdf import PdfReader

import mdexplore
from tests.test_atlas import FIXTURES


def upload_image_pages(reader):
    """Count actual page draws of the Maya upload, not shared image resources."""
    pages = []
    for number, page in enumerate(reader.pages, 1):
        objects = page['/Resources'].get('/XObject', {})
        for operands, operator in page.get_contents().operations:
            if operator != b'Do' or operands[0] not in objects:
                continue
            image = objects[operands[0]].get_object()
            if image.get('/Width') == 788 and image.get('/Height') == 1536:
                pages.append(number)
    return pages


class AtlasPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, predicate, seconds=60):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            if predicate():
                return
            QTest.qWait(50)
        self.fail('Timed out waiting for Qt preview/PDF')

    def js(self, script):
        result = []
        loop = QEventLoop()
        self.window.preview.page().runJavaScript(script, lambda value: (result.append(value), loop.quit()))
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        self.assertTrue(result, 'JavaScript timed out')
        return result[0]

    def test_reported_charts_print_and_restore(self):
        with tempfile.TemporaryDirectory(prefix='atlas-preview-') as folder:
            root = Path(folder)
            self.window = mdexplore.MdExploreWindow(root, mdexplore._build_markdown_icon(), root / 'config.json', gpu_context_available=False)
            self.window.resize(1400, 1100)
            self.window.show()
            try:
                for source in (p for p in FIXTURES.glob('*.md') if 'Ottawa' not in p.name):
                    with self.subTest(document=source.name):
                        maya = 'Maya' in source.name
                        path = root / source.name
                        shutil.copy2(source, path)
                        self.window._load_preview(path)
                        self.wait(lambda: not self.window._preview_load_in_progress)
                        self.wait(lambda: self.js('!!document.querySelector(".atlas-card img") && document.querySelector(".atlas-card img").naturalWidth > 0'))
                        QTest.qWait(500)
                        probe = 'JSON.stringify({width:document.querySelector(".atlas-card img").getBoundingClientRect().width,style:document.querySelector(".atlas-card img").getAttribute("style"),tables:document.querySelectorAll("table").length})'
                        before = json.loads(self.js(probe))
                        self.assertGreater(before['width'], 70 if maya else 200)
                        self.assertEqual(before['tables'], 10 if 'Drug' in path.name else 1)
                        if maya:
                            upload_probe = 'JSON.stringify({height:document.querySelector(".mdexplore-callout img").getBoundingClientRect().height,width:document.querySelector(".mdexplore-callout img").getBoundingClientRect().width})'
                            upload_before = json.loads(self.js(upload_probe))
                            self.assertLessEqual(upload_before['height'], 720)
                            self.assertGreater(upload_before['height'], 350)
                            self.assertAlmostEqual(upload_before['width']/upload_before['height'], 788/1536, delta=.01)
                            self.assertEqual(self.js('document.querySelectorAll(".atlas-grid-item").length'), 6)
                            self.assertEqual(self.js('getComputedStyle(document.querySelector(".atlas-grid")).display'), 'grid')
                            self.js('document.querySelector(".mdexplore-callout").scrollIntoView({block:"center"})')
                            QTest.qWait(100)
                            self.window.preview.grab().save(str(root / 'Maya-upload-preview.png'))
                        self.js('document.querySelector(".atlas-card").scrollIntoView({block:"center"})')
                        QTest.qWait(100)
                        self.window.preview.grab().save(str(path.with_suffix('.png')))
                        self.window._export_current_preview_pdf()
                        self.wait(lambda: not self.window._pdf_export_in_progress, 120)
                        QTest.qWait(500)
                        after = json.loads(self.js(probe))
                        self.assertAlmostEqual(before['width'], after['width'], delta=1)
                        self.assertEqual(before['style'] or '', after['style'] or '')
                        if maya:
                            upload_after = json.loads(self.js(upload_probe))
                            self.assertAlmostEqual(upload_before['height'], upload_after['height'], delta=1)
                            self.assertAlmostEqual(upload_before['width'], upload_after['width'], delta=1)
                        pdf = path.with_suffix('.pdf')
                        reader = PdfReader(pdf)
                        pages = [page.extract_text() for page in reader.pages]
                        all_text = '\n'.join(pages)
                        self.assertNotIn('{#each', all_text)
                        self.assertIn('2 bars, 2 dots' if maya else ('Pregabalin' if 'Drug' in path.name else 'Lysosomal enzymes'), all_text)
                        label = '2 bars, 2 dots' if maya else ('Percentage remaining' if 'Drug' in path.name else 'Healthy reclamation')
                        page_number = next(i + 1 for i, text in enumerate(pages) if label in text)
                        if maya:
                            self.assertEqual(len(upload_image_pages(reader)), 1, 'Upload must appear whole on one PDF page')
                            self.assertLessEqual(len(pages), 4)
                            for caption in ('3 bars, 2 dots', '2 bars, 1 dots', '2 bars, 0 dots', '2 bars, 3 dots', '3 bars, 1 dots'):
                                self.assertIn(caption, pages[page_number - 1])
                        # DOM success alone missed the original blank-chart print bug.
                        # Inspect the actual rasterized PDF for thousands of colored
                        # curve pixels, independent of whether Qt emits vectors/images.
                        if not maya and shutil.which('pdftoppm'):
                            image_path = root / 'printed-chart'
                            subprocess.run(['pdftoppm', '-f', str(page_number), '-l', str(page_number), '-scale-to', '1400', '-png', '-singlefile', str(pdf), str(image_path)], check=True, capture_output=True)
                            with Image.open(image_path.with_suffix('.png')) as image:
                                colorful = sum(max(pixel) - min(pixel) > 65 for pixel in image.convert('RGB').getdata())
                            self.assertGreater(colorful, 3000, 'Chart disappeared from printed PDF')
                        destination = os.environ.get('MDEXPLORE_ATLAS_ARTIFACTS')
                        if destination:
                            target = Path(destination)
                            target.mkdir(parents=True, exist_ok=True)
                            for suffix in ('.pdf', '.png'):
                                shutil.copy2(path.with_suffix(suffix), target / path.with_suffix(suffix).name)
                            if maya:
                                shutil.copy2(root / 'Maya-upload-preview.png', target / 'Maya-upload-preview.png')
            finally:
                self.window.close()
                QTest.qWait(150)


if __name__ == '__main__':
    unittest.main()
