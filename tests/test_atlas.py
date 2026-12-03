"""Real export fixtures plus bounded, inert ATLAS recovery regressions."""
import base64
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mdexplore
from mdexplore_app.atlas import AtlasError, expand, expression, render_atlas_cards

FIXTURES = Path(__file__).resolve().parents[1] / 'issues/Rendering-incl-ATLAS'


class AtlasTests(unittest.TestCase):
    def test_supplied_exports_keep_charts_text_and_all_tables_on_both_engines(self):
        for engine in ('cmark', 'markdown-it'):
            with patch.dict('os.environ', {'MDEXPLORE_MARKDOWN_ENGINE': engine}):
                renderer = mdexplore.MarkdownRenderer()
            for path in (p for p in FIXTURES.glob('*.md') if 'Ottawa' not in p.name):
                with self.subTest(engine=engine, document=path.name):
                    source = path.read_text()
                    rendered = renderer.render_document(source, path.stem)
                    body = rendered.split('<main>')[1].split('</main>')[0]
                    self.assertEqual(body.count('class="atlas-card"'), 1)
                    maya = 'Maya' in path.name
                    self.assertEqual(body.count('class="mdexplore-embedded-svg"'), 6 if maya else 1)
                    self.assertNotIn('mdexplore-svg-error', body)
                    self.assertNotIn('{#each', body)
                    self.assertNotIn('DIL.useState', body)
                    self.assertNotIn('Cite refs', body)
                    self.assertEqual(body.count('<table'), 10 if 'Drug' in path.name else 1)
                    uri = re.search(r'src="(data:image/svg\+xml;base64,[^"]+)"', body)[1]
                    svg = ET.fromstring(base64.b64decode(uri.split(',', 1)[1]))
                    self.assertEqual(svg.tag, '{http://www.w3.org/2000/svg}svg')
                    if maya:
                        self.assertIn('grid-template-columns:repeat(3,minmax(0,1fr))', body)
                        uris = re.findall(r'src="data:image/svg\+xml;base64,([^"]+)"', body)
                        for n, data in zip((12, 17, 11, 10, 13, 16), uris, strict=True):
                            numeral = ET.fromstring(base64.b64decode(data))
                            self.assertEqual(len(numeral.findall('{*}rect')), n // 5)
                            self.assertEqual(len(numeral.findall('{*}circle')), n % 5)
                            self.assertEqual(numeral.get('width'), '90px')
                            self.assertIn(f'{n // 5} bars, {n % 5} dots', body)
                    elif 'Drug' in path.name:
                        paths = svg.findall('{*}path')
                        self.assertEqual(len(paths), 3)
                        self.assertEqual(paths[0].get('d').count('L'), 96)
                        self.assertIn('M39.0,20.0', paths[0].get('d'))
                        endpoint = float(paths[0].get('d').split(',')[-1])
                        self.assertAlmostEqual(endpoint, 185 - 165 * .5 ** (48 / 6.3))
                        for percent in ('41.5%', '47.7%', '54.0%'):
                            self.assertIn(percent, body)
                        self.assertIn('Initial state: 8', body)
                    else:
                        self.assertEqual(len(svg.findall('{*}line')), 6)
                        self.assertEqual(svg.find('{*}path').get('stroke-width'), '1.2')
                        self.assertIn('Healthy reclamation', body)
                        self.assertIn('Incomplete reclamation', body)

    def test_card_recovery_preserves_source_line_mapping_and_fences(self):
        source = '<card gap={2}>\n<caption>Hello **world**</caption>\n</card>\n'
        renderer = mdexplore.MarkdownRenderer()
        convert = lambda text: render_atlas_cards(text, lambda svg: svg, renderer._md.renderInline)
        normalized = convert(source)
        self.assertEqual(source.count('\n'), normalized.count('\n'))
        self.assertIn('data-md-line-start="0" data-md-line-end="3"', normalized)
        self.assertIn('<strong>world</strong>', normalized)
        for fence in ('```html', '~~~~text'):
            fenced = fence + '\n' + source + fence[:3 if fence[0] == '`' else 4] + '\n'
            self.assertEqual(convert(fenced), fenced)

    def test_unknown_and_executable_expressions_fail_closed(self):
        for source in ('window.location', '__import__("os")', 'Math.pow(2, 10000000)',
                       '"x" * 10000000', '[x for x in [1]]', '({}).__class__',
                       'fetch("https://example.com")', '1/0', '1%0',
                       'Array.from({length:257})', 'Array.from({length:-1})',
                       'Array.from({length:2.5})', 'Array.from({length:true})',
                       'Math.floor("2")', 'Math.floor(1,2)'):
            with self.subTest(expression=source), self.assertRaises((AtlasError, ValueError)):
                expression(source, {})
        source = '<card>\n<text>{alert(1)}</text>\n</card>\n'
        self.assertEqual(render_atlas_cards(source, str, str), source)
        with self.assertRaises(AtlasError):
            expand('{#each Array.from({length:999999},(_,i)=>`x`).join(" ") as n}{n}{/each}')

    def test_counted_repetition_and_javascript_remainder(self):
        self.assertEqual(expression('Math.floor(-13/5)', {}), -3)
        self.assertEqual(expression('-13%5', {}), -3)
        self.assertEqual(expression('13%-5', {}), 3)
        self.assertEqual(expression('Array.from({length:n%5})', {'n': 12}), [None, None])
        self.assertEqual(expand('{#each Array.from({length:0}) as _,i}{i}{/each}'), '')

    def test_labels_are_data_and_svg_camelcase_is_normalized_without_loops(self):
        self.assertEqual(expression('[{name:"true: x || y"}]', {}), [{'name': 'true: x || y'}])
        self.assertEqual(expand('<text>{label}</text>', {'label': '<script>&'}), '<text>&lt;script&gt;&amp;</text>')
        cleaned, error = mdexplore.MarkdownRenderer._sanitize_embedded_svg_markup(
            '<svg viewBox="0 0 340 100"><path strokeWidth="2" strokeLinejoin="round" strokeLinecap="round"/></svg>')
        self.assertIsNone(error)
        self.assertIn('stroke-width="2"', cleaned)
        self.assertIn('stroke-linejoin="round"', cleaned)
        self.assertIn('stroke-linecap="round"', cleaned)


if __name__ == '__main__':
    unittest.main()
