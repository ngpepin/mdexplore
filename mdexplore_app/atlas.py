"""Static recovery of exported ATLAS cards. Never executes JavaScript.

Only bounded literal data, arithmetic, loops and the small expression vocabulary
below are accepted. An unsupported card is left intact for the ordinary fallback.
The output represents initial state; it is not a live ATLAS application.
"""
from __future__ import annotations

import ast
import html
import math
import operator
import re
from collections.abc import Callable


class AtlasError(ValueError):
    pass


def _bounded(value):
    if isinstance(value, (int, float)) and (not math.isfinite(value) or abs(value) > 1e9):
        raise AtlasError('Numeric limit')
    if isinstance(value, (str, list, dict)) and len(value) > 20000:
        raise AtlasError('Value limit')
    return value


def _braced(source: str, start: int) -> tuple[str, int]:
    depth, quote, escaped = 1, '', False
    for pos in range(start + 1, len(source)):
        char = source[pos]
        if quote:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                quote = ''
        elif char in '\'"`':
            quote = char
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if not depth:
                return source[start + 1:pos], pos + 1
    raise AtlasError('Unclosed expression')


def expression(source: str, values: dict, depth: int = 0):
    if depth > 24 or len(source) > 10000:
        raise AtlasError('Expression limit')
    source = source.strip()
    # Counted, callback-free repetition used by bar/dot and similar diagrams.
    repeat = re.fullmatch(r'Array\.from\(\{\s*length\s*:\s*(.+)\s*\}\)', source)
    if repeat:
        count = expression(repeat[1], values, depth + 1)
        if type(count) not in (int, float) or not 0 <= count <= 256 or int(count) != count:
            raise AtlasError('Repeat limit')
        return [None] * int(count)
    # A single, explicit vector path generator; no general callbacks or calls.
    array = re.fullmatch(r'Array\.from\(\{length:(\d+)\},\((\w+),(\w+)\)=>\s*(`.*`)\)\.join\(" "\)', source)
    if array:
        count = int(array[1])
        if count > 256:
            raise AtlasError('Path limit')
        return ' '.join(str(expression(array[4], {**values, array[3]: i}, depth + 1)) for i in range(count))
    fixed = re.fullmatch(r'\((.+)\)\.toFixed\(([0-6])\)', source)
    if fixed:
        return format(float(expression(fixed[1], values, depth + 1)), f'.{fixed[2]}f')
    if source.startswith('`') and source.endswith('`'):
        source = source[1:-1]
        result, pos = '', 0
        while pos < len(source):
            start = source.find('${', pos)
            if start < 0:
                return _bounded(result + source[pos:])
            inner, end = _braced(source, start + 1)
            result += source[pos:start] + str(expression(inner, values, depth + 1))
            pos = end
        return _bounded(result)
    choice = re.fullmatch(r'(.+?)\?([^?:]+):([^?:]+)', source)
    if choice:
        condition = expression(choice[1], values, depth + 1)
        return expression(choice[2] if condition else choice[3], values, depth + 1)
    # Tokenize replacements so quoted labels remain byte-for-byte data.
    token = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b[A-Za-z_]\w*\b|===|\|\||&&')
    def translate(match):
        word = match[0]
        if word[0] in '\'"':
            return word
        if re.match(r'\s*:', source[match.end():]) and word not in ('True', 'False'):
            return repr(word)
        return {'===': '==', '||': ' or ', '&&': ' and ', 'true': 'True', 'false': 'False', 'null': 'None'}.get(word, word)
    try:
        tree = ast.parse(token.sub(translate, source), mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise AtlasError('Expression node limit')
        def read(node, level=0):
            if level > 32:
                raise AtlasError('Expression depth limit')
            sub = lambda item: read(item, level + 1)
            if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
                return _bounded(node.value)
            if isinstance(node, ast.Name) and node.id in values:
                return values[node.id]
            if isinstance(node, ast.List) and len(node.elts) <= 256:
                return [sub(item) for item in node.elts]
            if isinstance(node, ast.Dict) and len(node.keys) <= 32:
                return dict(zip(map(sub, node.keys), map(sub, node.values)))
            if isinstance(node, ast.Attribute):
                parent = sub(node.value)
                if type(parent) is dict and node.attr in parent:
                    return parent[node.attr]
            if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
                value = sub(node.operand)
                if type(value) in (int, float):
                    return -value if isinstance(node.op, ast.USub) else value
            # JS remainder has the dividend's sign (unlike Python modulo).
            ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
                   ast.Mod: lambda a, b: a - math.trunc(a / b) * b}
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                left, right = sub(node.left), sub(node.right)
                if type(left) in (int, float) and type(right) in (int, float):
                    return _bounded(ops[type(node.op)](left, right))
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                ops = {ast.Eq: operator.eq, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
                if type(node.ops[0]) in ops:
                    return ops[type(node.ops[0])](sub(node.left), sub(node.comparators[0]))
            if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.Or, ast.And)):
                return (any if isinstance(node.op, ast.Or) else all)(sub(item) for item in node.values)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'Math' and node.func.attr == 'pow' and len(node.args) == 2 and not node.keywords:
                a, b = map(sub, node.args)
                if type(a) in (int, float) and type(b) in (int, float) and abs(b) <= 1024:
                    return _bounded(math.pow(a, b))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'Math' and node.func.attr == 'floor' and len(node.args) == 1 and not node.keywords:
                value = sub(node.args[0])
                if type(value) in (int, float):
                    return _bounded(math.floor(value))
            raise AtlasError('Unsupported expression')
        return read(tree.body)
    except (SyntaxError, TypeError, KeyError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        raise AtlasError('Invalid expression') from exc


def expand(source: str, values: dict | None = None, depth: int = 0) -> str:
    """Expand bounded data templates to static XML, escaping interpolated values."""
    if depth > 8 or len(source) > 100000:
        raise AtlasError('Template limit')
    values = dict(values or {})
    output, pos = '', 0
    while pos < len(source):
        start = source.find('{', pos)
        if start < 0:
            output += source[pos:]
            break
        output += source[pos:start]
        inner, end = _braced(source, start)
        loop = re.fullmatch(r'#each\s+(.+)\s+as\s+(\w+)(?:\s*,\s*(\w+))?', inner, re.S)
        if loop:
            nesting, cursor = 1, end
            while nesting:
                marker = re.search(r'\{#each\b|\{/each\}', source[cursor:])
                if not marker:
                    raise AtlasError('Unclosed loop')
                close = cursor + marker.start()
                nesting += 1 if marker[0].startswith('{#') else -1
                cursor += marker.end()
            items = expression(loop[1], values)
            if not isinstance(items, list) or len(items) > 256:
                raise AtlasError('Loop limit')
            for index, item in enumerate(items):
                scope = {**values, loop[2]: item}
                if loop[3]:
                    scope[loop[3]] = index
                output += expand(source[end:close], scope, depth + 1)
                if len(output) > 200000:
                    raise AtlasError('Output limit')
            pos = cursor
            continue
        state = re.fullmatch(r'@body\s+const\s+\[(\w+),\s*\w+\]\s*=\s*DIL\.useState\((.+)\)\s*;?', inner)
        if state:
            values[state[1]] = expression(state[2], values)
        else:
            # Event callbacks are deliberately discarded, never evaluated.
            event = re.search(r'\s+on[A-Z]\w*=\s*$', output)
            if event:
                output = output[:event.start()]
            else:
                value = html.escape(str(expression(inner, values)), quote=True)
                output += '"' + value + '"' if output.endswith('=') else value
        if len(output) > 200000:
            raise AtlasError('Output limit')
        pos = end
    return output


SVG_ATTRIBUTES = {
    'fillOpacity': 'fill-opacity', 'strokeOpacity': 'stroke-opacity',
    'strokeWidth': 'stroke-width', 'strokeDasharray': 'stroke-dasharray',
    'strokeLinecap': 'stroke-linecap', 'strokeLinejoin': 'stroke-linejoin',
    'textAnchor': 'text-anchor', 'fontSize': 'font-size', 'fontWeight': 'font-weight',
    'dominantBaseline': 'dominant-baseline', 'clipPath': 'clip-path',
}


def normalize_svg_attributes(source: str) -> str:
    return re.sub(r'\b(' + '|'.join(SVG_ATTRIBUTES) + r')(?=\s*=)', lambda m: SVG_ATTRIBUTES[m[0]], source)


def _card(source: str, svg: Callable[[str], str], inline: Callable[[str], str]) -> str:
    expanded = expand(source)
    svgs = []
    def image(match):
        svgs.append(svg(normalize_svg_attributes(match[0])))
        return f'ATLASGRAPHIC{len(svgs)-1}END'
    expanded = re.sub(r'<svg\b[\s\S]*?</svg\s*>', image, expanded)
    tags = {'card': 'section', 'row': 'div', 'box': 'div', 'grid': 'div', 'grid-item': 'div', 'caption': 'div', 'text': 'span', 'title': 'strong'}
    stack = []
    def tag(match):
        close, name, raw, selfclose = match.groups()
        if name not in {*tags, 'divider', 'spacer', 'slider'}:
            raise AtlasError('Unsupported component')
        if close:
            if not stack or stack.pop() != name:
                raise AtlasError('Unbalanced component')
            return f'</{tags[name]}>'
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', raw))
        styles = []
        if name == 'divider':
            return '<hr>'
        if name == 'spacer':
            return '<span style="flex:1"></span>'
        if name == 'slider':
            value = attrs.get('value', '')
            minimum, maximum, current = (float(attrs.get(key, default)) for key, default in [('min', '0'), ('max', '100'), ('value', '0')])
            if not all(math.isfinite(v) for v in (minimum, maximum, current)) or maximum <= minimum:
                raise AtlasError('Invalid slider bounds')
            position = max(0, min(100, 100 * (current - minimum) / (maximum - minimum)))
            marks = ast.literal_eval(html.unescape(attrs.get('marks', '[]')))
            if not isinstance(marks, list) or len(marks) > 32:
                raise AtlasError('Invalid slider marks')
            labels = ''.join('<span>' + html.escape(str(mark['label'])) + '</span>' for mark in marks if isinstance(mark, dict) and 'label' in mark)
            return ('<div class="atlas-slider" role="img" aria-label="Saved slider value: ' + html.escape(value) + '">'
                    '<div class="atlas-slider-track"><span style="left:' + str(position) + '%"></span></div>'
                    '<div class="atlas-slider-marks">' + labels + '</div></div>'
                    '<div class="atlas-static-state">Initial state: ' + html.escape(value) + ' (static export)</div>')
        if name in ('card', 'box', 'row', 'grid'):
            if name == 'grid':
                columns = attrs.get('columns', '1')
                if not re.fullmatch(r'[1-6]', columns):
                    raise AtlasError('Grid column limit')
                styles += ['display:grid', f'grid-template-columns:repeat({columns},minmax(0,1fr))']
            else:
                styles += ['display:flex', 'flex-direction:' + ('row' if name == 'row' else 'column')]
            if 'gap' in attrs and re.fullmatch(r'\d{1,2}', attrs['gap']):
                styles.append('gap:' + str(int(attrs['gap']) * 4) + 'px')
        for key, prop in [('width', 'width'), ('height', 'height'), ('size', 'width')]:
            val = attrs.get(key, '')
            if re.fullmatch(r'\d+(?:\.\d+)?(?:px|%)?', val):
                styles.append(prop + ':' + val + ('' if val.endswith(('px', '%')) else 'px'))
                if key == 'size':
                    styles.append('height:' + val)
        color = attrs.get('background', '')
        if re.fullmatch(r'#[\da-fA-F]{3,8}', color):
            styles.append('background:' + color)
        elif color == 'surface-tertiary':
            styles.append('background:#e3e5e8')
        if attrs.get('radius') == 'full':
            styles.append('border-radius:999px')
        if attrs.get('align') == 'center':
            styles.append('align-items:center')
        if attrs.get('justify') == 'center':
            styles.append('justify-content:center')
        if attrs.get('wrap') == 'wrap':
            styles.append('flex-wrap:wrap')
        markup = f'<{tags[name]} class="atlas-{name}" style="{";".join(styles)}">'
        if selfclose:
            return markup + f'</{tags[name]}>'
        stack.append(name)
        return markup
    pieces = re.split(r'(</?[A-Za-z][^>]*>)', expanded)
    output = ''
    for piece in pieces:
        if piece.startswith('<'):
            match = re.fullmatch(r'<(/?)([\w-]+)\b([^>]*?)(/?)>', piece)
            if not match:
                raise AtlasError('Invalid tag')
            output += tag(match)
        else:
            output += inline(piece.strip()) if piece.strip() else ' '
    if stack:
        raise AtlasError('Unclosed component')
    for index, graphic in enumerate(svgs):
        output = output.replace(f'ATLASGRAPHIC{index}END', graphic)
    return output.replace('\n', ' ')


def render_atlas_cards(source: str, svg: Callable[[str], str], inline: Callable[[str], str]) -> str:
    """Recognize complete standalone cards outside code; preserve source lines."""
    lines = source.splitlines(keepends=True)
    index, fence = 0, None
    while index < len(lines):
        mark = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', lines[index])
        if mark:
            if fence is None:
                fence = mark[1]
            elif mark[1][0] == fence[0] and len(mark[1]) >= len(fence) and not mark[2].strip():
                fence = None
        if fence is None and re.match(r'^ {0,3}<card\b', lines[index]):
            end = index
            while end < len(lines) and end - index < 500 and '</card>' not in lines[end]:
                end += 1
            if end < len(lines) and '</card>' in lines[end]:
                original = ''.join(lines[index:end + 1])
                try:
                    rendered = _card(original, svg, inline)
                except (AtlasError, ValueError, TypeError, RecursionError):
                    pass
                else:
                    rendered = rendered.replace('<section ', f'<section data-md-line-start="{index}" data-md-line-end="{end + 1}" ', 1)
                    lines[index] = rendered + ('\n' if lines[index].endswith('\n') else '')
                    for pos in range(index + 1, end + 1):
                        lines[pos] = '\n' if lines[pos].endswith('\n') else ''
                index = end
        index += 1
    return ''.join(lines)
