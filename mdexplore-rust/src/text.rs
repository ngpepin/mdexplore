//! Fonts and shaped paragraphs.
use crate::{
    flow::Len,
    style::{Align, Chip, Family, Ink, TextStyle},
};
use parley::{
    Alignment, AlignmentOptions, FontContext, FontFamily, FontFamilyName, FontStyle, FontWeight,
    GenericFamily, InlineBox, Layout, LayoutContext, LineHeight, OverflowWrap, StyleProperty,
    TextWrapMode, VerticalAlign,
    fontique::{Blob, FontInfoOverride},
};
use std::{
    borrow::Cow,
    collections::HashMap,
    ops::Range,
    sync::{Arc, LazyLock, Mutex, RwLock},
};

pub const SANS_REGULAR: &[u8] = include_bytes!("../assets/fonts/NotoSans-Regular.ttf");
pub const SANS_BOLD: &[u8] = include_bytes!("../assets/fonts/NotoSans-Bold.ttf");
pub const SANS_ITALIC: &[u8] = include_bytes!("../assets/fonts/NotoSans-Italic.ttf");
pub const SANS_BOLD_ITALIC: &[u8] = include_bytes!("../assets/fonts/NotoSans-BoldItalic.ttf");
pub const MONO_REGULAR: &[u8] = include_bytes!("../assets/fonts/NotoSansMono-Regular.ttf");
pub const MONO_BOLD: &[u8] = include_bytes!("../assets/fonts/NotoSansMono-Bold.ttf");
pub const SYMBOLS: &[u8] = include_bytes!("../assets/fonts/DejaVuSans.ttf");
pub const NARROW: &[u8] = include_bytes!("../../assets/ui/LiberationSansNarrow-Regular.ttf");

/// Colour and decoration carried by each shaped glyph.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Paint {
    pub ink: Ink,
    pub back: Option<Ink>,
    pub chip: Chip,
    pub underline: bool,
    pub strike: bool,
    pub link: Option<u32>,
    pub field: Option<u32>,
    pub shift: f32,
    pub size: f32,
}

#[derive(Clone)]
pub struct FontEntry {
    pub data: Blob<u8>,
    pub index: u32,
    pub coords: Vec<i16>,
}

type FontKey = (u64, u32, Vec<i16>);

/// Every font used so far, addressed by a small number in display lists.
#[derive(Default)]
struct Registry {
    entries: Vec<Arc<FontEntry>>,
    ids: HashMap<FontKey, u16>,
}

static REGISTRY: LazyLock<RwLock<Registry>> = LazyLock::new(Default::default);

pub fn font(id: u16) -> Option<Arc<FontEntry>> {
    REGISTRY.read().unwrap_or_else(|e| e.into_inner()).entries.get(usize::from(id)).cloned()
}

fn intern(data: &Blob<u8>, index: u32, coords: &[i16]) -> u16 {
    let key = (data.id(), index, coords.to_vec());
    if let Some(id) = REGISTRY.read().unwrap_or_else(|e| e.into_inner()).ids.get(&key) {
        return *id;
    }
    let mut registry = REGISTRY.write().unwrap_or_else(|e| e.into_inner());
    if let Some(id) = registry.ids.get(&key) {
        return *id;
    }
    let id = registry.entries.len().min(usize::from(u16::MAX)) as u16;
    registry.entries.push(Arc::new(FontEntry { data: data.clone(), index, coords: coords.to_vec() }));
    registry.ids.insert(key, id);
    id
}

const SANS: &str = "mdx-sans";
const MONO: &str = "mdx-mono";
const FALLBACK: &str = "mdx-symbols";

/// Font discovery is slow, so it happens once; each thread works on a clone.
static BASE: LazyLock<Mutex<FontContext>> = LazyLock::new(|| {
    let mut context = FontContext::new();
    let mut add = |bytes: &'static [u8], family: &str| {
        let info = FontInfoOverride { family_name: Some(family), ..Default::default() };
        context.collection.register_fonts(Blob::new(Arc::new(bytes)), Some(info));
    };
    for bytes in [SANS_REGULAR, SANS_BOLD, SANS_ITALIC, SANS_BOLD_ITALIC] {
        add(bytes, SANS);
    }
    for bytes in [MONO_REGULAR, MONO_BOLD] {
        add(bytes, MONO);
    }
    add(SYMBOLS, FALLBACK);
    Mutex::new(context)
});

/// Width, ascent and descent of a line of text, in units of the font size.
pub fn measure(text: &str, mono: bool, bold: bool, italic: bool) -> [f32; 3] {
    let own = match (mono, bold, italic) {
        (true, false, _) => MONO_REGULAR,
        (true, true, _) => MONO_BOLD,
        (_, false, false) => SANS_REGULAR,
        (_, true, false) => SANS_BOLD,
        (_, false, true) => SANS_ITALIC,
        (_, true, true) => SANS_BOLD_ITALIC,
    };
    let fonts: Vec<_> = [own, SYMBOLS].into_iter().filter_map(|data| swash::FontRef::from_index(data, 0)).collect();
    let width = |c: char| {
        let known = fonts.iter().map(|font| (font, font.charmap().map(c))).find(|(_, glyph)| *glyph != 0);
        match known {
            Some((font, glyph)) => font.glyph_metrics(&[]).scale(1.0).advance_width(glyph),
            // Mostly ideographs and emoji, which fill a square.
            None => 1.0,
        }
    };
    let metrics = fonts[0].metrics(&[]).scale(1.0);
    [text.chars().map(width).sum(), metrics.ascent, metrics.descent]
}

pub struct Shaper {
    fonts: FontContext,
    layouts: LayoutContext<Paint>,
}

impl Default for Shaper {
    fn default() -> Self {
        Self::new()
    }
}

impl Shaper {
    pub fn new() -> Self {
        let fonts = BASE.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self { fonts, layouts: LayoutContext::new() }
    }
}

const fn named(name: &'static str) -> FontFamilyName<'static> {
    FontFamilyName::Named(Cow::Borrowed(name))
}

static SANS_STACK: [FontFamilyName<'static>; 4] = [
    named(SANS),
    named(FALLBACK),
    FontFamilyName::Generic(GenericFamily::SansSerif),
    FontFamilyName::Generic(GenericFamily::Emoji),
];
static MONO_STACK: [FontFamilyName<'static>; 4] = [
    named(MONO),
    named(FALLBACK),
    FontFamilyName::Generic(GenericFamily::Monospace),
    FontFamilyName::Generic(GenericFamily::Emoji),
];
static SERIF_STACK: [FontFamilyName<'static>; 4] = [
    FontFamilyName::Generic(GenericFamily::Serif),
    named(SANS),
    named(FALLBACK),
    FontFamilyName::Generic(GenericFamily::Emoji),
];

fn family(family: Family) -> FontFamily<'static> {
    FontFamily::List(Cow::Borrowed(match family {
        Family::Sans => &SANS_STACK,
        Family::Mono => &MONO_STACK,
        Family::Serif => &SERIF_STACK,
    }))
}

static EMOJI_STACK: [FontFamilyName<'static>; 4] = [
    FontFamilyName::Generic(GenericFamily::Emoji),
    named(FALLBACK),
    named(SANS),
    FontFamilyName::Generic(GenericFamily::SansSerif),
];
static SYMBOL_STACK: [FontFamilyName<'static>; 3] =
    [named(FALLBACK), named(SANS), FontFamilyName::Generic(GenericFamily::SansSerif)];

/// Characters shown in colour unless a variation selector says otherwise
/// (`Emoji_Presentation` in Unicode).
#[rustfmt::skip]
const EMOJI: &[(u32, u32)] = &[
    (0x231a, 0x231b), (0x23e9, 0x23ec), (0x23f0, 0x23f0), (0x23f3, 0x23f3), (0x25fd, 0x25fe), (0x2614, 0x2615),
    (0x2648, 0x2653), (0x267f, 0x267f), (0x2693, 0x2693), (0x26a1, 0x26a1), (0x26aa, 0x26ab), (0x26bd, 0x26be),
    (0x26c4, 0x26c5), (0x26ce, 0x26ce), (0x26d4, 0x26d4), (0x26ea, 0x26ea), (0x26f2, 0x26f3), (0x26f5, 0x26f5),
    (0x26fa, 0x26fa), (0x26fd, 0x26fd), (0x2705, 0x2705), (0x270a, 0x270b), (0x2728, 0x2728), (0x274c, 0x274c),
    (0x274e, 0x274e), (0x2753, 0x2755), (0x2757, 0x2757), (0x2795, 0x2797), (0x27b0, 0x27b0), (0x27bf, 0x27bf),
    (0x2b1b, 0x2b1c), (0x2b50, 0x2b50), (0x2b55, 0x2b55), (0x1f004, 0x1f004), (0x1f0cf, 0x1f0cf), (0x1f18e, 0x1f18e),
    (0x1f191, 0x1f19a), (0x1f1e6, 0x1f1ff), (0x1f201, 0x1f201), (0x1f21a, 0x1f21a), (0x1f22f, 0x1f22f),
    (0x1f232, 0x1f236), (0x1f238, 0x1f23a), (0x1f250, 0x1f251), (0x1f300, 0x1f320), (0x1f32d, 0x1f335),
    (0x1f337, 0x1f37c), (0x1f37e, 0x1f393), (0x1f3a0, 0x1f3ca), (0x1f3cf, 0x1f3d3), (0x1f3e0, 0x1f3f0),
    (0x1f3f4, 0x1f3f4), (0x1f3f8, 0x1f43e), (0x1f440, 0x1f440), (0x1f442, 0x1f4fc), (0x1f4ff, 0x1f53d),
    (0x1f54b, 0x1f54e), (0x1f550, 0x1f567), (0x1f57a, 0x1f57a), (0x1f595, 0x1f596), (0x1f5a4, 0x1f5a4),
    (0x1f5fb, 0x1f64f), (0x1f680, 0x1f6c5), (0x1f6cc, 0x1f6cc), (0x1f6d0, 0x1f6d2), (0x1f6d5, 0x1f6d7),
    (0x1f6dc, 0x1f6df), (0x1f6eb, 0x1f6ec), (0x1f6f4, 0x1f6fc), (0x1f7e0, 0x1f7eb), (0x1f7f0, 0x1f7f0),
    (0x1f90c, 0x1f93a), (0x1f93c, 0x1f945), (0x1f947, 0x1f9ff), (0x1fa70, 0x1faff),
];

/// Parts of a text that need another font than the text around them: emoji,
/// and symbols such as `≠` that would otherwise be put together from two signs.
fn faces(text: &str) -> Vec<(Range<usize>, &'static [FontFamilyName<'static>])> {
    static LACKING: LazyLock<Vec<char>> = LazyLock::new(|| {
        let maps = [SANS_REGULAR, SYMBOLS].map(|data| swash::FontRef::from_index(data, 0));
        let [Some(own), Some(symbols)] = maps else { return Vec::new() };
        ('\u{2190}'..='\u{22ff}').filter(|c| own.charmap().map(*c) == 0 && symbols.charmap().map(*c) != 0).collect()
    });
    let mut out: Vec<(Range<usize>, &'static [FontFamilyName<'static>])> = Vec::new();
    // Everything concerned, digits of keycaps included, needs three bytes.
    if !text.bytes().any(|b| b >= 0xe2) {
        return out;
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map_or('\0', |c| c.1);
    let flag = |c: char| ('\u{1f1e6}'..='\u{1f1ff}').contains(&c);
    let mut i = 0;
    while i < chars.len() {
        let (start, c) = chars[i];
        let code = c as u32;
        let listed = code >= 0x231a && EMOJI.binary_search_by(|(a, b)| {
            if *b < code { std::cmp::Ordering::Less } else if *a > code { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal }
        }).is_ok();
        let colored = match at(i + 1) {
            '\u{fe0f}' => true,
            '\u{fe0e}' => false,
            '\u{20e3}' => c.is_ascii_digit() || matches!(c, '#' | '*'),
            _ => listed,
        };
        i += 1;
        if colored {
            if flag(c) && flag(at(i)) {
                i += 1;
            }
            // Variation, skin colour, keycap, tags, and what a joiner adds.
            loop {
                match at(i) {
                    '\u{fe0f}' | '\u{20e3}' | '\u{1f3fb}'..='\u{1f3ff}' | '\u{e0020}'..='\u{e007f}' => i += 1,
                    '\u{200d}' if i + 1 < chars.len() => i += 2,
                    _ => break,
                }
            }
        }
        let stack: &'static [FontFamilyName<'static>] = if colored {
            &EMOJI_STACK
        } else if ('\u{2190}'..='\u{22ff}').contains(&c) && LACKING.binary_search(&c).is_ok() {
            &SYMBOL_STACK
        } else {
            continue;
        };
        let end = chars.get(i).map_or(text.len(), |c| c.0);
        match out.last_mut() {
            Some((range, own)) if range.end == start && std::ptr::eq(*own, stack) => range.end = end,
            _ => out.push((start..end, stack)),
        }
    }
    out
}

/// Something placed within a line of text.
#[derive(Debug, Clone, PartialEq)]
pub enum InlineKind {
    /// Horizontal padding at the edge of a chip.
    Pad,
    Media { index: usize, width: Option<Len>, height: Option<f32>, max: Option<Len> },
    Checkbox { checked: bool, field: Option<u32> },
}

#[derive(Debug, Clone)]
pub struct Inline {
    /// Byte position of its placeholder character.
    pub at: usize,
    pub kind: InlineKind,
    pub width: f32,
    pub height: f32,
    /// Distance from the top edge to the text baseline.
    pub baseline: f32,
    /// Document text it stands for, such as that of a formula.
    pub raw: (u32, u16),
}

/// Maps rendered text back to document text: `len` rendered bytes from `at`
/// correspond to `raw_len` document bytes from `raw`.
#[derive(Debug, Clone, Copy)]
struct Segment {
    at: u32,
    len: u32,
    raw: u32,
    raw_len: u32,
}

/// Where a paragraph sits relative to its predecessor when copied as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gap {
    Paragraph,
    Line,
    Cell,
}

pub const NO_RAW: u32 = u32::MAX;

/// Collects styled text, collapsing whitespace as HTML does.
pub struct TextBuilder {
    base: TextStyle,
    text: String,
    spans: Vec<(Range<usize>, TextStyle)>,
    segments: Vec<Segment>,
    inlines: Vec<Inline>,
    /// Whether whitespace at this point disappears (line start or after a space).
    skip_space: bool,
    column: usize,
}

impl TextBuilder {
    pub fn new(base: TextStyle) -> Self {
        Self {
            base,
            text: String::new(),
            spans: Vec::new(),
            segments: Vec::new(),
            inlines: Vec::new(),
            skip_space: true,
            column: 0,
        }
    }

    pub fn is_blank(&self) -> bool {
        self.inlines.iter().all(|i| i.kind == InlineKind::Pad)
            && self.text.chars().all(|c| c.is_whitespace() || matches!(c, '\u{fffc}' | '\u{2060}'))
    }

    pub fn has_break(&self) -> bool {
        self.text.contains('\n')
    }

    fn emit(&mut self, text: &str, raw: u32, raw_len: usize) {
        if text.is_empty() {
            return;
        }
        let at = self.text.len() as u32;
        self.text.push_str(text);
        if raw == NO_RAW {
            return;
        }
        let (len, raw_len) = (text.len() as u32, raw_len as u32);
        if let Some(last) = self.segments.last_mut() {
            if last.at + last.len == at
                && last.raw + last.raw_len == raw
                && last.len == last.raw_len
                && len == raw_len
            {
                last.len += len;
                last.raw_len += raw_len;
                return;
            }
        }
        self.segments.push(Segment { at, len, raw, raw_len });
    }

    fn span(&mut self, start: usize, style: &TextStyle) {
        let end = self.text.len();
        if start == end {
            return;
        }
        match self.spans.last_mut() {
            Some((range, last)) if range.end == start && last == style => range.end = end,
            _ => self.spans.push((start..end, style.clone())),
        }
    }

    /// Add text whose first byte is at `raw` in the document text.
    pub fn push(&mut self, text: &str, raw: u32, style: &TextStyle) {
        let start = self.text.len();
        let raw_at = |offset: usize| if raw == NO_RAW { NO_RAW } else { raw + offset as u32 };
        let mut run = 0;
        for (offset, c) in text.char_indices() {
            let next = offset + c.len_utf8();
            let replacement: Option<Cow<'static, str>> = if style.pre {
                match c {
                    '\t' => Some(Cow::Owned(" ".repeat(8 - self.column % 8))),
                    '\r' => Some(Cow::Borrowed("")),
                    _ => None,
                }
            } else if matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{c}') {
                Some(Cow::Borrowed(if self.skip_space { "" } else { " " }))
            } else {
                None
            };
            match replacement {
                Some(new) => {
                    self.emit(&text[run..offset], raw_at(run), offset - run);
                    self.emit(&new, raw_at(offset), next - offset);
                    self.column += new.len();
                    run = next;
                    if !style.pre {
                        self.skip_space = true;
                    }
                }
                None => {
                    // Browsers also break "2026-07-15" after each hyphen.
                    if c.is_ascii_digit() && offset > 1 && !style.pre {
                        let before = &text.as_bytes()[offset - 2..offset];
                        if before[1] == b'-' && before[0].is_ascii_alphanumeric() {
                            self.emit(&text[run..offset], raw_at(run), offset - run);
                            self.emit("\u{200b}", NO_RAW, 0);
                            run = offset;
                        }
                    }
                    self.column = if c == '\n' { 0 } else { self.column + 1 };
                    self.skip_space = style.pre && c == '\n';
                }
            }
        }
        self.emit(&text[run..], raw_at(run), text.len() - run);
        self.span(start, style);
    }

    /// Add a character that stands for other bytes of the document text.
    pub fn substitute(&mut self, c: char, raw: u32, raw_len: usize, style: &TextStyle) {
        let start = self.text.len();
        if c.is_whitespace() && !style.pre {
            if !std::mem::replace(&mut self.skip_space, true) {
                self.emit(" ", raw, raw_len);
            }
        } else {
            self.emit(c.encode_utf8(&mut [0; 4]), raw, raw_len);
            self.skip_space = false;
        }
        self.column += 1;
        self.span(start, style);
    }

    /// The newline that ends a code block does not start another line.
    pub fn trim_last_newline(&mut self) {
        if self.text.ends_with('\n') {
            self.text.pop();
            let end = self.text.len();
            if let Some(span) = self.spans.last_mut() {
                span.0.end = span.0.end.min(end);
            }
            if let Some(segment) = self.segments.last_mut() {
                if (segment.at + segment.len) as usize > end {
                    segment.len -= 1;
                    segment.raw_len -= 1;
                }
            }
        }
    }

    pub fn line_break(&mut self, style: &TextStyle) {
        let start = self.text.len();
        self.text.push('\n');
        self.span(start, style);
        self.skip_space = true;
        self.column = 0;
    }

    /// Place a box in the line. `glue` keeps it attached to neighbouring text.
    pub fn inline(&mut self, inline: InlineKind, size: (f32, f32, f32), style: &TextStyle) {
        let start = self.text.len();
        let glue = inline == InlineKind::Pad;
        self.inlines.push(Inline {
            at: start,
            kind: inline,
            width: size.0,
            height: size.1,
            baseline: size.2,
            raw: (NO_RAW, 0),
        });
        self.text.push('\u{fffc}');
        if glue {
            self.text.push('\u{2060}');
        } else {
            self.skip_space = false;
        }
        self.span(start, style);
    }

    /// Name the document text that the box added last stands for.
    pub fn inline_raw(&mut self, raw: u32, len: usize) {
        if let Some(inline) = self.inlines.last_mut() {
            inline.raw = (raw, len.min(usize::from(u16::MAX)) as u16);
        }
    }

    /// Closing padding: the joiner goes before the box instead of after it.
    pub fn inline_end_pad(&mut self, width: f32, style: &TextStyle) {
        let start = self.text.len();
        self.text.push('\u{2060}');
        self.inlines.push(Inline {
            at: self.text.len(),
            kind: InlineKind::Pad,
            width,
            height: 0.0,
            baseline: 0.0,
            raw: (NO_RAW, 0),
        });
        self.text.push('\u{fffc}');
        self.span(start, style);
        self.skip_space = false;
    }

    pub fn finish(self, shaper: &mut Shaper, gap: Gap) -> TextBlock {
        let base = &self.base;
        let text = self.text;
        let mut builder = shaper.layouts.ranged_builder(&mut shaper.fonts, &text, 1.0, false);
        builder.push_default(StyleProperty::FontFamily(family(base.family)));
        builder.push_default(StyleProperty::FontSize(base.size));
        builder.push_default(StyleProperty::LineHeight(LineHeight::Absolute(base.size * base.line_height)));
        builder.push_default(StyleProperty::Brush(paint(base)));
        builder.push_default(StyleProperty::OverflowWrap(OverflowWrap::BreakWord));
        if base.bold {
            builder.push_default(StyleProperty::FontWeight(FontWeight::BOLD));
        }
        if base.italic {
            builder.push_default(StyleProperty::FontStyle(FontStyle::Italic));
        }
        if !base.wrap {
            builder.push_default(StyleProperty::TextWrapMode(TextWrapMode::NoWrap));
        }
        for (range, style) in &self.spans {
            if style == base {
                continue;
            }
            if style.family != base.family {
                builder.push(StyleProperty::FontFamily(family(style.family)), range.clone());
            }
            if style.size != base.size {
                builder.push(StyleProperty::FontSize(style.size), range.clone());
            }
            if style.size > base.size {
                let height = LineHeight::Absolute(style.size * style.line_height);
                builder.push(StyleProperty::LineHeight(height), range.clone());
            }
            if style.bold != base.bold {
                let weight = if style.bold { FontWeight::BOLD } else { FontWeight::NORMAL };
                builder.push(StyleProperty::FontWeight(weight), range.clone());
            }
            if style.italic != base.italic {
                let slope = if style.italic { FontStyle::Italic } else { FontStyle::Normal };
                builder.push(StyleProperty::FontStyle(slope), range.clone());
            }
            builder.push(StyleProperty::Brush(paint(style)), range.clone());
        }
        for (range, stack) in faces(&text) {
            builder.push(StyleProperty::FontFamily(FontFamily::List(Cow::Borrowed(stack))), range);
        }
        for (id, inline) in self.inlines.iter().enumerate() {
            builder.push_inline_box(InlineBox {
                id: id as u64,
                index: inline.at,
                width: inline.width,
                height: inline.height,
                baseline: Some(inline.baseline),
                vertical_align: VerticalAlign::BASELINE,
            });
        }
        let layout = builder.build(&text);
        let raw = match (self.segments.first(), self.segments.last()) {
            (Some(first), Some(last)) => first.raw..last.raw + last.raw_len,
            _ => 0..0,
        };
        TextBlock {
            layout,
            text,
            segments: self.segments,
            inlines: self.inlines,
            align: base.align,
            wrap: base.wrap,
            gap,
            raw,
            line_height: base.size * base.line_height,
        }
    }
}

fn paint(style: &TextStyle) -> Paint {
    Paint {
        ink: style.ink,
        back: style.back,
        chip: style.chip,
        underline: style.underline,
        strike: style.strike,
        link: style.link,
        field: style.field,
        shift: style.shift * style.size,
        size: style.size,
    }
}

/// One shaped paragraph. Re-wrapping to another width does not reshape it.
#[derive(Clone)]
pub struct TextBlock {
    pub layout: Layout<Paint>,
    pub text: String,
    segments: Vec<Segment>,
    pub inlines: Vec<Inline>,
    pub align: Align,
    pub wrap: bool,
    pub gap: Gap,
    /// Range of document text this paragraph shows.
    pub raw: Range<u32>,
    pub line_height: f32,
}

impl TextBlock {
    /// Document offset of a rendered byte, or `NO_RAW` for generated text.
    pub fn to_raw(&self, at: usize) -> u32 {
        let at = at as u32;
        let index = self.segments.partition_point(|s| s.at <= at);
        let Some(segment) = index.checked_sub(1).map(|i| self.segments[i]) else {
            return NO_RAW;
        };
        if at >= segment.at + segment.len {
            return NO_RAW;
        }
        if segment.len == segment.raw_len { segment.raw + (at - segment.at) } else { segment.raw }
    }

    /// Document offset just past a rendered byte position.
    pub fn to_raw_end(&self, at: usize) -> u32 {
        let at = at as u32;
        let index = self.segments.partition_point(|s| s.at < at);
        let Some(segment) = index.checked_sub(1).map(|i| self.segments[i]) else { return NO_RAW };
        if at >= segment.at + segment.len || segment.len != segment.raw_len {
            return segment.raw + segment.raw_len;
        }
        segment.raw + (at - segment.at)
    }

    /// Rendered text corresponding to a range of document text.
    pub fn slice(&self, raw: &Range<u32>) -> String {
        let mut out = String::new();
        let mut done = 0;
        for (index, segment) in self.segments.iter().enumerate() {
            let starts = index == 0 && segment.raw_len == 0 && segment.raw == raw.start;
            let covered = segment.raw < raw.end && (segment.raw + segment.raw_len > raw.start || starts);
            if !covered {
                done = (segment.at + segment.len) as usize;
                continue;
            }
            // Line breaks between covered segments carry no document text.
            let gap = &self.text[done.min(segment.at as usize)..segment.at as usize];
            if !out.is_empty() {
                out.extend(gap.chars().filter(|c| *c == '\n'));
            }
            let (mut from, mut to) = (segment.at, segment.at + segment.len);
            if segment.len == segment.raw_len {
                from += raw.start.saturating_sub(segment.raw);
                to -= (segment.raw + segment.raw_len).saturating_sub(raw.end);
            }
            if let Some(part) = self.text.get(from as usize..to as usize) {
                out.push_str(part);
            }
            done = (segment.at + segment.len) as usize;
        }
        out.retain(|c| c != '\u{2060}' && c != '\u{fffc}');
        out
    }

    pub fn wrap_to(&mut self, width: Option<f32>) {
        let alignment = match self.align {
            Align::Start => Alignment::Start,
            Align::Center => Alignment::Center,
            Align::End => Alignment::End,
            Align::Justify => Alignment::Justify,
        };
        self.layout.set_alignment(alignment, AlignmentOptions::default());
        self.layout.break_all_lines(if self.wrap { width } else { None });
    }

    pub fn resize_inline(&mut self, index: usize, width: f32, height: f32, baseline: f32) {
        let inline = &mut self.inlines[index];
        (inline.width, inline.height, inline.baseline) = (width, height, baseline);
        // Boxes are kept in the order they were added, which is ascending.
        self.layout.edit_inline_box(index, |b| {
            b.width = width;
            b.height = height;
            b.baseline = Some(baseline);
        });
    }

    pub fn font_of(run: &parley::layout::Run<'_, Paint>) -> (u16, bool) {
        let font = run.font();
        let coords: Vec<i16> = run.normalized_coords().iter().map(|c| c.to_bits()).collect();
        (intern(&font.data, font.index, &coords), run.synthesis().embolden())
    }
}

/// Position within the glyphs of a line, so consecutive glyph runs of one text
/// run can be matched with their clusters.
#[derive(Default)]
pub struct Cursor {
    run: Option<usize>,
    glyphs: usize,
}

/// Glyphs of a run in visual order, each with the text range of its cluster.
/// Call for every glyph run of a line in order, with a fresh cursor per line.
pub fn glyphs_with_text(
    glyph_run: &parley::layout::GlyphRun<'_, Paint>,
    cursor: &mut Cursor,
) -> Vec<(parley::layout::Glyph, Range<usize>)> {
    let run = glyph_run.run();
    if cursor.run != Some(run.index()) {
        *cursor = Cursor { run: Some(run.index()), glyphs: 0 };
    }
    let glyphs: Vec<_> = glyph_run.glyphs().collect();
    let mut ranges: Vec<Range<usize>> = Vec::with_capacity(glyphs.len());
    let mut position = 0;
    for cluster in run.visual_clusters() {
        let range = cluster.text_range();
        let count = cluster.glyphs().count();
        if count == 0 && cluster.is_ligature_continuation() {
            if let Some(last) = ranges.last_mut() {
                *last = last.start.min(range.start)..last.end.max(range.end);
            }
            continue;
        }
        if ranges.len() == glyphs.len() && position >= cursor.glyphs + glyphs.len() {
            break;
        }
        for _ in 0..count {
            if position >= cursor.glyphs && ranges.len() < glyphs.len() {
                ranges.push(range.clone());
            }
            position += 1;
        }
    }
    cursor.glyphs += glyphs.len();
    ranges.resize(glyphs.len(), 0..0);
    glyphs.into_iter().zip(ranges).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(parts: &[(&str, u32)]) -> TextBlock {
        let style = TextStyle::default();
        let mut builder = TextBuilder::new(style.clone());
        for (text, raw) in parts {
            builder.push(text, *raw, &style);
        }
        builder.finish(&mut Shaper::new(), Gap::Paragraph)
    }

    #[test]
    fn whitespace_collapses_and_maps_back() {
        let block = block(&[("  a \n  b", 0), (" c", 8)]);
        assert_eq!(block.text, "a b c");
        assert_eq!(block.to_raw(0), 2);
        assert_eq!(block.to_raw(2), 7);
        assert_eq!(block.to_raw(4), 9);
        assert_eq!(block.slice(&(2..8)), "a b");
        assert_eq!(block.slice(&(7..10)), "b c");
    }

    #[test]
    fn emoji_and_rare_signs_use_other_fonts() {
        let found = |text: &str| faces(text).into_iter().map(|(range, _)| text[range].to_owned()).collect::<Vec<_>>();
        assert!(found("Plain text – with “quotes” and 5 €").is_empty());
        assert_eq!(found("ok ✅ and 👩‍💻!"), ["✅", "👩‍💻"]);
        assert_eq!(found("a ≠ b"), ["≠"]);
        // Text style on request, and digits only as keycaps.
        assert_eq!(found("❤\u{fe0e} ❤\u{fe0f} 1 1\u{fe0f}\u{20e3}"), ["❤\u{fe0f}", "1\u{fe0f}\u{20e3}"]);
    }

    #[test]
    fn dates_wrap_at_hyphens() {
        let mut block = block(&[("2026-07-15 x-1 -5", 0)]);
        assert_eq!(block.text, "2026-\u{200b}07-\u{200b}15 x-\u{200b}1 -5");
        assert_eq!(block.slice(&(2..9)), "26-07-1");
        block.wrap_to(Some(70.0));
        assert!(block.layout.len() >= 2);
    }

    #[test]
    fn tabs_expand_in_code() {
        let style = TextStyle { pre: true, wrap: false, ..Default::default() };
        let mut builder = TextBuilder::new(style.clone());
        builder.push("a\tb\n\tc", 10, &style);
        let block = builder.finish(&mut Shaper::new(), Gap::Paragraph);
        assert_eq!(block.text, "a       b\n        c");
        assert_eq!(block.to_raw(8), 12);
        assert_eq!(block.to_raw(18), 15);
    }

    #[test]
    fn wrapping_changes_line_count_only() {
        let mut block = block(&[("word word word word word word", 0)]);
        block.wrap_to(Some(1000.0));
        assert_eq!(block.layout.len(), 1);
        block.wrap_to(Some(60.0));
        assert!(block.layout.len() > 2);
        assert!((block.layout.height() - block.layout.len() as f32 * 24.8).abs() < 1.0);
    }
}
