//! Builds the tree of boxes (paragraphs, tables, lists, pictures…) from the
//! document tree, applying the preview's fixed style rules.
use crate::{
    dom::{Data, Id, ROOT},
    markdown::{Document, MediaSource},
    style::{Align, Callout, Chip, Family, Ink, Rgba, TextStyle, declarations, length},
    text::{Gap, InlineKind, NO_RAW, Shaper, TextBlock, TextBuilder},
};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Len {
    Px(f32),
    Pct(f32),
}

impl Len {
    pub fn of(self, available: f32) -> f32 {
        match self {
            Self::Px(v) => v,
            Self::Pct(v) => available * v / 100.0,
        }
    }

    fn parse(value: &str, em: f32) -> Option<Self> {
        if let Some(percent) = value.trim().strip_suffix('%') {
            return percent.trim().parse().ok().filter(|v: &f32| v.is_finite()).map(Self::Pct);
        }
        length(value, em, 0.0).map(Self::Px)
    }
}

/// Edge values in CSS order: top, right, bottom, left.
pub type Edges = [f32; 4];

#[derive(Clone)]
pub struct Bx {
    pub kind: Kind,
    pub margin: Edges,
    pub pad: Edges,
    pub border: Edges,
    pub border_ink: Ink,
    pub dashed: bool,
    pub back: Option<Ink>,
    pub radius: f32,
    pub width: Option<Len>,
    pub max_width: Option<f32>,
    pub min_height: f32,
    pub height: Option<f32>,
    /// Zero-based source lines.
    pub lines: Option<Range<u32>>,
    /// Prefer not to split this box across pages.
    pub keep: bool,
    /// Prefer to stay on the same page as the next box (headings).
    pub keep_next: bool,
    pub marker: Option<Box<TextBlock>>,
    /// Horizontal scrolling when the content is wider than the page.
    pub scroll: bool,
    pub align: Align,
    pub grow: f32,
    pub field: Option<u32>,
    pub anchor: Option<String>,
    pub heading: Option<(u8, String)>,
}

#[derive(Clone)]
pub enum Kind {
    Block(Vec<Bx>),
    Text(Box<TextBlock>),
    Table(Table),
    Flex(Flex),
    Grid { columns: usize, gap: f32, items: Vec<Bx> },
    /// A diagram with its own zoom controls.
    Diagram { media: usize },
    /// A picture or formula on a line of its own.
    Media { media: usize, raw: (u32, u16) },
    Slider { position: f32 },
    Rating { area: u32, score: u32, label: Box<TextBlock> },
    Details { id: usize, summary: Box<Bx>, body: Vec<Bx>, open: bool },
}

#[derive(Clone)]
pub struct Flex {
    pub column: bool,
    pub wrap: bool,
    pub gap: f32,
    pub justify: Justify,
    pub center: bool,
    pub items: Vec<Bx>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Justify {
    Start,
    Center,
    End,
    Between,
}

#[derive(Clone)]
pub struct Table {
    pub rows: Vec<Row>,
    pub columns: usize,
    pub width: Option<Len>,
    /// Widths asked for by column.
    pub sizes: Vec<Option<Len>>,
    pub caption: Vec<Bx>,
}

#[derive(Clone)]
pub struct Row {
    pub cells: Vec<Cell>,
    pub header: bool,
    pub lines: Option<Range<u32>>,
}

#[derive(Clone)]
pub struct Cell {
    pub content: Bx,
    pub column: usize,
    pub span: usize,
    pub rows: usize,
    pub top: bool,
}

impl Bx {
    pub fn new(kind: Kind) -> Self {
        Self {
            kind,
            margin: [0.0; 4],
            pad: [0.0; 4],
            border: [0.0; 4],
            border_ink: Ink::Border,
            dashed: false,
            back: None,
            radius: 0.0,
            width: None,
            max_width: None,
            min_height: 0.0,
            height: None,
            lines: None,
            keep: false,
            keep_next: false,
            marker: None,
            scroll: false,
            align: Align::Start,
            grow: 0.0,
            field: None,
            anchor: None,
            heading: None,
        }
    }

    /// Visit every paragraph in reading order.
    pub fn texts<'a>(&'a self, visit: &mut dyn FnMut(&'a TextBlock)) {
        match &self.kind {
            Kind::Text(block) => visit(block),
            Kind::Block(items) | Kind::Grid { items, .. } | Kind::Flex(Flex { items, .. }) => {
                items.iter().for_each(|b| b.texts(visit));
            }
            Kind::Table(table) => {
                table.caption.iter().for_each(|b| b.texts(visit));
                table.rows.iter().flat_map(|r| &r.cells).for_each(|c| c.content.texts(visit));
            }
            Kind::Details { summary, body, .. } => {
                summary.texts(visit);
                body.iter().for_each(|b| b.texts(visit));
            }
            Kind::Diagram { .. } | Kind::Media { .. } | Kind::Slider { .. } | Kind::Rating { .. } => {}
        }
    }
}

/// The document as a list of top-level boxes plus its link targets.
#[derive(Clone)]
pub struct Flow {
    pub boxes: Vec<Bx>,
    pub links: Vec<String>,
}

const BLOCK_TAGS: &[&str] = &[
    "address", "article", "aside", "blockquote", "body", "center", "dd", "details", "dialog", "dir",
    "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4",
    "h5", "h6", "header", "hgroup", "hr", "legend", "li", "main", "menu", "nav", "ol", "p", "pre",
    "search", "section", "summary", "table", "ul", "tr", "td", "th", "tbody", "thead", "tfoot",
    "caption",
];

struct FlowBuilder<'a> {
    doc: &'a Document,
    shaper: &'a mut Shaper,
    links: Vec<String>,
    /// Elements that are, or contain, block-level content.
    blocky: Vec<bool>,
    raw_starts: Vec<u32>,
    details: usize,
    slugs: std::collections::HashMap<String, usize>,
    print: bool,
    /// The checkbox of a list item and the paragraph it belongs in.
    loose: Option<(Id, Id)>,
}

/// `print` drops on-screen-only affordances and wraps code to the page.
pub fn build(doc: &Document, shaper: &mut Shaper, print: bool) -> Flow {
    let mut raw_starts = vec![NO_RAW; doc.dom.nodes.len()];
    for (node, start) in &doc.text.nodes {
        raw_starts[*node] = *start as u32;
    }
    let mut blocky = vec![false; doc.dom.nodes.len()];
    for id in doc.dom.elements(ROOT).into_iter().rev() {
        let media_block = doc.dom.tag(id) == "mdx-media"
            && doc.dom.attr(id, "data-media").and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| {
                !matches!(doc.media[i].source, MediaSource::Math { display: false, .. })
            });
        let own = BLOCK_TAGS.contains(&doc.dom.tag(id))
            || media_block
            || doc.dom.tag(id) == "mdx-source-block"
            || floats(doc, id).is_some()
            || doc.dom.has_class(id, "mdform-text")
            || doc.dom.has_class(id, "aigile-prepare")
            || doc.dom.has_class(id, "aigile-rating");
        if own {
            blocky[id] = true;
        }
        if blocky[id] {
            if let Some(parent) = doc.dom.nodes[id].parent {
                blocky[parent] = true;
            }
        }
    }
    let mut builder =
        FlowBuilder { doc, shaper, links: Vec::new(), blocky, raw_starts, details: 0, slugs: Default::default(), print, loose: None };
    let mut boxes = Vec::new();
    builder.children(ROOT, &TextStyle::default(), Gap::Paragraph, 0, &mut boxes);
    Flow { boxes, links: builder.links }
}

/// The side a picture goes to when text should flow around it. It gets a line
/// of its own there.
fn floats(doc: &Document, id: Id) -> Option<Align> {
    let dom = &doc.dom;
    dom.attr(id, "data-media").filter(|_| dom.tag(id) == "img")?;
    let css = dom.attr(id, "style").unwrap_or_default();
    let float = declarations(css).filter(|(name, _)| name == "float").last().map(|(_, value)| value);
    match float.or(dom.attr(id, "align"))?.to_ascii_lowercase().as_str() {
        "left" => Some(Align::Start),
        "right" => Some(Align::End),
        _ => None,
    }
}

struct Context {
    current: Option<TextBuilder>,
    gap: Gap,
}

/// Add the source of something that was taken for a formula, with its dollar signs.
fn source((tex, display): (&str, bool), text: &str, raw: u32, style: &TextStyle, builder: &mut TextBuilder) {
    let mark = if display { "$$" } else { "$" };
    let lines = display && tex.contains('\n');
    mark.chars().for_each(|c| builder.substitute(c, raw, 0, style));
    if lines {
        builder.line_break(style);
    }
    for (c, range) in crate::formula::aligned(tex, text) {
        if c == '\n' && lines {
            builder.line_break(style);
        } else {
            builder.substitute(c, raw + range.start as u32, range.len(), style);
        }
    }
    if lines {
        builder.line_break(style);
    }
    mark.chars().for_each(|c| builder.substitute(c, raw + text.len() as u32, 0, style));
}

impl FlowBuilder<'_> {
    fn children(&mut self, id: Id, style: &TextStyle, gap: Gap, depth: usize, out: &mut Vec<Bx>) {
        let mut context = Context { current: None, gap };
        if let Some((task, _)) = self.loose.take_if(|(_, paragraph)| *paragraph == id) {
            let mut builder = TextBuilder::new(style.clone());
            self.inline(task, self.doc.dom.tag(task), style, &mut builder);
            builder.push(" ", NO_RAW, style);
            context.current = Some(builder);
        }
        for index in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[index];
            self.node(child, style, depth, &mut context, out);
        }
        self.flush(&mut context, style, out);
    }

    /// Whether a container places its children in a row or grid.
    fn arranges(&self, id: Id) -> bool {
        const ROWS: [&str; 7] = [
            "atlas-slider-marks", "aigile-readiness-label", "aigile-readiness-total", "aigile-roadmap-days",
            "aigile-roadmap-day", "aigile-rating-row", "aigile-priority",
        ];
        let dom = &self.doc.dom;
        ROWS.iter().any(|class| dom.has_class(id, class))
            || dom.attr(id, "style").is_some_and(|css| {
                declarations(css).any(|(name, value)| {
                    name == "display" && matches!(value, "flex" | "inline-flex" | "grid" | "inline-grid")
                })
            })
    }

    /// Children of a row or grid: every element is an item of its own.
    fn separate_children(&mut self, id: Id, style: &TextStyle, mut gap: Gap, depth: usize, out: &mut Vec<Bx>) {
        let mut context = Context { current: None, gap };
        for index in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[index];
            if matches!(self.doc.dom.nodes[child].data, Data::Element { .. }) {
                self.flush(&mut context, style, out);
            }
            context.gap = std::mem::replace(&mut gap, Gap::Line);
            self.node(child, style, depth, &mut context, out);
            if matches!(self.doc.dom.nodes[child].data, Data::Element { .. }) {
                self.flush(&mut context, style, out);
            }
        }
        self.flush(&mut context, style, out);
    }

    fn flush(&mut self, context: &mut Context, style: &TextStyle, out: &mut Vec<Bx>) {
        let Some(mut builder) = context.current.take() else { return };
        if style.pre {
            builder.trim_last_newline();
        }
        if builder.is_blank() && !(style.pre && builder.has_break()) {
            return;
        }
        let gap = std::mem::replace(&mut context.gap, Gap::Line);
        out.push(Bx::new(Kind::Text(Box::new(builder.finish(self.shaper, gap)))));
    }

    fn node(&mut self, id: Id, style: &TextStyle, depth: usize, context: &mut Context, out: &mut Vec<Bx>) {
        let doc = self.doc;
        match &doc.dom.nodes[id].data {
            Data::Text(text) => {
                let builder = context.current.get_or_insert_with(|| TextBuilder::new(style.clone()));
                self.text(id, text, style, builder);
            }
            Data::Element { tag, .. } => {
                if self.hidden(id) || self.loose.is_some_and(|(task, _)| task == id) {
                    return;
                }
                if self.blocky[id] {
                    self.flush(context, style, out);
                    self.block(id, tag, style, depth, context.gap, out);
                    context.gap = Gap::Paragraph;
                } else {
                    let builder = context.current.get_or_insert_with(|| TextBuilder::new(style.clone()));
                    self.inline(id, tag, style, builder);
                }
            }
        }
    }

    /// Add a text node, coloured when it is source code.
    fn text(&self, id: Id, text: &str, style: &TextStyle, builder: &mut TextBuilder) {
        // On paper an empty field is a line to write on.
        if self.print && self.doc.dom.nodes[id].parent.is_some_and(|p| self.doc.dom.has_class(p, "mdform-empty")) {
            return builder.push(&"_".repeat(14), NO_RAW, style);
        }
        use crate::syntax::Token::{Class, Comment, Decorator, Escape, Function, Keyword};
        let raw = self.raw_starts[id];
        if let Some(parent) = self.doc.dom.nodes[id].parent {
            if let Some(tex) = self.doc.dom.attr(parent, "data-tex") {
                let display = self.doc.dom.tag(parent) == "mdx-source-block";
                return source((tex, display), text, raw, style, builder);
            }
        }
        let mut at = 0;
        for (range, token) in self.doc.code.get(&id).into_iter().flatten() {
            builder.push(&text[at..range.start], raw + at as u32, style);
            let mut colored = style.clone();
            colored.ink = Ink::Code(*token);
            colored.bold |= matches!(token, Keyword | Escape | Function | Class | Decorator);
            colored.italic |= *token == Comment;
            builder.push(&text[range.clone()], raw + range.start as u32, &colored);
            at = range.end;
        }
        builder.push(&text[at..], raw + at as u32, style);
    }

    /// Document text behind a formula: where it starts and its length.
    fn stands_for(&self, id: Id) -> (u32, u16) {
        let dom = &self.doc.dom;
        match dom.nodes[id].children.first().map(|child| (&dom.nodes[*child].data, self.raw_starts[*child])) {
            Some((Data::Text(text), raw)) if raw != NO_RAW && !text.is_empty() => {
                (raw, text.len().min(usize::from(u16::MAX)) as u16)
            }
            _ => (NO_RAW, 0),
        }
    }

    fn hidden(&self, id: Id) -> bool {
        let dom = &self.doc.dom;
        matches!(dom.tag(id), "script" | "style" | "template" | "head" | "title" | "noscript" | "source" | "track" | "param" | "map" | "area" | "colgroup" | "col")
            || dom.attr(id, "hidden").is_some()
            || dom.attr(id, "style").is_some_and(|s| {
                declarations(s).any(|(name, value)| name == "display" && value.eq_ignore_ascii_case("none"))
            })
    }

    /// Apply inline `style` and legacy presentational attributes.
    fn apply_attributes(&self, id: Id, style: &mut TextStyle) {
        let dom = &self.doc.dom;
        match dom.attr(id, "align").map(str::to_ascii_lowercase).as_deref() {
            Some("center" | "middle") => style.align = Align::Center,
            Some("right") => style.align = Align::End,
            Some("left") => style.align = Align::Start,
            Some("justify") => style.align = Align::Justify,
            _ => {}
        }
        let Some(css) = dom.attr(id, "style") else { return };
        for (name, value) in declarations(css) {
            let lower = value.to_ascii_lowercase();
            match name.as_str() {
                "color" => {
                    if let Some(color) = Rgba::parse(value) {
                        style.ink = Ink::Rgb(color);
                    }
                }
                "background" | "background-color" if !self.blocky[id] => {
                    if let Some(color) = Rgba::parse(value) {
                        style.back = Some(Ink::Rgb(color));
                        style.chip = Chip::Flat;
                    }
                }
                "font-weight" => {
                    style.bold = lower.starts_with("bold") || lower.parse::<f32>().is_ok_and(|w| w >= 600.0);
                }
                "font-style" => style.italic = lower == "italic" || lower == "oblique",
                "font-size" => {
                    if let Some(size) = length(value, style.size, style.size) {
                        style.size = size.clamp(4.0, 200.0);
                    }
                }
                "line-height" => {
                    if let Ok(factor) = value.parse::<f32>() {
                        style.line_height = factor.clamp(0.5, 5.0);
                    }
                }
                "text-align" => {
                    style.align = match lower.as_str() {
                        "center" => Align::Center,
                        "right" | "end" => Align::End,
                        "justify" => Align::Justify,
                        _ => Align::Start,
                    }
                }
                "text-decoration" | "text-decoration-line" => {
                    style.underline = lower.contains("underline");
                    style.strike = lower.contains("line-through");
                }
                "font-family" if lower.contains("mono") || lower.contains("courier") => {
                    style.family = Family::Mono;
                }
                "white-space" => {
                    style.pre = lower.starts_with("pre");
                    style.wrap = lower != "nowrap" && lower != "pre";
                }
                _ => {}
            }
        }
    }

    fn inline_style(&mut self, id: Id, tag: &str, parent: &TextStyle) -> TextStyle {
        let dom = &self.doc.dom;
        let mut style = parent.clone();
        match tag {
            "b" | "strong" => style.bold = true,
            "i" | "em" | "cite" | "var" | "dfn" | "address" => style.italic = true,
            "u" | "ins" => style.underline = true,
            "s" | "del" | "strike" => style.strike = true,
            "small" => style.size *= 0.8333,
            "big" => style.size *= 1.2,
            "sub" => {
                style.shift -= 0.24;
                style.size *= 0.8333;
            }
            "sup" => {
                style.shift += 0.4;
                style.size *= 0.8333;
            }
            "code" if !parent.pre => {
                style.family = Family::Mono;
                style.back = Some(match style.ink {
                    Ink::Rgb(ink) | Ink::LinkOn(ink) => Ink::CodeBgOn(ink),
                    _ => Ink::CodeBg,
                });
                style.chip = Chip::Code;
            }
            "code" | "tt" | "samp" => style.family = Family::Mono,
            "kbd" => style.family = Family::Mono,
            "mark" => {
                style.back = Some(Ink::Rgb(Rgba::hex(0xffff00)));
                style.chip = Chip::Flat;
                style.ink = Ink::Rgb(Rgba::hex(0x000000));
            }
            "font" => {
                if let Some(color) = dom.attr(id, "color").and_then(Rgba::parse) {
                    style.ink = Ink::Rgb(color);
                }
                let size = dom.attr(id, "size").and_then(|v| {
                    let (sign, number) = (v.trim().chars().next()?, v.trim().parse::<i32>().ok()?);
                    Some(if matches!(sign, '+' | '-') { 3 + number } else { number })
                });
                if let Some(size) = size {
                    style.size = [10.0, 13.0, 16.0, 18.0, 24.0, 32.0, 48.0][(size.clamp(1, 7) - 1) as usize];
                }
            }
            "a" => {
                if let Some(href) = dom.attr(id, "href").filter(|h| !h.trim().is_empty()) {
                    let target = self.links.len() as u32;
                    self.links.push(href.to_owned());
                    style.link = Some(target);
                    style.ink = match style.ink {
                        Ink::Rgb(ink) | Ink::LinkOn(ink) => Ink::LinkOn(ink),
                        _ => Ink::Link,
                    };
                    style.underline = true;
                }
            }
            "label" | "button" if self.doc.dom.has_class(id, "mdform-region") => {
                style.field = dom.attr(id, "data-mdform").and_then(|i| i.parse().ok());
                style.back = Some(Ink::FieldBg);
                style.chip = Chip::Field;
                style.pre = true;
                if self.doc.dom.has_class(id, "mdform-empty") {
                    style.size -= 2.0 * 96.0 / 72.0;
                }
            }
            _ => {}
        }
        self.apply_attributes(id, &mut style);
        self.class_style(id, &mut style);
        style
    }

    fn in_widget_header(&self, id: Id) -> bool {
        let dom = &self.doc.dom;
        let widget = |id: &Id| dom.has_class(*id, "aigile-roadmap") || dom.has_class(*id, "aigile-readiness");
        dom.ancestor(id, |dom, id| dom.tag(id) == "header").and_then(|h| dom.nodes[h].parent).is_some_and(|p| widget(&p))
    }

    /// Text of the two known widgets, which their style sheet selects by position.
    fn widget_style(&self, id: Id, style: &mut TextStyle) {
        let dom = &self.doc.dom;
        let Some(parent) = dom.nodes[id].parent else { return };
        let (size, faded) = match (dom.tag(id), dom.attr(parent, "class").unwrap_or_default()) {
            ("strong", "aigile-readiness-total") => (1.2, 100),
            ("span", "aigile-readiness-total") => (0.75, 75),
            ("span", "aigile-readiness-label") => (0.82 / 0.9, 75),
            ("p", "aigile-readiness-area") => (0.82, 80),
            ("span", "aigile-roadmap-day") => (1.0, 78),
            ("h4", "aigile-readiness-results") => (0.95, 100),
            _ => return,
        };
        style.size *= size;
        if faded < 100 {
            style.ink = Ink::FgFaded(faded);
        }
    }

    fn class_style(&self, id: Id, style: &mut TextStyle) {
        self.widget_style(id, style);
        let dom = &self.doc.dom;
        let Some(classes) = dom.attr(id, "class") else { return };
        for class in classes.split_ascii_whitespace() {
            match class {
                "mdexplore-callout-title" => style.bold = true,
                "mdexplore-callout-icon" => {
                    style.bold = true;
                    style.size = 11.7;
                    style.line_height = 1.0;
                    style.align = Align::Center;
                }
                "mdexplore-svg-error-message" => {
                    style.ink = Ink::Error;
                    style.bold = true;
                }
                "atlas-card" => style.ink = Ink::Rgb(Rgba::hex(0x222222)),
                "atlas-caption" | "atlas-static-state" => {
                    style.size *= 0.85;
                    style.ink = Ink::Rgb(Rgba::hex(0x555555));
                }
                "atlas-slider-marks" => style.size *= 0.72,
                "atlas-grid-item" => style.align = Align::Center,
                "aigile-proposed" | "aigile-readiness-area-score" => style.size *= 0.78,
                "aigile-roadmap-day" => {
                    style.size *= 0.83;
                    style.align = Align::Center;
                }
                "aigile-readiness-label" => style.size *= 0.9,
                "aigile-priority" => style.size *= 0.85,
                "aigile-readiness-total" => style.align = Align::End,
                "aigile-request-output" => style.size *= 0.83,
                "aigile-readiness-hint" | "aigile-readiness-help" => {
                    style.size *= 0.8;
                    style.ink = Ink::FgFaded(80);
                }
                "aigile-rating" | "aigile-prepare" => style.align = Align::Center,
                _ => {}
            }
        }
    }

    fn inline(&mut self, id: Id, tag: &str, parent: &TextStyle, builder: &mut TextBuilder) {
        let dom = &self.doc.dom;
        match tag {
            "br" => return builder.line_break(parent),
            "wbr" => return builder.push("\u{200b}", NO_RAW, parent),
            "img" | "mdx-media" => {
                let Some(index) = dom.attr(id, "data-media").and_then(|i| i.parse().ok()) else { return };
                let size = |value: &str| Len::parse(value, parent.size).filter(|v| v.of(1.0) > 0.0);
                let mut width = dom.attr(id, "width").and_then(size);
                let mut height = dom.attr(id, "height").and_then(|v| length(v, 16.0, 0.0)).filter(|v| *v > 0.0);
                let mut max = None;
                for (name, value) in dom.attr(id, "style").into_iter().flat_map(declarations) {
                    match name.as_str() {
                        "width" => width = size(value),
                        "max-width" => max = size(value),
                        "height" => height = length(value, parent.size, 0.0).filter(|v| *v > 0.0),
                        _ => {}
                    }
                }
                let kind = InlineKind::Media { index, width, height, max };
                builder.inline(kind, (16.0, 16.0, 16.0), parent);
                let (raw, len) = self.stands_for(id);
                return builder.inline_raw(raw, len.into());
            }
            "mdx-task" => {
                let kind = InlineKind::Checkbox { checked: dom.attr(id, "data-checked") == Some("1"), field: None };
                return builder.inline(kind, (18.0, 13.0, 11.5), parent);
            }
            "input" => {
                if dom.attr(id, "type").is_some_and(|t| t.eq_ignore_ascii_case("checkbox")) {
                    let kind = InlineKind::Checkbox {
                        checked: dom.attr(id, "checked").is_some(),
                        field: parent.field,
                    };
                    builder.inline(kind, (18.0, 13.0, 11.5), parent);
                }
                return;
            }
            "video" | "audio" | "iframe" | "object" | "embed" | "canvas" => {
                let source = dom.attr(id, "src").or_else(|| dom.attr(id, "data")).unwrap_or(tag);
                return builder.push(&format!("[{tag}: {source}]"), NO_RAW, parent);
            }
            _ => {}
        }
        let style = self.inline_style(id, tag, parent);
        let pad = match style.chip {
            _ if style.chip == parent.chip => 0.0,
            Chip::Code => 5.6,
            Chip::Field => 7.0,
            Chip::Key => 4.0,
            Chip::None | Chip::Flat => 0.0,
        };
        if pad > 0.0 {
            builder.inline(InlineKind::Pad, (pad, 0.0, 0.0), &style);
        }
        for index in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[index];
            match &self.doc.dom.nodes[child].data {
                Data::Text(text) => self.text(child, text, &style, builder),
                Data::Element { tag, .. } => {
                    if !self.hidden(child) {
                        self.inline(child, tag, &style, builder);
                    }
                }
            }
        }
        if pad > 0.0 {
            builder.inline_end_pad(pad, &style);
        }
    }

    fn block(&mut self, id: Id, tag: &str, parent: &TextStyle, depth: usize, gap: Gap, out: &mut Vec<Bx>) {
        let dom = &self.doc.dom;
        // An inline element with block content behaves like a plain block.
        let mut style = self.inline_style(id, tag, parent);
        style.back = parent.back;
        style.chip = parent.chip;
        let size = style.size;
        let lines = dom.source_lines(id);
        let mut bx = Bx::new(Kind::Block(Vec::new()));
        bx.lines = lines;
        bx.anchor = dom.attr(id, "id").or_else(|| dom.attr(id, "name")).map(str::to_owned);
        let vertical = |bx: &mut Bx, top: f32, bottom: f32| {
            bx.margin[0] = top;
            bx.margin[2] = bottom;
        };
        let mut child_gap = gap;
        match tag {
            "p" if self.in_widget_header(id) => {
                style.size = parent.size * 0.83;
                style.ink = Ink::FgFaded(80);
                vertical(&mut bx, 4.0, 0.0);
            }
            "p" if dom.nodes[id].parent.is_some_and(|p| dom.has_class(p, "aigile-readiness-area")) => {
                vertical(&mut bx, 4.8, 8.0);
            }
            "p" | "mdx-source-block" => vertical(&mut bx, size, size),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                let (scale, margin) = match tag {
                    "h1" => (2.0, 0.67),
                    "h2" => (1.5, 0.83),
                    "h3" => (1.17, 1.0),
                    "h4" => (1.0, 1.33),
                    "h5" => (0.83, 1.67),
                    _ => (0.67, 2.33),
                };
                style.size *= scale;
                style.bold = true;
                vertical(&mut bx, style.size * margin, style.size * margin);
                bx.keep = true;
                bx.keep_next = true;
                let text = dom.text_content(id).split_whitespace().collect::<Vec<_>>().join(" ");
                if bx.anchor.is_none() {
                    let slug = slug(&text);
                    let seen = self.slugs.entry(slug.clone()).or_insert(0);
                    bx.anchor = Some(if *seen == 0 { slug } else { format!("{slug}-{seen}") });
                    *seen += 1;
                }
                bx.heading = Some((tag.as_bytes()[1] - b'0', text));
                if dom.nodes[id].parent.is_some_and(|p| dom.has_class(p, "aigile-readiness-results")) {
                    vertical(&mut bx, 9.6, 9.6);
                }
                if self.in_widget_header(id) {
                    style.size = parent.size * 1.12;
                    vertical(&mut bx, 0.0, 0.0);
                }
            }
            "ul" | "ol" | "menu" | "dir" => {
                let nested = dom.nodes[id].parent.is_some_and(|p| {
                    dom.ancestor(p, |d, n| matches!(d.tag(n), "ul" | "ol" | "menu" | "dir")).is_some()
                });
                if !nested {
                    vertical(&mut bx, size, size);
                }
                bx.pad[3] = 40.0;
                self.list(id, tag, &style, depth, &mut bx);
                out.push(bx);
                return;
            }
            "li" => child_gap = Gap::Line,
            "blockquote" => {
                vertical(&mut bx, size, size);
                bx.pad = [0.1 * size, size, 0.1 * size, size];
                bx.border[3] = 3.0;
                bx.border_ink = Ink::Quote;
            }
            "pre" => {
                vertical(&mut bx, size, size);
                bx.pad = [12.8; 4];
                bx.border = [1.0; 4];
                bx.radius = 6.0;
                bx.back = Some(Ink::CodeBg);
                bx.scroll = !self.print;
                // The block has a background of its own.
                if style.ink == parent.ink && matches!(style.ink, Ink::Rgb(_)) {
                    style.ink = Ink::Fg;
                }
                style.family = Family::Mono;
                style.pre = true;
                style.wrap = self.print;
                style.align = Align::Start;
            }
            "hr" => {
                vertical(&mut bx, 1.2 * size, 1.2 * size);
                bx.border[0] = 1.0;
                bx.border_ink = Ink::Quote;
            }
            "center" => style.align = Align::Center,
            "dl" => vertical(&mut bx, size, size),
            "dd" => {
                bx.margin[3] = 40.0;
                child_gap = Gap::Line;
            }
            "dt" => child_gap = Gap::Line,
            "figure" => bx.margin = [size, 40.0, size, 40.0],
            "fieldset" => {
                bx.margin = [0.0, 2.0, 0.0, 2.0];
                bx.pad = [0.35 * size, 0.75 * size, 0.625 * size, 0.75 * size];
                bx.border = [1.0; 4];
            }
            "table" => {
                let mut table = self.table(id, &style, depth);
                // Two tables in a row should not look like one.
                if out.last().is_some_and(|before| matches!(before.kind, Kind::Table(_))) {
                    table.margin[0] = size;
                }
                table.lines = bx.lines;
                table.anchor = bx.anchor;
                out.push(table);
                return;
            }
            "details" => {
                self.details(id, &style, depth, bx, out);
                return;
            }
            "mdx-media" => {
                if let Some(media) = dom.attr(id, "data-media").and_then(|i| i.parse::<usize>().ok()) {
                    match &self.doc.media[media].source {
                        source if source.is_diagram() => {
                            bx.kind = Kind::Diagram { media };
                            bx.margin = [10.4, 0.0, 15.2, 0.0];
                        }
                        MediaSource::Math { .. } => {
                            bx.kind = Kind::Media { media, raw: self.stands_for(id) };
                            bx.margin = [14.4, 0.0, 16.8, 0.0];
                            bx.align = Align::Center;
                        }
                        _ => {
                            bx.kind = Kind::Media { media, raw: (NO_RAW, 0) };
                            bx.margin = [size, 0.0, size, 0.0];
                        }
                    }
                    bx.keep = true;
                    out.push(bx);
                }
                return;
            }
            "img" => {
                style.align = floats(self.doc, id).unwrap_or(style.align);
                let mut picture = TextBuilder::new(style.clone());
                self.inline(id, tag, &style, &mut picture);
                bx.kind = Kind::Text(Box::new(picture.finish(self.shaper, gap)));
                bx.keep = true;
                out.push(bx);
                return;
            }
            "button" if dom.has_class(id, "mdform-text") => {
                style.pre = true;
                style.chip = Chip::None;
                style.back = None;
                bx.field = style.field;
                bx.back = Some(Ink::FieldBg);
                bx.border = [1.0; 4];
                bx.border_ink = Ink::FieldBorder;
                bx.dashed = true;
                bx.radius = 4.0;
                bx.pad = [3.0, 7.0, 3.0, 7.0];
                bx.min_height = 3.0 * size;
            }
            "button" if dom.has_class(id, "aigile-rating") || dom.has_class(id, "aigile-prepare") => {
                let request = dom.has_class(id, "aigile-prepare");
                let number = |name: &str| dom.attr(id, name).and_then(|v| v.parse().ok()).unwrap_or(0);
                let area = if request { crate::readiness::REQUEST } else { number("data-aigile-index") };
                let score = number("data-aigile-rate");
                let mut label = TextBuilder::new(style.clone());
                label.push(&dom.text_content(id), NO_RAW, &style);
                let label = Box::new(label.finish(self.shaper, Gap::Cell));
                bx.kind = Kind::Rating { area, score, label };
                bx.border = [1.0; 4];
                bx.radius = 6.0;
                if request {
                    (bx.width, bx.margin) = (Some(Len::Px(222.0)), [12.0, 0.0, 7.2, 0.0]);
                    bx.border_ink = Ink::Rgb(Rgba::hex(0x0d9488));
                    bx.back = Some(Ink::Rgb(Rgba(13, 148, 136, 41)));
                } else {
                    bx.back = Some(Ink::Rgb(Rgba(127, 127, 127, 20)));
                }
                out.push(bx);
                return;
            }
            _ => {}
        }
        if dom.has_class(id, "mdexplore-callout-title") {
            self.callout_title(id, &style, &mut bx);
            out.push(bx);
            return;
        }
        if self.class_box(id, &style, &mut bx, depth) {
            out.push(bx);
            return;
        }
        self.inline_css_box(id, &style, &mut bx);
        let mut items = Vec::new();
        if self.arranges(id) {
            self.separate_children(id, &style, child_gap, depth + 1, &mut items);
        } else {
            self.children(id, &style, child_gap, depth + 1, &mut items);
        }
        self.arrange(id, &mut bx, items, &style);
        out.push(bx);
    }

    /// Box decoration for the classes the renderer itself produces. Returns
    /// true when the box is complete.
    fn class_box(&mut self, id: Id, style: &TextStyle, bx: &mut Bx, _depth: usize) -> bool {
        let dom = &self.doc.dom;
        let Some(classes) = dom.attr(id, "class") else { return false };
        let size = style.size;
        for class in classes.split_ascii_whitespace() {
            let callout = match class {
                "mdexplore-callout-note" => Some(Callout::Note),
                "mdexplore-callout-tip" => Some(Callout::Tip),
                "mdexplore-callout-important" => Some(Callout::Important),
                "mdexplore-callout-warning" => Some(Callout::Warning),
                "mdexplore-callout-caution" => Some(Callout::Caution),
                _ => None,
            };
            if let Some(kind) = callout {
                bx.margin = [14.4, 0.0, 14.4, 0.0];
                bx.pad = [11.5, 14.4, 12.5, 15.2];
                bx.border[3] = 5.12;
                bx.border_ink = Ink::CalloutBorder(kind);
                bx.back = Some(Ink::CalloutBg(kind));
                bx.radius = 7.2;
                bx.keep = true;
                continue;
            }
            match class {
                "atlas-card" => {
                    bx.margin = [size, 0.0, size, 0.0];
                    bx.pad = [16.0; 4];
                    bx.border = [1.0; 4];
                    bx.border_ink = Ink::Rgb(Rgba::hex(0xdddddd));
                    bx.back = Some(Ink::Rgb(Rgba::hex(0xf5f5f5)));
                    bx.radius = 12.0;
                    bx.keep = true;
                }
                "atlas-slider" => {
                    let left = dom.elements(id).into_iter().find_map(|child| {
                        let css = dom.attr(child, "style")?;
                        declarations(css).find(|(n, _)| n == "left").and_then(|(_, v)| match Len::parse(v, 16.0) {
                            Some(Len::Pct(p)) => Some(p / 100.0),
                            _ => None,
                        })
                    });
                    bx.pad = [8.0, 2.0, 0.0, 2.0];
                    let mut track = Bx::new(Kind::Slider { position: left.unwrap_or(0.0) });
                    track.height = Some(22.0);
                    let mut items = vec![track];
                    if let Some(marks) =
                        dom.elements(id).into_iter().find(|c| dom.has_class(*c, "atlas-slider-marks"))
                    {
                        let style = self.inline_style(marks, "div", style);
                        self.block(marks, "div", &style, 1, Gap::Line, &mut items);
                    }
                    bx.kind = Kind::Block(items);
                    return true;
                }
                "aigile-roadmap" | "aigile-readiness" => {
                    bx.margin = [20.8, 0.0, 20.8, 0.0];
                    bx.pad = [16.0; 4];
                    bx.border = [1.0; 4];
                    bx.radius = 12.0;
                }
                "aigile-roadmap-day" => {
                    bx.pad = [10.4, 3.2, 10.4, 3.2];
                    bx.radius = 6.0;
                    let position = dom.nodes[id].parent.map_or(0, |p| {
                        dom.nodes[p].children.iter().position(|c| *c == id).unwrap_or(0)
                    });
                    bx.back = Some(Ink::Rgb(match position {
                        1 => Rgba(13, 148, 136, 33),
                        2 => Rgba(59, 130, 246, 31),
                        _ => Rgba(100, 116, 139, 31),
                    }));
                }
                "aigile-roadmap-phase" => {
                    bx.border[0] = 1.0;
                    bx.pad[0] = 11.2;
                    bx.margin[0] = 11.2;
                }
                "aigile-readiness-area" => bx.margin = [17.6, 0.0, 17.6, 0.0],
                "aigile-priority" => bx.pad = [3.2, 0.0, 3.2, 0.0],
                "aigile-request-output" => {
                    bx.border = [1.0; 4];
                    bx.pad = [8.8; 4];
                    bx.radius = 5.0;
                    bx.min_height = 96.0;
                    bx.back = Some(Ink::Rgb(Rgba(127, 127, 127, 18)));
                }
                // Shown once all areas are rated, in place of the hint.
                "aigile-readiness-results" | "aigile-readiness-hint" => {
                    let done = dom.ancestor(id, |dom, id| dom.attr(id, "data-aigile-complete") == Some("true"));
                    if done.is_some() != (class == "aigile-readiness-results") {
                        bx.kind = Kind::Block(Vec::new());
                        return true;
                    }
                    if done.is_some() {
                        (bx.border[0], bx.margin[0], bx.pad[0]) = (1.0, 16.0, 16.0);
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn inline_css_box(&self, id: Id, style: &TextStyle, bx: &mut Bx) {
        let dom = &self.doc.dom;
        let sized = matches!(dom.tag(id), "table" | "td" | "th" | "hr" | "pre");
        if let Some(width) = dom.attr(id, "width").filter(|_| sized).and_then(|v| Len::parse(v, style.size)) {
            bx.width = Some(width);
        }
        let Some(css) = dom.attr(id, "style") else { return };
        let em = style.size;
        let edges = |value: &str| -> Option<Edges> {
            let parts: Vec<f32> = value
                .split_ascii_whitespace()
                .map(|v| if v == "auto" { Some(0.0) } else { length(v, em, 0.0) })
                .collect::<Option<_>>()?;
            Some(match parts[..] {
                [a] => [a; 4],
                [a, b] => [a, b, a, b],
                [a, b, c] => [a, b, c, b],
                [a, b, c, d] => [a, b, c, d],
                _ => return None,
            })
        };
        for (name, value) in declarations(css) {
            match name.as_str() {
                "width" => bx.width = Len::parse(value, em).or(bx.width),
                "max-width" => bx.max_width = length(value, em, 0.0),
                "height" => bx.height = length(value, em, 0.0).map(|h| h.clamp(0.0, 4000.0)),
                "min-height" => bx.min_height = length(value, em, 0.0).unwrap_or(0.0).clamp(0.0, 4000.0),
                "background" | "background-color" => {
                    if let Some(color) = Rgba::parse(value) {
                        bx.back = Some(Ink::Rgb(color));
                    }
                }
                "border-radius" => bx.radius = length(value, em, 100.0).unwrap_or(0.0).max(0.0),
                "padding" => bx.pad = edges(value).unwrap_or(bx.pad).map(|v| v.clamp(0.0, 400.0)),
                "margin" => bx.margin = edges(value).unwrap_or(bx.margin).map(|v| v.clamp(0.0, 400.0)),
                "margin-top" => bx.margin[0] = length(value, em, 0.0).unwrap_or(0.0).clamp(0.0, 400.0),
                "margin-bottom" => bx.margin[2] = length(value, em, 0.0).unwrap_or(0.0).clamp(0.0, 400.0),
                "margin-left" => bx.margin[3] = length(value, em, 0.0).unwrap_or(0.0).clamp(0.0, 400.0),
                "padding-left" => bx.pad[3] = length(value, em, 0.0).unwrap_or(0.0).clamp(0.0, 400.0),
                "border" | "border-left" | "border-top" | "border-bottom" | "border-right" => {
                    let mut width = 1.0;
                    for part in value.split_ascii_whitespace() {
                        if let Some(px) = length(part, em, 0.0) {
                            width = px.clamp(0.0, 40.0);
                        } else if part == "none" {
                            width = 0.0;
                        } else if part == "dashed" || part == "dotted" {
                            bx.dashed = true;
                        } else if let Some(color) = Rgba::parse(part) {
                            bx.border_ink = Ink::Rgb(color);
                        }
                    }
                    match name.as_str() {
                        "border-top" => bx.border[0] = width,
                        "border-right" => bx.border[1] = width,
                        "border-bottom" => bx.border[2] = width,
                        "border-left" => bx.border[3] = width,
                        _ => bx.border = [width; 4],
                    }
                }
                "flex" | "flex-grow" => {
                    bx.grow = value.split_ascii_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
                }
                _ => {}
            }
        }
    }

    /// Choose block, flex or grid arrangement for a container's children.
    fn arrange(&self, id: Id, bx: &mut Bx, items: Vec<Bx>, style: &TextStyle) {
        let dom = &self.doc.dom;
        let has = |class: &str| dom.has_class(id, class);
        let mut display = "";
        let (mut column, mut wrap, mut gap, mut center) = (false, false, 0.0, false);
        let mut justify = Justify::Start;
        let mut columns = 1;
        if has("atlas-slider-marks") || has("aigile-readiness-label") || has("aigile-priority") {
            (display, justify, gap) = ("flex", Justify::Between, 11.2);
        } else if has("aigile-readiness-total") {
            (display, column) = ("flex", true);
        } else if has("aigile-roadmap-day") {
            (display, column, gap) = ("flex", true, 3.2);
        } else if has("aigile-roadmap-days") {
            (display, columns, gap) = ("grid", 3, 6.4);
            bx.margin[2] = 17.6;
        } else if has("aigile-rating-row") {
            (display, columns, gap) = ("grid", 5, 7.2);
        } else if dom.tag(id) == "header"
            && dom.nodes[id].parent.is_some_and(|p| {
                dom.has_class(p, "aigile-roadmap") || dom.has_class(p, "aigile-readiness")
            })
        {
            (display, justify, gap) = ("flex", Justify::Between, 16.0);
            bx.margin[2] = 16.0;
        }
        let css = dom.attr(id, "style").unwrap_or_default().to_owned();
        for (name, value) in declarations(&css) {
            match (name.as_str(), value) {
                ("display", "flex" | "inline-flex") => display = "flex",
                ("display", "grid") => display = "grid",
                ("flex-direction", v) => column = v.starts_with("column"),
                ("flex-wrap", "wrap") => wrap = true,
                ("gap", v) => gap = length(v, style.size, 0.0).unwrap_or(0.0).clamp(0.0, 200.0),
                ("align-items", "center") => center = true,
                ("justify-content", "center") => justify = Justify::Center,
                ("justify-content", "space-between") => justify = Justify::Between,
                ("justify-content", "flex-end" | "end") => justify = Justify::End,
                ("grid-template-columns", v) => {
                    columns = v
                        .strip_prefix("repeat(")
                        .and_then(|r| r.split(',').next())
                        .and_then(|n| n.trim().parse().ok())
                        .unwrap_or_else(|| v.split_ascii_whitespace().count())
                        .clamp(1, 24);
                }
                _ => {}
            }
        }
        if has("atlas-row") {
            center = true;
        }
        bx.kind = match display {
            "flex" => Kind::Flex(Flex { column, wrap, gap, justify, center, items }),
            "grid" => Kind::Grid { columns, gap, items },
            _ => Kind::Block(items),
        };
        if has("mdexplore-callout-content") {
            // Leading and trailing margins inside a callout are removed.
            if let Kind::Block(items) = &mut bx.kind {
                if let Some(first) = items.first_mut() {
                    first.margin[0] = 0.0;
                }
                if let Some(last) = items.last_mut() {
                    last.margin[2] = 0.0;
                }
            }
        }
    }

    /// Icon in an outlined circle, followed by the title.
    fn callout_title(&mut self, id: Id, style: &TextStyle, bx: &mut Bx) {
        let mut items = Vec::new();
        for index in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[index];
            let icon = self.doc.dom.has_class(child, "mdexplore-callout-icon");
            let own = self.inline_style(child, "span", style);
            let mut content = Vec::new();
            self.children(child, &own, if icon { Gap::Paragraph } else { Gap::Cell }, 0, &mut content);
            let mut item = Bx::new(Kind::Block(content));
            if icon {
                item.width = Some(Len::Px(16.8));
                item.pad[0] = 1.5;
                item.height = Some(16.8);
                item.border = [1.0; 4];
                item.border_ink = Ink::Fg;
                item.radius = 8.4;
            }
            items.push(item);
        }
        bx.margin[2] = 6.1;
        bx.kind = Kind::Flex(Flex {
            column: false, wrap: false, gap: 8.0, justify: Justify::Start, center: true, items,
        });
    }

    fn list(&mut self, id: Id, tag: &str, style: &TextStyle, depth: usize, bx: &mut Bx) {
        let dom = &self.doc.dom;
        let ordered = tag == "ol";
        let kind = dom.attr(id, "type").unwrap_or("1").to_owned();
        let mut number: i64 = dom.attr(id, "start").and_then(|s| s.parse().ok()).unwrap_or(1);
        let level = {
            let mut level = 0;
            let mut at = dom.nodes[id].parent;
            while let Some(node) = at {
                level += usize::from(matches!(dom.tag(node), "ul" | "ol"));
                at = dom.nodes[node].parent;
            }
            level
        };
        let mut items = Vec::new();
        for index in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[index];
            let dom = &self.doc.dom;
            if dom.tag(child) != "li" {
                let mut context = Context { current: None, gap: Gap::Line };
                self.node(child, style, depth, &mut context, &mut items);
                self.flush(&mut context, style, &mut items);
                continue;
            }
            if let Some(value) = dom.attr(child, "value").and_then(|v| v.parse().ok()) {
                number = value;
            }
            let label = if ordered {
                format!("{}.", ordinal(number, &kind))
            } else {
                ["•", "◦", "▪"][level.min(2)].to_owned()
            };
            number = number.saturating_add(1);
            let before = items.len();
            self.loose = self.loose_task(child);
            self.block(child, "li", style, depth + 1, Gap::Line, &mut items);
            self.loose = None;
            if let Some(item) = items.get_mut(before) {
                // An item without content still shows its number.
                if matches!(&item.kind, Kind::Block(inside) if inside.is_empty()) {
                    item.min_height = item.min_height.max(style.size * style.line_height);
                }
                let mut marker_style = style.clone();
                marker_style.wrap = false;
                marker_style.align = Align::Start;
                let mut marker = TextBuilder::new(marker_style.clone());
                marker.push(&label, NO_RAW, &marker_style);
                let mut marker = marker.finish(self.shaper, Gap::Line);
                marker.wrap_to(None);
                item.marker = Some(Box::new(marker));
            }
        }
        bx.kind = Kind::Block(items);
    }

    /// The checkbox of a list item whose text is a paragraph, and that paragraph.
    fn loose_task(&self, item: Id) -> Option<(Id, Id)> {
        let dom = &self.doc.dom;
        let mut inside = dom.nodes[item].children.iter().copied().filter(|id| match &dom.nodes[*id].data {
            Data::Text(text) => !text.trim().is_empty(),
            Data::Element { .. } => true,
        });
        let task = inside.next().filter(|id| {
            let kind = dom.attr(*id, "type").unwrap_or_default();
            dom.tag(*id) == "mdx-task" || (dom.tag(*id) == "input" && kind.eq_ignore_ascii_case("checkbox"))
        })?;
        inside.next().filter(|id| dom.tag(*id) == "p").map(|paragraph| (task, paragraph))
    }

    fn details(&mut self, id: Id, style: &TextStyle, depth: usize, mut bx: Bx, out: &mut Vec<Bx>) {
        let dom = &self.doc.dom;
        let index = self.details;
        self.details += 1;
        let open = self.print || dom.attr(id, "open").is_some();
        let summary = dom.nodes[id].children.iter().copied().find(|c| dom.tag(*c) == "summary");
        let mut head = Bx::new(Kind::Block(Vec::new()));
        head.pad[3] = 18.0;
        let mut items = Vec::new();
        match summary {
            Some(node) => self.children(node, style, Gap::Paragraph, depth + 1, &mut items),
            None => {
                let mut label = TextBuilder::new(style.clone());
                label.push("Details", NO_RAW, style);
                items.push(Bx::new(Kind::Text(Box::new(label.finish(self.shaper, Gap::Paragraph)))));
            }
        }
        head.kind = Kind::Block(items);
        let mut body = Vec::new();
        let mut context = Context { current: None, gap: Gap::Line };
        for position in 0..self.doc.dom.nodes[id].children.len() {
            let child = self.doc.dom.nodes[id].children[position];
            if Some(child) != summary {
                self.node(child, style, depth + 1, &mut context, &mut body);
            }
        }
        self.flush(&mut context, style, &mut body);
        bx.kind = Kind::Details { id: index, summary: Box::new(head), body, open };
        out.push(bx);
    }

    fn table(&mut self, id: Id, style: &TextStyle, depth: usize) -> Bx {
        let dom = &self.doc.dom;
        let mut row_nodes = Vec::new();
        let mut captions = Vec::new();
        let mut sizes: Vec<Option<Len>> = Vec::new();
        let mut frame = Bx::new(Kind::Block(Vec::new()));
        self.inline_css_box(id, style, &mut frame);
        for child in &dom.nodes[id].children {
            match dom.tag(*child) {
                "tr" => row_nodes.push((*child, false)),
                "caption" => captions.push(*child),
                section @ ("thead" | "tbody" | "tfoot") => {
                    let header = section == "thead";
                    let rows = dom.nodes[*child].children.iter().filter(|r| dom.tag(**r) == "tr");
                    row_nodes.extend(rows.map(|r| (*r, header)));
                }
                _ => {}
            }
        }
        let mut cell_style = style.clone();
        cell_style.align = Align::Start;
        // Columns still covered by cells spanning down from earlier rows.
        let mut covered: Vec<usize> = Vec::new();
        let mut rows = Vec::new();
        let mut columns = 0;
        // Rows with nothing but heading cells for a single row.
        let mut headings = Vec::new();
        for (row_node, header) in row_nodes {
            let mut names = true;
            let mut cells = Vec::new();
            let mut column = 0;
            for position in 0..self.doc.dom.nodes[row_node].children.len() {
                let node = self.doc.dom.nodes[row_node].children[position];
                let dom = &self.doc.dom;
                let tag = dom.tag(node);
                if tag != "td" && tag != "th" {
                    continue;
                }
                while covered.get(column).is_some_and(|left| *left > 0) {
                    column += 1;
                }
                let count = |name: &str, max: usize| {
                    dom.attr(node, name).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1).clamp(1, max)
                };
                let (span, down) = (count("colspan", 200), count("rowspan", 1000));
                names &= tag == "th" && down == 1;
                let mut own = cell_style.clone();
                if tag == "th" {
                    own.bold = true;
                    own.align = Align::Center;
                }
                let own = self.inline_style(node, tag, &own);
                let mut content = Bx::new(Kind::Block(Vec::new()));
                content.pad = [6.4, 9.6, 6.4, 9.6];
                content.border = [1.0; 4];
                self.inline_css_box(node, &own, &mut content);
                if let Some(width) = content.width.take().filter(|w| span == 1 && w.of(1.0) > 0.0) {
                    if sizes.len() <= column {
                        sizes.resize(column + 1, None);
                    }
                    sizes[column].get_or_insert(width);
                }
                let mut items = Vec::new();
                let gap = if cells.is_empty() { Gap::Line } else { Gap::Cell };
                self.children(node, &own, gap, depth + 1, &mut items);
                content.kind = Kind::Block(items);
                if covered.len() < column + span {
                    covered.resize(column + span, 0);
                }
                if down > 1 {
                    covered[column..column + span].fill(down);
                }
                let top = self.doc.dom.attr(node, "valign").is_some_and(|v| v.eq_ignore_ascii_case("top"));
                cells.push(Cell { content, column, span, rows: down, top });
                column += span;
            }
            columns = columns.max(column);
            covered.iter_mut().for_each(|left| *left = left.saturating_sub(1));
            rows.push(Row { cells, header, lines: self.doc.dom.source_lines(row_node) });
            headings.push(names);
        }
        // HTML tables often have no `<thead>`.
        if !rows.iter().any(|r: &Row| r.header) && !headings.iter().all(|names| *names) {
            rows.iter_mut().zip(headings).take_while(|(_, names)| *names).for_each(|(row, _)| row.header = true);
        }
        let mut caption = Vec::new();
        let mut caption_style = style.clone();
        caption_style.align = Align::Center;
        for node in captions {
            self.children(node, &caption_style, Gap::Paragraph, depth + 1, &mut caption);
        }
        sizes.resize(columns, None);
        let width = frame.width.filter(|w| w.of(1.0) > 0.0);
        let mut table = Bx::new(Kind::Table(Table { rows, columns, width, sizes, caption }));
        table.scroll = !self.print;
        table.align = match self.doc.dom.attr(id, "align") {
            Some(v) if v.eq_ignore_ascii_case("center") => Align::Center,
            Some(v) if v.eq_ignore_ascii_case("right") => Align::End,
            _ => style.align,
        };
        table
    }
}

fn ordinal(number: i64, kind: &str) -> String {
    if number < 1 {
        return number.to_string();
    }
    let alphabetic = |base: u8| {
        let mut n = number;
        let mut out = Vec::new();
        while n > 0 {
            n -= 1;
            out.push(base + (n % 26) as u8);
            n /= 26;
        }
        out.reverse();
        String::from_utf8(out).unwrap_or_default()
    };
    let roman = || {
        const PARTS: [(i64, &str); 13] = [
            (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"),
            (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
        ];
        let mut n = number;
        let mut out = String::new();
        for (value, text) in PARTS {
            while n >= value && out.len() < 64 {
                out.push_str(text);
                n -= value;
            }
        }
        out
    };
    match kind {
        "a" => alphabetic(b'a'),
        "A" => alphabetic(b'A'),
        "i" => roman(),
        "I" => roman().to_uppercase(),
        _ => number.to_string(),
    }
}

/// GitHub-style heading anchor.
pub fn slug(text: &str) -> String {
    text.trim()
        .to_lowercase()
        .chars()
        .filter_map(|c| match c {
            ' ' => Some('-'),
            c if c.is_alphanumeric() || c == '-' || c == '_' => Some(c),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinals_and_slugs() {
        assert_eq!(ordinal(27, "a"), "aa");
        assert_eq!(ordinal(1999, "I"), "MCMXCIX");
        assert_eq!(ordinal(-3, "a"), "-3");
        assert_eq!(slug("Hello, World & Co."), "hello-world--co");
    }
}
