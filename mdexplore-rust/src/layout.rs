//! Positions boxes at a given width and records everything needed to paint,
//! select, search and paginate the result.
use crate::{
    flow::{Bx, Flex, Flow, Justify, Kind, Len, Table},
    style::{Align, Chip, Ink},
    text::{Gap, InlineKind, NO_RAW, TextBlock},
};
use parley::PositionedLayoutItem;
use std::{collections::HashMap, ops::Range};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Glyph {
    pub id: u32,
    pub x: f32,
    pub y: f32,
    pub advance: f32,
    /// Document offset, or `NO_RAW`.
    pub raw: u32,
    /// Bytes of document text shown by this glyph's cluster.
    pub raw_len: u16,
}

#[derive(Debug, Clone)]
pub enum Item {
    Rect { rect: Rect, fill: Option<Ink>, border: [f32; 4], ink: Ink, dashed: bool, radius: f32 },
    Glyphs { glyphs: Range<u32>, font: u16, size: f32, bold: bool, skew: f32, ink: Ink },
    Rule { rect: Rect, ink: Ink },
    Media { index: usize, rect: Rect },
    Checkbox { rect: Rect, checked: bool },
    Triangle { rect: Rect, open: bool },
    Circle { rect: Rect, ink: Ink, filled: bool },
}

/// Something the pointer can interact with.
#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    Link(u32),
    Field(u32),
    Details(usize),
    Diagram(usize),
    Image(usize),
    Rating { area: u32, score: u32 },
    /// Horizontally scrollable code, by order of appearance, with content width.
    Scroll { id: usize, content: f32 },
}

#[derive(Debug, Clone)]
pub struct Hot {
    pub rect: Rect,
    pub target: Target,
}

#[derive(Debug, Clone)]
pub struct Line {
    pub rect: Rect,
    /// Range in `Laid::stops`.
    pub stops: Range<u32>,
    pub raw: Range<u32>,
    pub gap: Option<Gap>,
    /// Index of the scroll region containing the line.
    pub scroll: Option<usize>,
    pub baseline: f32,
}

/// A caret position: `x` is the left edge of the cluster starting at `raw`.
#[derive(Debug, Clone, Copy)]
pub struct Stop {
    pub x: f32,
    pub w: f32,
    pub raw: u32,
    pub raw_len: u16,
}

/// Position of a source block, for scroll restoration and copying.
#[derive(Debug, Clone)]
pub struct Block {
    pub rect: Rect,
    pub lines: Range<u32>,
}

/// A top-level box and the places where a page break may fall inside it.
#[derive(Debug, Clone)]
pub struct Section {
    pub y0: f32,
    pub y1: f32,
    pub keep: bool,
    pub keep_next: bool,
    /// Only a line between other sections.
    pub divider: bool,
    pub cuts: Vec<f32>,
    pub media: Option<usize>,
    /// Header rows of its tables, repeated on each printed page, and the ends
    /// of these tables.
    pub headers: Vec<(f32, f32, f32)>,
}

#[derive(Debug, Clone)]
pub struct Heading {
    pub level: u8,
    pub text: String,
    pub y: f32,
}

/// Entry in paint order with its vertical extent.
#[derive(Debug, Clone)]
pub struct Entry {
    pub y0: f32,
    pub y1: f32,
    pub item: Item,
    pub scroll: Option<usize>,
}

#[derive(Default, Clone)]
pub struct Laid {
    pub width: f32,
    pub height: f32,
    pub entries: Vec<Entry>,
    pub glyphs: Vec<Glyph>,
    pub lines: Vec<Line>,
    pub stops: Vec<Stop>,
    pub hots: Vec<Hot>,
    pub blocks: Vec<Block>,
    pub sections: Vec<Section>,
    pub anchors: HashMap<String, f32>,
    pub headings: Vec<Heading>,
    /// Characters of glyphs that show no document text, such as bullets.
    pub generated: HashMap<u32, String>,
    /// Clip rectangles of scrollable code, indexed by scroll id.
    pub scrolls: Vec<Rect>,
    /// Entry indexes by vertical bucket.
    pub(crate) buckets: Vec<Vec<u32>>,
}

const BUCKET: f32 = 256.0;

impl Laid {
    /// Entries that intersect a vertical range, in paint order.
    pub fn visible(&self, y0: f32, y1: f32) -> Vec<u32> {
        let first = (y0.max(0.0) / BUCKET) as usize;
        let last = ((y1.max(0.0) / BUCKET) as usize).min(self.buckets.len().saturating_sub(1));
        let mut out: Vec<u32> = (first..=last)
            .filter_map(|b| self.buckets.get(b))
            .flatten()
            .copied()
            .filter(|i| {
                let e = &self.entries[*i as usize];
                e.y1 >= y0 && e.y0 <= y1
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn index(&mut self) {
        let count = (self.height / BUCKET) as usize + 1;
        self.buckets = vec![Vec::new(); count];
        for (i, entry) in self.entries.iter().enumerate() {
            let first = ((entry.y0.max(0.0) / BUCKET) as usize).min(count - 1);
            let last = ((entry.y1.max(0.0) / BUCKET) as usize).min(count - 1);
            for bucket in &mut self.buckets[first..=last] {
                bucket.push(i as u32);
            }
        }
    }

    /// Document offset nearest to a point.
    pub fn hit(&self, x: f32, y: f32, scroll: &dyn Fn(usize) -> f32) -> Option<u32> {
        let distance = |line: &Line| {
            let dy = (line.rect.y - y).max(y - line.rect.bottom()).max(0.0);
            let dx = (line.rect.x - x).max(x - line.rect.right()).max(0.0);
            dy * 1000.0 + dx
        };
        let line = self
            .lines
            .iter()
            .filter(|l| l.raw.start != NO_RAW && !l.stops.is_empty())
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))?;
        let x = x + line.scroll.map_or(0.0, scroll);
        let stops = &self.stops[line.stops.start as usize..line.stops.end as usize];
        let mut best = None;
        for stop in stops.iter().filter(|s| s.raw != NO_RAW) {
            for (edge, raw) in [(stop.x, stop.raw), (stop.x + stop.w, stop.raw + u32::from(stop.raw_len))] {
                let d = (edge - x).abs();
                if best.is_none_or(|(b, _)| d < b) {
                    best = Some((d, raw));
                }
            }
        }
        best.map(|(_, raw)| raw)
    }

    /// Rectangles covering a range of document text, one or more per line.
    pub fn rects(&self, raw: &Range<u32>) -> Vec<(Rect, Option<usize>)> {
        let mut out: Vec<(Rect, Option<usize>)> = Vec::new();
        if raw.is_empty() {
            return out;
        }
        // Lines are in document order, so the affected ones are contiguous.
        let first = self.lines.partition_point(|l| l.raw.end <= raw.start);
        for line in &self.lines[first..] {
            if line.raw.start >= raw.end {
                break;
            }
            let mut current: Option<Rect> = None;
            for stop in &self.stops[line.stops.start as usize..line.stops.end as usize] {
                let inside = stop.raw != NO_RAW
                    && stop.raw < raw.end
                    && stop.raw + u32::from(stop.raw_len) > raw.start;
                if !inside {
                    out.extend(current.take().map(|r| (r, line.scroll)));
                    continue;
                }
                match &mut current {
                    // The padding of code within the text belongs to it.
                    Some(rect) if (-0.6..12.0).contains(&(stop.x - rect.right())) => rect.w = stop.x + stop.w - rect.x,
                    _ => {
                        out.extend(current.take().map(|r| (r, line.scroll)));
                        current = Some(Rect::new(stop.x, line.rect.y, stop.w, line.rect.h));
                    }
                }
            }
            out.extend(current.map(|r| (r, line.scroll)));
        }
        out
    }

    /// Vertical position of a document offset.
    pub fn y_of(&self, raw: u32) -> Option<f32> {
        let index = self.lines.partition_point(|l| l.raw.end <= raw);
        self.lines.get(index).or(self.lines.last()).map(|l| l.rect.y)
    }

    /// One-based source line shown at a vertical position.
    pub fn source_line_at(&self, y: f32) -> u32 {
        let mut best = 1.0_f32;
        for block in &self.blocks {
            if block.rect.y > y + 0.5 {
                break;
            }
            let span = (block.lines.end - block.lines.start).max(1) as f32;
            let part = ((y - block.rect.y) / block.rect.h.max(1.0)).clamp(0.0, 1.0);
            best = block.lines.start as f32 + 1.0 + (part * span).min(span - 1.0).floor();
        }
        best as u32
    }

    /// The line saved for a view whose top is at `y`: the first line of the
    /// innermost block there, else of the block above it. This is what the
    /// Python app saves and compares with.
    pub fn top_block_line(&self, y: f32) -> u32 {
        let first = |block: &Block| block.lines.start + 1;
        let mut crossing: Option<&Block> = None;
        let mut above: Option<&Block> = None;
        for block in self.blocks.iter().filter(|b| b.rect.h > 0.0) {
            if block.rect.y > y {
                continue;
            }
            if block.rect.bottom() > y {
                if crossing.is_none_or(|b| block.rect.y > b.rect.y) {
                    crossing = Some(block);
                }
            } else if above.is_none_or(|b| block.rect.bottom() >= b.rect.bottom()) {
                above = Some(block);
            }
        }
        crossing.or(above).map_or(1, first)
    }

    /// Where a view belongs that was saved at `y` with a line from
    /// [`Self::top_block_line`]. Heights differ a little between programs and
    /// window widths, so the line corrects the offset; inside a long block or a
    /// list only the offset tells the place.
    pub fn restored_y(&self, y: f32, line: u32, view: f32) -> f32 {
        if line <= 1 || self.top_block_line(y) == line {
            return y;
        }
        let same = || self.blocks.iter().filter(|b| b.rect.h > 0.0 && b.lines.start + 1 == line);
        let Some(own) = same().min_by(|a, b| a.rect.h.total_cmp(&b.rect.h)) else {
            return self.y_of_line(line);
        };
        let around = |rect: &Rect| rect.y <= y && y < rect.bottom();
        let near = (own.rect.y - y).abs() < view / 2.0;
        if around(&own.rect) || (!near && same().any(|b| around(&b.rect))) {
            y
        } else if y > own.rect.y && own.rect.h > view {
            own.rect.bottom() - view / 4.0
        } else {
            own.rect.y
        }
    }

    /// Vertical position of a one-based source line.
    pub fn y_of_line(&self, line: u32) -> f32 {
        let target = line.saturating_sub(1);
        let mut best = 0.0;
        for block in &self.blocks {
            if block.lines.start > target {
                break;
            }
            let span = (block.lines.end - block.lines.start).max(1) as f32;
            let part = ((target - block.lines.start) as f32 / span).min(1.0);
            best = block.rect.y + part * block.rect.h;
        }
        best
    }
}

/// Sizes that depend on loaded pictures and on interactive state.
pub trait Sizes {
    /// Natural size and, for formulas, the baseline from the top.
    fn media(&self, index: usize) -> Natural;
    /// Displayed height of a diagram's viewport at a given width.
    fn diagram(&self, index: usize, width: f32) -> f32;
    fn details_open(&self, _id: usize, default: bool) -> bool {
        default
    }
    fn image_max_height(&self) -> f32 {
        720.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Natural {
    pub w: f32,
    pub h: f32,
    pub baseline: Option<f32>,
    /// Formulas scale with the surrounding font; pictures do not.
    pub em: bool,
    pub capped: bool,
    /// Text in place of a picture that could not be loaded.
    pub label: bool,
}

struct Engine<'a> {
    out: Laid,
    sizes: &'a dyn Sizes,
    cuts: Vec<f32>,
    scroll: Option<usize>,
    first_media: Option<usize>,
    headers: Vec<(f32, f32, f32)>,
}

pub fn layout(flow: &mut Flow, width: f32, sizes: &dyn Sizes) -> Laid {
    let mut engine = Engine {
        out: Laid { width, ..Default::default() },
        sizes,
        cuts: Vec::new(),
        scroll: None,
        first_media: None,
        headers: Vec::new(),
    };
    let mut y = 0.0;
    let mut previous = 0.0;
    fn only_diagram(bx: &Bx) -> bool {
        match &bx.kind {
            Kind::Diagram { .. } => true,
            Kind::Block(items) => items.len() == 1 && only_diagram(&items[0]),
            _ => false,
        }
    }
    for (index, bx) in flow.boxes.iter_mut().enumerate() {
        let top = outer_top(bx);
        y += if index == 0 { top } else { f32::max(previous, top) };
        engine.cuts.clear();
        engine.first_media = None;
        let height = engine.place(bx, 0.0, y, width);
        let cuts = std::mem::take(&mut engine.cuts);
        engine.out.sections.push(Section {
            y0: y,
            y1: y + height,
            keep: bx.keep,
            keep_next: bx.keep_next,
            divider: matches!(&bx.kind, Kind::Block(inside) if inside.is_empty()) && height < 4.0,
            cuts,
            media: engine.first_media.filter(|_| only_diagram(bx)),
            headers: std::mem::take(&mut engine.headers),
        });
        y += height;
        previous = outer_bottom(bx);
    }
    engine.out.height = y + previous;
    engine.out.blocks.sort_by(|a, b| a.lines.start.cmp(&b.lines.start).then(b.lines.end.cmp(&a.lines.end)));
    engine.out.index();
    engine.out
}

/// Margin above a box after collapsing with its first child.
fn outer_top(bx: &Bx) -> f32 {
    if bx.pad[0] > 0.0 || bx.border[0] > 0.0 {
        return bx.margin[0];
    }
    match &bx.kind {
        Kind::Block(items) => items.first().map_or(bx.margin[0], |b| bx.margin[0].max(outer_top(b))),
        _ => bx.margin[0],
    }
}

fn outer_bottom(bx: &Bx) -> f32 {
    if bx.pad[2] > 0.0 || bx.border[2] > 0.0 || bx.height.is_some() || bx.min_height > 0.0 {
        return bx.margin[2];
    }
    match &bx.kind {
        Kind::Block(items) => items.last().map_or(bx.margin[2], |b| bx.margin[2].max(outer_bottom(b))),
        _ => bx.margin[2],
    }
}

impl Engine<'_> {
    fn push(&mut self, y0: f32, y1: f32, item: Item) {
        self.out.entries.push(Entry { y0, y1, item, scroll: self.scroll });
    }

    /// Lay a box out with its border edge at (`x`, `y`); returns its height.
    /// Vertical margins are the caller's business, horizontal ones are not.
    fn place(&mut self, bx: &mut Bx, x: f32, y: f32, available: f32) -> f32 {
        let x = x + bx.margin[3];
        let available = (available - bx.margin[1] - bx.margin[3]).max(1.0);
        let mut width = bx.width.map_or(available, |w| w.of(available)).min(available);
        if let Some(max) = bx.max_width {
            width = width.min(max);
        }
        if let Some(name) = &bx.anchor {
            self.out.anchors.entry(name.clone()).or_insert(y);
        }
        if let Some((level, text)) = &bx.heading {
            self.out.headings.push(Heading { level: *level, text: text.clone(), y });
        }
        let decoration = self.out.entries.len();
        let decorated = bx.back.is_some() || bx.border.iter().any(|b| *b > 0.0);
        if decorated {
            self.push(y, y, Item::Rule { rect: Rect::default(), ink: Ink::Fg });
        }
        // Lists in very narrow table cells need their room for the text.
        let indent = if bx.pad[3] > 20.0 && width < 100.0 { 20.0 } else { bx.pad[3] };
        let left = bx.border[3] + indent;
        let top = bx.border[0] + bx.pad[0];
        let inner = (width - left - bx.border[1] - bx.pad[1]).max(1.0);
        let table = match &mut bx.kind {
            Kind::Table(table) if bx.scroll => self.columns(table).iter().map(|c| c.0).sum::<f32>() + 1.0 > inner,
            _ => false,
        };
        let scrolls = bx.scroll && (table || !matches!(bx.kind, Kind::Table(_)));
        let scroll = (scrolls && self.scroll.is_none()).then(|| {
            let id = self.out.scrolls.len();
            self.out.scrolls.push(Rect::default());
            self.scroll = Some(id);
            id
        });
        let lines_before = self.out.lines.len();
        let content = self.content(bx, x + left, y + top, inner);
        let mut height = top + content + bx.pad[2] + bx.border[2];
        if table && scroll.is_some() {
            // Room for the scroll bar below the last row.
            height += 10.0;
        }
        height = height.max(bx.min_height);
        if let Some(fixed) = bx.height {
            height = height.max(fixed);
        }
        let rect = Rect::new(x, y, width, height);
        if let Some(id) = scroll {
            self.scroll = None;
            self.out.scrolls[id] =
                Rect::new(x + bx.border[3], y, width - bx.border[1] - bx.border[3], height);
            let frames = self.out.entries[decoration..].iter().filter_map(|e| match &e.item {
                Item::Rect { rect, .. } => Some(rect.right()),
                _ => None,
            });
            let lines = self.out.lines[lines_before..].iter().map(|l| l.rect.right());
            let content = lines.chain(frames).fold(0.0, f32::max) - x - left;
            if content > inner + 0.5 {
                self.out.hots.push(Hot { rect, target: Target::Scroll { id, content: content - inner } });
            }
        }
        if let Some(marker) = &bx.marker {
            // On the line of the item's first text.
            let own = marker.layout.lines().next().map_or(0.0, |l| l.metrics().baseline);
            let first = self.out.lines.get(lines_before).filter(|_| starts_with_text(bx));
            let top = first.map_or(y + first_line_offset(bx), |line| line.baseline - own);
            let marker = marker.clone();
            self.marker(&marker, x, top);
        }
        if decorated {
            let entry = &mut self.out.entries[decoration];
            entry.y1 = y + height;
            entry.item = Item::Rect {
                rect,
                fill: bx.back,
                border: bx.border,
                ink: bx.border_ink,
                dashed: bx.dashed,
                radius: bx.radius,
            };
        }
        if let Some(field) = bx.field {
            self.out.hots.push(Hot { rect, target: Target::Field(field) });
        }
        if let Some(lines) = &bx.lines {
            self.out.blocks.push(Block { rect, lines: lines.clone() });
        }
        height
    }

    fn stack(&mut self, items: &mut [Bx], x: f32, y: f32, width: f32, collapse: bool) -> f32 {
        let mut at = y;
        let mut previous = 0.0;
        let last = items.len().saturating_sub(1);
        for (index, item) in items.iter_mut().enumerate() {
            let top = outer_top(item);
            // The first margin already moved the parent when it collapses.
            at += match (index, collapse) {
                (0, true) => 0.0,
                (0, false) => top,
                _ => f32::max(previous, top),
            };
            if index > 0 {
                self.cuts.push(at);
            }
            at += self.place(item, x, at, width);
            previous = outer_bottom(item);
            if index == last && !collapse {
                at += previous;
            }
        }
        at - y
    }

    fn content(&mut self, bx: &mut Bx, x: f32, y: f32, width: f32) -> f32 {
        let align = bx.align;
        let open_edges = bx.pad[0] == 0.0 && bx.border[0] == 0.0;
        match &mut bx.kind {
            Kind::Block(items) => self.stack(items, x, y, width, open_edges),
            Kind::Text(block) => self.text(block, x, y, width),
            Kind::Table(table) => self.table(table, x, y, width, align),
            Kind::Flex(flex) => self.flex(flex, x, y, width),
            Kind::Grid { columns, gap, items } => {
                let (columns, gap) = (*columns, *gap);
                let cell = ((width - gap * (columns as f32 - 1.0)) / columns as f32).max(1.0);
                let mut at = y;
                for row in items.chunks_mut(columns) {
                    if at > y {
                        at += gap;
                        self.cuts.push(at);
                    }
                    let mut tallest = 0.0_f32;
                    for (i, item) in row.iter_mut().enumerate() {
                        let cuts = self.cuts.len();
                        tallest = tallest.max(self.place(item, x + i as f32 * (cell + gap), at, cell));
                        self.cuts.truncate(cuts);
                    }
                    at += tallest;
                }
                at - y
            }
            Kind::Diagram { media } => {
                let height = self.sizes.diagram(*media, width);
                let rect = Rect::new(x, y, width, height);
                self.first_media.get_or_insert(*media);
                self.push(y, y + height, Item::Media { index: *media, rect });
                self.out.hots.push(Hot { rect, target: Target::Diagram(*media) });
                height
            }
            Kind::Media { media, raw } => {
                let (w, h, _) = self.fit(*media, None, None, None, 16.0, width);
                let offset = match align {
                    Align::Center => (width - w) / 2.0,
                    Align::End => width - w,
                    _ => 0.0,
                };
                let rect = Rect::new(x + offset.max(0.0), y, w, h);
                self.first_media.get_or_insert(*media);
                self.push(y, y + h, Item::Media { index: *media, rect });
                self.out.hots.push(Hot { rect, target: Target::Image(*media) });
                if raw.0 != NO_RAW {
                    let stop = self.out.stops.len() as u32;
                    self.out.stops.push(Stop { x: rect.x, w, raw: raw.0, raw_len: raw.1 });
                    self.out.lines.push(Line {
                        rect,
                        stops: stop..stop + 1,
                        raw: raw.0..raw.0 + u32::from(raw.1),
                        gap: Some(Gap::Paragraph),
                        scroll: self.scroll,
                        baseline: rect.bottom(),
                    });
                }
                h
            }
            Kind::Slider { position } => {
                let track = Rect::new(x, y + 7.0, width, 8.0);
                let ink = |hex| Ink::Rgb(crate::style::Rgba::hex(hex));
                let bar = |rect, fill, radius| Item::Rect {
                    rect, fill: Some(fill), border: [0.0; 4], ink: Ink::Fg, dashed: false, radius,
                };
                self.push(y, y + 22.0, bar(track, ink(0xcccccc), 4.0));
                let knob = Rect::new(x + width * position.clamp(0.0, 1.0) - 9.0, y + 2.0, 18.0, 18.0);
                self.push(y, y + 22.0, bar(knob, ink(0x333333), 9.0));
                22.0
            }
            Kind::Rating { area, score, label } => {
                let rect = Rect::new(x, y, width, 35.0);
                self.out.hots.push(Hot { rect, target: Target::Rating { area: *area, score: *score } });
                let offset = (35.0 - label.line_height) / 2.0;
                self.text(label, x, y + offset, width);
                35.0
            }
            Kind::Details { id, summary, body, open } => {
                let open = self.sizes.details_open(*id, *open);
                let head = self.place(summary, x, y, width);
                self.push(y, y + 24.0, Item::Triangle { rect: Rect::new(x, y + 7.0, 11.0, 11.0), open });
                self.out.hots.push(Hot { rect: Rect::new(x, y, width, head), target: Target::Details(*id) });
                if !open {
                    return head;
                }
                self.cuts.push(y + head);
                head + self.stack(body, x, y + head, width, false)
            }
        }
    }

    /// Displayed size and baseline of a picture or formula.
    fn fit(
        &self,
        index: usize,
        w: Option<Len>,
        h: Option<f32>,
        max: Option<Len>,
        em: f32,
        available: f32,
    ) -> (f32, f32, f32) {
        let natural = self.sizes.media(index);
        let scale = if natural.em { em } else { 1.0 };
        let (nw, nh) = ((natural.w * scale).max(1.0), (natural.h * scale).max(1.0));
        // A share of a width that is not known yet says nothing.
        let known = |l: &Len| matches!(l, Len::Px(_)) || available < f32::MAX;
        let w = w.filter(known).map(|w| w.of(available));
        let available = max.filter(known).map_or(available, |m| m.of(available).min(available));
        let (w, h) = if natural.label { (w.map(|w| w.max(nw)), h.map(|h| h.max(nh))) } else { (w, h) };
        let (mut fw, mut fh) = match (w, h) {
            (Some(w), Some(h)) => (w, h),
            (Some(w), None) => (w, nh * w / nw),
            (None, Some(h)) => (nw * h / nh, h),
            (None, None) => (nw, nh),
        };
        if fw > available {
            fh *= available / fw;
            fw = available;
        }
        let max = self.sizes.image_max_height();
        if natural.capped && fh > max {
            fw *= max / fh;
            fh = max;
        }
        (fw, fh, natural.baseline.map_or(fh, |b| b * scale * fh / nh))
    }

    fn marker(&mut self, marker: &TextBlock, x: f32, y: f32) {
        // Bullets are drawn as shapes, like browsers do.
        if let ("•" | "◦" | "▪", Some(line)) = (marker.text.as_str(), marker.layout.lines().next()) {
            let em = marker.line_height / 1.55;
            let (size, middle) = (0.375 * em, y + line.metrics().baseline - 0.32 * em);
            let rect = Rect { x: x - 0.75 * em - size, y: middle - size / 2.0, w: size, h: size };
            let ink = Ink::Fg;
            let item = match marker.text.as_str() {
                "▪" => Item::Rule { rect, ink },
                shape => Item::Circle { rect, ink, filled: shape == "•" },
            };
            self.push(rect.y, rect.y + size, item);
            return;
        }
        let width = marker.layout.width();
        self.lines_of(marker, x - width - 7.0, y, false);
    }

    fn text(&mut self, block: &mut TextBlock, x: f32, y: f32, width: f32) -> f32 {
        for index in 0..block.inlines.len() {
            if let InlineKind::Media { index: media, width: w, height: h, max } = block.inlines[index].kind {
                let em = block.line_height / 1.55;
                let (w, h, baseline) = self.fit(media, w, h, max, em, width);
                self.first_media.get_or_insert(media);
                block.resize_inline(index, w, h, baseline);
            }
        }
        block.wrap_to(Some(width));
        self.lines_of(block, x, y, true);
        block.layout.height()
    }

    fn lines_of(&mut self, block: &TextBlock, x: f32, y: f32, record: bool) {
        for (number, line) in block.layout.lines().enumerate() {
            let metrics = line.metrics();
            let (top, bottom) = (y + metrics.block_min_coord, y + metrics.block_max_coord);
            if number > 0 && record {
                self.cuts.push(top);
            }
            let first_stop = self.out.stops.len() as u32;
            let mut cursor = crate::text::Cursor::default();
            for item in line.items() {
                match item {
                    PositionedLayoutItem::InlineBox(inline) => {
                        if let InlineKind::Checkbox { field: Some(_), .. } = block.inlines[inline.id as usize].kind {
                            // The outline of a form field goes around its checkbox too.
                            let paint = crate::text::Paint {
                                back: Some(Ink::FieldBg),
                                chip: Chip::Field,
                                ..Default::default()
                            };
                            let size = block.line_height / 1.55;
                            self.chip(&paint, (x + inline.x, inline.width), y + metrics.baseline, size, (top, bottom));
                        }
                        self.inline(block, inline.id as usize, x + inline.x, y + inline.y, top, bottom);
                    }
                    PositionedLayoutItem::GlyphRun(run) => self.run(block, &run, &mut cursor, (x, y), (top, bottom)),
                }
            }
            if !record {
                self.out.stops.truncate(first_stop as usize);
                continue;
            }
            let stops = &mut self.out.stops[first_stop as usize..];
            stops.sort_by(|a, b| a.x.total_cmp(&b.x));
            let mut raw = NO_RAW..0;
            let mut extent = (f32::MAX, f32::MIN);
            for stop in stops.iter() {
                extent = (extent.0.min(stop.x), extent.1.max(stop.x + stop.w));
                if stop.raw != NO_RAW {
                    raw.start = raw.start.min(stop.raw);
                    raw.end = raw.end.max(stop.raw + u32::from(stop.raw_len));
                }
            }
            if raw.start == NO_RAW {
                // Blank or generated line: keep document order for searching.
                let at = self.out.lines.last().map_or(block.raw.start, |l| l.raw.end);
                raw = at..at;
            }
            if extent.0 > extent.1 {
                extent = (x, x);
            }
            self.out.lines.push(Line {
                rect: Rect::new(extent.0, top, extent.1 - extent.0, bottom - top),
                stops: first_stop..self.out.stops.len() as u32,
                raw,
                gap: (number == 0).then_some(block.gap),
                scroll: self.scroll,
                baseline: y + metrics.baseline,
            });
        }
    }

    fn inline(&mut self, block: &TextBlock, id: usize, x: f32, y: f32, top: f32, bottom: f32) {
        let inline = &block.inlines[id];
        let rect = Rect::new(x, y, inline.width, inline.height);
        match inline.kind {
            InlineKind::Pad => {}
            InlineKind::Media { index, .. } => {
                self.push(rect.y.min(top), rect.bottom().max(bottom), Item::Media { index, rect });
                self.out.hots.push(Hot { rect, target: Target::Image(index) });
                let (raw, raw_len) = inline.raw;
                if raw != NO_RAW {
                    self.out.stops.push(Stop { x, w: inline.width, raw, raw_len });
                }
            }
            InlineKind::Checkbox { checked, field } => {
                let rect = Rect::new(x + 2.0, y, 13.0, 13.0);
                self.push(top, bottom, Item::Checkbox { rect, checked });
                if let Some(field) = field {
                    self.out.hots.push(Hot { rect, target: Target::Field(field) });
                }
            }
        }
    }

    fn run(
        &mut self,
        block: &TextBlock,
        glyph_run: &parley::layout::GlyphRun<'_, crate::text::Paint>,
        cursor: &mut crate::text::Cursor,
        (x, y): (f32, f32),
        (top, bottom): (f32, f32),
    ) {
        let run = glyph_run.run();
        let paint = &glyph_run.style().brush;
        let (font, bold) = TextBlock::font_of(run);
        let skew = run.synthesis().skew().unwrap_or(0.0);
        let size = run.font_size();
        let baseline = y + glyph_run.baseline() - paint.shift;
        let left = x + glyph_run.offset();
        let width = glyph_run.advance();
        self.chip(paint, (left, width), baseline, size, (top, bottom));

        // Clusters in visual order give the text positions of this run.
        let start = self.out.glyphs.len() as u32;
        let mut pen = left;
        let mut cluster = 0..0;
        for (glyph, text) in crate::text::glyphs_with_text(glyph_run, cursor) {
            let raw = block.to_raw(text.start);
            let raw_end = block.to_raw_end(text.end);
            let raw_len = if raw == NO_RAW { 0 } else { raw_end.saturating_sub(raw).min(65535) as u16 };
            let shown = block.text.get(text.clone()).unwrap_or_default();
            if raw == NO_RAW && shown.starts_with(['\u{2060}', '\u{200b}']) {
                pen += glyph.advance;
                continue;
            }
            // Shown for nothing, or for something else, in the document text.
            let differs = raw_len == 0 || (text.len() != usize::from(raw_len) && !shown.starts_with(char::is_whitespace));
            if differs && !shown.is_empty() && text != cluster {
                self.out.generated.insert(self.out.glyphs.len() as u32, shown.to_owned());
            }
            cluster = text.clone();
            self.out.glyphs.push(Glyph {
                id: glyph.id,
                x: pen + glyph.x,
                y: baseline + glyph.y,
                advance: glyph.advance,
                raw,
                raw_len,
            });
            match self.out.stops.last_mut() {
                // Several glyphs may belong to one cluster.
                Some(last) if raw != NO_RAW && last.raw == raw && last.raw_len == raw_len && pen >= last.x => {
                    last.w = pen + glyph.advance - last.x;
                }
                _ => self.out.stops.push(Stop { x: pen, w: glyph.advance, raw, raw_len }),
            }
            pen += glyph.advance;
        }
        let end = self.out.glyphs.len() as u32;
        let (y0, y1) = (top.min(baseline - size * 1.2), bottom.max(baseline + size * 0.4));
        if start < end {
            self.push(y0, y1, Item::Glyphs { glyphs: start..end, font, size, bold, skew, ink: paint.ink });
        }
        if paint.underline {
            let thickness = (size / 16.0).max(1.0);
            let rect = Rect::new(left, baseline + size * 0.11, width, thickness);
            self.push(y0, y1, Item::Rule { rect, ink: paint.ink });
        }
        if paint.strike {
            let thickness = (size / 16.0).max(1.0);
            let rect = Rect::new(left, baseline - size * 0.3, width, thickness);
            self.push(y0, y1, Item::Rule { rect, ink: paint.ink });
        }
        let rect = Rect::new(left, top, width, bottom - top);
        if let Some(link) = paint.link {
            self.out.hots.push(Hot { rect, target: Target::Link(link) });
        }
        if let Some(field) = paint.field {
            self.out.hots.push(Hot { rect, target: Target::Field(field) });
        }
    }

    fn chip(&mut self, paint: &crate::text::Paint, (x, w): (f32, f32), baseline: f32, size: f32, (top, bottom): (f32, f32)) {
        let Some(back) = paint.back else { return };
        let (ascent, descent) = (size * 1.069, size * 0.293);
        let (pad_x, pad_y, radius, border) = match paint.chip {
            Chip::Code => (5.6, 1.6, 4.0, 0.0),
            Chip::Field => (7.0, 3.0, 4.0, 1.0),
            Chip::Key => (4.0, 1.0, 3.0, 1.0),
            Chip::Flat | Chip::None => (0.0, 0.0, 0.0, 0.0),
        };
        let rect = Rect::new(x - pad_x, baseline - ascent - pad_y, w + 2.0 * pad_x, ascent + descent + 2.0 * pad_y);
        // Neighbouring runs of one chip merge into a single shape.
        if let Some(Entry { item: Item::Rect { rect: last, fill, .. }, .. }) = self
            .out
            .entries
            .iter_mut()
            .rev()
            .take(4)
            .find(|e| matches!(&e.item, Item::Rect { .. }))
        {
            let touching = (last.right() - pad_x - x).abs() < 0.6 && (last.y - rect.y).abs() < 1.5;
            if *fill == Some(back) && touching {
                last.w = rect.right() - last.x;
                return;
            }
        }
        self.push(top.min(rect.y), bottom.max(rect.bottom()), Item::Rect {
            rect,
            fill: Some(back),
            border: [border; 4],
            ink: Ink::FieldBorder,
            dashed: paint.chip == Chip::Field,
            radius,
        });
    }

    fn flex(&mut self, flex: &mut Flex, x: f32, y: f32, width: f32) -> f32 {
        if flex.column {
            let mut at = y;
            for (index, item) in flex.items.iter_mut().enumerate() {
                if index > 0 {
                    at += flex.gap;
                    self.cuts.push(at);
                }
                at += item.margin[0] + self.place(item, x, at + item.margin[0], width) + item.margin[2];
            }
            return at - y;
        }
        let mut widths: Vec<f32> = flex
            .items
            .iter_mut()
            .map(|item| match item.width {
                Some(w) => w.of(width).min(width),
                None => self.widths(item).1.min(width),
            })
            .collect();
        // Group into rows, then share out free space or shrink to fit.
        let mut rows: Vec<Range<usize>> = Vec::new();
        let mut start = 0;
        let mut used = 0.0;
        for (index, w) in widths.iter().enumerate() {
            let needed = if index == start { *w } else { used + flex.gap + w };
            if flex.wrap && index > start && needed > width + 0.5 {
                rows.push(start..index);
                (start, used) = (index, *w);
            } else {
                used = needed;
            }
        }
        rows.push(start..widths.len());
        let mut at = y;
        for row in rows.into_iter().filter(|r| !r.is_empty()) {
            let gaps = flex.gap * (row.len() as f32 - 1.0);
            let total: f32 = widths[row.clone()].iter().sum();
            let free = width - gaps - total;
            let grow: f32 = flex.items[row.clone()].iter().map(|b| b.grow).sum();
            if free < 0.0 {
                let factor = ((width - gaps) / total.max(1.0)).max(0.0);
                widths[row.clone()].iter_mut().for_each(|w| *w = (*w * factor).max(1.0));
            } else if grow > 0.0 {
                for i in row.clone() {
                    widths[i] += free * flex.items[i].grow / grow;
                }
            }
            let free = (width - gaps - widths[row.clone()].iter().sum::<f32>()).max(0.0);
            let (mut pen, spread) = match flex.justify {
                Justify::Start => (x, 0.0),
                Justify::Center => (x + free / 2.0, 0.0),
                Justify::End => (x + free, 0.0),
                Justify::Between if row.len() > 1 => (x, free / (row.len() as f32 - 1.0)),
                Justify::Between => (x, 0.0),
            };
            if at > y {
                at += flex.gap;
                self.cuts.push(at);
            }
            let cuts = self.cuts.len();
            let heights: Vec<f32> = row.clone().map(|i| self.measure(&mut flex.items[i], widths[i])).collect();
            let tallest = heights.iter().copied().fold(0.0, f32::max);
            for (i, h) in row.zip(heights) {
                let shift = if flex.center { (tallest - h) / 2.0 } else { 0.0 };
                self.place(&mut flex.items[i], pen, at + shift, widths[i]);
                pen += widths[i] + flex.gap + spread;
            }
            self.cuts.truncate(cuts);
            at += tallest;
        }
        at - y
    }

    /// Height of a box at a width, without recording anything.
    fn measure(&mut self, bx: &mut Bx, width: f32) -> f32 {
        let mut probe = Engine {
            out: Laid::default(),
            sizes: self.sizes,
            cuts: Vec::new(),
            scroll: None,
            first_media: None,
            headers: Vec::new(),
        };
        probe.place(bx, 0.0, 0.0, width)
    }

    /// Narrowest and preferred width of a box, including its edges.
    fn widths(&self, bx: &mut Bx) -> (f32, f32) {
        let edges = bx.margin[1] + bx.margin[3] + bx.pad[1] + bx.pad[3] + bx.border[1] + bx.border[3];
        let (min, max) = match &mut bx.kind {
            Kind::Block(items) | Kind::Grid { items, .. } => items
                .iter_mut()
                .map(|b| self.widths(b))
                .fold((0.0, 0.0), |a: (f32, f32), b| (a.0.max(b.0), a.1.max(b.1))),
            Kind::Flex(flex) => {
                let gaps = flex.gap * (flex.items.len() as f32 - 1.0).max(0.0);
                let column = flex.column;
                let all = flex.items.iter_mut().map(|b| self.widths(b));
                let (min, max) = all.fold((0.0, 0.0), |a: (f32, f32), b| {
                    (a.0.max(b.0), if column { a.1.max(b.1) } else { a.1 + b.1 })
                });
                (min, if column { max } else { max + gaps })
            }
            Kind::Text(block) => {
                let mut media_min = 0.0_f32;
                for index in 0..block.inlines.len() {
                    if let InlineKind::Media { index: media, width, height, max } = block.inlines[index].kind {
                        let em = block.line_height / 1.55;
                        let (w, h, baseline) = self.fit(media, width, height, max, em, f32::MAX);
                        block.resize_inline(index, w, h, baseline);
                        media_min = media_min.max(w.min(120.0));
                    }
                }
                let widths = block.layout.calculate_content_widths();
                let has_media = media_min > 0.0;
                let min = if has_media { widths.min.min(media_min) } else { widths.min };
                (if block.wrap { min } else { widths.max }, widths.max.ceil() + 0.5)
            }
            Kind::Table(table) => {
                let columns = self.columns(table);
                let edge = 1.0;
                (
                    columns.iter().map(|c| c.0).sum::<f32>() + edge,
                    columns.iter().map(|c| c.1).sum::<f32>() + edge,
                )
            }
            Kind::Diagram { .. } => (120.0, 600.0),
            Kind::Media { media, .. } => {
                let (w, _, _) = self.fit(*media, None, None, None, 16.0, f32::MAX);
                (w.min(120.0), w)
            }
            Kind::Slider { .. } => (80.0, 160.0),
            Kind::Rating { .. } => (24.0, 48.0),
            Kind::Details { summary, body, .. } => body
                .iter_mut()
                .map(|b| self.widths(b))
                .chain([self.widths(summary)])
                .fold((0.0, 0.0), |a: (f32, f32), b| (a.0.max(b.0), a.1.max(b.1))),
        };
        (min + edges, max + edges)
    }

    /// Minimum and preferred width of each column.
    fn columns(&self, table: &mut Table) -> Vec<(f32, f32)> {
        let mut columns = vec![(0.0_f32, 0.0_f32); table.columns.max(1)];
        let mut spanning = Vec::new();
        for row in &mut table.rows {
            for cell in &mut row.cells {
                // Collapsed borders are shared between neighbours.
                let (min, max) = self.widths(&mut cell.content);
                let (min, max) = (min - 1.0, max - 1.0);
                if cell.span == 1 {
                    let column = &mut columns[cell.column];
                    *column = (column.0.max(min), column.1.max(max));
                } else {
                    spanning.push((cell.column, cell.span, min, max));
                }
            }
        }
        for (first, span, min, max) in spanning {
            let end = (first + span).min(columns.len());
            let part = &mut columns[first..end];
            let count = part.len().max(1) as f32;
            let short = (
                (min - part.iter().map(|c| c.0).sum::<f32>()).max(0.0) / count,
                (max - part.iter().map(|c| c.1).sum::<f32>()).max(0.0) / count,
            );
            part.iter_mut().for_each(|c| *c = (c.0 + short.0, c.1 + short.1));
        }
        for (column, size) in columns.iter_mut().zip(&table.sizes) {
            if let Some(Len::Px(width)) = size {
                column.1 = *width;
            }
        }
        columns.iter_mut().for_each(|c| c.1 = c.1.max(c.0));
        columns
    }

    fn table(&mut self, table: &mut Table, x: f32, y: f32, available: f32, align: Align) -> f32 {
        let columns = self.columns(table);
        let min: f32 = columns.iter().map(|c| c.0).sum::<f32>() + 1.0;
        let max: f32 = columns.iter().map(|c| c.1).sum::<f32>() + 1.0;
        let asked = asked_width(table, &columns, available).filter(|w| *w >= min);
        let widths: Vec<f32> = if let Some(total) = asked {
            shared_widths(&columns, &table.sizes, total - 1.0)
        } else if max <= available {
            columns.iter().map(|c| c.1).collect()
        } else if min < available {
            let factor = (available - min) / (max - min).max(1.0);
            columns.iter().map(|c| c.0 + (c.1 - c.0) * factor).collect()
        } else if self.scroll.is_some() {
            columns.iter().map(|c| c.0 + 1.0).collect()
        } else {
            // Too many columns: narrow the widest ones first, so that short
            // words stay whole for as long as possible.
            let cap = widest_cap(columns.iter().map(|c| c.0), available - 1.0);
            columns.iter().map(|c| c.0.min(cap)).collect()
        };
        let total = widths.iter().sum::<f32>() + 1.0;
        let x = match align {
            Align::Center => x + ((available - total) / 2.0).max(0.0),
            Align::End => x + (available - total).max(0.0),
            _ => x,
        };
        let above = y;
        let words = table.caption.iter_mut().map(|b| self.widths(b).0).fold(0.0, f32::max);
        let y = y + self.stack(&mut table.caption, x, y, total.max(words.ceil()).min(available), false);
        let mut left = vec![x];
        for w in &widths {
            left.push(left[left.len() - 1] + w);
        }
        let count = table.rows.len();
        let cell_width = |column: usize, span: usize| {
            left[(column + span).min(widths.len())] - left[column.min(widths.len())] + 1.0
        };
        // Row heights: single-row cells first, then widen for spanning cells.
        let mut heights = vec![0.0_f32; count];
        let mut natural = Vec::with_capacity(count);
        for (r, row) in table.rows.iter_mut().enumerate() {
            let mut own = Vec::with_capacity(row.cells.len());
            for cell in &mut row.cells {
                let h = self.measure(&mut cell.content, cell_width(cell.column, cell.span));
                if cell.rows == 1 {
                    heights[r] = heights[r].max(h - 1.0);
                }
                own.push(h);
            }
            natural.push(own);
        }
        for (r, row) in table.rows.iter().enumerate() {
            for (cell, h) in row.cells.iter().zip(&natural[r]) {
                let end = (r + cell.rows).min(count);
                if cell.rows > 1 {
                    let have: f32 = heights[r..end].iter().sum();
                    heights[end - 1] += (h - 1.0 - have).max(0.0);
                }
            }
        }
        let mut tops = vec![y];
        for h in &heights {
            tops.push(tops[tops.len() - 1] + h);
        }
        let head = table.rows.iter().take_while(|r| r.header).count();
        for (r, row) in table.rows.iter_mut().enumerate() {
            // Header rows stay with the first row below them.
            if r > head {
                self.cuts.push(tops[r]);
            }
            let cuts = self.cuts.len();
            for (cell, h) in row.cells.iter_mut().zip(&natural[r]) {
                let end = (r + cell.rows).min(count);
                let height = tops[end] - tops[r] + 1.0;
                // Nobody looks for the text of a very tall row in its middle, and
                // lines that start together can be divided into pages.
                let shift = if cell.top || height > 700.0 { 0.0 } else { ((height - h) / 2.0).max(0.0) };
                let width = cell_width(cell.column, cell.span);
                let frame = Rect::new(left[cell.column.min(widths.len())], tops[r], width, height);
                let content = &mut cell.content;
                self.push(tops[r], tops[r] + height, Item::Rect {
                    rect: frame,
                    fill: content.back,
                    border: content.border,
                    ink: content.border_ink,
                    dashed: content.dashed,
                    radius: 0.0,
                });
                // The frame is drawn at full row height, so place without it.
                let saved = (std::mem::replace(&mut content.border, [0.0; 4]), content.back.take());
                for (pad, border) in content.pad.iter_mut().zip(saved.0) {
                    *pad += border;
                }
                self.place(content, frame.x, tops[r] + shift, width);
                for (pad, border) in content.pad.iter_mut().zip(saved.0) {
                    *pad -= border;
                }
                (content.border, content.back) = saved;
            }
            self.cuts.truncate(cuts);
            if let Some(lines) = &row.lines {
                let rect = Rect::new(x, tops[r], total, heights[r]);
                self.out.blocks.push(Block { rect, lines: lines.clone() });
            }
        }
        if head > 0 && head < count {
            self.headers.push((y, tops[head] + 1.0, tops[count]));
        }
        tops[count] - above + if count > 0 { 1.0 } else { 0.0 }
    }
}

/// Width a table should get when the document asks for widths.
fn asked_width(table: &Table, columns: &[(f32, f32)], available: f32) -> Option<f32> {
    let edge = 1.0;
    if let Some(width) = table.width {
        return Some(width.of(available).min(available));
    }
    // Wide enough for the content of every column at its share.
    let (mut shares, mut rest, mut wanted) = (0.0, 0.0, 0.0_f32);
    for (column, size) in columns.iter().zip(&table.sizes) {
        match size {
            Some(Len::Pct(share)) => {
                shares += share / 100.0;
                wanted = wanted.max(column.1 * 100.0 / share.max(1.0));
            }
            _ => rest += column.1,
        }
    }
    if shares <= 0.0 {
        return None;
    }
    if rest > 0.0 {
        wanted = wanted.max(rest / (1.0 - shares).max(0.01));
    }
    Some((wanted + edge).min(available))
}

/// Column widths that add up to `total`, following the shares asked for.
fn shared_widths(columns: &[(f32, f32)], sizes: &[Option<Len>], total: f32) -> Vec<f32> {
    let share = |i: usize| match sizes.get(i) {
        Some(Some(Len::Pct(share))) => Some(share / 100.0),
        _ => None,
    };
    let fixed = |i: usize| matches!(sizes.get(i), Some(Some(Len::Px(_))));
    let sum: f32 = (0..columns.len()).filter_map(share).sum();
    let mut widths: Vec<f32> =
        columns.iter().enumerate().map(|(i, c)| share(i).map_or(c.0, |s| (s / sum.max(1.0) * total).max(c.0))).collect();
    // What the others need, then what they would like, then what is left.
    let mut left = total - widths.iter().sum::<f32>();
    if left < 0.0 {
        // The shares leave too little for the other columns.
        let spare: f32 = widths.iter().zip(columns).map(|(w, c)| w - c.0).sum();
        let part = (-left / spare.max(1.0)).min(1.0);
        widths.iter_mut().zip(columns).for_each(|(w, c)| *w -= (*w - c.0) * part);
        return widths;
    }
    let wish = |widths: &[f32], i: usize| if share(i).is_none() { (columns[i].1 - widths[i]).max(0.0) } else { 0.0 };
    let wishes: Vec<f32> = (0..columns.len()).map(|i| wish(&widths, i)).collect();
    let wanted: f32 = wishes.iter().sum();
    let part = (left / wanted.max(0.001)).min(1.0);
    widths.iter_mut().zip(&wishes).for_each(|(w, wish)| *w += wish * part);
    left -= wanted * part;
    if left > 0.01 {
        let free: Vec<usize> = (0..columns.len()).filter(|i| share(*i).is_none() && !fixed(*i)).collect();
        let takers = if free.is_empty() { (0..columns.len()).collect() } else { free };
        let sum: f32 = takers.iter().map(|i| widths[*i].max(1.0)).sum();
        for i in takers {
            widths[i] += left * widths[i].max(1.0) / sum;
        }
    }
    widths
}

/// Largest cap that brings the sum of the capped values down to `total`.
fn widest_cap(values: impl Iterator<Item = f32>, total: f32) -> f32 {
    let mut values: Vec<f32> = values.collect();
    values.sort_by(f32::total_cmp);
    let mut left = total.max(1.0);
    let count = values.len();
    for (i, value) in values.iter().enumerate() {
        let share = left / (count - i) as f32;
        if *value > share {
            return share.max(1.0);
        }
        left -= value;
    }
    f32::MAX
}

/// The four sides of a border as filled rectangles.
pub fn border_rects(rect: &Rect, border: &[f32; 4]) -> impl Iterator<Item = Rect> {
    let [top, right, bottom, left] = *border;
    [
        Rect::new(rect.x, rect.y, rect.w, top),
        Rect::new(rect.right() - right, rect.y, right, rect.h),
        Rect::new(rect.x, rect.bottom() - bottom, rect.w, bottom),
        Rect::new(rect.x, rect.y, left, rect.h),
    ]
    .into_iter()
    .filter(|r| r.w > 0.0 && r.h > 0.0)
}

fn starts_with_text(bx: &Bx) -> bool {
    match &bx.kind {
        Kind::Block(items) => items.first().is_some_and(starts_with_text),
        Kind::Text(_) | Kind::Table(_) | Kind::Details { .. } => true,
        _ => false,
    }
}

/// Distance from a list item's top to its first line of text.
fn first_line_offset(bx: &Bx) -> f32 {
    let own = bx.border[0] + bx.pad[0];
    match &bx.kind {
        Kind::Block(items) => own + items.first().map_or(0.0, first_line_offset),
        _ => own,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_lines_name_blocks_and_offsets_places_inside_them() {
        let block = |y: f32, h: f32, lines: Range<u32>| Block { rect: Rect::new(0.0, y, 100.0, h), lines };
        // A paragraph, a list of three items with gaps, long code, a paragraph.
        let blocks = vec![
            block(0.0, 20.0, 0..1),
            block(40.0, 100.0, 2..5),
            block(40.0, 20.0, 2..3),
            block(70.0, 20.0, 3..4),
            block(100.0, 40.0, 4..5),
            block(200.0, 5000.0, 6..306),
            block(5220.0, 20.0, 307..308),
        ];
        let laid = Laid { blocks, ..Default::default() };
        let line = |y: f32| laid.top_block_line(y);
        assert_eq!([line(5.0), line(30.0), line(75.0), line(3000.0), line(5210.0), line(5230.0)], [1, 1, 4, 7, 7, 308]);
        // Between two items the whole list is on top.
        assert_eq!(line(65.0), 3);
        let view = 900.0;
        // An unchanged layout keeps the offset, wherever the line is.
        for y in [5.0, 65.0, 75.0, 3000.0, 5210.0] {
            assert_eq!(laid.restored_y(y, line(y), view), y);
        }
        // A small shift is corrected to the start of a short block.
        assert_eq!(laid.restored_y(5180.0, 308, view), 5220.0);
        // The end of long code stays in view when the offset is past it.
        assert_eq!(laid.restored_y(5300.0, 7, view), 5200.0 - 225.0);
        assert_eq!(laid.restored_y(10.0, 7, view), 200.0);
        // Lines without a block of their own.
        assert_eq!(laid.restored_y(0.0, 157, view), 200.0 + 5000.0 * 0.5);
    }
}
