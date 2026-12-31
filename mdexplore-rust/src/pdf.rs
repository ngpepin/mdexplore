//! Writes a document as a PDF with numbered Letter pages.
use crate::{
    layout::{Entry, Item, Laid, Natural, Rect, Section, Sizes, Target, layout},
    markdown::{Document, MediaSource},
    media::{Drawers, Loaded},
    page::{Page, Rules, paginate},
    scene::{Slot, build_flow, load_all},
    style::{Ink, Rgba, Theme},
    text::{self, NO_RAW, Shaper},
};
use krilla::{
    Data, Document as Pdf,
    action::{Action, LinkAction},
    annotation::{LinkAnnotation, Target as LinkTarget},
    color::rgb,
    destination::XyzDestination,
    geom::{Path as PdfPath, PathBuilder, Point, Rect as PdfRect, Size, Transform},
    image::Image,
    num::NormalizedF32,
    outline::{Outline, OutlineNode},
    page::PageSettings,
    paint::{Fill, FillRule, Stroke, StrokeDash},
    surface::Surface,
    text::{Font, GlyphId, KrillaGlyph},
};
use krilla_svg::{SurfaceExt, SvgSettings};
use std::{collections::HashMap, path::Path, sync::Arc};

/// Page geometry in points (Letter), and the layout width in CSS pixels.
const SHORT: f32 = 612.0;
const LONG: f32 = 792.0;
const SIDE: f32 = 50.0;
const TOP: f32 = 45.0;
const FOOT: f32 = 53.0;
const WIDE_SIDE: f32 = 27.0;
const WIDE_TOP: f32 = 32.0;
const WIDE_FOOT: f32 = 42.0;
const LAYOUT_WIDTH: f32 = 792.0;
const SCALE: f32 = (SHORT - 2.0 * SIDE) / LAYOUT_WIDTH;
const PAGE_HEIGHT: f32 = (LONG - TOP - FOOT) / SCALE;
/// Space kept above a tall diagram for its heading.
const HEADING_ROOM: f32 = 70.0;

/// Tunable print rules, matching the names in `mdexplore.settings.json`.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub wide_aspect: f32,
    pub wide_gain: f32,
    pub plantuml_aspect: f32,
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { wide_aspect: 1.19, wide_gain: 1.06, plantuml_aspect: 1.18, threads: 8 }
    }
}

struct PrintSizes<'a>(&'a [Slot]);

impl Sizes for PrintSizes<'_> {
    fn media(&self, index: usize) -> Natural {
        self.0[index].natural()
    }
    fn diagram(&self, index: usize, width: f32) -> f32 {
        let slot = &self.0[index];
        let size = slot.natural();
        if slot.label.is_some() {
            return size.h + 14.0;
        }
        size.h * portrait_fit(size, width)
    }
    fn image_max_height(&self) -> f32 {
        PAGE_HEIGHT * 0.8
    }
}

fn portrait_fit(size: Natural, width: f32) -> f32 {
    (width / size.w).min((PAGE_HEIGHT - HEADING_ROOM) / size.h).min(1.0)
}

/// Export Markdown source; `base` is the directory relative links start from.
pub fn export(source: &str, base: &Path, title: &str, drawers: &Drawers, options: Options) -> Result<Vec<u8>, String> {
    let doc = crate::markdown::parse(source);
    let mut shaper = Shaper::new();
    let loaded = load_all(&doc, base, Theme::Print, drawers, options.threads);
    let slots: Vec<Slot> =
        doc.media.iter().zip(loaded).map(|(media, loaded)| Slot::new(&mut shaper, media, loaded)).collect();
    let mut flow = build_flow(&doc, &mut shaper, true);
    let laid = layout(&mut flow, LAYOUT_WIDTH, &PrintSizes(&slots));
    let landscape = |section: &Section| {
        let Some(index) = section.media.filter(|_| section.keep) else { return false };
        let media = &doc.media[index].source;
        if !media.is_diagram() || !matches!(slots[index].loaded, Loaded::Vector { .. }) {
            return false;
        }
        let size = slots[index].natural();
        let aspect = if matches!(media, MediaSource::PlantUml(_)) {
            options.plantuml_aspect
        } else {
            options.wide_aspect
        };
        size.w / size.h >= aspect && portrait_fit(size, LAYOUT_WIDTH) * options.wide_gain < 1.0
    };
    let pages = paginate(&laid, &Rules { height: PAGE_HEIGHT, whole: false, repeat_headers: true, landscape: &landscape });
    let mut writer = Writer {
        doc: &doc,
        laid: &laid,
        links: &flow.links,
        slots: &slots,
        fonts: HashMap::new(),
        images: HashMap::new(),
    };
    writer.write(&pages, title, &mut shaper)
}

struct Writer<'a> {
    doc: &'a Document,
    laid: &'a Laid,
    links: &'a [String],
    slots: &'a [Slot],
    fonts: HashMap<u16, Option<Font>>,
    images: HashMap<usize, Option<Image>>,
}

/// Always a fill: without one krilla paints black.
fn fill(color: Rgba) -> Option<Fill> {
    Some(Fill {
        paint: rgb::Color::new(color.0, color.1, color.2).into(),
        opacity: NormalizedF32::new(f32::from(color.3) / 255.0).unwrap_or(NormalizedF32::ONE),
        rule: FillRule::NonZero,
    })
}

fn stroke(color: Rgba, width: f32, dash: Option<f32>) -> Option<Stroke> {
    (color.3 > 0 && width > 0.0).then(|| Stroke {
        paint: rgb::Color::new(color.0, color.1, color.2).into(),
        width,
        opacity: NormalizedF32::new(f32::from(color.3) / 255.0).unwrap_or(NormalizedF32::ONE),
        dash: dash.map(|d| StrokeDash { array: vec![d, d], offset: 0.0 }),
        ..Default::default()
    })
}

fn rounded(rect: Rect, radius: f32) -> Option<PdfPath> {
    let mut path = PathBuilder::new();
    let r = radius.min(rect.w / 2.0).min(rect.h / 2.0).max(0.0);
    let (l, t, rt, b) = (rect.x, rect.y, rect.right(), rect.bottom());
    if r < 0.1 {
        path.push_rect(PdfRect::from_ltrb(l, t, rt, b)?);
        return path.finish();
    }
    let k = r * 0.447_715_2;
    path.move_to(l + r, t);
    path.line_to(rt - r, t);
    path.cubic_to(rt - k, t, rt, t + k, rt, t + r);
    path.line_to(rt, b - r);
    path.cubic_to(rt, b - k, rt - k, b, rt - r, b);
    path.line_to(l + r, b);
    path.cubic_to(l + k, b, l, b - k, l, b - r);
    path.line_to(l, t + r);
    path.cubic_to(l, t + k, l + k, t, l + r, t);
    path.close();
    path.finish()
}

fn polygon(points: &[(f32, f32)]) -> Option<PdfPath> {
    let mut path = PathBuilder::new();
    let (first, rest) = points.split_first()?;
    path.move_to(first.0, first.1);
    rest.iter().for_each(|p| path.line_to(p.0, p.1));
    path.finish()
}

impl Writer<'_> {
    fn write(&mut self, pages: &[Page], title: &str, shaper: &mut Shaper) -> Result<Vec<u8>, String> {
        let mut pdf = Pdf::new();
        let count = pages.len();
        // Page and position in points for a vertical layout offset.
        let locate = |y: f32| {
            let index = pages.partition_point(|p| p.y1 <= y).min(count - 1);
            let page = &pages[index];
            let top = if page.landscape.is_some() { WIDE_TOP } else { TOP } + page.header_height() * SCALE;
            XyzDestination::new(index, Point::from_xy(0.0, (top + (y - page.y0) * SCALE - 6.0).max(0.0)))
        };
        for (number, page) in pages.iter().enumerate() {
            let wide = page.landscape.is_some();
            let (width, height) = if wide { (LONG, SHORT) } else { (SHORT, LONG) };
            let settings = PageSettings::from_wh(width, height).ok_or("Invalid page size")?;
            let mut target = pdf.start_page_with(settings);
            let mut surface = target.surface();
            let (side, top) = if wide { (WIDE_SIDE, WIDE_TOP) } else { (SIDE, TOP) };
            let mut slice_end = page.y1;
            if let Some(index) = page.landscape {
                let section = &self.laid.sections[index];
                slice_end = section.y0;
                let lead = (section.y0 - page.y0) * SCALE;
                self.wide_diagram(&mut surface, section, top + lead);
            }
            if let Some((y0, y1)) = page.header {
                self.slice(&mut surface, (y0, y1), (side, top));
            }
            let top = top + page.header_height() * SCALE;
            self.slice(&mut surface, (page.y0, slice_end), (side, top));
            self.footer(&mut surface, shaper, &format!("{} of {count}", number + 1), width, height, wide);
            surface.finish();
            for hot in &self.laid.hots {
                let Target::Link(link) = hot.target else { continue };
                let middle = hot.rect.y + hot.rect.h / 2.0;
                if middle < page.y0 || middle >= slice_end {
                    continue;
                }
                let rect = PdfRect::from_xywh(
                    side + hot.rect.x * SCALE,
                    top + (hot.rect.y - page.y0) * SCALE,
                    hot.rect.w * SCALE,
                    hot.rect.h * SCALE,
                );
                let href = &self.links[link as usize];
                let goal = match href.strip_prefix('#') {
                    Some(name) => {
                        let name = percent_encoding::percent_decode_str(name).decode_utf8_lossy();
                        let y = self.laid.anchors.get(&*name).or_else(|| self.laid.anchors.get(&name.to_lowercase()));
                        y.map(|y| LinkTarget::Destination(locate(*y).into()))
                    }
                    None => Some(LinkTarget::Action(Action::from(LinkAction::new(href.clone())))),
                };
                if let (Some(rect), Some(goal)) = (rect, goal) {
                    target.add_annotation(LinkAnnotation::new(rect, goal).into());
                }
            }
            target.finish();
        }
        pdf.set_outline(self.outline(&locate));
        pdf.set_metadata(
            krilla::metadata::Metadata::new().title(title.to_owned()).creator("mdexplore".to_owned()),
        );
        pdf.finish().map_err(|e| format!("{e:?}"))
    }

    /// Draw the part of the layout between two offsets at a page position.
    fn slice(&mut self, surface: &mut Surface<'_>, (y0, y1): (f32, f32), (left, top): (f32, f32)) {
        // Leave room for borders and descenders that touch the edge.
        let clip = Rect::new(-60.0, y0 - 1.0, LAYOUT_WIDTH + 120.0, y1 - y0 + 2.0);
        let Some(path) = rounded(clip, 0.0) else { return };
        surface.push_transform(&Transform::from_row(SCALE, 0.0, 0.0, SCALE, left, top - y0 * SCALE));
        let laid = self.laid;
        let visible = laid.visible(y0 + 0.5, y1 - 0.5);
        let sliced = |item: &Item| match item {
            Item::Rect { .. } => true,
            Item::Media { rect, .. } => rect.h >= PAGE_HEIGHT,
            _ => false,
        };
        surface.push_clip_path(&path, &FillRule::NonZero);
        for entry in visible.iter().map(|i| &laid.entries[*i as usize]).filter(|e| sliced(&e.item)) {
            self.entry(surface, laid, entry, None);
        }
        surface.pop();
        // The rest is shown whole, even where it reaches over the edge a little.
        for entry in visible.iter().map(|i| &laid.entries[*i as usize]).filter(|e| !sliced(&e.item)) {
            // Text belongs to one page. A clipped copy on the page before would
            // be invisible, but found when searching and copying.
            let middle = match &entry.item {
                Item::Glyphs { glyphs, size, .. } => laid.glyphs[glyphs.start as usize].y - size * 0.3,
                Item::Rule { rect, .. } | Item::Checkbox { rect, .. } => rect.y + rect.h / 2.0,
                Item::Media { rect, .. } | Item::Triangle { rect, .. } | Item::Circle { rect, .. } => {
                    rect.y + rect.h / 2.0
                }
                Item::Rect { .. } => y0,
            };
            if (y0..y1).contains(&middle) {
                self.entry(surface, laid, entry, Some(&self.doc.text.raw));
            }
        }
        surface.pop();
    }

    fn outline(&self, locate: &dyn Fn(f32) -> XyzDestination) -> Outline {
        let mut outline = Outline::new();
        let mut open: Vec<(u8, OutlineNode)> = Vec::new();
        let mut close = |open: &mut Vec<(u8, OutlineNode)>, level: u8| {
            while open.last().is_some_and(|(l, _)| *l >= level) {
                let Some((_, node)) = open.pop() else { break };
                match open.last_mut() {
                    Some((_, parent)) => parent.push_child(node),
                    None => outline.push_child(node),
                }
            }
        };
        for heading in self.laid.headings.iter().filter(|h| !h.text.is_empty()) {
            close(&mut open, heading.level);
            open.push((heading.level, OutlineNode::new(heading.text.clone(), locate(heading.y))));
        }
        close(&mut open, 0);
        outline
    }

    fn footer(&mut self, surface: &mut Surface<'_>, shaper: &mut Shaper, text: &str, width: f32, height: f32, wide: bool) {
        let label = crate::scene::label(shaper, text, Ink::Rgb(Rgba::hex(0x000000)), false, 400.0);
        let scale = 10.0 / 13.0;
        let x = (width - crate::scene::extent(&label) * scale) / 2.0;
        let y = height - if wide { WIDE_FOOT } else { FOOT } / 2.0 - label.height * scale / 2.0;
        surface.push_transform(&Transform::from_row(scale, 0.0, 0.0, scale, x, y));
        self.label(surface, &label);
        surface.pop();
    }

    fn label(&mut self, surface: &mut Surface<'_>, label: &Laid) {
        for entry in &label.entries {
            self.entry(surface, label, entry, None);
        }
    }

    fn wide_diagram(&mut self, surface: &mut Surface<'_>, section: &Section, top: f32) {
        let Some(Loaded::Vector { tree, .. }) = section.media.map(|m| &self.slots[m].loaded) else { return };
        let (w, h) = (tree.size().width(), tree.size().height());
        let room = (LONG - 2.0 * WIDE_SIDE, SHORT - top - WIDE_FOOT - 6.0);
        // Diagram text is 16 units, which must not print larger than 12 pt.
        let scale = (room.0 / w).min(room.1 / h).min(0.75);
        let Some(size) = Size::from_wh(w * scale, h * scale) else { return };
        let x = (LONG - w * scale) / 2.0;
        let y = top + 6.0 + ((room.1 - h * scale) / 2.0).max(0.0);
        surface.push_transform(&Transform::from_translate(x, y));
        surface.draw_svg(tree, size, SvgSettings::default());
        surface.pop();
    }

    fn entry(&mut self, surface: &mut Surface<'_>, laid: &Laid, entry: &Entry, raw: Option<&str>) {
        let theme = Theme::Print;
        match &entry.item {
            Item::Rect { rect, fill: back, border, ink, dashed, radius } => {
                surface.set_stroke(None);
                if let Some(path) = back.and_then(|_| rounded(*rect, *radius)) {
                    surface.set_fill(back.and_then(|ink| fill(theme.resolve(ink))));
                    surface.draw_path(&path);
                }
                let color = theme.resolve(*ink);
                let dash = dashed.then_some(3.0);
                if border.iter().all(|b| *b == border[0]) {
                    let w = border[0];
                    let inner = Rect::new(rect.x + w / 2.0, rect.y + w / 2.0, rect.w - w, rect.h - w);
                    if let (Some(s), Some(path)) = (stroke(color, w, dash), rounded(inner, radius - w / 2.0)) {
                        surface.set_fill(None);
                        surface.set_stroke(Some(s));
                        surface.draw_path(&path);
                        surface.set_stroke(None);
                    }
                } else {
                    surface.set_fill(fill(color));
                    let clip = (*radius > 0.0).then(|| rounded(*rect, *radius)).flatten();
                    if let Some(clip) = &clip {
                        surface.push_clip_path(clip, &FillRule::NonZero);
                    }
                    for side in crate::layout::border_rects(rect, border) {
                        if let Some(path) = rounded(side, 0.0) {
                            surface.draw_path(&path);
                        }
                    }
                    if clip.is_some() {
                        surface.pop();
                    }
                }
            }
            Item::Rule { rect, ink } => {
                surface.set_stroke(None);
                surface.set_fill(fill(theme.resolve(*ink)));
                if let Some(path) = rounded(*rect, 0.0) {
                    surface.draw_path(&path);
                }
            }
            Item::Glyphs { glyphs, font, size, bold, skew, ink } => {
                let color = theme.resolve(*ink);
                surface.set_fill(fill(color));
                surface.set_stroke(if *bold { stroke(color, size * 0.03, None) } else { None });
                // Fonts without an italic face are slanted around the baseline.
                let line = laid.glyphs.get(glyphs.start as usize).filter(|_| *skew != 0.0);
                if let Some(first) = line {
                    let slope = skew.to_radians().tan();
                    surface.push_transform(&Transform::from_row(1.0, 0.0, -slope, 1.0, slope * first.y, 0.0));
                }
                self.glyphs(surface, laid, glyphs.clone(), *font, *size, raw);
                if line.is_some() {
                    surface.pop();
                }
                surface.set_stroke(None);
            }
            Item::Media { index, rect } => self.media(surface, *index, *rect),
            Item::Checkbox { rect, checked } => {
                surface.set_fill(fill(Rgba::hex(if *checked { 0x767676 } else { 0xffffff })));
                surface.set_stroke(stroke(Rgba::hex(0x767676), 1.0, None));
                if let Some(path) = rounded(*rect, 2.5) {
                    surface.draw_path(&path);
                }
                if *checked {
                    let at = |x: f32, y: f32| (rect.x + rect.w * x, rect.y + rect.h * y);
                    surface.set_fill(None);
                    surface.set_stroke(stroke(Rgba::hex(0xffffff), 1.8, None));
                    if let Some(path) = polygon(&[at(0.22, 0.52), at(0.42, 0.72), at(0.78, 0.3)]) {
                        surface.draw_path(&path);
                    }
                }
                surface.set_stroke(None);
            }
            Item::Triangle { rect, open } => {
                let at = |x: f32, y: f32| (rect.x + rect.w * x, rect.y + rect.h * y);
                let points = if *open {
                    [at(0.0, 0.2), at(1.0, 0.2), at(0.5, 0.9)]
                } else {
                    [at(0.2, 0.0), at(0.9, 0.5), at(0.2, 1.0)]
                };
                surface.set_stroke(None);
                surface.set_fill(fill(theme.resolve(Ink::Fg)));
                if let Some(path) = polygon(&points) {
                    surface.draw_path(&path);
                }
            }
            Item::Circle { rect, ink, filled } => {
                let color = theme.resolve(*ink);
                surface.set_fill(filled.then(|| fill(color)).flatten());
                surface.set_stroke((!filled).then(|| stroke(color, 1.0, None)).flatten());
                if let Some(path) = rounded(*rect, rect.w / 2.0) {
                    surface.draw_path(&path);
                }
                surface.set_stroke(None);
            }
        }
    }

    fn glyphs(
        &mut self,
        surface: &mut Surface<'_>,
        laid: &Laid,
        range: std::ops::Range<u32>,
        font: u16,
        size: f32,
        raw: Option<&str>,
    ) {
        let font = self.fonts.entry(font).or_insert_with(|| {
            let entry = text::font(font)?;
            let data: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(entry.data.clone());
            Font::new(Data::from(data), entry.index)
        });
        let Some(font) = font.clone() else { return };
        let glyphs = &laid.glyphs[range.start as usize..range.end as usize];
        let Some(first) = glyphs.first() else { return };
        let mut text = String::new();
        let mut out = Vec::with_capacity(glyphs.len());
        let mut previous = ((NO_RAW, 0), 0..0);
        for (i, glyph) in glyphs.iter().enumerate() {
            let start = text.len();
            let from = (glyph.raw, glyph.raw_len);
            let generated = laid.generated.get(&(range.start + i as u32));
            // Several glyphs may show one character.
            let again = if from.1 > 0 { from == previous.0 } else { i > 0 && generated.is_none() };
            let range = if again {
                previous.1.clone()
            } else {
                let part = raw.and_then(|r| r.get(glyph.raw as usize..glyph.raw as usize + usize::from(glyph.raw_len)));
                let part = part.filter(|p| glyph.raw != NO_RAW && !p.is_empty());
                text.push_str(generated.map(String::as_str).or(part).unwrap_or(" "));
                start..text.len()
            };
            previous = (from, range.clone());
            let advance = glyphs.get(i + 1).map_or(glyph.advance, |next| next.x - glyph.x);
            out.push(KrillaGlyph::new(
                GlyphId::new(glyph.id),
                advance / size,
                0.0,
                (first.y - glyph.y) / size,
                0.0,
                range,
                None,
            ));
        }
        surface.draw_glyphs(Point::from_xy(first.x, first.y), &out, font, &text, size, false);
    }

    fn media(&mut self, surface: &mut Surface<'_>, index: usize, rect: Rect) {
        let slot = &self.slots[index];
        if let Some(label) = slot.label.clone() {
            surface.push_transform(&Transform::from_translate(rect.x + 6.0, rect.y + 3.0));
            self.label(surface, &label);
            surface.pop();
            return;
        }
        let size = slot.natural();
        // Pictures fill their box; diagrams are centred in it.
        let (w, h) = if self.doc.media[index].source.is_diagram() {
            let scale = (rect.w / size.w).min(rect.h / size.h);
            (size.w * scale, size.h * scale)
        } else {
            (rect.w, rect.h)
        };
        let Some(target) = Size::from_wh(w, h) else { return };
        surface.push_transform(&Transform::from_translate(rect.x + (rect.w - w) / 2.0, rect.y));
        match &slot.loaded {
            Loaded::Vector { tree, .. } => {
                surface.draw_svg(tree, target, SvgSettings::default());
            }
            Loaded::Raster { image, bytes, mime } => {
                let picture = self.images.entry(index).or_insert_with(|| {
                    let data = || Data::from(Arc::new(bytes.to_vec()));
                    let direct = match *mime {
                        "image/jpeg" => Image::from_jpeg(data(), true).ok(),
                        "image/png" => Image::from_png(data(), true).ok(),
                        _ => None,
                    };
                    direct.or_else(|| {
                        Some(Image::from_rgba8(image.as_raw().clone(), image.width(), image.height()))
                    })
                });
                if let Some(picture) = picture.clone() {
                    surface.draw_image(picture, target);
                }
            }
            Loaded::Pending | Loaded::Failed(_) => {}
        }
        surface.pop();
    }
}
