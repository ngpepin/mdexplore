//! Draws a laid-out document with egui.
use crate::{
    layout::{Item, Laid, Rect, border_rects},
    style::{Ink, Rgba, Theme},
    text::{self, NO_RAW},
};
use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, Mesh, Painter, Pos2, Shape, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Vec2, pos2, vec2,
};
use std::{collections::HashMap, ops::Range};
use swash::{
    FontRef,
    scale::{Render, ScaleContext, Source, StrikeWith, image::Content},
    zeno::{Angle, Format, Transform, Vector},
};

const PAGE: usize = 1024;
const MAX_PAGES: usize = 12;

pub fn color(c: Rgba) -> Color32 {
    Color32::from_rgba_unmultiplied(c.0, c.1, c.2, c.3)
}

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct Key {
    font: u16,
    glyph: u16,
    /// Pixel size in 1/16 px.
    size: u32,
    sub: u8,
    bold: bool,
    skew: i8,
}

#[derive(Clone, Copy)]
struct Sprite {
    page: usize,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    left: i32,
    top: i32,
    colored: bool,
}

struct AtlasPage {
    pixels: Vec<Color32>,
    texture: TextureHandle,
    dirty: Option<[usize; 4]>,
    /// Shelf packing: next free position and height of the current row.
    x: usize,
    y: usize,
    row: usize,
}

/// Rasterised glyphs shared by everything that draws document text.
#[derive(Default)]
pub struct Glyphs {
    pages: Vec<AtlasPage>,
    sprites: HashMap<Key, Option<Sprite>>,
    scaler: ScaleContext,
}

impl Glyphs {
    fn sprite(&mut self, ctx: &egui::Context, key: Key) -> Option<Sprite> {
        if let Some(sprite) = self.sprites.get(&key) {
            return *sprite;
        }
        let sprite = self.rasterize(ctx, key);
        self.sprites.insert(key, sprite);
        sprite
    }

    fn rasterize(&mut self, ctx: &egui::Context, key: Key) -> Option<Sprite> {
        let entry = text::font(key.font)?;
        let font = FontRef::from_index(entry.data.data(), entry.index as usize)?;
        let size = key.size as f32 / 16.0;
        let mut scaler = self
            .scaler
            .builder(font)
            .size(size)
            .hint(size < 40.0)
            .normalized_coords(entry.coords.iter().copied())
            .build();
        let sources =
            [Source::ColorOutline(0), Source::ColorBitmap(StrikeWith::BestFit), Source::Outline, Source::Bitmap(StrikeWith::BestFit)];
        let skew = (key.skew != 0)
            .then(|| Transform::skew(Angle::from_degrees(f32::from(key.skew)), Angle::from_degrees(0.0)));
        let image = Render::new(&sources)
            .format(Format::Alpha)
            .offset(Vector::new(f32::from(key.sub) / 4.0, 0.0))
            .embolden(if key.bold { size / 28.0 } else { 0.0 })
            .transform(skew)
            .render(&mut scaler, key.glyph)?;
        let (w, h) = (image.placement.width as usize, image.placement.height as usize);
        if w == 0 || h == 0 || w + 2 > PAGE || h + 2 > PAGE {
            return None;
        }
        let page = self.place(ctx, w + 1, h + 1)?;
        let colored = image.content == Content::Color;
        let target = &mut self.pages[page];
        let (x, y) = (target.x, target.y);
        for row in 0..h {
            for column in 0..w {
                let at = row * w + column;
                let pixel = if colored {
                    let p = &image.data[at * 4..at * 4 + 4];
                    Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3])
                } else {
                    let a = image.data[at];
                    Color32::from_rgba_premultiplied(a, a, a, a)
                };
                target.pixels[(y + row) * PAGE + x + column] = pixel;
            }
        }
        let area = [x, y, x + w, y + h];
        target.dirty = Some(target.dirty.map_or(area, |d| {
            [d[0].min(area[0]), d[1].min(area[1]), d[2].max(area[2]), d[3].max(area[3])]
        }));
        target.x += w + 1;
        target.row = target.row.max(h + 1);
        Some(Sprite {
            page,
            x: x as u32,
            y: y as u32,
            w: w as u32,
            h: h as u32,
            left: image.placement.left,
            top: image.placement.top,
            colored,
        })
    }

    /// Reserve room and return the page whose cursor points at it.
    fn place(&mut self, ctx: &egui::Context, w: usize, h: usize) -> Option<usize> {
        if let Some(page) = self.pages.last_mut() {
            if page.x + w > PAGE {
                page.x = 1;
                page.y += page.row;
                page.row = 0;
            }
            if page.y + h <= PAGE {
                return Some(self.pages.len() - 1);
            }
        }
        if self.pages.len() >= MAX_PAGES {
            return None;
        }
        let image = ColorImage::filled([PAGE, PAGE], Color32::TRANSPARENT);
        let texture = ctx.load_texture("document-glyphs", image, TextureOptions::NEAREST);
        let pixels = vec![Color32::TRANSPARENT; PAGE * PAGE];
        self.pages.push(AtlasPage { pixels, texture, dirty: None, x: 1, y: 1, row: 0 });
        Some(self.pages.len() - 1)
    }

    /// Start of a frame: drop everything when the atlas is nearly full.
    pub fn begin(&mut self) {
        if self.pages.len() >= MAX_PAGES {
            self.pages.clear();
            self.sprites.clear();
        }
    }

    /// End of a frame: send new glyphs to the graphics card.
    pub fn upload(&mut self) {
        for page in &mut self.pages {
            if let Some([x0, y0, x1, y1]) = page.dirty.take() {
                let pixels = (y0..y1).flat_map(|y| &page.pixels[y * PAGE + x0..y * PAGE + x1]).copied();
                let part = ColorImage::new([x1 - x0, y1 - y0], pixels.collect());
                page.texture.set_partial([x0, y0], part, TextureOptions::NEAREST);
            }
        }
    }
}

/// Colour ranges drawn behind (and sometimes recolouring) document text.
pub struct Mark {
    pub raw: Range<u32>,
    pub back: Color32,
    pub text: Option<Color32>,
}

/// Where and how a layout appears on screen.
pub struct View<'a> {
    pub laid: &'a Laid,
    pub theme: Theme,
    /// Screen position of the layout origin, in points.
    pub origin: Pos2,
    pub zoom: f32,
    pub clip: egui::Rect,
    /// Part of the layout to draw.
    pub range: (f32, f32),
    pub scrolls: &'a dyn Fn(usize) -> f32,
}

impl View<'_> {
    pub fn point(&self, x: f32, y: f32) -> Pos2 {
        self.origin + vec2(x, y) * self.zoom
    }

    pub fn rect(&self, r: Rect) -> egui::Rect {
        egui::Rect::from_min_size(self.point(r.x, r.y), vec2(r.w, r.h) * self.zoom)
    }

    fn scrolled(&self, r: Rect, scroll: Option<usize>) -> Rect {
        Rect { x: r.x - scroll.map_or(0.0, self.scrolls), ..r }
    }

    fn clip_for(&self, scroll: Option<usize>) -> egui::Rect {
        match scroll.and_then(|id| self.laid.scrolls.get(id)) {
            Some(area) => self.rect(*area).intersect(self.clip),
            None => self.clip,
        }
    }
}

/// Paint everything except pictures, which are passed to `media`.
pub fn paint(
    painter: &Painter,
    glyphs: &mut Glyphs,
    view: &View<'_>,
    marks: &[Mark],
    media: &mut dyn FnMut(&Painter, usize, egui::Rect),
) {
    let laid = view.laid;
    let visible = laid.visible(view.range.0, view.range.1);
    let base = painter.with_clip_rect(view.clip);
    let resolve = |ink: Ink| color(view.theme.resolve(ink));
    for index in &visible {
        let entry = &laid.entries[*index as usize];
        if let Item::Rect { rect, fill, border, ink, dashed, radius } = &entry.item {
            let painter = base.with_clip_rect(view.clip_for(entry.scroll));
            let target = view.rect(view.scrolled(*rect, entry.scroll));
            let target = snap(&painter, target);
            let corner = CornerRadius::same((radius * view.zoom).min(255.0) as u8);
            if let Some(back) = fill {
                painter.rect_filled(target, corner, resolve(*back));
            }
            if border.iter().all(|b| *b == border[0]) {
                if border[0] > 0.0 {
                    let stroke = Stroke::new((border[0] * view.zoom).max(0.75), resolve(*ink));
                    if *dashed {
                        dashed_rect(&painter, target, stroke);
                    } else {
                        painter.rect_stroke(target, corner, stroke, StrokeKind::Inside);
                    }
                }
            } else {
                let mut sides = border_rects(rect, border).peekable();
                let single = border.iter().filter(|b| **b > 0.0).count() == 1;
                if single && *radius > 0.0 && border[3] > 0.0 {
                    // Accent bar that follows the rounded corners.
                    let mut bar = target;
                    bar.max.x = bar.min.x + border[3] * view.zoom;
                    let round = CornerRadius { ne: 0, se: 0, ..corner };
                    painter.rect_filled(bar, round, resolve(*ink));
                    sides.next();
                }
                for side in sides {
                    let side = snap(&painter, view.rect(view.scrolled(side, entry.scroll)));
                    painter.rect_filled(side, CornerRadius::ZERO, resolve(*ink));
                }
            }
        }
    }
    for mark in marks {
        for (rect, scroll) in laid.rects(&mark.raw) {
            if rect.bottom() >= view.range.0 && rect.y <= view.range.1 {
                let painter = base.with_clip_rect(view.clip_for(scroll));
                painter.rect_filled(view.rect(view.scrolled(rect, scroll)), CornerRadius::ZERO, mark.back);
            }
        }
    }
    let mut meshes: Vec<(egui::Rect, Vec<Mesh>)> = Vec::new();
    for index in &visible {
        let entry = &laid.entries[*index as usize];
        let clip = view.clip_for(entry.scroll);
        let shift = entry.scroll.map_or(0.0, view.scrolls);
        match &entry.item {
            Item::Rect { .. } => {}
            Item::Rule { rect, ink } => {
                let mut target = view.rect(view.scrolled(*rect, entry.scroll));
                let pixel = 1.0 / painter.pixels_per_point();
                target.min.y = (target.min.y / pixel).round() * pixel;
                target.max.y = target.min.y + (rect.h * view.zoom / pixel).round().max(1.0) * pixel;
                base.with_clip_rect(clip).rect_filled(target, CornerRadius::ZERO, resolve(*ink));
            }
            Item::Glyphs { glyphs: range, font, size, bold, skew, ink } => {
                let style = GlyphStyle { font: *font, size: *size, bold: *bold, skew: *skew, color: resolve(*ink) };
                let slot = match meshes.iter().position(|(c, _)| *c == clip) {
                    Some(slot) => slot,
                    None => {
                        meshes.push((clip, Vec::new()));
                        meshes.len() - 1
                    }
                };
                let offset = Pos2::new(view.origin.x - shift * view.zoom, view.origin.y);
                add_glyphs(painter, glyphs, laid, range.clone(), style, offset, view.zoom, marks, &mut meshes[slot].1);
            }
            Item::Media { index, rect } => {
                media(&base.with_clip_rect(clip), *index, view.rect(view.scrolled(*rect, entry.scroll)));
            }
            Item::Checkbox { rect, checked } => {
                checkbox(&base.with_clip_rect(clip), view.rect(view.scrolled(*rect, entry.scroll)), *checked, view.theme);
            }
            Item::Triangle { rect, open } => {
                triangle(&base.with_clip_rect(clip), view.rect(view.scrolled(*rect, entry.scroll)), *open, resolve(Ink::Fg));
            }
            Item::Circle { rect, ink, filled: true } => {
                let target = view.rect(view.scrolled(*rect, entry.scroll));
                base.with_clip_rect(clip).circle_filled(target.center(), target.width() / 2.0, resolve(*ink));
            }
            Item::Circle { rect, ink, filled: false } => {
                let target = view.rect(view.scrolled(*rect, entry.scroll));
                base.with_clip_rect(clip).circle_stroke(
                    target.center(),
                    target.width() / 2.0,
                    Stroke::new(1.2 * view.zoom, resolve(*ink)),
                );
            }
        }
    }
    for (clip, list) in meshes {
        let painter = base.with_clip_rect(clip);
        for mesh in list.into_iter().filter(|m| !m.is_empty()) {
            painter.add(Shape::mesh(mesh));
        }
    }
}

#[derive(Clone, Copy)]
struct GlyphStyle {
    font: u16,
    size: f32,
    bold: bool,
    skew: f32,
    color: Color32,
}

#[allow(clippy::too_many_arguments)]
fn add_glyphs(
    painter: &Painter,
    cache: &mut Glyphs,
    laid: &Laid,
    range: Range<u32>,
    style: GlyphStyle,
    origin: Pos2,
    zoom: f32,
    marks: &[Mark],
    meshes: &mut Vec<Mesh>,
) {
    let ppp = painter.pixels_per_point();
    let size = style.size * zoom * ppp;
    if size < 1.0 {
        return;
    }
    let clip = painter.clip_rect();
    for glyph in &laid.glyphs[range.start as usize..range.end as usize] {
        let x = origin.x + glyph.x * zoom;
        if x > clip.right() + size || x + glyph.advance.max(style.size) * zoom < clip.left() - size {
            continue;
        }
        let px = x * ppp;
        let py = ((origin.y + glyph.y * zoom) * ppp).round();
        let steps = (px * 4.0).round() as i64;
        let (whole, sub) = (steps.div_euclid(4) as f32, steps.rem_euclid(4) as u8);
        let key = Key {
            font: style.font,
            glyph: glyph.id as u16,
            size: (size * 16.0).round() as u32,
            sub,
            bold: style.bold,
            skew: style.skew as i8,
        };
        let Some(sprite) = cache.sprite(painter.ctx(), key) else { continue };
        let tint = if sprite.colored {
            Color32::WHITE
        } else {
            marks
                .iter()
                .rev()
                .find_map(|m| m.text.filter(|_| glyph.raw != NO_RAW && m.raw.contains(&glyph.raw)))
                .unwrap_or(style.color)
        };
        while meshes.len() <= sprite.page {
            let page = meshes.len();
            meshes.push(Mesh::with_texture(cache.pages[page].texture.id()));
        }
        let min = pos2((whole + sprite.left as f32) / ppp, (py - sprite.top as f32) / ppp);
        let rect = egui::Rect::from_min_size(min, vec2(sprite.w as f32, sprite.h as f32) / ppp);
        let uv = |v: u32| v as f32 / PAGE as f32;
        let uv = egui::Rect::from_min_max(
            pos2(uv(sprite.x), uv(sprite.y)),
            pos2(uv(sprite.x + sprite.w), uv(sprite.y + sprite.h)),
        );
        meshes[sprite.page].add_rect_with_uv(rect, uv, tint);
    }
}

/// Align edges to physical pixels so thin borders stay sharp.
fn snap(painter: &Painter, rect: egui::Rect) -> egui::Rect {
    let ppp = painter.pixels_per_point();
    let round = |v: f32| (v * ppp).round() / ppp;
    egui::Rect::from_min_max(
        pos2(round(rect.min.x), round(rect.min.y)),
        pos2(round(rect.max.x), round(rect.max.y)),
    )
}

pub fn dashed_rect(painter: &Painter, rect: egui::Rect, stroke: Stroke) {
    let rect = rect.shrink(stroke.width / 2.0);
    let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom(), rect.left_top()];
    painter.extend(Shape::dashed_line(&corners, stroke, 3.0, 3.0));
}

fn checkbox(painter: &Painter, rect: egui::Rect, checked: bool, theme: Theme) {
    let gray = if theme.is_dark() { Color32::from_gray(150) } else { Color32::from_gray(118) };
    let corner = CornerRadius::same((rect.width() * 0.18) as u8);
    if checked {
        painter.rect_filled(rect, corner, gray);
        let at = |x: f32, y: f32| rect.min + Vec2::new(rect.width() * x, rect.height() * y);
        let mark = if theme.is_dark() { Color32::from_gray(25) } else { Color32::WHITE };
        let stroke = Stroke::new(rect.width() * 0.14, mark);
        painter.line(vec![at(0.22, 0.52), at(0.42, 0.72), at(0.78, 0.3)], stroke);
    } else {
        let fill = if theme.is_dark() { Color32::from_gray(45) } else { Color32::WHITE };
        painter.rect(rect, corner, fill, Stroke::new(1.0, gray), StrokeKind::Inside);
    }
}

fn triangle(painter: &Painter, rect: egui::Rect, open: bool, color: Color32) {
    let at = |x: f32, y: f32| rect.min + Vec2::new(rect.width() * x, rect.height() * y);
    let points = if open {
        vec![at(0.0, 0.2), at(1.0, 0.2), at(0.5, 0.9)]
    } else {
        vec![at(0.2, 0.0), at(0.9, 0.5), at(0.2, 1.0)]
    };
    painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
}
