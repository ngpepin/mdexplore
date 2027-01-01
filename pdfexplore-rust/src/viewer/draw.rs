//! Painting: pages, selection, marks, search hits, rails and scroll bars.
use super::*;
use crate::{
    marks::subtract,
    pagetext::{Quad, merge_lines, quads},
    render::TILE,
};
use egui::{
    CornerRadius, CursorIcon, FontId, Painter, PointerButton, Shape, Stroke, StrokeKind, TextureId, TextureOptions, Ui,
    emath::GuiRounding, epaint::RectShape,
};

/// Pixels of the picture kept below the tiles of a large page.
const BASE_PIXELS: f64 = 2_500_000.0;
/// Pictures kept, in bytes on the graphics card.
const BUDGET: usize = 320 << 20;
/// How long pages are stretched before they are drawn at a new size.
const CALM: Duration = Duration::from_millis(110);

/// Corners of marked text.
const ROUND: CornerRadius = CornerRadius::same(3);

const RAIL: f32 = 12.0;
const RAIL_INSET: f32 = 8.0;
const RAIL_SIDE: f32 = 4.0;

const PAPER: Color32 = Color32::WHITE;
const DARK_PAPER: Color32 = Color32::from_rgb(0x2b, 0x2f, 0x36);
const HIT: (u8, u8, u8, u8) = (245, 211, 79, 107);
const SELECTION: (u8, u8, u8, u8) = (0, 0, 255, 64);
const LINK: (u8, u8, u8, u8) = (255, 255, 0, 51);
const HIT_MARKER: Color32 = Color32::from_rgb(252, 227, 96);

fn ink((r, g, b, a): (u8, u8, u8, u8)) -> Color32 {
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// A bar beside the document that stands for one or more marks.
#[derive(Clone, Debug)]
pub(super) struct Marker {
    pub rect: Rect,
    color: Color32,
    edge: Color32,
    /// Where in the view a mark goes that is clicked.
    height: f64,
    /// The height in the rail, page and bounds of each mark.
    pub members: Vec<(f32, usize, Option<Bounds>)>,
}

impl Pictures {
    fn bytes(&self) -> usize {
        self.whole.iter().chain(self.tiles.values()).map(|p| p.texture.byte_size()).sum()
    }
}

impl Viewer {
    pub(super) fn take_picture(&mut self, drawn: Drawn) {
        let piece = drawn.piece;
        if piece.turns != self.turns || piece.dark != self.dark || piece.page >= self.placed.pages.len() {
            return;
        }
        let wanted = match piece.tile {
            Some(_) => Piece { size: self.pixels(piece.page), ..piece },
            None => self.whole_piece(piece.page).0,
        };
        let Some(open) = &mut self.open else { return };
        let pictures = open.pictures.entry(piece.page).or_default();
        let Some(image) = drawn.image else {
            pictures.broken.push(piece);
            return;
        };
        // A picture for an earlier zoom that took longer than the right one.
        let own = piece.tile.map_or(pictures.whole.as_ref(), |tile| pictures.tiles.get(&tile));
        if piece != wanted && own.is_some_and(|p| p.piece == wanted) {
            return;
        }
        let texture = self.ctx.load_texture(format!("page {}", piece.page + 1), image, TextureOptions::LINEAR);
        let picture = Picture { piece, texture };
        match piece.tile {
            Some(tile) => drop(pictures.tiles.insert(tile, picture)),
            None => pictures.whole = Some(picture),
        }
    }

    /// Where a page is on screen.
    pub(super) fn page_rect(&self, page: usize) -> Rect {
        let area = self.placed.pages[page];
        let min = self.view.min + vec2((area.x - self.scroll[0]) as f32, (area.y - self.scroll[1]) as f32);
        let ratio = self.ctx.pixels_per_point();
        let snap = |v: f32| (v * ratio).round() / ratio;
        let size = self.pixels(page).map(|s| s as f32 / ratio);
        Rect::from_min_size(pos2(snap(min.x), snap(min.y)), vec2(size[0], size[1]))
    }

    /// The size of a page on screen in physical pixels.
    fn pixels(&self, page: usize) -> [u32; 2] {
        let (area, ratio) = (self.placed.pages[page], f64::from(self.ctx.pixels_per_point()));
        [area.w, area.h].map(|side| (side * ratio).round().max(1.0) as u32)
    }

    /// The pages in view, with others up to `margin` pixels away.
    pub(super) fn visible(&self, margin: f64) -> Range<usize> {
        let window = self.window();
        let pages = &self.placed.pages;
        let first = pages.partition_point(|p| p.y + p.h < window.y - margin);
        // Pages of a row have different heights: look at the row before too.
        let first = (first.saturating_sub(12)..first).find(|n| pages[*n].bottom() >= window.y - margin).unwrap_or(first);
        // They are centred in it, so one that starts lower may come before.
        let (mut end, mut n) = (first, first);
        while n < pages.len().min(end + 12) {
            if pages[n].y <= window.bottom() + margin {
                end = n + 1;
            }
            n += 1;
        }
        first..end
    }

    /// Whether any part of a page is in view, or at most `margin` away.
    fn in_view(&self, page: usize, margin: f32) -> bool {
        self.page_rect(page).intersects(self.view.expand(margin))
    }

    fn whole_piece(&self, page: usize) -> (Piece, bool) {
        let size = self.pixels(page);
        let side = self.ctx.input(|i| i.max_texture_side);
        let piece = Piece { page, size, turns: self.turns, dark: self.dark, tile: None };
        if Piece::fits_whole(size, side) {
            return (piece, true);
        }
        let area = f64::from(size[0]) * f64::from(size[1]);
        let longest = f64::from(size[0].max(size[1]));
        let shrink = (BASE_PIXELS / area).sqrt().min(side.min(4096) as f64 / longest).min(1.0);
        (Piece { size: size.map(|s| (f64::from(s) * shrink).floor().max(1.0) as u32), ..piece }, false)
    }

    /// The tiles of a page that are in view, nearest to the middle first.
    pub(super) fn tiles(&self, page: usize, margin: f32) -> Vec<Piece> {
        let (size, rect) = (self.pixels(page), self.page_rect(page));
        let ratio = self.ctx.pixels_per_point();
        let seen = rect.intersect(self.view.expand(margin));
        if !seen.is_positive() {
            return Vec::new();
        }
        let tile = |at: f32| (at.max(0.0) * ratio) as u32 / TILE;
        let [columns, rows] = size.map(|s| s.div_ceil(TILE));
        let (low, high) = (seen.min - rect.min, seen.max - rect.min);
        let mut found = Vec::new();
        for row in tile(low.y)..=tile(high.y).min(rows - 1) {
            for column in tile(low.x)..=tile(high.x).min(columns - 1) {
                found.push(Piece { page, size, turns: self.turns, dark: self.dark, tile: Some([column, row]) });
            }
        }
        let middle = (self.view.center() - rect.min) * ratio;
        let distance = |p: &Piece| {
            let [x, y, w, h] = p.area().map(|v| v as f32);
            (vec2(x + w / 2.0, y + h / 2.0) - middle).length()
        };
        found.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
        found
    }

    /// Ask for the pictures and texts that the view needs.
    fn request(&mut self) {
        let Some(open) = &self.open else { return };
        let calm = self.changed.elapsed() >= CALM;
        let visible = self.visible(0.0);
        let near = self.visible(f64::from(self.view.height()));
        let has = |piece: &Piece| {
            open.pictures.get(&piece.page).is_some_and(|p| {
                let found = piece.tile.map_or(p.whole.as_ref(), |tile| p.tiles.get(&tile));
                p.broken.contains(piece) || found.is_some_and(|f| f.piece == *piece)
            })
        };
        let rough = |page: usize| {
            open.pictures.get(&page).is_some_and(|p| p.whole.as_ref().is_some_and(|w| w.piece.turns == self.turns))
        };
        let mut wanted = Vec::new();
        let mut waiting = false;
        let mut order: Vec<usize> = visible.clone().filter(|page| self.in_view(*page, 0.0)).collect();
        order.sort_by_key(|page| page.abs_diff(self.page));
        let mut sharp = Vec::new();
        for page in order {
            let (piece, enough) = self.whole_piece(page);
            let mut pieces = vec![piece];
            if !enough {
                sharp.extend(self.tiles(page, 0.0));
            }
            pieces.retain(|p| !has(p));
            if !pieces.is_empty() && !calm && rough(page) {
                waiting = true;
                continue;
            }
            wanted.extend(pieces);
        }
        if calm {
            wanted.extend(sharp.into_iter().filter(|p| !has(p)));
            let further = near.clone().filter(|p| !visible.contains(p)).map(|p| self.whole_piece(p).0);
            wanted.extend(further.filter(|p| !has(p)));
        } else {
            waiting = true;
        }
        open.renderer.want(wanted);
        if waiting {
            self.ctx.request_repaint_after(CALM);
        }

        let mut texts: Vec<usize> = visible.filter(|page| !open.texts.contains_key(page)).collect();
        texts.extend(self.ends().into_iter().flat_map(|(a, b)| [a.page, b.page]).filter(|p| !open.texts.contains_key(p)));
        texts.sort_by_key(|page| page.abs_diff(self.page));
        texts.dedup();
        if self.text_asked != texts {
            open.worker.pages(texts.clone());
            self.text_asked = texts;
        }
        self.forget(&near);
    }

    /// Drop what is far away when there is too much of it.
    fn forget(&mut self, near: &Range<usize>) {
        let (page, frame) = (self.page, self.frame);
        let kept = self.ends().map(|(a, b)| [a.page, b.page]);
        let Some(open) = &mut self.open else { return };
        for (n, pictures) in &mut open.pictures {
            // Tiles are large and quickly drawn again.
            if !near.contains(n) {
                pictures.tiles.clear();
            }
        }
        let mut bytes: usize = open.pictures.values().map(Pictures::bytes).sum();
        while bytes > BUDGET {
            let far = open.pictures.keys().filter(|n| !near.contains(n)).max_by_key(|n| n.abs_diff(page)).copied();
            let Some(gone) = far.and_then(|n| open.pictures.remove(&n)) else { break };
            bytes -= gone.bytes();
        }
        for n in near.clone() {
            if let Some(text) = open.texts.get_mut(&n) {
                text.1 = frame;
            }
        }
        while open.texts.len() > TEXTS.max(near.len()) {
            let old = open.texts.iter().filter(|(n, _)| !kept.is_some_and(|k| k.contains(n)));
            let Some(old) = old.min_by_key(|(_, t)| t.1).map(|(n, _)| *n) else { break };
            open.texts.remove(&old);
        }
    }

    pub(super) fn draw(&mut self, ui: &Ui, painter: &Painter) {
        self.request();
        let Some(open) = &self.open else { return };
        let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|_| ui.ui_contains_pointer());
        for page in self.visible(40.0) {
            let rect = self.page_rect(page);
            if !self.in_view(page, 40.0) {
                continue;
            }
            let shadow = egui::Shadow { offset: [0, 12], blur: 24, spread: 0, color: Color32::from_black_alpha(66) };
            painter.add(shadow.as_shape(rect, CornerRadius::ZERO));
            painter.rect_filled(rect, CornerRadius::ZERO, if self.dark { DARK_PAPER } else { PAPER });
            let full = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
            let images = self.images(open, page, rect);
            for (texture, area) in &images {
                painter.image(*texture, *area, full, Color32::WHITE);
            }
            if images.is_empty() && open.pictures.get(&page).is_some_and(|p| !p.broken.is_empty()) {
                let text = "This page cannot be shown.";
                painter.text(rect.center(), egui::Align2::CENTER_CENTER, text, FontId::proportional(14.0), Color32::GRAY);
            }
            self.draw_marks(painter, open, page, rect, &images);
            if let Some(pos) = pointer.filter(|p| rect.contains(*p))
                && let Some(link) = self.link_at(pos)
            {
                let [a, b, c, d] = link.area.map(|v| v as f32);
                let matrix = to_screen(&open.doc, page, self.turns, rect);
                let area = Rect::from_two_pos(map(&matrix, [a, b]), map(&matrix, [c, d]));
                painter.rect_filled(area, CornerRadius::ZERO, ink(LINK));
            }
        }
    }

    /// The pictures that make up a page and where they go.
    fn images(&self, open: &Open, page: usize, rect: Rect) -> Vec<(TextureId, Rect)> {
        let Some(pictures) = open.pictures.get(&page) else { return Vec::new() };
        let ratio = self.ctx.pixels_per_point();
        let size = self.pixels(page);
        let whole = pictures.whole.iter().filter(|w| w.piece.turns == self.turns).map(|w| (w.texture.id(), rect));
        let fits = |t: &&Picture| t.piece.size == size && t.piece.dark == self.dark && t.piece.turns == self.turns;
        let tiles = pictures.tiles.values().filter(fits).map(|tile| {
            let [x, y, w, h] = tile.piece.area().map(|v| v as f32 / ratio);
            (tile.texture.id(), Rect::from_min_size(rect.min + vec2(x, y), vec2(w, h)))
        });
        whole.chain(tiles).map(|(texture, area)| (texture, area.round_to_pixels(ratio))).collect()
    }

    /// Colour the paper but not the text, as a highlighter does: part of the
    /// page is painted again, tinted if it is white and lit up if it is dark.
    fn highlight(&self, painter: &Painter, images: &[(TextureId, Rect)], area: Rect, color: Color32) {
        let area = area.round_to_pixels(self.ctx.pixels_per_point());
        let on_white = |part: u8| part + (255 - color.a());
        let (paper, tint) = if self.dark {
            (DARK_PAPER, Color32::WHITE)
        } else {
            let tint = Color32::from_rgb(on_white(color.r()), on_white(color.g()), on_white(color.b()));
            (tint, tint)
        };
        painter.rect_filled(area, ROUND, paper);
        for (texture, whole) in images {
            let part = area.intersect(*whole);
            if part.is_positive() {
                let place = |p: Pos2| ((p - whole.min) / whole.size()).to_pos2();
                let round = if part == area { ROUND } else { CornerRadius::ZERO };
                let uv = Rect::from_min_max(place(part.min), place(part.max));
                painter.add(RectShape::filled(part, round, tint).with_texture(*texture, uv));
            }
        }
        if self.dark {
            // Without opacity, a colour is added to what is there.
            painter.rect_filled(area, ROUND, Color32::from_rgba_premultiplied(color.r(), color.g(), color.b(), 0));
        }
    }

    /// The same for text that is slanted or turned: the corners of its area.
    fn highlight_turned(&self, painter: &Painter, images: &[(TextureId, Rect)], corners: &[Pos2; 4], color: Color32) {
        let on_white = |part: u8| part + (255 - color.a());
        let (paper, tint) = if self.dark {
            (DARK_PAPER, Color32::WHITE)
        } else {
            let tint = Color32::from_rgb(on_white(color.r()), on_white(color.g()), on_white(color.b()));
            (tint, tint)
        };
        let shape = |texture: TextureId, color: Color32, uv: &dyn Fn(Pos2) -> Pos2| {
            let mut mesh = egui::Mesh::with_texture(texture);
            mesh.vertices.extend(corners.iter().map(|c| egui::epaint::Vertex { pos: *c, uv: uv(*c), color }));
            mesh.indices.extend([0, 1, 2, 0, 2, 3]);
            Shape::mesh(mesh)
        };
        let plain = |_: Pos2| egui::epaint::WHITE_UV;
        painter.add(shape(TextureId::default(), paper, &plain));
        for (texture, whole) in images {
            let inside = painter.with_clip_rect(painter.clip_rect().intersect(*whole));
            inside.add(shape(*texture, tint, &|p| ((p - whole.min) / whole.size()).to_pos2()));
        }
        if self.dark {
            let light = Color32::from_rgba_premultiplied(color.r(), color.g(), color.b(), 0);
            painter.add(shape(TextureId::default(), light, &plain));
        }
    }

    fn draw_marks(&self, painter: &Painter, open: &Open, page: usize, rect: Rect, images: &[(TextureId, Rect)]) {
        let Some((text, _)) = open.texts.get(&page) else { return };
        let matrix = to_screen(&open.doc, page, self.turns, rect);
        let fill = |quads: Vec<Quad>, color: Color32, radius: u8, highlighter: bool| {
            for quad in quads {
                let corners = quad.corners.map(|c| map(&matrix, c));
                let area = Rect::from_points(&corners);
                let straight = corners.iter().all(|c| {
                    let near = |a: f32, b: f32| (a - b).abs() < 0.3;
                    (near(c.x, area.left()) || near(c.x, area.right())) && (near(c.y, area.top()) || near(c.y, area.bottom()))
                });
                if straight && highlighter {
                    self.highlight(painter, images, area, color);
                } else if highlighter {
                    self.highlight_turned(painter, images, &corners, color);
                } else if straight {
                    painter.rect_filled(area, CornerRadius::same(radius), color);
                } else {
                    let mut corners = corners.to_vec();
                    let turn = (corners[1] - corners[0]).rot90().dot(corners[2] - corners[1]);
                    if turn > 0.0 {
                        corners.reverse();
                    }
                    painter.add(Shape::convex_polygon(corners, color, Stroke::NONE));
                }
            }
        };
        let notes: Vec<Range<usize>> = self.notes.iter().filter(|n| n.page == page + 1).map(|n| n.range.clone()).collect();
        for highlight in self.highlights.iter().filter(|h| h.page == page + 1) {
            let colors = if self.dark { &self.look.dark } else { &self.look.light };
            let color = colors[usize::from(highlight.important)];
            for part in subtract(highlight.range.clone(), &notes) {
                fill(merge_lines(quads(text, &part)), color, 3, true);
            }
        }
        for note in &notes {
            fill(merge_lines(quads(text, note)), self.look.note, 3, false);
        }
        for hit in self.hits.get(&page).into_iter().flatten() {
            fill(quads(text, hit), ink(HIT), 3, false);
        }
        if let Some((from, to)) = self.ends().filter(|(a, b)| (a.page..=b.page).contains(&page)) {
            let start = if from.page == page { from.unit } else { 0 };
            let end = if to.page == page { to.unit } else { usize::MAX };
            fill(quads(text, &(start..end)), ink(SELECTION), 0, false);
        }
    }

    // ---- rails ---------------------------------------------------------------------

    fn rail_height(&self) -> f32 {
        (self.view.height() - 2.0 * RAIL_INSET).max(1.0)
    }

    /// Bars for marks sorted by their place, joined where they touch.
    fn join(&self, mut marks: Vec<(f32, f32, usize, Option<Bounds>)>, look: &Marker, left: f32) -> Vec<Marker> {
        marks.sort_by(|a, b| a.0.total_cmp(&b.0));
        let top = self.view.top() + RAIL_INSET;
        let mut out: Vec<Marker> = Vec::new();
        for (from, to, page, bounds) in marks {
            let member = ((from + to) / 2.0, page, bounds);
            match out.last_mut() {
                Some(last) if top + from <= last.rect.bottom() + 2.0 => {
                    *last.rect.bottom_mut() = last.rect.bottom().max(top + to);
                    last.members.push(member);
                }
                _ => {
                    let rect = Rect::from_min_max(pos2(left, top + from), pos2(left + look.rect.width(), top + to));
                    out.push(Marker { rect, members: vec![member], ..look.clone() });
                }
            }
        }
        let limit = top + self.rail_height();
        for marker in &mut out {
            let height = marker.rect.height().max(7.0);
            let y = marker.rect.top().min(limit - height).max(top);
            marker.rect = Rect::from_min_size(pos2(marker.rect.left(), y), vec2(marker.rect.width(), height));
        }
        out
    }

    fn markers(&self) -> Vec<Marker> {
        let Some(open) = &self.open else { return Vec::new() };
        let count = open.doc.len().max(1);
        let reach = self.rail_height() - 1.0;
        let y = |page: usize, part: f64| (((page as f64 + part) / count as f64) as f32 * reach).round();
        let edge = |alpha: u8| Color32::from_rgba_unmultiplied(15, 23, 42, alpha);
        let look = |width: f32, color, edge, height| Marker {
            rect: Rect::from_min_size(Pos2::ZERO, vec2(width, 0.0)),
            color,
            edge,
            height,
            members: Vec::new(),
        };
        let left = self.view.left() + RAIL_SIDE + 1.0;
        let least = (1.0 / (30.0 * count as f64)).clamp(0.012, 0.08);
        let span = |id: &str, page: usize| {
            let bounds = self.mark_places.get(id).copied();
            // Until its place is known, or if it has none, in the middle.
            let (a, b) = bounds.map_or((0.47, 0.53), |b| {
                let [_, top, _, bottom] = on_page(&open.doc, page, self.turns, b);
                (top.clamp(0.0, 1.0), bottom.clamp(0.0, 1.0))
            });
            let (middle, half) = ((a + b) / 2.0, ((b - a) / 2.0).max(least / 2.0));
            let from = y(page, (middle - half).max(0.0));
            (from, y(page, (middle + half).min(1.0)).max(from + 5.0), page, bounds)
        };
        let known = |page: usize| (1..=count).contains(&page);
        let kind = |important: bool| {
            let of_kind = self.highlights.iter().filter(move |h| h.important == important && known(h.page));
            of_kind.map(|h| span(&h.id, h.page - 1)).collect::<Vec<_>>()
        };
        let mut out = self.join(kind(false), &look(9.0, self.look.normal_marker, edge(112), 0.5), left);
        out.extend(self.join(kind(true), &look(9.0, self.look.important_marker, edge(112), 0.5), left));
        let notes = self.notes.iter().filter(|n| known(n.page)).map(|n| span(&n.id, n.page - 1)).collect();
        out.extend(self.join(notes, &look(9.0, self.look.note_marker, edge(112), 0.5), left));
        let hits = self.hit_places.iter().map(|(page, bounds)| {
            let [_, top, _, bottom] = on_page(&open.doc, *page, self.turns, *bounds);
            let from = y(*page, ((top + bottom) / 2.0).clamp(0.0, 1.0));
            (from, from + 4.0, *page, Some(*bounds))
        });
        let right = self.view.right() - BAR - RAIL_SIDE - RAIL + 1.0;
        out.extend(self.join(hits.collect(), &look(10.0, HIT_MARKER, edge(133), 0.35), right));
        out
    }

    pub(super) fn rails(&mut self, ui: &Ui, painter: &Painter) {
        self.rail = self.markers();
        let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|_| ui.ui_contains_pointer());
        for marker in &self.rail {
            let over = pointer.is_some_and(|p| marker.rect.contains(p));
            let color = if over { marker.color.lerp_to_gamma(Color32::WHITE, 0.15) } else { marker.color };
            painter.rect(marker.rect, CornerRadius::same(4), color, Stroke::new(1.0, marker.edge), StrokeKind::Outside);
            if over {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
        }
    }

    /// Follow a click on a marker; `false` if there is none.
    pub(super) fn click_marker(&mut self, pos: Pos2) -> bool {
        let Some(marker) = self.rail.iter().rev().find(|m| m.rect.expand(1.0).contains(pos)) else { return false };
        let at = pos.y - self.view.top() - RAIL_INSET;
        let nearest = marker.members.iter().min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()));
        let (height, target) = (marker.height, nearest.map(|m| (m.1, m.2)));
        match target {
            Some((page, Some(bounds))) => self.reveal(page, bounds, height),
            Some((page, None)) => self.go_to_page(page),
            None => {}
        }
        true
    }

    // ---- scroll bars --------------------------------------------------------------------

    /// Track, handle and distance to travel of a scroll bar.
    fn bar(&self, sideways: bool) -> (Rect, Rect, f32) {
        let i = usize::from(!sideways);
        let client = self.client();
        let (track, long) = if sideways {
            (Rect::from_min_max(pos2(self.view.left(), self.view.bottom() - BAR), pos2(self.view.right() - BAR, self.view.bottom())), client[0] as f32)
        } else {
            let bottom = self.view.top() + client[1] as f32;
            (Rect::from_min_max(pos2(self.view.right() - BAR, self.view.top()), pos2(self.view.right(), bottom)), client[1] as f32)
        };
        let share = (client[i] / self.placed.size[i].max(1.0)).min(1.0) as f32;
        let size = (long * share).max(26.0).min(long);
        let range = self.range()[i];
        let at = if range > 0.0 { (self.scroll[i] / range) as f32 * (long - size) } else { 0.0 };
        let handle = if sideways {
            Rect::from_min_size(pos2(track.left() + at, track.top() + 2.0), vec2(size, BAR - 4.0))
        } else {
            Rect::from_min_size(pos2(track.left() + 2.0, track.top() + at), vec2(BAR - 4.0, size))
        };
        (track, handle, long - size)
    }

    pub(super) fn on_bar(&self, pos: Pos2) -> bool {
        self.bar(false).0.contains(pos) || (self.range()[0] > 0.0 && self.bar(true).0.contains(pos))
    }

    /// Start or continue moving a scroll bar.
    pub(super) fn drag_bars(&mut self, ui: &Ui) {
        let (pos, pressed, down) = ui.input(|i| {
            (i.pointer.interact_pos(), i.pointer.button_pressed(PointerButton::Primary), i.pointer.primary_down())
        });
        if !down {
            self.bar_drag = None;
        }
        let Some(pos) = pos else { return };
        if pressed && ui.ui_contains_pointer() {
            for sideways in [false, true] {
                let (track, handle, _) = self.bar(sideways);
                if track.contains(pos) && self.range()[usize::from(!sideways)] > 0.0 {
                    let (at, start, size) = if sideways {
                        (pos.x, handle.left(), handle.width())
                    } else {
                        (pos.y, handle.top(), handle.height())
                    };
                    let grab = if (start..start + size).contains(&at) { at - start } else { size / 2.0 };
                    self.bar_drag = Some((sideways, grab));
                }
            }
        }
        if let Some((sideways, grab)) = self.bar_drag {
            let (track, _, travel) = self.bar(sideways);
            let i = usize::from(!sideways);
            let at = if sideways { pos.x - track.left() } else { pos.y - track.top() } - grab;
            self.scroll[i] = f64::from((at / travel.max(1.0)).clamp(0.0, 1.0)) * self.range()[i];
        }
    }

    pub(super) fn bars(&self, ui: &Ui, painter: &Painter) {
        let pointer = ui.input(|i| i.pointer.hover_pos()).filter(|_| ui.ui_contains_pointer());
        for sideways in [false, true] {
            if self.range()[usize::from(!sideways)] <= 0.0 {
                continue;
            }
            let (track, handle, _) = self.bar(sideways);
            let dragged = self.bar_drag.is_some_and(|d| d.0 == sideways);
            let over = pointer.is_some_and(|p| track.contains(p));
            let alpha = if dragged { 190 } else if over { 140 } else { 90 };
            painter.rect_filled(track, CornerRadius::ZERO, Color32::from_white_alpha(10));
            painter.rect_filled(handle, CornerRadius::same(4), Color32::from_rgba_unmultiplied(203, 213, 225, alpha));
            if dragged && !sideways {
                let text = format!("{} / {}", self.page + 1, self.page_count());
                let galley = painter.layout_no_wrap(text, FontId::proportional(12.0), Color32::WHITE);
                let size = galley.size() + vec2(16.0, 7.0);
                let y = handle.center().y.clamp(track.top() + 14.0, (track.bottom() - 14.0).max(track.top() + 14.0));
                let badge = Rect::from_min_size(pos2(track.left() - RAIL - 10.0 - size.x, y - size.y / 2.0), size);
                painter.rect_filled(badge, CornerRadius::same(8), Color32::from_rgba_unmultiplied(15, 23, 42, 235));
                painter.galley(badge.min + vec2(8.0, 3.5), galley, Color32::WHITE);
            }
        }
    }

    // ---- messages --------------------------------------------------------------------------

    pub(super) fn draw_overlay(&mut self, painter: &Painter) {
        let Some((text, until)) = &self.overlay else { return };
        if Instant::now() >= *until {
            self.overlay = None;
            return;
        }
        let galley = painter.layout_no_wrap(text.clone(), FontId::proportional(16.0), Color32::from_rgb(0xf8, 0xfa, 0xfc));
        let size = galley.size() + vec2(24.0, 10.0);
        let rect = Rect::from_min_size(pos2(self.view.center().x - size.x / 2.0, self.view.top() + 8.0), size);
        painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgba_unmultiplied(15, 23, 42, 225));
        painter.galley(rect.min + vec2(12.0, 5.0), galley, Color32::WHITE);
    }

    pub(super) fn draw_empty(&self, painter: &Painter) {
        let slow = Duration::from_millis(400);
        let text = match (&self.error, self.loading) {
            (Some(error), _) => error.clone(),
            (None, Some((_, since))) if since.elapsed() >= slow => "Opening\u{2026}".to_owned(),
            (None, Some(_)) => {
                self.ctx.request_repaint_after(slow);
                return;
            }
            (None, None) => "Select a PDF file to preview".to_owned(),
        };
        let width = (self.view.width() - 60.0).clamp(50.0, 700.0);
        let mut job = egui::text::LayoutJob::simple(text, FontId::proportional(15.0), Color32::from_rgb(0x94, 0xa3, 0xb8), width);
        job.halign = egui::Align::Center;
        let galley = painter.layout_job(job);
        painter.galley(self.view.center() - vec2(0.0, galley.size().y / 2.0), galley, Color32::GRAY);
    }
}
