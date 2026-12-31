//! The coloured view tabs above a document.
use super::{
    icons::{Icon, Icons},
    style::shade,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

pub const MAX_VIEWS: usize = 8;
pub const MAX_LABEL: usize = 48;
const HEIGHT: f32 = 30.0;
const PALETTE: [u32; 8] = [0x8fb8ff, 0x9fd8c9, 0xd7b8ff, 0xf6c89f, 0xf4b8c9, 0xc8d8a0, 0xb5d5f4, 0xe8c6a7];
const BAR: Vec2 = vec2(26.0, 8.0);
const SEGMENTS: usize = 8;

/// One tab as drawn: `at` of `total` is the line or page at the top.
#[derive(Debug, Clone)]
pub struct Tab {
    pub id: u64,
    pub color_slot: usize,
    pub label: Option<String>,
    pub at: u32,
    pub total: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Select(u64),
    Close(u64),
    /// Return a named tab to its beginning.
    Home(u64),
    /// Make the current position the beginning of a named tab.
    Reset(u64),
    EditLabel(u64),
    /// Move the tab to this place in the row.
    Move(u64, usize),
}

pub struct Bar {
    /// "Top visible line" or "Page".
    pub position_name: &'static str,
    drag: Option<(u64, f32)>,
}

pub fn slot_color(slot: usize) -> Color32 {
    let hex = PALETTE[slot % PALETTE.len()];
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

/// Colour for a new tab: the first unused slot from `next`, and the slot after it.
pub fn next_slot(used: &[usize], next: usize) -> (usize, usize) {
    let count = PALETTE.len();
    let slot = (0..count).map(|n| (next + n) % count).find(|s| !used.contains(s)).unwrap_or(next % count);
    (slot, (slot + 1) % count)
}

/// Tidy a label typed by the user; the flag says whether it was shortened.
pub fn clean_label(text: &str) -> (Option<String>, bool) {
    let text = text.replace(['\r', '\n'], " ");
    if text.trim().is_empty() {
        return (None, false);
    }
    let long = text.chars().count() > MAX_LABEL;
    (Some(text.chars().take(MAX_LABEL).collect()), long)
}

/// Filled segments of the position bar.
fn filled(at: u32, total: u32) -> usize {
    if total <= 1 {
        return 0;
    }
    let progress = f64::from(at.saturating_sub(1)) / f64::from(total - 1);
    let count = (progress.clamp(0.0, 1.0) * SEGMENTS as f64).round() as usize;
    if progress > 0.0 { count.max(1) } else { 0 }
}

impl Bar {
    pub fn new(position_name: &'static str) -> Self {
        Self { position_name, drag: None }
    }

    pub fn ui(&mut self, ui: &mut Ui, tabs: &[Tab], active: u64, icons: &mut Icons) -> Vec<Event> {
        let mut events = Vec::new();
        egui::ScrollArea::horizontal().id_salt(("view-tabs", self.position_name)).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                let font = FontId::proportional(12.5);
                let measure = |text: &str| ui.painter().layout_no_wrap(text.into(), font.clone(), Color32::BLACK).size().x;
                let least = measure("999999");
                let widths: Vec<f32> = tabs
                    .iter()
                    .map(|tab| match &tab.label {
                        Some(label) => 10.0 + BAR.x + 7.0 + 20.0 + measure(label).max(least) + 26.0 + 18.0 + 16.0,
                        None => 10.0 + BAR.x + 7.0 + measure(&tab.at.to_string()).max(least) + 14.0 + 18.0 + 6.0,
                    })
                    .collect();
                let mut rects = Vec::new();
                for (tab, width) in tabs.iter().zip(&widths) {
                    let (rect, _) = ui.allocate_exact_size(vec2(*width, HEIGHT), Sense::hover());
                    rects.push(rect);
                    self.tab(ui, icons, tab, rect, tab.id == active, &mut events);
                }
                self.dragging(ui, icons, tabs, &rects, active, &mut events);
            });
        });
        events
    }

    fn tab(&mut self, ui: &mut Ui, icons: &mut Icons, tab: &Tab, rect: Rect, active: bool, events: &mut Vec<Event>) {
        let id = ui.scope_id().with(("view-tab", tab.id));
        let response = ui.interact(rect, id, Sense::click_and_drag());
        if response.drag_started()
            && let Some(at) = response.interact_pointer_pos()
        {
            self.drag = Some((tab.id, at.x - rect.left()));
        }
        let dragged = self.drag.is_some_and(|(id, _)| id == tab.id);
        let parts = parts(tab, rect);
        paint(ui, icons, tab, rect, active, if dragged { 0.35 } else { 1.0 });
        let button = |area: Rect, name: &str, tip: &str| {
            let response = ui.interact(area.expand(2.0), id.with(name), Sense::click()).on_hover_text(tip);
            response.on_hover_cursor(CursorIcon::PointingHand).clicked()
        };
        if button(parts.close, "close", "Close view") {
            events.push(Event::Close(tab.id));
        } else if tab.label.is_some() && button(parts.home, "home", "Return to beginning") {
            events.push(Event::Home(tab.id));
        } else if tab.label.is_some() && button(parts.reset, "reset", "Set beginning to the current position") {
            events.push(Event::Reset(tab.id));
        } else if response.clicked() {
            events.push(Event::Select(tab.id));
        }
        let response = response.on_hover_text(format!("{}: {} / {}", self.position_name, tab.at, tab.total));
        response.context_menu(|ui| {
            if ui.button("Edit Tab Label...").clicked() {
                events.push(Event::EditLabel(tab.id));
                ui.close();
            }
            if tab.label.is_some() && ui.button("Return to beginning").clicked() {
                events.push(Event::Home(tab.id));
                ui.close();
            }
        });
    }

    fn dragging(&mut self, ui: &Ui, icons: &mut Icons, tabs: &[Tab], rects: &[Rect], active: u64, events: &mut Vec<Event>) {
        let Some((id, grip)) = self.drag else { return };
        let (Some(at), Some(from)) = (ui.input(|i| i.pointer.latest_pos()), tabs.iter().position(|t| t.id == id)) else {
            self.drag = None;
            return;
        };
        let ghost = rects[from].translate(vec2(at.x - grip - rects[from].left(), 0.0));
        if !ui.input(|i| i.pointer.primary_down()) {
            self.drag = None;
            return;
        }
        // The tab takes the place of whichever tab the pointer reaches.
        if let Some(to) = rects.iter().position(|r| r.x_range().contains(at.x)).filter(|to| *to != from) {
            events.push(Event::Move(id, to));
        }
        paint(ui, icons, &tabs[from], ghost, tabs[from].id == active, 0.9);
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
    }
}

struct Parts {
    bar: Rect,
    home: Rect,
    text: Pos2,
    reset: Rect,
    close: Rect,
}

fn parts(tab: &Tab, rect: Rect) -> Parts {
    let y = rect.center().y;
    let bar = Rect::from_min_size(pos2(rect.left() + 10.0, y - BAR.y / 2.0), BAR);
    let square = |x: f32, size: f32| Rect::from_center_size(pos2(x, y), Vec2::splat(size));
    let close = square(rect.right() - 13.0, 10.0);
    let home = square(bar.right() + 6.0 + 7.0, 14.0);
    let reset = square(close.left() - 8.0 - 7.0, 14.0);
    let text = if tab.label.is_some() { home.right() + 6.0 } else { bar.right() + 7.0 };
    Parts { bar, home, text: pos2(text, y), reset, close }
}

fn paint(ui: &Ui, icons: &mut Icons, tab: &Tab, rect: Rect, active: bool, fade: f32) {
    let painter = ui.painter();
    let parts = parts(tab, rect);
    let base = slot_color(tab.color_slot);
    let (fill, alpha, border) =
        if active { (shade(base, 1.07), 236.0, shade(base, 1.0 / 1.3)) } else { (base, 172.0, shade(base, 1.0 / 1.55)) };
    let body = Rect::from_min_max(rect.min + vec2(2.0, 2.0), rect.max - vec2(2.0, 1.0));
    let radius = CornerRadius::same(6);
    painter.rect_filled(body, radius, fill.gamma_multiply(alpha / 255.0 * fade));
    let outline = Stroke::new(1.1, border.gamma_multiply(fade));
    painter.rect_stroke(body, radius, outline, StrokeKind::Inside);

    let track = if active { Color32::from_rgb(0x1f, 0x29, 0x37) } else { Color32::from_rgb(0x18, 0x22, 0x33) };
    painter.rect_filled(parts.bar, CornerRadius::same(2), track.gamma_multiply(fade));
    let edge = Stroke::new(1.0, Color32::from_rgb(0x31, 0x41, 0x56).gamma_multiply(fade));
    painter.rect_stroke(parts.bar, CornerRadius::same(2), edge, StrokeKind::Inside);
    let on = shade(base, if active { 1.0 / 1.16 } else { 1.0 / 1.28 });
    let off = Color32::from_rgb(0x42, 0x50, 0x66).gamma_multiply(if active { 0.45 } else { 0.36 });
    let inner = parts.bar.shrink(1.5);
    let step = inner.width() / SEGMENTS as f32;
    let count = filled(tab.at, tab.total);
    for n in 0..SEGMENTS {
        let left = inner.left() + n as f32 * step;
        let part = Rect::from_min_size(pos2(left, inner.top()), vec2(step - 0.7, inner.height()));
        painter.rect_filled(part, CornerRadius::ZERO, if n < count { on } else { off }.gamma_multiply(fade));
    }

    let ink = if active { Color32::from_rgb(0x0b, 0x12, 0x20) } else { Color32::from_rgb(0x1b, 0x24, 0x36) };
    let text = tab.label.clone().unwrap_or_else(|| tab.at.to_string());
    painter.text(parts.text, Align2::LEFT_CENTER, text, FontId::proportional(12.5), ink.gamma_multiply(fade));
    if tab.label.is_some() {
        icons.paint(painter, Icon::Home, parts.home.min, parts.home.width());
        icons.paint(painter, Icon::Reset, parts.reset.min, parts.reset.width());
    }
    let cross = Stroke::new(1.5, ink.gamma_multiply(0.8 * fade));
    let c = parts.close.shrink(1.5);
    painter.line_segment([c.left_top(), c.right_bottom()], cross);
    painter.line_segment([c.right_top(), c.left_bottom()], cross);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_labels_and_progress() {
        assert_eq!(next_slot(&[0, 1], 0), (2, 3));
        assert_eq!(next_slot(&[7], 7), (0, 1));
        assert_eq!(next_slot(&[0, 1, 2, 3, 4, 5, 6, 7], 3), (3, 4));
        assert_eq!(clean_label("  \n "), (None, false));
        assert_eq!(clean_label("a\nb"), (Some("a b".into()), false));
        assert_eq!(clean_label(&"x".repeat(60)), (Some("x".repeat(48)), true));
        assert_eq!([filled(1, 1), filled(1, 100), filled(2, 100), filled(50, 100), filled(100, 100)], [0, 0, 1, 4, 8]);
    }
}
