//! Mouse, wheel and keys.
use super::*;
use crate::{
    doc::Link,
    pagetext::{Hit, Quad, hit, line, quads, word},
};
use egui::{CursorIcon, Key, Modifiers, MouseWheelUnit, PointerButton, Ui};

/// Wheel movement of a touch pad, in points, that counts as one step.
const STEP: f32 = 30.0;

fn inside(quad: &Quad, at: [f32; 2]) -> bool {
    let c = quad.corners;
    let side = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]) * (at[1] - a[1]) - (b[1] - a[1]) * (at[0] - a[0]);
    let sides: [f32; 4] = std::array::from_fn(|n| side(c[n], c[(n + 1) % 4]));
    sides.iter().all(|s| *s >= -0.01) || sides.iter().all(|s| *s <= 0.01)
}

impl Viewer {
    /// The page nearest to a point on screen, and the point in its own units.
    fn on_paper(&self, pos: Pos2) -> Option<(usize, [f32; 2])> {
        let open = self.open.as_ref()?;
        let at = pos - self.view.min;
        let page = self.page_near([self.scroll[0] + f64::from(at.x), self.scroll[1] + f64::from(at.y)])?;
        let matrix = to_screen(&open.doc, page, self.turns, self.page_rect(page));
        let point = matrix.inverse() * Point::new(pos.x.into(), pos.y.into());
        Some((page, [point.x as f32, point.y as f32]))
    }

    fn text_at(&self, pos: Pos2) -> Option<(usize, Hit)> {
        let (page, at) = self.on_paper(pos)?;
        Some((page, hit(self.text(page)?, at)?))
    }

    pub(super) fn link_at(&self, pos: Pos2) -> Option<&Link> {
        let (page, [x, y]) = self.on_paper(pos)?;
        let (x, y) = (f64::from(x), f64::from(y));
        let links = self.open.as_ref()?.doc.links(page);
        links.iter().rev().find(|l| (l.area[0]..=l.area[2]).contains(&x) && (l.area[1]..=l.area[3]).contains(&y))
    }

    /// The highlight and the note at a point.
    fn marks_at(&self, pos: Pos2) -> Context {
        let Some((page, at)) = self.on_paper(pos) else { return Context::default() };
        let Some(text) = self.text(page) else { return Context::default() };
        let on = |range: &Range<usize>| quads(text, range).iter().any(|q| inside(q, at));
        let highlight = self.highlights.iter().find(|h| h.page == page + 1 && on(&h.range));
        let note = self.notes.iter().find(|n| n.page == page + 1 && on(&n.range));
        Context { highlight: highlight.map(|h| h.id.clone()), note: note.map(|n| n.id.clone()) }
    }

    pub(super) fn input(&mut self, ui: &mut Ui, response: &egui::Response, events: &mut Vec<Event>) {
        if response.clicked() || response.drag_started() || response.secondary_clicked() {
            response.request_focus();
        }
        self.focused = response.has_focus();
        if self.focused {
            // Arrow keys scroll instead of moving the focus.
            let filter = egui::EventFilter { tab: false, horizontal_arrows: true, vertical_arrows: true, escape: false };
            ui.memory_mut(|m| m.set_focus_lock_filter(response.id, filter));
        }
        let hover = response.hover_pos();
        self.wheel(ui, hover);
        self.keys(ui);
        self.drag_bars(ui);
        self.pointer(ui, response, hover, events);
    }

    fn pointer(&mut self, ui: &Ui, response: &egui::Response, hover: Option<Pos2>, events: &mut Vec<Event>) {
        let (pressed, released, down, now, shift) = ui.input(|i| {
            let pointer = &i.pointer;
            let primary = PointerButton::Primary;
            (pointer.button_pressed(primary), pointer.button_released(primary), pointer.primary_down(), pointer.interact_pos(), i.modifiers.shift)
        });
        // The pointer may have moved on already.
        let origin = ui.input(|i| i.pointer.press_origin()).filter(|p| self.view.contains(*p)).or(hover);
        if pressed && self.bar_drag.is_none() && response.contains_pointer() && let Some(origin) = origin {
            if self.click_marker(origin) {
                self.on_marker = true;
            } else if self.hand {
                self.panning = true;
            } else if let Some((page, found)) = self.text_at(origin) {
                let place = Place { page, unit: found.boundary };
                self.selection = match (shift, self.selection) {
                    (true, Some((anchor, _))) => Some((anchor, place)),
                    _ => Some((place, place)),
                };
                self.selecting = true;
            } else {
                self.selection = None;
            }
        }
        if self.panning {
            let moved = ui.input(|i| i.pointer.delta());
            self.scroll[0] -= f64::from(moved.x);
            self.scroll[1] -= f64::from(moved.y);
            self.panning = down;
        }
        if self.selecting {
            if (response.dragged_by(PointerButton::Primary) || (released && response.drag_stopped())) && let Some(pos) = now {
                let over = (pos.y - self.view.bottom()).max(0.0) - (self.view.top() - pos.y).max(0.0);
                if over != 0.0 && down {
                    self.scroll[1] += f64::from(over) * 0.25;
                    self.ctx.request_repaint();
                }
                if let (Some((page, found)), Some((anchor, _))) = (self.text_at(pos), self.selection) {
                    self.selection = Some((anchor, Place { page, unit: found.boundary }));
                }
            }
            self.selecting = down;
        }
        if !self.on_marker && !self.hand {
            self.clicks(response, hover, events);
        }
        if response.secondary_clicked() {
            self.context = hover.map(|p| self.marks_at(p)).unwrap_or_default();
        }
        if !down {
            self.on_marker = false;
        }
        if let Some(pos) = hover.filter(|p| !self.on_bar(*p)) {
            let icon = match self.text_at(pos) {
                _ if self.panning => CursorIcon::Grabbing,
                _ if self.selecting => CursorIcon::Text,
                _ if self.link_at(pos).is_some() => CursorIcon::PointingHand,
                _ if self.hand => CursorIcon::Grab,
                Some((_, found)) if found.inside => CursorIcon::Text,
                _ => CursorIcon::Default,
            };
            ui.ctx().set_cursor_icon(icon);
        }
    }

    fn clicks(&mut self, response: &egui::Response, hover: Option<Pos2>, events: &mut Vec<Event>) {
        let Some(pos) = hover.filter(|p| !self.on_bar(*p)) else { return };
        let part = |this: &Self, find: fn(&PageText, usize) -> Range<usize>| {
            let (page, found) = this.text_at(pos).filter(|f| f.1.inside)?;
            let range = find(this.text(page)?, found.unit);
            Some((Place { page, unit: range.start }, Place { page, unit: range.end }))
        };
        if response.triple_clicked() {
            self.selection = part(self, line);
        } else if response.double_clicked() {
            if let Some(note) = self.marks_at(pos).note {
                self.selection = None;
                events.push(Event::Note(note));
            } else {
                self.selection = part(self, word);
            }
        } else if response.clicked()
            && !self.has_selection()
            && let Some(target) = self.link_at(pos).map(|l| l.target.clone())
        {
            events.extend(self.follow(&target).map(Event::Web));
        }
    }

    fn wheel(&mut self, ui: &Ui, hover: Option<Pos2>) {
        let Some(pos) = hover else { return };
        let (delta, control, shift, pinch) = ui.input(|i| {
            let pinch: f32 = i.events.iter().map(|e| if let egui::Event::Zoom(by) = e { *by } else { 1.0 }).product();
            (i.smooth_scroll_delta(), i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift, pinch)
        });
        let at = pos - self.view.min;
        let at = [f64::from(at.x), f64::from(at.y)];
        if (pinch - 1.0).abs() > 1e-4 {
            self.goal = self.hold(at).map(Goal::Hold);
            self.set_scale(self.single_scale() * f64::from(pinch));
            return;
        }
        if control {
            let turned: f32 = ui.input(|i| {
                let one = |event: &egui::Event| match event {
                    egui::Event::MouseWheel { unit: MouseWheelUnit::Point, delta, .. } => delta.y / STEP,
                    egui::Event::MouseWheel { delta, .. } => delta.y.signum() * delta.y.abs().ceil(),
                    _ => 0.0,
                };
                i.events.iter().map(one).sum()
            });
            self.turned += turned;
            let steps = self.turned.trunc();
            self.turned -= steps;
            if steps != 0.0 {
                self.goal = self.hold(at).map(Goal::Hold);
                let mut scale = self.single_scale();
                for _ in 0..steps.abs() as u32 {
                    scale = next_scale(scale, steps > 0.0);
                }
                self.set_scale(scale);
            }
            return;
        }
        self.turned = 0.0;
        // With Shift some systems turn the direction themselves.
        let (x, y) = if shift && delta.x == 0.0 { (delta.y, 0.0) } else { (delta.x, delta.y) };
        self.scroll[0] -= f64::from(x);
        self.scroll[1] -= f64::from(y);
    }

    fn keys(&mut self, ui: &Ui) {
        if !self.focused {
            return;
        }
        let height = self.client()[1] * 0.9;
        let sideways = self.range()[0] > 0.0;
        let fits = self.pages == Pages::Single && self.scale == Scale::PageFit;
        let (page, last) = (self.page, self.page_count().saturating_sub(1));
        let (mut by, mut to, mut turn, mut hand) = ([0.0; 2], None, 0, None);
        ui.input_mut(|i| {
            let (plain, shift, command) = (Modifiers::NONE, Modifiers::SHIFT, Modifiers::COMMAND);
            let mut key = |modifiers, key| i.count_and_consume_key(modifiers, key);
            by[1] += 40.0 * (key(plain, Key::ArrowDown) as f64 - key(plain, Key::ArrowUp) as f64);
            let mut screens = key(plain, Key::PageDown) as i64 - key(plain, Key::PageUp) as i64;
            // With Shift first: without it, Shift would be ignored.
            screens -= key(shift, Key::Space) as i64;
            screens += key(plain, Key::Space) as i64;
            let mut pages = key(plain, Key::J) + key(plain, Key::N);
            let mut back = key(plain, Key::K) + key(plain, Key::P);
            let (left, right) = (key(plain, Key::ArrowLeft), key(plain, Key::ArrowRight));
            if sideways {
                by[0] += 40.0 * (right as f64 - left as f64);
            } else {
                (pages, back) = (pages + right, back + left);
            }
            if fits {
                (pages, back) = (pages + screens.max(0) as usize, back + (-screens).max(0) as usize);
            } else {
                by[1] += height * screens as f64;
            }
            if pages != back {
                to = Some((page + pages).saturating_sub(back).min(last));
            }
            if key(plain, Key::Home) + key(command, Key::Home) + key(command, Key::ArrowUp) > 0 {
                to = Some(0);
            }
            if key(plain, Key::End) + key(command, Key::End) + key(command, Key::ArrowDown) > 0 {
                to = Some(last);
            }
            turn += 3 * key(shift, Key::R);
            turn += key(plain, Key::R);
            if key(plain, Key::H) > 0 {
                hand = Some(true);
            }
            if key(plain, Key::S) > 0 {
                hand = Some(false);
            }
            if key(command, Key::A) > 0 {
                self.select_all();
            }
            if self.selection.is_some() && i.consume_key(plain, Key::Escape) {
                self.selection = None;
            }
            if i.events.iter().any(|e| matches!(e, egui::Event::Copy)) {
                self.copy();
            }
        });
        self.scroll = std::array::from_fn(|n| self.scroll[n] + by[n]);
        if let Some(page) = to {
            self.go_to_page(page);
        }
        if turn % 4 != 0 {
            self.turn((turn % 4) as u8);
        }
        if let Some(hand) = hand {
            self.hand = hand;
            self.show_overlay(if hand { "Hand" } else { "Select" });
        }
    }
}

/// One step of the wheel, as in pdf.js: a tenth more or less, then on to the
/// next round number.
fn next_scale(scale: f64, larger: bool) -> f64 {
    let hundredths = |s: f64| (s * 100.0).round() / 10.0;
    let next = if larger { hundredths(scale * 1.1).ceil() } else { hundredths(scale / 1.1).floor() };
    (next / 10.0).clamp(MIN_SCALE, MAX_SCALE)
}
