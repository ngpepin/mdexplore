//! Small dialogs, and the system's file choosers.
use crate::jobs::{Inbox, Reply};
use eframe::egui::{self, Align, Context, Id, Key, Layout, Modal, RichText, TextEdit, Ui, vec2};
use std::path::{Path, PathBuf};

/// What the user did with a dialog in this frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Open,
    Cancel,
    Accept,
    /// A third button, such as Delete.
    Other,
}

/// Show a dialog over the window. Escape cancels it; clicks beside it do nothing.
pub fn modal(ctx: &Context, name: &str, title: &str, content: impl FnOnce(&mut Ui) -> Answer) -> Answer {
    let response = Modal::new(Id::unique(("dialog", name))).show(ctx, |ui| {
        ui.set_max_width(ui.ctx().content_rect().width() * 0.9);
        ui.label(RichText::new(title).heading().strong());
        ui.add_space(8.0);
        content(ui)
    });
    let escape = response.is_top_modal && !response.any_popup_open && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape));
    if escape && response.inner == Answer::Open { Answer::Cancel } else { response.inner }
}

/// A row of buttons at the right; the last one is the main button.
pub fn buttons(ui: &mut Ui, items: &[(&str, Answer)]) -> Answer {
    let mut answer = Answer::Open;
    ui.add_space(10.0);
    // As wide as the content above, not as the window.
    let size = vec2(ui.min_rect().width().max(84.0 * items.len() as f32), 26.0);
    ui.allocate_ui_with_layout(size, Layout::right_to_left(Align::Center), |ui| {
        for (n, (text, value)) in items.iter().rev().enumerate() {
            let mut button = egui::Button::new(*text).min_size(vec2(76.0, 26.0));
            if n == 0 {
                button = button.fill(ui.visuals().selection.bg_fill);
            }
            if ui.add(button).clicked() {
                answer = *value;
            }
        }
    });
    answer
}

pub fn enter_pressed(ui: &Ui) -> bool {
    ui.input(|i| i.key_pressed(Key::Enter))
}

/// Whether something was not on screen in the previous frame.
pub fn first_shown(ui: &Ui, id: Id) -> bool {
    let frame = ui.ctx().cumulative_pass_nr();
    let last = ui.data_mut(|d| std::mem::replace(d.get_temp_mut_or_default::<u64>(id.with("shown")), frame));
    last == 0 || last + 2 < frame
}

/// A one-line text field that gets the focus, with its text selected, when shown first.
pub fn text_field(ui: &mut Ui, id: Id, text: &mut String, width: f32, limit: usize) -> egui::Response {
    let response = ui.add(TextEdit::singleline(text).id(id).desired_width(width).char_limit(limit));
    if first_shown(ui, id) {
        response.request_focus();
        let end = egui::text::CCursor::new(text.chars().count());
        let mut state = TextEdit::load_state(ui.ctx(), id).unwrap_or_default();
        state.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), end)));
        state.store(ui.ctx(), id);
    }
    response
}

/// Ask for the text of a note; `size` is that of the text area.
pub fn note(ctx: &Context, editing: bool, text: &mut String, size: &mut (u32, u32)) -> Answer {
    let title = if editing { "Edit Note" } else { "Add Note" };
    modal(ctx, "note", title, |ui| {
        let first = *size;
        let area = egui::Resize::default().id(Id::unique("note-area")).min_size([240.0, 90.0]);
        let area = area.default_size([first.0 as f32, first.1 as f32]).with_stroke(false);
        area.show(ui, |ui| {
            let available = ui.available_size();
            egui::ScrollArea::vertical().max_height(available.y).show(ui, |ui| {
                let field = TextEdit::multiline(text).id(Id::unique("note-text")).desired_width(f32::INFINITY);
                let rows = (available.y / 17.0).floor().max(3.0) as usize;
                let response = ui.add(field.desired_rows(rows));
                if first_shown(ui, Id::unique("note-text")) {
                    response.request_focus();
                }
            });
            *size = (available.x.round() as u32, available.y.round() as u32);
        });
        match editing {
            true => buttons(ui, &[("Cancel", Answer::Cancel), ("Delete", Answer::Other), ("OK", Answer::Accept)]),
            false => buttons(ui, &[("Cancel", Answer::Cancel), ("OK", Answer::Accept)]),
        }
    })
}

/// Ask for a folder with the system's dialog. The reply is `None` if cancelled.
pub fn pick_folder(frame: &eframe::Frame, title: &str, start: Option<&Path>, reply: Reply<Option<PathBuf>>) {
    let mut dialog = rfd::AsyncFileDialog::new().set_title(title).set_parent(frame);
    if let Some(start) = start {
        dialog = dialog.set_directory(start);
    }
    let picked = dialog.pick_folder();
    wait(async move { picked.await.map(|h| h.path().to_path_buf()) }, reply);
}

/// Ask where to save a PNG picture.
pub fn pick_png(frame: &eframe::Frame, title: &str, folder: &Path, name: &str, reply: Reply<Option<PathBuf>>) {
    let dialog = rfd::AsyncFileDialog::new()
        .set_title(title)
        .set_parent(frame)
        .set_directory(folder)
        .set_file_name(name)
        .add_filter("PNG image", &["png"]);
    let picked = dialog.save_file();
    wait(async move { picked.await.map(|h| h.path().to_path_buf()) }, reply);
}

fn wait(picked: impl Future<Output = Option<PathBuf>> + Send + 'static, reply: Reply<Option<PathBuf>>) {
    std::thread::spawn(move || reply.send(pollster::block_on(picked)));
}

/// Hand the single result of a system dialog on as another message.
pub fn forward<T: Send + 'static, D: Send + 'static>(from: Inbox<T>, to: Reply<D>, make: impl FnOnce(T) -> D + Send + 'static) {
    std::thread::spawn(move || {
        if let Some(value) = from.wait() {
            to.send(make(value));
        }
    });
}

/// The path with a `.png` ending, which replaces another image ending.
pub fn png_path(path: &Path) -> PathBuf {
    let ending = path.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    match ending.as_str() {
        "png" => path.to_path_buf(),
        "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "svg" | "tif" | "tiff" | "ico" | "avif" => path.with_extension("png"),
        _ => {
            let mut name = path.as_os_str().to_owned();
            name.push(".png");
            name.into()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_endings() {
        for (from, to) in [("/a/b", "/a/b.png"), ("/a/b.PNG", "/a/b.PNG"), ("/a/b.jpg", "/a/b.png"), ("/a/v1.2", "/a/v1.2.png")] {
            assert_eq!(png_path(Path::new(from)), Path::new(to));
        }
    }
}
