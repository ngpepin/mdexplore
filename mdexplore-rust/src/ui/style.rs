//! Fonts and colours of the window around the document.
use crate::text;
use eframe::egui::{
    self, Color32, Context, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Stroke, Theme, Visuals, vec2,
};
use std::sync::Arc;

pub fn family(bold: bool, italic: bool) -> FontFamily {
    match (bold, italic) {
        (false, false) => FontFamily::Proportional,
        (true, false) => FontFamily::Name("bold".into()),
        (false, true) => FontFamily::Name("italic".into()),
        (true, true) => FontFamily::Name("bold-italic".into()),
    }
}

/// The condensed face used for hit counts.
pub fn narrow(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("narrow".into()))
}

/// Use the light or dark colours the desktop asks for, now and when it changes.
/// The window library knows this itself on Windows and macOS.
#[cfg(all(unix, not(target_os = "macos")))]
fn follow_desktop(ctx: &Context) {
    // Several programs in one window need this only once.
    if ctx.data_mut(|d| std::mem::replace(d.get_temp_mut_or_default(egui::Id::unique("follows-desktop")), true)) {
        return;
    }
    let preference = |dark| if dark { egui::ThemePreference::Dark } else { egui::ThemePreference::Light };
    if let Some(name) = std::env::var("GTK_THEME").ok().filter(|name| !name.is_empty()) {
        return ctx.set_theme(preference(super::desktop::is_dark(None, Some(&name))));
    }
    let (known, first) = std::sync::mpsc::channel();
    let own = ctx.clone();
    std::thread::spawn(move || {
        super::desktop::follow(|dark| {
            own.set_theme(preference(dark));
            own.request_repaint();
            let _ = known.send(());
        });
    });
    // Usually long enough for the window to have the right colours from the start.
    let _ = first.recv_timeout(std::time::Duration::from_millis(250));
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn follow_desktop(_ctx: &Context) {}

pub fn install(ctx: &Context) {
    follow_desktop(ctx);
    let mut fonts = FontDefinitions::default();
    let faces = [
        ("sans", text::SANS_REGULAR),
        ("sans-bold", text::SANS_BOLD),
        ("sans-italic", text::SANS_ITALIC),
        ("sans-bold-italic", text::SANS_BOLD_ITALIC),
        ("mono", text::MONO_REGULAR),
        ("symbols", text::SYMBOLS),
        ("narrow", text::NARROW),
    ];
    for (name, data) in faces {
        fonts.font_data.insert(name.to_owned(), Arc::new(FontData::from_static(data)));
    }
    let fallback = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let chain = |first: &str| -> Vec<String> {
        [first, "symbols"].into_iter().map(str::to_owned).chain(fallback.iter().cloned()).collect()
    };
    for (family, first) in [
        (FontFamily::Proportional, "sans"),
        (FontFamily::Monospace, "mono"),
        (family(true, false), "sans-bold"),
        (family(false, true), "sans-italic"),
        (family(true, true), "sans-bold-italic"),
        (FontFamily::Name("narrow".into()), "narrow"),
    ] {
        fonts.families.insert(family, chain(first));
    }
    ctx.set_fonts(fonts);

    ctx.set_visuals_of(Theme::Dark, dark());
    ctx.set_visuals_of(Theme::Light, light());
    ctx.all_styles_mut(|style| {
        for (_, font) in style.text_styles.iter_mut() {
            font.size = 13.0;
        }
        style.text_styles.insert(egui::TextStyle::Heading, FontId::proportional(15.0));
        style.text_styles.insert(egui::TextStyle::Small, FontId::proportional(11.0));
        style.spacing.button_padding = vec2(8.0, 3.0);
        style.spacing.item_spacing = vec2(6.0, 4.0);
        style.spacing.interact_size.y = 24.0;
        style.interaction.tooltip_delay = 0.5;
        style.interaction.selectable_labels = false;
    });
}

fn dark() -> Visuals {
    let mut visuals = Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(0x1b, 0x21, 0x2c);
    visuals.window_fill = Color32::from_rgb(0x20, 0x27, 0x33);
    visuals.extreme_bg_color = Color32::from_rgb(0x12, 0x17, 0x20);
    visuals.faint_bg_color = Color32::from_rgb(0x22, 0x2a, 0x37);
    visuals.selection.bg_fill = Color32::from_rgb(0x2f, 0x5d, 0x9e);
    visuals.selection.stroke = Stroke::new(1.0, Color32::from_rgb(0xf3, 0xf6, 0xfb));
    let text = Color32::from_rgb(0xdb, 0xe2, 0xec);
    let widgets = &mut visuals.widgets;
    widgets.noninteractive.fg_stroke.color = text;
    widgets.noninteractive.bg_stroke.color = Color32::from_rgb(0x36, 0x40, 0x50);
    for (state, fill) in [
        (&mut widgets.inactive, 0x2d3646),
        (&mut widgets.hovered, 0x3a4559),
        (&mut widgets.active, 0x47546b),
        (&mut widgets.open, 0x3a4559),
    ] {
        let fill = Color32::from_rgb((fill >> 16) as u8, (fill >> 8) as u8, fill as u8);
        state.weak_bg_fill = fill;
        state.bg_fill = fill;
        state.fg_stroke.color = text;
        state.corner_radius = CornerRadius::same(4);
        state.expansion = 0.0;
    }
    visuals
}

fn light() -> Visuals {
    let mut visuals = Visuals::light();
    visuals.panel_fill = Color32::from_rgb(0xee, 0xf1, 0xf5);
    visuals.selection.bg_fill = Color32::from_rgb(0xa9, 0xcb, 0xf7);
    for state in [&mut visuals.widgets.inactive, &mut visuals.widgets.hovered, &mut visuals.widgets.active] {
        state.corner_radius = CornerRadius::same(4);
        state.expansion = 0.0;
    }
    visuals
}

/// The background of the file tree: a little lighter than a dark page.
pub fn tree_fill(visuals: &Visuals) -> Color32 {
    if visuals.dark_mode { Color32::from_gray(0x1f) } else { visuals.extreme_bg_color }
}

pub fn hex(color: &str) -> Option<Color32> {
    crate::style::Rgba::parse(color).map(crate::paint::color)
}

/// Text colour that reads well on a coloured background.
pub fn on_color(back: Color32) -> Color32 {
    let light = (0.299 * f32::from(back.r()) + 0.587 * f32::from(back.g()) + 0.114 * f32::from(back.b())) / 255.0;
    if light > 0.6 { Color32::from_rgb(0x10, 0x14, 0x18) } else { Color32::from_rgb(0xf8, 0xfa, 0xfc) }
}

pub fn shade(color: Color32, factor: f32) -> Color32 {
    let part = |v: u8| (f32::from(v) * factor).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(part(color.r()), part(color.g()), part(color.b()))
}
