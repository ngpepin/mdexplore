//! Built-in icons, tinted and rasterised once per size and screen scale.
use eframe::egui::{Color32, ColorImage, Context, IconData, Painter, Pos2, Rect, TextureHandle, TextureOptions, Vec2, pos2};
use resvg::{tiny_skia, usvg};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Icon {
    Markdown,
    Pdf,
    Views,
    Marker,
    Note,
    Symlink,
    Cached,
    SortAscending,
    SortDescending,
    Pin,
    Base64On,
    Base64Off,
    Home,
    Reset,
}

macro_rules! ui_asset {
    ($name:literal) => {
        include_bytes!(concat!("../../../assets/ui/", $name)).as_slice()
    };
}

/// How the colours of an icon file are replaced.
enum Tint {
    /// Keep the file's own colours.
    None,
    /// Paint every visible pixel in one colour.
    Flat(u32),
    /// Dark parts and light parts get one colour each.
    TwoTone(u32, u32),
}

impl Icon {
    fn source(self) -> (&'static [u8], Tint) {
        match self {
            Icon::Markdown => (ui_asset!("markdown.svg"), Tint::Flat(0xbcc5d1)),
            Icon::Pdf => (ui_asset!("pdf.svg"), Tint::Flat(0xe86060)),
            Icon::Views => (ui_asset!("views2.svg"), Tint::Flat(0xe3e7ee)),
            Icon::Marker => (ui_asset!("marker.svg"), Tint::Flat(0x00cfe8)),
            Icon::Note => (ui_asset!("marker.svg"), Tint::Flat(0x78be87)),
            Icon::Symlink => (ui_asset!("symlink.png"), Tint::Flat(0xa8bcc8)),
            Icon::Cached => {
                (include_bytes!("../../../pdfexplore/assets/cached.png").as_slice(), Tint::Flat(0xc9ced6))
            }
            Icon::SortAscending => (ui_asset!("sort-ascending.svg"), Tint::Flat(0xa9b4c4)),
            Icon::SortDescending => (ui_asset!("sort-descending.svg"), Tint::Flat(0xa9b4c4)),
            Icon::Pin => (ui_asset!("pin.png"), Tint::Flat(0xf4f6fa)),
            Icon::Base64On => (ui_asset!("imagebase64-on.png"), Tint::None),
            Icon::Base64Off => (ui_asset!("imagebase64-off.png"), Tint::None),
            Icon::Home => (ui_asset!("home3.png"), Tint::TwoTone(0x425066, 0xf8fafc)),
            Icon::Reset => (ui_asset!("refresh.png"), Tint::TwoTone(0x425066, 0xf8fafc)),
        }
    }
}

/// An icon in its own colours, for the window.
pub fn as_window_icon(icon: Icon) -> Option<IconData> {
    let image = render(icon.source().0, 256)?;
    Some(IconData { rgba: image.into_raw(), width: 256, height: 256 })
}

fn rgb(hex: u32) -> [f32; 3] {
    [16, 8, 0].map(|shift| ((hex >> shift) & 255) as f32)
}

/// Draw an icon file centred in a square of `size` pixels.
fn render(data: &[u8], size: u32) -> Option<image::RgbaImage> {
    if data.starts_with(b"\x89PNG") {
        let picture = image::load_from_memory(data).ok()?;
        return Some(picture.resize_exact(size, size, image::imageops::FilterType::Lanczos3).to_rgba8());
    }
    let tree = usvg::Tree::from_data(data, &usvg::Options::default()).ok()?;
    let mut pixmap = tiny_skia::Pixmap::new(size, size)?;
    let (w, h) = (tree.size().width(), tree.size().height());
    let scale = size as f32 / w.max(h);
    let shift = ((size as f32 - w * scale) / 2.0, (size as f32 - h * scale) / 2.0);
    let transform = tiny_skia::Transform::from_scale(scale, scale).post_translate(shift.0, shift.1);
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let straight = pixmap.pixels().iter().flat_map(|p| {
        let c = p.demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    });
    image::RgbaImage::from_raw(size, size, straight.collect())
}

fn tint(image: &mut image::RgbaImage, tint: &Tint) {
    for pixel in image.pixels_mut() {
        let color = match tint {
            Tint::None => return,
            Tint::Flat(hex) => rgb(*hex),
            Tint::TwoTone(dark, light) => {
                let [r, g, b, _] = pixel.0.map(f32::from);
                let light_part = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
                let (dark, light) = (rgb(*dark), rgb(*light));
                std::array::from_fn(|i| dark[i] + (light[i] - dark[i]) * light_part)
            }
        };
        for (channel, value) in pixel.0.iter_mut().zip(color) {
            *channel = value.round() as u8;
        }
    }
}

#[derive(Default)]
pub struct Icons {
    textures: HashMap<(Icon, u32), Option<TextureHandle>>,
}

impl Icons {
    pub fn texture(&mut self, ctx: &Context, icon: Icon, size: f32) -> Option<TextureHandle> {
        let pixels = (size * ctx.pixels_per_point()).round().clamp(1.0, 512.0) as u32;
        let load = || {
            let (data, colors) = icon.source();
            let mut image = render(data, pixels)?;
            tint(&mut image, &colors);
            let image = ColorImage::from_rgba_unmultiplied([pixels as usize; 2], image.as_raw());
            Some(ctx.load_texture(format!("icon-{icon:?}-{pixels}"), image, TextureOptions::LINEAR))
        };
        self.textures.entry((icon, pixels)).or_insert_with(load).clone()
    }

    /// Paint an icon in a square whose top left corner is `at`.
    pub fn paint(&mut self, painter: &Painter, icon: Icon, at: Pos2, size: f32) {
        if let Some(texture) = self.texture(painter.ctx(), icon, size) {
            let ppp = painter.pixels_per_point();
            let at = (at.to_vec2() * ppp).round() / ppp;
            let rect = Rect::from_min_size(at.to_pos2(), Vec2::splat(size));
            // The pale icons made for dark windows get darker in light ones.
            let pale = matches!(icon.source().1, Tint::Flat(_)) && painter.ctx().theme() == eframe::egui::Theme::Light;
            let tint = Color32::from_gray(if pale { 150 } else { 255 });
            painter.image(texture.id(), rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), tint);
        }
    }
}

/// The window icon: transparent outside the emblem, cropped and centred.
pub fn window_icon(png: &[u8]) -> Option<IconData> {
    let mut image = image::load_from_memory(png).ok()?.to_rgba8();
    let (w, h) = image.dimensions();
    let corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)].map(|(x, y)| *image.get_pixel(x, y));
    if corners.iter().any(|c| c.0[3] != 0) {
        let near = |a: image::Rgba<u8>| {
            corners.iter().any(|b| (0..3).map(|i| a.0[i].abs_diff(b.0[i]) as u32).sum::<u32>() <= 36)
        };
        let mut seen = vec![false; (w * h) as usize];
        let edge = (0..w).flat_map(|x| [(x, 0), (x, h - 1)]).chain((0..h).flat_map(|y| [(0, y), (w - 1, y)]));
        let mut queue: Vec<(u32, u32)> = edge.collect();
        while let Some((x, y)) = queue.pop() {
            let at = (y * w + x) as usize;
            if seen[at] || !near(*image.get_pixel(x, y)) {
                continue;
            }
            seen[at] = true;
            image.get_pixel_mut(x, y).0[3] = 0;
            let around = [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)];
            queue.extend(around.into_iter().filter(|(x, y)| *x < w && *y < h));
        }
    }
    let solid = || image.enumerate_pixels().filter(|(_, _, p)| p.0[3] > 20);
    let (left, right) = (solid().map(|p| p.0).min()?, solid().map(|p| p.0).max()?);
    let (top, bottom) = (solid().map(|p| p.1).min()?, solid().map(|p| p.1).max()?);
    let crop = image::imageops::crop_imm(&image, left, top, right - left + 1, bottom - top + 1).to_image();
    let scale = 252.0 / crop.width().max(crop.height()) as f32;
    let size = |v: u32| ((v as f32 * scale).round() as u32).clamp(1, 252);
    let small =
        image::imageops::resize(&crop, size(crop.width()), size(crop.height()), image::imageops::FilterType::Lanczos3);
    let mut canvas = image::RgbaImage::new(256, 256);
    let at = ((256 - small.width()) / 2, (256 - small.height()) / 2);
    image::imageops::overlay(&mut canvas, &small, at.0.into(), at.1.into());
    Some(IconData { rgba: canvas.into_raw(), width: 256, height: 256 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_icon_renders() {
        use Icon::*;
        let all = [
            Markdown, Pdf, Views, Marker, Note, Symlink, Cached, SortAscending, SortDescending, Pin, Base64On, Base64Off,
            Home, Reset,
        ];
        for icon in all {
            let (data, colors) = icon.source();
            let mut image = render(data, 32).unwrap_or_else(|| panic!("{icon:?}"));
            tint(&mut image, &colors);
            assert!(image.pixels().filter(|p| p.0[3] > 60).count() > 40, "{icon:?} is blank");
        }
        let icon = window_icon(include_bytes!("../../../mdexplor-icon.png")).unwrap();
        assert_eq!((icon.width, icon.rgba.len()), (256, 256 * 256 * 4));
        assert_eq!(icon.rgba[3], 0);
        assert_eq!(as_window_icon(Pdf).unwrap().rgba.len(), 256 * 256 * 4);
    }
}
