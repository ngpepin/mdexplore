//! Draws pages on worker threads.
use crate::doc::{Doc, guarded};
use eframe::egui::{Color32, ColorImage};
use hayro::{
    RenderCache, RenderSettings,
    hayro_interpret::{InterpreterSettings, RenderContent},
    kurbo::Affine,
    render_into,
    vello_cpu::{Pixmap, RasterizerSettings, RenderContext, Resources, TargetInit, color::palette::css::WHITE},
};
use mdexplore_rust::jobs::Reply;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Longest side of a tile, in pixels.
pub const TILE: u32 = 1536;
/// Pages up to this size are drawn in one piece.
const WHOLE_SIDE: u32 = 4096;
const WHOLE_PIXELS: u64 = 6_000_000;
/// Fonts and pictures are kept for so many drawings.
const KEEP_CACHE: usize = 300;

/// A page, or a tile of it, at one size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub page: usize,
    /// Size of the whole page in pixels.
    pub size: [u32; 2],
    /// Quarter turns clockwise, on top of the page's own rotation.
    pub turns: u8,
    pub dark: bool,
    /// Column and row, or `None` for the whole page.
    pub tile: Option<[u32; 2]>,
}

impl Piece {
    /// Left, top, width and height within the page.
    pub fn area(&self) -> [u32; 4] {
        let Some([column, row]) = self.tile else { return [0, 0, self.size[0], self.size[1]] };
        let (x, y) = (column * TILE, row * TILE);
        [x, y, (self.size[0] - x).min(TILE), (self.size[1] - y).min(TILE)]
    }

    /// Whether a page of this size is drawn in one piece. `side` is the largest
    /// texture that can be used.
    pub fn fits_whole(size: [u32; 2], side: usize) -> bool {
        size.iter().all(|s| *s <= WHOLE_SIDE && *s as usize <= side) && u64::from(size[0]) * u64::from(size[1]) <= WHOLE_PIXELS
    }
}

/// From the page's own units to points on screen, y downwards.
pub fn page_matrix(doc: &Doc, page: usize, turns: u8) -> Affine {
    let shape = &doc.shapes[page];
    let [w, h] = shape.size;
    let turn = match turns % 4 {
        0 => Affine::IDENTITY,
        1 => Affine::new([0.0, 1.0, -1.0, 0.0, h, 0.0]),
        2 => Affine::new([-1.0, 0.0, 0.0, -1.0, w, h]),
        _ => Affine::new([0.0, -1.0, 1.0, 0.0, 0.0, w]),
    };
    turn * Affine::new(shape.matrix)
}

/// The size of a page in points after turning it.
pub fn turned_size(size: [f64; 2], turns: u8) -> [f64; 2] {
    if turns % 2 == 0 { size } else { [size[1], size[0]] }
}

/// Dark paper and light text: invert by 90 %, then turn the hue back.
fn darken(rgb: [u8; 3]) -> [u8; 3] {
    let [r, g, b] = rgb.map(f32::from);
    let mix = |a: f32, b_: f32, c: f32| (229.5 - 0.8 * (a * r + b_ * g + c * b)).round().clamp(0.0, 255.0) as u8;
    [mix(-0.574, 1.430, 0.144), mix(0.426, 0.430, 0.144), mix(0.426, 1.430, -0.856)]
}

fn draw<'a>(doc: &'a Doc, cache: &RenderCache<'a>, settings: &InterpreterSettings, piece: &Piece) -> Option<ColorImage> {
    let page = &doc.pdf.pages()[piece.page];
    let [x, y, w, h] = piece.area();
    let points = turned_size(doc.shapes[piece.page].size, piece.turns);
    let scale = Affine::scale_non_uniform(f64::from(piece.size[0]) / points[0], f64::from(piece.size[1]) / points[1]);
    let matrix = Affine::translate((-f64::from(x), -f64::from(y))) * scale * page_matrix(doc, piece.page, piece.turns);
    let (width, height) = (u16::try_from(w).ok()?, u16::try_from(h).ok()?);
    let mut context = RenderContext::new(width, height);
    // Enlarged scans are smoothed, as in browsers.
    let look = RenderSettings { force_image_interpolation: true, ..Default::default() };
    if crate::comments::has_highlight(page) {
        // The library lets some highlights cover the text, so annotations are
        // laid over the page like coloured film.
        let only = |render_content| InterpreterSettings { render_content, ..settings.clone() };
        render_into(page, cache, &only(RenderContent::PAGE), &look, &mut context, matrix);
        context.push_blend_layer(crate::comments::film());
        render_into(page, cache, &only(RenderContent::ANNOTATIONS), &look, &mut context, matrix);
        context.pop_layer();
    } else {
        render_into(page, cache, settings, &look, &mut context, matrix);
    }
    crate::comments::draw(page, &mut context, matrix);
    context.flush();
    let mut map = Pixmap::new(width, height);
    let target = RasterizerSettings { target_init: TargetInit::Clear(WHITE), ..Default::default() };
    context.render_with(&mut map, &mut Resources::default(), target);
    let mut last = ([255; 3], darken([255; 3]));
    let pixels = map.data().iter().map(|p| {
        let color = [p.r, p.g, p.b];
        if !piece.dark {
            return Color32::from_rgb(color[0], color[1], color[2]);
        }
        if last.0 != color {
            last = (color, darken(color));
        }
        Color32::from_rgb(last.1[0], last.1[1], last.1[2])
    });
    Some(ColorImage::new([w as usize, h as usize], pixels.collect()))
}

pub struct Drawn {
    pub piece: Piece,
    /// `None` if the page cannot be drawn.
    pub image: Option<ColorImage>,
}

#[derive(Default)]
struct Queue {
    waiting: Vec<Piece>,
    running: Vec<Piece>,
    closed: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// Threads that draw pages of one document. They end when this is dropped.
pub struct Renderer {
    shared: Arc<Shared>,
}

fn lock(shared: &Shared) -> MutexGuard<'_, Queue> {
    shared.queue.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Renderer {
    pub fn new(doc: &Arc<Doc>, threads: usize, reply: &Reply<Drawn>) -> Self {
        let shared = Arc::new(Shared { queue: Mutex::default(), ready: Condvar::new() });
        for n in 0..threads.max(1) {
            let (doc, shared, reply) = (doc.clone(), shared.clone(), reply.clone());
            let work = move || while work(&doc, &shared, &reply) {};
            let builder = std::thread::Builder::new().name(format!("draw-{n}")).stack_size(16 << 20);
            if let Err(error) = builder.spawn(work) {
                eprintln!("pdfexplore: could not start a thread for drawing: {error}");
            }
        }
        Self { shared }
    }

    /// Replace the list of what is to be drawn, most urgent first.
    pub fn want(&self, pieces: Vec<Piece>) {
        let mut queue = lock(&self.shared);
        if pieces.is_empty() && queue.waiting.is_empty() {
            return;
        }
        let running = queue.running.clone();
        queue.waiting = pieces.into_iter().filter(|p| !running.contains(p)).rev().collect();
        drop(queue);
        self.shared.ready.notify_all();
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let mut queue = lock(&self.shared);
        queue.waiting.clear();
        queue.closed = true;
        drop(queue);
        self.shared.ready.notify_all();
    }
}

/// Fonts that are missing in the file are taken from the system if the built-in
/// ones, which have Latin letters only, cannot stand in for them.
fn settings() -> InterpreterSettings {
    use hayro::hayro_interpret::font::{FallbackFontQuery, FontQuery};
    use hayro_cmap::CidFamily;
    use mdexplore_rust::media::{FONTS, fontdb};
    let plain = InterpreterSettings::default();
    let built_in = plain.font_resolver.clone();
    let system = |query: &FallbackFontQuery| {
        let family = query.character_collection.as_ref().map(|c| &c.family)?;
        let names: &[&str] = match family {
            CidFamily::AdobeJapan1 => &["Noto Sans CJK JP", "Noto Sans JP", "IPAGothic", "Yu Gothic", "MS Gothic", "Hiragino Sans"],
            CidFamily::AdobeGB1 => &["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "Microsoft YaHei", "SimSun", "PingFang SC"],
            CidFamily::AdobeCNS1 => &["Noto Sans CJK TC", "Noto Sans TC", "Microsoft JhengHei", "MingLiU", "PingFang TC"],
            CidFamily::AdobeKorea1 => &["Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "Malgun Gothic", "Apple SD Gothic Neo"],
            _ if query.is_fixed_pitch => &["Liberation Mono", "DejaVu Sans Mono", "Noto Sans Mono", "Courier New"],
            _ if query.is_serif => &["Liberation Serif", "Times New Roman", "Noto Serif", "DejaVu Serif"],
            _ => &["Liberation Sans", "Arial", "Arimo", "Noto Sans", "DejaVu Sans"],
        };
        let own = [&query.font_family, &query.font_name, &query.post_script_name];
        let own = own.into_iter().flatten().map(|name| name.split([',', '-']).next().unwrap_or(name));
        let families: Vec<_> = own.chain(names.iter().copied()).map(fontdb::Family::Name).collect();
        let weight = if query.is_bold { fontdb::Weight::BOLD } else { fontdb::Weight::NORMAL };
        let style = if query.is_italic { fontdb::Style::Italic } else { fontdb::Style::Normal };
        let id = FONTS.query(&fontdb::Query { families: &families, weight, style, ..Default::default() })?;
        FONTS.with_face_data(id, |data, index| (Arc::new(data.to_vec()) as Arc<dyn AsRef<[u8]> + Send + Sync>, index))
    };
    let font_resolver = Arc::new(move |query: &FontQuery| match query {
        FontQuery::Fallback(missing) => system(missing).or_else(|| built_in(query)),
        FontQuery::Standard(_) => built_in(query),
    });
    InterpreterSettings { font_resolver, ..plain }
}

/// Draw with one set of caches; `false` once the document is closed.
fn work(doc: &Doc, shared: &Shared, reply: &Reply<Drawn>) -> bool {
    let cache = RenderCache::new();
    let settings = settings();
    for _ in 0..KEEP_CACHE {
        let piece = {
            let mut queue = lock(shared);
            loop {
                if queue.closed {
                    return false;
                }
                if let Some(piece) = queue.waiting.pop() {
                    queue.running.push(piece);
                    break piece;
                }
                queue = shared.ready.wait(queue).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let result = guarded(|| draw(doc, &cache, &settings, &piece));
        let failed = result.is_none();
        reply.send(Drawn { piece, image: result.flatten() });
        lock(shared).running.retain(|p| *p != piece);
        if failed {
            // The caches may be in a bad state.
            return true;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Builder;
    use mdexplore_rust::jobs::Inbox;

    /// A page 100 by 200 points with a red square in its lower left corner.
    fn doc(extra: &str) -> Arc<Doc> {
        let mut pdf = Builder::default();
        pdf.page(100.0, 200.0, "1 0 0 rg 0 0 50 50 re f");
        pdf.with(extra);
        Arc::new(Doc::read(pdf.finish(), None).unwrap())
    }

    fn drawn(doc: &Arc<Doc>, pieces: &[Piece]) -> Vec<Drawn> {
        let inbox = Inbox::new(&eframe::egui::Context::default());
        let renderer = Renderer::new(doc, 2, &inbox.reply());
        renderer.want(pieces.to_vec());
        let mut found = Vec::new();
        for _ in 0..1000 {
            found.extend(inbox.take());
            if found.len() == pieces.len() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        found.sort_by_key(|d| pieces.iter().position(|p| *p == d.piece));
        found
    }

    const RED: Color32 = Color32::from_rgb(255, 0, 0);

    #[test]
    fn pages_are_drawn_turned_and_darkened() {
        let doc = doc("");
        let piece = Piece { page: 0, size: [200, 400], turns: 0, dark: false, tile: None };
        let found = drawn(&doc, &[
            piece,
            Piece { size: [400, 200], turns: 1, ..piece },
            Piece { turns: 2, ..piece },
            Piece { size: [400, 200], turns: 3, ..piece },
            Piece { dark: true, ..piece },
        ]);
        let at = |n: usize, x: usize, y: usize| found[n].image.as_ref().unwrap()[(x, y)];
        assert_eq!([at(0, 5, 395), at(0, 5, 5), at(0, 195, 395)], [RED, Color32::WHITE, Color32::WHITE]);
        assert_eq!([at(1, 5, 5), at(1, 395, 5), at(1, 5, 195)], [RED, Color32::WHITE, Color32::WHITE]);
        assert_eq!([at(2, 195, 5), at(2, 5, 395)], [RED, Color32::WHITE]);
        assert_eq!([at(3, 395, 195), at(3, 5, 5)], [RED, Color32::WHITE]);
        assert_eq!(at(4, 5, 5), Color32::from_rgb(26, 26, 26));
        assert_eq!(at(4, 5, 395), Color32::from_rgb(255, 143, 143));
    }

    #[test]
    fn comments_without_an_appearance_are_drawn() {
        let mut pdf = Builder::default();
        // Black on the left half of a yellow highlight.
        pdf.page(100.0, 200.0, "0 g 0 100 25 20 re f");
        pdf.comment(0, "/Subtype /Highlight /Rect [0 100 50 120] /C [1 1 0] /QuadPoints [0 120 50 120 0 100 50 100]");
        pdf.comment(0, "/Subtype /Square /Rect [60 60 90 90] /C [1 0 0] /BS << /W 4 >>");
        pdf.comment(0, "/Subtype /Ink /Rect [0 0 100 20] /C [0 0 1] /BS << /W 6 >> /InkList [[0 10 100 10]]");
        pdf.comment(0, "/Subtype /Square /Rect [0 150 90 190] /IC [1 0 0] /F 2");
        pdf.link(0, [60.0, 30.0, 90.0, 50.0], "/Border [0 0 4] /C [0 1 0] /A << /S /URI /URI (https://example.org/) >>");
        pdf.link(0, [10.0, 30.0, 40.0, 50.0], "/A << /S /URI /URI (https://example.org/) >>");
        let doc = Arc::new(Doc::read(pdf.finish(), None).unwrap());
        let found = drawn(&doc, &[Piece { page: 0, size: [100, 200], turns: 0, dark: false, tile: None }]);
        let image = found[0].image.as_ref().unwrap();
        let at = |x: usize, y: usize| image[(x, 199 - y)];
        // The highlight colours the paper and leaves the text as it is.
        assert_eq!([at(40, 110), at(10, 110)], [Color32::from_rgb(255, 255, 0), Color32::BLACK]);
        assert_eq!([at(61, 75), at(75, 75), at(50, 10)], [RED, Color32::WHITE, Color32::from_rgb(0, 0, 255)]);
        assert_eq!([at(60, 40), at(10, 40), at(40, 170)], [Color32::from_rgb(0, 255, 0), Color32::WHITE, Color32::WHITE]);
    }

    #[test]
    fn enlarged_pictures_are_smooth() {
        let mut pdf = Builder::default();
        // Two grey pixels, black and white, over the whole page.
        pdf.page(100.0, 100.0, "100 0 0 100 0 0 cm BI /W 2 /H 1 /BPC 8 /CS /G /F /AHx ID 00FF> EI");
        let doc = Arc::new(Doc::read(pdf.finish(), None).unwrap());
        let found = drawn(&doc, &[Piece { page: 0, size: [100, 100], turns: 0, dark: false, tile: None }]);
        let middle = found[0].image.as_ref().unwrap()[(50, 50)].r();
        assert!((60..200).contains(&middle), "{middle}");
    }

    #[test]
    fn tiles_fit_together_and_page_rotation_counts() {
        let doc = doc("/Rotate 90");
        assert_eq!(doc.shapes[0].size, [200.0, 100.0]);
        let size = [4000, 2000];
        assert!(!Piece::fits_whole(size, 8192) && Piece::fits_whole([800, 900], 8192) && !Piece::fits_whole([800, 900], 850));
        let piece = |tile| Piece { page: 0, size, turns: 0, dark: false, tile: Some(tile) };
        assert_eq!(piece([2, 1]).area(), [3072, 1536, 928, 464]);
        let found = drawn(&doc, &[piece([0, 0]), piece([0, 1])]);
        let image = |n: usize| found[n].image.as_ref().unwrap();
        assert_eq!([image(0)[(0, 0)], image(0)[(990, 990)], image(0)[(1010, 10)]], [RED, RED, Color32::WHITE]);
        assert_eq!(image(1).resolution(), [1536, 464]);
        assert_eq!(image(1)[(0, 0)], Color32::WHITE);
    }
}
