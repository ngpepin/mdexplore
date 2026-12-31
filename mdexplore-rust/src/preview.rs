//! The document pane: scrolling, zoom, page layouts, selection, diagrams.
use crate::{
    flow::Flow,
    jobs::{Inbox, Pool},
    layout::{Laid, Natural, Rect, Sizes, Target, layout},
    markdown::{Document, MediaSource},
    media::{self, Drawer, Drawers, Loaded},
    page::{Page, Rules, paginate},
    paint::{self, Glyphs, Mark, View, color},
    settings,
    scene::{Slot, build_flow},
    style::{Ink, Theme},
    text::Shaper,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Key, Modifiers, PointerButton, Pos2, Sense, Stroke,
    StrokeKind, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

const PAD_TOP: f32 = 17.6;
/// The block this far below the top of the view counts as the one on top.
const TOP_BAND: f32 = 12.0;
const PAD_SIDE: f32 = 22.4;
const PAD_BOTTOM: f32 = 64.0;
const MAX_WIDTH: f32 = 980.0;
const BAR: f32 = 12.0;
const PAGE_W: f32 = 816.0;
const PAGE_H: f32 = 1056.0;
const PAGE_PAD: f32 = 48.0;
const PAGE_GAP: f32 = 12.0;
const TOOLBAR: f32 = 32.0;
const MIN_VIEWPORT: f32 = 220.0;
/// Smallest zoom of a diagram.
const ZOOM_MIN: f32 = 0.35;

/// Zoom limits and highlight colours, which the settings file can change.
pub struct Look {
    pub zoom: (f32, f32),
    pub zoom_step: f32,
    overlay: Duration,
    normal: Color32,
    important: Color32,
    important_text: Color32,
    normal_marker: Color32,
    important_marker: Color32,
}

impl Look {
    fn load() -> Self {
        // The Python application has other keys, and other colours, for these.
        let ink = |name: &str, default: &str| color(settings::color(&format!("HIGHLIGHTER_{name}"), default));
        Self {
            zoom: settings::zoom_range(),
            zoom_step: settings::number("PREVIEW_ZOOM_STEP", 0.1).clamp(0.01, 1.0) as f32,
            overlay: settings::millis("PREVIEW_ZOOM_OVERLAY_TIMEOUT_MS", 850),
            normal: ink("COLOR", "rgba(0, 172, 200, 0.40)"),
            important: ink("IMPORTANT_COLOR", "rgba(0, 229, 255, 0.80)"),
            important_text: ink("IMPORTANT_TEXT_COLOR", "#042029"),
            normal_marker: ink("MARKER_COLOR", settings::NORMAL_MARKER),
            important_marker: ink("IMPORTANT_MARKER_COLOR", settings::IMPORTANT_MARKER),
        }
    }
}
/// Largest picture drawn of a diagram: its longest side and number of pixels.
const TILE_LIMIT: f32 = 16384.0;
const TILE_PIXELS: f32 = 4096.0 * 4096.0;

/// What to restore when a document is shown again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    pub scroll_y: f32,
    pub top_line: u32,
}

impl Default for Position {
    fn default() -> Self {
        Self { scroll_y: 0.0, top_line: 1 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkKind {
    Normal,
    Important,
    Note,
}

/// A saved highlight or note placed in the current document text.
#[derive(Debug, Clone)]
pub struct Highlight {
    pub id: String,
    pub raw: Range<u32>,
    pub kind: MarkKind,
}

/// A coloured dot for a named view on the left edge.
#[derive(Debug, Clone)]
pub struct ViewDot {
    pub view: i64,
    pub line: u32,
    pub scroll_y: Option<f32>,
    pub color: Color32,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The document finished loading (again).
    Loaded,
    Link(String),
    Field(u32),
    Note(String),
    ViewDot(i64),
    Rate { area: u32, score: u32 },
}

/// What was under the pointer when the context menu was opened.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub raw: Option<u32>,
    pub highlights: Vec<String>,
    pub notes: Vec<String>,
    pub image: Option<usize>,
}

pub struct Open {
    pub path: PathBuf,
    pub doc: Arc<Document>,
    /// [`crate::forms::revision`] of the file this was made from.
    pub revision: String,
    flow: Flow,
    slots: Vec<Slot>,
    /// The pictures there should be.
    keys: Vec<String>,
    /// The pictures in the slots, which are older ones until the new are ready.
    shown: Vec<String>,
    pub(crate) laid: Laid,
    pages: Vec<Page>,
    laid_width: f32,
    laid_view: f32,
    stale: bool,
}

struct Parsed {
    ticket: u64,
    path: PathBuf,
    result: Result<(Arc<Document>, Flow, String), String>,
}

enum Message {
    Parsed(Box<Parsed>),
    Media { key: String, loaded: Loaded },
    Raster { key: String, image: Option<egui::ColorImage> },
}

#[derive(Debug, Clone, Copy, Default)]
struct DiagramView {
    zoom: f32,
    scroll: Vec2,
    /// The user changed the zoom, so do not refit on resize.
    dirty: bool,
}

struct Texture {
    handle: Option<TextureHandle>,
    used: u64,
}

pub struct Preview {
    ctx: egui::Context,
    pool: Pool,
    inbox: Inbox<Message>,
    glyphs: Glyphs,
    shaper: Shaper,
    media: HashMap<String, Loaded>,
    loading: HashSet<String>,
    textures: HashMap<String, Texture>,
    /// Pictures that need a light ground in the dark theme.
    papers: HashMap<String, bool>,
    frame: u64,
    ticket: u64,
    pub theme: Theme,
    pub open: Option<Open>,
    pub pending: Option<PathBuf>,
    pub error: Option<String>,
    pub zoom: f32,
    /// Pages per row; 0 is the continuous view.
    pub look: Look,
    pub columns: usize,
    pub baseline_zoom: f32,
    pub scroll: f32,
    target_scroll: Option<f32>,
    restore: Option<Position>,
    pub selection: Option<(u32, u32)>,
    selecting: bool,
    diagrams: HashMap<PathBuf, HashMap<String, DiagramView>>,
    pub drawers: Drawers,
    /// A diagram whose renderer button was clicked in this frame.
    switching: Option<usize>,
    armed: Option<(usize, Option<Instant>)>,
    panning: Option<usize>,
    sideways: HashMap<usize, f32>,
    /// Page columns and scale that the scroll position belongs to.
    scaled: (usize, f32),
    details: HashMap<usize, bool>,
    pub answers: crate::readiness::Answers,
    pub highlights: Vec<Highlight>,
    pub hits: Vec<Range<u32>>,
    pub dots: Vec<ViewDot>,
    pub context: Context,
    overlay: Option<(String, Instant)>,
    bar_drag: Option<f32>,
    view: egui::Rect,
    pub focused: bool,
    fonts_ready: bool,
}

struct ScreenSizes<'a> {
    slots: &'a [Slot],
    details: &'a HashMap<usize, bool>,
    view: f32,
}

impl Sizes for ScreenSizes<'_> {
    fn media(&self, index: usize) -> Natural {
        self.slots[index].natural()
    }
    fn diagram(&self, index: usize, width: f32) -> f32 {
        let slot = &self.slots[index];
        let size = slot.natural();
        if slot.label.is_some() {
            return size.h + 14.0 + if slot.has_choice { TOOLBAR } else { 0.0 };
        }
        let height = (size.h * fit_zoom(size, width)).max(80.0) + 14.0;
        TOOLBAR + height.min(self.view * 0.76).max(MIN_VIEWPORT).round()
    }
    fn details_open(&self, id: usize, default: bool) -> bool {
        self.details.get(&id).copied().unwrap_or(default)
    }
    fn image_max_height(&self) -> f32 {
        (self.view * 0.7).clamp(80.0, 720.0)
    }
}

fn fit_zoom(size: Natural, width: f32) -> f32 {
    ((width - 12.0).max(120.0) / size.w.max(1.0)).min(1.0).clamp(ZOOM_MIN, 4.0)
}

/// One visible slice of the layout and its place on screen.
struct Slice {
    origin: Pos2,
    scale: f32,
    clip: egui::Rect,
    range: (f32, f32),
}

/// A document position that survives a change of width or page layout.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    section: usize,
    /// First document offset of the line at the position, if it is text.
    raw: Option<u32>,
    /// Remaining distance, in layout units, or a fraction for pictures.
    offset: f32,
    fraction: f32,
}

impl Preview {
    pub fn new(ctx: &egui::Context, threads: usize) -> Self {
        Self {
            ctx: ctx.clone(),
            pool: Pool::new("preview", threads.max(2)),
            inbox: Inbox::new(ctx),
            glyphs: Glyphs::default(),
            shaper: Shaper::new(),
            media: HashMap::new(),
            loading: HashSet::new(),
            textures: HashMap::new(),
            papers: HashMap::new(),
            frame: 0,
            ticket: 0,
            theme: Theme::Dark,
            look: Look::load(),
            open: None,
            pending: None,
            error: None,
            zoom: 1.0,
            columns: 0,
            baseline_zoom: 1.0,
            scroll: 0.0,
            target_scroll: None,
            restore: None,
            selection: None,
            selecting: false,
            diagrams: HashMap::new(),
            drawers: Drawers::default(),
            switching: None,
            armed: None,
            panning: None,
            sideways: HashMap::new(),
            scaled: (0, 0.0),
            details: HashMap::new(),
            answers: Default::default(),
            highlights: Vec::new(),
            hits: Vec::new(),
            dots: Vec::new(),
            context: Context::default(),
            overlay: None,
            bar_drag: None,
            view: egui::Rect::NOTHING,
            focused: false,
            fonts_ready: false,
        }
    }

    /// Start loading a document; the current one stays until it is ready.
    pub fn load(&mut self, path: &Path, position: Position) {
        self.ticket += 1;
        let same = self.open.as_ref().is_some_and(|o| o.path == path);
        if !same {
            self.answers = Default::default();
        }
        self.restore = Some(position);
        self.error = None;
        self.pending = Some(path.to_path_buf());
        let (ticket, reply, path, answers) = (self.ticket, self.inbox.reply(), path.to_path_buf(), self.answers);
        self.pool.run_first(move || {
            let result = match std::fs::read(&path) {
                Ok(bytes) => std::panic::catch_unwind(|| {
                    let source = String::from_utf8_lossy(&bytes);
                    let revision = crate::forms::revision(&source);
                    let source = source.strip_prefix('\u{feff}').unwrap_or(&source);
                    let doc = Arc::new(crate::markdown::parse_with(source, &answers));
                    let flow = build_flow(&doc, &mut Shaper::new(), false);
                    (doc, flow, revision)
                })
                .map_err(|_| "This document could not be laid out.".to_owned()),
                Err(error) => Err(format!("Could not read {}: {error}", path.display())),
            };
            reply.send(Message::Parsed(Box::new(Parsed { ticket, path, result })));
        });
    }

    pub fn close(&mut self) {
        self.ticket += 1;
        self.open = None;
        self.pending = None;
        self.error = None;
        self.selection = None;
        self.highlights.clear();
        self.hits.clear();
        self.dots.clear();
    }

    pub fn is_loading(&self) -> bool {
        self.pending.is_some()
            || self.open.as_ref().is_some_and(|o| o.slots.iter().any(|s| matches!(s.loaded, Loaded::Pending)))
    }

    pub fn set_theme(&mut self, theme: Theme) {
        if self.theme == theme {
            return;
        }
        self.theme = theme;
        self.update_media();
    }

    /// Draw one Mermaid diagram with the other renderer from now on.
    pub fn switch_drawer(&mut self, index: usize) {
        let Some(open) = &self.open else { return };
        self.drawers.switch(&open.doc.media[index].source);
        // The other picture has another size.
        if let Some(states) = self.diagrams.get_mut(&open.path) {
            states.remove(&Self::diagram_key(open, index));
        }
        self.update_media();
    }

    /// The renderer of a picture, if there is a choice.
    pub fn drawer(&self, index: usize) -> Option<Drawer> {
        let source = &self.open.as_ref()?.doc.media.get(index)?.source;
        matches!(source, MediaSource::Mermaid(_)).then(|| self.drawers.of(source))
    }

    /// Get the pictures again that depend on something that has changed.
    pub fn update_media(&mut self) {
        if let Some(open) = &mut self.open {
            open.keys = media_keys(&open.doc, &open.path, self.theme, &self.drawers);
            for index in 0..open.slots.len() {
                let loaded = self.media.get(&open.keys[index]).cloned().unwrap_or(Loaded::Pending);
                // Keep showing the old picture until the new one is ready.
                if !matches!(loaded, Loaded::Pending) {
                    open.slots[index] = Slot::new(&mut self.shaper, &open.doc.media[index], loaded);
                    open.shown[index].clone_from(&open.keys[index]);
                }
            }
            open.stale = true;
        }
        self.request_media();
    }

    fn request_media(&mut self) {
        let Some(open) = &self.open else { return };
        let base = open.path.parent().unwrap_or(Path::new("/")).to_path_buf();
        for (media, key) in open.doc.media.iter().zip(&open.keys) {
            if self.media.contains_key(key) || !self.loading.insert(key.clone()) {
                continue;
            }
            let (source, key, base) = (media.source.clone(), key.clone(), base.clone());
            let (theme, drawer, reply) = (self.theme, self.drawers.of(&source), self.inbox.reply());
            self.pool.run(move || {
                let loaded = media::load(&source, &base, theme, drawer);
                reply.send(Message::Media { key, loaded });
            });
        }
    }

    /// Forget remembered pictures so a refresh reads them again.
    pub fn forget_images(&mut self) {
        if let Some(open) = &self.open {
            for (media, key) in open.doc.media.iter().zip(&open.keys) {
                if matches!(media.source, MediaSource::Image(_)) {
                    self.media.remove(key);
                    self.papers.remove(key);
                    // Vector pictures have one texture per size.
                    let own = |name: &str| name.strip_prefix(key.as_str()).is_some_and(|n| n.is_empty() || n.starts_with('@'));
                    self.textures.retain(|name, _| !own(name));
                }
            }
        }
    }

    fn receive(&mut self, events: &mut Vec<Event>) {
        let mut patched = false;
        for message in self.inbox.take() {
            match message {
                Message::Parsed(parsed) if parsed.ticket != self.ticket => drop(parsed),
                Message::Parsed(parsed) => {
                    self.pending = None;
                    match parsed.result {
                        Ok((doc, flow, revision)) => {
                            self.install(parsed.path, doc, flow, revision);
                            events.push(Event::Loaded);
                        }
                        Err(message) => {
                            self.open = None;
                            self.error = Some(message);
                        }
                    }
                }
                Message::Media { key, loaded } => {
                    self.loading.remove(&key);
                    if let Some(open) = &mut self.open {
                        for (index, own) in open.keys.iter().enumerate() {
                            if *own == key {
                                open.slots[index] =
                                    Slot::new(&mut self.shaper, &open.doc.media[index], loaded.clone());
                                open.shown[index].clone_from(own);
                                patched = true;
                            }
                        }
                    }
                    self.media.insert(key, loaded);
                }
                Message::Raster { key, image } => {
                    let handle = image.map(|image| self.ctx.load_texture(key.as_str(), image, SMOOTH));
                    self.textures.insert(key, Texture { handle, used: self.frame });
                }
            }
        }
        if patched {
            if let Some(open) = &mut self.open {
                open.stale = true;
            }
        }
    }

    fn install(&mut self, path: PathBuf, doc: Arc<Document>, flow: Flow, revision: String) {
        let same = self.open.as_ref().is_some_and(|o| o.path == path);
        if !same {
            self.sideways.clear();
            self.details.clear();
        }
        self.selection = None;
        self.selecting = false;
        self.armed = None;
        self.panning = None;
        self.highlights.clear();
        self.hits.clear();
        self.trim_media();
        let keys = media_keys(&doc, &path, self.theme, &self.drawers);
        let slots = doc
            .media
            .iter()
            .zip(&keys)
            .map(|(media, key)| {
                let loaded = self.media.get(key).cloned().unwrap_or(Loaded::Pending);
                Slot::new(&mut self.shaper, media, loaded)
            })
            .collect();
        self.open = Some(Open {
            revision,
            path,
            doc,
            flow,
            slots,
            shown: keys.clone(),
            keys,
            laid: Laid::default(),
            pages: Vec::new(),
            laid_width: 0.0,
            laid_view: 0.0,
            stale: true,
        });
        self.request_media();
    }

    /// Bound the memory held by pictures of earlier documents.
    fn trim_media(&mut self) {
        if self.media.len() > 400 {
            self.media.clear();
        }
    }

    // ---- geometry -------------------------------------------------------

    fn main_width(&self) -> f32 {
        ((self.view.width() - BAR) / self.zoom).min(MAX_WIDTH + 2.0 * PAD_SIDE).max(160.0)
    }

    fn page_scale(&self) -> f32 {
        let columns = self.columns.max(1) as f32;
        let column = (self.view.width() - BAR - 2.0 * PAGE_GAP - PAGE_GAP * (columns - 1.0)) / columns;
        (column / PAGE_W).max(0.02)
    }

    /// Units per point of the scroll position.
    fn unit(&self) -> f32 {
        if self.columns == 0 { self.zoom } else { 1.0 }
    }

    fn view_height(&self) -> f32 {
        self.view.height() / self.unit()
    }

    fn total_height(&self) -> f32 {
        let Some(open) = &self.open else { return 0.0 };
        if self.columns == 0 {
            return PAD_TOP + open.laid.height + PAD_BOTTOM;
        }
        let rows = open.pages.len().div_ceil(self.columns) as f32;
        PAGE_GAP + rows * (PAGE_H * self.page_scale() + PAGE_GAP)
    }

    fn max_scroll(&self) -> f32 {
        (self.total_height() - self.view_height()).max(0.0)
    }

    fn page_rect(&self, index: usize) -> egui::Rect {
        let scale = self.page_scale();
        let (w, h) = (PAGE_W * scale, PAGE_H * scale);
        let (row, column) = (index / self.columns.max(1), index % self.columns.max(1));
        let min = pos2(
            self.view.left() + PAGE_GAP + column as f32 * (w + PAGE_GAP),
            self.view.top() + PAGE_GAP + row as f32 * (h + PAGE_GAP) - self.scroll,
        );
        egui::Rect::from_min_size(min, vec2(w, h))
    }

    fn slices(&self) -> Vec<Slice> {
        let Some(open) = &self.open else { return Vec::new() };
        if self.columns == 0 {
            let main = self.main_width() * self.zoom;
            let left = self.view.left() + ((self.view.width() - BAR - main) / 2.0).max(0.0);
            let origin = pos2(
                left + PAD_SIDE * self.zoom,
                self.view.top() + (PAD_TOP - self.scroll) * self.zoom,
            );
            let top = self.scroll - PAD_TOP;
            return vec![Slice { origin, scale: self.zoom, clip: self.view, range: (top, top + self.view_height()) }];
        }
        let scale = self.page_scale();
        (0..open.pages.len())
            .filter_map(|index| {
                let card = self.page_rect(index);
                if !card.intersects(self.view) {
                    return None;
                }
                let page = &open.pages[index];
                let content = card.min + Vec2::splat(PAGE_PAD * scale);
                let mut clip = card.intersect(self.view);
                clip.min.y = clip.min.y.max(content.y - 2.0 * scale);
                clip.max.y = clip.max.y.min(content.y + (page.y1 - page.y0) * scale + 1.0);
                Some(Slice {
                    origin: content - vec2(0.0, page.y0 * scale),
                    scale,
                    clip,
                    range: (page.y0 + 0.5, page.y1 - 0.5),
                })
            })
            .collect()
    }

    /// Scroll position that puts a layout offset at the top of the view.
    fn scroll_for(&self, y: f32) -> f32 {
        if self.columns == 0 {
            return y + PAD_TOP;
        }
        let Some(open) = &self.open else { return 0.0 };
        let index = open.pages.partition_point(|p| p.y1 <= y).min(open.pages.len().saturating_sub(1));
        let Some(page) = open.pages.get(index) else { return 0.0 };
        let card = self.page_rect(index).top() - self.view.top() + self.scroll;
        card + (PAGE_PAD + (y - page.y0).max(0.0)) * self.page_scale()
    }

    /// Layout offset at the top of the view.
    fn top_offset(&self) -> f32 {
        self.top_offset_at(self.page_scale())
    }

    fn top_offset_at(&self, scale: f32) -> f32 {
        if self.columns == 0 {
            return self.scroll - PAD_TOP;
        }
        let row = PAGE_H * scale + PAGE_GAP;
        let index = ((self.scroll / row).max(0.0) as usize) * self.columns;
        let Some(page) = self.open.as_ref().and_then(|o| o.pages.get(index)) else { return 0.0 };
        let inside = (self.scroll - self.scroll.div_euclid(row) * row) / scale - PAGE_PAD;
        (page.y0 + inside.max(0.0)).min(page.y1)
    }

    /// The page nearest the middle of the view, preferring the left one of a pair.
    fn centre_page(&self) -> Option<usize> {
        let count = self.open.as_ref()?.pages.len();
        let row = PAGE_H * self.page_scale() + PAGE_GAP;
        let middle = self.scroll + self.view.height() / 2.0 - PAGE_GAP - PAGE_H * self.page_scale() / 2.0;
        let rows = count.div_ceil(self.columns.max(1));
        let first = (middle / row).round().clamp(0.0, rows.saturating_sub(1) as f32) as usize * self.columns;
        let column = if self.columns == 2 { 0 } else { (self.columns - 1) / 2 };
        Some((first + column).min(count.saturating_sub(1)))
    }

    /// Source line of the page in the middle of a page layout.
    #[cfg(test)]
    pub fn centre_line(&self) -> Option<u32> {
        let open = self.open.as_ref()?;
        let page = open.pages.get(self.centre_page()?)?;
        Some(open.laid.source_line_at(page.y0 + 1.0))
    }

    fn anchor_at(&self, y: f32) -> Option<Anchor> {
        let laid = &self.open.as_ref()?.laid;
        let section = laid.sections.partition_point(|s| s.y1 <= y).min(laid.sections.len().checked_sub(1)?);
        let own = &laid.sections[section];
        let line = laid
            .lines
            .iter()
            .find(|l| l.rect.bottom() > y && l.rect.y >= own.y0 - 1.0 && l.rect.y < own.y1 && !l.raw.is_empty())
            .filter(|l| l.rect.y - y < 60.0);
        Some(match line {
            Some(line) => Anchor { section, raw: Some(line.raw.start), offset: y - line.rect.y, fraction: 0.0 },
            None => {
                let inside = ((y - own.y0) / (own.y1 - own.y0).max(1.0)).clamp(0.0, 1.0);
                Anchor { section, raw: None, offset: (y - own.y0).min(0.0), fraction: inside }
            }
        })
    }

    fn offset_of(&self, anchor: Anchor) -> f32 {
        let Some(open) = &self.open else { return 0.0 };
        if let Some(y) = anchor.raw.and_then(|raw| open.laid.y_of(raw)) {
            return y + anchor.offset;
        }
        open.laid
            .sections
            .get(anchor.section)
            .map_or(0.0, |s| s.y0 + anchor.offset + anchor.fraction * (s.y1 - s.y0))
    }

    /// Recompute the layout when the width, zoom or pictures changed.
    fn update_layout(&mut self) {
        let (width, view) = if self.columns == 0 {
            (self.main_width() - 2.0 * PAD_SIDE, self.view.height() / self.zoom)
        } else {
            (PAGE_W - 2.0 * PAGE_PAD, PAGE_H)
        };
        let scaled = (self.columns, if self.columns == 0 { 0.0 } else { self.page_scale() });
        let before = std::mem::replace(&mut self.scaled, scaled);
        // Pages of another size, but with the same content.
        if self.columns > 0 && before.0 == self.columns && (before.1 - scaled.1).abs() > 1e-4 && self.scroll > 0.5 {
            self.scroll = self.scroll_for(self.top_offset_at(before.1));
        }
        let Some(open) = &self.open else { return };
        let resized = (open.laid_width - width).abs() > 0.25 || (open.laid_view - view).abs() > 0.5;
        if !open.stale && !resized {
            return;
        }
        let anchor = if self.restore.is_none() && open.laid_width > 0.0 {
            self.anchor_at(self.top_offset())
        } else {
            None
        };
        let at_top = self.scroll <= 0.5;
        if let Some(open) = &mut self.open {
            let sizes = ScreenSizes { slots: &open.slots, details: &self.details, view };
            open.laid = layout(&mut open.flow, width, &sizes);
            open.laid_width = width;
            open.laid_view = view;
            open.stale = false;
            // Blocks that fit now start at their left edge again.
            let room: HashMap<usize, f32> = open
                .laid
                .hots
                .iter()
                .filter_map(|hot| match hot.target {
                    Target::Scroll { id, content } => Some((id, content)),
                    _ => None,
                })
                .collect();
            self.sideways.retain(|id, _| room.contains_key(id));
            self.sideways.iter_mut().for_each(|(id, at)| *at = at.clamp(0.0, room[id].max(0.0)));
        }
        self.repaginate();
        if let (Some(anchor), false) = (anchor, at_top) {
            self.scroll = self.scroll_for(self.offset_of(anchor));
        }
    }

    fn repaginate(&mut self) {
        let columns = self.columns;
        if let Some(open) = &mut self.open {
            open.pages = if columns == 0 {
                Vec::new()
            } else {
                let rules =
                    Rules { height: PAGE_H - 2.0 * PAGE_PAD, whole: true, repeat_headers: false, landscape: &|_| false };
                paginate(&open.laid, &rules)
            };
        }
    }

    fn apply_restore(&mut self) {
        let Some(position) = self.restore else { return };
        if self.open.as_ref().is_none_or(|o| o.laid_width <= 0.0) {
            return;
        }
        self.scroll = position.scroll_y.clamp(0.0, self.max_scroll());
        // The saved offset is only right when nothing above it changed size.
        if let Some(open) = &self.open {
            let probe = self.top_offset() + TOP_BAND;
            let y = open.laid.restored_y(probe, position.top_line, self.view_height());
            if y != probe {
                self.scroll = self.scroll_for(y).clamp(0.0, self.max_scroll());
            }
        }
        if !self.is_loading() {
            self.restore = None;
        }
    }

    /// First line of the block at the top of the view, as saved for a view.
    pub fn top_line(&self) -> u32 {
        self.open.as_ref().map_or(1, |o| o.laid.top_block_line(self.top_offset() + TOP_BAND))
    }

    pub fn position(&self) -> Position {
        if let Some(position) = self.restore {
            return position;
        }
        Position { scroll_y: self.scroll, top_line: self.top_line() }
    }

    pub fn go_to(&mut self, position: Position) {
        self.restore = Some(position);
        self.target_scroll = None;
        self.ctx.request_repaint();
    }

    /// Centre a document offset in the view.
    pub fn reveal(&mut self, raw: u32) {
        let Some(y) = self.open.as_ref().and_then(|o| o.laid.y_of(raw)) else { return };
        self.restore = None;
        self.scroll = (self.scroll_for(y) - self.view_height() / 2.0).clamp(0.0, self.max_scroll());
        self.ctx.request_repaint();
    }

    pub fn scroll_to_anchor(&mut self, name: &str) -> bool {
        let Some(open) = &self.open else { return false };
        let anchors = &open.laid.anchors;
        let y = anchors.get(name).or_else(|| anchors.get(&name.to_lowercase())).copied();
        let Some(y) = y else { return false };
        self.restore = None;
        self.scroll = self.scroll_for(y).clamp(0.0, self.max_scroll());
        true
    }

    // ---- zoom and page layouts ------------------------------------------

    pub fn set_zoom(&mut self, zoom: f32) {
        if self.columns != 0 {
            self.leave_pages();
        }
        let zoom = (zoom.clamp(self.look.zoom.0, self.look.zoom.1) * 100.0).round() / 100.0;
        if (zoom - self.zoom).abs() > 0.001 {
            let anchor = self.anchor_at(self.top_offset());
            let at_top = self.scroll <= 0.5;
            self.zoom = zoom;
            self.update_layout();
            if let (Some(anchor), false) = (anchor, at_top) {
                self.scroll = self.scroll_for(self.offset_of(anchor));
            }
        }
        self.show_overlay(format!("{}%", (zoom * 100.0).round()));
    }

    pub fn show_overlay(&mut self, text: String) {
        self.overlay = Some((text, Instant::now() + self.look.overlay));
        self.ctx.request_repaint_after(self.look.overlay + Duration::from_millis(20));
    }

    fn leave_pages(&mut self) {
        let anchor = self
            .centre_page()
            .and_then(|page| self.open.as_ref()?.pages.get(page).map(|p| p.y0))
            .and_then(|y| self.anchor_at(y + 0.5));
        let at_top = self.scroll <= 0.5;
        self.columns = 0;
        self.update_layout();
        self.scroll = match anchor {
            Some(anchor) if !at_top => self.scroll_for(self.offset_of(anchor)).clamp(0.0, self.max_scroll()),
            _ => 0.0,
        };
    }

    /// Switch a page layout on, off, or to another number of pages per row.
    pub fn toggle_pages(&mut self, columns: usize) {
        if self.columns == columns {
            self.leave_pages();
            let zoom = self.baseline_zoom;
            self.zoom = zoom;
            let anchor = self.anchor_at(self.top_offset());
            self.update_layout();
            if let (Some(anchor), true) = (anchor, self.scroll > 0.5) {
                self.scroll = self.scroll_for(self.offset_of(anchor));
            }
            self.show_overlay(format!("{}%", (zoom * 100.0).round()));
            return;
        }
        if self.columns == 0 {
            self.baseline_zoom = self.zoom;
        }
        self.set_pages(columns);
        self.show_overlay(format!("{columns}-Up"));
    }

    fn set_pages(&mut self, columns: usize) {
        let at_top = self.scroll <= 0.5;
        let anchor = if self.columns == 0 {
            self.anchor_at(self.scroll - PAD_TOP + self.view_height() / 2.0)
        } else {
            self.centre_page()
                .and_then(|page| self.open.as_ref()?.pages.get(page).map(|p| p.y0 + 0.5))
                .and_then(|y| self.anchor_at(y))
        };
        self.columns = columns;
        self.zoom = 1.0;
        self.update_layout();
        self.repaginate();
        let (Some(anchor), Some(open)) = (anchor, &self.open) else { return };
        if at_top {
            self.scroll = 0.0;
            return;
        }
        let y = self.offset_of(anchor) + 0.5;
        let page = open.pages.partition_point(|p| p.y1 <= y).min(open.pages.len().saturating_sub(1));
        let centre = self.page_rect(page).center().y - self.view.top() + self.scroll;
        self.scroll = (centre - self.view.height() / 2.0).clamp(0.0, self.max_scroll());
    }

    /// Set zoom and page layout without anchoring, when showing a document.
    pub fn set_display(&mut self, columns: usize, zoom: f32) {
        self.columns = if matches!(columns, 2 | 3 | 6) { columns } else { 0 };
        self.baseline_zoom = zoom.clamp(self.look.zoom.0, self.look.zoom.1);
        self.zoom = if self.columns == 0 { self.baseline_zoom } else { 1.0 };
        if let Some(open) = &mut self.open {
            open.stale = true;
        }
    }

    /// Zoom to remember for the document.
    pub fn saved_zoom(&self) -> f32 {
        if self.columns == 0 { self.zoom } else { self.baseline_zoom }
    }

    // ---- text ------------------------------------------------------------

    pub fn selected(&self) -> Option<Range<u32>> {
        let (a, b) = self.selection?;
        (a != b).then(|| a.min(b)..a.max(b))
    }

    /// Selected text as shown, with line breaks between blocks.
    pub fn rendered_text(&self, raw: &Range<u32>) -> String {
        let Some(open) = &self.open else { return String::new() };
        let mut out = String::new();
        let mut visit = |block: &crate::text::TextBlock| {
            if block.raw.start >= raw.end || block.raw.end <= raw.start {
                return;
            }
            let part = block.slice(raw);
            if part.is_empty() {
                return;
            }
            if !out.is_empty() {
                out.push_str(match block.gap {
                    crate::text::Gap::Paragraph => "\n\n",
                    crate::text::Gap::Line => "\n",
                    crate::text::Gap::Cell => "\t",
                });
            }
            out.push_str(&part);
        };
        open.flow.boxes.iter().for_each(|b| b.texts(&mut visit));
        out
    }

    /// Let the document receive keys, as after a click into it.
    pub fn focus(&self) {
        self.ctx.memory_mut(|m| m.request_focus(egui::Id::unique("preview")));
    }

    pub fn select_all(&mut self) {
        if let Some(open) = &self.open {
            self.selection = Some((0, open.doc.text.raw.len() as u32));
        }
    }

    fn word_at(&self, raw: u32) -> Option<(u32, u32)> {
        let text = &self.open.as_ref()?.doc.text.raw;
        let at = raw as usize;
        let kind = |c: char| if c.is_alphanumeric() || c == '_' { 0 } else if c.is_whitespace() { 1 } else { 2 };
        let here = kind(text.get(at..)?.chars().next().or_else(|| text[..at].chars().next_back())?);
        let start = at - text[..at].chars().rev().take_while(|c| kind(*c) == here).map(char::len_utf8).sum::<usize>();
        let end = at + text[at..].chars().take_while(|c| kind(*c) == here).map(char::len_utf8).sum::<usize>();
        // Separate paragraphs may touch in the text.
        let (first, last) = self.paragraph_at(raw).unwrap_or((0, u32::MAX));
        Some(((start as u32).max(first), (end as u32).min(last)))
    }

    fn paragraph_at(&self, raw: u32) -> Option<(u32, u32)> {
        let mut found = None;
        let mut visit = |block: &crate::text::TextBlock| {
            if block.raw.start <= raw && raw <= block.raw.end && found.is_none() {
                found = Some((block.raw.start, block.raw.end));
            }
        };
        self.open.as_ref()?.flow.boxes.iter().for_each(|b| b.texts(&mut visit));
        found
    }

    /// Source lines (zero-based, end exclusive) covering a range of text.
    pub fn source_lines(&self, raw: &Range<u32>) -> Option<Range<u32>> {
        let open = self.open.as_ref()?;
        let rects = open.laid.rects(raw);
        let top = rects.iter().map(|(r, _)| r.y).fold(f32::MAX, f32::min);
        let bottom = rects.iter().map(|(r, _)| r.bottom()).fold(f32::MIN, f32::max);
        let touched = open.laid.blocks.iter().filter(|b| b.rect.bottom() > top + 1.0 && b.rect.y < bottom - 1.0);
        // The innermost blocks give the tightest range.
        let blocks: Vec<_> = touched.collect();
        let inner = blocks.iter().filter(|b| {
            !blocks.iter().any(|o| {
                o.lines.start >= b.lines.start
                    && o.lines.end <= b.lines.end
                    && o.lines.len() < b.lines.len()
            })
        });
        inner.fold(None, |all: Option<Range<u32>>, b| {
            Some(all.map_or(b.lines.clone(), |a| a.start.min(b.lines.start)..a.end.max(b.lines.end)))
        })
    }

    pub fn media_source(&self, index: usize) -> Option<(&MediaSource, &Loaded)> {
        let open = self.open.as_ref()?;
        Some((&open.doc.media.get(index)?.source, &open.slots.get(index)?.loaded))
    }

    // ---- drawing and input -----------------------------------------------

    pub fn ui(&mut self, ui: &mut Ui) -> (egui::Response, Vec<Event>) {
        let mut events = Vec::new();
        self.frame += 1;
        self.glyphs.begin();
        self.receive(&mut events);
        // A fixed name keeps the focus when the tab bar above appears.
        let view = ui.allocate_space(ui.available_size()).1;
        let response = ui.interact(view, egui::Id::unique("preview"), Sense::click_and_drag());
        self.view = view;
        let painter = ui.painter_at(view);
        painter.rect_filled(view, CornerRadius::ZERO, color(self.theme.resolve(Ink::Bg)));
        if self.open.is_none() {
            let text = match (&self.error, &self.pending) {
                (Some(error), _) => error.clone(),
                (None, Some(_)) => String::new(),
                (None, None) => "Select a Markdown file".to_owned(),
            };
            let ink = color(self.theme.resolve(Ink::FgFaded(70)));
            painter.text(view.center(), Align2::CENTER_CENTER, text, FontId::proportional(15.0), ink);
            return (response, events);
        }
        self.update_layout();
        self.apply_restore();
        self.input(ui, &response, &mut events);
        self.scroll = self.scroll.clamp(0.0, self.max_scroll());
        self.draw(ui, &painter, &response, &mut events);
        self.markers(ui, &painter, &mut events);
        self.scrollbar(ui, &painter);
        self.draw_overlay(&painter);
        self.glyphs.upload();
        self.drop_textures();
        self.fonts_ready = true;
        (response, events)
    }

    fn drop_textures(&mut self) {
        let frame = self.frame;
        if self.textures.len() > 60 {
            self.textures.retain(|_, t| t.used + 120 > frame);
        }
    }

    fn to_layout(&self, at: Pos2) -> Option<(f32, f32)> {
        let slices = self.slices();
        let slice = slices.iter().min_by(|a, b| {
            a.clip.distance_sq_to_pos(at).total_cmp(&b.clip.distance_sq_to_pos(at))
        })?;
        let inside = (at - slice.origin) / slice.scale;
        let y = if self.columns == 0 { inside.y } else { inside.y.clamp(slice.range.0, slice.range.1) };
        Some((inside.x, y))
    }

    /// The innermost interactive thing at a layout position.
    fn target_at(&self, x: f32, y: f32) -> Option<(Target, Rect)> {
        let open = self.open.as_ref()?;
        let shift = |hot: &crate::layout::Hot| {
            let inside = open.laid.scrolls.iter().position(|r| r.contains(x, y) && r.contains(r.x + 1.0, hot.rect.y));
            inside.and_then(|id| self.sideways.get(&id)).copied().unwrap_or(0.0)
        };
        let hits = open.laid.hots.iter().filter(|h| match h.target {
            Target::Scroll { .. } => h.rect.contains(x, y),
            _ => h.rect.contains(x + shift(h), y),
        });
        let rank = |t: &Target| match t {
            Target::Link(_) | Target::Rating { .. } => 0,
            Target::Field(_) => 1,
            Target::Image(_) | Target::Diagram(_) => 2,
            Target::Details(_) => 3,
            Target::Scroll { .. } => 4,
        };
        hits.min_by_key(|h| rank(&h.target)).map(|h| (h.target.clone(), h.rect))
    }

    fn input(&mut self, ui: &mut Ui, response: &egui::Response, events: &mut Vec<Event>) {
        let hover = response.hover_pos();
        let at = hover.and_then(|p| self.to_layout(p));
        let target = at.and_then(|(x, y)| self.target_at(x, y));
        if response.clicked() || response.drag_started() || response.secondary_clicked() {
            response.request_focus();
        }
        self.focused = response.has_focus();
        if self.focused {
            // Arrow keys scroll instead of moving the focus.
            let filter = egui::EventFilter { tab: false, horizontal_arrows: true, vertical_arrows: true, escape: false };
            ui.memory_mut(|m| m.set_focus_lock_filter(response.id, filter));
        }
        self.wheel(ui, hover.is_some(), &target);
        self.keys(ui);
        self.disarm();

        let raw_at = |this: &Self, p: Pos2| {
            let (x, y) = this.to_layout(p)?;
            let sideways = |id: usize| this.sideways.get(&id).copied().unwrap_or(0.0);
            this.open.as_ref()?.laid.hit(x, y, &sideways)
        };
        let over_diagram = matches!(target, Some((Target::Diagram(_), _)));
        if response.secondary_clicked() {
            if let Some(pos) = hover {
                let raw = raw_at(self, pos);
                let exact = raw.filter(|_| self.over_text(pos));
                let inside = |kind_is_note: bool| {
                    self.highlights
                        .iter()
                        .filter(|h| (h.kind == MarkKind::Note) == kind_is_note)
                        .filter(|h| exact.is_some_and(|r| h.raw.contains(&r) || h.raw.end == r))
                        .map(|h| h.id.clone())
                        .collect()
                };
                self.context = Context {
                    raw: exact,
                    highlights: inside(false),
                    notes: inside(true),
                    image: match &target {
                        Some((Target::Image(i) | Target::Diagram(i), _)) => Some(*i),
                        _ => None,
                    },
                };
            }
        }
        let pressed = ui.input(|i| i.pointer.button_pressed(PointerButton::Primary));
        if pressed && hover.is_some() && !over_diagram && self.bar_drag.is_none() && !self.on_bar(hover) {
            // The pointer may have moved on already.
            let origin = ui.input(|i| i.pointer.press_origin()).filter(|p| self.view.contains(*p)).or(hover);
            if let Some(raw) = origin.and_then(|p| raw_at(self, p)) {
                let shift = ui.input(|i| i.modifiers.shift);
                self.selection = match (shift, self.selection) {
                    (true, Some((anchor, _))) => Some((anchor, raw)),
                    _ => Some((raw, raw)),
                };
                self.selecting = true;
            }
        }
        if self.selecting {
            let released = ui.input(|i| i.pointer.button_released(PointerButton::Primary));
            if response.dragged_by(PointerButton::Primary) || (released && response.drag_stopped()) {
                if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                    let over = (pos.y - self.view.bottom()).max(0.0) - (self.view.top() - pos.y).max(0.0);
                    if over != 0.0 {
                        self.scroll += over * 0.25 / self.unit();
                        self.restore = None;
                        ui.ctx().request_repaint();
                    }
                    if let (Some(raw), Some((anchor, _))) = (raw_at(self, pos), self.selection) {
                        self.selection = Some((anchor, raw));
                    }
                }
            }
            if released {
                self.selecting = false;
            }
        }
        if response.triple_clicked() && !over_diagram {
            if let Some(raw) = hover.and_then(|p| raw_at(self, p)) {
                self.selection = self.paragraph_at(raw);
            }
        } else if response.double_clicked() && !over_diagram {
            if let Some(raw) = hover.and_then(|p| raw_at(self, p)) {
                let note = self.highlights.iter().find(|h| h.kind == MarkKind::Note && h.raw.contains(&raw));
                if let (Some(note), true) = (note, hover.is_some_and(|p| self.over_text(p))) {
                    events.push(Event::Note(note.id.clone()));
                } else {
                    self.selection = self.word_at(raw);
                }
            }
        } else if response.clicked() && self.selected().is_none() {
            match &target {
                Some((Target::Link(link), _)) => {
                    if let Some(href) = self.open.as_ref().and_then(|o| o.flow.links.get(*link as usize)) {
                        events.push(Event::Link(href.clone()));
                    }
                }
                Some((Target::Field(field), _)) => events.push(Event::Field(*field)),
                Some((Target::Rating { area, score }, _)) => {
                    events.push(Event::Rate { area: *area, score: *score });
                }
                Some((Target::Details(id), _)) => self.toggle_details(*id),
                _ => {}
            }
        }
        if let Some(pos) = hover.filter(|_| !self.on_bar(hover)) {
            let icon = match &target {
                Some((Target::Link(_) | Target::Field(_) | Target::Details(_) | Target::Rating { .. }, _)) => {
                    CursorIcon::PointingHand
                }
                Some((Target::Diagram(index), _)) => match (self.panning, self.armed) {
                    (Some(_), _) => CursorIcon::Grabbing,
                    (None, Some((armed, _))) if armed == *index => CursorIcon::Grab,
                    _ => CursorIcon::Default,
                },
                _ if self.over_text(pos) => CursorIcon::Text,
                _ => CursorIcon::Default,
            };
            ui.ctx().set_cursor_icon(icon);
        }
    }

    fn toggle_details(&mut self, id: usize) {
        let mut default = false;
        fn find(items: &[crate::flow::Bx], id: usize, out: &mut bool) {
            for item in items {
                match &item.kind {
                    crate::flow::Kind::Details { id: own, open, body, summary } => {
                        if *own == id {
                            *out = *open;
                        }
                        find(std::slice::from_ref(summary), id, out);
                        find(body, id, out);
                    }
                    crate::flow::Kind::Block(items) | crate::flow::Kind::Grid { items, .. } => find(items, id, out),
                    crate::flow::Kind::Flex(flex) => find(&flex.items, id, out),
                    crate::flow::Kind::Table(table) => {
                        for cell in table.rows.iter().flat_map(|row| &row.cells) {
                            find(std::slice::from_ref(&cell.content), id, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(open) = &mut self.open {
            find(&open.flow.boxes, id, &mut default);
            open.stale = true;
        }
        let state = self.details.entry(id).or_insert(default);
        *state = !*state;
        self.ctx.request_repaint();
    }

    fn over_text(&self, pos: Pos2) -> bool {
        let (Some((x, y)), Some(open)) = (self.to_layout(pos), &self.open) else { return false };
        open.laid.lines.iter().any(|l| l.rect.contains(x, y))
    }

    fn on_bar(&self, pos: Option<Pos2>) -> bool {
        pos.is_some_and(|p| p.x > self.view.right() - BAR - 8.0) && self.max_scroll() > 0.0
    }

    fn wheel(&mut self, ui: &Ui, hovered: bool, target: &Option<(Target, Rect)>) {
        if !hovered {
            return;
        }
        let (delta, zoom, modifiers) =
            ui.input(|i| (i.smooth_scroll_delta(), i.zoom_delta(), i.modifiers));
        if (zoom - 1.0).abs() > 0.001 {
            return;
        }
        if let (Some((Target::Diagram(index), rect)), Some((armed, _))) = (target, self.armed) {
            if armed == *index {
                let ticks = ui.input(|i| {
                    i.events
                        .iter()
                        .filter_map(|e| match e {
                            egui::Event::MouseWheel { delta, .. } => Some(delta.y.signum()),
                            _ => None,
                        })
                        .sum::<f32>()
                });
                if ticks != 0.0 {
                    self.zoom_diagram(*index, rect.w, 1.12_f32.powf(ticks));
                }
                return;
            }
        }
        if let Some((Target::Scroll { id, content }, _)) = target {
            let side = if modifiers.shift { delta.x + delta.y } else { delta.x };
            if side != 0.0 {
                let at = self.sideways.entry(*id).or_insert(0.0);
                *at = (*at - side / self.zoom).clamp(0.0, *content);
                return;
            }
        }
        if delta.y != 0.0 {
            self.restore = None;
            self.scroll -= delta.y / self.unit();
        }
    }

    fn keys(&mut self, ui: &Ui) {
        if !self.focused {
            return;
        }
        let page = self.view_height() * 0.9;
        let step = 40.0 / self.unit() * if self.columns == 0 { self.zoom } else { 1.0 };
        let mut to = None;
        ui.input_mut(|i| {
            let plain = Modifiers::NONE;
            for (key, delta) in [
                (Key::ArrowDown, step),
                (Key::ArrowUp, -step),
                (Key::PageDown, page),
                (Key::PageUp, -page),
                (Key::Space, page),
            ] {
                let count = i.count_and_consume_key(plain, key);
                if count > 0 {
                    to = Some(self.scroll + delta * count as f32);
                }
            }
            if i.consume_key(plain, Key::Home) || i.consume_key(Modifiers::COMMAND, Key::Home) {
                to = Some(0.0);
            }
            if i.consume_key(plain, Key::End) || i.consume_key(Modifiers::COMMAND, Key::End) {
                to = Some(f32::MAX);
            }
        });
        if let Some(to) = to {
            self.restore = None;
            self.scroll = to.clamp(0.0, self.max_scroll());
        }
    }

    fn draw(&mut self, ui: &mut Ui, painter: &egui::Painter, response: &egui::Response, events: &mut Vec<Event>) {
        let _ = &events;
        let Some(open) = self.open.take() else { return };
        self.open = Some(open);
        let slices = self.slices();
        let marks = self.marks();
        if self.columns > 0 {
            if let Some(open) = &self.open {
                for index in 0..open.pages.len() {
                    let card = self.page_rect(index);
                    if card.intersects(self.view) {
                        let edge = Stroke::new(1.0, color(self.theme.resolve(Ink::Border)));
                        let fill = color(self.theme.resolve(Ink::Bg).mix(crate::style::Rgba::hex(0xffffff), 0.02));
                        painter.rect(card, CornerRadius::same(3), fill, edge, StrokeKind::Inside);
                    }
                }
            }
        }
        // Pictures need `&mut self` while painting borrows the layout, so take
        // the parts that painting uses out of `self` for the moment.
        let Some(open) = self.open.take() else { return };
        let mut glyphs = std::mem::take(&mut self.glyphs);
        let sideways = self.sideways.clone();
        for slice in &slices {
            let view = View {
                laid: &open.laid,
                theme: self.theme,
                origin: slice.origin,
                zoom: slice.scale,
                clip: slice.clip,
                range: slice.range,
                scrolls: &|id| sideways.get(&id).copied().unwrap_or(0.0),
            };
            let mut pictures = Vec::new();
            paint::paint(painter, &mut glyphs, &view, &marks, &mut |p, index, rect| {
                pictures.push((p.clone(), index, rect));
            });
            for (p, index, rect) in pictures {
                self.draw_media(ui, &p, response, &open, index, rect, slice.scale, &mut glyphs);
            }
            self.draw_ratings(painter, &view);
            self.draw_side_bars(painter, &view);
        }
        self.glyphs = glyphs;
        self.open = Some(open);
        if let Some(index) = self.switching.take() {
            self.switch_drawer(index);
        }
    }

    fn draw_ratings(&self, painter: &egui::Painter, view: &View<'_>) {
        for hot in &view.laid.hots {
            if let Target::Rating { area, score } = hot.target {
                if self.answers.get(area as usize).is_some_and(|r| u32::from(*r) == score && score > 0) {
                    let rect = view.rect(hot.rect);
                    let ink = Color32::from_rgb(13, 148, 136);
                    let painter = painter.with_clip_rect(view.clip);
                    painter.rect(rect, CornerRadius::same(6), ink.gamma_multiply(0.19), Stroke::new(1.0, ink), StrokeKind::Inside);
                }
            }
        }
    }

    fn draw_side_bars(&self, painter: &egui::Painter, view: &View<'_>) {
        for hot in &view.laid.hots {
            if let Target::Scroll { id, content } = hot.target {
                let rect = view.rect(hot.rect);
                if !rect.intersects(view.clip) {
                    continue;
                }
                let track = rect.width() - 8.0;
                let share = hot.rect.w / (hot.rect.w + content);
                let at = self.sideways.get(&id).copied().unwrap_or(0.0) / content.max(1.0);
                let bar = egui::Rect::from_min_size(
                    pos2(rect.left() + 4.0 + at * track * (1.0 - share), rect.bottom() - 7.0),
                    vec2(track * share, 4.0),
                );
                let ink = color(self.theme.resolve(Ink::FgFaded(35)));
                painter.with_clip_rect(view.clip).rect_filled(bar, CornerRadius::same(2), ink);
            }
        }
    }

    fn marks(&self) -> Vec<Mark> {
        let rgba = |r, g, b, a: f32| Color32::from_rgba_unmultiplied(r, g, b, (a * 255.0) as u8);
        let mut marks: Vec<Mark> = Vec::new();
        for kind in [MarkKind::Normal, MarkKind::Important, MarkKind::Note] {
            for highlight in self.highlights.iter().filter(|h| h.kind == kind) {
                marks.push(match kind {
                    MarkKind::Normal => {
                        Mark { raw: highlight.raw.clone(), back: self.look.normal, text: None }
                    }
                    MarkKind::Important => Mark {
                        raw: highlight.raw.clone(),
                        back: self.look.important,
                        text: Some(self.look.important_text),
                    },
                    MarkKind::Note => {
                        Mark { raw: highlight.raw.clone(), back: rgba(120, 190, 135, 0.58), text: None }
                    }
                });
            }
        }
        marks.extend(self.hits.iter().map(|raw| Mark {
            raw: raw.clone(),
            back: Color32::from_rgb(0xf5, 0xd3, 0x4f),
            text: Some(Color32::from_rgb(0x11, 0x18, 0x27)),
        }));
        if let Some(raw) = self.selected() {
            marks.push(Mark { raw, back: rgba(66, 133, 244, 0.45), text: None });
        }
        marks
    }

    // ---- pictures and diagrams -------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn draw_media(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &egui::Response,
        open: &Open,
        index: usize,
        rect: egui::Rect,
        scale: f32,
        glyphs: &mut Glyphs,
    ) {
        let slot = &open.slots[index];
        if let Some(label) = &slot.label {
            let mut rect = rect;
            if slot.has_choice {
                self.draw_choice(ui, painter, response, open, index, rect.right_top(), scale);
                rect.min.y += TOOLBAR * scale;
            }
            let failed = matches!(slot.loaded, Loaded::Failed(_));
            if failed {
                let stroke = Stroke::new(1.0, color(self.theme.resolve(Ink::Error)).gamma_multiply(0.6));
                painter.rect(rect, CornerRadius::same(4), color(self.theme.resolve(Ink::ErrorBg)), stroke, StrokeKind::Inside);
            }
            let view = View {
                laid: label,
                theme: self.theme,
                origin: rect.min + vec2(6.0, 3.0) * scale,
                zoom: scale,
                clip: painter.clip_rect().intersect(rect),
                range: (0.0, label.height),
                scrolls: &|_| 0.0,
            };
            paint::paint(painter, glyphs, &view, &[], &mut |_, _, _| {});
            return;
        }
        if open.doc.media[index].source.is_diagram() {
            self.draw_diagram(ui, painter, response, open, index, rect, scale);
        } else {
            let key = &open.shown[index];
            let foreign = matches!(open.doc.media[index].source, MediaSource::Image(_) | MediaSource::Svg(_));
            if foreign && self.theme.is_dark() {
                let dark = || media::is_dark_on_clear(&slot.loaded);
                let known = !matches!(slot.loaded, Loaded::Pending);
                if known && *self.papers.entry(key.clone()).or_insert_with(dark) {
                    painter.rect_filled(rect, CornerRadius::same(4), color(Theme::Light.resolve(Ink::Bg)));
                }
            }
            self.draw_picture(painter, key, &slot.loaded, rect);
        }
    }

    fn draw_picture(&mut self, painter: &egui::Painter, key: &str, loaded: &Loaded, rect: egui::Rect) {
        let ppp = painter.pixels_per_point();
        let round = |v: f32| (v * ppp).round() / ppp;
        let rect = egui::Rect::from_min_size(pos2(round(rect.min.x), round(rect.min.y)), rect.size());
        let (texture, shown) = match loaded {
            Loaded::Pending => {
                painter.rect_filled(rect, CornerRadius::same(4), color(self.theme.resolve(Ink::CodeBg)));
                return;
            }
            Loaded::Failed(_) => return,
            Loaded::Raster { image, .. } => (self.raster_texture(key, image), rect),
            Loaded::Vector { tree, .. } => {
                let size = rect.size() * ppp;
                (self.vector_texture(key, tree, size), rect)
            }
        };
        if let Some(texture) = texture {
            painter.image(texture.id(), shown, FULL, Color32::WHITE);
        }
    }

    fn raster_texture(&mut self, key: &str, image: &image::RgbaImage) -> Option<TextureHandle> {
        let frame = self.frame;
        if let Some(texture) = self.textures.get_mut(key) {
            texture.used = frame;
            return texture.handle.clone();
        }
        let limit = self.ctx.input(|i| i.max_texture_side) as u32;
        let (w, h) = image.dimensions();
        let pixels = if w > limit || h > limit {
            let scale = limit as f32 / w.max(h) as f32;
            let (w, h) = (((w as f32 * scale) as u32).max(1), ((h as f32 * scale) as u32).max(1));
            let small = image::imageops::resize(image, w, h, image::imageops::FilterType::Triangle);
            egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], small.as_raw())
        } else {
            egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], image.as_raw())
        };
        let handle = self.ctx.load_texture(key, pixels, SMOOTH);
        self.textures.insert(key.to_owned(), Texture { handle: Some(handle.clone()), used: frame });
        Some(handle)
    }

    /// Texture of a vector picture at a pixel size, or the closest one there is.
    fn vector_texture(&mut self, key: &str, tree: &Arc<resvg::usvg::Tree>, size: Vec2) -> Option<TextureHandle> {
        let limit = TILE_LIMIT.min(self.ctx.input(|i| i.max_texture_side) as f32);
        let scale = (limit / size.x.max(size.y)).min((TILE_PIXELS / (size.x * size.y).max(1.0)).sqrt()).min(1.0);
        let (w, h) = ((size.x * scale).round().max(1.0) as u32, (size.y * scale).round().max(1.0) as u32);
        let exact = format!("{key}@{w}x{h}");
        let frame = self.frame;
        if let Some(texture) = self.textures.get_mut(&exact) {
            texture.used = frame;
            if texture.handle.is_some() {
                return texture.handle.clone();
            }
        } else if w * h <= 60_000 {
            // Small enough to draw at once, which avoids a flash of nothing.
            let image = media::rasterize(tree, w, h).map(pixels);
            let handle = image.map(|image| self.ctx.load_texture(exact.as_str(), image, SMOOTH));
            self.textures.insert(exact, Texture { handle: handle.clone(), used: frame });
            return handle;
        } else {
            self.textures.insert(exact.clone(), Texture { handle: None, used: frame });
            let (tree, reply) = (tree.clone(), self.inbox.reply());
            let name = exact.clone();
            self.pool.run_first(move || {
                let image = media::rasterize(&tree, w, h).map(pixels);
                reply.send(Message::Raster { key: name, image });
            });
        }
        let prefix = format!("{key}@");
        let best = self
            .textures
            .iter_mut()
            .filter(|(name, t)| name.starts_with(&prefix) && t.handle.is_some())
            .max_by_key(|(_, t)| t.used)?;
        best.1.used = frame;
        best.1.handle.clone()
    }

    fn diagram_key(open: &Open, index: usize) -> String {
        format!("{index}:{}", open.doc.media[index].source.key())
    }

    fn diagram_state(&mut self, open: &Open, index: usize, width: f32) -> DiagramView {
        let size = open.slots[index].natural();
        let fit = fit_zoom(size, width);
        let states = self.diagrams.entry(open.path.clone()).or_default();
        let state = states.entry(Self::diagram_key(open, index)).or_default();
        if !state.dirty {
            state.zoom = fit;
        }
        *state
    }

    fn change_diagram(&mut self, open: &Open, index: usize, change: impl FnOnce(&mut DiagramView)) {
        let states = self.diagrams.entry(open.path.clone()).or_default();
        change(states.entry(Self::diagram_key(open, index)).or_default());
        self.ctx.request_repaint();
    }

    fn zoom_diagram(&mut self, index: usize, width: f32, factor: f32) {
        let Some(open) = self.open.take() else { return };
        self.diagram_state(&open, index, width);
        self.change_diagram(&open, index, |s| {
            s.zoom = (s.zoom * factor).clamp(ZOOM_MIN, 4.0);
            s.dirty = true;
        });
        self.open = Some(open);
    }

    fn disarm(&mut self) {
        if let Some((_, Some(until))) = self.armed {
            if Instant::now() >= until {
                self.armed = None;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_diagram(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &egui::Response,
        open: &Open,
        index: usize,
        rect: egui::Rect,
        scale: f32,
    ) {
        let width = rect.width() / scale;
        let size = open.slots[index].natural();
        let state = self.diagram_state(open, index, width);
        let mut frame = rect;
        frame.min.y += TOOLBAR * scale;
        let plantuml = matches!(open.doc.media[index].source, MediaSource::PlantUml(_));
        let edge = Stroke::new(1.0, color(self.theme.resolve(Ink::Border)));
        painter.rect(frame, CornerRadius::same(8), Color32::TRANSPARENT, edge, StrokeKind::Inside);
        let inner = frame.shrink(4.5 * scale);
        let shown = vec2(size.w, size.h) * state.zoom * scale;
        let limit = ((shown - inner.size()) / scale).max(Vec2::ZERO);
        let scroll = state.scroll.clamp(Vec2::ZERO, limit);
        let target = egui::Rect::from_min_size(inner.min - scroll * scale, shown);
        let picture = painter.with_clip_rect(painter.clip_rect().intersect(inner));
        if plantuml {
            // These always have dark lines, so they get white paper.
            picture.rect(target, CornerRadius::same(6), Color32::WHITE, edge, StrokeKind::Inside);
        }
        self.draw_picture(&picture, &open.shown[index], &open.slots[index].loaded, target);

        // Pointer handling: click arms the viewport, dragging pans it.
        let pointer = ui.input(|i| i.pointer.interact_pos()).filter(|p| painter.clip_rect().contains(*p));
        let inside = pointer.is_some_and(|p| frame.contains(p)) && response.contains_pointer();
        let armed = self.armed.is_some_and(|(i, _)| i == index);
        if armed && inside && response.drag_started_by(PointerButton::Primary) {
            self.panning = Some(index);
            self.armed = Some((index, None));
        }
        if self.panning == Some(index) {
            let delta = response.drag_delta() / scale;
            if delta != Vec2::ZERO {
                self.change_diagram(open, index, |s| s.scroll = (scroll - delta).clamp(Vec2::ZERO, limit));
            }
            if ui.input(|i| !i.pointer.primary_down()) {
                self.panning = None;
                self.armed = Some((index, Some(Instant::now() + Duration::from_secs(2))));
                self.ctx.request_repaint_after(Duration::from_millis(2050));
            }
        } else if inside && response.clicked() {
            self.armed = if armed { None } else { Some((index, None)) };
        } else if armed && !inside && self.armed.is_some_and(|(_, until)| until.is_none()) && pointer.is_some() {
            let on_toolbar = pointer.is_some_and(|p| rect.contains(p));
            if !on_toolbar {
                self.armed = None;
            }
        }
        if armed {
            let ink = color(self.theme.resolve(Ink::Link)).gamma_multiply(0.8);
            painter.rect_stroke(frame, CornerRadius::same(8), Stroke::new(1.5, ink), StrokeKind::Inside);
        }
        if response.has_focus() && armed {
            let step = if ui.input(|i| i.modifiers.shift) { 240.0 } else { 120.0 };
            let mut delta = Vec2::ZERO;
            ui.input_mut(|i| {
                for (key, d) in [
                    (Key::ArrowLeft, vec2(-step, 0.0)),
                    (Key::ArrowRight, vec2(step, 0.0)),
                    (Key::ArrowUp, vec2(0.0, -step)),
                    (Key::ArrowDown, vec2(0.0, step)),
                ] {
                    if i.consume_key(Modifiers::NONE, key) || i.consume_key(Modifiers::SHIFT, key) {
                        delta += d;
                    }
                }
            });
            if delta != Vec2::ZERO {
                self.change_diagram(open, index, |s| s.scroll = (scroll + delta).clamp(Vec2::ZERO, limit));
            }
        }

        // Toolbar, right-aligned above the viewport.
        let button = vec2(30.4, 26.4) * scale;
        let gap = 5.6 * scale;
        let value_width = 57.6 * scale;
        let ink = color(self.theme.resolve(Ink::Fg));
        let mut x = rect.right() - value_width;
        let y = rect.top() + 1.0 * scale;
        painter.text(
            pos2(x + value_width / 2.0, y + button.y / 2.0),
            Align2::CENTER_CENTER,
            format!("{}%", (state.zoom * 100.0).round()),
            FontId::proportional(12.6 * scale),
            ink.gamma_multiply(0.86),
        );
        // A narrow window has no room for the arrows; dragging does the same.
        let choice = if open.slots[index].has_choice { 86.0 * scale + gap } else { 0.0 };
        let arrows = rect.width() >= value_width + 7.0 * (gap + button.x) + choice;
        let actions: [(&str, &str); 7] = [
            ("→", "Pan right"),
            ("↓", "Pan down"),
            ("↑", "Pan up"),
            ("←", "Pan left"),
            ("Fit", "Fit diagram"),
            ("+", "Zoom in"),
            ("−", "Zoom out"),
        ];
        for (label, tip) in actions.into_iter().skip(if arrows { 0 } else { 4 }) {
            x -= gap + button.x;
            if self.tool(ui, painter, response, egui::Rect::from_min_size(pos2(x, y), button), label, tip, scale) {
                self.armed = Some((index, None));
                self.change_diagram(open, index, |s| {
                    s.scroll = scroll;
                    match label {
                        "−" => (s.zoom, s.dirty) = ((s.zoom / 1.2).clamp(ZOOM_MIN, 4.0), true),
                        "+" => (s.zoom, s.dirty) = ((s.zoom * 1.2).clamp(ZOOM_MIN, 4.0), true),
                        "Fit" => *s = DiagramView::default(),
                        "←" => s.scroll.x -= 120.0,
                        "→" => s.scroll.x += 120.0,
                        "↑" => s.scroll.y -= 120.0,
                        _ => s.scroll.y += 120.0,
                    }
                    s.scroll = s.scroll.clamp(Vec2::ZERO, limit.max(Vec2::splat(0.0)));
                });
            }
        }
        if open.slots[index].has_choice {
            self.draw_choice(ui, painter, response, open, index, pos2(x - gap, rect.top()), scale);
        }
    }

    /// The button that names the renderer of a diagram and switches to the other.
    fn draw_choice(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &egui::Response,
        open: &Open,
        index: usize,
        right_top: Pos2,
        scale: f32,
    ) {
        let drawer = self.drawers.of(&open.doc.media[index].source);
        let size = vec2(86.0, 26.4) * scale;
        let area = egui::Rect::from_min_size(right_top + vec2(-size.x, scale), size);
        let label = format!("{} ⇄", drawer.part().name());
        if self.tool(ui, painter, response, area, &label, drawer.switch_text(), scale) {
            self.switching = Some(index);
        }
    }

    /// Draw a button above a diagram; true if it was clicked.
    fn tool(
        &self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &egui::Response,
        area: egui::Rect,
        label: &str,
        tip: &str,
        scale: f32,
    ) -> bool {
        let pointer = ui.input(|i| i.pointer.interact_pos()).filter(|p| painter.clip_rect().contains(*p));
        let over = pointer.is_some_and(|p| area.contains(p)) && response.contains_pointer();
        let back = color(self.theme.resolve(Ink::CodeBg));
        let back = if over { back.gamma_multiply(1.4) } else { back };
        let edge = Stroke::new(1.0, color(self.theme.resolve(Ink::Border)));
        painter.rect(area, CornerRadius::same(5), back, edge, StrokeKind::Inside);
        let ink = color(self.theme.resolve(Ink::Fg));
        painter.text(area.center(), Align2::CENTER_CENTER, label, FontId::proportional(13.0 * scale), ink);
        if over {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            response.clone().on_hover_text_at_pointer(tip);
        }
        over && response.clicked()
    }

    // ---- gutters, scroll bar and zoom badge --------------------------------

    fn track_y(&self, y: f32) -> f32 {
        self.view.top() + (self.scroll_for(y) / self.total_height().max(1.0)).clamp(0.0, 1.0) * self.view.height()
    }

    fn markers(&mut self, ui: &Ui, painter: &egui::Painter, events: &mut Vec<Event>) {
        let Some(open) = &self.open else { return };
        if self.max_scroll() <= 0.0 {
            return;
        }
        let click = ui.input(|i| {
            i.pointer.button_pressed(PointerButton::Primary).then(|| i.pointer.interact_pos()).flatten()
        });
        let hover = ui.input(|i| i.pointer.hover_pos());
        let mut jump = None;
        // Search hits on the right edge, merged where they touch.
        let right = self.view.right() - BAR - 15.0;
        let mut merged: Vec<(f32, f32, Vec<(f32, u32)>)> = Vec::new();
        for hit in &self.hits {
            let Some(y) = open.laid.y_of(hit.start) else { continue };
            let top = self.track_y(y);
            let bottom = top + 5.0;
            match merged.last_mut() {
                Some(last) if top <= last.1 + 2.0 => {
                    last.1 = last.1.max(bottom);
                    last.2.push((top, hit.start));
                }
                _ => merged.push((top, bottom, vec![(top, hit.start)])),
            }
        }
        for (top, bottom, targets) in &merged {
            let rect = egui::Rect::from_min_max(pos2(right, *top), pos2(right + 15.0, *bottom));
            let over = hover.is_some_and(|p| rect.expand(1.0).contains(p));
            let ink = if over { Color32::from_rgb(0xfd, 0xe6, 0x8a) } else { Color32::from_rgb(0xf7, 0xdc, 0x63) };
            painter.rect(rect, CornerRadius::same(3), ink, Stroke::new(1.0, Color32::from_black_alpha(70)), StrokeKind::Outside);
            if over {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if let Some(p) = click.filter(|p| rect.expand(1.0).contains(*p)) {
                let nearest = targets.iter().min_by(|a, b| (a.0 - p.y).abs().total_cmp(&(b.0 - p.y).abs()));
                jump = nearest.map(|t| t.1);
            }
        }
        // Highlights and notes on the left edge.
        for highlight in &self.highlights {
            let rects = open.laid.rects(&highlight.raw);
            let (Some(first), Some(last)) = (rects.first(), rects.last()) else { continue };
            let top = self.track_y(first.0.y);
            let bottom = self.track_y(last.0.bottom()).max(top + 5.0);
            let rect = egui::Rect::from_min_max(pos2(self.view.left() + 7.0, top), pos2(self.view.left() + 16.0, bottom));
            let ink = match highlight.kind {
                MarkKind::Normal => self.look.normal_marker,
                MarkKind::Important => self.look.important_marker,
                MarkKind::Note => Color32::from_rgba_unmultiplied(104, 174, 119, 245),
            };
            painter.rect_filled(rect, CornerRadius::same(4), ink);
            if hover.is_some_and(|p| rect.contains(p)) {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if click.is_some_and(|p| rect.contains(p)) {
                jump = Some(highlight.raw.start);
            }
        }
        for dot in &self.dots {
            let y = match dot.scroll_y {
                Some(scroll) => self.view.top() + (scroll / self.total_height().max(1.0)).clamp(0.0, 1.0) * self.view.height(),
                None => self.track_y(open.laid.y_of_line(dot.line)),
            };
            let rect = egui::Rect::from_min_size(pos2(self.view.left(), y), vec2(7.0, 8.0));
            painter.rect_filled(rect, CornerRadius::same(3), dot.color);
            if hover.is_some_and(|p| rect.contains(p)) {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if click.is_some_and(|p| rect.contains(p)) {
                events.push(Event::ViewDot(dot.view));
            }
        }
        if let Some(raw) = jump {
            self.selection = None;
            self.selecting = false;
            self.reveal(raw);
        }
    }

    fn scrollbar(&mut self, ui: &Ui, painter: &egui::Painter) {
        let max = self.max_scroll();
        if max <= 0.0 {
            self.bar_drag = None;
            return;
        }
        let track = egui::Rect::from_min_max(pos2(self.view.right() - BAR, self.view.top()), self.view.max);
        let handle = (track.height() * self.view_height() / self.total_height()).max(26.0);
        let travel = (track.height() - handle).max(1.0);
        let top = track.top() + travel * (self.scroll / max);
        let area = egui::Rect::from_min_size(pos2(track.left() + 2.0, top), vec2(BAR - 4.0, handle));
        let (pos, pressed, down) = ui.input(|i| {
            (i.pointer.interact_pos(), i.pointer.button_pressed(PointerButton::Primary), i.pointer.primary_down())
        });
        let over = pos.is_some_and(|p| track.contains(p));
        if let Some(p) = pos.filter(|p| pressed && track.contains(*p) && ui.ui_contains_pointer()) {
            self.bar_drag = Some(if area.contains(p) { p.y - top } else { handle / 2.0 });
            self.selecting = false;
        }
        if !down {
            self.bar_drag = None;
        }
        if let (Some(grab), Some(p)) = (self.bar_drag, pos) {
            self.scroll = ((p.y - grab - track.top()) / travel * max).clamp(0.0, max);
            self.restore = None;
            ui.ctx().request_repaint();
        }
        let strength = if self.bar_drag.is_some() { 75 } else if over { 55 } else { 32 };
        painter.rect_filled(track, CornerRadius::ZERO, color(self.theme.resolve(Ink::FgFaded(5))));
        painter.rect_filled(area, CornerRadius::same(4), color(self.theme.resolve(Ink::FgFaded(strength))));
        if self.bar_drag.is_some() {
            let total = self.open.as_ref().map_or(1, |o| o.doc.total_lines.max(1));
            let line = self.open.as_ref().map_or(1, |o| o.laid.source_line_at(self.top_offset() + 1.0));
            let text = format!("{} / {total}", line.clamp(1, total as u32));
            let ink = color(self.theme.resolve(Ink::Fg));
            let galley = painter.layout_no_wrap(text, FontId::monospace(12.0), ink);
            let middle = (top + handle / 2.0).clamp(track.top() + 20.0, track.bottom() - 20.0);
            let size = galley.size() + vec2(16.0, 7.0);
            let rect = egui::Rect::from_min_size(pos2(track.left() - size.x - 4.0, middle - size.y / 2.0), size);
            let edge = Stroke::new(1.0, color(self.theme.resolve(Ink::Border)));
            painter.rect(rect, CornerRadius::same(12), color(self.theme.resolve(Ink::Bg)).gamma_multiply(0.95), edge, StrokeKind::Inside);
            painter.galley(rect.min + vec2(8.0, 3.5), galley, ink);
        }
    }

    fn draw_overlay(&mut self, painter: &egui::Painter) {
        let Some((text, until)) = &self.overlay else { return };
        if Instant::now() >= *until {
            self.overlay = None;
            return;
        }
        let galley = painter.layout_no_wrap(text.clone(), FontId::proportional(16.0), Color32::from_rgb(0xf8, 0xfa, 0xfc));
        let size = galley.size() + vec2(24.0, 10.0);
        let rect = egui::Rect::from_min_size(pos2(self.view.center().x - size.x / 2.0, self.view.top() + 8.0), size);
        painter.rect_filled(rect, CornerRadius::same(8), Color32::from_rgba_unmultiplied(15, 23, 42, 225));
        painter.galley(rect.min + vec2(12.0, 5.0), galley, Color32::WHITE);
    }
}

const FULL: egui::Rect = egui::Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
const SMOOTH: TextureOptions = TextureOptions { mipmap_mode: Some(egui::TextureFilter::Linear), ..TextureOptions::LINEAR };

fn pixels(pixmap: resvg::tiny_skia::Pixmap) -> egui::ColorImage {
    let size = [pixmap.width() as usize, pixmap.height() as usize];
    let data = pixmap.pixels().iter().map(|p| Color32::from_rgba_premultiplied(p.red(), p.green(), p.blue(), p.alpha()));
    egui::ColorImage::new(size, data.collect())
}

fn media_keys(doc: &Document, path: &Path, theme: Theme, drawers: &Drawers) -> Vec<String> {
    let base = path.parent().unwrap_or(Path::new("/"));
    doc.media.iter().map(|m| media::key(&m.source, base, theme, drawers.of(&m.source))).collect()
}
