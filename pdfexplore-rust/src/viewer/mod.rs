//! The document pane: pages, zoom, layouts, selection, marks and search hits.
use crate::{
    doc::{Destination, Doc, Fit, OpenError, Target},
    geometry::{Area, Placement, center_page, layout_scale, main_page, place, resolve},
    marks::{Highlight, Note},
    pagetext::{copied, trimmed},
    render::{Drawn, Piece, Renderer, page_matrix, turned_size},
    state::{MAX_SCALE, MIN_SCALE, Pages, Scale, ViewState},
    textlayer::PageText,
    textwork::{Bounds, Found, Mark, Place, TextWorker},
};
use eframe::egui::{self, Color32, Pos2, Rect, TextureHandle, pos2, vec2};
use hayro::kurbo::{Affine, Point};
use mdexplore_rust::{
    jobs::{Inbox, Pool, Stamp, stamp},
    paint::color,
    search::Query,
    settings,
};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

mod draw;
mod input;

/// Width of the scroll bars.
const BAR: f32 = 12.0;
/// Pages whose text is kept.
const TEXTS: usize = 48;

/// Colours and limits that the settings file can change.
struct Look {
    zoom: (f64, f64),
    zoom_step: f64,
    overlay: Duration,
    /// Normal and important highlights, on white and on dark pages.
    light: [Color32; 2],
    dark: [Color32; 2],
    note: Color32,
    normal_marker: Color32,
    important_marker: Color32,
    note_marker: Color32,
    markers: usize,
}

impl Look {
    fn load() -> Self {
        let ink = |name: &str, default| color(settings::color(&format!("viewer_bridge.persistent_{name}_color"), default));
        // The Python application has other keys, and other colours, for these.
        let blue = |name: &str, default| color(settings::color(&format!("highlighter.{name}"), default));
        Self {
            zoom: (0.35, 3.0),
            zoom_step: 0.1,
            overlay: Duration::from_millis(850),
            light: [blue("normal", "rgba(0, 172, 200, 0.40)"), blue("important", "rgba(0, 229, 255, 0.70)")],
            dark: [blue("dark_normal", "rgba(0, 172, 200, 0.28)"), blue("dark_important", "rgba(0, 229, 255, 0.34)")],
            note: ink("note_fill", "rgba(120, 190, 135, 0.38)"),
            normal_marker: blue("normal_marker", settings::NORMAL_MARKER),
            important_marker: blue("important_marker", settings::IMPORTANT_MARKER),
            note_marker: ink("note_marker", "rgba(104, 174, 119, 0.96)"),
            markers: settings::number("viewer_bridge.search_indicator_max_entries", 2400.0).max(1.0) as usize,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The document is open (again).
    Loaded,
    /// A password is needed; `true` if the last one was wrong.
    Password(bool),
    Failed(String),
    /// A link to a web page.
    Web(String),
    /// Open the note with this id.
    Note(String),
    /// Text for the clipboard.
    Copied(String),
}

/// What was under the pointer when the context menu was opened.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub highlight: Option<String>,
    pub note: Option<String>,
}

/// Text selected on a single page; the page counts from 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selected {
    pub page: usize,
    pub range: Range<usize>,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    None,
    One(Selected),
    /// From one page to another.
    Several,
}

struct Picture {
    piece: Piece,
    texture: TextureHandle,
}

#[derive(Default)]
struct Pictures {
    whole: Option<Picture>,
    tiles: HashMap<[u32; 2], Picture>,
    /// What cannot be drawn.
    broken: Vec<Piece>,
}

struct Open {
    path: PathBuf,
    stamp: Stamp,
    doc: Arc<Doc>,
    renderer: Renderer,
    worker: TextWorker,
    pictures: HashMap<usize, Pictures>,
    texts: HashMap<usize, (Arc<PageText>, u64)>,
}

/// A point on a page as parts of its width and height, and where it shall be
/// in the view.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hold {
    page: usize,
    on_page: [f64; 2],
    at: [f64; 2],
}

/// Where to go once the pages are placed.
#[derive(Clone, Copy, Debug)]
enum Goal {
    /// Like `Hold`, for something on the page rather than the page itself.
    Mark(Hold),
    State(ViewState),
    Hold(Hold),
    Center(usize),
}

/// The single view a layout with several pages was opened from.
#[derive(Clone, Copy, Debug)]
struct Before {
    state: ViewState,
    /// The page then in the middle, once known.
    center: Option<usize>,
}

/// What the placement of pages was made from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key {
    width: f64,
    height: f64,
    scale: f64,
    pages: Pages,
    turns: u8,
}

struct Loaded {
    ticket: u64,
    path: PathBuf,
    stamp: Stamp,
    result: Result<Arc<Doc>, OpenError>,
}

pub struct Viewer {
    ctx: egui::Context,
    look: Look,
    open: Option<Open>,
    loading: Option<(u64, Instant)>,
    pub error: Option<String>,
    ticket: u64,
    pool: Pool,
    loads: Inbox<Loaded>,
    drawn: Inbox<Drawn>,
    found: Inbox<Found>,
    /// Documents closed last, for a quick return.
    recent: Vec<(PathBuf, Stamp, Arc<Doc>)>,

    pages: Pages,
    scale: Scale,
    /// How much larger pages are than when the layout was chosen.
    zoom: f64,
    /// The page whose size "page width" refers to.
    fit_page: usize,
    turns: u8,
    scroll: [f64; 2],
    placed: Placement,
    key: Option<Key>,
    /// The page shown as the current one, from 0.
    page: usize,
    goal: Option<Goal>,
    /// What was asked for until it is on screen.
    asked: Option<ViewState>,
    before: Option<Before>,
    changed: Instant,
    pub dark: bool,

    view: Rect,
    selection: Option<(Place, Place)>,
    selecting: bool,
    hand: bool,
    panning: bool,
    bar_drag: Option<(bool, f32)>,
    /// The mouse button was pressed on a marker.
    on_marker: bool,
    /// Wheel movement that is not a whole step yet.
    turned: f32,
    rail: Vec<draw::Marker>,
    /// Pages whose text was asked for.
    text_asked: Vec<usize>,
    pub focused: bool,
    pub context: Context,
    pub highlights: Vec<Highlight>,
    pub notes: Vec<Note>,
    marks_ticket: u64,
    mark_places: HashMap<String, Bounds>,
    query: Option<Arc<Query>>,
    search_ticket: u64,
    hits: BTreeMap<usize, Vec<Range<usize>>>,
    hit_places: Vec<(usize, Bounds)>,
    /// Go to the first hit as soon as it is found.
    find_first: bool,
    overlay: Option<(String, Instant)>,
    frame: u64,
    threads: usize,
}

impl Viewer {
    pub fn new(ctx: &egui::Context) -> Self {
        Self {
            ctx: ctx.clone(),
            look: Look::load(),
            open: None,
            loading: None,
            error: None,
            ticket: 0,
            pool: Pool::new("open", 1),
            loads: Inbox::new(ctx),
            drawn: Inbox::new(ctx),
            found: Inbox::new(ctx),
            recent: Vec::new(),
            pages: Pages::Single,
            scale: Scale::PageWidth,
            zoom: 1.0,
            fit_page: 0,
            turns: 0,
            scroll: [0.0; 2],
            placed: Placement::default(),
            key: None,
            page: 0,
            goal: None,
            asked: None,
            before: None,
            changed: Instant::now(),
            dark: false,
            view: Rect::ZERO,
            selection: None,
            selecting: false,
            hand: false,
            panning: false,
            bar_drag: None,
            on_marker: false,
            turned: 0.0,
            rail: Vec::new(),
            text_asked: Vec::new(),
            focused: false,
            context: Context::default(),
            highlights: Vec::new(),
            notes: Vec::new(),
            marks_ticket: 0,
            mark_places: HashMap::new(),
            query: None,
            search_ticket: 0,
            hits: BTreeMap::new(),
            hit_places: Vec::new(),
            find_first: false,
            overlay: None,
            frame: 0,
            threads: (settings::cores() / 2).clamp(2, 6),
        }
    }

    // ---- documents -------------------------------------------------------------

    /// Show a file at a position. The same file stays on screen until its new
    /// version is ready.
    pub fn load(&mut self, path: &Path, password: Option<String>, state: ViewState) {
        self.error = None;
        if self.open.as_ref().is_some_and(|o| o.path != path) {
            self.close();
        }
        self.ticket += 1;
        self.asked = Some(state);
        let (ticket, stamp) = (self.ticket, stamp(path));
        let again = self.open.as_ref().is_some_and(|o| o.stamp == stamp);
        if let Some(found) = self.recent.iter().position(|r| r.0 == path && r.1 == stamp && !again) {
            let (path, stamp, doc) = self.recent.remove(found);
            self.loads.reply().send(Loaded { ticket, path, stamp, result: Ok(doc) });
        } else {
            self.recent.retain(|r| r.0 != path);
            let (path, reply) = (path.to_path_buf(), self.loads.reply());
            self.pool.clear();
            self.pool.run(move || {
                let result = Doc::open(&path, password.as_deref()).map(Arc::new);
                reply.send(Loaded { ticket, path, stamp, result });
            });
        }
        self.loading = Some((ticket, Instant::now()));
    }

    pub fn close(&mut self) {
        self.ticket += 1;
        self.loading = None;
        self.error = None;
        if let Some(open) = self.open.take() {
            self.recent.insert(0, (open.path, open.stamp, open.doc));
            self.recent.truncate(1);
        }
        self.reset_view();
        self.highlights.clear();
        self.notes.clear();
        self.mark_places.clear();
        self.clear_hits();
        self.find_first = false;
    }

    fn reset_view(&mut self) {
        self.selection = None;
        self.selecting = false;
        self.context = Context::default();
        (self.pages, self.scale, self.zoom) = (Pages::Single, Scale::PageWidth, 1.0);
        (self.scroll, self.page, self.turns) = ([0.0; 2], 0, 0);
        (self.placed, self.key) = (Placement::default(), None);
        self.rail.clear();
        self.text_asked.clear();
        (self.goal, self.asked, self.before) = (None, None, None);
    }

    /// Whether a document is on screen.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    pub fn is_loading(&self) -> bool {
        self.loading.is_some()
    }

    pub fn page_count(&self) -> usize {
        self.open.as_ref().map_or(0, |o| o.doc.len())
    }

    fn receive(&mut self, events: &mut Vec<Event>) {
        for loaded in self.loads.take() {
            if loaded.ticket != self.ticket {
                continue;
            }
            self.loading = None;
            match loaded.result {
                Ok(doc) => {
                    self.install(loaded.path, loaded.stamp, doc);
                    events.push(Event::Loaded);
                }
                Err(error) => {
                    let asked = self.asked;
                    self.close();
                    self.asked = asked;
                    match error {
                        OpenError::Password(wrong) => {
                            self.error = Some("This PDF file is protected by a password.".into());
                            events.push(Event::Password(wrong));
                        }
                        OpenError::Other(text) => {
                            self.error = Some(text.clone());
                            events.push(Event::Failed(text));
                        }
                    }
                }
            }
        }
        for drawn in self.drawn.take() {
            self.take_picture(drawn);
        }
        for found in self.found.take() {
            match found {
                Found::Page(page, text) => {
                    if let Some(open) = &mut self.open {
                        open.texts.insert(page, (text, self.frame));
                    }
                }
                Found::Copied(text) => events.push(Event::Copied(text)),
                Found::Marks { ticket, places } if ticket == self.marks_ticket => {
                    self.mark_places = places.into_iter().collect();
                }
                Found::Hits { ticket, page, ranges, places } if ticket == self.search_ticket => {
                    if std::mem::take(&mut self.find_first)
                        && let Some(first) = places.first()
                    {
                        self.reveal(page, *first, 0.35);
                    }
                    self.hits.insert(page, ranges);
                    let room = self.look.markers.saturating_sub(self.hit_places.len());
                    self.hit_places.extend(places.into_iter().take(room).map(|p| (page, p)));
                }
                Found::Marks { .. } | Found::Hits { .. } => {}
            }
        }
    }

    fn install(&mut self, path: PathBuf, stamp: Stamp, doc: Arc<Doc>) {
        // Results for the old document must not be taken for the new one.
        (self.drawn, self.found) = (Inbox::new(&self.ctx), Inbox::new(&self.ctx));
        let asked = self.asked.unwrap_or_default();
        self.reset_view();
        self.open = Some(Open {
            path,
            stamp,
            renderer: Renderer::new(&doc, self.threads, &self.drawn.reply()),
            worker: TextWorker::new(&doc, self.found.reply()),
            doc,
            pictures: HashMap::new(),
            texts: HashMap::new(),
        });
        self.restore(asked);
        let (highlights, notes) = (std::mem::take(&mut self.highlights), std::mem::take(&mut self.notes));
        self.set_marks(highlights, notes);
        let (query, first) = (self.query.take(), self.find_first);
        self.search(query, first);
    }

    // ---- marks and hits ----------------------------------------------------------

    pub fn set_marks(&mut self, highlights: Vec<Highlight>, notes: Vec<Note>) {
        (self.highlights, self.notes) = (highlights, notes);
        self.marks_ticket += 1;
        let Some(open) = &self.open else { return };
        let highlights = self.highlights.iter().map(|h| (h.id.clone(), h.page - 1, h.range.clone()));
        let notes = self.notes.iter().map(|n| (n.id.clone(), n.page - 1, n.range.clone()));
        let marks: Vec<Mark> = highlights.chain(notes).collect();
        self.mark_places.retain(|id, _| marks.iter().any(|m| m.0 == *id));
        open.worker.marks(self.marks_ticket, marks);
    }

    fn clear_hits(&mut self) {
        self.search_ticket += 1;
        self.hits.clear();
        self.hit_places.clear();
    }

    /// Mark what a query finds. With `first` the view goes to the first hit.
    pub fn search(&mut self, query: Option<Arc<Query>>, first: bool) {
        self.clear_hits();
        self.find_first = first && query.is_some();
        self.query = query;
        if let Some(open) = &self.open {
            open.worker.search(self.search_ticket, self.query.clone());
        }
        self.ctx.request_repaint();
    }

    pub fn hit_count(&self) -> usize {
        self.hits.values().map(Vec::len).sum()
    }

    // ---- selection ------------------------------------------------------------------

    fn text(&self, page: usize) -> Option<&Arc<PageText>> {
        self.open.as_ref()?.texts.get(&page).map(|t| &t.0)
    }

    /// Both ends of the selection in reading order.
    fn ends(&self) -> Option<(Place, Place)> {
        let (a, b) = self.selection?;
        (a != b).then(|| (a.min(b), a.max(b)))
    }

    pub fn has_selection(&self) -> bool {
        self.ends().is_some()
    }

    pub fn selected(&self) -> Selection {
        let Some((from, to)) = self.ends() else { return Selection::None };
        if from.page != to.page {
            return Selection::Several;
        }
        let Some(text) = self.text(from.page) else { return Selection::None };
        let range = trimmed(text, from.unit..to.unit);
        if range.is_empty() {
            return Selection::None;
        }
        Selection::One(Selected { page: from.page + 1, text: copied(text, &range), range })
    }

    /// Select part of a page, counted from 0.
    pub fn select(&mut self, page: usize, range: Range<usize>) {
        self.selection = Some((Place { page, unit: range.start }, Place { page, unit: range.end }));
        self.ctx.request_repaint();
    }

    /// The text of a page, once it was read.
    pub fn text_of(&self, page: usize) -> Option<String> {
        self.text(page).map(|text| text.string())
    }

    /// The part of the window the document takes.
    pub fn rect(&self) -> Rect {
        self.view
    }

    pub fn clear_selection(&mut self) {
        self.selection = None;
    }

    /// Ask for the selected text; it comes as [`Event::Copied`].
    pub fn copy(&self) -> bool {
        match (&self.open, self.ends()) {
            (Some(open), Some((from, to))) => {
                open.worker.copy(from, to);
                true
            }
            _ => false,
        }
    }

    /// Let the document receive keys, as after a click into it.
    pub fn focus(&self) {
        self.ctx.memory_mut(|m| m.request_focus(egui::Id::unique("pdf-view")));
    }

    pub fn select_all(&mut self) {
        let last = self.page_count().saturating_sub(1);
        self.selection = Some((Place { page: 0, unit: 0 }, Place { page: last, unit: usize::MAX }));
    }

    // ---- places ----------------------------------------------------------------------

    /// The part of the scrolled area that is on screen.
    fn window(&self) -> Area {
        let [w, h] = self.client();
        Area { x: self.scroll[0], y: self.scroll[1], w, h }
    }

    /// The view without its scroll bars.
    fn client(&self) -> [f64; 2] {
        let (width, height) = self.room();
        let bar = if self.placed.size[0] > width + 0.5 { f64::from(BAR) } else { 0.0 };
        [width, (height - bar).max(1.0)]
    }

    fn room(&self) -> (f64, f64) {
        (f64::from(self.view.width() - BAR).max(1.0), f64::from(self.view.height()).max(1.0))
    }

    fn range(&self) -> [f64; 2] {
        let client = self.client();
        std::array::from_fn(|i| (self.placed.size[i] - client[i]).max(0.0))
    }

    /// The page nearest to a point of the scrolled area.
    fn page_near(&self, at: [f64; 2]) -> Option<usize> {
        let pages = &self.placed.pages;
        let near = |p: &Area| p.y - 2000.0 < at[1] && p.bottom() + 2000.0 > at[1];
        let distance = |n: &usize| pages[*n].distance(at);
        let close = (0..pages.len()).filter(|n| near(&pages[*n]));
        close.min_by(|a, b| distance(a).total_cmp(&distance(b))).or_else(|| {
            (0..pages.len()).min_by(|a, b| distance(a).total_cmp(&distance(b)))
        })
    }

    fn hold(&self, at: [f64; 2]) -> Option<Hold> {
        let point = [self.scroll[0] + at[0], self.scroll[1] + at[1]];
        let page = self.page_near(point)?;
        let area = self.placed.pages[page];
        Some(Hold { page, on_page: [(point[0] - area.x) / area.w, (point[1] - area.y) / area.h], at })
    }

    fn size_of(&self, page: usize) -> [f64; 2] {
        self.open.as_ref().and_then(|o| o.doc.shapes.get(page)).map_or([612.0, 792.0], |s| turned_size(s.size, self.turns))
    }

    /// The scale of one page on its own.
    fn single_scale(&self) -> f64 {
        let (width, height) = self.room();
        resolve(self.scale, self.size_of(self.fit_page), [width, height])
    }

    pub fn percent(&self) -> u32 {
        (self.single_scale() * 100.0).round() as u32
    }

    pub fn layout(&self) -> Pages {
        self.pages
    }

    /// Place the pages for the current size, and go where the view shall be.
    fn settle(&mut self) {
        let Some(open) = &self.open else { return };
        let (width, height) = self.room();
        let resized = self.key.is_some_and(|k| k.width != width);
        if resized && self.goal.is_none() && self.pages == Pages::Single {
            self.fit_page = self.page;
        }
        let area = [width, height];
        let scale = layout_scale(self.pages, self.scale, self.zoom, self.size_of(self.fit_page), area);
        let key = Key { width, height, scale, pages: self.pages, turns: self.turns };
        if self.key != Some(key) {
            let same = self.key.is_some_and(|old| Key { height, ..old } == key);
            if self.goal.is_none() && !same {
                let at = if self.pages == Pages::Single { [0.0; 2] } else { self.client().map(|s| s / 2.0) };
                self.goal = self.hold(at).map(Goal::Hold);
            }
            if !same {
                let sizes: Vec<[f64; 2]> = open.doc.shapes.iter().map(|s| turned_size(s.size, self.turns)).collect();
                self.placed = place(&sizes, self.pages, scale, width);
                self.changed = Instant::now();
            }
            self.key = Some(key);
        }
        if let Some(goal) = self.goal.take() {
            self.scroll = self.reach(goal);
            self.asked = None;
        }
        let range = self.range();
        self.scroll = std::array::from_fn(|i| self.scroll[i].clamp(0.0, range[i]));
        let window = self.window();
        self.page = match self.pages {
            Pages::Single => main_page(&self.placed, &window, self.page),
            pages => center_page(&self.placed, pages, &window),
        };
        if let Some(before) = &mut self.before {
            before.center.get_or_insert(self.page);
        }
    }

    fn reach(&self, goal: Goal) -> [f64; 2] {
        let last = self.placed.pages.len().saturating_sub(1);
        let (range, client) = (self.range(), self.client());
        match goal {
            Goal::Hold(hold) => {
                let area = self.placed.pages[hold.page.min(last)];
                let (origin, size) = ([area.x, area.y], [area.w, area.h]);
                std::array::from_fn(|i| origin[i] + hold.on_page[i] * size[i] - hold.at[i])
            }
            Goal::Mark(hold) => {
                let area = self.placed.pages[hold.page.min(last)];
                let [x, y] = self.reach(Goal::Hold(hold));
                let (left, right) = (area.right() - client[0], area.x);
                [if left <= right { self.scroll[0].clamp(left, right) } else { x }, y]
            }
            Goal::Center(page) => {
                let center = self.placed.pages[page.min(last)].center();
                std::array::from_fn(|i| center[i] - client[i] / 2.0)
            }
            Goal::State(state) => {
                let page = (state.page.max(1) as usize - 1).min(last);
                if state.pages != Pages::Single {
                    return self.reach(Goal::Center(page));
                }
                // The pixels were counted at another size of the window, the
                // parts were not; at a fixed scale the pixels are exact.
                let fixed = matches!(state.scale, Scale::Number(_));
                let count = self.page_count() as u32;
                // Parts of a document that had more or fewer pages mean nothing.
                let same = state.page_count == 0 || state.page_count == count;
                let place = |i: usize| match (state.ratio[i] > 0.0, state.scroll[i] > 0.0) {
                    (true, pixels) if !(pixels && (fixed || !same)) => state.ratio[i] * range[i],
                    _ => state.scroll[i].min(range[i]),
                };
                let there = [place(0), place(1)];
                let area = self.placed.pages[page];
                if let Some(offset) = state.offset.filter(|_| state.page <= count) {
                    return [there[0], area.y + offset * area.h];
                }
                let window = Area { x: there[0], y: there[1], w: client[0], h: client[1] };
                let known = state.ratio[1] > 0.0 && same;
                if !known && main_page(&self.placed, &window, page).abs_diff(page) > 1 {
                    // The position does not belong to the page; that counts more.
                    return [there[0], area.y];
                }
                there
            }
        }
    }

    // ---- position ------------------------------------------------------------------------

    pub fn state(&self) -> ViewState {
        let count = self.page_count() as u32;
        if let Some(asked) = self.asked {
            return ViewState { page_count: count.max(asked.page_count), ..asked };
        }
        let range = self.range();
        let area = self.placed.pages.get(self.page).filter(|_| self.pages == Pages::Single);
        ViewState {
            offset: area.map(|a| ((self.scroll[1] - a.y) / a.h * 1e6).round() / 1e6),
            pages: self.pages,
            scale: self.scale,
            page: self.page as u32 + 1,
            page_count: count,
            scroll: self.scroll.map(|s| (s * 10.0).round() / 10.0),
            ratio: std::array::from_fn(|i| if range[i] > 0.0 { (self.scroll[i] / range[i] * 1e7).round() / 1e7 } else { 0.0 }),
        }
    }

    pub fn restore(&mut self, state: ViewState) {
        self.asked = Some(state);
        self.goal = Some(Goal::State(state));
        self.before = None;
        (self.pages, self.scale, self.zoom) = (state.pages, state.scale, 1.0);
        self.fit_page = (state.page.max(1) as usize - 1).min(self.page_count().saturating_sub(1));
        self.page = self.fit_page;
        self.key = None;
        self.ctx.request_repaint();
    }

    /// Put the top of a page at the top of the view, or the page into the
    /// middle when several are side by side.
    fn go_to_page(&mut self, page: usize) {
        let page = page.min(self.page_count().saturating_sub(1));
        self.page = page;
        self.goal = Some(match self.pages {
            Pages::Single => Goal::Hold(Hold { page, on_page: [0.0; 2], at: [0.0; 2] }),
            _ => Goal::Center(page),
        });
        self.ctx.request_repaint();
    }

    /// Go to a place on a page and show it at this part of the view's height.
    /// A page that is narrow enough stays wholly in view.
    fn reveal(&mut self, page: usize, bounds: Bounds, height: f64) {
        let Some(open) = self.open.as_ref().filter(|o| page < o.doc.len()) else { return };
        let area = on_page(&open.doc, page, self.turns, bounds);
        let client = self.client();
        let y = (area[1] + area[3]) / 2.0;
        self.goal = Some(Goal::Mark(Hold { page, on_page: [area[0], y], at: [client[0] * 0.2, client[1] * height] }));
        self.asked = None;
        self.ctx.request_repaint();
    }

    /// Follow a link inside the document. A web address is given back.
    fn follow(&mut self, target: &Target) -> Option<String> {
        let last = self.page_count().saturating_sub(1);
        match target {
            Target::Web(address) => return Some(address.clone()),
            Target::Next => self.go_to_page((self.page + 1).min(last)),
            Target::Previous => self.go_to_page(self.page.saturating_sub(1)),
            Target::First => self.go_to_page(0),
            Target::Last => self.go_to_page(last),
            Target::Place(place) => self.visit(place),
        }
        None
    }

    fn visit(&mut self, to: &Destination) {
        let Some(open) = &self.open else { return };
        if self.pages != Pages::Single {
            return self.go_to_page(to.page);
        }
        let shape = open.doc.shapes[to.page];
        let matrix = page_matrix(&open.doc, to.page, self.turns);
        let [w, h] = turned_size(shape.size, self.turns);
        // Where the top left corner is in the page's own units.
        let corner = matrix.inverse() * Point::ZERO;
        let (point, scale) = match to.fit {
            Fit::Point { x, y, zoom } => ([x.unwrap_or(corner.x), y.unwrap_or(corner.y)], zoom.map(Scale::Number)),
            Fit::Page => ([corner.x, corner.y], Some(Scale::PageFit)),
            Fit::Width(y) => ([corner.x, y.unwrap_or(corner.y)], Some(Scale::PageWidth)),
            Fit::Height(x) => ([x.unwrap_or(corner.x), corner.y], Some(Scale::PageHeight)),
            Fit::Area([x0, y0, x1, y1]) => {
                let (width, height) = self.room();
                let scale = resolve(Scale::PageFit, [(x1 - x0).abs(), (y1 - y0).abs()], [width, height]);
                ([x0.min(x1), y0.max(y1)], Some(Scale::Number(scale)))
            }
        };
        let place = matrix * Point::new(point[0], point[1]);
        if let Some(scale) = scale {
            self.scale = scale;
            self.fit_page = to.page;
        }
        let on_page = [(place.x / w).clamp(0.0, 1.0), (place.y / h).clamp(0.0, 1.0)];
        self.goal = Some(Goal::Hold(Hold { page: to.page, on_page, at: [0.0; 2] }));
        self.page = to.page;
        self.ctx.request_repaint();
    }

    // ---- zoom and layouts ----------------------------------------------------------------------

    fn show_overlay(&mut self, text: impl Into<String>) {
        self.overlay = Some((text.into(), Instant::now() + self.look.overlay));
        self.ctx.request_repaint_after(self.look.overlay);
    }

    /// Set the scale of a single page; pages side by side follow in proportion.
    fn set_scale(&mut self, scale: f64) {
        let scale = scale.clamp(MIN_SCALE, MAX_SCALE);
        if self.pages != Pages::Single {
            self.zoom *= scale / self.single_scale();
        }
        self.scale = Scale::Number(scale);
        self.asked = None;
    }

    pub fn zoom_by(&mut self, steps: i32) {
        let (min, max) = self.look.zoom;
        let scale = (self.single_scale() + f64::from(steps) * self.look.zoom_step).clamp(min, max);
        self.set_scale(scale);
        self.show_overlay(format!("{}%", self.percent()));
    }

    /// Show single pages as wide as the window.
    pub fn fit_width(&mut self) {
        self.leave(Some(Scale::PageWidth));
        self.show_overlay("Fit Width");
    }

    pub fn full_size(&mut self) {
        self.leave(Some(Scale::Number(1.0)));
        self.show_overlay("100%");
    }

    /// Choose a layout, or go back to single pages if it is chosen already.
    pub fn toggle(&mut self, pages: Pages) {
        if self.pages == pages {
            self.leave(None);
            self.show_overlay(format!("{}%", self.percent()));
            return;
        }
        if self.pages == Pages::Single {
            self.before = Some(Before { state: self.state(), center: None });
            self.fit_page = self.page;
        } else if self.before.is_none_or(|b| b.center != Some(self.page)) {
            // Another page is in the middle now; that is the one to return to.
            let state = ViewState { pages: Pages::Single, scale: self.scale, page: self.page as u32 + 1, ..ViewState::default() };
            self.before = Some(Before { state, center: None });
        } else if let Some(before) = &mut self.before {
            before.center = None;
        }
        let page = self.before.map_or(self.page, |b| b.state.page.max(1) as usize - 1);
        (self.pages, self.zoom) = (pages, 1.0);
        self.goal = Some(Goal::Center(page));
        self.asked = None;
        self.show_overlay(match pages {
            Pages::Six => "6-Up",
            Pages::Three => "3-Up",
            _ => "2-Up",
        });
    }

    /// Return to single pages, at the page in the middle of the view.
    fn leave(&mut self, scale: Option<Scale>) {
        if self.pages != Pages::Single {
            let same = self.before.filter(|b| b.center == Some(self.page));
            self.goal = Some(match same {
                Some(before) if scale.is_none() && before.state.scale == self.scale => Goal::State(before.state),
                Some(before) => Goal::Hold(Hold { page: before.state.page.max(1) as usize - 1, on_page: [0.0; 2], at: [0.0; 2] }),
                None => Goal::Hold(Hold { page: self.page, on_page: [0.0; 2], at: [0.0; 2] }),
            });
            self.fit_page = same.map_or(self.page, |b| b.state.page.max(1) as usize - 1);
            self.page = self.fit_page;
            (self.pages, self.zoom, self.before) = (Pages::Single, 1.0, None);
        } else if scale.is_some() {
            self.fit_page = self.page;
        }
        if let Some(scale) = scale {
            self.scale = scale;
        }
        self.asked = None;
        self.ctx.request_repaint();
    }

    fn turn(&mut self, quarters: u8) {
        self.turns = (self.turns + quarters) % 4;
        self.go_to_page(self.page);
    }

    pub fn set_dark(&mut self, dark: bool) {
        self.dark = dark;
        self.ctx.request_repaint();
    }

    // ---- frame ---------------------------------------------------------------------------------------

    pub fn ui(&mut self, ui: &mut egui::Ui) -> (egui::Response, Vec<Event>) {
        let mut events = Vec::new();
        self.frame += 1;
        self.receive(&mut events);
        // A fixed name keeps the focus when the tab bar above appears.
        let view = ui.allocate_space(ui.available_size()).1;
        let response = ui.interact(view, egui::Id::unique("pdf-view"), egui::Sense::click_and_drag());
        self.view = view;
        let painter = ui.painter_at(view);
        painter.rect_filled(view, egui::CornerRadius::ZERO, Color32::from_rgb(0x0f, 0x12, 0x18));
        if self.open.is_none() {
            self.draw_empty(&painter);
            return (response, events);
        }
        self.settle();
        self.input(ui, &response, &mut events);
        // Keys and the wheel may have changed the scale or the place.
        self.settle();
        self.draw(ui, &painter);
        self.rails(ui, &painter);
        self.bars(ui, &painter);
        self.draw_overlay(&painter);
        (response, events)
    }
}

/// Bounds on a page as parts of its width and height, y downwards.
fn on_page(doc: &Doc, page: usize, turns: u8, [a, b, c, d]: Bounds) -> [f64; 4] {
    let matrix = page_matrix(doc, page, turns);
    let [w, h] = turned_size(doc.shapes[page].size, turns);
    let area = matrix.transform_rect_bbox(hayro::kurbo::Rect::new(a.into(), b.into(), c.into(), d.into()));
    [area.x0 / w, area.y0 / h, area.x1 / w, area.y1 / h]
}

/// From a page's own units to the screen.
fn to_screen(doc: &Doc, page: usize, turns: u8, area: Rect) -> Affine {
    let [w, h] = turned_size(doc.shapes[page].size, turns);
    let scale = Affine::scale_non_uniform(f64::from(area.width()) / w, f64::from(area.height()) / h);
    Affine::translate((f64::from(area.min.x), f64::from(area.min.y))) * scale * page_matrix(doc, page, turns)
}

fn map(matrix: &Affine, [x, y]: [f32; 2]) -> Pos2 {
    let p = *matrix * Point::new(x.into(), y.into());
    pos2(p.x as f32, p.y as f32)
}

#[cfg(test)]
mod tests;
