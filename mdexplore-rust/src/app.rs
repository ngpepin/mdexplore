//! The mdexplore window: documents, views, highlights, forms and copying.
use crate::{
    annotations::Annotations,
    copying,
    embed::Embedder,
    forms::{self, FieldKind, FieldRequest, FieldValue, SaveRequest},
    insertion::{InsertKind, InsertRequest, Selection},
    jobs::{Inbox, Pool, Watcher, stamp, start_program},
    markdown::{MediaSource, insertion_selection},
    media::{self, Drawers},
    pdf,
    preview::{self, Position, Preview, ViewDot},
    readiness, renderers,
    search::strip_inline_image_data_uris,
    session::{Anchor, Closed, Place, Session, markdown_from_json, markdown_to_json},
    settings,
    store::{self, HighlightKind},
    style::Theme,
    ui::{
        dialogs::{self, Answer, buttons, enter_pressed, modal, text_field},
        icons::Icon,
        shell::{Command, Info, Mode, Shell, ToolbarState, frame_layout},
        style,
        tabs::{self, MAX_LABEL, MAX_VIEWS, Tab, slot_color},
        take_key, tree,
        upgrades::{Report, Upgrades},
    },
};
use eframe::egui::{self, Id, Key, Modifiers, Panel, TextEdit, Ui};
use serde_json::Value;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime},
};

const EXTENSION: &str = "md";
const NOTE_SIZE: (u32, u32) = (420, 260);

/// The document being shown.
struct Current {
    /// As selected in the tree.
    path: PathBuf,
    /// Without symbolic links; views, highlights and notes belong to it.
    key: PathBuf,
    folder: PathBuf,
    name: String,
}

struct FieldDialog {
    title: String,
    id: String,
    kind: FieldKind,
    text: String,
    message: String,
    failed: bool,
    saving: bool,
    /// Set when a new field is inserted instead of an existing one changed.
    insert: Option<(InsertKind, bool, Selection)>,
    revision: String,
}

enum Dialog {
    Note { id: Option<String>, range: std::ops::Range<usize>, text: String, size: (u32, u32), opened: (u32, u32) },
    TabLabel { view: u64, text: String },
    Field(FieldDialog),
}

struct CopyJob {
    files: Vec<PathBuf>,
    /// Color name for the message; `None` for the current document.
    color: Option<String>,
}

enum Done {
    Pdf(PathBuf, Result<(), String>),
    Saved { key: PathBuf, field: bool, result: Result<forms::Saved, String> },
    Folder(CopyJob, Option<PathBuf>),
    Copied { job: CopyJob, pairs: Vec<(PathBuf, PathBuf)>, failed: usize, embedded: usize, folder: Option<PathBuf>, staging: Option<tempfile::TempDir> },
    ImagePath(usize, Option<PathBuf>),
    ImageSaved(Result<PathBuf, String>),
}

pub struct App {
    pub shell: Shell,
    pub preview: Preview,
    upgrades: Upgrades,
    /// [`renderers::changes`] when the diagrams were drawn.
    renderer_changes: u64,
    bar: tabs::Bar,
    current: Option<Current>,
    session: Session<Place>,
    /// Sessions of documents shown earlier, as saved.
    sessions: HashMap<PathBuf, Option<Value>>,
    annotations: Option<Annotations>,
    /// For the single step back.
    previous: Option<PathBuf>,
    dialog: Option<Dialog>,
    /// A dialog was closed; the document gets the focus back.
    refocus: bool,
    native_dialog: bool,
    inbox: Inbox<Done>,
    pool: Pool,
    embedder: Arc<Embedder>,
    staging: Vec<tempfile::TempDir>,
    exporting: bool,
    /// Dark or light pages, if other than the desktop has it. Lasts until the
    /// window is closed, as dark PDF pages do.
    pages: Option<Theme>,
    watcher: Watcher,
    reload_later: bool,
    /// Scroll to the first search hit once the document is ready.
    find_first: bool,
}

fn read_text(path: &Path) -> Option<String> {
    Some(String::from_utf8_lossy(&std::fs::read(path).ok()?).into_owned())
}

/// The text of searched files without embedded pictures, so that only the first
/// search reads them from disk.
#[derive(Default)]
struct SearchTexts {
    files: HashMap<PathBuf, (SystemTime, u64, Arc<str>)>,
    size: usize,
}

const MAX_SEARCH_TEXT: usize = 256 * 1024 * 1024;

fn searched_text(texts: &Mutex<SearchTexts>, path: &Path) -> Option<Arc<str>> {
    let state = std::fs::metadata(path).ok()?;
    let state = (state.modified().ok()?, state.len());
    if let Some((time, size, text)) = texts.lock().ok()?.files.get(path)
        && (*time, *size) == state
    {
        return Some(text.clone());
    }
    let text: Arc<str> = strip_inline_image_data_uris(&read_text(path)?, false).into();
    let mut texts = texts.lock().ok()?;
    if texts.size + text.len() > MAX_SEARCH_TEXT {
        *texts = SearchTexts::default();
    }
    texts.size += text.len();
    if let Some((.., old)) = texts.files.insert(path.to_path_buf(), (state.0, state.1, text.clone())) {
        texts.size -= old.len();
    }
    Some(text)
}

pub fn info() -> Info {
    let threads = settings::threads(
        "MDEXPLORE_SEARCH_THREADS",
        "MDEXPLORE_DEFAULT_SEARCH_SCAN_MAX_THREADS",
        settings::cores().min(8),
    );
    Info {
        name: "mdexplore",
        kind: tree::Kind { app: "mdexplore", extension: EXTENSION, icon: Icon::Markdown, symlink_icon: true },
        noun: "markdown",
        title: "Markdown",
        search_delay: settings::millis("MDEXPLORE_MATCH_TIMER_INTERVAL_MS", 3000),
        tree_delay: settings::millis("MDEXPLORE_TREE_SEARCH_REFRESH_DEBOUNCE_MS", 180),
        search_threads: threads,
        search_chunk: settings::number("MDEXPLORE_SEARCH_WORKER_CHUNK_SIZE", 8.0).max(1.0) as usize,
        colors_setting: "MDEXPLORE_HIGHLIGHT_COLORS",
        views_badge: store::session_has_multiple_views,
        copy_path: false,
        can_go_back: true,
        can_export: true,
        can_embed: true,
    }
}

pub fn pdf_options() -> pdf::Options {
    let default = pdf::Options::default();
    let ratio = |key: &str, default: f32| settings::number(key, default.into()).max(0.1) as f32;
    pdf::Options {
        wide_aspect: ratio("PDF_PRINT_WIDE_DIAGRAM_ASPECT_RATIO", default.wide_aspect),
        wide_gain: ratio("PDF_PRINT_WIDE_DIAGRAM_LANDSCAPE_GAIN", default.wide_gain),
        plantuml_aspect: ratio("PDF_PRINT_PLANTUML_LANDSCAPE_ASPECT_RATIO", default.plantuml_aspect),
        threads: settings::cores().clamp(2, 16),
    }
}

/// Export a Markdown file to a PDF, replacing the PDF only when complete.
///
/// # Errors
/// The file cannot be read, laid out or written.
pub fn export_pdf(source: &Path, output: &Path, drawers: &Drawers) -> Result<(), String> {
    let text = String::from_utf8_lossy(&std::fs::read(source).map_err(|e| e.to_string())?).into_owned();
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let title = source.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let bytes = pdf::export(text, source.parent().unwrap_or(Path::new("/")), &title, drawers, pdf_options())?;
    write_whole(output, &bytes).map_err(|e| format!("Could not write {}: {e}", output.display()))
}

fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = tempfile::Builder::new().prefix(".mdexplore-").tempfile_in(path.parent().unwrap_or(Path::new(".")))?;
    file.write_all(bytes)?;
    // A temporary file is private; the result gets the usual access rights.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path).map_or(0o644, |m| m.permissions().mode() & 0o777);
        file.as_file().set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    file.persist(path).map(|_| ()).map_err(|e| e.error)
}

impl App {
    pub fn new(ctx: &egui::Context, root: &Path) -> Self {
        style::install(ctx);
        ctx.options_mut(|o| o.zoom_with_keyboard = false);
        let threads = settings::threads("MDEXPLORE_PREVIEW_RENDER_THREADS", "", settings::cores().clamp(2, 8));
        let texts = Mutex::new(SearchTexts::default());
        let reader = Arc::new(move |path: &Path, _: &dyn Fn() -> bool| searched_text(&texts, path));
        Self {
            shell: Shell::new(ctx, info(), root, reader),
            preview: Preview::new(ctx, threads),
            upgrades: Upgrades::new(ctx),
            renderer_changes: renderers::changes(),
            bar: tabs::Bar::new("Top visible line"),
            current: None,
            session: Session::default(),
            sessions: HashMap::new(),
            annotations: None,
            previous: None,
            dialog: None,
            refocus: false,
            native_dialog: false,
            inbox: Inbox::new(ctx),
            pool: Pool::new("work", 3),
            embedder: Arc::default(),
            staging: Vec::new(),
            exporting: false,
            pages: None,
            watcher: Watcher::new(ctx, settings::millis("MDEXPLORE_FILE_CHANGE_WATCH_INTERVAL_MS", 1200).max(Duration::from_millis(200))),
            reload_later: false,
            find_first: false,
        }
    }

    // ---- documents ----------------------------------------------------------

    /// Show a document selected in the tree.
    pub fn open(&mut self, path: &Path) {
        if self.current.as_ref().is_some_and(|c| c.path == path) {
            return;
        }
        if self.busy_with_field() {
            self.shell.say("Save or cancel the open form field before navigating.", 4000);
            return;
        }
        let key = tree::resolve(path);
        if !key.is_file() {
            self.shell.say(format!("Markdown file is unavailable: {}", path.display()), 3500);
            return;
        }
        let is_link = std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink());
        if is_link && key != path && tree::has_extension(&key, EXTENSION) && key.starts_with(&self.shell.top_root) {
            self.shell.say(format!("Opening symlink target: {}...", key.display()), 2500);
            return self.go_to(&key);
        }
        self.keep_session();
        if let Some(old) = self.current.take() {
            self.previous = Some(old.key);
        }
        let (Some(folder), Some(name)) = (key.parent().map(Path::to_path_buf), key.file_name()) else { return };
        let name = name.to_string_lossy().into_owned();
        let saved = match self.sessions.get(&key) {
            Some(session) => session.clone(),
            None => store::load_view_sessions(&folder).remove(&name),
        };
        self.session = saved.as_ref().and_then(markdown_from_json).unwrap_or_default();
        let (layout, zoom) = store::view_display_state(saved.as_ref());
        self.sessions.insert(key.clone(), saved);
        self.preview.set_display(layout.into(), zoom as f32);
        self.preview.highlights.clear();
        self.annotations = None;
        let place = self.session.current().state;
        self.find_first = place == Place::default();
        self.shell.say(format!("Loading preview: {name}..."), 2500);
        self.preview.load(&key, position(place));
        self.watcher.watch(vec![(key.clone(), stamp(&key))]);
        self.current = Some(Current { path: path.to_path_buf(), key, folder, name });
    }

    /// Select a document in the tree, changing the root if it is elsewhere.
    pub fn go_to(&mut self, path: &Path) {
        if !path.starts_with(self.shell.root())
            && let Some(folder) = path.parent()
        {
            self.set_root(folder);
        }
        self.shell.select(path);
        self.open(path);
    }

    fn set_root(&mut self, root: &Path) {
        if self.busy_with_field() {
            self.shell.say("Save or cancel the open form field before navigating.", 4000);
            return;
        }
        if !root.is_dir() {
            self.shell.say("Recent directory is unavailable", 3500);
            return;
        }
        self.keep_session();
        self.close_document();
        self.shell.set_root(root);
    }

    fn close_document(&mut self) {
        if let Some(old) = self.current.take() {
            self.previous = Some(old.key);
        }
        self.preview.close();
        self.preview.set_display(0, 1.0);
        self.annotations = None;
        self.session = Session::default();
        self.watcher.watch(Vec::new());
        self.reload_later = false;
    }

    fn go_back(&mut self) {
        let Some(path) = self.previous.clone() else { return };
        if !path.is_file() {
            self.previous = None;
            self.shell.say("Previous document is unavailable", 3500);
            return;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        self.go_to(&path);
        self.shell.say(format!("Navigating back to: {name}..."), 2500);
        self.previous = None;
    }

    fn reload(&mut self) {
        let Some(current) = &self.current else { return };
        self.preview.forget_images();
        self.watcher.watch(vec![(current.key.clone(), stamp(&current.key))]);
        self.preview.load(&current.key, self.preview.position());
        self.find_first = false;
    }

    fn refresh(&mut self) {
        self.shell.refresh();
        match &self.current {
            Some(current) if !current.key.is_file() => {
                self.close_document();
                self.shell.say("Directory view refreshed; preview file no longer exists", 4500);
            }
            Some(_) => {
                self.reload();
                self.shell.say("Directory view refreshed", 2500);
            }
            None => self.shell.say("Directory view refreshed", 2500),
        }
    }

    fn document_ready(&mut self) {
        let (Some(current), Some(open)) = (&self.current, &self.preview.open) else { return };
        let annotations = Annotations::load(&current.folder, &current.name, &open.doc);
        let marks = annotations.marks(&open.doc);
        self.annotations = Some(annotations);
        self.preview.highlights = marks;
        if let Some(error) = &open.doc.form_error {
            self.shell.say(format!("Form editing unavailable: {error}"), 6000);
        }
        self.show_hits();
        if std::mem::take(&mut self.find_first)
            && let Some(first) = self.preview.hits.first().map(|h| h.start)
        {
            self.preview.reveal(first);
        }
        self.name_dots();
    }

    /// Mark the search terms in the document, if it is among the results.
    fn show_hits(&mut self) {
        let hits = match (&self.shell.query, &self.current, &self.preview.open) {
            (Some(query), Some(current), Some(open)) if self.shell.tree.matches.files.contains_key(&current.key) => {
                query.highlight_ranges(&open.doc.text.raw)
            }
            _ => Vec::new(),
        };
        self.preview.hits = hits.into_iter().map(|h| h.start as u32..h.end as u32).collect();
    }

    // ---- views ----------------------------------------------------------------

    fn here(&self) -> Place {
        let position = self.preview.position();
        Place { scroll_y: position.scroll_y.max(0.0).into(), top_line: position.top_line.max(1) }
    }

    fn capture(&mut self) {
        if self.preview.open.is_some() && self.preview.pending.is_none() {
            self.session.current_mut().state = self.here();
        }
    }

    /// Remember the views of the current document, on disk too if they changed.
    fn keep_session(&mut self) {
        self.capture();
        let Some(current) = &self.current else { return };
        if self.preview.error.is_some() {
            return;
        }
        let state = markdown_to_json(&self.session, self.preview.columns, f64::from(self.preview.saved_zoom() * 100.0).round() / 100.0);
        let old = self.sessions.get(&current.key).cloned().flatten();
        let keep = store::should_persist_view_session(&state);
        if (keep && old.as_ref() != Some(&state)) || (!keep && old.is_some()) {
            if let Err(error) = store::save_view_session(&current.folder, &current.name, Some(&state)) {
                self.shell.say(format!("Could not save the views of {}: {error}", current.name), 5000);
            }
        }
        let several = store::session_has_multiple_views(&state);
        let badges = &mut self.shell.tree.badges.views;
        if several { badges.insert(current.key.clone()) } else { badges.remove(&current.key) };
        self.sessions.insert(current.key.clone(), keep.then_some(state));
    }

    fn total_lines(&self) -> u32 {
        self.preview.open.as_ref().map_or(1, |o| o.doc.total_lines.max(1) as u32)
    }

    fn name_dots(&mut self) {
        let views = self.session.views.iter().filter_map(|view| {
            let (label, anchor) = (view.label.clone()?, view.anchor?);
            Some(ViewDot {
                view: view.id as i64,
                line: anchor.top,
                scroll_y: Some(anchor.scroll_y as f32),
                color: slot_color(view.color_slot),
                label,
            })
        });
        self.preview.dots = views.collect();
    }

    fn show_view(&mut self) {
        self.preview.go_to(position(self.session.current().state));
    }

    fn select_view(&mut self, id: u64) {
        if id != self.session.active {
            self.capture();
            self.session.active = id;
        }
        self.show_view();
    }

    fn add_view(&mut self) {
        if self.current.is_none() {
            self.shell.say("Open a markdown file before adding a view", 3000);
            return;
        }
        self.capture();
        let here = self.session.current().state;
        if self.session.add(here).is_none() {
            self.shell.say(format!("Maximum of {MAX_VIEWS} views reached"), 3500);
            return;
        }
        let count = self.session.views.len();
        self.shell.say(format!("Added view {count} of {MAX_VIEWS} at line {}", here.top_line), 3000);
        self.keep_session();
    }

    fn return_home(&mut self, id: u64) {
        self.select_view(id);
        let Some(anchor) = self.session.current().anchor else { return };
        self.session.current_mut().state = Place { scroll_y: anchor.scroll_y, top_line: anchor.top };
        self.show_view();
        self.shell.say(format!("Returned tab to labeled beginning at line {}", anchor.top), 3000);
    }

    fn tab_event(&mut self, event: tabs::Event) {
        match event {
            tabs::Event::Select(id) if id == self.session.active => {}
            tabs::Event::Select(id) => self.select_view(id),
            tabs::Event::Close(id) => {
                self.capture();
                let was = self.session.active;
                match self.session.close(id) {
                    Closed::Refused => self.shell.say("At least one view must remain open", 2500),
                    Closed::LabelCleared => {
                        self.shell.say("Closed labeled tab and returned to hidden default view", 3000);
                    }
                    Closed::Removed if self.session.active != was => self.show_view(),
                    Closed::Removed => {}
                }
                self.name_dots();
                self.keep_session();
            }
            tabs::Event::Home(id) => {
                self.return_home(id);
                self.keep_session();
            }
            tabs::Event::Reset(id) => {
                if id != self.session.active {
                    self.select_view(id);
                } else {
                    self.capture();
                }
                let place = self.session.current().state;
                self.session.current_mut().anchor = Some(Anchor { scroll_y: place.scroll_y, top: place.top_line });
                self.shell.say(format!("Reset tab beginning to line {}", place.top_line), 2800);
                self.name_dots();
                self.keep_session();
            }
            tabs::Event::EditLabel(view) => {
                self.capture();
                let text = self.session.view(view).label.clone().unwrap_or_default();
                self.dialog = Some(Dialog::TabLabel { view, text });
            }
            tabs::Event::Move(id, to) => {
                self.session.move_to(id, to);
                self.keep_session();
            }
        }
    }

    fn rename_tab(&mut self, view: u64, text: &str) {
        let place = self.session.view(view).state;
        let here = Anchor { scroll_y: place.scroll_y, top: place.top_line };
        let (label, cut) = self.session.set_label(view, text, here);
        match label {
            None => self.shell.say("Restored dynamic line-number tab label", 2500),
            Some(_) if cut => {
                self.shell.say(format!("Tab label updated and truncated to {MAX_LABEL} characters"), 3000);
            }
            Some(label) => self.shell.say(format!("Tab label updated to '{label}'"), 2500),
        }
        self.name_dots();
        self.keep_session();
    }

    // ---- highlights and notes ---------------------------------------------

    fn selected_offsets(&self) -> Option<std::ops::Range<usize>> {
        let (range, open) = (self.preview.selected()?, self.preview.open.as_ref()?);
        let text = &open.doc.text;
        // Spaces at the ends of a selection are not worth marking.
        let (mut start, mut end) = (range.start as usize, range.end as usize);
        let part = &text.raw[start..end];
        start += part.len() - part.trim_start().len();
        end -= part.len() - part.trim_end().len();
        (start < end).then(|| text.raw_to_preview(start)..text.raw_to_preview(end)).filter(|r| !r.is_empty())
    }

    fn save_marks(&mut self, notes: bool) {
        let (Some(current), Some(own), Some(open)) = (&self.current, &self.annotations, &self.preview.open) else {
            return;
        };
        self.preview.highlights = own.marks(&open.doc);
        let badges = &mut self.shell.tree.badges;
        let (result, set, any) = if notes {
            (store::save_notes(&current.folder, &current.name, &own.notes), &mut badges.notes, !own.notes.is_empty())
        } else {
            let saved = store::save_text_highlights(&current.folder, &current.name, &own.highlights);
            (saved, &mut badges.highlights, !own.highlights.is_empty())
        };
        if any { set.insert(current.key.clone()) } else { set.remove(&current.key) };
        if let Err(error) = result {
            let what = if notes { "notes" } else { "highlights" };
            self.shell.message("Could not save", format!("The {what} of {} could not be saved:\n{error}", current.name));
        }
    }

    fn add_highlight(&mut self, kind: HighlightKind) {
        let Some(range) = self.selected_offsets() else {
            return self.shell.say("Select text to highlight", 3000);
        };
        if let (Some(own), Some(open)) = (&mut self.annotations, &self.preview.open) {
            own.highlight(&open.doc, range, kind);
            self.save_marks(false);
            self.preview.selection = None;
            let text = if kind == HighlightKind::Important { "Important highlight added" } else { "Highlight added" };
            self.shell.say(text, 2500);
        }
    }

    fn remove_highlight(&mut self) {
        let selected = self.selected_offsets();
        let clicked = self.preview.context.highlights.clone();
        let Some(own) = &mut self.annotations else { return };
        if own.highlights.is_empty() {
            return self.shell.say("No persistent highlights to remove", 3000);
        }
        let mut ids = selected.map(|range| own.highlights_in(&range)).unwrap_or_default();
        if ids.is_empty() {
            ids = clicked;
        }
        if own.remove_highlights(&ids) {
            self.save_marks(false);
            self.shell.say("Highlight removed", 2500);
        } else {
            self.shell.say("No highlighted block selected", 3000);
        }
    }

    fn open_note(&mut self, id: &str) {
        let remembered = self.shell.config.note_dialog_size;
        let Some(note) = self.annotations.as_mut().and_then(|a| a.note(id)) else { return };
        let size = note.dialog_size.or(remembered).unwrap_or(NOTE_SIZE);
        let (range, text) = (note.start as usize..note.end as usize, note.text.clone());
        self.dialog = Some(Dialog::Note { id: Some(id.to_owned()), range, text, size, opened: size });
    }

    fn new_note(&mut self) {
        let Some(range) = self.selected_offsets() else {
            return self.shell.say("Select text to add a note", 3000);
        };
        let size = self.shell.config.note_dialog_size.unwrap_or(NOTE_SIZE);
        self.dialog = Some(Dialog::Note { id: None, range, text: String::new(), size, opened: size });
    }

    fn delete_note(&mut self, id: &str) {
        if self.annotations.as_mut().is_some_and(|a| a.delete_note(id)) {
            self.save_marks(true);
            self.shell.say("Note deleted", 2500);
        }
    }

    // ---- links ------------------------------------------------------------------

    fn follow(&mut self, href: &str) {
        let href = href.trim();
        if let Some(name) = href.strip_prefix('#') {
            let name = percent_encoding::percent_decode_str(name).decode_utf8_lossy().into_owned();
            if !name.is_empty() && !self.preview.scroll_to_anchor(&name) {
                self.shell.say(format!("No heading named {name}"), 3000);
            } else if name.is_empty() {
                self.preview.go_to(Position::default());
            }
            return;
        }
        if has_scheme(href) {
            let web = ["http:", "https:", "mailto:"].iter().any(|s| href.to_ascii_lowercase().starts_with(s));
            if web {
                self.shell.ctx.open_url(egui::OpenUrl::new_tab(href));
                self.shell.say(format!("Opening in the browser: {href}"), 2500);
            } else {
                self.shell.say(format!("This kind of link cannot be opened: {href}"), 3500);
            }
            return;
        }
        let Some(current) = &self.current else { return };
        let bare = href.split(['#', '?']).next().unwrap_or_default();
        let target = percent_encoding::percent_decode_str(bare).decode_utf8_lossy().into_owned();
        let path = tree::resolve(&current.folder.join(&target));
        if path.is_file() && tree::has_extension(&path, EXTENSION) {
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let fragment = href.split_once('#').map(|(_, f)| f.to_owned());
            if path == current.key {
                if let Some(fragment) = fragment {
                    self.follow(&format!("#{fragment}"));
                }
                return;
            }
            self.go_to(&path);
            self.shell.say(format!("Opening linked markdown: {name}..."), 2500);
        } else if path.exists() {
            self.shell.say(format!("Only Markdown files open here: {}", path.display()), 3500);
        } else {
            self.shell.say(format!("Linked file does not exist: {}", path.display()), 3500);
        }
    }

    // ---- form fields -------------------------------------------------------------

    fn busy_with_field(&self) -> bool {
        matches!(self.dialog, Some(Dialog::Field(_)))
    }

    fn edit_field(&mut self, index: u32) {
        let Some(open) = &self.preview.open else { return };
        let Some(field) = open.doc.fields.get(index as usize) else { return };
        let revision = open.revision.clone();
        match &field.value {
            FieldValue::Check(on) => {
                let request = FieldRequest { revision, id: field.id.clone(), value: FieldValue::Check(!on) };
                self.save_field(SaveRequest::Field(request), true);
            }
            FieldValue::Text(text) => {
                self.dialog = Some(Dialog::Field(FieldDialog {
                    title: self.field_title(index).unwrap_or_else(|| format!("Edit {}", field.id.replace(['-', '_'], " "))),
                    id: field.id.clone(),
                    kind: field.kind,
                    text: text.clone(),
                    message: "Only this designated area will change. Save updates Markdown; Cancel leaves it unchanged.".into(),
                    failed: false,
                    saving: false,
                    insert: None,
                    revision,
                }));
            }
        }
    }

    /// The first cell of the table row a field is in.
    fn field_title(&self, index: u32) -> Option<String> {
        let dom = &self.preview.open.as_ref()?.doc.dom;
        let own = index.to_string();
        let field = dom.elements(crate::dom::ROOT).into_iter().find(|id| dom.attr(*id, "data-mdform") == Some(&own))?;
        let row = dom.ancestor(field, |dom, id| dom.tag(id) == "tr")?;
        let cell = dom.nodes[row].children.iter().find(|id| matches!(dom.tag(**id), "td" | "th"))?;
        if dom.ancestor(field, |_, id| id == *cell).is_some() {
            return None;
        }
        let text = dom.text_content(*cell).split_whitespace().collect::<Vec<_>>().join(" ");
        (!text.is_empty()).then_some(text)
    }

    fn new_field(&mut self, kind: InsertKind, new_column: bool, selection: Selection) {
        let Some(open) = &self.preview.open else { return };
        let check = kind == InsertKind::Check;
        self.dialog = Some(Dialog::Field(FieldDialog {
            title: if check { "Checkbox label" } else { "Text shown when the field is empty" }.into(),
            id: String::new(),
            kind: FieldKind::Field,
            text: if check { crate::insertion::DEFAULT_CHECK_LABEL } else { forms::DEFAULT_PLACEHOLDER }.into(),
            message: match new_column {
                true => "Insert a column to the right, with this control in the selected row. Other cells in the new column stay blank.",
                false => "Keep the selected text and add a space followed by this control.",
            }
            .into(),
            failed: false,
            saving: false,
            insert: Some((kind, new_column, selection)),
            revision: open.revision.clone(),
        }));
    }

    fn save_field(&mut self, request: SaveRequest, field: bool) {
        let Some(current) = &self.current else { return };
        let (key, reply) = (current.key.clone(), self.inbox.reply());
        self.pool.run(move || {
            let result = forms::save_field(&key, &request);
            reply.send(Done::Saved { key, field, result });
        });
    }

    fn field_saved(&mut self, result: Result<forms::Saved, String>) {
        match result {
            Ok(saved) => {
                self.dialog = None;
                let text = if saved.unchanged {
                    "No change; nothing written."
                } else {
                    "Saved. Original snapshot retained in .preedit.md."
                };
                self.shell.say(text, 4000);
                if !saved.unchanged || std::mem::take(&mut self.reload_later) {
                    self.reload();
                }
            }
            Err(error) => match &mut self.dialog {
                Some(Dialog::Field(dialog)) => {
                    dialog.saving = false;
                    dialog.failed = true;
                    dialog.message = format!("{error} Your draft is still here; copy it before refreshing.");
                }
                _ => self.shell.message("Could not save the form field", error),
            },
        }
    }

    // ---- copying -------------------------------------------------------------

    fn copy_files(&mut self, frame: &eframe::Frame, job: CopyJob) {
        if self.shell.to_folder {
            let start = self.shell.copy_folder.clone().unwrap_or_else(|| self.shell.scope.clone());
            self.native_dialog = true;
            let (reply, done) = (self.inbox.reply(), Inbox::<Option<PathBuf>>::new(&self.shell.ctx));
            dialogs::pick_folder(frame, "Select Target Directory", Some(&start), done.reply());
            dialogs::forward(done, reply, move |folder| Done::Folder(job, folder));
        } else {
            self.run_copy(job, None);
        }
    }

    fn run_copy(&mut self, job: CopyJob, folder: Option<PathBuf>) {
        self.capture();
        let embed = self.shell.config.copy_base64_images_enabled;
        let (reply, embedder) = (self.inbox.reply(), self.embedder.clone());
        let default = (settings::cores() * 2).clamp(2, 24);
        let key = "MDEXPLORE_DEFAULT_BASE64_IMAGE_WORKER_THREADS";
        let threads = settings::threads("MDEXPLORE_BASE64_IMAGE_THREADS", key, default);
        self.shell.say(format!("Copying {} file(s)...", job.files.len()), 0);
        self.pool.run(move || {
            let files = copying::unique_files(job.files.iter().cloned());
            let mut failed = job.files.len().saturating_sub(files.len());
            let staging = match (&folder, embed) {
                (None, true) => tempfile::Builder::new().prefix("mdexplore-copy-").tempdir().ok(),
                _ => None,
            };
            let (mut pairs, mut embedded) = (Vec::new(), 0);
            for file in files {
                let target = folder.as_deref().or(staging.as_ref().map(|s| s.path()));
                let Some(target) = target else {
                    pairs.push((file.clone(), file));
                    continue;
                };
                let name = file.file_name().unwrap_or_default();
                let mut to = target.join(name);
                if folder.is_none() && to.exists() {
                    // Files with the same name from different folders.
                    let own = target.join(format!("{}", pairs.len() + 1));
                    let _ = std::fs::create_dir(&own);
                    to = own.join(name);
                }
                match copy_document(&file, &to, embed.then_some((&*embedder, threads))) {
                    Ok(count) => {
                        embedded += count;
                        pairs.push((file, to));
                    }
                    Err(_) => failed += 1,
                }
            }
            reply.send(Done::Copied { job, pairs, failed, embedded, folder, staging });
        });
    }

    fn copied(&mut self, job: CopyJob, pairs: Vec<(PathBuf, PathBuf)>, failed: usize, embedded: usize, folder: Option<PathBuf>, staging: Option<tempfile::TempDir>) {
        let embed = self.shell.config.copy_base64_images_enabled;
        let count = pairs.len();
        let kind = job.color.as_ref().map(|c| format!("{c} highlighted ")).unwrap_or_default();
        if let Some(folder) = folder {
            let (colors, views, highlights) = self.merge_metadata(&pairs, &folder);
            let note = if embed { format!("; BASE64 images embedded {embedded}") } else { String::new() };
            let text = format!(
                "Copied {count} {kind}file(s) to {} (metadata: colors {colors}, views {views}, highlights {highlights}; failures {failed}{note})",
                folder.display()
            );
            self.shell.say(text, if job.color.is_some() { 5500 } else { 5000 });
            return;
        }
        let files: Vec<PathBuf> = pairs.into_iter().map(|(_, to)| to).collect();
        if let Err(error) = self.shell.clipboard.set_files(&files) {
            self.shell.message("Could not copy", error);
            return;
        }
        // Files on the clipboard must exist until this program ends.
        self.staging.extend(staging);
        let mut note = if embed { format!(" (BASE64 images embedded {embedded})") } else { String::new() };
        if embed && failed > 0 {
            note += &format!(" [staging failures {failed}]");
        }
        let text = match (&job.color, files.first()) {
            (Some(color), _) => {
                format!("Copied {count} {color} highlighted file(s) from {}{note}", self.shell.scope.display())
            }
            (None, Some(file)) => {
                let name = file.file_name().unwrap_or_default().to_string_lossy();
                format!("Copied previewed file to clipboard: {name}{note}")
            }
            (None, None) => "Previewed file is unavailable".into(),
        };
        self.shell.say(text, 4000);
    }

    /// Give copied files the colour, views and highlights of the originals.
    fn merge_metadata(&mut self, pairs: &[(PathBuf, PathBuf)], folder: &Path) -> (usize, usize, usize) {
        self.keep_session();
        let mut counts = (0, 0, 0);
        for (from, to) in pairs.iter().filter(|(from, to)| tree::resolve(from) != tree::resolve(to)) {
            let (Some(source), Some(old), Some(new)) = (from.parent(), from.file_name(), to.file_name()) else { continue };
            let (old, new) = (old.to_string_lossy().into_owned(), new.to_string_lossy().into_owned());
            let color = self.shell.tree.color(from);
            counts.0 += usize::from(color.is_some());
            let _ = self.shell.tree.set_color(to, color.as_deref());
            let session = match self.sessions.get(from) {
                Some(session) => session.clone(),
                None => store::load_view_sessions(source).remove(&old),
            };
            let session = session.filter(store::should_persist_view_session);
            counts.1 += usize::from(session.is_some());
            if session.is_some() || store::load_view_sessions(folder).contains_key(&new) {
                let _ = store::save_view_session(folder, &new, session.as_ref());
            }
            let highlights = store::load_text_highlights(source).remove(&old).unwrap_or_default();
            counts.2 += usize::from(!highlights.is_empty());
            if !highlights.is_empty() || store::load_text_highlights(folder).contains_key(&new) {
                let _ = store::save_text_highlights(folder, &new, &highlights);
            }
        }
        if folder.starts_with(self.shell.root()) {
            self.shell.read_badges();
        }
        counts
    }

    fn copy_source(&mut self) {
        let (Some(range), Some(current)) = (self.preview.selected(), &self.current) else { return };
        let Some(text) = read_text(&current.key) else {
            return self.shell.say("Could not read source markdown file", 3000);
        };
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let found = self.preview.source_lines(&range).filter(|_| !lines.is_empty());
        let (part, message, millis) = match found {
            Some(range) => {
                let start = (range.start as usize).min(lines.len() - 1);
                let end = (range.end as usize).clamp(start + 1, lines.len());
                (lines[start..end].concat(), format!("Copied source markdown lines {}-{end}", start + 1), 3500)
            }
            None => (text.clone(), "Could not map selection exactly; copied full source markdown".into(), 4500),
        };
        self.shell.ctx.copy_text(part);
        self.shell.say(message, millis);
    }

    // ---- pictures ----------------------------------------------------------------

    fn copy_image(&mut self, index: usize) {
        let result = self.preview.media_source(index).ok_or("No image".to_owned()).and_then(|(_, m)| media::to_rgba(m));
        match result {
            Ok(image) => {
                let size = [image.width() as usize, image.height() as usize];
                self.shell.ctx.copy_image(egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw()));
                self.shell.say("Copied image", 2500);
            }
            Err(_) => self.shell.message("Copy Image Failed", "The selected preview image could not be copied."),
        }
    }

    fn save_image(&mut self, frame: &eframe::Frame, index: usize) {
        let (Some(current), Some((source, _))) = (&self.current, self.preview.media_source(index)) else { return };
        let link = match source {
            MediaSource::Image(link) => link.as_str(),
            _ => "",
        };
        let name = image_name(link);
        self.native_dialog = true;
        let (reply, done) = (self.inbox.reply(), Inbox::<Option<PathBuf>>::new(&self.shell.ctx));
        dialogs::pick_png(frame, "Save Image", &current.folder, &name, done.reply());
        dialogs::forward(done, reply, move |path| Done::ImagePath(index, path));
    }

    fn write_image(&mut self, index: usize, path: &Path) {
        let Some((_, loaded)) = self.preview.media_source(index) else { return };
        let (loaded, path, reply) = (loaded.clone(), dialogs::png_path(path), self.inbox.reply());
        self.pool.run(move || {
            let saved = media::to_png(&loaded).and_then(|png| write_whole(&path, &png).map_err(|e| e.to_string()));
            reply.send(Done::ImageSaved(saved.map(|()| path)));
        });
    }

    // ---- toolbar actions ------------------------------------------------------

    fn export(&mut self) {
        let Some(current) = &self.current else {
            return self.shell.message("No file selected", "Select a markdown file before exporting to PDF.");
        };
        if self.exporting {
            return self.shell.say("PDF export already in progress", 3000);
        }
        self.exporting = true;
        let (source, output, reply) = (current.key.clone(), current.key.with_extension("pdf"), self.inbox.reply());
        self.shell.say(format!("Preparing PDF for {}...", current.name), 0);
        let drawers = self.preview.drawers.clone();
        self.pool.run(move || {
            let work = std::panic::AssertUnwindSafe(|| export_pdf(&source, &output, &drawers));
            let result = std::panic::catch_unwind(work).unwrap_or_else(|_| Err("The document could not be laid out.".into()));
            reply.send(Done::Pdf(output, result));
        });
    }

    fn edit(&mut self) {
        let Some(current) = &self.current else {
            return self.shell.message("No file selected", "Select a markdown file before using Edit.");
        };
        if let Err(text) = open_editor(&current.key) {
            self.shell.message("Visual Studio Code not found", text);
        }
    }

    fn run(&mut self, frame: &eframe::Frame, command: Command) {
        match command {
            Command::OpenRoot(root) => self.set_root(&root),
            Command::Back => self.go_back(),
            Command::Refresh => self.refresh(),
            Command::Dark => {
                let theme = if self.preview.theme.is_dark() { Theme::Light } else { Theme::Dark };
                // Back to what the desktop has means to follow it again.
                self.pages = (theme != desktop_theme(&self.shell.ctx)).then_some(theme);
                let name = if theme.is_dark() { "Dark" } else { "Light" };
                self.shell.say(format!("{name} Markdown pages"), 2500);
            }
            Command::Export => self.export(),
            Command::AddView => self.add_view(),
            Command::Edit => self.edit(),
            Command::CopyCurrent => match &self.current {
                None => self.shell.say("No previewed markdown file to copy", 3000),
                Some(current) if !current.key.is_file() => self.shell.say("Previewed file is unavailable", 3000),
                Some(current) => {
                    let job = CopyJob { files: vec![current.key.clone()], color: None };
                    self.copy_files(frame, job);
                }
            },
            Command::CopyColor(files, color) => self.copy_files(frame, CopyJob { files, color: Some(color) }),
            Command::Open(path) => self.open(&path),
            Command::Searched(_) => self.show_hits(),
            Command::Badges => {
                // The scan may have read the files before the latest change.
                if let (Some(current), Some(own)) = (&self.current, &self.annotations) {
                    let badges = &mut self.shell.tree.badges;
                    let several = self.session.views.len() > 1;
                    for (set, on) in [
                        (&mut badges.views, several),
                        (&mut badges.highlights, !own.highlights.is_empty()),
                        (&mut badges.notes, !own.notes.is_empty()),
                    ] {
                        if on { set.insert(current.key.clone()) } else { set.remove(&current.key) };
                    }
                }
            }
        }
    }

    fn finished(&mut self, done: Done) {
        match done {
            Done::Pdf(output, result) => {
                self.exporting = false;
                match result {
                    Ok(()) => self.shell.say(format!("Exported PDF: {}", output.display()), 5000),
                    Err(error) => {
                        self.shell.say(format!("PDF export failed: {error}"), 5000);
                        self.shell.message("PDF export failed", format!("Could not create PDF:\n{error}"));
                    }
                }
            }
            Done::Saved { key, field, result } => {
                if self.current.as_ref().is_some_and(|c| c.key == key) || result.is_err() || !field {
                    self.field_saved(result);
                }
            }
            Done::Folder(job, folder) => {
                self.native_dialog = false;
                if let Some(folder) = folder {
                    self.shell.copy_folder = Some(folder.clone());
                    self.run_copy(job, Some(folder));
                }
            }
            Done::Copied { job, pairs, failed, embedded, folder, staging } => {
                self.copied(job, pairs, failed, embedded, folder, staging);
            }
            Done::ImagePath(index, path) => {
                self.native_dialog = false;
                if let Some(path) = path {
                    self.write_image(index, &path);
                }
            }
            Done::ImageSaved(Ok(path)) => self.shell.say(format!("Saved image: {}", path.display()), 4000),
            Done::ImageSaved(Err(error)) => {
                let text = format!("The selected preview image could not be converted to PNG.\n{error}");
                self.shell.message("Save Image Failed", text);
            }
        }
    }

    fn preview_event(&mut self, event: preview::Event) {
        match event {
            preview::Event::Loaded => self.document_ready(),
            preview::Event::Link(href) => self.follow(&href),
            preview::Event::Field(index) => self.edit_field(index),
            preview::Event::Note(id) => self.open_note(&id),
            preview::Event::ViewDot(view) => {
                self.return_home(view as u64);
            }
            preview::Event::Rate { area, score } => {
                let Some(current) = &self.current else { return };
                readiness::answer(&mut self.preview.answers, area, score);
                self.preview.load(&current.key, self.preview.position());
            }
        }
    }

    // ---- window -------------------------------------------------------------------

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.dialog.is_some() || self.shell.has_dialog() || self.native_dialog {
            return;
        }
        let exact = |key: Key, wanted: Modifiers| take_key(ctx, key, wanted);
        let control = Modifiers::COMMAND;
        let shifted = Modifiers::COMMAND | Modifiers::SHIFT;
        if exact(Key::F5, Modifiers::NONE) > 0 {
            self.refresh();
        }
        for (key, columns) in [(Key::Num7, 6), (Key::Num8, 3), (Key::Num9, 2)] {
            if exact(key, control) > 0 && self.preview.open.is_some() {
                self.preview.toggle_pages(columns);
                let text = match self.preview.columns {
                    0 => format!("Preview zoom: {}%", (self.preview.zoom * 100.0).round()),
                    n => format!("Preview layout: {n}-up paginated pages"),
                };
                self.shell.say(text, 1800);
                self.keep_session();
            }
        }
        let mut zoom = None;
        for (key, step) in [(Key::Plus, 1.0), (Key::Equals, 1.0), (Key::Minus, -1.0)] {
            let presses = exact(key, control) + exact(key, shifted);
            if presses > 0 {
                zoom = Some(self.preview.saved_zoom() + step * presses as f32 * self.preview.look.zoom_step);
            }
        }
        if exact(Key::Num0, control) + exact(Key::Num0, shifted) > 0 {
            zoom = Some(1.0);
        }
        if let (Some(zoom), true) = (zoom, self.preview.open.is_some()) {
            self.preview.set_zoom(zoom);
            self.shell.say(format!("Preview zoom: {}%", (self.preview.zoom * 100.0).round()), 1500);
            self.keep_session();
        }
        if self.preview.focused && ctx.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Copy))) {
            self.copy_rendered();
        }
        if self.preview.focused && exact(Key::A, control) > 0 {
            self.preview.select_all();
        }
    }

    fn copy_rendered(&mut self) {
        if let Some(range) = self.preview.selected() {
            let text = self.preview.rendered_text(&range);
            self.shell.ctx.copy_text(text);
            self.shell.say("Copied rendered text", 3000);
        }
    }

    /// Show the document again after another program changed it.
    fn watch(&mut self) {
        let changed = self.watcher.changed();
        if !self.current.as_ref().is_some_and(|c| changed.contains(&c.key) && c.key.exists()) {
            return;
        }
        if self.busy_with_field() {
            self.reload_later = true;
        } else {
            self.reload();
            self.shell.say("Preview refreshed (file changed on disk)", 2500);
        }
    }

    fn preview_menu(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let selected = self.preview.selected();
        let context = self.preview.context.clone();
        let mut close = false;
        let mut item = |ui: &mut Ui, text: &str| {
            let clicked = ui.button(text).clicked();
            close |= clicked;
            clicked
        };
        let point = match (&selected, &self.preview.open) {
            (Some(raw), Some(open)) if open.doc.form_error.is_none() => {
                insertion_selection(&open.doc, raw.start as usize..raw.end as usize)
            }
            _ => None,
        };
        if let Some(point) = point {
            for (text, kind, column) in [
                ("Add text field", InsertKind::Field, false),
                ("Add checkbox", InsertKind::Check, false),
                ("Add text field in new column", InsertKind::Field, true),
                ("Add checkbox in new column", InsertKind::Check, true),
            ] {
                if (!column || point.table.is_some()) && item(ui, text) {
                    self.new_field(kind, column, point.clone());
                }
            }
            ui.separator();
        }
        if selected.is_some() {
            if item(ui, "Highlight") {
                self.add_highlight(HighlightKind::Normal);
            }
            if item(ui, "Highlight Important") {
                self.add_highlight(HighlightKind::Important);
            }
            if item(ui, "Add Note") {
                self.new_note();
            }
        }
        let any = self.annotations.as_ref().is_some_and(|a| !a.highlights.is_empty());
        if (selected.is_some() || any) && item(ui, "Remove Highlight") {
            self.remove_highlight();
        }
        if let Some(note) = context.notes.first() {
            if item(ui, "Edit Note") {
                self.open_note(note);
            }
            if item(ui, "Delete Note") {
                self.delete_note(note);
            }
        }
        if selected.is_some() || any || !context.notes.is_empty() {
            ui.separator();
        }
        if selected.is_some() {
            if item(ui, "Copy Rendered Text") {
                self.copy_rendered();
            }
            if item(ui, "Copy Source Markdown") {
                self.copy_source();
            }
            ui.separator();
            if item(ui, "Copy") {
                self.copy_rendered();
            }
        }
        if item(ui, "Select All") {
            self.preview.select_all();
        }
        if let Some(image) = context.image {
            ui.separator();
            if item(ui, "Copy Image") {
                self.copy_image(image);
            }
            if item(ui, "Save Image...") {
                self.save_image(frame, image);
            }
            if let Some(drawer) = self.preview.drawer(image)
                && item(ui, drawer.switch_text())
            {
                self.preview.switch_drawer(image);
            }
        }
        if close {
            ui.close();
            self.preview.focus();
        }
    }

    /// Offer newer diagram renderers, and use them as soon as they are there.
    fn renderer_news(&mut self, ctx: &egui::Context) {
        let busy = self.dialog.is_some() || self.native_dialog || self.shell.has_dialog();
        for report in self.upgrades.show(ctx, busy) {
            match report {
                Report::Started(text) => self.shell.say(text, 0),
                Report::Done(text) => self.shell.say(text, 8000),
                Report::Failed(text) => self.shell.message("Upgrade Failed", text),
            }
        }
        if self.renderer_changes != renderers::changes() {
            self.renderer_changes = renderers::changes();
            self.preview.update_media();
        }
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if self.native_dialog {
            // The system's dialog is open; keep this window from being used.
            egui::Modal::new(Id::unique("waiting")).show(ctx, |ui| ui.label("Waiting for the file dialog..."));
        }
        let Some(mut dialog) = self.dialog.take() else {
            // Only now, as a dialog keeps the focus until the frame after its last.
            if std::mem::take(&mut self.refocus) {
                self.preview.focus();
            }
            return;
        };
        let answer = match &mut dialog {
            Dialog::TabLabel { text, .. } => modal(ctx, "tab-label", "Edit Tab Label", |ui| {
                ui.label("Enter a custom tab label (blank restores the line number):");
                text_field(ui, Id::unique("tab-label-text"), text, 380.0, 400);
                let answer = buttons(ui, &[("Cancel", Answer::Cancel), ("OK", Answer::Accept)]);
                if enter_pressed(ui) { Answer::Accept } else { answer }
            }),
            Dialog::Note { id, text, size, .. } => {
                dialogs::note(ctx, id.is_some(), text, size)
            }
            Dialog::Field(field) => field_dialog(ctx, field),
        };
        if answer == Answer::Open {
            self.dialog = Some(dialog);
            return;
        }
        self.refocus = true;
        self.shell.ctx.request_repaint();
        match dialog {
            Dialog::TabLabel { view, text } => {
                if answer == Answer::Accept {
                    self.rename_tab(view, &text);
                }
            }
            Dialog::Note { id, range, text, size, opened } => {
                if size != opened {
                    self.shell.config.note_dialog_size = Some(size);
                    self.shell.save_config();
                }
                match (answer, id) {
                    (Answer::Other, Some(id)) => self.delete_note(&id),
                    (Answer::Accept, Some(id)) => {
                        if let Some(note) = self.annotations.as_mut().and_then(|a| a.note(&id))
                            && (note.text != text || note.dialog_size != Some(size))
                        {
                            note.text = text;
                            note.dialog_size = Some(size);
                            self.save_marks(true);
                            self.shell.say("Note updated", 2500);
                        }
                    }
                    (Answer::Accept, None) => {
                        if let (Some(own), Some(open)) = (&mut self.annotations, &self.preview.open) {
                            own.add_note(&open.doc, range, text, size);
                            self.save_marks(true);
                            self.shell.say("Note added", 2500);
                        }
                    }
                    _ => {}
                }
            }
            Dialog::Field(mut field) => {
                if answer == Answer::Accept {
                    let request = match &field.insert {
                        Some((kind, new_column, selection)) => SaveRequest::Insert(InsertRequest {
                            revision: field.revision.clone(),
                            kind: *kind,
                            label: Some(field.text.clone()),
                            new_column: *new_column,
                            selection: selection.clone(),
                        }),
                        None => SaveRequest::Field(FieldRequest {
                            revision: field.revision.clone(),
                            id: field.id.clone(),
                            value: FieldValue::Text(field.text.clone()),
                        }),
                    };
                    let insert = field.insert.is_some();
                    field.saving = true;
                    field.failed = false;
                    field.message = "Saving...".into();
                    self.dialog = Some(Dialog::Field(field));
                    self.save_field(request, !insert);
                } else if std::mem::take(&mut self.reload_later) {
                    self.reload();
                }
            }
        }
    }

    fn path_text(&self) -> (String, String) {
        let Some(current) = &self.current else {
            return ("Select a markdown file".into(), "Select a markdown file".into());
        };
        let shown = current.path.strip_prefix(self.shell.root()).unwrap_or(&current.path);
        (shown.display().to_string(), current.key.display().to_string())
    }

    fn document_pane(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        if self.current.is_some() && self.session.has_tabs() {
            let (total, active) = (self.total_lines(), self.session.active);
            if self.preview.open.is_some() && self.preview.pending.is_none() {
                let line = self.preview.top_line();
                self.session.current_mut().state.top_line = line;
            }
            let tabs: Vec<Tab> = self
                .session
                .views
                .iter()
                .map(|v| Tab { id: v.id, color_slot: v.color_slot, label: v.label.clone(), at: v.state.top_line, total })
                .collect();
            let margin = egui::Margin::symmetric(6, 3);
            let panel = egui::Frame::new().fill(ui.visuals().panel_fill).inner_margin(margin);
            let events = Panel::top("views").frame(panel).show(ui, |ui| self.bar.ui(ui, &tabs, active, &mut self.shell.icons));
            for event in events.inner {
                self.tab_event(event);
            }
        }
        let (response, events) = self.preview.ui(ui);
        for event in events {
            self.preview_event(event);
        }
        if self.preview.open.is_some() {
            response.context_menu(|ui| self.preview_menu(ui, frame));
        }
    }
}

fn desktop_theme(ctx: &egui::Context) -> Theme {
    if ctx.theme() == egui::Theme::Dark { Theme::Dark } else { Theme::Light }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let mut commands = Vec::new();
        self.shell.tick(&mut commands);
        for done in self.inbox.take() {
            self.finished(done);
        }
        self.watch();
        self.shortcuts(&ctx);
        self.preview.set_theme(self.pages.unwrap_or_else(|| desktop_theme(&ctx)));

        let (path, hint) = self.path_text();
        let state = ToolbarState {
            path: &path,
            path_hint: &hint,
            can_go_back: self.previous.is_some(),
            can_add_view: self.current.is_some() && self.session.views.len() < MAX_VIEWS,
            can_edit: true,
            exporting: self.exporting,
            dark: Some(self.preview.theme.is_dark()),
        };
        // The document pane needs all of `self`, so lend the shell out meanwhile.
        frame_layout(ui, self, &state, &mut commands, |app| &mut app.shell, |app, ui| app.document_pane(ui, frame));
        for command in commands {
            self.run(frame, command);
        }
        self.dialogs(&ctx);
        self.shell.dialogs();
        self.renderer_news(&ctx);

        self.shell.update_title();
        if ctx.input(|i| i.viewport().close_requested()) && self.busy_with_field() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.shell.say("Save or cancel the open form field before closing.", 4000);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.keep_session();
        self.shell.shut_down();
        self.staging.clear();
    }
}

impl Mode for App {
    fn shell(&mut self) -> &mut Shell {
        &mut self.shell
    }

    fn document(&self) -> Option<&Path> {
        self.current.as_ref().map(|c| c.path.as_path())
    }

    fn open(&mut self, path: &Path) {
        self.open(path);
    }

    fn go_to(&mut self, path: &Path) {
        self.go_to(path);
    }

    fn work_hidden(&mut self, frame: &eframe::Frame) -> Option<String> {
        let mut commands = Vec::new();
        self.shell.tick(&mut commands);
        for command in commands {
            self.run(frame, command);
        }
        let before = self.shell.status().to_owned();
        for done in self.inbox.take() {
            self.finished(done);
        }
        // Only the message about a failure can be open now.
        self.shell.dialogs();
        Some(self.shell.status()).filter(|status| *status != before).map(str::to_owned)
    }
}

fn position(place: Place) -> Position {
    Position { scroll_y: place.scroll_y as f32, top_line: place.top_line }
}

fn has_scheme(link: &str) -> bool {
    let Some((scheme, _)) = link.split_once(':') else { return link.starts_with("//") };
    scheme.len() > 1
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
}

/// Copy one file; with an embedder, its images are put into the copy.
fn copy_document(from: &Path, to: &Path, embedder: Option<(&Embedder, usize)>) -> std::io::Result<usize> {
    if tree::resolve(from) == tree::resolve(to) {
        return Ok(0);
    }
    if let Some((embedder, threads)) = embedder
        && let Ok(text) = std::fs::read_to_string(from)
    {
        let (text, count) = embedder.embed(&text, from.parent().unwrap_or(Path::new("/")), threads);
        if count > 0 {
            std::fs::write(to, text)?;
            copying::keep_times(from, to);
            return Ok(count);
        }
    }
    copying::copy_file(from, to)?;
    Ok(0)
}

/// Suggested file name for a picture.
fn image_name(link: &str) -> String {
    let link = if link.to_ascii_lowercase().starts_with("data:") { "" } else { link };
    let path = link.split(['?', '#']).next().unwrap_or_default();
    let path = percent_encoding::percent_decode_str(path).decode_utf8_lossy().into_owned();
    let stem = Path::new(&path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let allowed = |c: char| c.is_ascii_alphanumeric() || "._ -".contains(c);
    let mut clean = String::new();
    for c in stem.trim().chars() {
        if allowed(c) {
            clean.push(c);
        } else if !clean.ends_with('_') {
            clean.push('_');
        }
    }
    let clean = clean.trim_matches([' ', '.']);
    format!("{}.png", if clean.is_empty() { "image" } else { clean })
}

/// Open a file in Visual Studio Code.
///
/// # Errors
/// The program is not installed.
pub fn open_editor(path: &Path) -> Result<(), String> {
    let program = if cfg!(target_os = "linux") { "/usr/bin/code" } else { "code" };
    let start = |program: &str| start_program(Path::new(program), path);
    let started = start(program).or_else(|error| if cfg!(windows) { start("code.cmd") } else { Err(error) });
    started.map_err(|_| format!("Could not find '{program}'. Install Visual Studio Code or update the Edit command path."))
}

fn field_dialog(ctx: &egui::Context, field: &mut FieldDialog) -> Answer {
    modal(ctx, "field", &field.title, |ui| {
        let several = field.kind == FieldKind::Text;
        let limit = if field.insert.is_some() { 200 } else { forms::MAX_VALUE_CHARS };
        let id = Id::unique("field-text");
        let mut accept = false;
        ui.add_enabled_ui(!field.saving, |ui| {
            if several {
                let editor = TextEdit::multiline(&mut field.text).id(id).desired_rows(8).desired_width(460.0);
                egui::ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                    let response = ui.add(editor.char_limit(limit));
                    if dialogs::first_shown(ui, id) {
                        response.request_focus();
                    }
                });
                accept = ui.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Enter));
            } else {
                text_field(ui, id, &mut field.text, 460.0, limit);
                accept = enter_pressed(ui);
            }
        });
        ui.add_space(6.0);
        let ink = if field.failed { ui.visuals().error_fg_color } else { ui.visuals().weak_text_color() };
        ui.set_max_width(460.0);
        ui.colored_label(ink, &field.message);
        if field.saving {
            return Answer::Open;
        }
        let save = if field.insert.is_some() { "Add" } else { "Save" };
        let answer = buttons(ui, &[("Cancel", Answer::Cancel), (save, Answer::Accept)]);
        if accept { Answer::Accept } else { answer }
    })
}

#[cfg(test)]
#[path = "app_tests.rs"]
mod window_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_and_image_names() {
        for link in ["https://x.y", "mailto:a@b", "tel:1", "//host/x"] {
            assert!(has_scheme(link), "{link}");
        }
        for link in ["a.md", "../b c.md#x:y", "./a:b", "C:\\x"] {
            assert!(!has_scheme(link) || link.contains('#'), "{link}");
        }
        assert_eq!(image_name("https://x.y/pics/My%20cat%C3%A9.jpeg?a=1"), "My cat_.png");
        assert_eq!(image_name("data:image/png;base64,AAAA"), "image.png");
        assert_eq!(image_name(""), "image.png");
    }

    #[test]
    fn copies_embed_images_or_stay_identical() {
        let folder = tempfile::tempdir().unwrap();
        let file = |name: &str| folder.path().join(name);
        std::fs::write(file("p.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        std::fs::write(file("a.md"), "![x](p.png)").unwrap();
        std::fs::write(file("b.md"), b"plain \xff").unwrap();
        let embedder = Embedder::default();
        assert_eq!(copy_document(&file("a.md"), &file("a2.md"), Some((&embedder, 2))).unwrap(), 1);
        assert!(std::fs::read_to_string(file("a2.md")).unwrap().starts_with("![x](data:image/png;base64,"));
        assert_eq!(copy_document(&file("b.md"), &file("b2.md"), Some((&embedder, 2))).unwrap(), 0);
        assert_eq!(std::fs::read(file("b2.md")).unwrap(), b"plain \xff");
        assert_eq!(copy_document(&file("a.md"), &file("a.md"), None).unwrap(), 0);
        assert_eq!(std::fs::read_to_string(file("a.md")).unwrap(), "![x](p.png)");
    }
}
