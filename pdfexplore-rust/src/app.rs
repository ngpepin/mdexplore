//! The pdfexplore window: documents, views, highlights, notes and copying.
//! PDF files are only read.
use crate::{
    marks::{self, Note, add_highlight, change_highlights, change_notes, load_highlights, load_notes, new_id},
    state::{self, Pages, ViewState},
    textcache::{Idle, IdleTimes, Limits, TextCache, default_folder},
    viewer::{self, Selected, Selection, Viewer},
};
use eframe::egui::{self, Id, Key, Modifiers, Panel, TextEdit, Ui};
use mdexplore_rust::{
    copying,
    jobs::{Inbox, Pool, Watcher, stamp, start_program},
    session::{Closed, Session},
    settings, store,
    ui::{
        dialogs::{self, Answer, buttons, enter_pressed, modal, text_field},
        icons::Icon,
        shell::{Command, Info, Mode, Shell, ToolbarState, frame_layout},
        style,
        tabs::{self, MAX_LABEL, MAX_VIEWS, Tab},
        take_key, tree,
    },
};
use serde_json::Value;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

/// Names the configuration and the files with saved marks and views.
pub const APP: &str = "pdfexplore";
const EXTENSION: &str = "pdf";
const NOTE_SIZE: (u32, u32) = (420, 260);
/// How often the files to prepare are looked up while the tree is in use.
const LOOK: Duration = Duration::from_millis(400);

/// The document being shown.
struct Current {
    /// As selected in the tree.
    path: PathBuf,
    /// Without symbolic links; views, highlights and notes belong to it.
    key: PathBuf,
    folder: PathBuf,
    name: String,
}

enum Dialog {
    Password { text: String, wrong: bool },
    /// `id` is that of an existing note.
    Note { id: Option<String>, place: Selected, text: String, size: (u32, u32), opened: (u32, u32) },
    TabLabel { view: u64, text: String },
}

struct CopyJob {
    files: Vec<PathBuf>,
    /// Colour name for the message; `None` for the current document.
    color: Option<String>,
}

enum Done {
    Folder(CopyJob, Option<PathBuf>),
    Copied { job: CopyJob, pairs: Vec<(PathBuf, PathBuf)>, failed: usize, folder: PathBuf },
}

pub struct App {
    pub shell: Shell,
    pub viewer: Viewer,
    bar: tabs::Bar,
    current: Option<Current>,
    session: Session<ViewState>,
    /// Sessions of documents shown earlier, as saved.
    sessions: HashMap<PathBuf, Option<Value>>,
    /// For the current document only, and never saved.
    password: Option<String>,
    /// The document and the words marked in it.
    searched: Option<(PathBuf, String)>,
    dialog: Option<Dialog>,
    /// A dialog was closed; the document gets the focus back.
    refocus: bool,
    native_dialog: bool,
    inbox: Inbox<Done>,
    pool: Pool,
    watcher: Watcher,
    cache: Arc<TextCache>,
    cache_state: u64,
    idle: Idle,
    /// Files whose text was prepared; only wakes the window.
    prepared: Inbox<PathBuf>,
    prober: Pool,
    listed: Vec<PathBuf>,
    looked: Option<Instant>,
    look_again: bool,
}

pub fn info() -> Info {
    Info {
        name: APP,
        kind: tree::Kind { app: APP, extension: EXTENSION, icon: Icon::Pdf, symlink_icon: false },
        noun: "PDF",
        title: "PDF",
        search_delay: settings::millis("app.match_timer_interval_ms", 320),
        tree_delay: settings::millis("app.tree_search_refresh_debounce_ms", 900),
        search_threads: settings::threads("PDFEXPLORE_SEARCH_THREADS", "app.search_threads", settings::cores().min(8)),
        search_chunk: 1,
        colors_setting: "app.highlight_colors",
        views_badge: state::has_badge,
        copy_path: true,
        can_go_back: false,
        can_export: false,
        can_embed: false,
    }
}

fn layout_name(pages: Pages) -> &'static str {
    match pages {
        Pages::Six => "6-up rows",
        Pages::Three => "3-up rows",
        _ => "2-up facing pages",
    }
}

impl App {
    pub fn new(ctx: &egui::Context, root: &Path) -> Self {
        Self::with_cache(ctx, root, TextCache::new(default_folder(), Limits::load()), IdleTimes::load())
    }

    fn with_cache(ctx: &egui::Context, root: &Path, cache: TextCache, times: IdleTimes) -> Self {
        style::install(ctx);
        ctx.options_mut(|o| o.zoom_with_keyboard = false);
        let cache = Arc::new(cache);
        let own = cache.clone();
        let reader = Arc::new(move |path: &Path, cancelled: &dyn Fn() -> bool| own.text(path, cancelled));
        let prepared = Inbox::new(ctx);
        let watch = settings::millis("app.file_change_watch_interval_ms", 1200).max(Duration::from_millis(200));
        Self {
            shell: Shell::new(ctx, info(), root, reader),
            viewer: Viewer::new(ctx),
            bar: tabs::Bar::new("Page"),
            current: None,
            session: Session::default(),
            sessions: HashMap::new(),
            password: None,
            searched: None,
            dialog: None,
            refocus: false,
            native_dialog: false,
            inbox: Inbox::new(ctx),
            pool: Pool::new("work", 2),
            watcher: Watcher::new(ctx, watch),
            idle: Idle::start(cache.clone(), times, prepared.reply()),
            cache,
            cache_state: 0,
            prepared,
            prober: Pool::new("probe", 1),
            listed: Vec::new(),
            looked: None,
            look_again: true,
        }
    }

    // ---- documents ----------------------------------------------------------

    /// Show a document selected in the tree.
    pub fn open(&mut self, path: &Path) {
        if self.current.as_ref().is_some_and(|c| c.path == path) && self.viewer.error.is_none() {
            return;
        }
        let key = tree::resolve(path);
        if !key.is_file() {
            self.shell.say(format!("PDF file is unavailable: {}", path.display()), 3500);
            return;
        }
        self.keep_session();
        let (Some(folder), Some(name)) = (key.parent().map(Path::to_path_buf), key.file_name()) else { return };
        let name = name.to_string_lossy().into_owned();
        let saved = match self.sessions.get(&key) {
            Some(session) => session.clone(),
            None => store::load_files_payload(&folder.join(store::sidecar(APP, "views"))).remove(&name),
        };
        self.session = saved.as_ref().and_then(state::read).unwrap_or_default();
        self.sessions.insert(key.clone(), saved);
        self.password = None;
        self.dialog = None;
        self.current = Some(Current { path: path.to_path_buf(), key, folder, name });
        self.load();
        self.read_marks();
        self.show_hits(true);
        self.look_again = true;
    }

    /// Read the current file, for the first time or again.
    fn load(&mut self) {
        let Some(current) = &self.current else { return };
        self.watcher.watch(vec![(current.key.clone(), stamp(&current.key))]);
        self.viewer.load(&current.key, self.password.clone(), self.session.current().state);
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
        if !root.is_dir() {
            self.shell.say("Recent directory is unavailable", 3500);
            return;
        }
        self.keep_session();
        self.close_document();
        self.shell.set_root(root);
        self.look_again = true;
    }

    fn close_document(&mut self) {
        self.current = None;
        self.viewer.close();
        self.viewer.search(None, false);
        self.searched = None;
        self.session = Session::default();
        self.password = None;
        self.dialog = None;
        self.watcher.watch(Vec::new());
    }

    fn refresh(&mut self) {
        self.shell.refresh();
        self.look_again = true;
        let key = self.current.as_ref().map(|c| c.key.clone());
        self.sessions.retain(|path, _| Some(path) == key.as_ref());
        if key.is_some_and(|key| !key.is_file()) {
            self.close_document();
            self.shell.say("Directory view refreshed; preview file no longer exists", 4500);
            return;
        }
        if self.viewer.error.is_some() {
            self.load();
        }
        self.read_marks();
        self.shell.say("Directory view refreshed", 2500);
    }

    /// Show the document again after another program changed it.
    fn watch(&mut self) {
        let changed = self.watcher.changed();
        let Some(current) = self.current.as_ref().filter(|c| changed.contains(&c.key) && c.key.exists()) else { return };
        let text = format!("Auto-refreshed preview: {} (file changed on disk)", current.name);
        self.capture();
        self.load();
        self.shell.say(text, 3500);
    }

    /// Mark the search terms in the document, if it is among the results.
    fn show_hits(&mut self, first: bool) {
        let wanted = match (&self.shell.query, &self.current) {
            (Some(query), Some(current)) if self.shell.tree.matches.files.contains_key(&current.key) => {
                Some((query, current.key.clone(), self.shell.search.clone()))
            }
            _ => None,
        };
        let name = wanted.as_ref().map(|w| (w.1.clone(), w.2.clone()));
        if name != self.searched {
            self.viewer.search(wanted.map(|w| Arc::new(w.0.clone())), first);
            self.searched = name;
        }
    }

    // ---- views ----------------------------------------------------------------

    fn capture(&mut self) {
        if self.current.is_some() && self.viewer.error.is_none() {
            self.session.current_mut().state = self.viewer.state();
        }
    }

    /// Remember the views of the current document, on disk too if they changed.
    fn keep_session(&mut self) {
        let Some(current) = &self.current else { return };
        if self.viewer.error.is_some() {
            return;
        }
        self.session.current_mut().state = self.viewer.state();
        let new = Some(state::write(&self.session)).filter(|_| state::worth_keeping(&self.session));
        if self.sessions.get(&current.key).cloned().flatten() != new {
            let file = current.folder.join(store::sidecar(APP, "views"));
            if let Err(error) = store::update_files_sidecar(&file, [(current.name.clone(), new.clone())], false) {
                self.shell.say(format!("Could not save the views of {}: {error}", current.name), 5000);
            }
        }
        let badges = &mut self.shell.tree.badges.views;
        if self.session.has_tabs() { badges.insert(current.key.clone()) } else { badges.remove(&current.key) };
        self.sessions.insert(current.key.clone(), new);
    }

    fn show_view(&mut self) {
        self.viewer.restore(self.session.current().state);
    }

    fn select_view(&mut self, id: u64) {
        if id != self.session.active {
            self.capture();
            self.session.active = id;
            self.show_view();
        }
    }

    fn add_view(&mut self) {
        if self.current.is_none() {
            return self.shell.say("Open a PDF before adding a view", 2500);
        }
        self.capture();
        let here = self.session.current().state;
        if self.session.add(here).is_none() {
            return self.shell.say(format!("Maximum of {MAX_VIEWS} views reached"), 3000);
        }
        let count = self.session.views.len();
        self.shell.say(format!("Added view {count} of {MAX_VIEWS}"), 2500);
        self.keep_session();
    }

    fn return_home(&mut self, id: u64) {
        self.select_view(id);
        self.capture();
        let view = self.session.current_mut();
        let Some(anchor) = view.anchor else { return };
        let same = view.state.page == anchor.top;
        view.state.page = anchor.top;
        view.state.scroll = [view.state.scroll[0], anchor.scroll_y];
        // Pixels count at the current size, unless they belong to another page.
        view.state.ratio[1] = 0.0;
        view.state.offset = view.state.offset.filter(|_| same && anchor.scroll_y == 0.0 && anchor.top > 1);
        self.show_view();
        self.shell.say(format!("Returned tab to labeled beginning at page {}", anchor.top), 2800);
    }

    fn tab_event(&mut self, event: tabs::Event) {
        match event {
            tabs::Event::Select(id) => self.select_view(id),
            tabs::Event::Close(id) => {
                self.capture();
                let was = self.session.active;
                match self.session.close(id) {
                    Closed::Refused => self.shell.say("At least one view must remain open", 2500),
                    Closed::LabelCleared => self.shell.say("Cleared custom tab label and kept default view", 2600),
                    Closed::Removed if self.session.active != was => self.show_view(),
                    Closed::Removed => {}
                }
            }
            tabs::Event::Home(id) => self.return_home(id),
            tabs::Event::Reset(id) => {
                self.select_view(id);
                self.capture();
                let view = self.session.current_mut();
                view.anchor = Some(view.state.anchor());
                self.shell.say("Reset tab beginning to current page", 2200);
            }
            tabs::Event::EditLabel(view) => {
                self.capture();
                let text = self.session.view(view).label.clone().unwrap_or_default();
                self.dialog = Some(Dialog::TabLabel { view, text });
                return;
            }
            tabs::Event::Move(id, to) => self.session.move_to(id, to),
        }
        self.keep_session();
    }

    fn rename_tab(&mut self, view: u64, text: &str) {
        let here = self.session.view(view).state.anchor();
        match self.session.set_label(view, text, here) {
            (None, _) => self.shell.say("Restored dynamic page-number tab label", 2300),
            (Some(_), true) => {
                self.shell.say(format!("Tab label updated and truncated to {MAX_LABEL} characters"), 2800);
            }
            (Some(label), false) => self.shell.say(format!("Tab label updated to '{label}'"), 2200),
        }
        self.keep_session();
    }

    // ---- highlights and notes ---------------------------------------------

    /// Read highlights and notes from disk.
    fn read_marks(&mut self) {
        let Some(current) = &self.current else { return };
        let highlights = load_highlights(&current.folder, &current.name);
        let notes = load_notes(&current.folder, &current.name);
        self.viewer.set_marks(highlights, notes);
        self.mark_badges();
    }

    fn mark_badges(&mut self) {
        let Some(current) = &self.current else { return };
        let badges = &mut self.shell.tree.badges;
        for (set, on) in [
            (&mut badges.views, self.session.has_tabs()),
            (&mut badges.highlights, !self.viewer.highlights.is_empty()),
            (&mut badges.notes, !self.viewer.notes.is_empty()),
        ] {
            if on { set.insert(current.key.clone()) } else { set.remove(&current.key) };
        }
    }

    /// Change highlights on disk and show the result; `false` if not saved.
    fn edit_highlights(&mut self, change: impl FnOnce(&mut Vec<marks::Highlight>)) -> bool {
        let Some(current) = &self.current else { return false };
        match change_highlights(&current.folder, &current.name, change) {
            Ok(highlights) => {
                let notes = std::mem::take(&mut self.viewer.notes);
                self.viewer.set_marks(highlights, notes);
                self.mark_badges();
                true
            }
            Err(_) => {
                self.read_marks();
                false
            }
        }
    }

    fn edit_notes(&mut self, change: impl FnOnce(&mut Vec<Note>)) -> bool {
        let Some(current) = &self.current else { return false };
        match change_notes(&current.folder, &current.name, change) {
            Ok(notes) => {
                let highlights = std::mem::take(&mut self.viewer.highlights);
                self.viewer.set_marks(highlights, notes);
                self.mark_badges();
                true
            }
            Err(_) => {
                self.read_marks();
                false
            }
        }
    }

    fn highlight(&mut self, important: bool) {
        let place = match self.viewer.selected() {
            Selection::One(place) => place,
            Selection::Several => return self.shell.say("Highlights must stay within one PDF page", 3000),
            Selection::None => return self.shell.say("Select text to highlight", 3000),
        };
        let text = if important { "Important highlight added" } else { "Highlight added" };
        if self.edit_highlights(|all| add_highlight(all, place.page, place.range, important, place.text)) {
            self.viewer.clear_selection();
            self.shell.say(text, 2500);
        } else {
            self.shell.say("Highlight could not be saved", 4000);
        }
    }

    fn remove_highlight(&mut self) {
        let clicked = self.viewer.context.highlight.clone();
        let selected = match self.viewer.selected() {
            Selection::One(place) => Some(place),
            _ => None,
        };
        let gone = |h: &marks::Highlight| match (&clicked, &selected) {
            (Some(id), _) => h.id == *id,
            (None, Some(s)) => h.page == s.page && h.range.start < s.range.end && s.range.start < h.range.end,
            (None, None) => false,
        };
        if !self.viewer.highlights.iter().any(gone) {
            return self.shell.say("No highlighted block selected", 2500);
        }
        if self.edit_highlights(|all| all.retain(|h| !gone(h))) {
            self.viewer.clear_selection();
            self.shell.say("Highlight removed", 2500);
        } else {
            self.shell.say("Highlight removal could not be saved", 4000);
        }
    }

    fn new_note(&mut self) {
        let place = match self.viewer.selected() {
            Selection::One(place) => place,
            Selection::Several => return self.shell.say("Notes must stay within one PDF page", 3000),
            Selection::None => return self.shell.say("Select text to add a note", 3000),
        };
        let size = self.shell.config.note_dialog_size.unwrap_or(NOTE_SIZE);
        self.dialog = Some(Dialog::Note { id: None, place, text: String::new(), size, opened: size });
    }

    fn open_note(&mut self, id: &str) {
        let Some(note) = self.viewer.notes.iter().find(|n| n.id == id) else { return };
        let size = note.size.or(self.shell.config.note_dialog_size).unwrap_or(NOTE_SIZE);
        let place = Selected { page: note.page, range: note.range.clone(), text: note.anchor.clone() };
        self.dialog = Some(Dialog::Note { id: Some(id.to_owned()), place, text: note.text.clone(), size, opened: size });
    }

    fn save_note(&mut self, id: Option<String>, place: Selected, text: String, size: (u32, u32)) {
        let Some(id) = id else {
            let note = Note { id: new_id("pdfnote"), page: place.page, range: place.range, text, anchor: place.text, size: Some(size) };
            let saved = self.edit_notes(|all| all.push(note));
            self.viewer.clear_selection();
            return self.shell.say(if saved { "Note added" } else { "Note could not be saved" }, 3000);
        };
        let saved = self.edit_notes(|all| {
            if let Some(note) = all.iter_mut().find(|n| n.id == id) {
                (note.text, note.size) = (text, Some(size));
            }
        });
        if !saved {
            self.shell.say("Note could not be saved", 3000);
        }
    }

    fn delete_note(&mut self, id: &str) {
        let saved = self.edit_notes(|all| all.retain(|n| n.id != id));
        self.shell.say(if saved { "Note deleted" } else { "Note deletion could not be saved" }, 3000);
    }

    fn copy_text(&mut self) {
        if !self.viewer.copy() {
            self.shell.say("No selected text to copy", 2500);
        }
    }

    // ---- copying and editing ---------------------------------------------------

    fn copy_files(&mut self, frame: &eframe::Frame, job: CopyJob) {
        if self.shell.to_folder {
            let start = self.shell.copy_folder.clone().unwrap_or_else(|| self.shell.scope.clone());
            self.native_dialog = true;
            let (reply, done) = (self.inbox.reply(), Inbox::<Option<PathBuf>>::new(&self.shell.ctx));
            dialogs::pick_folder(frame, "Select Target Directory", Some(&start), done.reply());
            return dialogs::forward(done, reply, move |folder| Done::Folder(job, folder));
        }
        let files = copying::unique_files(job.files);
        if let Err(error) = self.shell.clipboard.set_files(&files) {
            return self.shell.message("Could not copy", error);
        }
        let text = match (&job.color, files.first()) {
            (Some(color), _) => {
                format!("Copied {} {color} highlighted file(s) from {}", files.len(), self.shell.scope.display())
            }
            (None, Some(file)) => {
                format!("Copied previewed file to clipboard: {}", file.file_name().unwrap_or_default().to_string_lossy())
            }
            (None, None) => "Previewed file is unavailable".into(),
        };
        self.shell.say(text, 4000);
    }

    fn copy_to(&mut self, job: CopyJob, folder: PathBuf) {
        let reply = self.inbox.reply();
        self.shell.say(format!("Copying {} file(s)...", job.files.len()), 0);
        self.pool.run(move || {
            let (mut pairs, mut failed) = (Vec::new(), 0);
            for file in &job.files {
                let to = folder.join(file.file_name().unwrap_or_default());
                let same = tree::resolve(file) == tree::resolve(&to);
                if same || copying::copy_file(file, &to).is_ok() {
                    pairs.push((file.clone(), to));
                } else {
                    failed += 1;
                }
            }
            reply.send(Done::Copied { job, pairs, failed, folder });
        });
    }

    /// Give copied files the colour, views and highlights of the originals.
    fn merge_metadata(&mut self, pairs: &[(PathBuf, PathBuf)], folder: &Path) -> (usize, usize, usize) {
        self.keep_session();
        let mut counts = (0, 0, 0);
        let views = store::sidecar(APP, "views");
        for (from, to) in pairs.iter().filter(|(from, to)| tree::resolve(from) != tree::resolve(to)) {
            let (Some(source), Some(name)) = (from.parent(), from.file_name()) else { continue };
            let name = name.to_string_lossy().into_owned();
            let color = self.shell.tree.color(from);
            counts.0 += usize::from(color.is_some());
            let _ = self.shell.tree.set_color(to, color.as_deref());
            let session = match self.sessions.get(from) {
                Some(session) => session.clone(),
                None => store::load_files_payload(&source.join(&views)).remove(&name),
            };
            let session = session.filter(|s| state::read(s).is_some_and(|s| state::worth_keeping(&s)));
            counts.1 += usize::from(session.is_some());
            if session.is_some() || store::load_files_payload(&folder.join(&views)).contains_key(&name) {
                let _ = store::update_files_sidecar(&folder.join(&views), [(name.clone(), session.clone())], false);
                self.sessions.remove(&tree::resolve(to));
            }
            let highlights = load_highlights(source, &name);
            counts.2 += usize::from(!highlights.is_empty());
            if !highlights.is_empty() || !load_highlights(folder, &name).is_empty() {
                let _ = change_highlights(folder, &name, |all| *all = highlights);
            }
        }
        if folder.starts_with(self.shell.root()) {
            self.shell.read_badges();
        }
        counts
    }

    fn finished(&mut self, done: Done) {
        match done {
            Done::Folder(job, folder) => {
                self.native_dialog = false;
                match folder {
                    Some(folder) if folder.is_dir() => {
                        self.shell.copy_folder = Some(folder.clone());
                        self.copy_to(job, folder);
                    }
                    Some(_) => self.shell.say("Selected directory is unavailable", 3500),
                    None => {}
                }
            }
            Done::Copied { job, pairs, failed, folder } => {
                let (colors, views, highlights) = self.merge_metadata(&pairs, &folder);
                let kind = job.color.as_ref().map(|c| format!("{c} highlighted ")).unwrap_or_default();
                let text = format!(
                    "Copied {} {kind}file(s) to {} (metadata: colors {colors}, views {views}, highlights {highlights}; failures {failed})",
                    pairs.len(),
                    folder.display()
                );
                self.shell.say(text, if job.color.is_some() { 5500 } else { 5000 });
            }
        }
    }

    /// Open the file in Okular, or in the program the settings file names.
    fn edit(&mut self) {
        let Some(current) = &self.current else {
            return self.shell.say("Open a PDF before using Edit", 2500);
        };
        if !current.key.is_file() {
            return self.shell.say("Previewed PDF is unavailable", 3000);
        }
        let own = Some(settings::text("app.okular_edit_launcher", "")).filter(|p| !p.is_empty()).map(PathBuf::from);
        let program = own.clone().filter(|p| p.exists()).unwrap_or_else(|| "okular".into());
        let text = match start_program(&program, &current.key) {
            Ok(()) => return self.shell.say(format!("Opened in Okular: {}", current.name), 2500),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                format!("Edit launcher not found: {}", own.unwrap_or(program).display())
            }
            Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
                format!("Edit launcher is not executable: {}", program.display())
            }
            Err(error) => format!("Failed to open in Okular: {error}"),
        };
        self.shell.say(text, 5000);
    }

    // ---- text in the background -------------------------------------------------

    /// Tell the idle worker what the user does. Returns whether a key or button
    /// was pressed.
    fn note_input(&mut self, ctx: &egui::Context) -> bool {
        let (input, pressed) = ctx.input(|i| {
            let pressed = |e: &egui::Event| matches!(e, egui::Event::PointerButton { .. } | egui::Event::Key { .. });
            (!i.events.is_empty() || i.pointer.is_moving(), i.events.iter().any(pressed))
        });
        if input {
            self.idle.touch();
        }
        self.idle.searching(self.shell.finder.is_running());
        self.prepared.take();
        pressed
    }

    /// Look up which files are visible, for the idle worker.
    fn prepare(&mut self, ctx: &egui::Context) {
        // Folders may have been opened or closed.
        self.look_again |= self.note_input(ctx);
        if self.look_again && !self.shell.finder.is_running() {
            let since = self.looked.map_or(LOOK, |t| t.elapsed());
            if since < LOOK {
                ctx.request_repaint_after(LOOK - since);
            } else {
                self.look_again = false;
                self.looked = Some(Instant::now());
                let visible = self.shell.tree.visible_files().into_iter().map(|(_, key)| key);
                let files: Vec<PathBuf> = self.current.iter().map(|c| c.key.clone()).chain(visible).collect();
                if files != self.listed {
                    self.listed.clone_from(&files);
                    self.idle.want(files.clone());
                    let (cache, ctx) = (self.cache.clone(), ctx.clone());
                    self.prober.clear();
                    self.prober.run(move || {
                        cache.probe(&files);
                        ctx.request_repaint();
                    });
                }
            }
        }
        let state = self.cache.changes();
        if state != self.cache_state {
            self.cache_state = state;
            self.shell.tree.badges.cached = self.cache.known();
        }
    }

    // ---- window -------------------------------------------------------------------

    fn viewer_event(&mut self, event: viewer::Event) {
        match event {
            viewer::Event::Loaded | viewer::Event::Failed(_) => {}
            viewer::Event::Password(wrong) => self.dialog = Some(Dialog::Password { text: String::new(), wrong }),
            viewer::Event::Web(link) => {
                let known = ["http:", "https:", "mailto:"].iter().any(|s| link.to_ascii_lowercase().starts_with(s));
                if known {
                    self.shell.ctx.open_url(egui::OpenUrl::new_tab(&link));
                    self.shell.say(format!("Opening in the browser: {link}"), 2500);
                } else {
                    self.shell.say(format!("This kind of link cannot be opened: {link}"), 3500);
                }
            }
            viewer::Event::Note(id) => self.open_note(&id),
            viewer::Event::Copied(text) if text.trim().is_empty() => self.shell.say("No selected text to copy", 2500),
            viewer::Event::Copied(text) => {
                self.shell.ctx.copy_text(text.trim().to_owned());
                self.shell.say("Copied selected text", 2500);
            }
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.dialog.is_some() || self.shell.has_dialog() || self.native_dialog {
            return;
        }
        let (control, shifted) = (Modifiers::COMMAND, Modifiers::COMMAND | Modifiers::SHIFT);
        if take_key(ctx, Key::F5, Modifiers::NONE) > 0 {
            self.refresh();
        }
        let ready = self.viewer.is_open();
        // These are the plain number keys, not the characters above them.
        for (key, pages) in [(Key::Num7, Pages::Six), (Key::Num8, Pages::Three), (Key::Num9, Pages::Two)] {
            if take_key(ctx, key, control) % 2 == 0 {
                continue;
            }
            if !ready {
                self.shell.say("Open a PDF before changing layout", 2000);
                continue;
            }
            self.viewer.toggle(pages);
            let percent = self.viewer.percent();
            let text = match self.viewer.layout() {
                Pages::Single => format!("Preview layout: single page ({percent}%)"),
                pages => format!("Preview layout: {} (1-up zoom {percent}%)", layout_name(pages)),
            };
            self.shell.say(text, 2200);
        }
        let count = |key| (take_key(ctx, key, control) + take_key(ctx, key, shifted)) as i32;
        let steps = count(Key::Plus) + count(Key::Equals) - count(Key::Minus);
        let (fit, full) = (take_key(ctx, Key::Num0, control) > 0, take_key(ctx, Key::Num0, shifted) > 0);
        if !ready {
            if steps != 0 || fit || full {
                self.shell.say("Open a PDF before changing zoom", 2000);
            }
            return;
        }
        if steps != 0 {
            self.viewer.zoom_by(steps);
            self.shell.say(format!("Preview zoom: {}%", self.viewer.percent()), 1500);
        }
        if fit {
            self.viewer.fit_width();
            self.shell.say("Preview zoom: page width", 1500);
        }
        if full {
            self.viewer.full_size();
            self.shell.say("Preview zoom: 100%", 1800);
        }
    }

    fn preview_menu(&mut self, ui: &mut Ui) {
        let context = self.viewer.context.clone();
        let (selected, near) = (self.viewer.has_selection(), self.has_large_pages());
        let mut close = false;
        let mut item = |ui: &mut Ui, text: &str| {
            let clicked = ui.button(text).clicked();
            close |= clicked;
            clicked
        };
        if selected && near {
            if item(ui, "Highlight") {
                self.highlight(false);
            }
            if item(ui, "Highlight Important") {
                self.highlight(true);
            }
            if item(ui, "Add Note") {
                self.new_note();
            }
        }
        if let Some(note) = context.note.as_ref().filter(|_| near) {
            if item(ui, "Edit Note") {
                self.open_note(note);
            }
            if item(ui, "Delete Note") {
                self.delete_note(note);
            }
        }
        if near && self.can_remove_highlight() && item(ui, "Remove Highlight") {
            self.remove_highlight();
        }
        if selected {
            if near {
                ui.separator();
            }
            if item(ui, "Copy Selected Text") {
                self.copy_text();
            }
        }
        if close {
            ui.close();
            self.viewer.focus();
        }
    }

    /// Whether pages are large enough to mark text in them.
    fn has_large_pages(&self) -> bool {
        matches!(self.viewer.layout(), Pages::Single | Pages::Two)
    }

    fn can_remove_highlight(&self) -> bool {
        let clicked = self.viewer.context.highlight.is_some();
        !self.viewer.highlights.is_empty() && (clicked || self.viewer.has_selection())
    }

    fn has_menu(&self) -> bool {
        let marks = self.viewer.context.note.is_some() || self.can_remove_highlight();
        self.viewer.has_selection() || (self.has_large_pages() && marks)
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if self.native_dialog {
            // The system's dialog is open; keep this window from being used.
            egui::Modal::new(Id::unique("waiting")).show(ctx, |ui| ui.label("Waiting for the file dialog..."));
        }
        let Some(mut dialog) = self.dialog.take() else {
            // Only now, as a dialog keeps the focus until the frame after its last.
            if std::mem::take(&mut self.refocus) {
                self.viewer.focus();
            }
            return;
        };
        let answer = match &mut dialog {
            Dialog::TabLabel { text, .. } => modal(ctx, "tab-label", "Edit Tab Label", |ui| {
                ui.label("Enter a custom tab label (blank restores the page number):");
                text_field(ui, Id::unique("tab-label-text"), text, 380.0, 400);
                let answer = buttons(ui, &[("Cancel", Answer::Cancel), ("OK", Answer::Accept)]);
                if enter_pressed(ui) { Answer::Accept } else { answer }
            }),
            Dialog::Note { id, text, size, .. } => dialogs::note(ctx, id.is_some(), text, size),
            Dialog::Password { text, wrong } => password_dialog(ctx, text, *wrong),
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
            Dialog::Note { id, place, text, size, opened } => {
                if size != opened {
                    self.shell.config.note_dialog_size = Some(size);
                    self.shell.save_config();
                }
                match (answer, id) {
                    (Answer::Other, Some(id)) => self.delete_note(&id),
                    (Answer::Accept, id) => self.save_note(id, place, text, size),
                    _ => {}
                }
            }
            Dialog::Password { text, .. } => {
                if answer == Answer::Accept {
                    self.password = Some(text);
                    self.load();
                }
            }
        }
    }

    fn path_text(&self) -> (String, String) {
        let Some(current) = &self.current else {
            return ("Select a PDF file".into(), "Select a PDF file".into());
        };
        let shown = current.path.strip_prefix(self.shell.root()).unwrap_or(&current.path);
        (shown.display().to_string(), current.key.display().to_string())
    }

    fn document_pane(&mut self, ui: &mut Ui) {
        if self.current.is_some() && self.session.has_tabs() {
            if self.viewer.is_open() && !self.viewer.is_loading() {
                self.session.current_mut().state = self.viewer.state();
            }
            let tab = |v: &mdexplore_rust::session::View<ViewState>| Tab {
                id: v.id,
                color_slot: v.color_slot,
                label: v.label.clone(),
                at: v.state.page,
                total: v.state.page_count.max(1),
            };
            let tabs: Vec<Tab> = self.session.views.iter().map(tab).collect();
            let active = self.session.active;
            let panel = egui::Frame::new().fill(ui.visuals().panel_fill).inner_margin(egui::Margin::symmetric(6, 3));
            let events = Panel::top("views").frame(panel).show(ui, |ui| self.bar.ui(ui, &tabs, active, &mut self.shell.icons));
            for event in events.inner {
                self.tab_event(event);
            }
        }
        let (response, events) = self.viewer.ui(ui);
        for event in events {
            self.viewer_event(event);
        }
        if self.has_menu() {
            response.context_menu(|ui| self.preview_menu(ui));
        }
    }

    fn run(&mut self, frame: &eframe::Frame, command: Command) {
        match command {
            Command::OpenRoot(root) => self.set_root(&root),
            Command::Refresh => self.refresh(),
            Command::Dark => {
                self.viewer.set_dark(!self.viewer.dark);
                let text = if self.viewer.dark { "Dark PDF mode enabled" } else { "Normal PDF mode enabled" };
                self.shell.say(text, 2500);
            }
            Command::AddView => self.add_view(),
            Command::Edit => self.edit(),
            Command::CopyCurrent => match &self.current {
                None => self.shell.say("No previewed PDF file to copy", 3000),
                Some(current) if !current.key.is_file() => self.shell.say("Previewed file is unavailable", 3000),
                Some(current) => {
                    let job = CopyJob { files: vec![current.key.clone()], color: None };
                    self.copy_files(frame, job);
                }
            },
            Command::CopyColor(files, color) => self.copy_files(frame, CopyJob { files, color: Some(color) }),
            Command::Open(path) => self.open(&path),
            Command::Searched(complete) => {
                let found = self.current.as_ref().is_some_and(|c| self.shell.tree.matches.files.contains_key(&c.key));
                // While files are searched, "not found" may only mean "not yet".
                if found || complete || !self.shell.searching() {
                    self.show_hits(false);
                }
                self.look_again |= complete;
            }
            Command::Badges => {
                // The scan may have read the files before the latest change.
                self.mark_badges();
                self.look_again = true;
            }
            Command::Back | Command::Export => {}
        }
    }
}

fn password_dialog(ctx: &egui::Context, text: &mut String, wrong: bool) -> Answer {
    modal(ctx, "password", "Password", |ui| {
        ui.label(match wrong {
            true => "Invalid password. Please try again.",
            false => "Enter the password to open this PDF file.",
        });
        let id = Id::unique("password-text");
        let field = ui.add(TextEdit::singleline(text).id(id).password(true).desired_width(320.0));
        if dialogs::first_shown(ui, id) {
            field.request_focus();
        }
        let answer = buttons(ui, &[("Cancel", Answer::Cancel), ("OK", Answer::Accept)]);
        if enter_pressed(ui) { Answer::Accept } else { answer }
    })
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let mut commands = Vec::new();
        self.prepare(&ctx);
        self.shell.tick(&mut commands);
        for done in self.inbox.take() {
            self.finished(done);
        }
        self.watch();
        self.shortcuts(&ctx);

        let (path, hint) = self.path_text();
        let state = ToolbarState {
            path: &path,
            path_hint: &hint,
            can_go_back: false,
            can_add_view: true,
            can_edit: self.current.is_some(),
            exporting: false,
            dark: Some(self.viewer.dark),
        };
        // The document pane needs all of `self`, so lend the shell out meanwhile.
        frame_layout(ui, self, &state, &mut commands, |app| &mut app.shell, App::document_pane);
        self.look_again |= commands.iter().any(|c| !matches!(c, Command::Searched(false)));
        for command in commands {
            self.run(frame, command);
        }
        self.dialogs(&ctx);
        self.shell.dialogs();

        self.shell.update_title();
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.keep_session();
        self.shell.save_config();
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
        self.note_input(&self.shell.ctx.clone());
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

#[cfg(test)]
#[path = "app_tests.rs"]
mod tests;
