//! The window around the document: toolbar, tree, search, status bar and the
//! things both programs do with folders and file colours.
use super::{
    dialogs::{Answer, buttons, enter_pressed, modal, text_field},
    finder::{Finder, Found, Progress, Reader},
    icons::{Icon, Icons},
    style::{family, hex, tree_fill},
    tree::{self, Badges, Matches, Tree, document_folders, resolve},
};
use crate::{
    copying::Clipboard,
    jobs::{Inbox, Pool, Stamp, Watcher},
    search::Query,
    favorites, settings,
    store::{self, Config},
};
use eframe::egui::{
    self, Align, Align2, Button, Color32, CornerRadius, FontId, Id, Key, Label, Layout, Panel, RichText, Sense,
    Stroke, StrokeKind, TextEdit, Ui, vec2,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// What differs between the programs.
#[derive(Clone, Copy)]
pub struct Info {
    pub name: &'static str,
    pub kind: tree::Kind,
    /// "markdown" or "PDF", as used in messages.
    pub noun: &'static str,
    /// "Markdown" or "PDF", at the start of a sentence or in "Markdown files".
    pub title: &'static str,
    pub search_delay: Duration,
    pub tree_delay: Duration,
    pub search_threads: usize,
    pub search_chunk: usize,
    pub colors_setting: &'static str,
    /// Whether a saved view session deserves the views badge.
    pub views_badge: fn(&Value) -> bool,
    pub copy_path: bool,
    /// Whether there is a button to go back to the previous document.
    pub can_go_back: bool,
    pub can_export: bool,
    pub can_embed: bool,
}

/// The choice of modes in the toolbar of a window that has several.
pub struct Modes {
    pub names: &'static [&'static str],
    pub current: usize,
    /// Set when the user chooses another one.
    pub chosen: Option<usize>,
}

/// A program that can also be one of several modes of a window.
pub trait Mode: eframe::App {
    fn shell(&mut self) -> &mut Shell;
    /// The document being shown, as selected in the tree.
    fn document(&self) -> Option<&Path>;
    /// Show a document without selecting it in the tree.
    fn open(&mut self, path: &Path);
    /// Select a document in the tree, changing the root if it is elsewhere.
    fn go_to(&mut self, path: &Path);
    /// Go on with searches, copies and exports while another mode is shown.
    /// Returns the message of what was finished.
    fn work_hidden(&mut self, frame: &eframe::Frame) -> Option<String>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    OpenRoot(PathBuf),
    Back,
    Refresh,
    Export,
    /// Switch between dark and normal pages.
    Dark,
    AddView,
    Edit,
    CopyCurrent,
    /// Copy files with a colour; the text names the colour.
    CopyColor(Vec<PathBuf>, String),
    /// The current document in the tree changed.
    Open(PathBuf),
    /// Search results changed; `true` once the search is complete.
    Searched(bool),
    /// Badges were read again from disk.
    Badges,
}

enum Note {
    Badges(u64, Badges),
}

enum Dialog {
    Message { title: String, text: String },
    Clear { folder: PathBuf, recursive: bool },
    Label { color: usize, folder: PathBuf, text: String, parent: bool },
}

pub struct Shell {
    pub info: Info,
    pub ctx: egui::Context,
    pub icons: Icons,
    pub tree: Tree,
    pub config: Config,
    config_path: Option<PathBuf>,
    /// The Recent menu: favourites, then the other folders.
    recent_menu: (Vec<PathBuf>, Vec<PathBuf>),
    root_since: Instant,
    /// Since when another mode is shown instead.
    hidden: Option<Instant>,
    /// Name of the window, before the folder in its title.
    pub window: &'static str,
    title: String,
    pub modes: Option<Modes>,
    /// Width of the tree; set before the first frame, it is the initial one.
    pub tree_width: Option<f32>,
    /// How wide the window must be for the toolbar to fit into one row.
    pub toolbar_width: f32,
    /// Whether the toolbar was one row high in the last frame.
    toolbar_one_row: bool,
    /// How wide the buttons on its left are with normal spacing.
    navigation_width: f32,
    /// The same for another mode, so that both have as many rows.
    pub toolbar_shared: f32,
    /// The common parent of every root visited so far.
    pub top_root: PathBuf,
    /// The folder last selected, or the folder of the last selected document.
    pub scope: PathBuf,
    status: (String, Option<Instant>),
    pub search: String,
    search_due: Option<Instant>,
    pub query: Option<Query>,
    results: Matches,
    published: Instant,
    /// The search was cleared since the last frame.
    cleared: bool,
    pub finder: Finder,
    pub reader: Reader,
    pub colors: Vec<(String, String)>,
    pub to_folder: bool,
    pub copy_folder: Option<PathBuf>,
    pub clipboard: Clipboard,
    pool: Pool,
    inbox: Inbox<Note>,
    badge_ticket: u64,
    watcher: Watcher,
    watched: Vec<(PathBuf, Stamp)>,
    dialog: Option<Dialog>,
    labels: Option<(PathBuf, Instant, Vec<Option<String>>)>,
}

pub struct ToolbarState<'a> {
    pub path: &'a str,
    pub path_hint: &'a str,
    pub can_go_back: bool,
    pub can_add_view: bool,
    pub can_edit: bool,
    pub exporting: bool,
    /// Whether pages are dark now; `None` hides the button.
    pub dark: Option<bool>,
}

fn scan_badges(root: &Path, kind: tree::Kind, views_badge: fn(&Value) -> bool) -> Badges {
    let tree::Kind { app, extension, .. } = kind;
    let mut badges = Badges::default();
    let mut add = |folder: &Path, shown: &dyn Fn(&str) -> bool| {
        let filled = |value: &Value| value.as_array().is_some_and(|a| !a.is_empty());
        let find = |name: &str, wanted: &dyn Fn(&Value) -> bool| -> Vec<PathBuf> {
            let files = store::load_files_payload(&folder.join(store::sidecar(app, name)));
            files.into_iter().filter(|(name, v)| shown(name) && wanted(v)).map(|(name, _)| folder.join(name)).collect()
        };
        badges.views.extend(find("views", &views_badge));
        badges.highlights.extend(find("highlighting", &filled));
        badges.notes.extend(find("notes", &filled));
    };
    // Originals of links, by folder. They have the saved data, wherever they are.
    let mut linked: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    let mut scanned = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(folder) = stack.pop() {
        add(&folder, &|_| true);
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() && !entry.file_name().to_string_lossy().starts_with('.') {
                stack.push(path);
            } else if kind.is_symlink() && tree::has_extension(&path, extension) {
                let original = resolve(&path);
                if let (Some(folder), Some(name)) = (original.parent(), original.file_name()) {
                    linked.entry(folder.to_path_buf()).or_default().insert(name.to_string_lossy().into_owned());
                }
            }
        }
        scanned.insert(folder);
    }
    for (folder, names) in linked.iter().filter(|(folder, _)| !scanned.contains(*folder)) {
        add(folder, &|name| names.contains(name));
    }
    badges
}

impl Shell {
    pub fn new(ctx: &egui::Context, info: Info, root: &Path, reader: Reader) -> Self {
        let root = resolve(root);
        let config_path = store::config_path(info.kind.app);
        let config = config_path.as_deref().map(Config::load).unwrap_or_default();
        let mut shell = Self {
            tree: Tree::new(info.kind, &root),
            icons: Icons::default(),
            ctx: ctx.clone(),
            config,
            config_path,
            recent_menu: Default::default(),
            root_since: Instant::now(),
            hidden: None,
            window: info.name,
            title: String::new(),
            modes: None,
            tree_width: None,
            toolbar_width: 0.0,
            toolbar_one_row: true,
            navigation_width: 0.0,
            toolbar_shared: 0.0,
            top_root: root.clone(),
            scope: root,
            status: (String::new(), None),
            search: String::new(),
            search_due: None,
            query: None,
            results: Matches::default(),
            published: Instant::now(),
            cleared: false,
            finder: Finder::new(ctx, info.search_threads, info.search_chunk),
            reader,
            colors: settings::highlight_colors(info.colors_setting),
            to_folder: false,
            copy_folder: None,
            clipboard: Clipboard::default(),
            pool: Pool::new("folders", 2),
            inbox: Inbox::new(ctx),
            badge_ticket: 0,
            watcher: Watcher::new(ctx, Duration::from_secs(2)),
            watched: Vec::new(),
            dialog: None,
            labels: None,
            info,
        };
        shell.read_badges();
        shell
    }

    // ---- status and messages ----------------------------------------------

    /// Show a message in the status bar for some milliseconds; 0 keeps it.
    pub fn say(&mut self, text: impl Into<String>, millis: u64) {
        let until = (millis > 0).then(|| Instant::now() + Duration::from_millis(millis));
        self.status = (text.into(), until);
        if millis > 0 {
            self.ctx.request_repaint_after(Duration::from_millis(millis + 20));
        }
    }

    pub fn status(&self) -> &str {
        &self.status.0
    }

    pub fn message(&mut self, title: &str, text: impl Into<String>) {
        self.dialog = Some(Dialog::Message { title: title.into(), text: text.into() });
    }

    pub fn has_dialog(&self) -> bool {
        self.dialog.is_some()
    }

    // ---- modes ------------------------------------------------------------

    /// Another mode is shown from now on.
    pub fn hide(&mut self) {
        self.hidden = Some(Instant::now());
    }

    /// This mode is shown again. The time in between does not count as a visit
    /// to the root folder, nor as time passed since something was typed.
    pub fn show_again(&mut self) {
        if let Some(since) = self.hidden.take() {
            self.root_since += since.elapsed();
            if self.query.is_none()
                && let Some(due) = &mut self.search_due
            {
                *due += since.elapsed();
            }
        }
        self.title.clear();
    }

    /// Whether a new search has to wait until this mode is shown again. One
    /// that was already active goes on.
    fn waits(&self) -> bool {
        self.hidden.is_some() && self.query.is_none()
    }

    pub fn update_title(&mut self) {
        let title = format!("{} - {}", self.window, self.scope.display());
        if title != self.title {
            self.ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }
    }

    // ---- folders ----------------------------------------------------------

    pub fn root(&self) -> &Path {
        self.tree.root()
    }

    pub fn save_config(&mut self) {
        self.config.default_root = Some(self.scope.clone());
        if let Some(path) = &self.config_path {
            let _ = self.config.save(path);
        }
    }

    fn set_scope(&mut self, folder: &Path) -> bool {
        let changed = self.scope != folder;
        self.scope = folder.to_path_buf();
        self.tree.scope = resolve(folder);
        changed
    }

    /// Show another root folder. The caller has already closed the document.
    pub fn set_root(&mut self, root: &Path) {
        let root = resolve(root);
        let old = self.root().to_path_buf();
        if old != root {
            self.config.record_departed_root(&old, self.root_since.elapsed());
        }
        self.root_since = Instant::now();
        if !root.starts_with(&self.top_root) {
            let shared: PathBuf = self.top_root.components().zip(root.components()).take_while(|(a, b)| a == b).map(|(a, _)| a).collect();
            self.top_root = if shared.as_os_str().is_empty() { root.clone() } else { shared };
        }
        self.tree.set_root(&root);
        self.set_scope(&root);
        self.say(format!("Root changed to {}", root.display()), 3000);
        self.read_badges();
        self.search_again(Duration::ZERO);
        self.save_config();
    }

    /// On exit: the current root counts as visited, too.
    pub fn shut_down(&mut self) {
        let root = self.root().to_path_buf();
        self.config.record_departed_root(&root, self.root_since.elapsed());
        self.save_config();
    }

    pub fn read_badges(&mut self) {
        self.badge_ticket += 1;
        let (ticket, root, badge) = (self.badge_ticket, self.root().to_path_buf(), self.info.views_badge);
        let (reply, kind) = (self.inbox.reply(), self.info.kind);
        self.pool.run(move || reply.send(Note::Badges(ticket, scan_badges(&root, kind, badge))));
    }

    /// Read folders and badges again.
    pub fn refresh(&mut self) {
        self.tree.refresh();
        self.read_badges();
        self.search_again(Duration::ZERO);
    }

    fn expand_all(&mut self) {
        let folders = document_folders(self.root(), self.info.kind.extension);
        let count = self.tree.expand_all(folders);
        self.search_again(self.info.tree_delay);
        self.say(format!("Expanded {count} {} directory branch(es)", self.info.title), 3000);
    }

    fn collapse_all(&mut self) {
        let before = self.tree.current().map(Path::to_path_buf);
        self.tree.collapse_all();
        if self.tree.current() != before.as_deref() {
            let scope = self.tree.current().unwrap_or(self.tree.root()).to_path_buf();
            self.set_scope(&scope);
        }
        self.search_again(self.info.tree_delay);
        self.say("Collapsed all directory branches", 3000);
    }

    /// Select a document in the tree, opening the folders above it. It must be
    /// inside the root.
    pub fn select(&mut self, path: &Path) {
        if let Some(folder) = path.parent() {
            self.tree.expand_to(folder);
            let changed = self.set_scope(folder);
            self.search_again(if changed { Duration::ZERO } else { self.info.tree_delay });
        }
        self.tree.reveal(path);
    }

    /// Select a folder in the tree, which must be inside the root.
    pub fn select_folder(&mut self, folder: &Path) {
        if let Some(parent) = folder.parent() {
            self.tree.expand_to(parent);
        }
        self.set_scope(folder);
        self.search_again(self.info.tree_delay);
        self.tree.reveal(folder);
    }

    // ---- search -------------------------------------------------------------

    pub fn searching(&self) -> bool {
        !self.search.trim().is_empty()
    }

    fn search_again(&mut self, delay: Duration) {
        if self.searching() {
            let due = Instant::now() + delay;
            self.search_due = Some(self.search_due.map_or(due, |old| if delay.is_zero() { due } else { old.max(due) }));
            self.ctx.request_repaint_after(delay);
        }
    }

    fn clear_search(&mut self) {
        self.finder.cancel();
        self.search_due = None;
        self.query = None;
        self.tree.matches = Matches::default();
    }

    fn run_search(&mut self) {
        self.search_due = None;
        let gap = settings::number(if self.info.name == "mdexplore" { "SEARCH_CLOSE_WORD_GAP" } else { "search.close_word_gap" }, 50.0);
        let query = Query::new(&self.search, gap.max(1.0) as usize);
        let files = self.tree.visible_files();
        self.results = Matches::default();
        self.query = Some(query.clone());
        if files.is_empty() || query.is_empty() {
            self.finder.cancel();
            self.tree.matches = Matches::default();
            let text = format!("Matched 0 of {} visible {} file(s) in tree under {}", files.len(), self.info.noun, self.root().display());
            self.say(text, 2500);
            return;
        }
        let threads = self.finder.threads;
        let text = format!(
            "Searching {} visible {} file(s) in tree under {} using {threads} worker(s)...",
            files.len(),
            self.info.noun,
            self.root().display()
        );
        self.say(text, 0);
        self.published = Instant::now();
        self.finder.start(query, files, self.reader.clone());
    }

    fn collect_results(&mut self, commands: &mut Vec<Command>) {
        let (found, last) = match self.finder.poll() {
            Progress::None => return,
            Progress::Some(found) => (found, false),
            Progress::Last(found) => (found, true),
        };
        for Found { path, key, hits, by_name } in found {
            self.results.add(&path, &key, hits, by_name);
        }
        if last || self.published.elapsed() > Duration::from_millis(400) {
            self.published = Instant::now();
            self.tree.matches = self.results.clone();
            let (done, total) = self.finder.progress();
            if last {
                let count = self.results.files.len();
                let text = format!("Matched {count} of {total} visible {} file(s) in tree under {}", self.info.noun, self.root().display());
                self.say(text, 3500);
            } else {
                self.say(format!("Searched {done} of {total} {} file(s)...", self.info.noun), 0);
            }
            commands.push(Command::Searched(last));
        }
    }

    // ---- every frame ------------------------------------------------------

    /// Collect finished work and start what is due.
    pub fn tick(&mut self, commands: &mut Vec<Command>) {
        let now = Instant::now();
        if self.status.1.is_some_and(|until| until <= now) || self.status.0.is_empty() {
            self.status = ("Ready".into(), None);
        }
        if let Some(until) = self.status.1 {
            self.ctx.request_repaint_after(until.saturating_duration_since(now));
        }
        for note in self.inbox.take() {
            match note {
                Note::Badges(ticket, badges) if ticket == self.badge_ticket => {
                    let cached = std::mem::take(&mut self.tree.badges.cached);
                    self.tree.badges = Badges { cached, ..badges };
                    commands.push(Command::Badges);
                }
                Note::Badges(..) => {}
            }
        }
        if std::mem::take(&mut self.cleared) {
            commands.push(Command::Searched(false));
        }
        if self.search_due.is_some_and(|due| due <= now) && !self.waits() {
            self.run_search();
            commands.push(Command::Searched(false));
        } else if let Some(due) = self.search_due.filter(|_| !self.waits()) {
            self.ctx.request_repaint_after(due - now);
        }
        self.collect_results(commands);
        if self.tree.folders_changed(&self.watcher.changed()) {
            self.search_again(self.info.tree_delay);
        }
        let watched = self.tree.watched();
        if watched != self.watched {
            self.watcher.watch(watched.clone());
            self.watched = watched;
        }
    }

    // ---- toolbar ------------------------------------------------------------

    pub fn toolbar(&mut self, ui: &mut Ui, state: &ToolbarState, commands: &mut Vec<Command>) {
        let one_row = self.toolbar_width <= ui.available_width();
        let mut needed = 20.0;
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            // In a very narrow window the buttons move closer together.
            let tight = self.navigation_width > ui.available_width();
            if tight {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.spacing_mut().button_padding.x -= 2.0;
            }
            let (start, room) = (ui.cursor().left(), ui.available_width());
            self.navigation(ui, state, commands);
            if !tight {
                self.navigation_width = ui.cursor().left() - start;
                changed = self.navigation_width > room;
            }
            needed += self.navigation_width;
            if one_row {
                needed += self.tools(ui, Some(state), commands);
            } else {
                Self::path_label(ui, state);
            }
        });
        if !one_row {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                needed += self.tools(ui, None, commands);
            });
        }
        self.toolbar_width = self.toolbar_shared.max(needed);
        // The panel around the rows gets its new height one frame later.
        changed |= one_row != std::mem::replace(&mut self.toolbar_one_row, one_row);
        if changed || one_row != (self.toolbar_width <= ui.available_width()) {
            ui.ctx().request_repaint();
        }
    }

    fn path_label(ui: &mut Ui, state: &ToolbarState) {
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            ui.add_space(6.0);
            let label = Label::new(RichText::new(state.path).weak()).truncate();
            ui.add(label).on_hover_text(state.path_hint);
        });
    }

    /// The right side of the toolbar. Returns how much room it needs at least.
    fn tools(&mut self, ui: &mut Ui, state: Option<&ToolbarState>, commands: &mut Vec<Command>) -> f32 {
        let tools = ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let start = ui.cursor().right();
            let spare = self.search_field(ui);
            ui.add_space(12.0);
            self.copy_buttons(ui, commands);
            ui.add_space(8.0);
            let needed = start - ui.cursor().right() - spare;
            if let Some(state) = state {
                Self::path_label(ui, state);
            }
            needed
        });
        tools.inner
    }

    fn mode_buttons(ui: &mut Ui, modes: &mut Modes) {
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.x = 1.0;
            for (index, name) in modes.names.iter().enumerate() {
                let button = ui.add(Button::new(*name).selected(index == modes.current));
                if button.on_hover_text(format!("Browse {name} files")).clicked() && index != modes.current {
                    modes.chosen = Some(index);
                }
            }
        });
        ui.add_space(6.0);
    }

    fn navigation(&mut self, ui: &mut Ui, state: &ToolbarState, commands: &mut Vec<Command>) {
        if let Some(modes) = &mut self.modes {
            Self::mode_buttons(ui, modes);
        }
        let recent = ui.menu_button("Recent    ", |ui| {
            // Other windows may have changed the list since it was last shown.
            let id = Id::unique("recent-menu");
            let pass = ui.ctx().cumulative_pass_nr();
            let last = ui.data_mut(|d| std::mem::replace(d.get_temp_mut_or(id, 0u64), pass));
            if last + 2 < pass {
                if let Some(path) = &self.config_path {
                    self.config.reload_recent_roots(path);
                }
                self.tree.read_favorites();
                self.recent_menu = self.tree.favorites.menu(&self.config.recent_roots);
            }
            let (top, others) = &self.recent_menu;
            if top.is_empty() && others.is_empty() {
                ui.add_enabled(false, Button::new("(No recent directories)"));
            }
            let root = self.tree.root().to_path_buf();
            let folders = top.iter().map(|folder| (folder, true)).chain(others.iter().map(|folder| (folder, false)));
            let entries: Vec<_> = folders
                .map(|(folder, favorite)| {
                    let here = *folder == root;
                    let text = format!("{}{}", folder.display(), if here { " (current)" } else { "" });
                    (folder, here, text, FontId::new(13.0, family(favorite, false)))
                })
                .collect();
            // Entries and the separator are as wide as the menu may be.
            let width = |text: &str, font: &FontId| {
                ui.painter().layout_no_wrap(text.to_owned(), font.clone(), Color32::WHITE).size().x
            };
            let widest = entries.iter().map(|(_, _, text, font)| width(text, font)).fold(150.0, f32::max);
            ui.set_max_width((widest + 2.0 * ui.spacing().button_padding.x + 2.0).min(900.0));
            egui::ScrollArea::vertical().max_height(ui.ctx().content_rect().height() - 90.0).show(ui, |ui| {
                for (index, (folder, here, text, font)) in entries.into_iter().enumerate() {
                    if index == top.len() && index > 0 {
                        ui.separator();
                    }
                    let button = Button::new(RichText::new(text).font(font));
                    if ui.add(button.wrap_mode(egui::TextWrapMode::Extend)).clicked() {
                        if !here {
                            commands.push(Command::OpenRoot(folder.clone()));
                        }
                        ui.close();
                    }
                }
            });
        });
        let at = recent.response.rect.right_center() - egui::vec2(12.0, -1.0);
        let arrow = [egui::vec2(-4.0, -2.0), egui::vec2(4.0, -2.0), egui::vec2(0.0, 2.5)].map(|d| at + d);
        let ink = ui.visuals().text_color();
        ui.painter().add(egui::Shape::convex_polygon(arrow.to_vec(), ink, egui::Stroke::NONE));
        let tip = format!("Open one of the 35 retained recent root directories; {} come first", favorites::word().to_lowercase());
        recent.response.on_hover_text(tip);
        let mut button = |text: &str, enabled: bool, tip: &str| {
            let response = ui.add_enabled(enabled, Button::new(text));
            if tip.is_empty() { response.clicked() } else { response.on_hover_text(tip).clicked() }
        };
        let noun = self.info.noun;
        if self.info.can_go_back && button("<", state.can_go_back, &format!("Open the previous {noun} document once (single-step back)")) {
            commands.push(Command::Back);
        }
        let parent = self.tree.root().parent().map(Path::to_path_buf);
        if button("^", parent.is_some(), "Go up one directory")
            && let Some(parent) = parent
        {
            commands.push(Command::OpenRoot(parent));
        }
        if button("Refresh", true, "") {
            commands.push(Command::Refresh);
        }
        let title = self.info.title;
        if button("Expand", true, &format!("Expand every directory under the current root that contains {title} files")) {
            self.expand_all();
        }
        if button("Collapse", true, "Collapse all directories under the current root") {
            self.collapse_all();
        }
        // "PDF" is the name of a mode where there are several.
        let export = if self.modes.is_some() { "Export PDF" } else { "PDF" };
        if self.info.can_export && button(export, !state.exporting, "Export the currently previewed markdown rendering to PDF") {
            commands.push(Command::Export);
        }
        if let Some(dark) = state.dark {
            let (text, tip) = match dark {
                true => ("Light", format!("Show {title} files with normal, light pages")),
                false => ("Dark", format!("Show {title} files with dark pages and light text")),
            };
            if button(text, true, &tip) {
                commands.push(Command::Dark);
            }
        }
        if button("Add View", state.can_add_view, "") {
            commands.push(Command::AddView);
        }
        if button("Edit", state.can_edit, "") {
            commands.push(Command::Edit);
        }
    }

    /// Search for a text right away.
    pub fn search_for(&mut self, text: &str) {
        text.clone_into(&mut self.search);
        self.search_changed(Duration::ZERO);
    }

    fn search_changed(&mut self, delay: Duration) {
        if self.searching() {
            self.finder.cancel();
            self.search_due = Some(Instant::now() + delay);
            self.ctx.request_repaint_after(delay);
        } else {
            self.clear_search();
            self.cleared = true;
            self.ctx.request_repaint();
            self.say("Ready", 0);
        }
    }

    /// Returns by how much the field is wider than it has to be.
    fn search_field(&mut self, ui: &mut Ui) -> f32 {
        const LEAST: f32 = 150.0;
        let width = (ui.available_width() * 0.3).clamp(LEAST, 380.0);
        let hint = "words, \"phrases\", 'case-sensitive', AND/OR/NOT, NEAR(...)";
        let id = Id::unique(("search-field", self.info.name));
        let margin = egui::Margin { left: 6, right: 22, top: 4, bottom: 4 };
        let field = TextEdit::singleline(&mut self.search).id(id).desired_width(width - 28.0).margin(margin);
        let response = ui.add(field.hint_text(RichText::new(hint).weak()));
        let mut changed = response.changed();
        if !self.search.is_empty() {
            let area = egui::Rect::from_center_size(response.rect.right_center() - vec2(12.0, 0.0), vec2(14.0, 14.0));
            let clear = ui.interact(area, id.with("clear"), Sense::click()).on_hover_text("Clear search");
            let ink = if clear.hovered() { ui.visuals().strong_text_color() } else { Color32::from_rgb(0x9c, 0xa3, 0xaf) };
            let c = area.shrink(3.0);
            ui.painter().line_segment([c.left_top(), c.right_bottom()], Stroke::new(1.8, ink));
            ui.painter().line_segment([c.right_top(), c.left_bottom()], Stroke::new(1.8, ink));
            if clear.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                self.search.clear();
                changed = true;
                response.request_focus();
            }
        }
        if response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) && self.searching() {
            self.search_due = Some(Instant::now());
        } else if changed {
            self.search_changed(self.info.search_delay);
        }
        ui.label("Search:");
        width - LEAST
    }

    /// The label for each file colour in the current scope, read at most once a second.
    fn color_labels(&mut self) -> Vec<Option<String>> {
        if let Some((folder, read, labels)) = &self.labels
            && *folder == self.scope
            && read.elapsed() < Duration::from_secs(1)
        {
            return labels.clone();
        }
        let file = store::sidecar(self.info.kind.app, "labels");
        let labels: Vec<_> =
            self.colors.iter().map(|(_, color)| store::effective_highlight_label(&self.scope, &file, color)).collect();
        self.labels = Some((self.scope.clone(), Instant::now(), labels.clone()));
        labels
    }

    fn copy_buttons(&mut self, ui: &mut Ui, commands: &mut Vec<Command>) {
        // This part is laid out from right to left.
        ui.spacing_mut().item_spacing.x = 3.0;
        let labels = if ui.rect_contains_pointer(ui.max_rect()) { self.color_labels() } else { Vec::new() };
        for index in (0..self.colors.len()).rev() {
            let (name, color) = self.colors[index].clone();
            let (rect, response) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
            let fill = hex(&color).unwrap_or(Color32::GRAY);
            ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
            let edge = if response.hovered() { ui.visuals().strong_text_color() } else { Color32::from_rgb(0x4b, 0x55, 0x63) };
            ui.painter().rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0, edge), StrokeKind::Inside);
            let tip = match labels.get(index).cloned().flatten() {
                Some(label) => format!("Copy files labeled {label}"),
                None => format!("Copy files highlighted with {} to selected destination", name.to_lowercase()),
            };
            let response = response.on_hover_text(tip);
            if response.secondary_clicked() {
                let text = store::local_highlight_label(&self.scope, &store::sidecar(self.info.kind.app, "labels"), &color).unwrap_or_default();
                self.dialog = Some(Dialog::Label { color: index, folder: self.scope.clone(), text, parent: false });
            } else if response.clicked() {
                let files = self.tree.files_with_color(&self.scope, &color);
                if files.is_empty() {
                    self.say(format!("No {} highlighted {} files to copy", name.to_lowercase(), self.info.noun), 3500);
                } else {
                    commands.push(Command::CopyColor(files, name.to_lowercase()));
                }
            }
        }
        ui.add_space(4.0);
        let noun = self.info.noun;
        let tip = format!("Copy currently previewed {noun} file to selected destination");
        if self.icon_button(ui, Icon::Pin, 18.0, 16.0, &tip) {
            commands.push(Command::CopyCurrent);
        }
        ui.add_space(4.0);
        ui.radio_value(&mut self.to_folder, true, "Directory").on_hover_text("Copy files to a directory");
        ui.radio_value(&mut self.to_folder, false, "Clipboard").on_hover_text("Copy files to the clipboard");
        if self.info.can_embed {
            ui.add_space(4.0);
            let on = self.config.copy_base64_images_enabled;
            let (icon, tip) = match on {
                true => (Icon::Base64On, "Turn BASE64 image encoding off"),
                false => (Icon::Base64Off, "Turn BASE64 image encoding on"),
            };
            if self.icon_button(ui, icon, 22.0, 19.0, tip) {
                self.config.copy_base64_images_enabled = !on;
                self.save_config();
                let state = if on { "disabled" } else { "enabled" };
                self.say(format!("BASE64 image encoding {state} for copied {noun}"), 3000);
            }
        }
    }

    fn icon_button(&mut self, ui: &mut Ui, icon: Icon, size: f32, picture: f32, tip: &str) -> bool {
        let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::click());
        if response.hovered() {
            ui.painter().rect_filled(rect, CornerRadius::same(3), ui.visuals().widgets.hovered.weak_bg_fill);
        }
        self.icons.paint(ui.painter(), icon, rect.center() - vec2(picture, picture) / 2.0, picture);
        response.on_hover_text(tip).clicked()
    }

    pub fn status_bar(&mut self, ui: &mut Ui) {
        ui.add(Label::new(RichText::new(self.status()).size(12.0)).truncate());
    }

    // ---- tree -----------------------------------------------------------------

    pub fn tree_ui(&mut self, ui: &mut Ui, commands: &mut Vec<Command>) {
        let (response, events) = self.tree.ui(ui, &mut self.icons);
        for event in events {
            match event {
                tree::Event::Structure => self.search_again(self.info.tree_delay),
                tree::Event::Current(None) => {}
                tree::Event::Current(Some(path)) if path.is_dir() => {
                    self.set_scope(&path);
                    self.search_again(Duration::ZERO);
                }
                tree::Event::Current(Some(path)) => {
                    if let Some(folder) = path.parent()
                        && self.set_scope(folder)
                    {
                        self.search_again(Duration::ZERO);
                    }
                    commands.push(Command::Open(path));
                }
            }
        }
        if let Some(path) = self.tree.menu_row().map(Path::to_path_buf) {
            response.context_menu(|ui| self.tree_menu(ui, &path, commands));
        }
    }

    fn tree_menu(&mut self, ui: &mut Ui, path: &Path, commands: &mut Vec<Command>) {
        let dir = path.is_dir();
        let folder = if dir { path } else { path.parent().unwrap_or(path) }.to_path_buf();
        if dir {
            if ui.button("Make Root").clicked() {
                commands.push(Command::OpenRoot(path.to_path_buf()));
                ui.close();
            }
            self.favorite_item(ui, path);
            ui.separator();
        } else {
            self.favorite_item(ui, path);
            ui.separator();
            let file = store::sidecar(self.info.kind.app, "labels");
            for (name, color) in self.colors.clone() {
                let text = store::highlight_label_menu_text(&folder, &file, &color, &name, 25);
                let response = ui.add(Button::new(format!("             {text}")));
                let swatch = egui::Rect::from_min_size(response.rect.left_center() + vec2(8.0, -7.0), vec2(36.0, 14.0));
                ui.painter().rect_filled(swatch, CornerRadius::same(2), hex(&color).unwrap_or(Color32::GRAY));
                if response.clicked() {
                    self.color_files(path, Some(&color));
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Clear Highlight").clicked() {
                self.color_files(path, None);
                ui.close();
            }
        }
        for (text, recursive) in [("Clear in Directory", false), ("Clear All", true)] {
            if ui.button(text).clicked() {
                self.dialog = Some(Dialog::Clear { folder: folder.clone(), recursive });
                ui.close();
            }
        }
        if self.info.copy_path {
            ui.separator();
            if ui.button("Copy Path").clicked() {
                self.ctx.copy_text(shell_escape(&resolve(path)));
                self.say("Copied full path", 2500);
                ui.close();
            }
        }
    }

    /// The menu entry that marks files and folders as favourites.
    fn favorite_item(&mut self, ui: &mut Ui, path: &Path) {
        let mut on = self.tree.is_favorite(path);
        if !ui.checkbox(&mut on, favorites::word()).clicked() {
            return;
        }
        ui.close();
        let word = favorites::word();
        match self.tree.set_favorite(path, on) {
            Ok(count) => {
                let name = path.file_name().unwrap_or(path.as_os_str()).to_string_lossy();
                let what = if count == 1 { name.into_owned() } else { format!("{count} entries") };
                let done = if on { format!("Added {what} to {word}") } else { format!("Removed {what} from {word}") };
                self.say(done, 3000);
            }
            Err(error) => self.say(format!("Could not save the {}: {error}", word.to_lowercase()), 5000),
        }
    }

    fn color_files(&mut self, clicked: &Path, color: Option<&str>) {
        for file in self.tree.selected_files(clicked) {
            if let Err(error) = self.tree.set_color(&file, color) {
                self.say(format!("Could not save the highlight of {}: {error}", file.display()), 5000);
                return;
            }
        }
    }

    // ---- dialogs --------------------------------------------------------------

    pub fn dialogs(&mut self) {
        let Some(mut dialog) = self.dialog.take() else { return };
        let ctx = self.ctx.clone();
        let answer = match &mut dialog {
            Dialog::Message { title, text } => modal(&ctx, "message", title, |ui| {
                ui.set_max_width(520.0);
                ui.label(text.as_str());
                let answer = buttons(ui, &[("OK", Answer::Accept)]);
                if enter_pressed(ui) { Answer::Accept } else { answer }
            }),
            Dialog::Clear { folder, recursive } => {
                let (title, text) = match recursive {
                    true => ("Clear All Highlights", "Clear all file highlights recursively under:"),
                    false => ("Clear Directory Highlights", "Clear all file highlights in this directory only:"),
                };
                modal(&ctx, "clear", title, |ui| {
                    let links = "Links share the highlight of their original file, so it is cleared there, too.";
                    ui.label(format!("{text}\n{}\n\n{links}\n\nThis cannot be undone.", folder.display()));
                    let answer = buttons(ui, &[("Yes", Answer::Accept), ("No", Answer::Cancel)]);
                    if enter_pressed(ui) { Answer::Cancel } else { answer }
                })
            }
            Dialog::Label { color, folder, text, parent } => {
                let name = self.colors[*color].0.clone();
                modal(&ctx, "label", "Highlight color label", |ui| {
                    let clear = "(leave blank to remove this directory's override)";
                    ui.label(format!("Label for {} in {}:\n{clear}", name.to_lowercase(), folder.display()));
                    text_field(ui, Id::unique("label-text"), text, 380.0, 200);
                    let check = egui::Checkbox::new(parent, "Make label effective at the parent directory level");
                    ui.add_enabled(folder.parent().is_some(), check);
                    let answer = buttons(ui, &[("Cancel", Answer::Cancel), ("OK", Answer::Accept)]);
                    if enter_pressed(ui) { Answer::Accept } else { answer }
                })
            }
        };
        match (answer, &dialog) {
            (Answer::Open, _) => self.dialog = Some(dialog),
            (Answer::Accept, Dialog::Clear { folder, recursive }) => {
                let count = self.tree.clear_colors(folder, *recursive);
                let place = if *recursive { "under" } else { "in" };
                self.say(format!("Cleared {count} highlight assignment(s) {place} {}", folder.display()), 4500);
            }
            (Answer::Accept, Dialog::Label { color, folder, text, parent }) => {
                self.set_label(*color, folder, text, *parent);
            }
            _ => {}
        }
    }

    fn set_label(&mut self, color: usize, folder: &Path, text: &str, parent: bool) {
        let (file, color) = (store::sidecar(self.info.kind.app, "labels"), self.colors[color].1.clone());
        let target = store::label_assignment_directory(folder, parent);
        let mut result = store::set_highlight_label(&target, &file, &color, text);
        if parent && target != folder && result.is_ok() {
            // The folder's own label would hide the one set above it.
            result = store::set_highlight_label(folder, &file, &color, "");
        }
        self.labels = None;
        match result {
            Ok(()) => self.say(format!("Highlight label saved for {}", target.display()), 3500),
            Err(error) => self.message("Could not save label", error.to_string()),
        }
    }
}

/// Escape a path for pasting into a shell.
fn shell_escape(path: &Path) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c);
    path.to_string_lossy().chars().flat_map(|c| (!plain(c)).then_some('\\').into_iter().chain([c])).collect()
}

/// The panels around the document. `shell` finds the shell inside `app`, and
/// `document` draws the middle.
pub fn frame_layout<A>(
    ui: &mut Ui,
    app: &mut A,
    state: &ToolbarState,
    commands: &mut Vec<Command>,
    shell: impl Fn(&mut A) -> &mut Shell,
    document: impl FnOnce(&mut A, &mut Ui),
) {
    Panel::top("toolbar").show(ui, |ui| {
        ui.add_space(4.0);
        shell(app).toolbar(ui, state, commands);
        ui.add_space(4.0);
    });
    Panel::bottom("status").show(ui, |ui| {
        ui.add_space(1.0);
        shell(app).status_bar(ui);
        ui.add_space(1.0);
    });
    let quarter = (ui.available_width() * 0.25).clamp(240.0, 700.0);
    let most = (ui.available_width() - 400.0).clamp(240.0, 700.0);
    let margin = egui::Margin { left: 2, right: 0, top: 4, bottom: 2 };
    let frame = egui::Frame::new().fill(tree_fill(ui.visuals())).inner_margin(margin);
    let width = shell(app).tree_width.unwrap_or(quarter);
    let tree = Panel::left("tree").resizable(true).default_size(width).size_range(240.0..=most).frame(frame);
    let shown = tree.show(ui, |ui| shell(app).tree_ui(ui, commands));
    shell(app).tree_width = Some(shown.response.rect.width());
    egui::CentralPanel::default().frame(egui::Frame::new()).show(ui, |ui| document(app, ui));
}

/// Text in the middle of an empty document pane.
pub fn placeholder(ui: &Ui, text: &str) {
    let ink = ui.visuals().weak_text_color();
    ui.painter().text(ui.max_rect().center(), Align2::CENTER_CENTER, text, FontId::proportional(15.0), ink);
}
