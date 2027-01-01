//! The directory tree: folders, documents of one type, badges and hit counts.
use super::{
    icons::{Icon, Icons},
    style::{family, hex, narrow, on_color},
};
use crate::{
    favorites::Favorites,
    jobs::{Stamp, stamp},
    search::casefold,
    store,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, CursorIcon, FontId, Galley, Key, Modifiers, PointerButton, Rect, Sense, Stroke, Ui,
    Vec2, pos2, text::LayoutJob, vec2,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

const ROW: f32 = 22.0;
const INDENT: f32 = 14.0;
/// Room for every badge, so that names always line up.
const BADGES: f32 = 75.0;
const FILE_ICON: f32 = 16.0;
/// Room for the star after the name of a favourite folder.
const STAR: f32 = 16.0;

/// Which documents a tree shows and how.
#[derive(Debug, Clone, Copy)]
pub struct Kind {
    /// The program whose files hold colours, badges and sort orders.
    pub app: &'static str,
    /// Lower case, without the dot.
    pub extension: &'static str,
    pub icon: Icon,
    pub symlink_icon: bool,
}

#[derive(Debug, Clone)]
struct Entry {
    name: String,
    path: PathBuf,
    /// The path without symbolic links, which badges and counts are kept by.
    key: PathBuf,
    symlink: bool,
}

#[derive(Debug, Default)]
struct Listing {
    dirs: Vec<Entry>,
    files: Vec<Entry>,
    modified: Stamp,
}

/// Saved colours of a folder's files, by name.
#[derive(Debug)]
struct Colors {
    files: BTreeMap<String, String>,
    modified: Stamp,
}

#[derive(Debug, Clone)]
struct Row {
    entry: Entry,
    depth: usize,
    dir: bool,
    favorite: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// The current row changed; `None` when nothing is current.
    Current(Option<PathBuf>),
    /// The set of visible files changed.
    Structure,
}

/// Badge sources, by resolved path.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Badges {
    pub views: HashSet<PathBuf>,
    pub highlights: HashSet<PathBuf>,
    pub notes: HashSet<PathBuf>,
    pub cached: HashSet<PathBuf>,
}

/// Search results: hit counts by resolved path, folder counts by shown path.
#[derive(Debug, Default, Clone)]
pub struct Matches {
    pub files: HashMap<PathBuf, usize>,
    pub names: HashSet<PathBuf>,
    pub folders: HashMap<PathBuf, usize>,
}

impl Matches {
    /// Count a matching file, shown at `path`, in every folder above it.
    pub fn add(&mut self, path: &Path, key: &Path, hits: usize, by_name: bool) {
        self.files.insert(key.to_path_buf(), hits.max(1));
        if by_name {
            self.names.insert(key.to_path_buf());
        }
        for folder in path.ancestors().skip(1) {
            *self.folders.entry(folder.to_path_buf()).or_default() += 1;
        }
    }
}

pub struct Tree {
    kind: Kind,
    root: PathBuf,
    listings: HashMap<PathBuf, Listing>,
    expanded: HashSet<PathBuf>,
    current: Option<PathBuf>,
    selected: BTreeSet<PathBuf>,
    range_start: Option<PathBuf>,
    rows: Vec<Row>,
    dirty: bool,
    /// Folders were opened by the program instead of the user.
    opened: bool,
    colors: HashMap<PathBuf, Colors>,
    sorts: HashMap<PathBuf, bool>,
    pub favorites: Favorites,
    pub badges: Badges,
    pub matches: Matches,
    /// The folder shown as the effective root.
    pub scope: PathBuf,
    scroll_to: Option<(PathBuf, bool)>,
    typed: (String, Option<Instant>),
    /// The row last clicked with the right button.
    menu: Option<PathBuf>,
}

pub fn resolve(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

pub fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(extension))
}

pub fn count_text(count: usize) -> String {
    if count > 99 { "++".into() } else { count.to_string() }
}

/// Folders below `root` that hold documents, with the folders leading to them.
pub fn document_folders(root: &Path, extension: &str) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(folder) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&folder) else { continue };
        let mut holds = false;
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                stack.push(entry.path());
            } else {
                holds |= has_extension(&entry.path(), extension);
            }
        }
        if holds {
            let inside = folder.ancestors().take_while(|a| *a != root).map(Path::to_path_buf);
            found.extend(inside);
        }
    }
    found.into_iter().collect()
}

impl Tree {
    pub fn new(kind: Kind, root: &Path) -> Self {
        Self {
            kind,
            root: root.to_path_buf(),
            listings: HashMap::new(),
            expanded: HashSet::new(),
            current: None,
            selected: BTreeSet::new(),
            range_start: None,
            rows: Vec::new(),
            dirty: true,
            opened: false,
            colors: HashMap::new(),
            sorts: HashMap::new(),
            favorites: Favorites::of(kind.app),
            badges: Badges::default(),
            matches: Matches::default(),
            scope: root.to_path_buf(),
            scroll_to: None,
            typed: (String::new(), None),
            menu: None,
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn set_root(&mut self, root: &Path) {
        *self = Self::new(self.kind, root);
    }

    /// The row a context menu is for.
    pub fn menu_row(&self) -> Option<&Path> {
        self.menu.as_deref()
    }

    pub fn current(&self) -> Option<&Path> {
        self.current.as_deref()
    }

    // ---- files and folders ----------------------------------------------

    fn read(&mut self, directory: &Path) {
        let mut listing = Listing { modified: stamp(directory), ..Listing::default() };
        for item in std::fs::read_dir(directory).into_iter().flatten().flatten() {
            let name = item.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = item.path();
            let symlink = item.file_type().is_ok_and(|t| t.is_symlink());
            let dir = if symlink { path.is_dir() } else { item.file_type().is_ok_and(|t| t.is_dir()) };
            if !dir && !has_extension(&path, self.kind.extension) {
                continue;
            }
            let entry = Entry { key: if symlink { resolve(&path) } else { path.clone() }, name, path, symlink };
            if dir { &mut listing.dirs } else { &mut listing.files }.push(entry);
        }
        // The root is resolved, so only links make shown and real paths differ.
        let real = resolve(directory);
        if real != directory {
            for entry in listing.dirs.iter_mut().chain(&mut listing.files).filter(|e| !e.symlink) {
                entry.key = real.join(&entry.name);
            }
        }
        let order = |e: &Entry| (casefold(&e.name), e.name.clone());
        listing.dirs.sort_by_cached_key(order);
        listing.files.sort_by_cached_key(order);
        self.listings.insert(directory.to_path_buf(), listing);
    }

    fn listing(&mut self, directory: &Path) -> &Listing {
        if !self.listings.contains_key(directory) {
            self.read(directory);
        }
        &self.listings[directory]
    }

    pub fn descending(&mut self, directory: &Path) -> bool {
        if let Some(value) = self.sorts.get(directory) {
            return *value;
        }
        let value = store::folder_sort_descending(self.kind.app, directory);
        self.sorts.insert(directory.to_path_buf(), value);
        value
    }

    fn collect(&mut self, directory: &Path, depth: usize, out: &mut Vec<Row>) {
        if depth > 200 {
            return;
        }
        let descending = self.descending(directory);
        let listing = self.listing(directory);
        let (dirs, mut files) = (listing.dirs.clone(), listing.files.clone());
        if descending {
            files.reverse();
        }
        // Favourites come first; apart from that, everything keeps its order.
        let rows = dirs.into_iter().map(|entry| (entry, true)).chain(files.into_iter().map(|entry| (entry, false)));
        let (first, others): (Vec<_>, Vec<_>) = rows.partition(|(entry, _)| self.favorites.contains(&entry.key));
        let count = first.len();
        for (index, (entry, dir)) in first.into_iter().chain(others).enumerate() {
            let path = entry.path.clone();
            out.push(Row { entry, depth, dir, favorite: index < count });
            if dir && self.expanded.contains(&path) {
                self.collect(&path, depth + 1, out);
            }
        }
    }

    fn update(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let mut rows = Vec::new();
        self.collect(&self.root.clone(), 0, &mut rows);
        self.rows = rows;
    }

    /// Every file in the root and the open folders: shown and resolved paths.
    pub fn visible_files(&mut self) -> Vec<(PathBuf, PathBuf)> {
        self.update();
        let files = self.rows.iter().filter(|row| !row.dir);
        files.map(|row| (row.entry.path.clone(), row.entry.key.clone())).collect()
    }

    /// Folders whose contents are shown.
    pub fn open_folders(&mut self) -> Vec<PathBuf> {
        self.update();
        let open = self.rows.iter().filter(|r| r.dir && self.expanded.contains(&r.entry.path));
        std::iter::once(self.root.clone()).chain(open.map(|r| r.entry.path.clone())).collect()
    }

    /// Folders to look at for outside changes, with the time last seen.
    pub fn watched(&self) -> Vec<(PathBuf, Stamp)> {
        let listings = self.listings.iter().map(|(path, l)| (path.clone(), l.modified));
        // Folders of files that are only shown by links to them.
        let others = self.colors.iter().filter(|(path, _)| !self.listings.contains_key(*path));
        listings.chain(others.map(|(path, c)| (path.clone(), c.modified))).chain(self.favorites.watched()).collect()
    }

    /// Take over folders that changed on disk. Returns whether any did.
    pub fn folders_changed(&mut self, folders: &[PathBuf]) -> bool {
        let mut changed = false;
        let favorites = self.favorites.watched();
        for folder in folders {
            if favorites.as_ref().is_some_and(|(file, _)| file == folder) {
                self.read_favorites();
                continue;
            }
            // Colours and sort orders are saved in the folder, too.
            self.colors.remove(folder);
            self.sorts.remove(folder);
            if self.listings.contains_key(folder) {
                if folder.is_dir() { self.read(folder) } else { drop(self.listings.remove(folder)) }
                changed = true;
            }
        }
        self.dirty |= changed;
        changed
    }

    /// Read everything again, keeping open folders and the current row.
    pub fn refresh(&mut self) {
        self.listings.clear();
        self.colors.clear();
        self.sorts.clear();
        self.favorites.read();
        self.expanded.retain(|p| p.is_dir());
        self.dirty = true;
        self.selected.retain(|p| p.exists());
        self.current = self.current.take().filter(|p| p.exists());
    }

    // ---- selection and expansion ------------------------------------------

    pub fn select(&mut self, path: Option<&Path>) {
        self.current = path.map(Path::to_path_buf);
        self.selected = self.current.iter().cloned().collect();
        self.range_start = self.current.clone();
    }

    /// Select a row and bring it into the middle of the view.
    pub fn reveal(&mut self, path: &Path) {
        self.select(Some(path));
        self.scroll_to = Some((path.to_path_buf(), true));
    }

    /// Open the folders leading to `directory`, itself included.
    pub fn expand_to(&mut self, directory: &Path) {
        let Ok(inside) = directory.strip_prefix(&self.root) else { return };
        let mut path = self.root.clone();
        for part in inside.components() {
            path.push(part);
            self.opened |= self.expanded.insert(path.clone());
        }
        self.dirty = true;
    }

    /// Open folders; returns how many were closed before.
    pub fn expand_all(&mut self, folders: Vec<PathBuf>) -> usize {
        let before = self.expanded.len();
        self.expanded.extend(folders);
        self.dirty = true;
        self.expanded.len() - before
    }

    pub fn collapse_all(&mut self) {
        self.expanded.clear();
        self.dirty = true;
        if let Some(current) = self.current.clone() {
            // The current row moves to the folder that is still shown.
            let top = current.ancestors().find(|p| p.parent() == Some(&self.root)).map(Path::to_path_buf);
            if top.as_ref() != Some(&current) {
                self.current = top;
                self.selected = self.current.iter().cloned().collect();
            }
        }
    }

    fn toggle(&mut self, path: &Path, events: &mut Vec<Event>) {
        let before = self.current.clone();
        if self.expanded.remove(path) {
            if self.current.as_deref() == Some(path) {
                // Closing the current folder makes its parent the scope.
                let parent = path.parent().unwrap_or(&self.root).to_path_buf();
                self.select(Some(&parent));
            } else if self.current.as_ref().is_some_and(|c| c.starts_with(path)) {
                self.select(Some(path));
            }
        } else {
            self.expanded.insert(path.to_path_buf());
            self.select(Some(path));
        }
        self.dirty = true;
        if self.current != before {
            events.push(Event::Current(self.current.clone()));
        }
        events.push(Event::Structure);
    }

    /// Selected documents, and `clicked` if it is one.
    pub fn selected_files(&self, clicked: &Path) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = self.selected.iter().cloned().collect();
        if !self.selected.contains(clicked) {
            files.push(clicked.to_path_buf());
        }
        files.retain(|p| p.is_file() && has_extension(p, self.kind.extension));
        files
    }

    // ---- favourites --------------------------------------------------------

    /// Look for favourites that another window has changed.
    pub fn read_favorites(&mut self) {
        self.favorites.read();
        self.dirty = true;
    }

    pub fn is_favorite(&self, path: &Path) -> bool {
        self.favorites.contains(&resolve(path))
    }

    /// Mark or unmark `clicked`, with all selected rows if it is one of them.
    /// Returns how many rows that were.
    ///
    /// # Errors
    /// The list cannot be written.
    pub fn set_favorite(&mut self, clicked: &Path, on: bool) -> std::io::Result<usize> {
        let paths: Vec<PathBuf> = if self.selected.contains(clicked) {
            self.selected.iter().map(|path| resolve(path)).collect()
        } else {
            vec![resolve(clicked)]
        };
        self.favorites.set(&paths, on)?;
        self.dirty = true;
        Ok(paths.len())
    }

    // ---- colours ----------------------------------------------------------

    // A link is the same document as its original, which the colour is saved
    // with. Older versions saved it beside the link; it is shown until changed.

    pub fn color(&mut self, path: &Path) -> Option<String> {
        self.shared_color(path, &resolve(path), path.is_symlink())
    }

    fn shared_color(&mut self, path: &Path, document: &Path, link: bool) -> Option<String> {
        self.saved_color(document).or_else(|| if link { self.saved_color(path) } else { None })
    }

    pub fn set_color(&mut self, path: &Path, color: Option<&str>) -> std::io::Result<()> {
        self.save_color(&resolve(path), color)?;
        if path.is_symlink() && self.saved_color(path).is_some() {
            self.save_color(path, None)?;
        }
        Ok(())
    }

    fn colors_in(&mut self, folder: &Path) -> &BTreeMap<String, String> {
        let read = || Colors { modified: stamp(folder), files: store::load_colors(self.kind.app, folder) };
        &self.colors.entry(folder.to_path_buf()).or_insert_with(read).files
    }

    fn saved_color(&mut self, path: &Path) -> Option<String> {
        self.colors_in(path.parent()?).get(path.file_name()?.to_str()?).cloned()
    }

    fn save_color(&mut self, path: &Path, color: Option<&str>) -> std::io::Result<()> {
        let (Some(folder), Some(name)) = (path.parent(), path.file_name().and_then(|n| n.to_str())) else {
            return Ok(());
        };
        let files = store::set_color(self.kind.app, folder, name, color)?;
        self.colors.insert(folder.to_path_buf(), Colors { modified: stamp(folder), files });
        Ok(())
    }

    /// Remove file colours in a folder, or in every folder below it too.
    pub fn clear_colors(&mut self, folder: &Path, recursive: bool) -> usize {
        self.colors.clear();
        let mut cleared = 0;
        let mut originals = BTreeSet::new();
        let mut stack = vec![folder.to_path_buf()];
        while let Some(folder) = stack.pop() {
            cleared += store::clear_colors(self.kind.app, &folder).unwrap_or(0);
            originals.extend(linked_files(&folder, self.kind.extension).iter().map(|link| resolve(link)));
            if recursive {
                stack.extend(subfolders(&folder));
            }
        }
        for document in originals {
            cleared += usize::from(self.saved_color(&document).is_some() && self.save_color(&document, None).is_ok());
        }
        cleared
    }

    /// Documents below `folder` that have a colour assigned, in path order.
    pub fn files_with_color(&mut self, folder: &Path, color: &str) -> Vec<PathBuf> {
        let mut found = BTreeSet::new();
        let mut stack = vec![folder.to_path_buf()];
        while let Some(folder) = stack.pop() {
            let mut files: Vec<PathBuf> = self.colors_in(&folder).keys().map(|name| folder.join(name)).collect();
            files.extend(linked_files(&folder, self.kind.extension));
            for file in files {
                let same = self.color(&file).is_some_and(|own| own.eq_ignore_ascii_case(color));
                if same && file.is_file() && has_extension(&file, self.kind.extension) {
                    found.insert(resolve(&file));
                }
            }
            stack.extend(subfolders(&folder));
        }
        found.into_iter().collect()
    }

    // ---- drawing ------------------------------------------------------------

    pub fn ui(&mut self, ui: &mut Ui, icons: &mut Icons) -> (egui::Response, Vec<Event>) {
        let mut events = Vec::new();
        self.update();
        if std::mem::take(&mut self.opened) {
            events.push(Event::Structure);
        }
        let id = ui.scope_id().with(("tree", self.kind.extension));
        let focused = ui.memory(|m| m.has_focus(id));
        let mut wanted = None;
        if focused {
            wanted = self.keys(ui, id, &mut events);
            self.update();
        }
        if let Some((path, centre)) = self.scroll_to.take() {
            match self.rows.iter().position(|r| r.entry.path == path) {
                Some(row) => wanted = Some((row, centre)),
                None if self.dirty => self.scroll_to = Some((path, centre)),
                None => {}
            }
        }
        let count = self.rows.len();
        ui.spacing_mut().item_spacing.y = 0.0;
        let scroll = egui::ScrollArea::vertical().id_salt(id).auto_shrink(false);
        let shown = scroll.show_viewport(ui, |ui, view| {
            let height = (count as f32 * ROW).max(view.height());
            let (area, response) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click());
            ui.interact(area, id, Sense::focusable_noninteractive());
            let top = area.top();
            if let Some((row, centre)) = wanted {
                let rect = Rect::from_min_size(pos2(area.left(), top + row as f32 * ROW), vec2(1.0, ROW));
                ui.scroll_to_rect(rect, centre.then_some(egui::Align::Center));
            }
            let first = (view.top() / ROW).floor().max(0.0) as usize;
            let last = ((view.bottom() / ROW).ceil() as usize).min(count);
            let pointer = response.hover_pos();
            for index in first..last {
                let rect = Rect::from_min_size(pos2(area.left(), top + index as f32 * ROW), vec2(area.width(), ROW));
                self.row(ui, icons, index, rect, pointer);
            }
            self.pointer(ui, id, &response, area, &mut events);
            response
        });
        (shown.inner, events)
    }

    fn row(&mut self, ui: &Ui, icons: &mut Icons, index: usize, rect: Rect, pointer: Option<egui::Pos2>) {
        let row = self.rows[index].clone();
        let painter = ui.painter();
        let visuals = ui.visuals();
        let selected = self.selected.contains(&row.entry.path);
        if selected {
            painter.rect_filled(rect, CornerRadius::same(3), visuals.selection.bg_fill);
        } else if pointer.is_some_and(|p| rect.top() <= p.y && p.y < rect.bottom()) {
            painter.rect_filled(rect, CornerRadius::same(3), visuals.widgets.hovered.weak_bg_fill.gamma_multiply(0.4));
        }
        let plain = if selected { visuals.strong_text_color() } else { visuals.text_color() };
        let middle = rect.center().y;
        let mut x = rect.left() + 4.0 + row.depth as f32 * INDENT;
        if row.dir {
            let ink = plain.gamma_multiply(0.75);
            let open = self.expanded.contains(&row.entry.path);
            let centre = pos2(x + INDENT / 2.0, middle);
            let points = if open { [(-3.5, -1.8), (0.0, 1.8), (3.5, -1.8)] } else { [(-1.8, -3.5), (1.8, 0.0), (-1.8, 3.5)] };
            painter.line(points.map(|(dx, dy)| centre + vec2(dx, dy)).to_vec(), Stroke::new(1.4, ink));
        }
        x += INDENT;
        let right = rect.right() - 4.0;
        if row.dir {
            self.folder(ui, icons, &row, rect, x, plain);
            return;
        }
        let hits = self.matches.files.get(&row.entry.key).copied().unwrap_or(0);
        self.badges(ui, icons, &row, hits, pos2(x, middle));
        x += BADGES + 5.0;
        let by_name = self.matches.names.contains(&row.entry.key);
        let color = self.shared_color(&row.entry.path, &row.entry.key, row.entry.symlink);
        let back = color.as_deref().and_then(hex);
        let ink = match back {
            _ if by_name && ui.visuals().dark_mode => Color32::from_rgb(0xf7, 0xe2, 0x7a),
            _ if by_name => Color32::from_rgb(0x94, 0x64, 0x00),
            Some(back) => on_color(back),
            None => plain,
        };
        let galley = elided(ui, &row.entry.name, hits > 0 || row.favorite, hits > 0, ink, right - x);
        let at = pos2(x, middle - galley.size().y / 2.0);
        if let Some(back) = back {
            let area = Rect::from_min_max(pos2(x - 2.0, rect.top() + 1.0), pos2(x + galley.size().x + 2.0, rect.bottom() - 1.0));
            painter.rect_filled(area, CornerRadius::same(2), back);
        }
        painter.galley(at, galley, ink);
    }

    fn badges(&self, ui: &Ui, icons: &mut Icons, row: &Row, hits: usize, at: egui::Pos2) {
        let key = &row.entry.key;
        let linked = row.entry.symlink && self.kind.symlink_icon;
        let own = if linked { Icon::Symlink } else { self.kind.icon };
        // Right to left, so that the document icons line up.
        let mut badges = vec![(own, FILE_ICON)];
        if !linked {
            if self.badges.views.contains(key) {
                badges.push((Icon::Views, 12.0));
            }
            if self.badges.notes.contains(key) {
                badges.push((Icon::Note, 13.0));
            } else if self.badges.highlights.contains(key) {
                badges.push((Icon::Marker, 13.0));
            }
            if self.badges.cached.contains(key) {
                badges.push((Icon::Cached, 12.0));
            }
        }
        let mut x = at.x + BADGES;
        for (icon, size) in badges {
            x -= size;
            icons.paint(ui.painter(), icon, pos2(x, at.y - size / 2.0), size);
            x -= 2.0;
        }
        if hits > 0 {
            let pill = Rect::from_center_size(pos2(x - 7.0, at.y), vec2(14.0, 13.0));
            let ink = Color32::from_rgb(0x11, 0x11, 0x11);
            ui.painter().rect_filled(pill, CornerRadius::same(4), Color32::from_rgb(0xf7, 0xe2, 0x7a));
            ui.painter().text(pill.center(), Align2::CENTER_CENTER, count_text(hits), narrow(11.0), ink);
        }
    }

    fn folder(&mut self, ui: &Ui, icons: &mut Icons, row: &Row, rect: Rect, x: f32, plain: Color32) {
        let painter = ui.painter();
        let middle = rect.center().y;
        let scope = row.entry.key == self.scope;
        let hits = self.matches.folders.get(&row.entry.path).copied().unwrap_or(0);
        let ink = match hits {
            0 if scope && ui.visuals().dark_mode => Color32::from_rgb(0x7f, 0xdf, 0xe8),
            0 if scope => Color32::from_rgb(0x06, 0x66, 0x78),
            0 => plain,
            _ => Color32::from_rgb(0xd7, 0x92, 0x32),
        };
        let shape = Rect::from_center_size(pos2(x + 8.0, middle), vec2(14.0, 10.0));
        let paper = Color32::from_rgb(0x8f, 0xa6, 0xc4);
        let tab = Rect::from_min_size(shape.min - vec2(0.0, 2.0), vec2(6.0, 4.0));
        painter.rect_filled(tab, CornerRadius::same(1), paper);
        painter.rect_filled(shape, CornerRadius::same(2), paper);
        if row.entry.symlink {
            icons.paint(painter, Icon::Symlink, pos2(x + 6.0, middle - 2.0), 9.0);
        }
        let x = x + 21.0;
        let sort = sort_rect(rect);
        let mut room = sort.left() - 6.0 - x;
        let text = count_text(hits);
        let height = 15.0_f32;
        let width = if hits > 0 { painter.layout_no_wrap(text.clone(), narrow(13.0), ink).size().x + 12.0 } else { 0.0 };
        if hits > 0 {
            room -= width + 8.0;
        }
        if row.favorite {
            room -= STAR;
        }
        let galley = elided(ui, &row.entry.name, scope || row.favorite, false, ink, room);
        let mut end = x + galley.size().x;
        painter.galley(pos2(x, middle - galley.size().y / 2.0), galley, ink);
        if row.favorite {
            let gold = if ui.visuals().dark_mode { Color32::from_rgb(0xf5, 0xc5, 0x42) } else { Color32::from_rgb(0xb0, 0x74, 0x00) };
            painter.text(pos2(end + 4.0, middle), Align2::LEFT_CENTER, "★", FontId::proportional(13.0), gold);
            end += STAR;
        }
        if hits > 0 {
            let pill = Rect::from_min_size(pos2(end + 8.0, middle - height / 2.0), vec2(width, height));
            painter.rect_filled(pill, CornerRadius::same(4), Color32::from_rgb(0xf3, 0xc5, 0x6b));
            painter.text(pill.center(), Align2::CENTER_CENTER, text, narrow(13.0), Color32::from_rgb(0x11, 0x11, 0x11));
        }
        let icon = if self.descending(&row.entry.path) { Icon::SortDescending } else { Icon::SortAscending };
        icons.paint(painter, icon, sort.min, sort.width());
    }

    fn pointer(&mut self, ui: &Ui, id: egui::Id, response: &egui::Response, area: Rect, events: &mut Vec<Event>) {
        let Some(at) = response.hover_pos() else { return };
        let index = ((at.y - area.top()) / ROW) as usize;
        let Some(row) = self.rows.get(index).cloned() else {
            if ui.input(|i| i.pointer.button_pressed(PointerButton::Secondary)) {
                self.menu = None;
            }
            return;
        };
        let rect = Rect::from_min_size(pos2(area.left(), area.top() + index as f32 * ROW), vec2(area.width(), ROW));
        let path = row.entry.path.clone();
        if row.dir && sort_rect(rect).contains(at) {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let (primary, secondary, modifiers) = ui.input(|i| {
            let pressed = |button| i.pointer.button_pressed(button);
            (pressed(PointerButton::Primary), pressed(PointerButton::Secondary), i.modifiers)
        });
        if primary || secondary {
            ui.memory_mut(|m| m.request_focus(id));
        }
        if secondary {
            if !self.selected.contains(&path) {
                self.select(Some(&path));
                events.push(Event::Current(Some(path.clone())));
            } else {
                self.current = Some(path.clone());
            }
            self.menu = Some(path);
            return;
        }
        if primary {
            let arrow = rect.left() + 4.0 + row.depth as f32 * INDENT;
            if row.dir && sort_rect(rect).contains(at) {
                let sorted = store::toggle_folder_sort(self.kind.app, &path);
                let value = sorted.unwrap_or_else(|_| !self.sorts.get(&path).copied().unwrap_or(false));
                self.sorts.insert(path, value);
                self.dirty = true;
            } else if row.dir && (arrow..arrow + INDENT).contains(&at.x) {
                self.toggle(&path, events);
            } else {
                self.click(&path, modifiers, events);
            }
        } else if response.double_clicked() && row.dir && !sort_rect(rect).contains(at) {
            self.toggle(&path, events);
        }
    }

    fn click(&mut self, path: &Path, modifiers: Modifiers, events: &mut Vec<Event>) {
        let before = self.current.clone();
        if modifiers.command {
            if !self.selected.remove(path) {
                self.selected.insert(path.to_path_buf());
            }
            self.current = Some(path.to_path_buf());
            self.range_start = self.current.clone();
        } else if modifiers.shift {
            self.select_range(path);
        } else {
            self.select(Some(path));
        }
        if self.current != before {
            events.push(Event::Current(self.current.clone()));
        }
    }

    fn select_range(&mut self, path: &Path) {
        let find = |p: &Path| self.rows.iter().position(|r| r.entry.path == p);
        let start = self.range_start.as_deref().and_then(find);
        let (Some(a), Some(b)) = (start, find(path)) else { return self.select(Some(path)) };
        self.selected = self.rows[a.min(b)..=a.max(b)].iter().map(|r| r.entry.path.clone()).collect();
        self.current = Some(path.to_path_buf());
    }

    /// Handle the keyboard; returns a row to scroll to.
    fn keys(&mut self, ui: &Ui, id: egui::Id, events: &mut Vec<Event>) -> Option<(usize, bool)> {
        let filter = egui::EventFilter { tab: false, horizontal_arrows: true, vertical_arrows: true, escape: false };
        ui.memory_mut(|m| m.set_focus_lock_filter(id, filter));
        if self.rows.is_empty() {
            return None;
        }
        let at = self.current.as_ref().and_then(|c| self.rows.iter().position(|r| r.entry.path == *c));
        let last = self.rows.len() - 1;
        let page = ((ui.available_height() / ROW) as usize).max(2) - 1;
        let (mut to, mut open, mut typed, mut shift) = (None, None, String::new(), false);
        ui.input_mut(|i| {
            shift = i.modifiers.shift;
            let keep = if shift { Modifiers::SHIFT } else { Modifiers::NONE };
            let mut pressed = |key| i.consume_key(keep, key);
            if pressed(Key::ArrowDown) {
                to = Some(at.map_or(0, |a| (a + 1).min(last)));
            } else if pressed(Key::ArrowUp) {
                to = Some(at.map_or(0, |a| a.saturating_sub(1)));
            } else if pressed(Key::PageDown) {
                to = Some((at.unwrap_or(0) + page).min(last));
            } else if pressed(Key::PageUp) {
                to = Some(at.unwrap_or(0).saturating_sub(page));
            } else if pressed(Key::Home) {
                to = Some(0);
            } else if pressed(Key::End) {
                to = Some(last);
            } else if pressed(Key::ArrowRight) {
                open = Some(true);
            } else if pressed(Key::ArrowLeft) {
                open = Some(false);
            }
            for event in &i.events {
                if let egui::Event::Text(text) = event {
                    typed.push_str(text);
                }
            }
        });
        if let (Some(open), Some(at)) = (open, at) {
            let row = self.rows[at].clone();
            let is_open = self.expanded.contains(&row.entry.path);
            if row.dir && open != is_open {
                let current = self.current.clone();
                self.toggle(&row.entry.path, events);
                if !open {
                    // The keyboard closes a folder without leaving it.
                    self.select(current.as_deref());
                    events.retain(|e| !matches!(e, Event::Current(_)));
                }
            } else if open {
                to = Some((at + 1).min(last)).filter(|_| row.dir);
            } else {
                to = self.rows[..at].iter().rposition(|r| r.depth < row.depth);
            }
        }
        if !typed.is_empty() {
            let now = Instant::now();
            if self.typed.1.is_none_or(|t| now.duration_since(t).as_millis() > 900) {
                self.typed.0.clear();
            }
            self.typed.1 = Some(now);
            self.typed.0.push_str(&casefold(&typed));
            let start = at.map_or(0, |a| a + usize::from(self.typed.0.chars().count() == 1));
            let rows = (0..self.rows.len()).map(|n| (start + n) % self.rows.len());
            to = rows.into_iter().find(|n| casefold(&self.rows[*n].entry.name).starts_with(&self.typed.0));
        }
        let to = to?;
        let path = self.rows[to].entry.path.clone();
        if self.current.as_ref() != Some(&path) {
            if shift { self.select_range(&path) } else { self.select(Some(&path)) }
            events.push(Event::Current(Some(path)));
        }
        Some((to, false))
    }
}

fn subfolders(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    entries.filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).map(|e| e.path()).collect()
}

/// Links to documents directly inside a folder.
fn linked_files(folder: &Path, extension: &str) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let links = entries.filter(|e| e.file_type().is_ok_and(|t| t.is_symlink())).map(|e| e.path());
    links.filter(|p| has_extension(p, extension) && p.is_file()).collect()
}

fn sort_rect(row: Rect) -> Rect {
    Rect::from_min_size(pos2(row.right() - 19.0, row.center().y - 8.0), Vec2::splat(16.0))
}

fn elided(ui: &Ui, text: &str, bold: bool, italic: bool, ink: Color32, width: f32) -> Arc<Galley> {
    let mut job = LayoutJob::simple_singleline(text.to_owned(), FontId::new(13.0, family(bold, italic)), ink);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(8.0));
    ui.painter().layout_job(job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn favourites_come_first_in_the_order_of_the_folder() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        for name in ["d1", "d2", "d3"] {
            std::fs::create_dir(root.join(name)).unwrap();
        }
        for name in ["a.md", "b.md", "c.md", "d.md", "d3/x.md", "d3/y.md"] {
            std::fs::write(root.join(name), "").unwrap();
        }
        let kind = Kind { app: "mdexplore", extension: "md", icon: Icon::Markdown, symlink_icon: false };
        let mut tree = Tree::new(kind, &root);
        tree.favorites = Favorites::at(Some(root.join("list.json")));
        tree.expand_to(&root.join("d3"));
        let names = |tree: &mut Tree| {
            tree.update();
            let name = |r: &Row| format!("{}{}", r.entry.name, if r.favorite { "*" } else { "" });
            tree.rows.iter().map(name).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(names(&mut tree), "d1 d2 d3 x.md y.md a.md b.md c.md d.md");
        for name in ["d3", "b.md", "c.md", "d3/y.md"] {
            assert_eq!(tree.set_favorite(&root.join(name), true).unwrap(), 1);
        }
        assert_eq!(names(&mut tree), "d3* y.md* x.md b.md* c.md* d1 d2 a.md d.md");
        tree.sorts.insert(root.clone(), true);
        tree.dirty = true;
        assert_eq!(names(&mut tree), "d3* y.md* x.md c.md* b.md* d1 d2 d.md a.md");

        // All selected rows change together.
        tree.selected = [root.join("d3"), root.join("c.md")].into();
        assert_eq!(tree.set_favorite(&root.join("c.md"), false).unwrap(), 2);
        assert_eq!(names(&mut tree), "b.md* d1 d2 d3 y.md* x.md d.md c.md a.md");
    }
}
