//! The window: one of the two modes is shown, the other waits as it was left.
use crate::state::{ModeName, ModeState, State};
use eframe::egui::{Context, Id, Ui};
use mdexplore_rust::{
    store::Config,
    ui::shell::{Mode, Modes},
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const NAME: &str = "docexplore";
/// How often changes are looked for, to save them.
const SAVE_EVERY: Duration = Duration::from_secs(3);

struct Slot {
    name: ModeName,
    /// As of the last time the window was closed, until the mode is first shown.
    saved: ModeState,
    app: Option<Box<dyn Mode>>,
    /// What had the keyboard focus.
    focus: Option<Id>,
}

pub struct App {
    slots: [Slot; 2],
    active: usize,
    tree_width: Option<f32>,
    file: Option<PathBuf>,
    /// The state in the file, and when it was last compared.
    written: State,
    compared: Instant,
}

/// What to show instead of what was shown last.
#[derive(Default)]
pub struct Start {
    pub mode: Option<ModeName>,
    pub root: Option<PathBuf>,
    /// Inside the root.
    pub document: Option<PathBuf>,
}

impl App {
    /// `file` is where the state is kept.
    pub fn new(ctx: &Context, file: Option<PathBuf>, start: Start) -> Self {
        let state = file.as_deref().map(State::load).unwrap_or_default();
        let slot = |name: ModeName| {
            let saved = if name == ModeName::Pdf { &state.pdf } else { &state.markdown };
            Slot { name, saved: saved.clone(), app: None, focus: None }
        };
        let mut app = Self {
            slots: ModeName::ALL.map(slot),
            active: start.mode.unwrap_or(state.mode).index(),
            tree_width: state.tree_width,
            file,
            written: state,
            compared: Instant::now(),
        };
        if start.root.is_some() {
            app.slots[app.active].saved = ModeState { root: start.root, ..ModeState::default() };
        }
        app.open_mode(ctx);
        if let Some(document) = start.document {
            app.shown().go_to(&document);
        }
        app
    }

    pub fn mode(&self) -> ModeName {
        self.slots[self.active].name
    }

    /// The mode on screen.
    pub fn shown(&mut self) -> &mut dyn Mode {
        self.slots[self.active].app.as_deref_mut().expect("the shown mode is open")
    }

    /// Start the active mode where it was left.
    fn open_mode(&mut self, ctx: &Context) {
        let slot = &mut self.slots[self.active];
        let saved = slot.saved.clone();
        let root = saved.root.filter(|root| root.is_dir());
        let same_root = root.is_some();
        let root = root.or_else(|| {
            let config = mdexplore_rust::store::config_path(slot.name.program());
            config.map(|path| Config::load(&path)).unwrap_or_default().startup_root()
        });
        let root = root.unwrap_or_else(|| Path::new("/").into());
        let mut app: Box<dyn Mode> = match slot.name {
            ModeName::Markdown => Box::new(mdexplore_rust::app::App::new(ctx, &root)),
            ModeName::Pdf => Box::new(pdfexplore_rust::app::App::new(ctx, &root)),
        };
        let shell = app.shell();
        shell.window = NAME;
        shell.modes = Some(Modes { names: &ModeName::TITLES, current: self.active, chosen: None });
        shell.tree_width = self.tree_width;
        if same_root {
            let root = shell.root().to_path_buf();
            let inside = |path: &PathBuf| path.starts_with(&root) && *path != root;
            shell.tree.expand_all(saved.open_folders.into_iter().filter(|p| inside(p) && p.is_dir()).collect());
            let document = saved.document.filter(|path| path.is_file());
            if let Some(document) = &document {
                if saved.document_selected && inside(document) {
                    app.shell().select(document);
                }
                app.open(document);
            }
            if (!saved.document_selected || document.is_none())
                && let Some(scope) = saved.scope.filter(|p| inside(p) && p.is_dir())
            {
                app.shell().select_folder(&scope);
            }
        }
        if saved.search_active {
            app.shell().search_for(&saved.search);
        } else {
            app.shell().search = saved.search;
        }
        slot.app = Some(app);
    }

    /// Show another mode; this one stays as it is.
    pub fn switch(&mut self, ctx: &Context, mode: ModeName) {
        if mode == self.mode() {
            return;
        }
        let shell = self.shown().shell();
        shell.hide();
        let (tree_width, toolbar_width) = (shell.tree_width, shell.toolbar_width);
        self.tree_width = tree_width;
        self.active = mode.index();
        if self.slots[self.active].app.is_some() {
            self.shown().shell().show_again();
            if let Some(id) = self.slots[self.active].focus {
                ctx.memory_mut(|m| m.request_focus(id));
            }
        } else {
            self.open_mode(ctx);
        }
        // Both modes look alike, also in a window too narrow for one row of buttons.
        let shell = self.shown().shell();
        shell.toolbar_shared = toolbar_width;
        shell.toolbar_width = shell.toolbar_width.max(toolbar_width);
        self.save();
        ctx.request_repaint();
    }

    // ---- remembering ------------------------------------------------------

    fn state(&mut self) -> State {
        let states = self.slots.each_mut().map(|slot| match slot.app.as_deref_mut() {
            Some(app) => mode_state(app),
            None => slot.saved.clone(),
        });
        let [markdown, pdf] = states;
        let tree_width = self.shown().shell().tree_width.or(self.tree_width);
        State { mode: self.mode(), tree_width, markdown, pdf }
    }

    fn save(&mut self) {
        self.compared = Instant::now();
        let state = self.state();
        if let Some(file) = &self.file
            && state != self.written
        {
            if let Err(error) = state.save(file) {
                eprintln!("{NAME}: could not save {}: {error}", file.display());
            }
            self.written = state;
        }
    }
}

fn mode_state(app: &mut dyn Mode) -> ModeState {
    let document = app.document().map(Path::to_path_buf);
    let shell = app.shell();
    ModeState {
        root: Some(shell.root().to_path_buf()),
        scope: Some(shell.scope.clone()),
        open_folders: shell.tree.open_folders().split_off(1),
        document_selected: document.is_some() && shell.tree.current() == document.as_deref(),
        document,
        search: shell.search.clone(),
        search_active: shell.searching() && shell.query.is_some(),
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let active = self.active;
        let hidden = self.slots.iter_mut().enumerate().filter(|(index, _)| *index != active);
        let done: Vec<String> = hidden.filter_map(|(_, slot)| slot.app.as_mut()?.work_hidden(frame)).collect();
        for text in done {
            self.shown().shell().say(text, 4500);
        }
        if let Some(id) = ctx.memory(|m| m.focused()) {
            self.slots[active].focus = Some(id);
        }
        self.shown().ui(ui, frame);
        let chosen = self.shown().shell().modes.as_mut().and_then(|modes| modes.chosen.take());
        if let Some(index) = chosen {
            self.switch(&ctx, ModeName::ALL[index]);
        }
        match SAVE_EVERY.checked_sub(self.compared.elapsed()) {
            Some(rest) => ctx.request_repaint_after(rest),
            None => self.save(),
        }
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        self.save();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let Some(app) = &mut slot.app else { continue };
            if index != self.active {
                app.shell().show_again();
            }
            app.on_exit(gl);
        }
    }
}

#[cfg(test)]
#[path = "app_tests.rs"]
mod tests;
