//! Drives the whole window without a screen.
use super::*;
use eframe::{App as _, egui};
use egui_kittest::{Harness, kittest::Queryable};
use std::{collections::BTreeSet, fs};

type Window = Harness<'static, App>;

/// Keep the user's settings out of the tests.
fn private_home() {
    static HOME: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    HOME.get_or_init(|| {
        let folder = tempfile::tempdir().unwrap();
        // SAFETY: runs once, before any window of this test program exists.
        unsafe { std::env::set_var("HOME", folder.path()) };
        unsafe { std::env::set_var("XDG_CACHE_HOME", folder.path().join("cache")) };
        unsafe { std::env::set_var("GTK_THEME", "Adwaita") };
        folder
    });
}

/// A PDF file with one page of text.
fn pdf(text: &str) -> Vec<u8> {
    let content = format!("BT /F 12 Tf 72 720 Td ({text}) Tj ET");
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_owned(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".into(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F 5 0 R>>>>>>".into(),
        format!("<</Length {}>>stream\n{content}\nendstream", content.len()),
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica/Encoding/WinAnsiEncoding>>".into(),
    ];
    let (mut file, mut table) = (String::from("%PDF-1.4\n"), String::from("0000000000 65535 f \n"));
    for (index, object) in objects.iter().enumerate() {
        table += &format!("{:010} 00000 n \n", file.len());
        file += &format!("{} 0 obj\n{object}\nendobj\n", index + 1);
    }
    let start = file.len();
    file += &format!("xref\n0 6\n{table}trailer\n<</Size 6/Root 1 0 R>>\nstartxref\n{start}\n%%EOF\n");
    file.into_bytes()
}

struct Place {
    _folder: tempfile::TempDir,
    root: PathBuf,
}

impl Place {
    /// Two folders with files of both kinds, and a state file that names them
    /// as the roots.
    fn new() -> Self {
        private_home();
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        for part in ["texts", "books"] {
            let sub = root.join(part).join("sub");
            fs::create_dir_all(&sub).unwrap();
            for (name, words) in [("one", "a red whale"), ("two", "a blue bird")] {
                fs::write(root.join(part).join(format!("{name}.md")), format!("# Title\n\n{words}\n")).unwrap();
                fs::write(root.join(part).join(format!("{name}.pdf")), pdf(words)).unwrap();
                fs::write(sub.join(format!("deep {name}.md")), format!("{words} and more\n")).unwrap();
                fs::write(sub.join(format!("deep {name}.pdf")), pdf(words)).unwrap();
            }
        }
        let place = Self { _folder: folder, root };
        let mode = |part: &str| ModeState { root: Some(place.path(part)), ..ModeState::default() };
        let state = State { markdown: mode("texts"), pdf: mode("books"), ..State::default() };
        state.save(&place.file()).unwrap();
        place
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn file(&self) -> PathBuf {
        self.path("state.cfg")
    }

    fn window_with(&self, start: Start) -> Window {
        let file = self.file();
        let builder = Harness::builder().with_size(egui::vec2(1600.0, 900.0)).with_step_dt(0.02);
        let mut window = builder.build_eframe(move |cc| App::new(&cc.egui_ctx, Some(file), start));
        window.step();
        window
    }

    fn window(&self) -> Window {
        self.window_with(Start::default())
    }

    /// The names of the files that match or are shown.
    fn names(&self, files: impl IntoIterator<Item = PathBuf>) -> BTreeSet<String> {
        files.into_iter().map(|p| p.strip_prefix(&self.root).unwrap().display().to_string()).collect()
    }

    fn shown(&self, window: &mut Window) -> BTreeSet<String> {
        let files = window.state_mut().shown().shell().tree.visible_files();
        self.names(files.into_iter().map(|(path, _)| path))
    }

    fn matches(&self, window: &mut Window) -> BTreeSet<String> {
        self.names(window.state_mut().shown().shell().tree.matches.files.keys().cloned())
    }
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

fn wait(window: &mut Window, what: &str, mut done: impl FnMut(&mut App) -> bool) {
    let start = Instant::now();
    while !done(window.state_mut()) {
        assert!(start.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(5));
        window.step();
    }
    window.step();
}

fn choose(window: &mut Window, mode: &str) {
    window.get_by_label(mode).click();
    window.step();
    window.step();
    assert_eq!(ModeName::TITLES[window.state().mode().index()], mode);
}

/// Type into the search field.
fn write(window: &mut Window, text: &str) {
    let field = window.get_by_role(egui::accesskit::Role::TextInput);
    field.focus();
    window.step();
    window.get_by_role(egui::accesskit::Role::TextInput).type_text(text);
    window.step();
    assert_eq!(window.state_mut().shown().shell().search, text);
}

fn close(mut window: Window) {
    window.state_mut().on_exit(None);
}

#[test]
fn each_mode_keeps_its_tree_document_and_search() {
    let place = Place::new();
    let mut window = place.window();
    assert_eq!(place.shown(&mut window), set(&["texts/one.md", "texts/two.md"]));
    window.state_mut().shown().go_to(&place.path("texts/sub/deep one.md"));
    window.state_mut().shown().shell().search_for("whale");
    let hits = set(&["texts/one.md", "texts/sub/deep one.md"]);
    wait(&mut window, "first search", |app| app.shown().shell().tree.matches.files.len() == 2);
    assert_eq!(place.matches(&mut window), hits);

    choose(&mut window, "PDF");
    let shell = window.state_mut().shown().shell();
    assert_eq!((shell.search.as_str(), shell.query.is_some()), ("", false));
    assert_eq!(place.shown(&mut window), set(&["books/one.pdf", "books/two.pdf"]));
    window.state_mut().shown().shell().search_for("bird");
    wait(&mut window, "second search", |app| app.shown().shell().tree.matches.files.len() == 1);
    assert_eq!(place.matches(&mut window), set(&["books/two.pdf"]));

    for _ in 0..2 {
        choose(&mut window, "Markdown");
        assert_eq!(place.matches(&mut window), hits, "no new search is needed");
        assert_eq!(window.state().slots[0].app.as_ref().unwrap().document(), Some(&*place.path("texts/sub/deep one.md")));
        let shell = window.state_mut().shown().shell();
        assert_eq!((shell.search.as_str(), shell.query.is_some()), ("whale", true));
        assert_eq!((shell.root(), &shell.scope), (&*place.path("texts"), &place.path("texts/sub")));
        choose(&mut window, "PDF");
        assert_eq!(place.matches(&mut window), set(&["books/two.pdf"]));
        assert_eq!(window.state_mut().shown().shell().search, "bird");
    }
}

#[test]
fn each_mode_has_its_own_page_colours() {
    let place = Place::new();
    let mut window = place.window();
    window.ctx.set_theme(egui::Theme::Light);
    window.step();
    window.step();
    let is_dark = |window: &Window| window.query_by_label("Light").is_some();
    assert!(!is_dark(&window));
    window.get_by_label("Dark").click();
    window.step();
    window.step();
    assert!(is_dark(&window));
    choose(&mut window, "PDF");
    assert!(!is_dark(&window));
    choose(&mut window, "Markdown");
    assert!(is_dark(&window));
}

#[test]
fn both_modes_have_the_same_tree_width() {
    let place = Place::new();
    let mut window = place.window();
    let width = |window: &mut Window| window.state_mut().shown().shell().tree_width.unwrap().round();
    let before = width(&mut window);
    let drag = |window: &mut Window, from: f32, to: f32| {
        // The edge itself already belongs to the document.
        let (from, to) = (from - 2.0, to - 2.0);
        window.event(egui::Event::PointerMoved(egui::pos2(from, 500.0)));
        window.step();
        for (x, pressed) in [(from, true), (to, false)] {
            window.event(egui::Event::PointerMoved(egui::pos2(x, 500.0)));
            window.step();
            let button = egui::PointerButton::Primary;
            let (pos, modifiers) = (egui::pos2(x, 500.0), egui::Modifiers::NONE);
            window.event(egui::Event::PointerButton { pos, button, pressed, modifiers });
            window.step();
        }
    };
    drag(&mut window, before, before + 120.0);
    let wide = width(&mut window);
    assert!((wide - before - 120.0).abs() < 8.0, "{before} {wide}");
    choose(&mut window, "PDF");
    assert_eq!(width(&mut window), wide);
    drag(&mut window, wide, wide - 60.0);
    let narrow = width(&mut window);
    assert!((wide - narrow - 60.0).abs() < 8.0, "{wide} {narrow}");
    choose(&mut window, "Markdown");
    assert_eq!(width(&mut window), narrow);
    close(window);
    assert_eq!(width(&mut place.window()), narrow, "also after a restart");
}

#[test]
fn a_narrow_window_has_two_rows_of_buttons_in_both_modes() {
    let place = Place::new();
    let mut window = place.window();
    let mut look = |mode: &str, width: f32| {
        window.set_size(egui::vec2(width, 700.0));
        window.step();
        choose(&mut window, mode);
        window.step();
        let rect = |label: &str| window.get_by_label(label).rect();
        let (edit, copy) = (rect("Edit"), rect("Clipboard"));
        assert!(edit.right() < copy.left() || edit.bottom() <= copy.top() + 1.0, "{mode} {width}: {edit} {copy}");
        assert!(edit.right() <= width && copy.left() >= 0.0);
        copy.top() > edit.center().y
    };
    // The first two are the same mode, seen before and after the other one.
    for width in [1600.0, 1250.0, 1000.0, 720.0] {
        let rows = [look("PDF", width), look("Markdown", width), look("PDF", width)];
        assert_eq!(rows[1], rows[2], "{width}");
        assert_eq!(rows[1], width < 1300.0, "{width}");
    }
}

#[test]
fn everything_returns_after_a_restart() {
    let place = Place::new();
    let mut window = place.window();
    window.state_mut().shown().go_to(&place.path("texts/two.md"));
    window.state_mut().shown().shell().search_for("bird");
    wait(&mut window, "search", |app| app.shown().shell().tree.matches.files.len() == 1);
    choose(&mut window, "PDF");
    window.state_mut().shown().go_to(&place.path("books/sub/deep two.pdf"));
    window.state_mut().shown().shell().search_for("whale");
    wait(&mut window, "search", |app| app.shown().shell().tree.matches.files.len() == 2);
    window.state_mut().shown().shell().select_folder(&place.path("books/sub"));
    window.step();
    close(window);

    // The Markdown mode is not shown this time; it must not be forgotten.
    let mut window = place.window();
    assert_eq!(window.state().mode(), ModeName::Pdf);
    assert!(window.state().slots[0].app.is_none());
    wait(&mut window, "search", |app| app.shown().shell().tree.matches.files.len() == 2);
    assert_eq!(place.matches(&mut window), set(&["books/one.pdf", "books/sub/deep one.pdf"]));
    let app = window.state_mut().shown();
    assert_eq!(app.document(), Some(&*place.path("books/sub/deep two.pdf")));
    let shell = app.shell();
    assert_eq!((&shell.scope, shell.tree.current()), (&place.path("books/sub"), Some(&*place.path("books/sub"))));
    close(window);

    let mut window = place.window();
    choose(&mut window, "Markdown");
    wait(&mut window, "search", |app| app.shown().shell().tree.matches.files.len() == 1);
    assert_eq!(place.matches(&mut window), set(&["texts/two.md"]));
    let app = window.state_mut().shown();
    assert_eq!(app.document(), Some(&*place.path("texts/two.md")));
    assert_eq!(app.shell().search, "bird");
    assert_eq!(app.shell().tree.current(), Some(&*place.path("texts/two.md")));
}

#[test]
fn a_text_that_was_not_searched_for_only_returns() {
    let place = Place::new();
    let mut window = place.window();
    write(&mut window, "whale");
    assert!(window.state_mut().shown().shell().query.is_none(), "it starts some time after typing");
    choose(&mut window, "PDF");
    assert_eq!(window.state_mut().shown().shell().search, "");
    // Longer than the time after which a search starts.
    std::thread::sleep(Duration::from_millis(3200));
    window.step();
    window.step();
    choose(&mut window, "Markdown");
    let shell = window.state_mut().shown().shell();
    assert_eq!((shell.search.as_str(), shell.query.is_some()), ("whale", false));
    close(window);

    let mut window = place.window();
    std::thread::sleep(Duration::from_millis(100));
    window.step();
    let shell = window.state_mut().shown().shell();
    assert_eq!((shell.search.as_str(), shell.query.is_some()), ("whale", false));
    // The rest of the time after typing, or the Enter key, starts it.
    window.get_by_role(egui::accesskit::Role::TextInput).focus();
    window.step();
    window.key_press(egui::Key::Enter);
    window.step();
    wait(&mut window, "search", |app| app.shown().shell().tree.matches.files.len() == 1);
}

#[test]
fn an_active_search_ends_while_another_mode_is_shown() {
    let place = Place::new();
    let mut window = place.window();
    window.state_mut().shown().shell().search_for("whale");
    window.step();
    assert!(window.state_mut().shown().shell().query.is_some());
    choose(&mut window, "PDF");
    wait(&mut window, "search", |app| !app.slots[0].app.as_mut().unwrap().shell().finder.is_running());
    assert!(!window.state_mut().shown().shell().status().contains("Matched"), "that is about the other mode");
    choose(&mut window, "Markdown");
    assert_eq!(place.matches(&mut window), set(&["texts/one.md"]));
}

#[test]
fn a_dialog_keeps_the_mode() {
    let place = Place::new();
    let mut window = place.window();
    window.state_mut().shown().shell().message("Title", "Text");
    window.step();
    window.step();
    window.get_by_label("PDF").click();
    window.step();
    window.step();
    assert_eq!(window.state().mode(), ModeName::Markdown);
    window.get_by_label("OK").click();
    window.step();
    window.step();
    choose(&mut window, "PDF");
}

#[test]
fn starting_with_a_file_or_a_lost_folder() {
    let place = Place::new();
    let mut window = place.window();
    window.state_mut().shown().shell().search_for("whale");
    window.step();
    close(window);
    // A file on the command line opens its mode; the other one is unchanged.
    let start = Start {
        mode: Some(ModeName::Pdf),
        root: Some(place.path("texts")),
        document: Some(place.path("texts/two.pdf")),
    };
    let mut window = place.window_with(start);
    assert_eq!(window.state_mut().shown().document(), Some(&*place.path("texts/two.pdf")));
    assert_eq!(place.shown(&mut window), set(&["texts/one.pdf", "texts/two.pdf"]));
    choose(&mut window, "Markdown");
    assert_eq!(window.state_mut().shown().shell().search, "whale");
    close(window);

    fs::rename(place.path("texts"), place.path("gone")).unwrap();
    let mut window = place.window();
    let shell = window.state_mut().shown().shell();
    assert!(shell.root().is_dir());
    assert_eq!(shell.search, "whale");
}

#[test]
fn the_state_is_saved_without_closing_the_window() {
    let place = Place::new();
    let mut window = place.window();
    window.state_mut().shown().go_to(&place.path("texts/sub/deep two.md"));
    window.step();
    assert!(State::load(&place.file()).markdown.document.is_none());
    std::thread::sleep(SAVE_EVERY);
    window.step();
    let saved = State::load(&place.file()).markdown;
    assert_eq!(saved.document, Some(place.path("texts/sub/deep two.md")));
    assert_eq!((saved.open_folders, saved.document_selected), (vec![place.path("texts/sub")], true));
}
