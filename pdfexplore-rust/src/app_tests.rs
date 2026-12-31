//! Drives the whole window without a screen.
use super::*;
use crate::sample::Builder;
use egui_kittest::Harness;
use std::fs;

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

fn book(pages: usize, word: &str) -> Vec<u8> {
    let mut pdf = Builder::default();
    for n in 1..=pages {
        pdf.lines(&[&format!("Page {n} begins"), &format!("with {word} words"), "at the end"]);
    }
    pdf.finish()
}

fn folder(files: &[(&str, Vec<u8>)]) -> (tempfile::TempDir, PathBuf) {
    private_home();
    let folder = tempfile::tempdir().unwrap();
    let root = folder.path().canonicalize().unwrap();
    for (name, data) in files {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }
    (folder, root)
}

fn window(root: &Path) -> Window {
    let root = root.to_path_buf();
    let size = egui::vec2(1400.0, 900.0);
    Harness::builder().with_size(size).with_step_dt(0.02).build_eframe(move |cc| App::new(&cc.egui_ctx, &root))
}

fn wait(window: &mut Window, what: &str, done: impl Fn(&App) -> bool) {
    let start = Instant::now();
    while !done(window.state()) {
        assert!(start.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(5));
        window.step();
    }
    window.step();
}

fn show(window: &mut Window, path: &Path) {
    window.state_mut().go_to(path);
    wait(window, "document", |app| app.viewer.is_open() && !app.viewer.is_loading());
    window.step();
}

fn press(window: &mut Window, key: Key, modifiers: Modifiers) -> ViewState {
    window.key_press_modifiers(modifiers, key);
    window.step();
    window.step();
    window.state().viewer.state()
}

/// Mark text as if it had been selected with the mouse.
fn select(window: &mut Window, page: usize, text: &str) {
    // The text of a page out of sight is read when something is selected there.
    window.state_mut().viewer.select(page, 0..1);
    window.step();
    wait(window, "text", |app| app.viewer.text_of(page).is_some());
    let start = window.state().viewer.text_of(page).unwrap().find(text).unwrap();
    window.state_mut().viewer.select(page, start..start + text.len());
}

fn click(window: &mut Window, pos: egui::Pos2) {
    window.event(egui::Event::PointerMoved(pos));
    for pressed in [true, false] {
        window.event(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        window.step();
    }
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn plain_number_keys_choose_the_layout() {
    let (_keep, root) = folder(&[("a.pdf", book(30, "few"))]);
    let mut window = window(&root);
    press(&mut window, Key::Num7, Modifiers::COMMAND);
    assert_eq!(window.state().shell.status(), "Open a PDF before changing layout");
    show(&mut window, &root.join("a.pdf"));
    // With the focus inside the document, as after a click into it.
    let middle = window.state().viewer.rect().center();
    click(&mut window, middle);
    assert!(window.state().viewer.focused);
    let control = Modifiers::COMMAND;
    let status = |window: &Window| window.state().shell.status().to_owned();
    assert_eq!(press(&mut window, Key::Num7, control).pages, Pages::Six);
    assert!(status(&window).starts_with("Preview layout: 6-up rows (1-up zoom "));
    assert_eq!(press(&mut window, Key::Num8, control).pages, Pages::Three);
    assert_eq!(press(&mut window, Key::Num9, control).pages, Pages::Two);
    assert!(status(&window).starts_with("Preview layout: 2-up facing pages (1-up zoom "));
    for wrong in [control | Modifiers::SHIFT, control | Modifiers::ALT, Modifiers::SHIFT, Modifiers::NONE] {
        for key in [Key::Num7, Key::Num8, Key::Num9] {
            assert_eq!(press(&mut window, key, wrong).pages, Pages::Two, "{key:?} {wrong:?} must do nothing");
        }
    }
    assert_eq!(press(&mut window, Key::Num9, control).pages, Pages::Single);
    assert!(status(&window).starts_with("Preview layout: single page ("));
    assert_eq!(press(&mut window, Key::Num8, control).pages, Pages::Three);
    let state = press(&mut window, Key::Num0, control);
    assert_eq!((state.pages, state.scale), (Pages::Single, crate::state::Scale::PageWidth));
    assert_eq!(status(&window), "Preview zoom: page width");
}

#[test]
fn zoom_keys() {
    use crate::state::Scale;
    let (_keep, root) = folder(&[("a.pdf", book(3, "few"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    let (control, shifted) = (Modifiers::COMMAND, Modifiers::COMMAND | Modifiers::SHIFT);
    let before = window.state().viewer.percent();
    press(&mut window, Key::Equals, control);
    press(&mut window, Key::Plus, shifted);
    assert_eq!(window.state().viewer.percent(), before + 20);
    press(&mut window, Key::Minus, control);
    assert_eq!(window.state().shell.status(), format!("Preview zoom: {}%", before + 10));
    assert_eq!(press(&mut window, Key::Num0, shifted).scale, Scale::Number(1.0));
    assert_eq!(press(&mut window, Key::Num0, control).scale, Scale::PageWidth);
}

#[test]
fn highlights_and_notes_return_after_a_restart() {
    let (_keep, root) = folder(&[("a.pdf", book(4, "plain"))]);
    let file = root.join("a.pdf");
    let original = fs::read(&file).unwrap();
    let mut first = window(&root);
    show(&mut first, &file);
    select(&mut first, 1, "plain words");
    first.state_mut().highlight(true);
    assert_eq!(first.state().shell.status(), "Important highlight added");
    select(&mut first, 1, "begins");
    first.state_mut().new_note();
    first.step();
    let Some(Dialog::Note { place, size, .. }) = first.state_mut().dialog.take() else { panic!("no note dialog") };
    assert_eq!((place.page, place.text.as_str()), (2, "begins"));
    first.state_mut().save_note(None, place, "Remember".into(), size);
    assert_eq!(first.state().shell.status(), "Note added");
    let badges = &first.state().shell.tree.badges;
    assert!(badges.notes.contains(&file) && badges.highlights.contains(&file));
    drop(first);

    let mut second = window(&root);
    show(&mut second, &file);
    let viewer = &second.state().viewer;
    assert_eq!((viewer.highlights[0].text.as_str(), viewer.highlights[0].important), ("plain words", true));
    assert_eq!((viewer.notes[0].text.as_str(), viewer.notes[0].anchor.as_str()), ("Remember", "begins"));
    select(&mut second, 1, "words");
    second.state_mut().remove_highlight();
    assert_eq!(second.state().shell.status(), "Highlight removed");
    assert!(!root.join(".pdfexplore-highlighting.json").exists());
    let id = second.state().viewer.notes[0].id.clone();
    second.state_mut().delete_note(&id);
    assert!(!root.join(".pdfexplore-notes.json").exists());
    assert_eq!(fs::read(&file).unwrap(), original, "the PDF file is never changed");
}

#[test]
fn a_highlight_colours_the_paper_and_not_the_text() {
    use egui::{Color32, Shape};
    /// Colours of the pieces of the page, and of the plain areas, on screen.
    fn painted(window: &Window) -> (Vec<Color32>, Vec<Color32>) {
        let shapes = window.output().shapes.iter().filter_map(|s| if let Shape::Rect(r) = &s.shape { Some(r) } else { None });
        let (pieces, plain): (Vec<_>, Vec<_>) = shapes.partition(|r| r.brush.is_some());
        (pieces.iter().map(|r| r.fill).collect(), plain.iter().map(|r| r.fill).collect())
    }
    let (_keep, root) = folder(&[("a.pdf", book(1, "plain"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    wait(&mut window, "page", |app| !app.viewer.is_loading());
    for (important, tint, marker) in [
        (false, Color32::from_rgb(153, 222, 233), (0, 148, 173, 0.95)),
        (true, Color32::from_rgb(76, 237, 255), (0, 229, 255, 0.98)),
    ] {
        select(&mut window, 0, "plain words");
        window.state_mut().highlight(important);
        window.state_mut().viewer.clear_selection();
        let started = std::time::Instant::now();
        let mut seen = painted(&window);
        while !seen.0.contains(&tint) {
            assert!(started.elapsed().as_secs() < 20, "no page tinted {tint:?}: {seen:?}");
            std::thread::sleep(std::time::Duration::from_millis(5));
            window.step();
            seen = painted(&window);
        }
        // White paper times the tint is the tint; black text stays black.
        let (r, g, b, a) = marker;
        let marker = Color32::from_rgba_unmultiplied(r, g, b, (a * 255.0_f32).round() as u8);
        assert!(seen.1.contains(&marker), "no marker {marker:?}: {:?}", seen.1);
        // On dark pages the colour is added, so that light text stays light.
        window.state_mut().viewer.set_dark(true);
        window.step();
        let added = |c: &Color32| c.a() == 0 && *c != Color32::TRANSPARENT;
        assert!(painted(&window).1.iter().any(added));
        window.state_mut().viewer.set_dark(false);
        window.step();
    }
}

#[cfg(unix)]
#[test]
fn a_link_is_the_same_document_as_its_original() {
    let (_keep, books) = folder(&[("a.pdf", book(2, "plain")), ("b.pdf", book(1, "other"))]);
    let (_keep, topics) = folder(&[]);
    let (original, link) = (books.join("a.pdf"), topics.join("a.pdf"));
    std::os::unix::fs::symlink(&original, &link).unwrap();
    // Marks of a file nothing links to stay out of this window.
    fs::write(books.join(".pdfexplore-notes.json"), r#"{"files":{"b.pdf":[{"id":"n"}]}}"#).unwrap();

    let mut first = window(&topics);
    show(&mut first, &link);
    select(&mut first, 0, "plain");
    first.state_mut().highlight(false);
    first.state_mut().shell.tree.set_color(&link, Some("#abcdef")).unwrap();
    assert_eq!(read(&books.join(".pdfexplore-colors.json"))["files"], serde_json::json!({ "a.pdf": "#abcdef" }));
    assert!(read(&books.join(".pdfexplore-highlighting.json"))["files"]["a.pdf"].is_array());
    let beside: Vec<_> = fs::read_dir(&topics).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(beside, ["a.pdf"], "nothing is saved beside the link");
    drop(first);

    let mut second = window(&topics);
    wait(&mut second, "badges", |app| !app.shell.tree.badges.highlights.is_empty());
    let tree = &mut second.state_mut().shell.tree;
    assert!(tree.badges.highlights.contains(&original) && tree.badges.notes.is_empty());
    assert_eq!(tree.color(&link).as_deref(), Some("#abcdef"));
    assert_eq!(tree.files_with_color(&topics, "#ABCDEF"), [original.clone()]);
    show(&mut second, &link);
    assert_eq!(second.state().viewer.highlights.len(), 1);

    let mut third = window(&books);
    show(&mut third, &original);
    assert_eq!(third.state().viewer.highlights.len(), 1);
    third.state_mut().shell.tree.set_color(&original, Some("#123456")).unwrap();
    let tree = &mut second.state_mut().shell.tree;
    assert!(tree.watched().iter().any(|(folder, _)| *folder == books), "changes of the original are noticed");
    assert!(!tree.folders_changed(&[books.clone()]), "but its folder is not listed");
    assert_eq!(tree.color(&link).as_deref(), Some("#123456"));
    assert_eq!(tree.clear_colors(&topics, false), 1);
    assert!(!books.join(".pdfexplore-colors.json").exists() && tree.color(&link).is_none());
}

#[test]
fn a_highlight_that_cannot_be_saved_is_not_shown() {
    let (_keep, root) = folder(&[("a.pdf", book(2, "plain"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    select(&mut window, 0, "plain");
    // A folder in place of the file makes saving fail.
    fs::create_dir(root.join(".pdfexplore-highlighting.json")).unwrap();
    window.state_mut().highlight(false);
    assert_eq!(window.state().shell.status(), "Highlight could not be saved");
    assert!(window.state().viewer.highlights.is_empty());
}

#[test]
fn views_and_places_return() {
    let (_keep, root) = folder(&[("a.pdf", book(20, "few")), ("b.pdf", book(5, "few"))]);
    let mut first = window(&root);
    let (a, b) = (root.join("a.pdf"), root.join("b.pdf"));
    show(&mut first, &b);
    show(&mut first, &a);
    let file = root.join(".pdfexplore-views.json");
    assert!(!file.exists(), "nothing is written for a document at its beginning");
    let middle = first.state().viewer.rect().center();
    click(&mut first, middle);
    for _ in 0..6 {
        press(&mut first, Key::J, Modifiers::NONE);
    }
    first.state_mut().add_view();
    press(&mut first, Key::End, Modifiers::NONE);
    press(&mut first, Key::Num8, Modifiers::COMMAND);
    let id = first.state().session.active;
    first.state_mut().rename_tab(id, "The end");
    show(&mut first, &b);
    let saved = &read(&file)["files"]["a.pdf"];
    assert_eq!((&saved["tabs"][0]["state"]["page"], &saved["tabs"][0]["state"]["scale"]), (&7.into(), &"page-width".into()));
    assert_eq!((&saved["tabs"][1]["state"]["layout"], &saved["tabs"][1]["custom_label"]), (&"three-up".into(), &"The end".into()));
    assert!(first.state().shell.tree.badges.views.contains(&a));
    drop(first);

    let mut second = window(&root);
    show(&mut second, &a);
    let state = second.state().viewer.state();
    assert_eq!((state.pages, state.page_count), (Pages::Three, 20));
    assert!(state.page >= 19, "{state:?}");
    let first_tab = second.state().session.views[0].id;
    second.state_mut().tab_event(tabs::Event::Select(first_tab));
    second.step();
    let state = second.state().viewer.state();
    assert_eq!((state.pages, state.page), (Pages::Single, 7));
    // Back at the beginning with one view, nothing is left to remember.
    let other = second.state().session.views[1].id;
    second.state_mut().tab_event(tabs::Event::Close(other));
    let middle = second.state().viewer.rect().center();
    click(&mut second, middle);
    press(&mut second, Key::Home, Modifiers::NONE);
    for _ in 0..3 {
        press(&mut second, Key::ArrowUp, Modifiers::NONE);
    }
    show(&mut second, &b);
    assert!(!file.exists());
}

#[test]
fn labelled_tabs_return_to_their_beginning() {
    let (_keep, root) = folder(&[("a.pdf", book(20, "few"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    let middle = window.state().viewer.rect().center();
    click(&mut window, middle);
    for _ in 0..4 {
        press(&mut window, Key::J, Modifiers::NONE);
    }
    window.state_mut().capture();
    let id = window.state().session.active;
    window.state_mut().rename_tab(id, "Chapter");
    window.step();
    window.step();
    let before = window.state().viewer.state();
    assert_eq!(before.page, 5);
    press(&mut window, Key::End, Modifiers::NONE);
    window.state_mut().tab_event(tabs::Event::Home(id));
    window.step();
    window.step();
    let after = window.state().viewer.state();
    assert_eq!((after.page, after.scroll), (5, before.scroll));
    assert_eq!(window.state().shell.status(), "Returned tab to labeled beginning at page 5");
}

#[test]
fn searching_marks_files_and_hits() {
    let files = [("a.pdf", book(6, "apple")), ("b.pdf", book(3, "pear")), ("sub/c.pdf", book(2, "apple"))];
    let (_keep, root) = folder(&files);
    let mut window = window(&root);
    window.state_mut().shell.search_for("apple");
    wait(&mut window, "search", |app| app.shell.status().starts_with("Matched"));
    let matches = &window.state().shell.tree.matches.files;
    assert!(matches.contains_key(&root.join("a.pdf")) && matches.len() == 1, "only visible files are searched");
    assert!(window.state().shell.tree.badges.cached.contains(&root.join("b.pdf")));
    show(&mut window, &root.join("a.pdf"));
    wait(&mut window, "hits", |app| app.viewer.hit_count() == 6);
    show(&mut window, &root.join("b.pdf"));
    assert_eq!(window.state().viewer.hit_count(), 0);
    window.state_mut().shell.search_for("");
    window.step();
    assert!(window.state().shell.tree.matches.files.is_empty());
}

#[test]
fn changed_files_are_shown_again() {
    let (_keep, root) = folder(&[("a.pdf", book(5, "few"))]);
    let file = root.join("a.pdf");
    let mut window = window(&root);
    show(&mut window, &file);
    let middle = window.state().viewer.rect().center();
    click(&mut window, middle);
    press(&mut window, Key::J, Modifiers::NONE);
    fs::write(&file, book(8, "more")).unwrap();
    wait(&mut window, "new version", |app| app.viewer.page_count() == 8);
    assert_eq!(window.state().viewer.state().page, 2);
    assert_eq!(window.state().shell.status(), "Auto-refreshed preview: a.pdf (file changed on disk)");
    fs::remove_file(&file).unwrap();
    window.state_mut().refresh();
    window.step();
    assert!(!window.state().viewer.is_open());
    assert_eq!(window.state().shell.status(), "Directory view refreshed; preview file no longer exists");
}

#[test]
fn damaged_files_show_an_error_and_block_nothing() {
    let (_keep, root) = folder(&[("a.pdf", book(5, "few")), ("bad.pdf", b"%PDF-1.4 nonsense".to_vec())]);
    fs::write(root.join(".pdfexplore-views.json"), "{ broken").unwrap();
    fs::write(root.join(".pdfexplore-notes.json"), "[1, 2]").unwrap();
    let mut window = window(&root);
    window.state_mut().go_to(&root.join("bad.pdf"));
    wait(&mut window, "error", |app| app.viewer.error.is_some());
    show(&mut window, &root.join("a.pdf"));
    assert_eq!(window.state().viewer.page_count(), 5);
}

#[test]
fn copies_take_their_marks_along() {
    let (_keep, root) = folder(&[("a.pdf", book(5, "few")), ("to/x.pdf", book(1, "few"))]);
    let (file, target) = (root.join("a.pdf"), root.join("to"));
    let mut window = window(&root);
    show(&mut window, &file);
    select(&mut window, 0, "few");
    window.state_mut().highlight(false);
    window.state_mut().shell.tree.set_color(&file, Some("#f5d34f")).unwrap();
    window.state_mut().add_view();
    window.state_mut().copy_to(CopyJob { files: vec![file.clone()], color: None }, target.clone());
    wait(&mut window, "copy", |app| app.shell.status().starts_with("Copied"));
    let expected = format!("Copied 1 file(s) to {} (metadata: colors 1, views 1, highlights 1; failures 0)", target.display());
    assert_eq!(window.state().shell.status(), expected);
    assert_eq!(fs::read(target.join("a.pdf")).unwrap(), fs::read(&file).unwrap());
    assert_eq!(read(&target.join(".pdfexplore-colors.json"))["files"]["a.pdf"], "#f5d34f");
    assert_eq!(read(&target.join(".pdfexplore-highlighting.json"))["files"]["a.pdf"][0]["text"], "few");
}

#[test]
fn dark_pages_are_a_choice_for_the_whole_window() {
    let (_keep, root) = folder(&[("a.pdf", book(2, "few"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    use egui_kittest::kittest::Queryable;
    window.get_by_label("Dark").click();
    window.step();
    window.step();
    assert!(window.state().viewer.dark);
    assert_eq!(window.state().shell.status(), "Dark PDF mode enabled");
    assert!(window.query_by_label("Light").is_some());
}

#[test]
fn keys_reach_the_document_after_a_menu_and_a_dialog() {
    use egui_kittest::kittest::Queryable;
    let (_keep, root) = folder(&[("a.pdf", book(9, "few"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    select(&mut window, 0, "few words");
    let pos = window.state().viewer.rect().center();
    window.event(egui::Event::PointerMoved(pos));
    for pressed in [true, false] {
        let button = egui::PointerButton::Secondary;
        window.event(egui::Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE });
        window.step();
    }
    window.step();
    window.get_by_label("Add Note").click();
    for _ in 0..4 {
        window.step();
    }
    window.event(egui::Event::Text("nn".into()));
    window.step();
    let Some(Dialog::Note { text, .. }) = &window.state().dialog else { panic!("no note dialog") };
    assert_eq!(text, "nn", "the note has the focus while it is open");
    window.get_by_label("OK").click();
    for _ in 0..4 {
        window.step();
    }
    assert_eq!(window.state().viewer.notes[0].text, "nn");
    assert_eq!(press(&mut window, Key::N, Modifiers::NONE).page, 2);
}

#[test]
fn clicks_in_the_tree_open_documents() {
    let (_keep, root) = folder(&[("a.pdf", book(9, "few")), ("b.pdf", book(4, "few"))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.pdf"));
    for (y, pages) in [(80.0, 4), (58.0, 9), (80.0, 4)] {
        click(&mut window, egui::pos2(120.0, y));
        wait(&mut window, "clicked document", |app| app.viewer.page_count() == pages && !app.viewer.is_loading());
    }
}

#[test]
fn switching_before_a_document_has_loaded_keeps_its_place() {
    let (_keep, root) = folder(&[("a.pdf", book(20, "few")), ("b.pdf", book(4, "few"))]);
    let (a, b) = (root.join("a.pdf"), root.join("b.pdf"));
    let mut first = window(&root);
    show(&mut first, &a);
    first.state_mut().viewer.focus();
    first.step();
    for _ in 0..9 {
        press(&mut first, Key::J, Modifiers::NONE);
    }
    show(&mut first, &b);
    let saved = fs::read(root.join(".pdfexplore-views.json")).unwrap();
    drop(first);
    let mut second = window(&root);
    second.state_mut().go_to(&a);
    second.state_mut().go_to(&b);
    second.state_mut().go_to(&a);
    second.step();
    second.state_mut().go_to(&b);
    assert_eq!(fs::read(root.join(".pdfexplore-views.json")).unwrap(), saved);
    show(&mut second, &a);
    assert_eq!(second.state().viewer.state().page, 10);
}
