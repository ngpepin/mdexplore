//! Drives the whole window without a screen.
use super::*;
use crate::preview::MarkKind;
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
        unsafe { std::env::set_var("GTK_THEME", "Adwaita") };
        folder
    });
}

fn folder(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf) {
    private_home();
    let folder = tempfile::tempdir().unwrap();
    let root = folder.path().canonicalize().unwrap();
    for (name, text) in files {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }
    (folder, root)
}

fn window(root: &Path) -> Window {
    let root = root.to_path_buf();
    Harness::builder().with_size(egui::vec2(1400.0, 900.0)).build_eframe(move |cc| App::new(&cc.egui_ctx, &root))
}

fn wait(window: &mut Window, what: &str, done: impl Fn(&App) -> bool) {
    let start = std::time::Instant::now();
    while !done(window.state()) {
        assert!(start.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(5));
        window.step();
    }
    window.step();
}

fn show(window: &mut Window, path: &Path) {
    window.state_mut().go_to(path);
    ready(window, path);
}

fn ready(window: &mut Window, path: &Path) {
    wait(window, "document", |app| {
        app.preview.pending.is_none()
            && app.annotations.is_some()
            && app.preview.open.as_ref().is_some_and(|o| o.path == path)
    });
}

fn select(window: &mut Window, text: &str) {
    let app = window.state_mut();
    let start = app.preview.open.as_ref().unwrap().doc.text.raw.find(text).unwrap() as u32;
    app.preview.selection = Some((start, start + text.len() as u32));
}

fn marked(app: &App, kind: MarkKind) -> Vec<String> {
    let raw = &app.preview.open.as_ref().unwrap().doc.text.raw;
    let marks = app.preview.highlights.iter().filter(|h| h.kind == kind);
    marks.map(|h| raw[h.raw.start as usize..h.raw.end as usize].to_owned()).collect()
}

fn long_text() -> String {
    paragraphs(300)
}

fn paragraphs(count: usize) -> String {
    (1..=count).map(|n| format!("Paragraph number {n} of the text.\n\n")).collect()
}

#[test]
fn highlights_and_notes_return_after_a_restart() {
    let (_keep, root) = folder(&[("a.md", "# Title\n\nSome *plain* words to mark.\n")]);
    let file = root.join("a.md");
    let mut first = window(&root);
    show(&mut first, &file);
    select(&mut first, "plain words");
    first.state_mut().add_highlight(HighlightKind::Important);
    select(&mut first, "Title");
    first.state_mut().new_note();
    if let Some(Dialog::Note { text, .. }) = &mut first.state_mut().dialog {
        *text = "Remember".into();
    }
    first.step();
    let app = first.state_mut();
    let Some(Dialog::Note { range, text, size, .. }) = app.dialog.take() else { panic!("no note dialog") };
    app.annotations.as_mut().unwrap().add_note(&app.preview.open.as_ref().unwrap().doc, range, text, size);
    app.save_marks(true);
    assert!(app.shell.tree.badges.notes.contains(&file) && app.shell.tree.badges.highlights.contains(&file));
    drop(first);

    let mut second = window(&root);
    show(&mut second, &file);
    assert_eq!(marked(second.state(), MarkKind::Important), ["plain words"]);
    assert_eq!(marked(second.state(), MarkKind::Note), ["Title"]);
    select(&mut second, "words");
    second.state_mut().remove_highlight();
    assert!(marked(second.state(), MarkKind::Important).is_empty());
    assert!(!store::load_text_highlights(&root).contains_key("a.md"));
    assert_eq!(store::load_notes(&root)["a.md"][0].text, "Remember");
}

#[test]
fn page_layout_and_zoom_shortcuts() {
    let (_keep, root) = folder(&[("a.md", &long_text())]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    let mut press = |key: Key, modifiers: Modifiers| {
        window.key_press_modifiers(modifiers, key);
        window.step();
        let preview = &window.state().preview;
        (preview.columns, (preview.zoom * 100.0).round())
    };
    let shifted = Modifiers::COMMAND | Modifiers::SHIFT;
    assert_eq!(press(Key::Equals, Modifiers::COMMAND), (0, 110.0));
    assert_eq!(press(Key::Num9, Modifiers::COMMAND).0, 2);
    assert_eq!(press(Key::Num8, Modifiers::COMMAND).0, 3);
    assert_eq!(press(Key::Num7, shifted).0, 3, "only unshifted digits change the layout");
    assert_eq!(press(Key::Num7, Modifiers::COMMAND).0, 6);
    assert_eq!(press(Key::Num7, Modifiers::COMMAND), (0, 110.0), "the zoom from before returns");
    assert_eq!(press(Key::Minus, Modifiers::COMMAND), (0, 100.0));
    assert_eq!(press(Key::Num9, Modifiers::COMMAND).0, 2);
    assert_eq!(press(Key::Num0, Modifiers::COMMAND), (0, 100.0));
}

#[test]
fn keys_still_scroll_after_the_tab_bar_appears() {
    let (_keep, root) = folder(&[("a.md", &long_text())]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    let pos = egui::pos2(900.0, 500.0);
    window.event(egui::Event::PointerMoved(pos));
    for pressed in [true, false] {
        let button = egui::PointerButton::Primary;
        window.event(egui::Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE });
        window.step();
    }
    window.state_mut().add_view();
    window.step();
    window.step();
    window.key_press(Key::PageDown);
    window.step();
    window.step();
    assert!(window.state().preview.top_line() > 10);
}

#[test]
fn changing_the_layout_keeps_the_page_in_view() {
    let (_keep, root) = folder(&[("a.md", &paragraphs(3000))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    window.state_mut().preview.go_to(Position { scroll_y: 0.0, top_line: 3001 });
    window.step();
    window.step();
    let line = |window: &Window| i64::from(window.state().preview.top_line());
    assert!((line(&window) - 3001).abs() < 6, "{}", line(&window));
    // The middle page may move sideways in its row, but not to another row.
    let mut before = line(&window);
    for (key, pages) in [(Key::Num9, 2), (Key::Num7, 6), (Key::Num8, 3)] {
        window.key_press_modifiers(Modifiers::COMMAND, key);
        window.step();
        window.step();
        let after = i64::from(window.state().preview.centre_line().unwrap());
        assert!((after - before).abs() < pages * 70, "{key:?}: {before} to {after}");
        before = after;
    }
    window.key_press_modifiers(Modifiers::COMMAND, Key::Num8);
    window.step();
    window.step();
    assert_eq!(window.state().preview.columns, 0);
    assert!((line(&window) - before).abs() < 6, "{before} to {}", line(&window));
}

#[test]
fn views_and_layout_return_after_a_restart() {
    let (_keep, root) = folder(&[("a.md", &long_text()), ("b.md", "Other")]);
    let file = root.join("a.md");
    let mut first = window(&root);
    show(&mut first, &file);
    first.state_mut().preview.go_to(Position { scroll_y: 0.0, top_line: 201 });
    first.step();
    first.step();
    first.state_mut().add_view();
    first.state_mut().preview.go_to(Position { scroll_y: 0.0, top_line: 401 });
    first.step();
    first.step();
    let id = first.state().session.active;
    first.state_mut().capture();
    first.state_mut().rename_tab(id, "Later part");
    first.state_mut().preview.set_zoom(1.2);
    first.step();
    show(&mut first, &root.join("b.md"));
    assert!(!first.state().session.has_tabs());
    assert_eq!(first.state().preview.zoom, 1.0);
    first.state_mut().go_back();
    ready(&mut first, &file);
    assert_eq!(first.state().session.views.len(), 2);
    drop(first);

    let mut second = window(&root);
    show(&mut second, &file);
    second.step();
    let app = second.state();
    assert!(app.shell.tree.badges.views.contains(&file) || app.session.has_tabs());
    assert_eq!((app.session.views.len(), app.preview.zoom), (2, 1.2));
    assert_eq!(app.session.current().label.as_deref(), Some("Later part"));
    assert!((i64::from(app.preview.top_line()) - 401).abs() < 6, "{}", app.preview.top_line());
    assert_eq!(app.preview.dots.len(), 1);
    let other = app.session.views.iter().find(|v| v.id != app.session.active).unwrap().id;
    second.state_mut().tab_event(tabs::Event::Select(other));
    second.step();
    second.step();
    assert!((i64::from(second.state().preview.top_line()) - 201).abs() < 6);
}

#[test]
fn searched_text_is_kept_until_the_file_changes() {
    let (_keep, root) = folder(&[("a.md", "one ![x](data:image/png;base64,AAAA) two")]);
    let texts = Mutex::default();
    let file = root.join("a.md");
    let first = searched_text(&texts, &file).unwrap();
    assert_eq!(&*first, "one ![x]( ) two");
    assert!(Arc::ptr_eq(&first, &searched_text(&texts, &file).unwrap()));
    std::fs::write(&file, "three").unwrap();
    assert_eq!(&*searched_text(&texts, &file).unwrap(), "three");
    let kept = texts.lock().unwrap();
    assert_eq!((kept.files.len(), kept.size), (1, 5));
}

#[test]
fn a_place_inside_long_code_returns_after_a_restart() {
    let code: String = (0..600).map(|n| format!("line {n}\n")).collect();
    let (_keep, root) = folder(&[("a.md", &format!("Start\n\n```\n{code}```\n\nEnd\n")), ("b.md", "Other")]);
    let file = root.join("a.md");
    let mut first = window(&root);
    show(&mut first, &file);
    first.state_mut().preview.go_to(Position { scroll_y: 4000.0, top_line: 3 });
    first.step();
    first.step();
    let place = first.state().preview.position();
    assert_eq!((place.scroll_y, place.top_line), (4000.0, 3));
    show(&mut first, &root.join("b.md"));
    drop(first);
    let mut second = window(&root);
    show(&mut second, &file);
    second.step();
    second.step();
    assert_eq!(second.state().preview.position().scroll_y, 4000.0);
}

#[test]
fn links_open_documents_and_back_returns_once() {
    let (_keep, root) = folder(&[
        ("a.md", "[b](sub/b%20c.md#two) [out](../x.md)"),
        ("sub/b c.md", &format!("# One\n\n{}\n\n# Two\n\nEnd\n", long_text())),
    ]);
    let (first, second) = (root.join("a.md"), root.join("sub/b c.md"));
    let mut window = window(&root);
    show(&mut window, &first);
    window.state_mut().follow("sub/b%20c.md");
    ready(&mut window, &second);
    assert!(window.state().shell.tree.watched().iter().any(|(path, _)| *path == root.join("sub")));
    window.state_mut().follow("#two");
    window.step();
    window.step();
    assert!(window.state().preview.position().scroll_y > 1000.0);
    window.state_mut().go_back();
    ready(&mut window, &first);
    assert!(window.state().previous.is_none());
    window.state_mut().follow("nowhere.md");
    assert!(window.state().shell.status().starts_with("Linked file does not exist"));

    // A narrower root changes when the target is elsewhere.
    window.state_mut().set_root(&root.join("sub"));
    assert!(window.state().current.is_none());
    window.state_mut().go_to(&first);
    ready(&mut window, &first);
    assert_eq!(window.state().shell.root(), root);
}

#[cfg(unix)]
#[test]
fn a_symbolic_link_opens_its_target() {
    let (_keep, root) = folder(&[("sub/real.md", "Real")]);
    std::os::unix::fs::symlink(root.join("sub/real.md"), root.join("link.md")).unwrap();
    let mut window = window(&root);
    window.state_mut().go_to(&root.join("link.md"));
    ready(&mut window, &root.join("sub/real.md"));
    assert_eq!(window.state().current.as_ref().unwrap().path, root.join("sub/real.md"));
}

#[cfg(unix)]
#[test]
fn a_link_shares_its_colour_with_the_original() {
    let (_keep, root) = folder(&[("books/real.md", "Real"), ("topics/other.md", "Other")]);
    let (original, link) = (root.join("books/real.md"), root.join("topics/link.md"));
    std::os::unix::fs::symlink(&original, &link).unwrap();
    // An entry an older version saved beside the link.
    let old = root.join("topics/.mdexplore-colors.json");
    fs::write(&old, r##"{"files":{"link.md":"#111111","other.md":"#222222"}}"##).unwrap();
    let mut window = window(&root);
    let tree = &mut window.state_mut().shell.tree;
    assert_eq!(tree.color(&link).as_deref(), Some("#111111"));
    tree.set_color(&link, Some("#333333")).unwrap();
    assert_eq!((tree.color(&original), tree.color(&link)), (Some("#333333".into()), Some("#333333".into())));
    let saved = fs::read_to_string(&old).unwrap();
    assert!(saved.contains("other.md") && !saved.contains("link.md"), "{saved}");
    assert_eq!(tree.files_with_color(&root.join("topics"), "#333333"), [original.clone()]);
    tree.set_color(&original, None).unwrap();
    assert_eq!(tree.color(&link), None);
}

const FORM: &str = "# Form\n\nName <!-- mdform:field id=\"name\" -->____<!-- /mdform --> end\n\n\
<!-- mdform:check id=\"ok\" -->\n- [ ] Agreed\n<!-- /mdform -->\n\nKeep this.\n";

fn fields(app: &App) -> Vec<(String, FieldValue)> {
    let fields = &app.preview.open.as_ref().unwrap().doc.fields;
    fields.iter().map(|f| (f.id.clone(), f.value.clone())).collect()
}

#[test]
fn form_fields_change_only_their_region() {
    let (_keep, root) = folder(&[("a.md", FORM)]);
    let file = root.join("a.md");
    let mut window = window(&root);
    show(&mut window, &file);
    let check = fields(window.state()).iter().position(|(id, _)| id == "ok").unwrap() as u32;
    window.state_mut().edit_field(check);
    wait(&mut window, "checkbox", |app| fields(app)[check as usize].1 == FieldValue::Check(true));
    assert_eq!(fs::read_to_string(&file).unwrap(), FORM.replace("[ ]", "[x]"));
    assert_eq!(fs::read_to_string(root.join("a.preedit.md")).unwrap(), FORM);

    window.state_mut().edit_field(1 - check);
    let Some(Dialog::Field(dialog)) = &mut window.state_mut().dialog else { panic!("no field dialog") };
    dialog.text = "Ann | Bo".into();
    window.step();
    // While editing, other documents and closing have to wait.
    window.state_mut().go_to(&root.join("a.preedit.md"));
    assert_eq!(window.state().current.as_ref().unwrap().key, file);
    window.key_press(Key::Enter);
    window.step();
    wait(&mut window, "text field", |app| app.dialog.is_none() && fields(app)[1 - check as usize].1 != FieldValue::Text(String::new()));
    assert_eq!(fields(window.state())[1 - check as usize].1, FieldValue::Text("Ann | Bo".into()));
    assert!(fs::read_to_string(&file).unwrap().ends_with("Keep this.\n"));
}

#[test]
fn a_changed_file_is_not_overwritten_by_a_form() {
    let (_keep, root) = folder(&[("a.md", FORM)]);
    let file = root.join("a.md");
    let mut window = window(&root);
    show(&mut window, &file);
    let text = fields(window.state()).iter().position(|(id, _)| id == "name").unwrap() as u32;
    window.state_mut().edit_field(text);
    let Some(Dialog::Field(dialog)) = &mut window.state_mut().dialog else { panic!("no field dialog") };
    dialog.text = "Mine".into();
    window.step();
    let changed = format!("{FORM}\nAdded elsewhere.\n");
    fs::write(&file, &changed).unwrap();
    window.key_press(Key::Enter);
    window.step();
    wait(&mut window, "rejection", |app| matches!(&app.dialog, Some(Dialog::Field(d)) if d.failed));
    assert_eq!(fs::read_to_string(&file).unwrap(), changed);
    let Some(Dialog::Field(dialog)) = &window.state().dialog else { panic!("the draft is gone") };
    assert_eq!(dialog.text, "Mine");
    window.key_press(Key::Escape);
    window.step();
    wait(&mut window, "reload", |app| {
        app.dialog.is_none() && app.preview.open.as_ref().is_some_and(|o| o.doc.text.raw.contains("Added elsewhere"))
    });
}

#[test]
fn a_field_can_be_added_after_selected_text() {
    let (_keep, root) = folder(&[("a.md", "One two three.\n\n| A | B |\n|---|---|\n| x | y |\n")]);
    let file = root.join("a.md");
    let mut window = window(&root);
    show(&mut window, &file);
    for (text, kind, column) in [("two", InsertKind::Field, false), ("x", InsertKind::Check, true)] {
        select(&mut window, text);
        let app = window.state_mut();
        let (range, count) = (app.preview.selected().unwrap(), fields(app).len());
        let doc = app.preview.open.as_ref().unwrap().doc.clone();
        let point = insertion_selection(&doc, range.start as usize..range.end as usize).unwrap();
        app.new_field(kind, column, point);
        window.step();
        window.key_press(Key::Enter);
        window.step();
        wait(&mut window, "insertion", |app| app.dialog.is_none() && fields(app).len() == count + 1);
    }
    let text = fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("One two <!-- mdform:field") && text.contains("<!-- /mdform --> three."), "{text}");
    let row = text.lines().find(|l| l.contains("mdform:check")).unwrap();
    assert!(row.starts_with("| x") && row.ends_with("| y |"), "{text}");
}

#[test]
fn searching_marks_files_and_text() {
    let (_keep, root) = folder(&[
        ("a.md", "apple pie and apple juice"),
        ("b.md", "banana"),
        ("sub/c.md", "apple"),
    ]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    window.state_mut().shell.search_for("apple");
    wait(&mut window, "search", |app| !app.preview.hits.is_empty());
    let files = |window: &Window| window.state().shell.tree.matches.files.len();
    assert_eq!((files(&window), window.state().preview.hits.len()), (1, 2));
    // Folders opened later take part.
    window.state_mut().shell.tree.expand_to(&root.join("sub"));
    wait(&mut window, "second search", |app| app.shell.tree.matches.files.len() == 2);
    window.state_mut().shell.search_for("");
    wait(&mut window, "cleared", |app| app.preview.hits.is_empty());
    assert_eq!(files(&window), 0);
}

#[test]
fn copies_carry_colors_views_and_highlights() {
    let (_keep, root) = folder(&[("a.md", "Mark ![x](p.png) this text"), ("p.png", "picture"), ("to/old.md", "")]);
    let (file, target) = (root.join("a.md"), root.join("to"));
    let mut window = window(&root);
    show(&mut window, &file);
    select(&mut window, "this");
    window.state_mut().add_highlight(HighlightKind::Normal);
    window.state_mut().add_view();
    window.state_mut().shell.tree.set_color(&file, Some("#f5d34f")).unwrap();
    window.state_mut().shell.config.copy_base64_images_enabled = true;
    let job = CopyJob { files: vec![file.clone()], color: None };
    window.state_mut().run_copy(job, Some(target.clone()));
    wait(&mut window, "copy", |app| app.shell.status().starts_with("Copied 1 file(s)"));
    let status = window.state().shell.status().to_owned();
    assert!(status.ends_with("(metadata: colors 1, views 1, highlights 1; failures 0; BASE64 images embedded 1)"), "{status}");
    assert!(fs::read_to_string(target.join("a.md")).unwrap().contains("](data:"));
    assert_eq!(fs::read_to_string(&file).unwrap(), "Mark ![x](p.png) this text");
    assert_eq!(store::load_colors("mdexplore", &target)["a.md"], "#f5d34f");
    assert!(store::load_text_highlights(&target).contains_key("a.md"));
    assert!(store::session_has_multiple_views(&store::load_view_sessions(&target)["a.md"]));
}

#[test]
fn a_file_changed_by_another_program_is_shown_again() {
    let (_keep, root) = folder(&[("a.md", "Before")]);
    let file = root.join("a.md");
    let mut window = window(&root);
    show(&mut window, &file);
    fs::write(&file, "After the change").unwrap();
    wait(&mut window, "refresh", |app| app.preview.open.as_ref().is_some_and(|o| o.doc.text.raw.contains("After")));
}

#[test]
fn a_removed_file_closes_on_refresh() {
    let (_keep, root) = folder(&[("a.md", "Text")]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    fs::remove_file(root.join("a.md")).unwrap();
    window.key_press(Key::F5);
    window.step();
    assert!(window.state().current.is_none());
    assert_eq!(window.state().shell.status(), "Directory view refreshed; preview file no longer exists");
}

#[test]
fn a_pdf_is_written_beside_the_document() {
    let (_keep, root) = folder(&[("a.md", "# Title\n\nText\n")]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    window.state_mut().export();
    assert!(window.state().exporting);
    wait(&mut window, "export", |app| !app.exporting);
    assert!(fs::read(root.join("a.pdf")).unwrap().starts_with(b"%PDF"));
    assert!(window.state().shell.status().starts_with("Exported PDF: "));
}

#[test]
fn keys_reach_the_document_after_a_menu_and_a_dialog() {
    use egui_kittest::kittest::Queryable;
    let (_keep, root) = folder(&[("a.md", &long_text())]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    window.state_mut().preview.select_all();
    right_click(&mut window, egui::pos2(900.0, 500.0));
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
    window.key_press(Key::PageDown);
    window.step();
    window.step();
    assert!(window.state().preview.top_line() > 10);
}

fn right_click(window: &mut Window, pos: egui::Pos2) {
    window.event(egui::Event::PointerMoved(pos));
    for pressed in [true, false] {
        let button = egui::PointerButton::Secondary;
        window.event(egui::Event::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE });
        window.step();
    }
    window.step();
}

#[test]
fn a_diagram_can_be_drawn_with_the_other_renderer() {
    use crate::media::{Drawer, Loaded};
    use egui_kittest::kittest::Queryable;
    // The official Mermaid refuses these brackets, mmdr does not.
    let text = "```mermaid\nflowchart TD\n A[one (two)] --> B\n B --> C\n C --> D\n```\n\n```mermaid\nflowchart LR\n A --> B\n```\n";
    let (_keep, root) = folder(&[("a.md", text)]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    wait(&mut window, "diagrams", |app| !app.preview.is_loading());
    let drawn = |app: &App, index: usize| app.preview.media_source(index).is_some_and(|(_, m)| !matches!(m, Loaded::Failed(_)));
    let drawers = |app: &App| [0, 1].map(|index| app.preview.drawer(index).unwrap());
    assert_eq!(drawers(window.state()), [Drawer::Official; 2]);
    assert!(!drawn(window.state(), 0) && drawn(window.state(), 1));

    right_click(&mut window, egui::pos2(900.0, 190.0));
    window.get_by_label("Draw with mmdr").click();
    window.step();
    window.step();
    wait(&mut window, "mmdr", |app| drawn(app, 0));
    assert_eq!(drawers(window.state()), [Drawer::Mmdr, Drawer::Official]);
    window.state_mut().preview.switch_drawer(0);
    window.step();
    assert!(!drawn(window.state(), 0), "the earlier result is still known");
}

#[test]
fn pages_can_be_dark_in_a_light_window() {
    use crate::media::Loaded;
    use egui_kittest::kittest::Queryable;
    /// Whether the diagram is the dark one, and the name of the picture on screen.
    fn diagram(window: &Window) -> (Option<bool>, Vec<String>) {
        let Some((source, loaded)) = window.state().preview.media_source(0) else { return (None, Vec::new()) };
        let dark = if let Loaded::Vector { svg, .. } = loaded { Some(svg.contains("#1e293b")) } else { None };
        let key = source.key();
        let textures = window.ctx.tex_manager();
        let textures = textures.read();
        let shapes = window.output().shapes.iter();
        let meshes = shapes.filter_map(|s| if let egui::Shape::Mesh(mesh) = &s.shape { Some(mesh) } else { None });
        let names = meshes.filter_map(|mesh| Some(textures.meta(mesh.texture_id)?.name.clone()));
        (dark, names.filter(|name| name.starts_with(&key)).collect())
    }
    let (_keep, root) = folder(&[("a.md", "```mermaid\nflowchart LR\n A --> B\n```\n"), ("b.md", "Text\n")]);
    let mut window = window(&root);
    window.ctx.set_theme(egui::Theme::Light);
    window.step();
    show(&mut window, &root.join("a.md"));
    wait(&mut window, "diagram", |app| !app.preview.is_loading());
    let start = std::time::Instant::now();
    while diagram(&window).1.is_empty() {
        assert!(start.elapsed().as_secs() < 20, "no picture of the diagram");
        std::thread::sleep(Duration::from_millis(5));
        window.step();
    }
    let light = diagram(&window);
    assert_eq!(light.0, Some(false));

    window.get_by_label("Dark").click();
    window.step();
    window.step();
    assert!(window.state().preview.theme.is_dark());
    assert_eq!(window.state().shell.status(), "Dark Markdown pages");
    assert!(window.ctx.theme() == egui::Theme::Light, "only the pages change");
    // The light picture stays until the dark one is there, under its own name.
    let start = std::time::Instant::now();
    loop {
        let (dark, names) = diagram(&window);
        assert_eq!(names.iter().any(|name| light.1.contains(name)), dark == Some(false), "{names:?}");
        if dark == Some(true) && !names.is_empty() {
            break;
        }
        assert!(start.elapsed().as_secs() < 20, "no dark diagram");
        std::thread::sleep(Duration::from_millis(5));
        window.step();
    }
    show(&mut window, &root.join("b.md"));
    assert!(window.state().preview.theme.is_dark(), "for every document");

    window.get_by_label("Light").click();
    window.step();
    window.step();
    assert!(!window.state().preview.theme.is_dark());
    assert!(window.state().pages.is_none(), "follows the desktop again");
}

#[test]
fn a_second_row_of_buttons_is_never_cut_off() {
    use egui_kittest::kittest::Queryable;
    let (_keep, root) = folder(&[("a.md", "Text\n")]);
    let mut window = window(&root);
    for width in [1000.0, 1700.0, 1000.0] {
        window.set_size(egui::vec2(width, 700.0));
        // Only as many frames as the window asks for.
        for _ in 0..50 {
            window.step();
            if !window.ctx.has_requested_repaint() {
                break;
            }
        }
        let row = window.get_by_label("Clipboard").rect();
        assert_eq!(row.top() > window.get_by_label("Edit").rect().center().y, width < 1300.0);
        let shapes = &window.output().shapes;
        let clip = shapes.iter().find(|s| s.shape.visual_bounding_rect().intersects(row.shrink(4.0)) && matches!(s.shape, egui::Shape::Text(_)));
        let clip = clip.expect("text of the label").clip_rect;
        assert!(clip.bottom() >= row.bottom(), "{width}: {row} in {clip}");
    }
}

#[test]
fn newer_renderers_are_offered() {
    use crate::renderers::{Part, Update};
    use egui_kittest::kittest::Queryable;
    let (_keep, root) = folder(&[("a.md", "Text\n")]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    let offer = |window: &mut Window| {
        let updates = vec![Update::sample(Part::Mermaid, "99.0.0"), Update::sample(Part::PlantUml, "99.0.0")];
        window.state_mut().upgrades.offer(updates);
        window.step();
        window.step();
    };
    offer(&mut window);
    assert!(window.query_by_label("mmdr").is_none());
    window.get_by_label("PlantUML").click();
    window.step();
    window.get_by_label("Upgrade").click();
    window.step();
    window.step();
    assert_eq!(window.state().shell.status(), "Upgrading Mermaid...");
    // Nothing answers at that address.
    wait(&mut window, "failure", |app| app.shell.has_dialog());
    window.step();
    window.get_by_label("OK").click();
    window.step();
    window.step();
    offer(&mut window);
    window.get_by_label("Not Now").click();
    window.step();
    window.step();
    assert!(window.query_by_label("Upgrade").is_none() && !window.state().shell.has_dialog());
}

#[test]
fn a_folder_is_marked_as_a_favourite_in_the_menu() {
    use egui_kittest::kittest::Queryable as _;
    let (_keep, root) = folder(&[("one/a.md", ""), ("two/b.md", ""), ("c.md", "")]);
    let mut window = window(&root);
    window.step();
    let word = crate::favorites::word();
    // The second row is the folder "two".
    let row = |window: &Window, n: f32| {
        let top = window.get_by_label("Refresh").rect().bottom() + 12.0;
        egui::pos2(60.0, top + 22.0 * n)
    };
    let at = row(&window, 1.5);
    right_click(&mut window, at);
    let two = root.join("two");
    assert_eq!(window.state().shell.tree.menu_row(), Some(two.as_path()));
    window.get_by_label(word).click();
    window.step();
    window.step();
    assert!(window.state().shell.tree.is_favorite(&two));
    assert_eq!(window.state().shell.status(), format!("Added two to {word}"));
    // It has moved to the first row, and the menu takes the mark away again.
    let at = row(&window, 0.5);
    right_click(&mut window, at);
    assert_eq!(window.state().shell.tree.menu_row(), Some(two.as_path()));
    window.get_by_label(word).click();
    window.step();
    window.step();
    assert!(!window.state().shell.tree.is_favorite(&two));
}

#[test]
fn a_changed_picture_is_shown_on_refresh() {
    let (_keep, root) = folder(&[("a.md", "Text\n\n![p](p.png)\n\nEnd")]);
    let picture = |size: u32, name: &str| image::RgbaImage::from_pixel(size, size, image::Rgba([200, 30, 30, 255])).save(root.join(name)).unwrap();
    picture(20, "p.png");
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    let height = |app: &App| app.preview.open.as_ref().unwrap().laid.height;
    wait(&mut window, "picture", |app| height(app) > 100.0);
    window.step();
    let before = height(window.state());
    picture(320, "p.png");
    window.key_press(Key::F5);
    wait(&mut window, "new picture", |app| app.preview.open.is_some() && height(app) > before + 250.0);
}

#[test]
fn facing_pages_keep_their_place_when_the_window_changes() {
    let (_keep, root) = folder(&[("a.md", &paragraphs(3000))]);
    let mut window = window(&root);
    show(&mut window, &root.join("a.md"));
    window.key_press_modifiers(Modifiers::COMMAND, Key::Num9);
    window.step();
    window.state_mut().preview.go_to(Position { scroll_y: 0.0, top_line: 3001 });
    window.step();
    window.step();
    let line = |window: &Window| i64::from(window.state().preview.top_line());
    let before = line(&window);
    for width in [1100.0, 1700.0, 1400.0] {
        window.set_size(egui::vec2(width, 900.0));
        window.step();
        window.step();
        assert!((line(&window) - before).abs() < 80, "{width}: {before} to {}", line(&window));
    }
}
