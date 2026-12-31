use super::*;
use crate::sample::Builder;
use egui::{Event as Input, Key, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, TouchPhase, Vec2};
use egui_kittest::Harness;

#[derive(Default)]
struct Pane {
    viewer: Option<Viewer>,
    events: Vec<Event>,
}

struct Window {
    inner: Harness<'static, Pane>,
    _folder: tempfile::TempDir,
    path: PathBuf,
}

fn book(pages: usize) -> Builder {
    let mut pdf = Builder::default();
    for n in 1..=pages {
        pdf.lines(&[&format!("Page {n} begins"), "with common words", "and an apple"]);
    }
    pdf
}

impl Window {
    fn sized(pdf: Builder, size: Vec2) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("a.pdf");
        std::fs::write(&path, pdf.finish()).unwrap();
        let inner = Harness::builder().with_size(size).with_step_dt(0.02).build_ui_state(
            |ui, pane: &mut Pane| {
                let viewer = pane.viewer.get_or_insert_with(|| Viewer::new(ui.ctx()));
                pane.events.extend(viewer.ui(ui).1);
            },
            Pane::default(),
        );
        let mut window = Self { inner, _folder: folder, path };
        let path = window.path.clone();
        window.viewer().load(&path, None, ViewState::default());
        window.wait("document", |v| v.is_open() && v.text(0).is_some());
        window
    }

    fn new(pdf: Builder) -> Self {
        Self::sized(pdf, vec2(900.0, 700.0))
    }

    fn viewer(&mut self) -> &mut Viewer {
        self.inner.state_mut().viewer.as_mut().unwrap()
    }

    fn wait(&mut self, what: &str, done: impl Fn(&Viewer) -> bool) {
        let start = Instant::now();
        while !done(self.viewer()) {
            assert!(start.elapsed() < Duration::from_secs(20), "timed out: {what}");
            std::thread::sleep(Duration::from_millis(4));
            self.inner.step();
        }
        self.inner.step();
    }

    fn step(&mut self) -> ViewState {
        self.inner.step();
        self.inner.step();
        self.viewer().state()
    }

    fn press(&mut self, key: Key, modifiers: Modifiers) -> ViewState {
        self.inner.key_press_modifiers(modifiers, key);
        self.step()
    }

    fn button(&mut self, pos: Pos2, button: PointerButton, pressed: bool) {
        self.inner.event(Input::PointerMoved(pos));
        self.inner.event(Input::PointerButton { pos, button, pressed, modifiers: Modifiers::NONE });
        self.inner.step();
    }

    fn click(&mut self, pos: Pos2, times: usize) {
        for _ in 0..times {
            self.button(pos, PointerButton::Primary, true);
            self.button(pos, PointerButton::Primary, false);
        }
        self.inner.step();
    }

    fn drag(&mut self, from: Pos2, to: Pos2) {
        self.button(from, PointerButton::Primary, true);
        for n in 1..=4 {
            self.inner.event(Input::PointerMoved(from + (to - from) * (n as f32 / 4.0)));
            self.inner.step();
        }
        self.button(to, PointerButton::Primary, false);
        self.inner.step();
    }

    fn wheel(&mut self, delta: Vec2, modifiers: Modifiers) {
        self.inner.event_modifiers(Input::MouseWheel { unit: MouseWheelUnit::Line, delta, phase: TouchPhase::Move, source: MouseWheelSource::Wheel, modifiers }, modifiers);
        for _ in 0..30 {
            self.inner.step();
        }
    }

    /// Where a part of a page's text is on screen: its start, middle and end.
    fn find(&mut self, page: usize, part: &str) -> [Pos2; 3] {
        self.wait("text", |v| v.text(page).is_some());
        let turns = self.viewer().turns;
        let rect = self.viewer().page_rect(page);
        let viewer = self.viewer();
        let text = viewer.text(page).unwrap();
        let at = text.string().find(part).unwrap();
        let quad = crate::pagetext::quads(text, &(at..at + part.len()))[0];
        let matrix = to_screen(&viewer.open.as_ref().unwrap().doc, page, turns, rect);
        let middle = |a: usize, b: usize| map(&matrix, quad.corners[a]).lerp(map(&matrix, quad.corners[b]), 0.5);
        [middle(0, 3), map(&matrix, quad.center()), middle(1, 2)]
    }

    fn events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.inner.state_mut().events)
    }
}

fn highlight(page: usize, range: Range<usize>) -> Highlight {
    Highlight { id: format!("h{page}-{}", range.start), page, range, important: false, text: String::new() }
}

#[test]
fn layouts_keep_the_page_and_return_to_it() {
    let mut window = Window::new(book(30));
    window.viewer().restore(ViewState { page: 13, ratio: [0.0, 0.4137], ..ViewState::default() });
    let before = window.step();
    assert_eq!((before.page, before.scale), (13, Scale::PageWidth));
    for (pages, columns) in [(Pages::Three, 3), (Pages::Six, 6), (Pages::Two, 2)] {
        window.viewer().toggle(pages);
        let state = window.step();
        assert_eq!((state.pages, state.scale), (pages, Scale::PageWidth));
        // The row has pages 13 to 15, 13 to 18, or 12 and 13; of facing pages
        // the left one counts, of others the one in the middle.
        assert!(match pages {
            Pages::Three => state.page == 14,
            Pages::Six => [15, 16].contains(&state.page),
            _ => state.page == 12,
        });
        let viewer = window.viewer();
        let row = viewer.placed.pages[12].y;
        assert_eq!(viewer.placed.pages.iter().filter(|p| p.y == row).count(), columns);
        let middle = viewer.placed.pages[12].center()[1] - viewer.scroll[1];
        assert!((middle - viewer.client()[1] / 2.0).abs() < 2.0, "{pages:?} {middle}");
        window.viewer().toggle(pages);
        let after = window.step();
        assert_eq!(after, before, "{pages:?}");
    }
    // After moving on, the page in the middle is the one to return to.
    window.viewer().toggle(Pages::Three);
    window.step();
    window.viewer().go_to_page(19);
    window.step();
    window.viewer().toggle(Pages::Six);
    assert_eq!(window.step().pages, Pages::Six);
    window.viewer().fit_width();
    let state = window.step();
    assert_eq!((state.pages, state.page), (Pages::Single, 20));
    let viewer = window.viewer();
    assert!((viewer.scroll[1] - viewer.placed.pages[19].y).abs() < 1.0);
}

#[test]
fn positions_survive_another_window_size() {
    let mut window = Window::new(book(30));
    window.viewer().go_to_page(11);
    window.step();
    window.viewer().scroll[1] += 300.0;
    let state = window.step();
    let on_page = |w: &mut Window| {
        let viewer = w.viewer();
        let page = viewer.placed.pages[11];
        (viewer.scroll[1] - page.y) / page.h
    };
    let before = on_page(&mut window);
    let mut other = Window::sized(book(30), vec2(1500.0, 800.0));
    other.viewer().restore(state);
    other.step();
    assert!((on_page(&mut other) - before).abs() < 0.001, "{} {before}", on_page(&mut other));
    // Written by the Python program: nearly the same place.
    other.viewer().restore(ViewState { offset: None, ..state });
    other.step();
    assert!((on_page(&mut other) - before).abs() < 0.1, "{} {before}", on_page(&mut other));
    // Only pixels are known, or a page.
    window.viewer().restore(ViewState { scroll: [0.0, 2500.0], page: 3, ..ViewState::default() });
    assert_eq!(window.step().scroll[1], 2500.0);
    window.viewer().restore(ViewState { page: 9, ..ViewState::default() });
    assert_eq!(window.step().page, 9);
    window.viewer().restore(ViewState { page: 8, pages: Pages::Three, ..ViewState::default() });
    let state = window.step();
    assert_eq!((state.page, state.pages), (8, Pages::Three));
    // A smaller window keeps the place, too.
    window.viewer().restore(ViewState { page: 12, ..ViewState::default() });
    window.step();
    window.inner.set_size(vec2(600.0, 700.0));
    assert_eq!(window.step().page, 12);
}

#[test]
fn keys_move_zoom_and_turn() {
    let mut window = Window::new(book(12));
    let rect = window.viewer().view;
    window.click(rect.center(), 1);
    assert!(window.viewer().focused);
    let none = Modifiers::NONE;
    assert_eq!(window.press(Key::J, none).page, 2);
    assert_eq!(window.press(Key::ArrowRight, none).page, 3);
    assert_eq!(window.press(Key::K, none).page, 2);
    assert_eq!(window.press(Key::End, none).page, 12);
    assert_eq!(window.press(Key::Home, none).scroll, [0.0, 10.0]);
    let moved = window.press(Key::PageDown, none).scroll[1];
    assert!(moved > 550.0 && moved < 650.0, "{moved}");
    assert_eq!(window.press(Key::Space, Modifiers::SHIFT).scroll[1], 10.0);
    assert_eq!(window.press(Key::ArrowDown, none).scroll[1], 50.0);

    let percent = window.viewer().percent();
    window.viewer().zoom_by(1);
    window.step();
    assert_eq!(window.viewer().percent(), percent + 10);
    for _ in 0..40 {
        window.viewer().zoom_by(1);
    }
    assert_eq!(window.viewer().percent(), 300);
    window.viewer().full_size();
    assert_eq!(window.step().scale, Scale::Number(1.0));
    assert_eq!(window.viewer().placed.pages[0].w, 816.0);

    let size = window.viewer().size_of(0);
    window.press(Key::R, none);
    assert_eq!(window.viewer().size_of(0), [size[1], size[0]]);
    window.press(Key::R, Modifiers::SHIFT);
    assert_eq!(window.viewer().size_of(0), size);
}

#[test]
fn the_wheel_scrolls_and_zooms_at_the_pointer() {
    let mut window = Window::new(book(12));
    window.viewer().full_size();
    window.step();
    let at = window.find(0, "common")[1];
    window.inner.event(Input::PointerMoved(at));
    window.inner.step();
    window.wheel(vec2(0.0, 1.0), Modifiers::CTRL);
    assert_eq!(window.viewer().scale, Scale::Number(1.1));
    let now = window.find(0, "common")[1];
    assert!((now.y - at.y).abs() < 2.0, "{now:?} {at:?}");
    window.wheel(vec2(0.0, -2.0), Modifiers::CTRL);
    assert_eq!(window.viewer().scale, Scale::Number(0.9));
    let before = window.viewer().scroll[1];
    window.wheel(vec2(0.0, -3.0), Modifiers::NONE);
    assert!(window.viewer().scroll[1] > before + 50.0);
    assert_eq!(window.viewer().scale, Scale::Number(0.9));
}

#[test]
fn text_is_selected_with_the_mouse() {
    let mut window = Window::new(book(3));
    let [start, _, _] = window.find(0, "common");
    let [_, _, end] = window.find(0, "an apple");
    window.drag(start, end);
    let Selection::One(selected) = window.viewer().selected() else { panic!("nothing selected") };
    assert_eq!((selected.page, selected.text.as_str()), (1, "common words\nand an apple"));
    assert!(window.viewer().copy());
    let start = Instant::now();
    let mut events = Vec::new();
    while events.is_empty() && start.elapsed() < Duration::from_secs(10) {
        window.inner.step();
        events = window.events().into_iter().filter(|e| matches!(e, Event::Copied(_))).collect();
    }
    assert_eq!(events, [Event::Copied("common words\nand an apple".into())]);

    let word = window.find(0, "common")[1];
    window.click(word, 2);
    assert!(matches!(window.viewer().selected(), Selection::One(s) if s.text == "common"));
    window.click(word, 1);
    window.click(word, 2);
    assert!(matches!(window.viewer().selected(), Selection::One(s) if s.text == "with common words"));
    window.viewer().select_all();
    assert_eq!(window.viewer().selected(), Selection::Several);
}

#[test]
fn selecting_works_on_a_turned_page() {
    let mut window = Window::new(book(2));
    window.viewer().turn(1);
    window.step();
    let [start, _, end] = window.find(0, "common");
    assert!((start.x - end.x).abs() < 1.0 && end.y > start.y + 20.0);
    window.drag(start, end);
    assert!(matches!(window.viewer().selected(), Selection::One(s) if s.text == "common"));
}

#[test]
fn links_lead_to_places_and_pages() {
    let mut pdf = book(8);
    pdf.link(0, [50.0, 730.0, 200.0, 755.0], "/Dest [{page:5} /XYZ 0 400 0]");
    pdf.link(0, [50.0, 600.0, 200.0, 640.0], "/A << /S /URI /URI (https://example.org/x) >>");
    let mut window = Window::new(pdf);
    let first = window.find(0, "begins")[1];
    window.click(first, 1);
    let state = window.step();
    let viewer = window.viewer();
    let page = viewer.placed.pages[5];
    assert!(((state.scroll[1] - page.y) / page.h - (792.0 - 400.0) / 792.0).abs() < 0.01, "{state:?}");
    window.viewer().go_to_page(0);
    window.step();
    let first = window.find(0, "begins")[1];
    let scale = window.viewer().single_scale() * crate::geometry::PIXELS;
    window.events();
    window.click(first + vec2(0.0, (120.0 * scale) as f32), 1);
    assert_eq!(window.events(), [Event::Web("https://example.org/x".into())]);
}

#[test]
fn markers_lead_to_marks_and_hits() {
    let mut window = Window::new(book(20));
    window.viewer().set_marks(vec![highlight(15, 0..7)], Vec::new());
    window.wait("mark", |v| v.mark_places.len() == 1 && v.rail.len() == 1);
    let marker = window.viewer().rail[0].rect.center();
    let share = (marker.y - window.viewer().view.top()) / window.viewer().view.height();
    assert!((share - 14.07 / 20.0).abs() < 0.02, "{share}");
    window.click(marker, 1);
    assert_eq!(window.step().page, 15);
    let at = window.find(14, "Page 15")[1];
    assert!((at.y - window.viewer().view.center().y).abs() < 3.0, "{at:?}");
    assert_eq!(window.viewer().selected(), Selection::None);
    window.button(at, PointerButton::Secondary, true);
    window.button(at, PointerButton::Secondary, false);
    assert_eq!(window.viewer().context.highlight.as_deref(), Some("h15-0"));

    window.viewer().search(Some(Arc::new(Query::new("\"Page 9 begins\" OR nothing", 50))), true);
    window.wait("hit", |v| v.hit_count() == 1 && v.goal.is_none() && v.rail.len() == 2);
    let at = window.find(8, "Page 9")[1];
    let view = window.viewer().view;
    assert!(((at.y - view.top()) / view.height() - 0.35).abs() < 0.01, "{at:?}");
    window.viewer().search(None, false);
    window.step();
    assert_eq!((window.viewer().hit_count(), window.viewer().rail.len()), (0, 1));
}

#[test]
fn hits_do_not_push_a_page_out_of_view() {
    // The wide page makes the document wider than the view.
    let mut pdf = book(3);
    pdf.page(1400.0, 600.0, "");
    pdf.page(612.0, 792.0, "BT /F 12 Tf 480 500 Td (needle) Tj ET");
    let mut window = Window::new(pdf);
    assert!(window.viewer().range()[0] > 300.0);
    window.viewer().search(Some(Arc::new(Query::new("needle", 50))), true);
    window.wait("hit", |v| v.hit_count() == 1 && v.goal.is_none());
    let viewer = window.viewer();
    let (page, view) = (viewer.placed.pages[4], viewer.window());
    assert!(view.y > page.y - view.h, "the page is shown");
    assert!(view.x <= page.x && page.right() <= view.right(), "{view:?} {page:?}");
}

#[test]
fn notes_open_with_a_double_click() {
    let mut window = Window::new(book(2));
    let note = Note { id: "n1".into(), page: 1, range: 0..6, text: "x".into(), anchor: "Page 1".into(), size: None };
    window.viewer().set_marks(Vec::new(), vec![note]);
    let at = window.find(0, "Page")[1];
    window.events();
    window.click(at, 2);
    assert_eq!(window.events(), [Event::Note("n1".into())]);
}

#[test]
fn pages_are_drawn_at_the_size_on_screen() {
    let mut window = Window::new(book(6));
    let sharp = |dark: bool, scale: f64| {
        move |v: &Viewer| {
            let size = [612.0, 792.0].map(|s| (s * scale * crate::geometry::PIXELS).round() as u32);
            let pictures = &v.open.as_ref().unwrap().pictures;
            let whole = pictures.get(&0).and_then(|p| p.whole.as_ref());
            whole.is_some_and(|w| w.piece.size == size && w.piece.dark == dark)
        }
    };
    let scale = window.viewer().single_scale();
    window.wait("first page", sharp(false, scale));
    window.viewer().set_dark(true);
    window.wait("dark page", sharp(true, scale));
    window.viewer().set_scale(0.5);
    window.wait("small page", sharp(true, 0.5));
    // So large that only the tiles in view are drawn.
    window.viewer().set_scale(8.0);
    window.wait("tiles", |v| {
        let pictures = &v.open.as_ref().unwrap().pictures[&0];
        !pictures.tiles.is_empty() && v.tiles(0, 0.0).iter().all(|t| pictures.tiles.contains_key(&t.tile.unwrap()))
    });
    assert!(window.viewer().open.as_ref().unwrap().pictures[&0].tiles.len() <= 4);
}

#[test]
fn files_change_break_and_come_back() {
    let mut window = Window::new(book(9));
    window.viewer().go_to_page(6);
    let state = window.step();
    let path = window.path.clone();
    std::fs::write(&path, book(10).finish()).unwrap();
    window.viewer().load(&path, None, state);
    assert!(window.viewer().is_open(), "the old version stays until the new one is ready");
    window.wait("new version", |v| v.page_count() == 10);
    assert_eq!(window.step().page, 7);

    window.events();
    std::fs::write(&path, "nothing like a PDF").unwrap();
    window.viewer().load(&path, None, state);
    window.wait("error", |v| v.error.is_some());
    assert!(!window.viewer().is_open());
    assert!(matches!(&window.events()[..], [Event::Failed(_)]));
    assert_eq!(window.viewer().state().page, 7, "the position is not lost");
}

#[test]
fn every_page_in_view_is_drawn_when_heights_differ() {
    let mut pdf = Builder::default();
    for _ in 0..6 {
        pdf.page(612.0, 300.0, "BT /F 12 Tf 50 200 Td (short) Tj ET");
        pdf.page(612.0, 792.0, "BT /F 12 Tf 50 700 Td (tall) Tj ET");
    }
    let mut window = Window::sized(pdf, vec2(1400.0, 900.0));
    window.viewer().toggle(Pages::Two);
    window.step();
    let end = window.viewer().placed.size[1];
    let mut checked = 0;
    for step in 0..60 {
        let viewer = window.viewer();
        viewer.scroll[1] = (end - 900.0).max(0.0) * f64::from(step) / 59.0;
        let found = viewer.visible(0.0);
        for page in 0..viewer.page_count() {
            if viewer.page_rect(page).intersects(viewer.view) {
                assert!(found.contains(&page), "page {page} at {}", viewer.scroll[1]);
                checked += 1;
            }
        }
    }
    assert!(checked > 100);
}

#[test]
fn late_and_failed_pictures_do_not_replace_good_ones() {
    let mut window = Window::new(book(1));
    let whole = |v: &Viewer| v.open.as_ref()?.pictures.get(&0)?.whole.as_ref().map(|w| w.piece);
    window.wait("page", |v| whole(v).is_some());
    let good = whole(window.viewer()).unwrap();
    let old = Piece { size: good.size.map(|s| s / 2), ..good };
    let image = |piece: Piece| egui::ColorImage::filled(piece.size.map(|s| s as usize), Color32::RED);
    window.viewer().take_picture(Drawn { piece: old, image: Some(image(old)) });
    assert_eq!(whole(window.viewer()), Some(good));
    // One size that cannot be drawn does not stop the others.
    window.viewer().take_picture(Drawn { piece: old, image: None });
    window.viewer().set_scale(0.5);
    window.wait("small page", |v| whole(v).is_some_and(|w| w.size[0] == 408));
}
