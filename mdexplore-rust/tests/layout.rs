//! Where things are put on the page.
use mdexplore_rust::{
    flow,
    layout::{self, Item, Laid, Natural, Rect, Sizes},
    markdown::{self, Document},
    text::Shaper,
};

struct Pictures;

impl Sizes for Pictures {
    fn media(&self, _: usize) -> Natural {
        Natural { w: 100.0, h: 40.0, baseline: None, em: false, capped: true, label: false }
    }

    fn diagram(&self, _: usize, _: f32) -> f32 {
        200.0
    }
}

fn laid(source: &str, width: f32, print: bool) -> (Document, Laid) {
    let doc = markdown::parse(source);
    let mut flow = flow::build(&doc, &mut Shaper::new(), print);
    let laid = layout::layout(&mut flow, width, &Pictures);
    (doc, laid)
}

/// The line that shows a word of the document.
fn line(doc: &Document, laid: &Laid, word: &str) -> Rect {
    let at = doc.text.raw.find(word).unwrap() as u32;
    let found = laid.lines.iter().find(|l| l.raw.start <= at && at < l.raw.end);
    found.unwrap_or_else(|| panic!("no line for {word}")).rect
}

fn items<T>(laid: &Laid, pick: impl Fn(&Item) -> Option<T>) -> Vec<T> {
    laid.entries.iter().filter_map(|e| pick(&e.item)).collect()
}

fn inside(y: f32, line: Rect) -> bool {
    line.y <= y && y <= line.y + line.h
}

#[test]
fn checkboxes_stand_beside_their_text() {
    for source in ["- [ ] first\n- [x] second\n", "- [ ] first\n\n- [x] second\n\n  more\n"] {
        let (doc, laid) = laid(source, 600.0, false);
        let boxes = items(&laid, |i| match i {
            Item::Checkbox { rect, checked } => Some((*rect, *checked)),
            _ => None,
        });
        assert_eq!(boxes.iter().map(|b| b.1).collect::<Vec<_>>(), [false, true], "{source}");
        for ((rect, _), word) in boxes.iter().zip(["first", "second"]) {
            assert!(inside(rect.y + rect.h / 2.0, line(&doc, &laid, word)), "{word} in {source}");
        }
    }
}

#[test]
fn empty_items_take_up_a_line() {
    let (doc, laid) = laid("- one\n-\n- three\n", 600.0, false);
    let bullets = items(&laid, |i| match i {
        Item::Circle { rect, .. } => Some(rect.y + rect.h / 2.0),
        _ => None,
    });
    assert_eq!(bullets.len(), 3);
    assert!(bullets.windows(2).all(|w| w[1] - w[0] > 15.0), "{bullets:?}");
    assert!(inside(bullets[0], line(&doc, &laid, "one")) && inside(bullets[2], line(&doc, &laid, "three")));
}

#[test]
fn formulas_can_be_found_and_marked() {
    let (doc, laid) = laid("Before $x^2 + y$ after.\n", 600.0, false);
    let at = doc.text.raw.find("after").unwrap() as u32;
    let before = doc.text.raw.find("Before").unwrap() as u32 + 7;
    let formula = laid.stops.iter().find(|s| s.raw >= before && s.raw < at && s.raw_len > 1).expect("a place for the formula");
    assert!(formula.w > 50.0);
}

#[test]
fn tables_have_the_width_they_ask_for() {
    let width = |source: &str| {
        let (_, laid) = laid(source, 800.0, false);
        let cells = items(&laid, |i| match i {
            Item::Rect { rect, border, .. } if border.iter().any(|b| *b > 0.0) => Some(*rect),
            _ => None,
        });
        let left = cells.iter().map(|r| r.x).fold(f32::MAX, f32::min);
        cells.iter().map(|r| r.x + r.w).fold(0.0, f32::max) - left
    };
    let table = |given: &str| width(&format!("<table {given}><tr><td>a</td><td>b</td></tr></table>\n"));
    let natural = table("");
    assert!(natural < 150.0, "{natural}");
    assert!((table("width=\"50%\"") - 400.0).abs() < 3.0, "{}", table("width=\"50%\""));
    assert!((table("style=\"width: 300px\"") - 300.0).abs() < 3.0);
}

#[test]
fn captions_and_adjacent_tables_do_not_touch() {
    let table = "<table><tr><td>one</td></tr></table>\n<table><caption>Caption</caption><tr><td>two</td></tr></table>\n";
    let (doc, laid) = laid(table, 600.0, false);
    let [one, caption, two] = ["one", "Caption", "two"].map(|word| line(&doc, &laid, word));
    assert!(caption.y > one.y + one.h + 8.0 && two.y >= caption.y + caption.h, "{one:?} {caption:?} {two:?}");
}

#[test]
fn empty_fields_are_lines_on_paper() {
    let source = "Name <!-- mdform:field id=\"a\" placeholder=\"Enter name\" -->____<!-- /mdform --> and \
                  <!-- mdform:field id=\"b\" -->Kim<!-- /mdform -->.\n\n\
                  <!-- mdform:text id=\"c\" -->\n____\n<!-- /mdform -->\n";
    let shown = |print: bool| {
        let doc = markdown::parse(source);
        let flow = flow::build(&doc, &mut Shaper::new(), print);
        let mut all = String::new();
        for bx in &flow.boxes {
            bx.texts(&mut |block| all += &format!("{}\n", block.text));
        }
        all
    };
    let (screen, paper) = (shown(false), shown(true));
    assert!(screen.contains("Enter name") && screen.contains("Click to fill in") && screen.contains("Kim"), "{screen}");
    assert!(!paper.contains("Enter name") && !paper.contains("Click to fill in") && paper.contains("Kim"), "{paper}");
    assert_eq!(paper.matches("______________").count(), 2, "{paper}");
}
