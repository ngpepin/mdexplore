//! Vectors of test_form_fields.py and test_form_insertion.py.
use mdexplore_rust::forms::{
    self, FieldRequest, FieldValue, SaveRequest, apply_field, finish_forms, parse_fields,
    prepare_forms, revision, save_field,
};
use mdexplore_rust::insertion::{
    InsertKind, InsertRequest, Selection, TableCell, apply_insert, cells,
};
use std::{fs, os::unix::fs::PermissionsExt, path::Path};

const SOURCE: &str = "# Fixed\n\n| Date | <!-- mdform:field id=\"date\" -->____<!-- /mdform --> |\n\n<!-- mdform:check id=\"done\" -->\n- [ ] Called CRA\n<!-- /mdform -->\n\n<!-- mdform:text id=\"notes\" -->\n____\n<!-- /mdform -->\nEND\n";

fn text(value: &str) -> FieldValue {
    FieldValue::Text(value.into())
}

fn request(source: &str, id: &str, value: FieldValue) -> FieldRequest {
    FieldRequest { revision: revision(source), id: id.into(), value }
}

fn save(path: &Path, request: FieldRequest) -> Result<forms::Saved, String> {
    save_field(path, &SaveRequest::Field(request))
}

fn insert(source: &str, selected: &str) -> InsertRequest {
    InsertRequest {
        revision: revision(source),
        kind: InsertKind::Field,
        label: None,
        new_column: false,
        selection: Selection {
            text: selected.into(),
            start_line: 0,
            end_line: 1,
            occurrence: 0,
            occurrences: 1,
            table: None,
        },
    }
}

#[test]
fn values_round_trip_and_nothing_else_changes() {
    let value = "Sept 24 | café <script> & `note`";
    let updated = apply_field(SOURCE, &request(SOURCE, "date", text(value))).unwrap();
    let before = parse_fields(SOURCE).unwrap().remove(0);
    let after = parse_fields(&updated).unwrap().remove(0);
    assert_eq!(after.value, text(value));
    assert_eq!(SOURCE[..before.value_range.start], updated[..after.value_range.start]);
    assert_eq!(SOURCE[before.value_range.end..], updated[after.value_range.end..]);

    let done = |source: &str, on| {
        apply_field(source, &request(source, "done", FieldValue::Check(on))).unwrap()
    };
    let checked = done(&updated, true);
    assert!(checked.contains("- [x] Called CRA"));
    assert_eq!(done(&checked, false), updated);

    let lines = text("First\n\n- Second | item");
    let notes = apply_field(&updated, &request(&updated, "notes", lines.clone())).unwrap();
    assert_eq!(parse_fields(&notes).unwrap()[2].value, lines);
}

#[test]
fn rejects_stale_unmarked_and_invalid() {
    let stale = FieldRequest { revision: "old".into(), ..request(SOURCE, "date", text("x")) };
    for request in [
        stale,
        request(SOURCE, "missing", text("x")),
        request(SOURCE, "date", text("a\nb")),
        request(SOURCE, "notes", text("<!-- /mdform -->")),
        request(SOURCE, "done", text("yes")),
        request(SOURCE, "date", FieldValue::Check(true)),
    ] {
        assert!(apply_field(SOURCE, &request).is_err(), "{request:?}");
    }
    for source in [
        SOURCE.repeat(2).as_str(),
        "<!-- mdform:field id=\"x\" -->oops",
        "<!-- mdform:text id=\"x\" --><!-- mdform:field id=\"y\" -->x<!-- /mdform --><!-- /mdform -->",
    ] {
        assert!(parse_fields(source).is_err(), "{source}");
    }
}

#[test]
fn markers_in_code_are_inert() {
    let field = "<!-- mdform:field id=\"example\" -->____<!-- /mdform -->";
    let source = format!("```md\n{field}\n```\n`{field}`\n    {field}\n");
    assert!(parse_fields(&source).unwrap().is_empty());
}

#[test]
fn backup_crlf_bom_mode_and_lock() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("form.md");
    let backup = dir.path().join("form.preedit.md");
    let original = format!("\u{feff}{}", SOURCE.replace('\n', "\r\n"));
    fs::write(&file, &original).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();

    let saved = save(&file, request(&original, "date", text("Réponse"))).unwrap();
    assert_eq!(fs::read_to_string(&backup).unwrap(), original);
    assert!(saved.text.contains("\r\n"));
    save(&file, request(&saved.text, "done", FieldValue::Check(true))).unwrap();
    assert_eq!(fs::read_to_string(&backup).unwrap(), original);
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o640);
    assert!(save(&file, request(&original, "date", text("stale"))).is_err());

    let lock = dir.path().join("form.md.mdform.lock");
    fs::write(&lock, "other").unwrap();
    assert!(save(&file, request(&original, "date", text("busy"))).is_err());
    assert_eq!(fs::read_to_string(&lock).unwrap(), "other");
}

#[test]
fn failed_backup_leaves_the_source() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("form.md");
    fs::write(&file, SOURCE).unwrap();
    fs::create_dir(dir.path().join("form.preedit.md")).unwrap();
    assert!(save(&file, request(SOURCE, "date", text("bad"))).is_err());
    assert_eq!(fs::read_to_string(&file).unwrap(), SOURCE);
    assert!(!dir.path().join("form.md.mdform.lock").exists());
}

#[test]
fn controls_escape_source_text() {
    let evil = text("<img onerror=evil>");
    let source = apply_field(SOURCE, &request(SOURCE, "date", evil)).unwrap();
    let prepared = prepare_forms(&source);
    let html = finish_forms(&prepared.text, &prepared);
    assert_eq!(prepared.error, None);
    assert!(html.contains("&lt;img") && !html.contains("<img"));
    assert_eq!(html.matches("data-mdform-id=").count(), 3);
    assert_eq!(html.matches("mdform-empty").count(), 1);
    assert!(!html.contains("mdform-field mdform-empty"));

    let prepared = prepare_forms(SOURCE);
    let html = finish_forms(&prepared.text, &prepared);
    assert_eq!(html.matches("mdform-empty").count(), 2);
    assert!(html.contains("mdform-field mdform-empty"));
    assert!(html.contains("mdform-text mdform-empty"));
}

#[test]
fn insertion_keeps_text_and_backup() {
    let source = "Hello world!\n";
    let label = "Name | \"quoted\" & café";
    let request = InsertRequest { label: Some(label.into()), ..insert(source, "Hello") };
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("form.md");
    fs::write(&file, source).unwrap();
    let saved = save_field(&file, &SaveRequest::Insert(request)).unwrap();
    let field = parse_fields(&saved.text).unwrap().remove(0);
    assert_eq!((field.placeholder.as_str(), &field.value), (label, &text("")));
    assert_eq!(&saved.text[..field.range.start], "Hello ");
    assert_eq!(&saved.text[field.range.end..], " world!\n");
    assert_eq!(fs::read_to_string(dir.path().join("form.preedit.md")).unwrap(), source);
}

#[test]
fn inserted_check_labels() {
    let source = "Hello\n";
    let mut request = InsertRequest { kind: InsertKind::Check, ..insert(source, "Hello") };
    let label = |request: &InsertRequest| {
        parse_fields(&apply_insert(source, request).unwrap()).unwrap()[0].label.clone()
    };
    assert_eq!(label(&request), "Done");
    request.label = Some("Received | confirmed".into());
    assert_eq!(label(&request), "Received | confirmed");
}

#[test]
fn inserts_middle_and_last_table_columns() {
    let source =
        "| Left | Right |\r\n| :--- | ---: |\r\n| A \\| B | Target |\r\n| C | D |\r\n";
    for (column, selected) in [(0, "A | B"), (1, "Target")] {
        let mut request = InsertRequest { new_column: true, ..insert(source, selected) };
        request.selection.end_line = 4;
        request.selection.table = Some(TableCell { start_line: 0, row: 1, column });
        let result = apply_insert(source, &request).unwrap();
        let lines: Vec<&str> = result.lines().collect();
        assert!(lines.iter().all(|line| cells(line).len() == 3), "{result}");
        for kept in ["A \\| B", "Target", "---:"] {
            assert!(result.contains(kept));
        }
        assert_eq!(result.matches("\r\n").count(), 4);
        let cell = cells(lines[2])[column + 1].clone();
        assert!(lines[2][cell].contains("mdform:field"));
        assert_eq!(parse_fields(&result).unwrap().len(), 1);
    }
}

#[test]
fn ambiguous_stale_and_code_selections_are_refused() {
    let source = "Hello Hello\n";
    let mut request = insert(source, "Hello");
    assert!(apply_insert(source, &request).is_err());
    request.selection.occurrence = 1;
    request.selection.occurrences = 2;
    assert!(apply_insert(source, &request).unwrap().starts_with("Hello Hello <!--"));
    request.revision = "stale".into();
    assert!(apply_insert(source, &request).is_err());
    assert!(apply_insert("`Hello`\n", &insert("`Hello`\n", "Hello")).is_err());
    let column = InsertRequest { new_column: true, ..insert("Hello\n", "Hello") };
    assert!(apply_insert("Hello\n", &column).is_err());
}

#[test]
fn long_code_like_input_is_not_quadratic() {
    let start = std::time::Instant::now();
    let ticks: String = (1..1500).map(|n| "`".repeat(n) + " x ").collect();
    let source = format!("{SOURCE}\n{ticks}\n{}", "\\` ` x\n\n".repeat(100_000));
    assert_eq!(parse_fields(&source).unwrap().len(), 3);
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
}
