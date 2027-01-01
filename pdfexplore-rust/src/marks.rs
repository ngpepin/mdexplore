//! Highlights and notes of a PDF file, kept in files beside it. Positions are
//! UTF-16 units in the text of a page; pages count from 1.
use crate::app::APP;
use mdexplore_rust::{
    forms::random_hex,
    session::integer,
    store::{self, sidecar, transform_files_sidecar_entry},
};
use serde_json::{Value, json};
use std::{
    io,
    ops::Range,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Highlight {
    pub id: String,
    pub page: usize,
    pub range: Range<usize>,
    pub important: bool,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    pub id: String,
    pub page: usize,
    pub range: Range<usize>,
    pub text: String,
    /// The marked passage.
    pub anchor: String,
    pub size: Option<(u32, u32)>,
}

/// Id, page and range, which both kinds have.
fn place(entry: &Value) -> Option<(String, usize, Range<usize>)> {
    let number = |key: &str| usize::try_from(integer(entry.get(key)?)?).ok();
    let id = entry.get("id")?.as_str()?.trim();
    let (page, start, end) = (number("page")?, number("start")?, number("end")?);
    (!id.is_empty() && page > 0 && end > start).then(|| (id.to_owned(), page, start..end))
}

fn text(entry: &Value, key: &str) -> String {
    entry.get(key).and_then(Value::as_str).unwrap_or_default().to_owned()
}

fn read<T>(entries: Option<&Value>, one: impl Fn(&Value) -> Option<T>) -> Vec<T> {
    entries.and_then(Value::as_array).into_iter().flatten().filter_map(one).collect()
}

fn read_highlights(entries: Option<&Value>) -> Vec<Highlight> {
    let mut found = read(entries, |entry| {
        let (id, page, range) = place(entry)?;
        let important = text(entry, "kind").trim().eq_ignore_ascii_case("important");
        Some(Highlight { id, page, range, important, text: text(entry, "text") })
    });
    found.sort_by_key(|h| (h.page, h.range.start, h.range.end));
    found
}

fn read_notes(entries: Option<&Value>) -> Vec<Note> {
    let mut found = read(entries, |entry| {
        let (id, page, range) = place(entry)?;
        let size = entry.get("dialog_size").and_then(|size| {
            let side = |key: &str, least| {
                integer(size.get(key)?).filter(|n| (least..=8192).contains(n)).map(|n| n as u32)
            };
            Some((side("width", 200)?, side("height", 120)?))
        });
        Some(Note { id, page, range, text: text(entry, "text"), anchor: text(entry, "anchor_text"), size })
    });
    found.sort_by(|a, b| (a.page, a.range.start, a.range.end, &a.id).cmp(&(b.page, b.range.start, b.range.end, &b.id)));
    found
}

fn write_highlights(items: &[Highlight]) -> Option<Value> {
    let one = |h: &Highlight| {
        json!({
            "id": h.id, "page": h.page, "start": h.range.start, "end": h.range.end,
            "kind": if h.important { "important" } else { "normal" }, "text": h.text,
        })
    };
    (!items.is_empty()).then(|| items.iter().map(one).collect())
}

fn write_notes(items: &[Note]) -> Option<Value> {
    let one = |n: &Note| {
        let mut entry = json!({
            "id": n.id, "page": n.page, "start": n.range.start, "end": n.range.end,
            "kind": "note", "text": n.text, "anchor_text": n.anchor,
        });
        if let Some((width, height)) = n.size {
            entry["dialog_size"] = json!({ "width": width, "height": height });
        }
        entry
    };
    (!items.is_empty()).then(|| items.iter().map(one).collect())
}

fn highlights_file(folder: &Path) -> PathBuf {
    folder.join(sidecar(APP, "highlighting"))
}

fn notes_file(folder: &Path) -> PathBuf {
    folder.join(sidecar(APP, "notes"))
}

pub fn load_highlights(folder: &Path, name: &str) -> Vec<Highlight> {
    read_highlights(store::load_files_payload(&highlights_file(folder)).get(name))
}

pub fn load_notes(folder: &Path, name: &str) -> Vec<Note> {
    read_notes(store::load_files_payload(&notes_file(folder)).get(name))
}

/// Change the highlights saved last, also by other programs, and return them.
///
/// # Errors
/// They cannot be saved; nothing has changed then.
pub fn change_highlights(folder: &Path, name: &str, change: impl FnOnce(&mut Vec<Highlight>)) -> io::Result<Vec<Highlight>> {
    let apply = |old: Option<Value>| {
        let mut items = read_highlights(old.as_ref());
        change(&mut items);
        items.sort_by_key(|h| (h.page, h.range.start, h.range.end));
        write_highlights(&items)
    };
    let (saved, _) = transform_files_sidecar_entry(&highlights_file(folder), name, apply)?;
    Ok(read_highlights(saved.as_ref()))
}

/// Change the notes saved last, also by other programs, and return them.
///
/// # Errors
/// They cannot be saved; nothing has changed then.
pub fn change_notes(folder: &Path, name: &str, change: impl FnOnce(&mut Vec<Note>)) -> io::Result<Vec<Note>> {
    let apply = |old: Option<Value>| {
        let mut items = read_notes(old.as_ref());
        change(&mut items);
        write_notes(&items)
    };
    let (saved, _) = transform_files_sidecar_entry(&notes_file(folder), name, apply)?;
    Ok(read_notes(saved.as_ref()))
}

/// Highlight a range. It replaces what is highlighted there; the parts of
/// older highlights outside of it stay.
pub fn add_highlight(items: &mut Vec<Highlight>, page: usize, range: Range<usize>, important: bool, text: String) {
    let mut kept = Vec::new();
    for item in items.drain(..) {
        if item.page != page || item.range.end <= range.start || item.range.start >= range.end {
            kept.push(item);
            continue;
        }
        for part in [item.range.start..range.start, range.end..item.range.end] {
            if part.start < part.end {
                kept.push(Highlight { id: new_id("pdfhl"), range: part, ..item.clone() });
            }
        }
    }
    kept.push(Highlight { id: new_id("pdfhl"), page, range, important, text });
    *items = kept;
}

pub fn new_id(kind: &str) -> String {
    format!("{kind}-{}", random_hex(16))
}

/// The parts of `range` that none of `holes` covers.
pub fn subtract(range: Range<usize>, holes: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut parts = vec![range];
    for hole in holes.iter().filter(|h| h.start < h.end) {
        parts = parts
            .into_iter()
            .flat_map(|p| [p.start..p.end.min(hole.start), p.start.max(hole.end)..p.end])
            .filter(|p| p.start < p.end)
            .collect();
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlights_replace_each_other() {
        let folder = tempfile::tempdir().unwrap();
        let add = |range, important, text: &str| {
            let text = text.to_owned();
            change_highlights(folder.path(), "a.pdf", |all| add_highlight(all, 2, range, important, text)).unwrap()
        };
        add(10..20, false, "ten more");
        let all = add(14..18, true, "four");
        let shown: Vec<_> = all.iter().map(|h| (h.range.clone(), h.important, h.text.as_str())).collect();
        assert_eq!(shown, [(10..14, false, "ten more"), (14..18, true, "four"), (18..20, false, "ten more")]);
        assert!(all.iter().all(|h| h.id.starts_with("pdfhl-") && h.id.len() == 38));
        // Another page is not affected.
        change_highlights(folder.path(), "a.pdf", |all| add_highlight(all, 1, 0..99, false, String::new())).unwrap();
        assert_eq!(load_highlights(folder.path(), "a.pdf").len(), 4);
        let file = folder.path().join(".pdfexplore-highlighting.json");
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(saved["files"]["a.pdf"][2]["kind"], "important");
        assert_eq!(saved["files"]["a.pdf"][2]["start"], 14);
        change_highlights(folder.path(), "a.pdf", Vec::clear).unwrap();
        assert!(!file.exists());
    }

    #[test]
    fn notes_are_read_with_care() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join(".pdfexplore-notes.json");
        let good = r#"{"id":"n1","page":3,"start":5,"end":9,"text":"Hi","anchor_text":"some","kind":"note","dialog_size":{"width":300,"height":200}}"#;
        let bad = r#"{"id":"","page":1,"start":0,"end":1},{"id":"x","page":0,"start":0,"end":1},{"id":"y","page":1,"start":4,"end":4},7"#;
        std::fs::write(&file, format!(r#"{{"files":{{"a.pdf":[{good},{bad}],"b.pdf":{{}}}}}}"#)).unwrap();
        let notes = load_notes(folder.path(), "a.pdf");
        assert_eq!((notes.len(), notes[0].size, notes[0].anchor.as_str()), (1, Some((300, 200)), "some"));
        assert!(load_notes(folder.path(), "b.pdf").is_empty());
        let notes = change_notes(folder.path(), "a.pdf", |all| all[0].text = "New\n\"text\"".into()).unwrap();
        assert_eq!(notes[0].text, "New\n\"text\"");
        std::fs::write(&file, "{broken").unwrap();
        assert!(load_notes(folder.path(), "a.pdf").is_empty());
    }

    #[test]
    fn parts_outside() {
        assert_eq!(subtract(0..10, &[]), [0..10]);
        assert_eq!(subtract(0..10, &[2..4, 3..6, 9..12]), [0..2, 6..9]);
        assert!(subtract(3..5, &[0..9]).is_empty());
    }
}
