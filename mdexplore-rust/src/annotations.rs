//! Highlights and notes of the open document.
use crate::{
    anchors::{Index, Saved},
    forms::random_hex,
    markdown::Document,
    preview::{Highlight, MarkKind},
    store::{self, Anchor, HighlightKind, Note, OffsetSpace, TextHighlight, normalize_notes, normalize_text_highlights},
};
use std::{ops::Range, path::Path};

pub struct Annotations {
    pub highlights: Vec<TextHighlight>,
    pub notes: Vec<Note>,
    index: Index,
}

type Offsets = Range<usize>;

fn offsets(start: u64, end: u64) -> Offsets {
    start as usize..end as usize
}

fn index(doc: &Document) -> Index {
    Index::new(&doc.text.preview_text()).with_blocks(doc.text.block_starts(&doc.dom))
}

impl Annotations {
    /// Read what is saved for a document and find its place in the text.
    pub fn load(folder: &Path, name: &str, doc: &Document) -> Self {
        let mut highlights = store::load_text_highlights(folder).remove(name).unwrap_or_default();
        let mut notes = store::load_notes(folder).remove(name).unwrap_or_default();
        let empty = highlights.is_empty() && notes.is_empty();
        let index = if empty { Index::new("") } else { index(doc) };
        let old = |space: Option<OffsetSpace>| space != Some(OffsetSpace::Preview);
        let from_source = highlights.iter().any(|h| old(h.offset_space)) || notes.iter().any(|n| old(n.offset_space));
        let source: Vec<char> = if from_source { doc.source.chars().collect() } else { Vec::new() };
        let place = |start: u64, end: u64, anchor: &Anchor, space| {
            let beginning = anchor.text.is_none() && anchor.start.is_some();
            let saved = Saved { range: offsets(start, end), anchor: anchor.get(), beginning, space };
            let (range, found) = index.place(&saved, &source);
            found.then_some(range)
        };
        for item in &mut highlights {
            if let Some(range) = place(item.start, item.end, &item.anchor, item.offset_space) {
                if range != offsets(item.start, item.end) {
                    item.anchor = Anchor::new(&index.text(&range));
                }
                (item.start, item.end) = (range.start as u64, range.end as u64);
                item.offset_space = Some(OffsetSpace::Preview);
            }
        }
        for item in &mut notes {
            if let Some(range) = place(item.start, item.end, &item.anchor, item.offset_space) {
                if range != offsets(item.start, item.end) {
                    item.anchor = Anchor::new(&index.text(&range));
                }
                (item.start, item.end) = (range.start as u64, range.end as u64);
                item.offset_space = Some(OffsetSpace::Preview);
            }
        }
        Self { highlights: normalize_text_highlights(highlights), notes: normalize_notes(notes), index }
    }

    fn use_text(&mut self, doc: &Document) {
        if self.highlights.is_empty() && self.notes.is_empty() {
            self.index = index(doc);
        }
    }

    /// Everything as shown in the preview.
    pub fn marks(&self, doc: &Document) -> Vec<Highlight> {
        let raw = |start: u64, end: u64| {
            let range = doc.text.preview_to_raw(offsets(start, end));
            range.start as u32..range.end as u32
        };
        let highlights = self.highlights.iter().map(|h| Highlight {
            id: h.id.clone(),
            raw: raw(h.start, h.end),
            kind: if h.kind == HighlightKind::Important { MarkKind::Important } else { MarkKind::Normal },
        });
        let notes =
            self.notes.iter().map(|n| Highlight { id: n.id.clone(), raw: raw(n.start, n.end), kind: MarkKind::Note });
        highlights.chain(notes).filter(|h| !h.raw.is_empty()).collect()
    }

    /// Highlight a range, replacing what is highlighted there already.
    pub fn highlight(&mut self, doc: &Document, range: Offsets, kind: HighlightKind) {
        self.use_text(doc);
        let (start, end) = (range.start as u64, range.end as u64);
        let before: Vec<_> = self.highlights.iter().map(|h| (h.id.clone(), h.start, h.end)).collect();
        let mut items = Vec::new();
        for item in std::mem::take(&mut self.highlights) {
            if item.end <= start || item.start >= end || item.offset_space != Some(OffsetSpace::Preview) {
                items.push(item);
                continue;
            }
            for (from, to) in [(item.start, start), (end, item.end)] {
                if from < to {
                    items.push(TextHighlight { id: random_hex(16), start: from, end: to, ..item.clone() });
                }
            }
        }
        let (space, id) = (Some(OffsetSpace::Preview), random_hex(16));
        items.push(TextHighlight { id, start, end, kind, anchor: Anchor::default(), offset_space: space });
        self.highlights = normalize_text_highlights(items);
        for item in &mut self.highlights {
            let same = before.iter().any(|(id, from, to)| *id == item.id && (*from, *to) == (item.start, item.end));
            if item.offset_space == space && !same {
                item.anchor = Anchor::new(&self.index.text(&offsets(item.start, item.end)));
            }
        }
    }

    /// Ids of the highlights that touch a range.
    pub fn highlights_in(&self, range: &Offsets) -> Vec<String> {
        let (start, end) = (range.start as u64, range.end as u64);
        self.highlights.iter().filter(|h| h.start < end && h.end > start).map(|h| h.id.clone()).collect()
    }

    pub fn remove_highlights(&mut self, ids: &[String]) -> bool {
        let before = self.highlights.len();
        self.highlights.retain(|h| !ids.contains(&h.id));
        self.highlights.len() < before
    }

    pub fn add_note(&mut self, doc: &Document, range: Offsets, text: String, size: (u32, u32)) {
        self.use_text(doc);
        let note = Note {
            id: random_hex(16),
            start: range.start as u64,
            end: range.end as u64,
            text,
            dialog_size: Some(size),
            anchor: Anchor::new(&self.index.text(&range)),
            offset_space: Some(OffsetSpace::Preview),
        };
        let notes = std::mem::take(&mut self.notes);
        self.notes = normalize_notes(notes.into_iter().chain([note]));
    }

    pub fn note(&mut self, id: &str) -> Option<&mut Note> {
        self.notes.iter_mut().find(|n| n.id == id)
    }

    pub fn delete_note(&mut self, id: &str) -> bool {
        let before = self.notes.len();
        self.notes.retain(|n| n.id != id);
        self.notes.len() < before
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::parse;

    fn shown(annotations: &Annotations, doc: &Document) -> Vec<String> {
        let marks = annotations.marks(doc);
        marks.iter().map(|m| doc.text.raw[m.raw.start as usize..m.raw.end as usize].to_owned()).collect()
    }

    #[test]
    fn long_highlights_and_old_anchors_stay_as_the_python_app_needs_them() {
        let folder = tempfile::tempdir().unwrap();
        let long: String = (0..200).map(|n| format!("word{n} ")).collect();
        let doc = parse(&format!("A **bold** start of the text.\n\n{long}\n"));
        let old = r#"{"files":{"a.md":[{"id":"h1","start":0,"end":25,"kind":"normal","anchor_text":"A **bold** start of the text.","offset_space":"preview_text_v2"}]}}"#;
        let file = folder.path().join(".mdexplore-highlighting.json");
        std::fs::write(&file, old).unwrap();
        let mut own = Annotations::load(folder.path(), "a.md", &doc);
        let at = doc.text.preview_text().find("word3 ").unwrap();
        own.highlight(&doc, at..at + 900, HighlightKind::Important);
        store::save_text_highlights(folder.path(), "a.md", &own.highlights).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let entries = &saved["files"]["a.md"];
        assert_eq!(entries[0]["anchor_text"], "A **bold** start of the text.");
        assert!(entries[1].get("anchor_text").is_none());
        assert_eq!(entries[1]["anchor_start"].as_str().unwrap().len(), 480);
        // The start is enough to find it again.
        let edited = parse(&format!("New.\n\nA **bold** start of the text.\n\n{long}\n"));
        let again = Annotations::load(folder.path(), "a.md", &edited);
        assert_eq!(shown(&again, &edited), shown(&own, &doc));
    }

    #[test]
    fn a_long_highlight_moves_up_with_its_text() {
        let folder = tempfile::tempdir().unwrap();
        let long: String = (0..200).map(|n| format!("word{n} ")).collect();
        let after = "The text after it goes on for a while, so that there is room below.";
        let above = "A paragraph above that is deleted later.";
        let doc = parse(&format!("# Title\n\n{above}\n\nIntro text.\n\n{long}\n\n{after}\n"));
        let mut own = Annotations::load(folder.path(), "a.md", &doc);
        // From the first word on, and from the middle of the paragraph on.
        for (first, last, kind) in [("word0 ", "word99 ", HighlightKind::Normal), ("word101 ", "word199", HighlightKind::Important)] {
            let text = doc.text.preview_text();
            own.highlight(&doc, text.find(first).unwrap()..text.find(last).unwrap() + last.len(), kind);
        }
        let wanted = shown(&own, &doc);
        assert!(wanted[0].starts_with("word0 word1 ") && wanted[1].ends_with("word199"));
        store::save_text_highlights(folder.path(), "a.md", &own.highlights).unwrap();
        for text in [
            // Without the paragraph, without anything above, and with more text.
            format!("# Title\n\nIntro text.\n\n{long}\n\n{after}\n"),
            format!("{long}\n\n{after}\n"),
            format!("# Title\n\nA first one.\n\n{above}\n\nIntro text.\n\n{long}\n\n{after}\n"),
        ] {
            let edited = parse(&text);
            assert_eq!(shown(&Annotations::load(folder.path(), "a.md", &edited), &edited), wanted);
        }
    }

    #[test]
    fn highlights_split_merge_and_survive_edits() {
        let folder = tempfile::tempdir().unwrap();
        let doc = parse("One two three four five six seven.\n\nNext *paragraph* here.\n");
        let find = |text: &str| {
            let at = doc.text.preview_text().find(text).unwrap();
            at..at + text.len()
        };
        let mut own = Annotations::load(folder.path(), "a.md", &doc);
        own.highlight(&doc, find("two three four five"), HighlightKind::Normal);
        own.highlight(&doc, find("three"), HighlightKind::Important);
        assert_eq!(shown(&own, &doc), ["two ", "three", " four five"]);
        assert_eq!(own.highlights[2].anchor.get(), Some("four five"));
        own.highlight(&doc, find("five six"), HighlightKind::Normal);
        assert_eq!(shown(&own, &doc), ["two ", "three", " four five six"]);
        own.add_note(&doc, find("paragraph"), "Check".into(), (420, 260));
        store::save_text_highlights(folder.path(), "a.md", &own.highlights).unwrap();
        store::save_notes(folder.path(), "a.md", &own.notes).unwrap();

        let edited = parse("A new start.\n\nOne two three four five six seven.\n\nNext *paragraph* here.\n");
        let mut again = Annotations::load(folder.path(), "a.md", &edited);
        assert_eq!(shown(&again, &edited), ["two", "three", "four five six", "paragraph"]);
        let ids = again.highlights_in(&{
            let at = edited.text.preview_text().find("three").unwrap();
            at..at + 5
        });
        assert!(again.remove_highlights(&ids));
        let note = again.notes[0].id.clone();
        assert_eq!(again.note(&note).unwrap().text, "Check");
        assert!(again.delete_note(&note) && !again.delete_note(&note));
        assert_eq!(shown(&again, &edited), ["two", "four five six"]);
    }

    #[test]
    fn long_highlights_keep_their_length() {
        let folder = tempfile::tempdir().unwrap();
        let text = "word ".repeat(300);
        let doc = parse(&text);
        let mut own = Annotations::load(folder.path(), "a.md", &doc);
        own.highlight(&doc, 0..1400, HighlightKind::Normal);
        store::save_text_highlights(folder.path(), "a.md", &own.highlights).unwrap();
        let again = Annotations::load(folder.path(), "a.md", &doc);
        assert_eq!((again.highlights[0].start, again.highlights[0].end), (0, 1400));
        let moved = parse(&format!("Intro\n\n{text}"));
        let again = Annotations::load(folder.path(), "a.md", &moved);
        assert_eq!(again.highlights[0].end - again.highlights[0].start, 1400);
    }
}
