//! Insert a new form control after text selected in the preview, or into a new
//! table column. Port of `mdexplore_app/form_insertion.py`.
//!
//! Existing text is never replaced, and an ambiguous selection is refused.

use crate::forms::{
    DEFAULT_PLACEHOLDER, code_ranges, escape_html, escape_markdown, has_marker_text, is_blank,
    is_punctuation, parse_fields, random_hex, revision, split_lines, static_regex,
};
use crate::search::py_strip;
use regex::{Regex, RegexBuilder};
use std::{ops::Range, sync::LazyLock};

pub const DEFAULT_CHECK_LABEL: &str = "Done";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InsertKind {
    /// Single-line text field.
    Field,
    Check,
}

/// The table cell that contains the selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableCell {
    /// Zero-based source line of the table's header row.
    pub start_line: usize,
    /// Rendered row: 0 is the header, 1 the first body row.
    pub row: usize,
    pub column: usize,
}

/// Text selected in the preview and where its block is in the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub text: String,
    /// Zero-based first source line of the block holding the selection.
    pub start_line: usize,
    /// One past the block's last line.
    pub end_line: usize,
    /// Which occurrence of `text` in the block (or cell) is selected.
    pub occurrence: usize,
    /// How often `text` occurs there, used to detect a mapping mismatch.
    pub occurrences: usize,
    pub table: Option<TableCell>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InsertRequest {
    /// [`revision`] of the source the selection was made in.
    pub revision: String,
    pub kind: InsertKind,
    /// Placeholder or checkbox label; `None` or blank uses the default.
    pub label: Option<String>,
    /// Put the control into a new column to the right of the selected cell.
    pub new_column: bool,
    pub selection: Selection,
}

/// Byte ranges of a GFM row's cells; escaped pipes are content.
pub fn cells(line: &str) -> Vec<Range<usize>> {
    let mut cuts = Vec::new();
    let mut backslashes = 0;
    for (index, byte) in line.bytes().enumerate() {
        if byte == b'|' && backslashes % 2 == 0 {
            cuts.push(index);
        }
        backslashes = if byte == b'\\' { backslashes + 1 } else { 0 };
    }
    let (Some(&first), Some(&last)) = (cuts.first(), cuts.last()) else {
        return Vec::new();
    };
    let mut result = Vec::with_capacity(cuts.len() + 1);
    if !is_blank(line[..first].trim_start_matches('\u{feff}')) {
        result.push(0..first);
    }
    result.extend(cuts.windows(2).map(|pair| pair[0] + 1..pair[1]));
    if !is_blank(&line[last + 1..]) {
        result.push(last + 1..line.len());
    }
    result
}

/// Return the source with the requested control inserted.
///
/// # Errors
/// A stale revision, an invalid label, or a selection that cannot be mapped to
/// ordinary Markdown text without doubt.
pub fn apply_insert(source: &str, request: &InsertRequest) -> Result<String, String> {
    apply_insert_with(source, request, || random_hex(8))
}

/// [`apply_insert`] with a chosen generator for the unique part of the new
/// field id (`field-<identity>`). It is called once, for valid requests only.
pub fn apply_insert_with(
    source: &str,
    request: &InsertRequest,
    identity: impl FnOnce() -> String,
) -> Result<String, String> {
    const RAGGED: &str = "Normalize ragged table rows in the source before inserting.";
    if request.revision != revision(source) {
        return Err("The file changed. Refresh before inserting a field.".into());
    }
    let default_label = match request.kind {
        InsertKind::Field => DEFAULT_PLACEHOLDER,
        InsertKind::Check => DEFAULT_CHECK_LABEL,
    };
    let label = request.label.as_deref().unwrap_or(default_label);
    if label.chars().count() > 200 || label.contains(['\r', '\n']) || has_marker_text(label) {
        return Err(
            "Use a single-line label of up to 200 characters without form markers.".into(),
        );
    }
    let label = match py_strip(label) {
        "" => default_label,
        label => label,
    };
    let selection = &request.selection;
    if is_blank(&selection.text) || selection.text.chars().count() > 20_000 {
        return Err("Select text in one paragraph or table cell first.".into());
    }
    let lines = split_lines(source);
    if selection.start_line >= selection.end_line || selection.end_line > lines.len() {
        return Err(
            "Cannot locate this selection in Markdown. Select a shorter text span.".into(),
        );
    }
    let line_start = |line: usize| lines[..line].iter().map(|l| l.len()).sum::<usize>();
    let start = line_start(selection.start_line);
    let block: usize = lines[selection.start_line..selection.end_line]
        .iter()
        .map(|line| line.len())
        .sum();
    let mut segment = start..start + block;

    let mut table = None;
    if let Some(cell) = selection.table {
        let rows = TableRows::locate(&lines, cell)?;
        let bounds = cells(row_text(lines[rows.selected]));
        if bounds.len() != rows.width {
            return Err(RAGGED.into());
        }
        let row_start = line_start(rows.selected);
        let bound = &bounds[cell.column];
        segment = row_start + bound.start..row_start + bound.end;
        table = Some((rows, cell));
    }

    let target = locate_text(&source[segment.clone()], selection)
        .map(|found| segment.start + found.start..segment.start + found.end)
        .ok_or(
            "Selection cannot be mapped unambiguously. Select a shorter plain-text span within one cell or paragraph.",
        )?;
    let overlaps = |range: &Range<usize>| range.start < target.end && range.end > target.start;
    let fields = parse_fields(source)?;
    if code_ranges(source).iter().any(overlaps) || fields.iter().any(|f| overlaps(&f.range)) {
        return Err("Choose ordinary text outside code and existing form controls.".into());
    }

    let id = identity();
    let element = match request.kind {
        InsertKind::Field => {
            let placeholder = escape_html(label)
                .replace('|', "&#124;")
                .replace('`', "&#96;");
            format!(
                r#"<!-- mdform:field id="field-{id}" placeholder="{placeholder}" -->____<!-- /mdform -->"#
            )
        }
        InsertKind::Check => {
            let label = escape_markdown(label);
            format!(r#"<!-- mdform:check id="field-{id}" -->[ ] {label}<!-- /mdform -->"#)
        }
    };
    let updated = if !request.new_column {
        format!(
            "{} {element}{}",
            &source[..target.end],
            &source[target.end..]
        )
    } else {
        let (rows, cell) = table.ok_or("Select text within one table cell to add a column.")?;
        let mut updated = String::with_capacity(source.len() + element.len() + 256);
        for (index, line) in lines.iter().enumerate() {
            if !rows.lines.contains(&index) {
                updated.push_str(line);
                continue;
            }
            let bounds = cells(row_text(line));
            if bounds.len() != rows.width {
                return Err(RAGGED.into());
            }
            let value = if index == rows.lines.start + 1 {
                "---"
            } else if index == rows.selected {
                &element
            } else {
                ""
            };
            let (before, after) = line.split_at(bounds[cell.column].end);
            updated.push_str(&format!("{before} | {value} {after}"));
        }
        updated
    };
    parse_fields(&updated)?;
    Ok(updated)
}

fn row_text(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

/// A pipe table in the source.
struct TableRows {
    /// Header, delimiter and body lines.
    lines: Range<usize>,
    /// Line of the selected row.
    selected: usize,
    width: usize,
}

impl TableRows {
    fn locate(lines: &[&str], cell: TableCell) -> Result<Self, String> {
        static DELIMITER: LazyLock<Regex> =
            LazyLock::new(|| static_regex(r"\A[\s\x1c-\x1f]*:?-+:?[\s\x1c-\x1f]*\z"));
        let top = cell.start_line;
        let (Some(header), Some(delimiter)) =
            (lines.get(top), top.checked_add(1).and_then(|n| lines.get(n)))
        else {
            return Err("Cannot locate the selected Markdown table.".into());
        };
        let width = cells(row_text(header)).len();
        let delimiter = row_text(delimiter);
        let delimiters = cells(delimiter);
        if width == 0
            || width != delimiters.len()
            || cell.column >= width
            || !delimiters
                .into_iter()
                .all(|range| DELIMITER.is_match(&delimiter[range]))
        {
            return Err("Only ordinary pipe tables support column insertion.".into());
        }
        let body = lines[top + 2..]
            .iter()
            .take_while(|line| !is_blank(line) && !cells(row_text(line)).is_empty())
            .count();
        let selected = match cell.row {
            0 => Some(top),
            row => row.checked_sub(1).filter(|n| *n < body).map(|n| top + 2 + n),
        };
        Ok(Self {
            lines: top..top + 2 + body,
            selected: selected.ok_or("The selected table row is not present in the source.")?,
            width,
        })
    }
}

/// Find the selected occurrence. Punctuation may be backslash-escaped in the
/// source; any other difference between preview and source is a mismatch.
fn locate_text(segment: &str, selection: &Selection) -> Option<Range<usize>> {
    let mut pattern = String::new();
    for c in selection.text.chars() {
        if is_punctuation(c) {
            pattern.push_str(r"\\?");
        }
        pattern.push_str(&format!("\\x{{{:x}}}", c as u32));
    }
    let regex = RegexBuilder::new(&pattern)
        .size_limit(1 << 30)
        .build()
        .ok()?;
    let mut found = None;
    let mut total = 0;
    for (index, item) in regex.find_iter(segment).enumerate() {
        if index == selection.occurrence {
            found = Some(item.range());
        }
        total += 1;
    }
    found.filter(|_| total == selection.occurrences)
}
