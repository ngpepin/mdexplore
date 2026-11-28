use pulldown_cmark::{Event, Options, Parser, Tag};
use regex::Regex;
use serde_json::Value;
use std::{
    collections::HashSet,
    fs::{self, OpenOptions},
    io::{self, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::LazyLock,
};

static MARKER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"<!--\s*(?:mdform:(field|text|check)\s+id="([A-Za-z][A-Za-z0-9_-]{0,63})"(?:\s+placeholder="([^"<>]*)")?\s*|/mdform\s*)-->"#).unwrap()
});
static CHECK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\s*(?:- +)?\[)([ xX])(\][^\r\n]*\s*)$").unwrap());
const PUNCT: &str = "\\`*_{}[]<>()#+.!|~$>-";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Field,
    Text,
    Check,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub id: String,
    pub kind: Kind,
    pub placeholder: String,
    pub label: String,
    pub region: Range<usize>,
    pub content: Range<usize>,
    pub value: Value,
    check_offset: Option<usize>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn unescape(input: &str) -> String {
    let mut chars = input.chars().peekable();
    let mut output = String::new();
    while let Some(ch) = chars.next() {
        if ch == '\\' && chars.peek().is_some_and(|c| PUNCT.contains(*c)) {
            output.push(chars.next().unwrap());
        } else {
            output.push(ch);
        }
    }
    output
}

pub fn parse(source: &str) -> io::Result<Vec<Field>> {
    if !source.contains("mdform") {
        return Ok(Vec::new());
    }
    let excluded: Vec<_> = Parser::new_ext(source, Options::all())
        .into_offset_iter()
        .filter_map(|(event, range)| match event {
            Event::Start(Tag::CodeBlock(_)) | Event::Code(_) => Some(range),
            _ => None,
        })
        .collect();
    let mut fields = Vec::new();
    let mut ids = HashSet::new();
    let mut active: Option<Field> = None;
    for capture in MARKER.captures_iter(source) {
        let marker = capture.get(0).unwrap();
        if excluded.iter().any(|r| r.contains(&marker.start())) {
            continue;
        }
        if let Some(kind) = capture.get(1) {
            let id = capture[2].to_owned();
            if active.is_some() || !ids.insert(id.clone()) {
                return Err(invalid("Nested or duplicate form marker"));
            }
            active = Some(Field {
                id,
                kind: match kind.as_str() {
                    "check" => Kind::Check,
                    "text" => Kind::Text,
                    _ => Kind::Field,
                },
                placeholder: capture
                    .get(3)
                    .map(|m| m.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("Click to fill in")
                    .to_owned(),
                label: String::new(),
                region: marker.start()..marker.end(),
                content: marker.end()..marker.end(),
                value: Value::Null,
                check_offset: None,
            });
        } else {
            let mut field = active
                .take()
                .ok_or_else(|| invalid("Unmatched closing form marker"))?;
            field.region.end = marker.end();
            field.content.end = marker.start();
            let raw = &source[field.content.clone()];
            if field.kind == Kind::Check {
                let check = CHECK
                    .captures(raw)
                    .ok_or_else(|| invalid("A check region must contain one checkbox"))?;
                field.check_offset = Some(field.content.start + check.get(2).unwrap().start());
                field.value = Value::Bool(check[2].eq_ignore_ascii_case("x"));
                field.label = unescape(check[3][1..].trim());
                if field.label.is_empty() {
                    field.label = field.id.clone();
                }
            } else {
                if field.kind == Kind::Field && raw.contains(['\r', '\n']) {
                    return Err(invalid("Use mdform:text for multiline fields"));
                }
                let value = unescape(raw.trim());
                field.value = Value::String(if value == "____" {
                    String::new()
                } else {
                    value
                });
            }
            fields.push(field);
        }
    }
    if active.is_some() {
        return Err(invalid("Unclosed form marker"));
    }
    Ok(fields)
}

pub fn apply(source: &str, id: &str, value: &Value) -> io::Result<String> {
    let field = parse(source)?
        .into_iter()
        .find(|f| f.id == id)
        .ok_or_else(|| invalid("Unknown editable field"))?;
    let mut output = source.to_owned();
    if field.kind == Kind::Check {
        let checked = value
            .as_bool()
            .ok_or_else(|| invalid("Expected checkbox boolean"))?;
        let offset = field.check_offset.unwrap();
        output.replace_range(offset..offset + 1, if checked { "x" } else { " " });
    } else {
        let text = value
            .as_str()
            .ok_or_else(|| invalid("Expected field text"))?;
        if text.chars().count() > 20_000
            || text.contains('\0')
            || text.contains("<!--")
            || text.contains("-->")
            || text.to_ascii_lowercase().contains("mdform:")
        {
            return Err(invalid("Invalid field text"));
        }
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        if field.kind == Kind::Field && text.contains('\n') {
            return Err(invalid("Expected single-line field"));
        }
        let mut escaped = String::new();
        for ch in text.chars() {
            if PUNCT.contains(ch) {
                escaped.push('\\');
            }
            escaped.push(ch);
        }
        if escaped.trim().is_empty() {
            escaped = "____".to_owned();
        }
        output.replace_range(field.content, &escaped);
    }
    Ok(output)
}

struct SaveLock(PathBuf);
impl Drop for SaveLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// The exact original source is the revision token, avoiding hash collisions.
/// Reject stale edits and preserve the first original file snapshot.
pub fn save(path: &Path, expected_source: &str, id: &str, value: &Value) -> io::Result<String> {
    let path = path.canonicalize()?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| invalid("Invalid file name"))?
        .to_ascii_lowercase();
    if !(name.ends_with(".md") || name.ends_with(".markdown")) || name.ends_with(".preedit.md") {
        return Err(invalid("Only original Markdown files can be edited"));
    }
    let mut lock_path = path.as_os_str().to_os_string();
    lock_path.push(".mdform.lock");
    let lock_path = PathBuf::from(lock_path);
    let _handle = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)?;
    let _guard = SaveLock(lock_path);
    let original = fs::read(&path)?;
    if original != expected_source.as_bytes() {
        return Err(invalid("File changed; refresh before saving"));
    }
    let updated = apply(expected_source, id, value)?;
    if updated == expected_source {
        return Ok(updated);
    }
    let mode = fs::metadata(&path)?.permissions();
    let backup = path.with_extension("preedit.md");
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&backup)
    {
        Ok(mut file) => {
            if let Err(error) = file
                .set_permissions(mode.clone())
                .and_then(|_| file.write_all(&original))
                .and_then(|_| file.sync_all())
            {
                drop(file);
                let _ = fs::remove_file(&backup);
                return Err(error);
            }
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            let meta = fs::symlink_metadata(&backup)?;
            if !meta.file_type().is_file() {
                return Err(invalid("Backup is not a regular file"));
            }
        }
        Err(error) => return Err(error),
    }
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    temp.as_file().set_permissions(mode)?;
    temp.write_all(updated.as_bytes())?;
    temp.as_file().sync_all()?;
    if fs::read(&path)? != original {
        return Err(invalid("File changed during save"));
    }
    temp.persist(&path).map_err(|e| e.error)?;
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_validation_and_escaping() {
        let s = r#"<!-- mdform:field id="name" -->____<!-- /mdform -->"#;
        assert_eq!(parse(s).unwrap()[0].value, "");
        let edited = apply(s, "name", &Value::String("A * B".into())).unwrap();
        assert!(edited.contains("A \\* B"));
        assert_eq!(parse(&edited).unwrap()[0].value, "A * B");
        assert!(apply(s, "name", &Value::String("a\nb".into())).is_err());
        assert!(parse(&format!("{s}\n{s}")).is_err());
        assert!(parse(&format!("```md\n{s}\n```\n")).unwrap().is_empty());
    }
    #[test]
    fn backup_and_stale_guard() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("form.md");
        let original = r#"<!-- mdform:check id="done" -->[ ] Done<!-- /mdform -->"#;
        fs::write(&path, original).unwrap();
        let edited = save(&path, original, "done", &Value::Bool(true)).unwrap();
        assert!(edited.contains("[x] Done"));
        assert!(save(&path, original, "done", &Value::Bool(false)).is_err());
        save(&path, &edited, "done", &Value::Bool(false)).unwrap();
        assert_eq!(
            fs::read_to_string(path.with_extension("preedit.md")).unwrap(),
            original
        );
    }
}
