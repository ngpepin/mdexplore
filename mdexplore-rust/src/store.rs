//! Configuration file and per-directory sidecars shared with the Python app.
//!
//! Ports `file_coordination.py`, `highlight_labels.py` and the persistence
//! parts of `mdexplore.py` and `file_tree.py`. Files are byte-identical to the
//! ones Python writes, and locks use the same files and `flock`, so both
//! applications can run at the same time.

use crate::search::py_strip;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    ffi::OsString,
    fmt::Write as _,
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, Write as _},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const VIEWS_FILE_NAME: &str = ".mdexplore-views.json";
pub const HIGHLIGHTING_FILE_NAME: &str = ".mdexplore-highlighting.json";
pub const NOTES_FILE_NAME: &str = ".mdexplore-notes.json";

/// Name of a program's per-directory file, such as `.mdexplore-colors.json`.
pub fn sidecar(app: &str, kind: &str) -> String {
    format!(".{app}-{kind}.json")
}

pub const MAX_RECENT_ROOTS: usize = 35;
/// How long a root must be active before leaving it records it.
pub const MIN_RECENT_ROOT_DWELL: Duration = Duration::from_secs(30);
const CONFIG_LOCK_STALE: Duration = Duration::from_secs(120);

const ZOOM_RESET: f64 = 1.0;

// ---------------------------------------------------------------------------
// JSON exactly as Python's `json` module reads and writes it

/// Text that may contain lone surrogates, which Python keeps and `String`
/// cannot: UTF-8 generalized to all code points, ordered like Python strings.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Text(Vec<u8>);

impl Text {
    fn push(&mut self, code: u32) {
        match char::from_u32(code) {
            Some(c) => self.0.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
            None => self.0.extend([
                0xe0 | (code >> 12) as u8 & 0x0f,
                0x80 | (code >> 6) as u8 & 0x3f,
                0x80 | code as u8 & 0x3f,
            ]),
        }
    }

    /// The text with each lone surrogate replaced by U+FFFD.
    fn to_text(&self) -> String {
        let mut out = String::with_capacity(self.0.len());
        self.visit(|item| out.push(item.unwrap_or('\u{fffd}')));
        out
    }

    /// Visit all characters; a lone surrogate is passed as its code.
    fn visit(&self, mut each: impl FnMut(Result<char, u32>)) {
        // Surrogates are the only invalid sequences, always three bytes long.
        let mut pending = Vec::new();
        for chunk in self.0.utf8_chunks() {
            chunk.valid().chars().for_each(|c| each(Ok(c)));
            pending.extend(chunk.invalid().iter().map(|byte| u32::from(*byte)));
            if let [a, b, c] = pending[..] {
                each(Err((a & 0x0f) << 12 | (b & 0x3f) << 6 | c & 0x3f));
                pending.clear();
            }
        }
    }
}

impl From<&str> for Text {
    fn from(text: &str) -> Self {
        Self(text.as_bytes().to_vec())
    }
}

/// A JSON value without the losses of `serde_json::Value`: integers of any
/// size, `NaN` and infinities, lone surrogates and object order survive.
#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(Text),
    Array(Vec<Json>),
    Object(Vec<(Text, Json)>),
}

impl Json {
    fn str(text: &str) -> Self {
        Self::Str(text.into())
    }

    fn get(&self, key: &str) -> Option<&Json> {
        let Self::Object(entries) = self else {
            return None;
        };
        entries
            .iter()
            .find(|(name, _)| name.0 == key.as_bytes())
            .map(|(_, value)| value)
    }

    /// Text of a string value; lone surrogates become U+FFFD.
    fn as_text(&self) -> Option<String> {
        match self {
            Self::Str(text) => Some(text.to_text()),
            _ => None,
        }
    }

    /// Python truth value.
    fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(value) => *value,
            Self::Int(digits) => digits != "0",
            Self::Float(value) => *value != 0.0,
            Self::Str(text) => !text.0.is_empty(),
            Self::Array(items) => !items.is_empty(),
            Self::Object(entries) => !entries.is_empty(),
        }
    }

    /// `int(value)`, where Python would not raise.
    fn to_int(&self) -> Option<i128> {
        match self {
            Self::Bool(value) => Some(i128::from(*value)),
            Self::Int(digits) => digits.parse().ok(),
            Self::Float(value) => value.is_finite().then_some(*value as i128),
            Self::Str(text) => python_number(&text.to_text())?.parse().ok(),
            _ => None,
        }
    }

    /// `float(value)`, where Python would not raise.
    fn to_float(&self) -> Option<f64> {
        match self {
            Self::Bool(value) => Some(f64::from(u8::from(*value))),
            Self::Int(digits) => digits.parse().ok(),
            Self::Float(value) => Some(*value),
            Self::Str(text) => python_number(&text.to_text())?.parse().ok(),
            _ => None,
        }
    }

    fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(*value),
            Value::Number(number) => match (number.as_i64(), number.as_u64()) {
                (Some(int), _) => Self::Int(int.to_string()),
                (None, Some(int)) => Self::Int(int.to_string()),
                _ => Self::Float(number.as_f64().unwrap_or(f64::NAN)),
            },
            Value::String(text) => Self::str(text),
            Value::Array(items) => Self::Array(items.iter().map(Self::from_value).collect()),
            Value::Object(map) => Self::Object(
                map.iter()
                    .map(|(name, value)| (name.as_str().into(), Self::from_value(value)))
                    .collect(),
            ),
        }
    }

    /// The nearest `serde_json` value: integers beyond 64 bits become floats,
    /// `NaN` and infinities become null.
    fn to_value(&self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(value) => Value::Bool(*value),
            Self::Int(digits) => digits
                .parse::<i64>()
                .map(Value::from)
                .or_else(|_| digits.parse::<u64>().map(Value::from))
                .unwrap_or_else(|_| digits.parse::<f64>().map_or(Value::Null, Value::from)),
            Self::Float(value) => Value::from(*value),
            Self::Str(text) => Value::String(text.to_text()),
            Self::Array(items) => Value::Array(items.iter().map(Self::to_value).collect()),
            Self::Object(entries) => Value::Object(
                entries
                    .iter()
                    .map(|(name, value)| (name.to_text(), value.to_value()))
                    .collect(),
            ),
        }
    }

    /// `json.dumps(self, indent=2, sort_keys=sorted, ensure_ascii=ascii)` plus
    /// a final newline.
    fn dump(&self, sorted: bool, ascii: bool) -> String {
        let mut out = String::new();
        self.write(&mut out, 0, sorted, ascii);
        out.push('\n');
        out
    }

    fn write(&self, out: &mut String, level: usize, sorted: bool, ascii: bool) {
        let new_line = |out: &mut String, level: usize| {
            out.push('\n');
            out.extend(std::iter::repeat_n("  ", level));
        };
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Int(digits) => out.push_str(digits),
            Self::Float(value) => out.push_str(&python_float(*value)),
            Self::Str(text) => write_string(out, text, ascii),
            Self::Array(items) if items.is_empty() => out.push_str("[]"),
            Self::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    out.push_str(if index > 0 { "," } else { "" });
                    new_line(out, level + 1);
                    item.write(out, level + 1, sorted, ascii);
                }
                new_line(out, level);
                out.push(']');
            }
            Self::Object(entries) if entries.is_empty() => out.push_str("{}"),
            Self::Object(entries) => {
                let mut entries: Vec<_> = entries.iter().collect();
                if sorted {
                    entries.sort_by(|a, b| a.0.cmp(&b.0));
                }
                out.push('{');
                for (index, (name, value)) in entries.into_iter().enumerate() {
                    out.push_str(if index > 0 { "," } else { "" });
                    new_line(out, level + 1);
                    write_string(out, name, ascii);
                    out.push_str(": ");
                    value.write(out, level + 1, sorted, ascii);
                }
                new_line(out, level);
                out.push('}');
            }
        }
    }
}

fn write_string(out: &mut String, text: &Text, ascii: bool) {
    out.push('"');
    text.visit(|item| match item {
        Ok('"') => out.push_str("\\\""),
        Ok('\\') => out.push_str("\\\\"),
        Ok('\n') => out.push_str("\\n"),
        Ok('\r') => out.push_str("\\r"),
        Ok('\t') => out.push_str("\\t"),
        Ok('\u{8}') => out.push_str("\\b"),
        Ok('\u{c}') => out.push_str("\\f"),
        Ok(c) if c < ' ' || (ascii && c > '~') => {
            for unit in c.encode_utf16(&mut [0; 2]) {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
        Ok(c) => out.push(c),
        // Python cannot save this in a file without ASCII escaping.
        Err(code) => {
            let _ = write!(out, "\\u{code:04x}");
        }
    });
    out.push('"');
}

/// `float.__repr__`, with the names `json` uses for non-finite numbers.
fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    let mut scientific = format!("{:e}", value.abs());
    // Rust and Python agree on how many digits are needed. When two such
    // numbers are equally close, Python takes the one with an even last digit,
    // as Rust's formatting with a given precision does.
    let digit_count = scientific.bytes().take_while(|b| *b != b'e');
    let precision = digit_count.filter(u8::is_ascii_digit).count() - 1;
    let nearest = format!("{:.precision$e}", value.abs());
    if nearest.parse() == Ok(value.abs()) {
        scientific = nearest;
    }
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let digits = mantissa.replace('.', "");
    let point = exponent.parse::<i32>().unwrap_or(0) + 1;
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let count = digits.len() as i32;
    let zeros = |n: i32| "0".repeat(n.max(0) as usize);
    let body = if !(-3..=16).contains(&point) {
        let (first, rest) = digits.split_at(1);
        let dot = if rest.is_empty() { "" } else { "." };
        let exponent = point - 1;
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!("{first}{dot}{rest}e{exponent_sign}{:02}", exponent.abs())
    } else if point <= 0 {
        format!("0.{}{digits}", zeros(-point))
    } else if point >= count {
        format!("{digits}{}.0", zeros(point - count))
    } else {
        let (whole, fraction) = digits.split_at(point as usize);
        format!("{whole}.{fraction}")
    };
    format!("{sign}{body}")
}

/// Numeric text accepted by `int()`/`float()`, ready for Rust's parser: white
/// space around it and single underscores between digits are dropped.
fn python_number(text: &str) -> Option<String> {
    let text = py_strip(text);
    let bytes = text.as_bytes();
    for (index, _) in text.match_indices('_') {
        let digit = |at: Option<usize>| {
            at.and_then(|at| bytes.get(at))
                .is_some_and(u8::is_ascii_digit)
        };
        if !digit(index.checked_sub(1)) || !digit(Some(index + 1)) {
            return None;
        }
    }
    Some(text.replace('_', ""))
}

/// Parser with the rules of `json.loads`.
struct JsonParser<'a> {
    text: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(text: &'a str) -> Option<Json> {
        let mut parser = Self {
            text,
            pos: 0,
            depth: 0,
        };
        let value = parser.value()?;
        parser.skip_space();
        (parser.pos == text.len()).then_some(value)
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.text.as_bytes()[self.pos..].starts_with(token.as_bytes());
        if found {
            self.pos += token.len();
        }
        found
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Option<Json> {
        self.skip_space();
        match self.peek()? {
            b'"' => self.string().map(Json::Str),
            b'[' | b'{' => {
                // Python gives up on deep nesting as well (RecursionError).
                self.depth += 1;
                if self.depth > 900 {
                    return None;
                }
                let value = if self.eat("[") {
                    self.array()
                } else {
                    self.eat("{");
                    self.object()
                };
                self.depth -= 1;
                value
            }
            _ if self.eat("null") => Some(Json::Null),
            _ if self.eat("true") => Some(Json::Bool(true)),
            _ if self.eat("false") => Some(Json::Bool(false)),
            _ if self.eat("NaN") => Some(Json::Float(f64::NAN)),
            _ if self.eat("Infinity") => Some(Json::Float(f64::INFINITY)),
            _ if self.eat("-Infinity") => Some(Json::Float(f64::NEG_INFINITY)),
            _ => self.number(),
        }
    }

    fn digits(&mut self) -> bool {
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        self.pos > start
    }

    fn number(&mut self) -> Option<Json> {
        let start = self.pos;
        self.eat("-");
        if !self.eat("0") && !self.digits() {
            return None;
        }
        let int_end = self.pos;
        if self.eat(".") && !self.digits() {
            self.pos = int_end;
        }
        let fraction_end = self.pos;
        if self.eat("e") || self.eat("E") {
            if !self.eat("+") {
                self.eat("-");
            }
            if !self.digits() {
                self.pos = fraction_end;
            }
        }
        let text = &self.text[start..self.pos];
        if self.pos > int_end {
            return text.parse().ok().map(Json::Float);
        }
        Some(Json::Int(if text == "-0" { "0" } else { text }.into()))
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.text.as_bytes().get(self.pos..self.pos + 4)?;
        self.pos += 4;
        digits.iter().try_fold(0, |code, digit| {
            Some(code << 4 | char::from(*digit).to_digit(16)?)
        })
    }

    fn string(&mut self) -> Option<Text> {
        self.pos += 1;
        let mut out = Text(Vec::new());
        loop {
            let run = self.text.as_bytes()[self.pos..]
                .iter()
                .position(|b| matches!(b, b'"' | b'\\' | 0..=0x1f))?;
            out.0
                .extend_from_slice(&self.text.as_bytes()[self.pos..self.pos + run]);
            self.pos += run;
            if self.eat("\"") {
                return Some(out);
            }
            if !self.eat("\\") {
                return None; // Raw control character.
            }
            let escape = self.peek()?;
            self.pos += 1;
            let code = match escape {
                b'"' | b'\\' | b'/' => u32::from(escape),
                b'b' => 0x08,
                b'f' => 0x0c,
                b'n' => 0x0a,
                b'r' => 0x0d,
                b't' => 0x09,
                b'u' => {
                    let high = self.hex4()?;
                    let after_high = self.pos;
                    if (0xd800..0xdc00).contains(&high) && self.eat("\\u") {
                        match self.hex4() {
                            Some(low @ 0xdc00..0xe000) => {
                                0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)
                            }
                            _ => {
                                self.pos = after_high;
                                high
                            }
                        }
                    } else {
                        high
                    }
                }
                _ => return None,
            };
            out.push(code);
        }
    }

    fn array(&mut self) -> Option<Json> {
        let mut items = Vec::new();
        self.skip_space();
        if self.eat("]") {
            return Some(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_space();
            if self.eat("]") {
                return Some(Json::Array(items));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }

    fn object(&mut self) -> Option<Json> {
        let mut entries: Vec<(Text, Json)> = Vec::new();
        let mut index: HashMap<Text, usize> = HashMap::new();
        self.skip_space();
        if self.eat("}") {
            return Some(Json::Object(entries));
        }
        loop {
            self.skip_space();
            if self.peek() != Some(b'"') {
                return None;
            }
            let name = self.string()?;
            self.skip_space();
            if !self.eat(":") {
                return None;
            }
            let value = self.value()?;
            // A repeated key keeps its place and takes the last value.
            match index.get(&name) {
                Some(at) => entries[*at].1 = value,
                None => {
                    index.insert(name.clone(), entries.len());
                    entries.push((name, value));
                }
            }
            self.skip_space();
            if self.eat("}") {
                return Some(Json::Object(entries));
            }
            if !self.eat(",") {
                return None;
            }
        }
    }
}

/// Read a JSON file; anything unreadable is `None`.
fn read_json(path: &Path) -> Option<Json> {
    JsonParser::parse(&fs::read_to_string(path).ok()?)
}

// ---------------------------------------------------------------------------
// Locks and atomic writes

/// How [`advisory_file_lock`] waits.
#[derive(Clone, Copy)]
pub struct LockOptions<'a> {
    /// Exclusive (writer) or shared (reader) lock.
    pub exclusive: bool,
    /// Wait for a busy lock.
    pub blocking: bool,
    /// Give up waiting after this long.
    pub timeout: Option<Duration>,
    /// Polled while waiting; `true` gives up.
    pub should_abort: Option<&'a (dyn Fn() -> bool + 'a)>,
    pub poll_interval: Duration,
}

impl Default for LockOptions<'_> {
    fn default() -> Self {
        Self {
            exclusive: true,
            blocking: true,
            timeout: None,
            should_abort: None,
            poll_interval: Duration::from_millis(10),
        }
    }
}

/// A held advisory lock, released on drop. The lock file itself stays.
#[derive(Debug)]
pub struct FileLock(File);

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// Take a `flock` lock on `lock_path`, creating the file (and its directory).
/// `None` means the lock is busy, waiting was given up, or the file cannot be
/// opened.
pub fn advisory_file_lock(lock_path: &Path, options: &LockOptions) -> Option<FileLock> {
    if let Some(parent) = lock_path.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(lock_path)
        .ok()?;
    let polling = options.timeout.is_some() || options.should_abort.is_some();
    if options.blocking && !polling {
        loop {
            let result = if options.exclusive {
                file.lock()
            } else {
                file.lock_shared()
            };
            match result {
                Ok(()) => return Some(FileLock(file)),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
    }
    let started = Instant::now();
    loop {
        if options.blocking && options.should_abort.is_some_and(|abort| abort()) {
            return None;
        }
        let result = if options.exclusive {
            file.try_lock()
        } else {
            file.try_lock_shared()
        };
        match result {
            Ok(()) => return Some(FileLock(file)),
            Err(TryLockError::Error(_)) => return None,
            Err(TryLockError::WouldBlock) => {}
        }
        if !options.blocking || options.timeout.is_some_and(|t| started.elapsed() >= t) {
            return None;
        }
        thread::sleep(options.poll_interval.max(Duration::from_millis(1)));
    }
}

/// `<path><suffix>` in the same directory.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    name.into()
}

/// Replace a text file atomically through a uniquely named temporary file.
///
/// # Errors
/// Any I/O failure; the previous file is then intact.
pub fn atomic_write_text(path: &Path, text: &str) -> io::Result<()> {
    static LAST: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    // Threads writing at the same instant still get different names.
    let last = LAST.fetch_max(now, Ordering::Relaxed);
    let stamp = if now > last {
        now
    } else {
        LAST.fetch_add(1, Ordering::Relaxed) + 1
    };
    let mut name = OsString::from(".");
    name.push(path.file_name().unwrap_or_default());
    name.push(format!(".tmp.{}.{stamp}", std::process::id()));
    let temporary = path.with_file_name(name);
    let result = fs::write(&temporary, text).and_then(|()| fs::rename(&temporary, path));
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Generic `{"files": {...}}` sidecars

type Files = BTreeMap<Text, Json>;

fn read_files(path: &Path) -> Files {
    let Some(payload) = read_json(path) else {
        return Files::new();
    };
    let files = payload.get("files").unwrap_or(&payload);
    match files {
        Json::Object(entries) => entries.iter().cloned().collect(),
        _ => Files::new(),
    }
}

fn public_files(files: &Files) -> BTreeMap<String, Value> {
    files
        .iter()
        .map(|(name, value)| (name.to_text(), value.to_value()))
        .collect()
}

/// Change a sidecar under its cross-process lock (`<path>.lock`).
fn change_files(path: &Path, change: impl FnOnce(&mut Files)) -> io::Result<Files> {
    let lock_path = with_suffix(path, ".lock");
    let _lock = advisory_file_lock(&lock_path, &LockOptions::default()).ok_or_else(|| {
        io::Error::other(format!(
            "Unable to acquire sidecar lock: {}",
            lock_path.display()
        ))
    })?;
    let mut files = read_files(path);
    change(&mut files);
    if files.is_empty() {
        remove_if_present(path)?;
    } else {
        let entries = files
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        let payload = Json::Object(vec![("files".into(), Json::Object(entries))]);
        atomic_write_text(path, &payload.dump(true, true))?;
    }
    Ok(files)
}

fn set_entry(files: &mut Files, name: &str, value: Option<Json>) {
    match value {
        None | Some(Json::Null) => files.remove(&name.into()),
        Some(value) => files.insert(name.into(), value),
    };
}

/// Read a wrapped (`{"files": {...}}`) or legacy flat sidecar. An unreadable
/// file is empty.
pub fn load_files_payload(path: &Path) -> BTreeMap<String, Value> {
    public_files(&read_files(path))
}

/// Merge entries into a sidecar under its lock and return the committed state.
/// `None` (or JSON null) deletes an entry; `replace_all` drops everything else.
/// The file is removed when no entry is left.
///
/// # Errors
/// The lock or the file cannot be written.
pub fn update_files_sidecar(
    path: &Path,
    updates: impl IntoIterator<Item = (String, Option<Value>)>,
    replace_all: bool,
) -> io::Result<BTreeMap<String, Value>> {
    let files = change_files(path, |files| {
        if replace_all {
            files.clear();
        }
        for (name, value) in updates {
            set_entry(files, &name, value.as_ref().map(Json::from_value));
        }
    })?;
    Ok(public_files(&files))
}

/// Transform one entry from its latest value while the sidecar is locked.
/// Returning `None` deletes it. Yields the committed entry and state.
///
/// # Errors
/// The lock or the file cannot be written.
pub fn transform_files_sidecar_entry(
    path: &Path,
    name: &str,
    transform: impl FnOnce(Option<Value>) -> Option<Value>,
) -> io::Result<(Option<Value>, BTreeMap<String, Value>)> {
    let files = change_files(path, |files| {
        let current = files
            .get(&name.into())
            .filter(|value| **value != Json::Null)
            .map(Json::to_value);
        let updated = transform(current.clone());
        // An untouched entry keeps the parts a `Value` cannot express.
        if updated.is_none() || updated != current {
            set_entry(files, name, updated.as_ref().map(Json::from_value));
        }
    })?;
    let public = public_files(&files);
    Ok((public.get(name).cloned(), public))
}

/// Entries for `.md` files in file order, by base name. Entries that `read`
/// rejects are skipped.
fn markdown_entries<'a, T>(
    files: impl IntoIterator<Item = (&'a Text, &'a Json)>,
    read: impl Fn(&Json) -> Option<T>,
) -> Vec<(String, T)> {
    let mut entries: Vec<(String, T)> = Vec::new();
    let mut index = HashMap::new();
    for (raw_name, value) in files {
        let raw_name = raw_name.to_text();
        let Some(name) = Path::new(&raw_name).file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.to_lowercase().ends_with(".md") {
            continue;
        }
        let Some(value) = read(value) else { continue };
        match index.get(name) {
            Some(at) => entries[*at] = (name.to_owned(), value),
            None => {
                index.insert(name.to_owned(), entries.len());
                entries.push((name.to_owned(), value));
            }
        }
    }
    entries
}

/// [`markdown_entries`] of a views, highlighting or notes sidecar. These, unlike
/// the generic loader, have no legacy layout without the `files` wrapper.
fn read_markdown_entries<T>(
    path: &Path,
    read: impl Fn(&Json) -> Option<T>,
) -> Vec<(String, T)> {
    match read_json(path).as_ref().and_then(|payload| payload.get("files")) {
        Some(Json::Object(files)) => {
            markdown_entries(files.iter().map(|(name, value)| (name, value)), read)
        }
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Document views

fn read_session(session: &Json) -> Option<Value> {
    (matches!(session, Json::Object(_)) && session.is_truthy()).then(|| session.to_value())
}

/// Saved view sessions of a directory, by Markdown file name.
pub fn load_view_sessions(directory: &Path) -> BTreeMap<String, Value> {
    read_markdown_entries(&resolve(directory).join(VIEWS_FILE_NAME), read_session)
        .into_iter()
        .collect()
}

/// Merge one document's view session into its directory's sidecar and return
/// the committed sessions. A session that is not worth keeping (see
/// [`should_persist_view_session`]) removes the entry.
///
/// # Errors
/// The lock or the file cannot be written.
pub fn save_view_session(
    directory: &Path,
    file_name: &str,
    session: Option<&Value>,
) -> io::Result<BTreeMap<String, Value>> {
    let path = resolve(directory).join(VIEWS_FILE_NAME);
    let session = session.filter(|session| should_persist_view_session(session));
    let files = change_files(&path, |files| {
        set_entry(files, file_name, session.map(Json::from_value));
    })?;
    Ok(markdown_entries(&files, read_session).into_iter().collect())
}

/// Whether a session has several views (the tree badge).
pub fn session_has_multiple_views(session: &Value) -> bool {
    session["tabs"].as_array().is_some_and(|tabs| tabs.len() > 1)
}

/// Saved page layout (0 for continuous, else 2, 3 or 6) and zoom factor of a
/// session, with defaults for missing or invalid values.
pub fn view_display_state(session: Option<&Value>) -> (u8, f64) {
    let preview = session
        .and_then(|session| session.get("preview"))
        .map(Json::from_value)
        .unwrap_or(Json::Null);
    let layout = match preview.get("layout").and_then(Json::to_int) {
        Some(layout @ (2 | 3 | 6)) => layout as u8,
        _ => 0,
    };
    let zoom = preview
        .get("zoom_factor")
        .and_then(Json::to_float)
        .filter(|zoom| zoom.is_finite())
        .unwrap_or(ZOOM_RESET);
    let (min, max) = crate::settings::zoom_range();
    (layout, zoom.clamp(min.into(), max.into()))
}

/// Whether a session holds anything beyond the defaults: several tabs, a named
/// tab, a page layout, a zoom, or a reading position.
pub fn should_persist_view_session(session: &Value) -> bool {
    let Some(tabs) = session["tabs"].as_array().filter(|tabs| !tabs.is_empty()) else {
        return false;
    };
    let named = |tab: &Value| {
        tab["custom_label"]
            .as_str()
            .is_some_and(|label| !py_strip(label).is_empty())
    };
    let (layout, zoom) = view_display_state(Some(session));
    let positioned = |state: &Value| {
        let state = Json::from_value(state);
        let scroll = state.get("scroll_y").and_then(Json::to_float);
        let line = state.get("top_line").and_then(Json::to_int);
        scroll.is_some_and(|y| y.is_finite() && y > 0.5) || line.is_some_and(|line| line > 1)
    };
    tabs.len() > 1
        || tabs.iter().any(named)
        || layout != 0
        || (zoom - ZOOM_RESET).abs() > 1e-6
        || session["view_states"]
            .as_object()
            .is_some_and(|states| states.values().any(positioned))
}

// ---------------------------------------------------------------------------
// Preview text highlights and notes

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HighlightKind {
    // Ordered like the saved names, which is the order used for merging.
    Important,
    Normal,
}

/// Which text `start` and `end` count characters in. Entries saved by old
/// versions do not say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetSpace {
    /// Rendered preview text (`preview_text_v2`).
    Preview,
    /// Markdown source (`markdown_source_v1`).
    Source,
}

/// Text used to find a range again after an edit. The Python app takes `text`
/// for all of a range that fits it, and would shorten longer ones to it, so
/// only the `start` of those is saved, under a name of its own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Anchor {
    pub text: Option<String>,
    pub start: Option<String>,
}

impl Anchor {
    pub fn new(covered: &str) -> Self {
        let long = covered.split_whitespace().map(|word| word.chars().count() + 1).sum::<usize>() > MAX_ANCHOR + 1;
        let text = normal_anchor(covered);
        if long { Self { text: None, start: text } } else { Self { text, start: None } }
    }

    pub fn get(&self) -> Option<&str> {
        self.text.as_deref().or(self.start.as_deref())
    }

    fn normal(&self) -> Self {
        let normal = |text: &Option<String>| text.as_deref().and_then(normal_anchor);
        Self { text: normal(&self.text), start: normal(&self.start) }
    }
}

/// Characters of a text kept to find it again.
pub const MAX_ANCHOR: usize = 480;

/// A highlighted range of preview text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextHighlight {
    pub id: String,
    pub start: u64,
    pub end: u64,
    pub kind: HighlightKind,
    pub anchor: Anchor,
    pub offset_space: Option<OffsetSpace>,
}

/// A note attached to a range of preview text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Note {
    pub id: String,
    pub start: u64,
    pub end: u64,
    pub text: String,
    pub dialog_size: Option<(u32, u32)>,
    pub anchor: Anchor,
    pub offset_space: Option<OffsetSpace>,
}

/// Fields shared by highlight and note entries.
struct RangeEntry {
    id: String,
    start: u64,
    end: u64,
    anchor: Anchor,
    offset_space: Option<OffsetSpace>,
}

impl RangeEntry {
    fn read(entry: &Json) -> Option<Self> {
        let id = entry.get("id")?.as_text()?;
        let position = |name| u64::try_from(entry.get(name)?.to_int()?).ok();
        let (start, end) = (position("start")?, position("end")?);
        if py_strip(&id).is_empty() || end <= start {
            return None;
        }
        let space = entry.get("offset_space").and_then(Json::as_text);
        Some(Self {
            id,
            start,
            end,
            anchor: Anchor {
                text: entry.get("anchor_text").and_then(Json::as_text),
                start: entry.get("anchor_start").and_then(Json::as_text),
            },
            offset_space: match space.map(|s| py_strip(&s).to_lowercase()).as_deref() {
                Some("preview_text_v2") => Some(OffsetSpace::Preview),
                Some("markdown_source_v1") => Some(OffsetSpace::Source),
                _ => None,
            },
        })
    }
}

/// Collapse white space; keep 3 to 480 characters.
fn normal_anchor(text: &str) -> Option<String> {
    let words: Vec<&str> = text
        .split(crate::search::py_is_space)
        .filter(|word| !word.is_empty())
        .collect();
    let text = words.join(" ");
    (text.chars().count() >= 3).then(|| text.chars().take(MAX_ANCHOR).collect())
}

fn optional_fields(anchor: &Anchor, space: Option<OffsetSpace>) -> Vec<(Text, Json)> {
    let mut fields = Vec::new();
    if let Some(text) = &anchor.text {
        fields.push(("anchor_text".into(), Json::str(text)));
    }
    if let Some(start) = &anchor.start {
        fields.push(("anchor_start".into(), Json::str(start)));
    }
    if let Some(space) = space {
        let name = match space {
            OffsetSpace::Preview => "preview_text_v2",
            OffsetSpace::Source => "markdown_source_v1",
        };
        fields.push(("offset_space".into(), Json::str(name)));
    }
    fields
}

/// Sort highlights and merge overlapping or adjacent ones of the same kind;
/// the first one's id and anchor are kept. Invalid entries are dropped.
pub fn normalize_text_highlights(
    highlights: impl IntoIterator<Item = TextHighlight>,
) -> Vec<TextHighlight> {
    let mut sorted: Vec<TextHighlight> = highlights
        .into_iter()
        .filter(|h| h.end > h.start && !py_strip(&h.id).is_empty())
        .map(|mut h| {
            h.anchor = h.anchor.normal();
            h
        })
        .collect();
    sorted.sort_by_key(|h| (h.start, h.end, h.kind));
    let mut merged: Vec<TextHighlight> = Vec::new();
    for highlight in sorted {
        match merged.last_mut() {
            Some(last) if last.kind == highlight.kind && highlight.start <= last.end => {
                last.end = last.end.max(highlight.end);
            }
            _ => merged.push(highlight),
        }
    }
    merged
}

fn read_highlights(entries: &Json) -> Vec<TextHighlight> {
    let Json::Array(entries) = entries else {
        return Vec::new();
    };
    normalize_text_highlights(entries.iter().filter_map(|entry| {
        let range = RangeEntry::read(entry)?;
        let kind = entry.get("kind").and_then(Json::as_text);
        let important = kind.is_some_and(|k| py_strip(&k).to_lowercase() == "important");
        Some(TextHighlight {
            id: range.id,
            start: range.start,
            end: range.end,
            kind: if important {
                HighlightKind::Important
            } else {
                HighlightKind::Normal
            },
            anchor: range.anchor,
            offset_space: range.offset_space,
        })
    }))
}

fn highlight_json(highlight: &TextHighlight) -> Json {
    let kind = match highlight.kind {
        HighlightKind::Important => "important",
        HighlightKind::Normal => "normal",
    };
    let mut fields = vec![
        ("id".into(), Json::str(&highlight.id)),
        ("start".into(), Json::Int(highlight.start.to_string())),
        ("end".into(), Json::Int(highlight.end.to_string())),
        ("kind".into(), Json::str(kind)),
    ];
    // Python normalizes highlights, but not notes, once more when it writes
    // them; that drops a space left at the end by the 480-character cut.
    fields.extend(optional_fields(&highlight.anchor.normal(), highlight.offset_space));
    Json::Object(fields)
}

/// Sort notes and drop invalid ones and repeated ids.
pub fn normalize_notes(notes: impl IntoIterator<Item = Note>) -> Vec<Note> {
    let mut seen = std::collections::HashSet::new();
    let mut notes: Vec<Note> = notes
        .into_iter()
        .filter_map(|mut note| {
            note.id = py_strip(&note.id).to_owned();
            note.anchor = note.anchor.normal();
            note.dialog_size = note.dialog_size.filter(|size| valid_dialog_size(*size));
            (!note.id.is_empty() && note.end > note.start && seen.insert(note.id.clone()))
                .then_some(note)
        })
        .collect();
    notes.sort_by(|a, b| (a.start, a.end, &a.id).cmp(&(b.start, b.end, &b.id)));
    notes
}

fn read_notes(entries: &Json) -> Vec<Note> {
    let Json::Array(entries) = entries else {
        return Vec::new();
    };
    normalize_notes(entries.iter().filter_map(|entry| {
        let range = RangeEntry::read(entry)?;
        let text = match entry.get("text") {
            Some(Json::Str(text)) => text.to_text(),
            // `str(value or "")`
            Some(value) if value.is_truthy() => match value {
                Json::Bool(_) => "True".into(),
                Json::Int(digits) => digits.clone(),
                Json::Float(value) => match python_float(*value).as_str() {
                    "NaN" => "nan".into(),
                    "Infinity" => "inf".into(),
                    "-Infinity" => "-inf".into(),
                    other => other.into(),
                },
                other => other.to_value().to_string(),
            },
            _ => String::new(),
        };
        Some(Note {
            id: range.id,
            start: range.start,
            end: range.end,
            text,
            dialog_size: entry.get("dialog_size").and_then(dialog_size),
            anchor: range.anchor,
            offset_space: range.offset_space,
        })
    }))
}

fn note_json(note: &Note) -> Json {
    let mut fields = vec![
        ("id".into(), Json::str(&note.id)),
        ("start".into(), Json::Int(note.start.to_string())),
        ("end".into(), Json::Int(note.end.to_string())),
        ("text".into(), Json::str(&note.text)),
        ("kind".into(), Json::str("note")),
    ];
    if let Some(size) = note.dialog_size {
        fields.push(("dialog_size".into(), size_json(size)));
    }
    fields.extend(optional_fields(&note.anchor, note.offset_space));
    Json::Object(fields)
}

/// Load, replace one document's entries, and write a highlight or note
/// sidecar. Python writes these without a lock; the lock here only keeps Rust
/// instances from losing each other's changes.
fn save_ranges<T>(
    path: &Path,
    file_name: &str,
    entries: Vec<T>,
    read: fn(&Json) -> Vec<T>,
    write: fn(&T) -> Json,
    sorted_ascii: bool,
) -> io::Result<()> {
    let _lock = advisory_file_lock(&with_suffix(path, ".lock"), &LockOptions::default());
    let mut files = read_markdown_entries(path, non_empty(read));
    if entries.is_empty() {
        files.retain(|(name, _)| name != file_name);
    } else {
        match files.iter_mut().find(|(name, _)| name == file_name) {
            Some(file) => file.1 = entries,
            None => files.push((file_name.to_owned(), entries)),
        }
    }
    if files.is_empty() {
        return remove_if_present(path);
    }
    let files = files
        .iter()
        .map(|(name, entries)| {
            let entries = entries.iter().map(write).collect();
            (name.as_str().into(), Json::Array(entries))
        })
        .collect();
    let payload = Json::Object(vec![("files".into(), Json::Object(files))]);
    atomic_write_text(path, &payload.dump(sorted_ascii, sorted_ascii))
}

fn load_ranges<T>(path: &Path, read: fn(&Json) -> Vec<T>) -> BTreeMap<String, Vec<T>> {
    read_markdown_entries(path, non_empty(read))
        .into_iter()
        .collect()
}

fn non_empty<T>(read: fn(&Json) -> Vec<T>) -> impl Fn(&Json) -> Option<Vec<T>> {
    move |entries| Some(read(entries)).filter(|entries| !entries.is_empty())
}

/// Saved text highlights of a directory, by Markdown file name.
pub fn load_text_highlights(directory: &Path) -> BTreeMap<String, Vec<TextHighlight>> {
    let path = resolve(directory).join(HIGHLIGHTING_FILE_NAME);
    load_ranges(&path, read_highlights)
}

/// Replace one document's text highlights; an empty list removes them.
///
/// # Errors
/// The file cannot be written.
pub fn save_text_highlights(
    directory: &Path,
    file_name: &str,
    highlights: &[TextHighlight],
) -> io::Result<()> {
    save_ranges(
        &resolve(directory).join(HIGHLIGHTING_FILE_NAME),
        file_name,
        normalize_text_highlights(highlights.iter().cloned()),
        read_highlights,
        highlight_json,
        true,
    )
}

/// Saved notes of a directory, by Markdown file name.
pub fn load_notes(directory: &Path) -> BTreeMap<String, Vec<Note>> {
    load_ranges(&resolve(directory).join(NOTES_FILE_NAME), read_notes)
}

/// Replace one document's notes; an empty list removes them.
///
/// # Errors
/// The file cannot be written.
pub fn save_notes(directory: &Path, file_name: &str, notes: &[Note]) -> io::Result<()> {
    save_ranges(
        &resolve(directory).join(NOTES_FILE_NAME),
        file_name,
        normalize_notes(notes.iter().cloned()),
        read_notes,
        note_json,
        false,
    )
}

// ---------------------------------------------------------------------------
// File colours and folder order

fn color_map(files: BTreeMap<String, Value>) -> BTreeMap<String, String> {
    files
        .into_iter()
        .filter_map(|(name, color)| Some((name, color.as_str()?.to_owned())))
        .collect()
}

/// Highlight colours of a directory's files, by file name.
pub fn load_colors(app: &str, directory: &Path) -> BTreeMap<String, String> {
    color_map(load_files_payload(&directory.join(sidecar(app, "colors"))))
}

/// Set or (with `None` or `""`) clear one file's colour. Returns the
/// directory's committed colours.
///
/// # Errors
/// The lock or the file cannot be written.
pub fn set_color(
    app: &str,
    directory: &Path,
    file_name: &str,
    color: Option<&str>,
) -> io::Result<BTreeMap<String, String>> {
    let color = color.filter(|color| !color.is_empty()).map(Value::from);
    update_files_sidecar(
        &directory.join(sidecar(app, "colors")),
        [(file_name.to_owned(), color)],
        false,
    )
    .map(color_map)
}

/// Remove all colours of a directory and return how many there were.
///
/// # Errors
/// The lock or the file cannot be written.
pub fn clear_colors(app: &str, directory: &Path) -> io::Result<usize> {
    let count = load_colors(app, directory).len();
    if count > 0 {
        update_files_sidecar(&directory.join(sidecar(app, "colors")), [], true)?;
    }
    Ok(count)
}

/// Whether a directory lists its files in descending name order.
pub fn folder_sort_descending(app: &str, directory: &Path) -> bool {
    read_json(&directory.join(sidecar(app, "sort")))
        .and_then(|payload| payload.get("order")?.as_text())
        .is_some_and(|order| py_strip(&order).to_lowercase() == "descending")
}

/// Save a directory's file order.
///
/// # Errors
/// The file cannot be written.
pub fn set_folder_sort_descending(app: &str, directory: &Path, descending: bool) -> io::Result<()> {
    let order = if descending { "descending" } else { "ascending" };
    let payload = Json::Object(vec![("order".into(), Json::str(order))]);
    atomic_write_text(&directory.join(sidecar(app, "sort")), &payload.dump(true, true))
}

/// Reverse a directory's file order; returns whether it is now descending.
///
/// # Errors
/// The file cannot be written.
pub fn toggle_folder_sort(app: &str, directory: &Path) -> io::Result<bool> {
    let descending = !folder_sort_descending(app, directory);
    set_folder_sort_descending(app, directory, descending)?;
    Ok(descending)
}

// ---------------------------------------------------------------------------
// Highlight colour labels

fn load_labels(directory: &Path, file_name: &str) -> BTreeMap<String, String> {
    let Some(payload) = read_json(&directory.join(file_name)) else {
        return BTreeMap::new();
    };
    let labels = match payload.get("labels") {
        Some(labels @ Json::Object(_)) => labels,
        _ => &payload,
    };
    let Json::Object(entries) = labels else {
        return BTreeMap::new();
    };
    entries
        .iter()
        .filter_map(|(color, label)| {
            let color = normal_color(&color.to_text());
            let label = py_strip(&label.as_text()?).to_owned();
            (!color.is_empty() && !label.is_empty()).then_some((color, label))
        })
        .collect()
}

fn normal_color(color: &str) -> String {
    py_strip(color).to_lowercase()
}

/// The label set for a colour in this directory itself.
pub fn local_highlight_label(directory: &Path, file_name: &str, color: &str) -> Option<String> {
    load_labels(directory, file_name).remove(&normal_color(color))
}

/// The label for a colour in this directory or its nearest ancestor with one.
pub fn effective_highlight_label(
    directory: &Path,
    file_name: &str,
    color: &str,
) -> Option<String> {
    resolve(directory)
        .ancestors()
        .find_map(|ancestor| local_highlight_label(ancestor, file_name, color))
}

/// Where a label edit goes: the directory, or its parent if asked and present.
pub fn label_assignment_directory(directory: &Path, use_parent: bool) -> PathBuf {
    let current = resolve(directory);
    match current.parent() {
        Some(parent) if use_parent => parent.to_path_buf(),
        _ => current,
    }
}

/// Menu text for a colour: its effective label or its name, cut to
/// `max_chars` (25 in the original) with an ellipsis.
pub fn highlight_label_menu_text(
    directory: &Path,
    file_name: &str,
    color: &str,
    color_name: &str,
    max_chars: usize,
) -> String {
    let text = effective_highlight_label(directory, file_name, color)
        .unwrap_or_else(|| color_name.to_owned());
    let limit = max_chars.max(1);
    if text.chars().count() <= limit {
        return text;
    }
    if limit == 1 {
        return text.chars().take(1).collect();
    }
    text.chars().take(limit - 1).chain(['…']).collect()
}

/// Set a colour's label in this directory, or remove it if `label` is blank.
///
/// # Errors
/// The file cannot be written.
pub fn set_highlight_label(
    directory: &Path,
    file_name: &str,
    color: &str,
    label: &str,
) -> io::Result<()> {
    let directory = resolve(directory);
    let path = directory.join(file_name);
    let mut labels = load_labels(&directory, file_name);
    match py_strip(label) {
        "" => labels.remove(&normal_color(color)),
        label => labels.insert(normal_color(color), label.to_owned()),
    };
    if labels.is_empty() {
        return remove_if_present(&path);
    }
    let labels = labels
        .iter()
        .map(|(color, label)| (color.as_str().into(), Json::str(label)))
        .collect();
    let payload = Json::Object(vec![
        ("version".into(), Json::Int("1".into())),
        ("labels".into(), Json::Object(labels)),
    ]);
    fs::create_dir_all(&directory)?;
    let mut file = tempfile::Builder::new()
        .prefix(&format!(".{file_name}."))
        .suffix(".tmp")
        .tempfile_in(&directory)?;
    file.write_all(payload.dump(false, false).as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(&path).map_err(|error| error.error)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Configuration

/// `$HOME`.
pub fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(PathBuf::from)
}

/// Where all programs keep what they can make or download again.
pub fn cache_folder() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()).map(PathBuf::from);
    Some(base.or_else(|| Some(home()?.join(".cache")))?.join("mdexplore"))
}

/// A program's configuration file, such as `~/.mdexplore.cfg`.
pub fn config_path(app: &str) -> Option<PathBuf> {
    Some(home()?.join(format!(".{app}.cfg")))
}

/// The user configuration. Directories are resolved, existing and unique.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub default_root: Option<PathBuf>,
    /// Most recent first, at most [`MAX_RECENT_ROOTS`].
    pub recent_roots: Vec<PathBuf>,
    pub copy_base64_images_enabled: bool,
    /// Width and height of the note dialog.
    pub note_dialog_size: Option<(u32, u32)>,
}

/// Configuration as written, before directories are checked.
#[derive(Default)]
struct RawConfig {
    default_root: Option<String>,
    recent_roots: Vec<String>,
    copy_base64_images_enabled: Option<bool>,
    note_dialog_size: Option<(u32, u32)>,
    /// Keys this version does not know.
    unknown: Vec<(Text, Json)>,
}

const CONFIG_KEYS: [&str; 4] = [
    "default_root",
    "recent_roots",
    "copy_base64_images_enabled",
    "note_dialog_size",
];

impl RawConfig {
    fn read(path: &Path) -> Self {
        fs::read(path).map_or_else(
            |_| Self::default(),
            |bytes| Self::parse(&String::from_utf8_lossy(&bytes)),
        )
    }

    fn parse(text: &str) -> Self {
        let text = py_strip(text);
        if text.is_empty() {
            return Self::default();
        }
        let path_text = |value: &Json| {
            let text = value.as_text()?;
            let text = py_strip(&text);
            (!text.is_empty()).then(|| text.to_owned())
        };
        let parsed = JsonParser::parse(text).unwrap_or(Json::Null);
        let Json::Object(entries) = parsed else {
            // The legacy file is a single path, possibly a JSON string.
            return Self {
                default_root: path_text(&parsed).or_else(|| Some(text.to_owned())),
                ..Self::default()
            };
        };
        let mut raw = Self::default();
        for (name, value) in entries {
            match name.to_text().as_str() {
                "default_root" => raw.default_root = path_text(&value),
                "recent_roots" => {
                    if let Json::Array(items) = &value {
                        raw.recent_roots = items.iter().filter_map(path_text).collect();
                    }
                }
                "copy_base64_images_enabled" => raw.copy_base64_images_enabled = to_bool(&value),
                "note_dialog_size" => raw.note_dialog_size = dialog_size(&value),
                _ => raw.unknown.push((name, value)),
            }
        }
        raw
    }
}

fn to_bool(value: &Json) -> Option<bool> {
    match value {
        Json::Bool(value) => Some(*value),
        Json::Str(text) => match crate::search::casefold(py_strip(&text.to_text())).as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn valid_dialog_size((width, height): (u32, u32)) -> bool {
    (200..=8192).contains(&width) && (120..=8192).contains(&height)
}

/// A dialog size from `{"width": w, "height": h}` or `[w, h]`.
fn dialog_size(value: &Json) -> Option<(u32, u32)> {
    let (width, height) = match value {
        Json::Object(_) => (value.get("width")?, value.get("height")?),
        Json::Array(items) => match items.as_slice() {
            [width, height] => (width, height),
            _ => return None,
        },
        _ => return None,
    };
    let size = |value: &Json| u32::try_from(value.to_int()?).ok();
    Some((size(width)?, size(height)?)).filter(|size| valid_dialog_size(*size))
}

fn size_json((width, height): (u32, u32)) -> Json {
    Json::Object(vec![
        ("width".into(), Json::Int(width.to_string())),
        ("height".into(), Json::Int(height.to_string())),
    ])
}

/// Resolve directories, drop missing and repeated ones, and keep the first
/// [`MAX_RECENT_ROOTS`]. A leading `~` is expanded.
pub fn normalize_recent_roots<P: AsRef<Path>>(
    directories: impl IntoIterator<Item = P>,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    for directory in directories {
        let resolved = expand_user(directory.as_ref()).and_then(|path| path.canonicalize().ok());
        if let Some(root) = resolved
            && root.is_dir()
            && !roots.contains(&root)
        {
            roots.push(root);
            if roots.len() == MAX_RECENT_ROOTS {
                break;
            }
        }
    }
    roots
}

/// `Path.expanduser()`.
fn expand_user(path: &Path) -> Option<PathBuf> {
    let mut parts = path.components();
    let user = match parts.next() {
        Some(Component::Normal(first)) => first.to_str().and_then(|first| first.strip_prefix('~')),
        _ => None,
    };
    let base = match user {
        None => return Some(path.to_path_buf()),
        Some("") => home()?,
        Some(user) => fs::read_to_string("/etc/passwd")
            .ok()?
            .lines()
            .map(|line| line.split(':').collect::<Vec<_>>())
            .find(|entry| entry[0] == user)
            .and_then(|entry| entry.get(5).map(PathBuf::from))?,
    };
    Some(base.join(parts.as_path()))
}

/// Remove a lock file left behind more than two minutes ago.
fn remove_stale_config_lock(lock_path: &Path) {
    let age = fs::metadata(lock_path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok());
    if age.is_some_and(|age| age > CONFIG_LOCK_STALE) {
        let _ = fs::remove_file(lock_path);
    }
}

impl Config {
    /// Read the configuration. A missing or damaged file gives the defaults; a
    /// legacy file holding only a path sets `default_root`.
    pub fn load(path: &Path) -> Self {
        let lock_path = with_suffix(path, ".lock");
        remove_stale_config_lock(&lock_path);
        // A busy lock does not prevent reading: writes are atomic.
        let _lock = advisory_file_lock(
            &lock_path,
            &LockOptions {
                exclusive: false,
                blocking: false,
                ..LockOptions::default()
            },
        );
        let raw = RawConfig::read(path);
        Self {
            default_root: normalize_recent_roots(raw.default_root).pop(),
            recent_roots: normalize_recent_roots(raw.recent_roots),
            copy_base64_images_enabled: raw.copy_base64_images_enabled.unwrap_or(false),
            note_dialog_size: raw.note_dialog_size,
        }
    }

    /// Write the configuration, merging in recent roots that other instances
    /// saved (`recent_roots` is updated to the result). Keys unknown to this
    /// version are kept.
    ///
    /// Returns `false` without writing if another instance holds the lock.
    ///
    /// # Errors
    /// The lock or the file cannot be written.
    pub fn save(&mut self, path: &Path) -> io::Result<bool> {
        let lock_path = with_suffix(path, ".lock");
        remove_stale_config_lock(&lock_path);
        let options = LockOptions {
            blocking: false,
            ..LockOptions::default()
        };
        let Some(_lock) = advisory_file_lock(&lock_path, &options) else {
            return Ok(false);
        };
        let on_disk = RawConfig::read(path);
        let on_disk_roots = on_disk.recent_roots.iter().map(PathBuf::from);
        let recent = normalize_recent_roots(self.recent_roots.iter().cloned().chain(on_disk_roots));

        let mut entries: Vec<(Text, Json)> = Vec::new();
        let default_root = match &self.default_root {
            Some(root) => Some(root.to_str().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Root path is not valid UTF-8")
            })?),
            None => on_disk.default_root.as_deref(),
        };
        if let Some(root) = default_root {
            entries.push((CONFIG_KEYS[0].into(), Json::str(root)));
        }
        let roots = recent.iter().filter_map(|root| root.to_str());
        entries.push((
            CONFIG_KEYS[1].into(),
            Json::Array(roots.map(Json::str).collect()),
        ));
        entries.push((
            CONFIG_KEYS[2].into(),
            Json::Bool(self.copy_base64_images_enabled),
        ));
        if let Some(size) = self.note_dialog_size.filter(|size| valid_dialog_size(*size)) {
            entries.push((CONFIG_KEYS[3].into(), size_json(size)));
        }
        entries.extend(on_disk.unknown);
        atomic_write_text(path, &Json::Object(entries).dump(false, false))?;
        self.recent_roots = recent;
        Ok(true)
    }

    /// Entries of the Recent menu: the default root, then the recent roots.
    pub fn recent_menu_roots(&self) -> Vec<PathBuf> {
        normalize_recent_roots(self.default_root.iter().chain(&self.recent_roots))
    }

    /// Directory to open when none is given on the command line.
    pub fn startup_root(&self) -> Option<PathBuf> {
        self.recent_menu_roots().into_iter().next().or_else(home)
    }

    /// Re-read the recent roots other instances saved, before showing the menu.
    pub fn reload_recent_roots(&mut self, path: &Path) {
        let mut roots = Self::load(path).recent_menu_roots();
        roots.append(&mut self.recent_roots);
        self.recent_roots = normalize_recent_roots(roots);
    }

    /// Record a root the user is leaving, if it was active long enough.
    /// Returns whether it was recorded.
    pub fn record_departed_root(&mut self, root: &Path, active: Duration) -> bool {
        if active < MIN_RECENT_ROOT_DWELL {
            return false;
        }
        self.recent_roots.insert(0, root.to_path_buf());
        self.recent_roots = normalize_recent_roots(&self.recent_roots);
        true
    }
}

/// `Path.resolve()`: absolute, without symlinks or `..`; missing parts stay.
fn resolve(path: &Path) -> PathBuf {
    if let Ok(resolved) = path.canonicalize() {
        return resolved;
    }
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut resolved = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            part => {
                resolved.push(part);
                if let Ok(real) = resolved.canonicalize() {
                    resolved = real;
                }
            }
        }
    }
    resolved
}
