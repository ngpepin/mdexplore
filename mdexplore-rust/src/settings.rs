//! Optional overrides read once from `<program>.settings.json`, which is looked
//! for beside the executable and in the folders above it.
use serde_json::Value;
use std::{fs, path::PathBuf, sync::OnceLock, time::Duration};

static SETTINGS: OnceLock<Value> = OnceLock::new();

fn candidates(file_name: &str) -> Vec<PathBuf> {
    let executable = std::env::current_exe().and_then(|p| p.canonicalize()).unwrap_or_default();
    executable.ancestors().skip(1).take(4).map(|folder| folder.join(file_name)).collect()
}

/// Load the settings of the named programs, which have no key in common.
/// Without this call every setting has its default.
pub fn init(apps: &[&str]) {
    let mut all = serde_json::Map::new();
    for app in apps {
        let texts = candidates(&format!("{app}.settings.json")).into_iter().filter_map(|p| fs::read_to_string(p).ok());
        let parsed: Option<serde_json::Map<String, Value>> =
            texts.into_iter().find_map(|text| serde_json::from_str(&text).ok());
        all.extend(parsed.unwrap_or_default());
    }
    let _ = SETTINGS.set(Value::Object(all));
}

/// A value by key; `section.key` looks inside a section.
pub fn value(key: &str) -> Option<&'static Value> {
    key.split('.').try_fold(SETTINGS.get()?, |value, part| value.get(part))
}

pub fn number(key: &str, default: f64) -> f64 {
    value(key).and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(default)
}

pub fn flag(key: &str, default: bool) -> bool {
    value(key).and_then(Value::as_bool).unwrap_or(default)
}

pub fn text(key: &str, default: &'static str) -> &'static str {
    value(key).and_then(Value::as_str).unwrap_or(default)
}

pub fn millis(key: &str, default: u64) -> Duration {
    Duration::from_millis(number(key, default as f64).max(0.0) as u64)
}

/// A colour in CSS notation, by key.
pub fn color(key: &str, default: &str) -> crate::style::Rgba {
    let parse = crate::style::Rgba::parse;
    value(key).and_then(Value::as_str).and_then(parse).or_else(|| parse(default)).unwrap_or_default()
}

/// Colours of the bars beside a document that stand for its highlights: a dim
/// and a bright highlighter blue, as the highlights themselves.
pub const NORMAL_MARKER: &str = "rgba(0, 148, 173, 0.95)";
pub const IMPORTANT_MARKER: &str = "rgba(0, 229, 255, 0.98)";

/// Smallest and largest preview zoom.
pub fn zoom_range() -> (f32, f32) {
    let min = number("PREVIEW_ZOOM_MIN", 0.35).clamp(0.05, 1.0);
    let max = number("PREVIEW_ZOOM_MAX", 3.0).clamp(1.0, 10.0);
    (min as f32, max as f32)
}

const COLORS: [(&str, &str); 9] = [
    ("Yellow", "#f5d34f"),
    ("Green", "#78d389"),
    ("Blue", "#7bb9ff"),
    ("Orange", "#f6a05f"),
    ("Purple", "#bb9df5"),
    ("Violet", "#7D12FF"),
    ("Light Gray", "#d1d5db"),
    ("Medium Gray", "#9ca3af"),
    ("Red", "#ef7d7d"),
];

/// Names and values of the file highlight colours, in order.
pub fn highlight_colors(key: &str) -> Vec<(String, String)> {
    let pair = |entry: &Value| {
        let [name, color] = entry.as_array()?.as_slice() else { return None };
        crate::style::Rgba::parse(color.as_str()?)?;
        Some((name.as_str()?.to_owned(), color.as_str()?.to_owned()))
    };
    let own: Vec<_> = value(key).and_then(Value::as_array).into_iter().flatten().filter_map(pair).collect();
    if own.is_empty() { COLORS.map(|(n, c)| (n.to_owned(), c.to_owned())).to_vec() } else { own }
}

/// Worker threads: the environment variable, else the setting, else `default`.
pub fn threads(variable: &str, key: &str, default: usize) -> usize {
    let set = std::env::var(variable).ok().and_then(|v| v.trim().parse::<usize>().ok());
    set.filter(|n| *n > 0)
        .or(Some(number(key, 0.0) as usize).filter(|n| *n > 0))
        .unwrap_or(default)
        .clamp(1, 64)
}

pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(4, usize::from)
}
