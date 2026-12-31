//! Replacing image links in copied Markdown with embedded BASE64 data.
use crate::{media, search::casefold};
use base64::{Engine, engine::general_purpose::STANDARD};
use regex::{Captures, Regex};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

macro_rules! regexes {
    ($($name:ident = $pattern:literal;)*) => {
        $(static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pattern).unwrap());)*
    };
}

regexes! {
    INLINE = r#"!\[(?P<alt>[^\]]*)\]\(\s*(?P<dest><[^>]+>|[^)\s]+)(?P<title>\s+(?:"[^"]*"|'[^']*'))?\s*\)"#;
    LINKED = r#"\[\s*!\[(?P<alt>[^\]]*)\]\(\s*(?P<dest><[^>]+>|[^)\s]+)(?P<title>\s+(?:"[^"]*"|'[^']*'))?\s*\)\s*\]\(\s*(?P<link>[^)\s]+|<[^>]+>)(?P<link_title>\s+(?:"[^"]*"|'[^']*'))?\s*\)"#;
    USE = r"!\[(?P<alt>[^\]]*)\]\[(?P<label>[^\]]*)\]";
    SHORT_USE = r"!\[(?P<alt>[^\]]+)\]";
    DEFINITION = r#"(?m)^(?P<indent>\s{0,3})\[(?P<label>[^\]]+)\]:\s*(?P<dest><[^>]+>|[^\s]+)(?P<title>\s+(?:"[^"]*"|'[^']*'|\([^)]+\)))?[^\S\n]*$"#;
}

fn bare(target: &str) -> &str {
    let target = target.trim();
    target.strip_prefix('<').and_then(|t| t.strip_suffix('>')).map_or(target, str::trim)
}

fn label_key(label: &str) -> String {
    casefold(&label.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// Reference labels that images use.
fn image_labels(text: &str) -> HashSet<String> {
    let mut labels = HashSet::new();
    for found in USE.captures_iter(text) {
        let label = if found["label"].trim().is_empty() { &found["alt"] } else { &found["label"] };
        labels.insert(label_key(label));
    }
    for found in SHORT_USE.captures_iter(text) {
        // `![alt]` followed by `(` or `[` is another form.
        let after = text[found.get(0).map_or(0, |m| m.end())..].chars().next();
        if !matches!(after, Some('(' | '[')) {
            labels.insert(label_key(&found["alt"]));
        }
    }
    labels.remove("");
    labels
}

/// Every link that would be replaced, once each.
fn targets(text: &str) -> Vec<String> {
    let labels = image_labels(text);
    let inline = INLINE.captures_iter(text).map(|c| c["dest"].to_owned());
    let linked = LINKED.captures_iter(text).map(|c| c["link"].to_owned());
    let defined = DEFINITION.captures_iter(text).filter(|c| labels.contains(&label_key(&c["label"])));
    let mut seen = HashSet::new();
    inline
        .chain(linked)
        .chain(defined.map(|c| c["dest"].to_owned()))
        .map(|target| bare(&target).to_owned())
        .filter(|t| !t.is_empty() && !t.to_ascii_lowercase().starts_with("data:") && seen.insert(t.clone()))
        .collect()
}

fn mime(target: &str, bytes: &[u8]) -> String {
    if let Ok(format) = image::guess_format(bytes) {
        return format.to_mime_type().to_owned();
    }
    let path = target.split(['?', '#']).next().unwrap_or(target);
    let extension = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    let start = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]).to_ascii_lowercase();
    match extension.as_str() {
        "svg" | "svgz" => "image/svg+xml",
        _ if start.contains("<svg") => "image/svg+xml",
        "avif" => "image/avif",
        "ico" => "image/x-icon",
        "tif" | "tiff" => "image/tiff",
        "html" | "htm" => "text/html",
        "pdf" => "application/pdf",
        "md" | "markdown" => "text/markdown",
        "txt" => "text/plain",
        _ => "application/octet-stream",
    }
    .to_owned()
}

/// Downloads and reads link targets, remembering the results.
#[derive(Default)]
pub struct Embedder {
    cache: Mutex<HashMap<(PathBuf, String), Option<String>>>,
}

impl Embedder {
    fn data_uri(&self, target: &str, base: &Path) -> Option<String> {
        let target = bare(target);
        if target.is_empty() || target.to_ascii_lowercase().starts_with("data:") {
            return None;
        }
        let key = (base.to_path_buf(), target.to_owned());
        if let Some(known) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return known.clone();
        }
        let bytes = media::fetch(target, base).ok().filter(|b| !b.is_empty());
        let uri = bytes.map(|b| format!("data:{};base64,{}", mime(target, &b), STANDARD.encode(&b)));
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, uri.clone());
        uri
    }

    /// Embed the images of a document; returns the text and the number of links
    /// replaced. Links that cannot be read stay as they are.
    pub fn embed(&self, text: &str, base: &Path, threads: usize) -> (String, usize) {
        let targets = targets(text);
        if targets.is_empty() {
            return (text.to_owned(), 0);
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, targets.len()) {
                scope.spawn(|| {
                    while let Some(target) = targets.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        self.data_uri(target, base);
                    }
                });
            }
        });
        let count = std::cell::Cell::new(0);
        let replace = |target: &str| {
            let uri = self.data_uri(target, base);
            count.set(count.get() + usize::from(uri.is_some()));
            uri.unwrap_or_else(|| target.to_owned())
        };
        let part = |c: &Captures, name: &str| c.name(name).map_or(String::new(), |m| m.as_str().to_owned());
        let linked = LINKED.replace_all(text, |c: &Captures| {
            let (image, link) = (replace(&c["dest"]), replace(&c["link"]));
            if image == c["dest"] && link == c["link"] {
                return c[0].to_owned();
            }
            format!("[![{}]({image}{})]({link}{})", &c["alt"], part(c, "title"), part(c, "link_title"))
        });
        let inline = INLINE.replace_all(&linked, |c: &Captures| {
            let image = replace(&c["dest"]);
            if image == c["dest"] { c[0].to_owned() } else { format!("![{}]({image}{})", &c["alt"], part(c, "title")) }
        });
        let labels = image_labels(&inline);
        let done = DEFINITION.replace_all(&inline, |c: &Captures| {
            if !labels.contains(&label_key(&c["label"])) {
                return c[0].to_owned();
            }
            let image = replace(&c["dest"]);
            if image == c["dest"] {
                return c[0].to_owned();
            }
            format!("{}[{}]: {image}{}", &c["indent"], &c["label"], part(c, "title"))
        });
        (done.into_owned(), count.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_link_form_is_embedded_once() {
        let folder = tempfile::tempdir().unwrap();
        let png = b"\x89PNG\r\n\x1a\n0000";
        std::fs::write(folder.path().join("a b.png"), png).unwrap();
        std::fs::write(folder.path().join("c.svg"), "<svg/>").unwrap();
        let source = "![x](a%20b.png \"T\") [![y](c.svg)](c.svg) ![z][Pic]\n![w](missing.png) [d](c.svg)\n\n[pic]: <c.svg> 'S'\n[other]: c.svg\n";
        let (text, count) = Embedder::default().embed(source, folder.path(), 4);
        let png = format!("data:image/png;base64,{}", STANDARD.encode(png));
        let svg = format!("data:image/svg+xml;base64,{}", STANDARD.encode("<svg/>"));
        let expected = format!(
            "![x]({png} \"T\") [![y]({svg})]({svg}) ![z][Pic]\n![w](missing.png) [d](c.svg)\n\n[pic]: {svg} 'S'\n[other]: c.svg\n"
        );
        assert_eq!(text, expected);
        assert_eq!(count, 4);
        assert_eq!(Embedder::default().embed("no images", folder.path(), 4), ("no images".into(), 0));
    }
}
