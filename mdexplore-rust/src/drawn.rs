//! Keeps drawn diagrams on disk, as the official programs need seconds for
//! some of them.
use crate::{markdown::hex, store};
use sha1::{Digest, Sha1};
use std::{
    fs, io,
    io::Write as _,
    path::{Path, PathBuf},
    sync::LazyLock,
    time::{Duration, SystemTime},
};

const MAX_FILES: usize = 4000;
const MAX_BYTES: u64 = 256 << 20;
/// How exactly the time of the last use is kept.
const DAY: Duration = Duration::from_secs(24 * 60 * 60);

static FOLDER: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    // Tests must not depend on what this computer has drawn.
    let folder = if cfg!(test) { None } else { store::cache_folder() }?.join("diagrams");
    fs::create_dir_all(&folder).ok()?;
    let own = folder.clone();
    std::thread::spawn(move || trim(&own, MAX_FILES, MAX_BYTES));
    Some(folder)
});

/// The SVG picture known by these `parts`, or else what `draw` returns, which
/// is kept if it is a picture.
///
/// # Errors
/// Those of `draw`.
pub fn once(parts: &[&str], draw: impl FnOnce() -> Result<String, String>) -> Result<String, String> {
    once_in(FOLDER.as_deref(), parts, draw)
}

fn once_in(
    folder: Option<&Path>,
    parts: &[&str],
    draw: impl FnOnce() -> Result<String, String>,
) -> Result<String, String> {
    let Some(folder) = folder else { return draw() };
    let mut sum = Sha1::new();
    for part in parts {
        sum.update((part.len() as u64).to_le_bytes());
        sum.update(part);
    }
    let file = folder.join(hex(&sum.finalize())).with_extension("svg");
    if let Some(svg) = read(&file) {
        return Ok(svg);
    }
    let svg = draw()?;
    // Without it, the diagram is only drawn again.
    let _ = write(folder, &file, &svg);
    Ok(svg)
}

fn read(file: &Path) -> Option<String> {
    let svg = fs::read_to_string(file).ok()?;
    if !(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>")) {
        return None;
    }
    let used = fs::metadata(file).and_then(|m| m.modified()).ok();
    if used.and_then(|t| t.elapsed().ok()).is_some_and(|age| age > DAY) {
        let _ = fs::File::options().append(true).open(file).and_then(|f| f.set_modified(SystemTime::now()));
    }
    Some(svg)
}

fn write(folder: &Path, file: &Path, svg: &str) -> io::Result<()> {
    let mut fresh = tempfile::Builder::new().prefix(".new-").tempfile_in(folder)?;
    fresh.write_all(svg.as_bytes())?;
    fresh.persist(file).map(|_| ()).map_err(|e| e.error)
}

/// Remove the pictures that were not used for the longest time.
fn trim(folder: &Path, max_files: usize, max_bytes: u64) {
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        if entry.path().extension().is_some_and(|e| e == "svg")
            && let Ok(data) = entry.metadata()
        {
            files.push((data.modified().unwrap_or(SystemTime::UNIX_EPOCH), data.len(), entry.path()));
        }
    }
    files.sort_by_key(|(used, ..)| std::cmp::Reverse(*used));
    let mut bytes = 0;
    for (index, (_, size, path)) in files.iter().enumerate() {
        bytes += size;
        if index >= max_files || bytes > max_bytes {
            let _ = fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_are_drawn_once() {
        let folder = tempfile::tempdir().unwrap();
        let place = Some(folder.path());
        let draw = |text: &str| Ok(format!("<svg>{text}</svg>"));
        assert_eq!(once_in(place, &["a", "b"], || draw("one")).unwrap(), "<svg>one</svg>");
        assert_eq!(once_in(place, &["a", "b"], || draw("two")).unwrap(), "<svg>one</svg>");
        assert_eq!(once_in(place, &["ab", ""], || draw("two")).unwrap(), "<svg>two</svg>");
        assert_eq!(once_in(None, &["a", "b"], || draw("three")).unwrap(), "<svg>three</svg>");
        assert!(once_in(place, &["c"], || Err("mistake".into())).is_err());
        assert_eq!(once_in(place, &["c"], || draw("mended")).unwrap(), "<svg>mended</svg>");

        // A damaged file is drawn again.
        for entry in fs::read_dir(folder.path()).unwrap().flatten() {
            fs::write(entry.path(), "<svg>on").unwrap();
        }
        assert_eq!(once_in(place, &["a", "b"], || draw("four")).unwrap(), "<svg>four</svg>");
    }

    #[test]
    fn the_oldest_pictures_are_removed() {
        let folder = tempfile::tempdir().unwrap();
        for age in 0..5u64 {
            let file = fs::File::create(folder.path().join(format!("{age}.svg"))).unwrap();
            file.set_len(10).unwrap();
            file.set_modified(SystemTime::now() - DAY * age as u32).unwrap();
        }
        fs::write(folder.path().join("other.txt"), "x").unwrap();
        let left = || {
            let mut names: Vec<_> = fs::read_dir(folder.path()).unwrap().flatten().map(|e| e.file_name()).collect();
            names.sort();
            names
        };
        trim(folder.path(), 4, 1000);
        assert_eq!(left(), ["0.svg", "1.svg", "2.svg", "3.svg", "other.txt"]);
        trim(folder.path(), 4, 25);
        assert_eq!(left(), ["0.svg", "1.svg", "other.txt"]);
    }
}
