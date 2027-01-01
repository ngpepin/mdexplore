//! Folders and documents marked as favourites, and how this computer spells
//! the word.
//!
//! Each program keeps one list in the home folder, such as
//! `~/.mdexplore-favorites.json`, because the Recent menu needs all favourite
//! folders at once. The Python programs do not know the file.
use crate::{
    jobs::{Stamp, stamp},
    store,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    io,
    path::{Path, PathBuf},
    sync::LazyLock,
    time::{SystemTime, UNIX_EPOCH},
};

/// How many favourite folders the Recent menu shows.
pub const MAX_IN_MENU: usize = 10;

/// The favourites of one program, by path without symbolic links.
#[derive(Debug, Default)]
pub struct Favorites {
    file: Option<PathBuf>,
    /// The file as it was last read.
    seen: Stamp,
    /// When each one was marked, in milliseconds since 1970.
    marked: HashMap<PathBuf, u64>,
}

impl Favorites {
    pub fn of(app: &str) -> Self {
        Self::at(store::home().map(|home| home.join(store::sidecar(app, "favorites"))))
    }

    pub fn at(file: Option<PathBuf>) -> Self {
        let mut favorites = Self { file, ..Self::default() };
        favorites.read();
        favorites
    }

    /// Take over what other windows have changed.
    pub fn read(&mut self) {
        if let Some(file) = &self.file {
            self.seen = stamp(file);
            self.marked = times(store::load_files_payload(file));
        }
    }

    /// The file to look at for changes, with its state when it was last read.
    pub fn watched(&self) -> Option<(PathBuf, Stamp)> {
        self.file.clone().map(|file| (file, self.seen))
    }

    pub fn contains(&self, path: &Path) -> bool {
        self.marked.contains_key(path)
    }

    /// Mark or unmark resolved paths.
    ///
    /// # Errors
    /// The list cannot be written, or a path is not valid Unicode.
    pub fn set(&mut self, paths: &[PathBuf], on: bool) -> io::Result<()> {
        let file = self.file.as_ref().ok_or_else(|| io::Error::other("there is no home folder"))?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_millis() as u64);
        let entry = |path: &PathBuf| {
            let name = path.to_str().ok_or_else(|| io::Error::other("the name is not valid Unicode"))?;
            Ok((name.to_owned(), on.then(|| Value::from(now))))
        };
        let changes: Vec<_> = paths.iter().map(entry).collect::<io::Result<_>>()?;
        self.marked = times(store::update_files_sidecar(file, changes, false)?);
        self.seen = stamp(file);
        Ok(())
    }

    /// Split the folders of the Recent menu, newest first, into the favourites
    /// at its top and the others. Favourite folders that were never a root, or
    /// too long ago to be in `recent`, follow those that were.
    pub fn menu(&self, recent: &[PathBuf]) -> (Vec<PathBuf>, Vec<PathBuf>) {
        let mut top: Vec<PathBuf> = recent.iter().filter(|folder| self.contains(folder)).cloned().collect();
        let mut rest: Vec<_> = self.marked.iter().filter(|(path, _)| !recent.contains(path)).collect();
        rest.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let room = MAX_IN_MENU.saturating_sub(top.len());
        top.extend(rest.into_iter().map(|(path, _)| path).filter(|path| path.is_dir()).take(room).cloned());
        top.truncate(MAX_IN_MENU);
        let others = recent.iter().filter(|folder| !top.contains(folder)).cloned().collect();
        (top, others)
    }
}

fn times(entries: BTreeMap<String, Value>) -> HashMap<PathBuf, u64> {
    entries.into_iter().map(|(path, time)| (path.into(), time.as_u64().unwrap_or(0))).collect()
}

/// "Favourites" or "Favorites", whichever is usual where this computer is.
pub fn word() -> &'static str {
    static WORD: LazyLock<&str> = LazyLock::new(|| if british_here() { "Favourites" } else { "Favorites" });
    *WORD
}

#[cfg(all(unix, not(target_os = "macos")))]
fn british_here() -> bool {
    british(|name| std::env::var(name).ok())
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn british_here() -> bool {
    sys_locale::get_locale().is_some_and(|name| spells_british(&name))
}

/// The language and the regional formats are set apart: a Canadian desktop
/// often has `LANG=en_US.UTF-8` with `LC_MONETARY=en_CA.UTF-8`. Money tells the
/// region best, as some people choose foreign formats for dates or paper.
#[cfg(any(test, all(unix, not(target_os = "macos"))))]
fn british(variable: impl Fn(&str) -> Option<String>) -> bool {
    let set = |name: &str| variable(name).filter(|value| !value.is_empty());
    ["LC_MONETARY", "LC_MESSAGES"].iter().any(|category| {
        let value = set("LC_ALL").or_else(|| set(category)).or_else(|| set("LANG"));
        value.is_some_and(|name| spells_british(&name))
    })
}

/// Whether a locale such as `en_CA.UTF-8` or `en-GB` is of a country where
/// "favourites" is the usual English spelling.
fn spells_british(locale: &str) -> bool {
    const COUNTRIES: [&str; 27] = [
        "AU", "BB", "BW", "BZ", "CA", "CY", "GB", "GH", "GY", "HK", "IE", "IN", "JM", "KE", "LK", "MT", "MY", "NA", "NG",
        "NZ", "PK", "SG", "TT", "UG", "UK", "ZA", "ZW",
    ];
    let name = locale.split(['.', '@']).next().unwrap_or_default();
    name.split(['_', '-']).skip(1).any(|part| COUNTRIES.iter().any(|country| part.eq_ignore_ascii_case(country)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn the_spelling_follows_the_region() {
        let here = |set: &[(&str, &str)]| {
            british(|name| set.iter().find(|(own, _)| *own == name).map(|(_, value)| (*value).to_owned()))
        };
        assert!(!here(&[]));
        assert!(!here(&[("LANG", "C.UTF-8")]));
        assert!(!here(&[("LANG", "en_US.UTF-8")]));
        assert!(!here(&[("LANG", "de_DE.UTF-8")]));
        for name in ["en_CA.UTF-8", "en_GB", "en_AU.utf8", "fr_CA.UTF-8@x", "en-NZ"] {
            assert!(here(&[("LANG", name)]), "{name}");
        }
        // The language of the desktop is American, its region is not.
        assert!(here(&[("LANG", "en_US.UTF-8"), ("LC_MONETARY", "en_CA.UTF-8")]));
        assert!(here(&[("LANG", "en_GB.UTF-8"), ("LC_MONETARY", "en_US.UTF-8")]));
        // British dates alone do not make a region.
        assert!(!here(&[("LANG", "en_US.UTF-8"), ("LC_TIME", "en_GB.UTF-8")]));
        assert!(!here(&[("LANG", "en_CA.UTF-8"), ("LC_ALL", "en_US.UTF-8")]));
        assert!(here(&[("LANG", "en_CA.UTF-8"), ("LC_ALL", "")]));
    }

    #[test]
    fn favourites_are_shared_between_windows() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("list.json");
        let (a, b) = (PathBuf::from("/x/a.md"), PathBuf::from("/x/b"));
        let mut first = Favorites::at(Some(file.clone()));
        let mut second = Favorites::at(Some(file.clone()));
        first.set(std::slice::from_ref(&a), true).unwrap();
        second.set(std::slice::from_ref(&b), true).unwrap();
        assert!(second.contains(&a) && second.contains(&b), "nothing of the other window is lost");
        assert_ne!(first.watched(), second.watched());
        first.read();
        assert!(first.contains(&b));
        first.set(&[a.clone(), b], false).unwrap();
        assert!(!first.contains(&a) && !file.exists());

        fs::write(&file, "{damaged").unwrap();
        assert!(!Favorites::at(Some(file)).contains(&a));
        assert!(Favorites::at(None).set(&[a], true).is_err());
    }

    #[test]
    fn the_menu_has_favourites_first() {
        let folder = tempfile::tempdir().unwrap();
        let make = |name: String| {
            let path = folder.path().join(name);
            fs::create_dir(&path).unwrap();
            path
        };
        let recent: Vec<PathBuf> = (0..14).map(|n| make(format!("r{n}"))).collect();
        let (old, new) = (make("old".into()), make("new".into()));
        let document = folder.path().join("a.md");
        fs::write(&document, "").unwrap();
        let mut favorites = Favorites::at(Some(folder.path().join("list.json")));
        assert_eq!(favorites.menu(&recent), (vec![], recent.clone()));

        favorites.set(&[recent[5].clone(), document, folder.path().join("gone")], true).unwrap();
        favorites.marked.extend([(old.clone(), 1), (new.clone(), 2), (recent[2].clone(), 0)]);
        let (top, others) = favorites.menu(&recent);
        assert_eq!(top, [recent[2].clone(), recent[5].clone(), new, old]);
        assert_eq!(others.len(), 12);

        // One too many stays in its place among the others.
        favorites.set(&recent[1..13], true).unwrap();
        let (top, others) = favorites.menu(&recent);
        assert_eq!(top, recent[1..11]);
        assert_eq!(others, [&recent[..1], &recent[11..]].concat());
    }
}
