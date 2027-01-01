//! What is remembered when the window is closed, in `~/.docexplore.cfg`.
//!
//! Recent folders, views, highlights and the like are not in here: each mode
//! keeps them where mdexplore and pdfexplore do, so that all programs share them.
use mdexplore_rust::store;
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModeName {
    #[default]
    Markdown,
    Pdf,
}

impl ModeName {
    pub const ALL: [Self; 2] = [Self::Markdown, Self::Pdf];
    pub const TITLES: [&'static str; 2] = ["Markdown", "PDF"];

    /// The program whose recent folders and saved marks this mode uses.
    pub fn program(self) -> &'static str {
        match self {
            Self::Markdown => "mdexplore",
            Self::Pdf => pdfexplore_rust::app::APP,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// The mode that shows this kind of file.
    pub fn of_file(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?.to_ascii_lowercase();
        match extension.as_str() {
            "md" => Some(Self::Markdown),
            "pdf" => Some(Self::Pdf),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModeState {
    pub root: Option<PathBuf>,
    /// The folder last selected, or the folder of the last selected document.
    pub scope: Option<PathBuf>,
    pub open_folders: Vec<PathBuf>,
    pub document: Option<PathBuf>,
    /// Whether the document, not a folder, is selected in the tree.
    pub document_selected: bool,
    pub search: String,
    /// Whether the text in the search field was being searched for.
    pub search_active: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct State {
    pub mode: ModeName,
    pub tree_width: Option<f32>,
    pub markdown: ModeState,
    pub pdf: ModeState,
}

pub fn path() -> Option<PathBuf> {
    store::config_path("docexplore")
}

impl State {
    /// A missing or damaged file gives the defaults.
    pub fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let mut state: Self = serde_json::from_str(&text).unwrap_or_default();
        state.tree_width = state.tree_width.filter(|w| w.is_finite());
        state
    }

    /// # Errors
    /// The file cannot be written, or a folder's name is not valid Unicode.
    pub fn save(&self, path: &Path) -> io::Result<()> {
        store::atomic_write_text(path, &(serde_json::to_string_pretty(self)? + "\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_choose_the_mode() {
        let of = |name: &str| ModeName::of_file(Path::new(name));
        assert_eq!((of("a/b.md"), of("B.PDF")), (Some(ModeName::Markdown), Some(ModeName::Pdf)));
        assert_eq!((of("a.txt"), of("pdf")), (None, None));
        assert!(ModeName::ALL.iter().enumerate().all(|(index, mode)| mode.index() == index));
    }

    #[test]
    fn damaged_or_partial_files_are_no_obstacle() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("state");
        assert_eq!(State::load(&file), State::default());
        std::fs::write(&file, "{broken").unwrap();
        assert_eq!(State::load(&file), State::default());
        std::fs::write(&file, r#"{"mode":"pdf","later":1,"pdf":{"search":"é \"x\""}}"#).unwrap();
        let state = State::load(&file);
        assert_eq!((state.mode, state.pdf.search.as_str()), (ModeName::Pdf, "é \"x\""));
        state.save(&file).unwrap();
        assert_eq!(State::load(&file), state);
    }
}
