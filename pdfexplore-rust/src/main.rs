#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! pdfexplore: browse PDF files, highlight text in them and add notes.
use eframe::egui;
use mdexplore_rust::{copying, settings, store, ui::icons};
use pdfexplore_rust::app;
use std::{
    ffi::OsString,
    io::IsTerminal,
    path::{Path, PathBuf},
    process::ExitCode,
};

const USAGE: &str = "\
Browse and highlight PDF files.

Usage: pdfexplore-rust [PATH]

  PATH           Folder to browse, or a PDF file to open (default: the current
                 folder in a terminal, else the last folder used, or the home
                 folder)
  --debug        Print log messages to the terminal
  -h, --help     Show this text
  -V, --version  Show the version";

struct Args {
    path: Option<PathBuf>,
    debug: bool,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Args>, String> {
    let (mut paths, mut debug) = (Vec::new(), false);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(None);
            }
            Some("-V" | "--version") => {
                println!("pdfexplore-rust {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            Some("--debug") => debug = true,
            Some("--") => paths.extend(args.by_ref()),
            // Placeholders of desktop files that were not filled in.
            Some("" | "%u" | "%U" | "%f" | "%F") => {}
            Some(text) if text.starts_with('-') && text.len() > 1 => return Err(format!("Unknown option: {text}")),
            _ => paths.push(arg),
        }
    }
    match &paths[..] {
        [] => Ok(Some(Args { path: None, debug })),
        [path] => Ok(Some(Args { path: Some(copying::local_path(path)), debug })),
        _ => Err("Too many arguments".into()),
    }
}

/// The folder to open and the file to show in it. A path that does not exist
/// gives the folder used last.
fn starting_point(path: Option<PathBuf>, last: impl FnOnce() -> PathBuf) -> (PathBuf, Option<PathBuf>) {
    let path = path.map(|path| path.canonicalize().unwrap_or(path));
    match path {
        Some(path) if path.is_dir() => (path, None),
        Some(path) if path.is_file() => (path.parent().unwrap_or(Path::new("/")).to_path_buf(), Some(path)),
        Some(path) => {
            eprintln!("Path does not exist: {}", path.display());
            (last(), None)
        }
        None => (last(), None),
    }
}

fn main() -> ExitCode {
    settings::init(&["pdfexplore"]);
    let args = match parse(std::env::args_os().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let terminal = std::io::stdin().is_terminal() || std::io::stdout().is_terminal();
    let path = args.path.or_else(|| std::env::current_dir().ok().filter(|_| terminal));
    let (root, file) = starting_point(path, || {
        let config = store::config_path("pdfexplore").map(|path| store::Config::load(&path)).unwrap_or_default();
        config.startup_root().unwrap_or_else(|| Path::new("/").into())
    });
    match run(&root, file, args.debug) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Could not open the window: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Window class on X11 and app id on Wayland. It differs from the Python app's,
/// so that a desktop's dock keeps the two apart; `install-update.sh` writes a
/// launcher that names it.
const WINDOW_ID: &str = "pdfexplore-rust";

fn run(root: &Path, file: Option<PathBuf>, debug: bool) -> eframe::Result {
    if debug {
        eprintln!("[pdfexplore] root {}, config {:?}", root.display(), store::config_path("pdfexplore"));
    }
    let icon = icons::as_window_icon(icons::Icon::Pdf).unwrap_or_default();
    let viewport = egui::ViewportBuilder::default()
        .with_app_id(WINDOW_ID)
        .with_title(format!("pdfexplore - {}", root.display()))
        .with_inner_size([1848.0, 980.0])
        .with_min_inner_size([640.0, 400.0])
        .with_icon(icon);
    let options = eframe::NativeOptions { viewport, persist_window: false, ..Default::default() };
    eframe::run_native(
        "pdfexplore",
        options,
        Box::new(move |cc| {
            let mut app = app::App::new(&cc.egui_ctx, root);
            if let Some(file) = &file {
                app.go_to(file);
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Option<Args>, String> {
        parse(list.iter().map(|a| (*a).into()))
    }

    #[test]
    fn command_lines() {
        assert!(args(&["%u"]).unwrap().unwrap().path.is_none());
        let found = args(&["--debug", "file:///tmp/a%20b.pdf"]).unwrap().unwrap();
        assert_eq!((found.path.unwrap(), found.debug), ("/tmp/a b.pdf".into(), true));
        assert!(args(&["--nope"]).is_err() && args(&["a", "b"]).is_err());
    }

    #[test]
    fn files_open_their_folder() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        std::fs::write(root.join("a.pdf"), "x").unwrap();
        let start = |path: &str| starting_point(Some(root.join(path)), || "/last".into());
        assert_eq!(start(""), (root.clone(), None));
        assert_eq!(start("a.pdf"), (root.clone(), Some(root.join("a.pdf"))));
        assert_eq!(start("b.pdf"), ("/last".into(), None));
        assert_eq!(starting_point(None, || "/last".into()), ("/last".into(), None));
    }
}
