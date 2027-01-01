#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! mdexplore: browse and preview Markdown files.
use eframe::egui;
use mdexplore_rust::{
    app, copying,
    media::{Drawer, Drawers},
    renderers, settings, store,
    ui::icons,
};
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

const USAGE: &str = "\
Browse and preview Markdown files.

Usage: mdexplore-rust [PATH]
       mdexplore-rust --export-pdf FILE.md [OUTPUT.pdf]

  PATH                 Folder to browse, or a file whose folder to browse
                       (default: the last folder used, or the home folder)
  --export-pdf         Write a PDF without opening a window
  --mermaid-backend X  Draw Mermaid diagrams with the official Mermaid (js,
                       the default) or with mmdr (rust)
  --debug              Print log messages to the terminal
  -h, --help           Show this text
  -V, --version        Show the version";

struct Args {
    path: Option<PathBuf>,
    export: Option<(PathBuf, PathBuf)>,
    debug: bool,
}

fn parse(args: impl Iterator<Item = std::ffi::OsString>) -> Result<Option<Args>, String> {
    let mut args = args.peekable();
    let (mut paths, mut export, mut debug) = (Vec::new(), false, false);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(None);
            }
            Some("-V" | "--version") => {
                println!("mdexplore-rust {} ({})", env!("CARGO_PKG_VERSION"), renderers::versions());
                return Ok(None);
            }
            Some("--debug") => debug = true,
            Some("--export-pdf") => export = true,
            Some("--mermaid-backend") => {
                let backend = args.next().unwrap_or_default();
                Drawer::prefer(&backend.to_string_lossy())?;
            }
            Some(text) if text.starts_with("--mermaid-backend=") => Drawer::prefer(&text[18..])?,
            Some("--") => paths.extend(args.by_ref()),
            Some(text) if text.starts_with('-') && text.len() > 1 => return Err(format!("Unknown option: {text}")),
            _ => paths.push(arg),
        }
    }
    let mut paths = paths.into_iter().map(|p| copying::local_path(&p));
    let (first, second) = (paths.next(), paths.next());
    if paths.next().is_some() || (second.is_some() && !export) {
        return Err("Too many arguments".into());
    }
    if export {
        let source = first.ok_or("--export-pdf needs a Markdown file")?;
        let output = second.unwrap_or_else(|| source.with_extension("pdf"));
        return Ok(Some(Args { path: None, export: Some((source, output)), debug }));
    }
    Ok(Some(Args { path: first, export: None, debug }))
}

/// The folder to open and the file to show in it.
fn starting_point(path: PathBuf) -> Result<(PathBuf, Option<PathBuf>), String> {
    let path = std::path::absolute(&path).unwrap_or(path);
    if !path.exists() {
        return Err(format!("Path does not exist: {}", path.display()));
    }
    let path = path.canonicalize().unwrap_or(path);
    if path.is_dir() {
        return Ok((path, None));
    }
    match path.parent() {
        Some(folder) if path.is_file() => Ok((folder.to_path_buf(), Some(path.clone()))),
        _ => Err(format!("Path is not a directory: {}", path.display())),
    }
}

fn fail(message: &str) -> ExitCode {
    eprintln!("{message}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    settings::init(&["mdexplore"]);
    let args = match parse(std::env::args_os().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => return fail(&format!("{message}\n\n{USAGE}")),
    };
    if let Some((source, output)) = args.export {
        return match app::export_pdf(&source, &output, &Drawers::default()) {
            Ok(()) => {
                println!("{}", output.display());
                ExitCode::SUCCESS
            }
            Err(message) => {
                eprintln!("PDF export failed: {message}");
                ExitCode::FAILURE
            }
        };
    }
    renderers::want_updates();
    let config = store::config_path("mdexplore").map(|path| store::Config::load(&path)).unwrap_or_default();
    let start = args.path.or_else(|| config.startup_root()).unwrap_or_else(|| Path::new("/").into());
    let (root, file) = match starting_point(start) {
        Ok(found) => found,
        Err(message) => return fail(&message),
    };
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
const WINDOW_ID: &str = "mdexplore-rust";

fn run(root: &Path, file: Option<PathBuf>, debug: bool) -> eframe::Result {
    if debug {
        eprintln!("root {}, config {:?}", root.display(), store::config_path("mdexplore"));
    }
    let icon = icons::window_icon(include_bytes!("../../mdexplor-icon.png")).unwrap_or_default();
    let viewport = egui::ViewportBuilder::default()
        .with_app_id(WINDOW_ID)
        .with_title(format!("mdexplore - {}", root.display()))
        .with_inner_size([1848.0, 980.0])
        .with_min_inner_size([640.0, 400.0])
        .with_icon(icon);
    let options = eframe::NativeOptions { viewport, persist_window: false, ..Default::default() };
    eframe::run_native(
        "mdexplore",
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
        assert!(args(&[]).unwrap().unwrap().path.is_none());
        let found = args(&["--mermaid-backend", "rust", "--debug", "file:///tmp/a%20b"]).unwrap().unwrap();
        assert_eq!((found.path.unwrap(), found.debug), ("/tmp/a b".into(), true));
        let (source, output) = args(&["--export-pdf", "x/a.md"]).unwrap().unwrap().export.unwrap();
        assert_eq!((source, output), ("x/a.md".into(), "x/a.pdf".into()));
        for bad in [&["--nope"][..], &["a", "b"], &["--export-pdf"], &["--mermaid-backend=c"]] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn files_open_their_folder() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        std::fs::write(root.join("a.md"), "x").unwrap();
        assert_eq!(starting_point(root.clone()).unwrap(), (root.clone(), None));
        assert_eq!(starting_point(root.join("a.md")).unwrap(), (root.clone(), Some(root.join("a.md"))));
        assert!(starting_point(root.join("b")).unwrap_err().starts_with("Path does not exist"));
    }
}
