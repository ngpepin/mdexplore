#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! docexplore: browse Markdown and PDF files in one window.
use docexplore::{
    app::{App, Start},
    state::{self, ModeName},
};
use eframe::egui;
use mdexplore_rust::{
    copying,
    media::{Drawer, Drawers},
    renderers, settings,
    ui::icons,
};
use std::{ffi::OsString, path::PathBuf, process::ExitCode};

const USAGE: &str = "\
Browse Markdown and PDF files, in two modes of one window.

Usage: docexplore [--markdown | --pdf] [PATH]
       docexplore --export-pdf FILE.md [OUTPUT.pdf]

  PATH           Folder to browse, or a Markdown or PDF file to open
                 (default: everything as it was when the window was closed)
  --markdown     Start in Markdown mode
  --pdf          Start in PDF mode
  --export-pdf   Write a PDF of a Markdown file without opening a window
  --mermaid-backend js|rust
                 Draw Mermaid diagrams with the official Mermaid (js, the
                 default) or with mmdr (rust)
  -h, --help     Show this text
  -V, --version  Show the version";

#[derive(Debug, Default, PartialEq)]
struct Args {
    path: Option<PathBuf>,
    mode: Option<ModeName>,
    export: Option<(PathBuf, PathBuf)>,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Args>, String> {
    let (mut paths, mut mode, mut export) = (Vec::new(), None, false);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(None);
            }
            Some("-V" | "--version") => {
                println!("docexplore {} ({})", env!("CARGO_PKG_VERSION"), renderers::versions());
                return Ok(None);
            }
            Some("--markdown") => mode = Some(ModeName::Markdown),
            Some("--pdf") => mode = Some(ModeName::Pdf),
            Some("--export-pdf") => export = true,
            Some("--mermaid-backend") => Drawer::prefer(&args.next().unwrap_or_default().to_string_lossy())?,
            Some(text) if text.starts_with("--mermaid-backend=") => Drawer::prefer(&text[18..])?,
            Some("--") => paths.extend(args.by_ref()),
            // Placeholders of desktop files that were not filled in.
            Some("" | "%u" | "%U" | "%f" | "%F") => {}
            Some(text) if text.starts_with('-') && text.len() > 1 => return Err(format!("Unknown option: {text}")),
            _ => paths.push(arg),
        }
    }
    let mut paths = paths.into_iter().map(|path| copying::local_path(&path));
    let (path, second) = (paths.next(), paths.next());
    if paths.next().is_some() || (second.is_some() && !export) {
        return Err("Too many arguments".into());
    }
    if !export {
        return Ok(Some(Args { path, mode, export: None }));
    }
    let source = path.ok_or("--export-pdf needs a Markdown file")?;
    let output = second.unwrap_or_else(|| source.with_extension("pdf"));
    Ok(Some(Args { export: Some((source, output)), ..Args::default() }))
}

/// Where to start instead of where the window was closed.
fn starting_point(path: Option<PathBuf>, mode: Option<ModeName>) -> Result<Start, String> {
    let Some(path) = path else { return Ok(Start { mode, ..Start::default() }) };
    let path = path.canonicalize().map_err(|error| format!("Cannot open {}: {error}", path.display()))?;
    if path.is_dir() {
        return Ok(Start { mode, root: Some(path), document: None });
    }
    let own = ModeName::of_file(&path).filter(|own| mode.is_none_or(|mode| mode == *own));
    match (own, path.parent()) {
        (Some(mode), Some(folder)) => {
            Ok(Start { mode: Some(mode), root: Some(folder.to_path_buf()), document: Some(path) })
        },
        _ => Err(format!("Not a folder or a file of this mode: {}", path.display())),
    }
}

fn main() -> ExitCode {
    settings::init(&["mdexplore", "pdfexplore"]);
    let args = match parse(std::env::args_os().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Some((source, output)) = args.export {
        return match mdexplore_rust::app::export_pdf(&source, &output, &Drawers::default()) {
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
    let start = match starting_point(args.path, args.mode) {
        Ok(start) => start,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match run(start) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Could not open the window: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Window class on X11 and app id on Wayland. The launcher that
/// `install-update.sh` writes names it, so that the window belongs to the
/// launcher when it is pinned to the dock.
const WINDOW_ID: &str = "docexplore";

fn run(start: Start) -> eframe::Result {
    let icon = icons::window_icon(include_bytes!("../docexplore-icon.png")).unwrap_or_default();
    let viewport = egui::ViewportBuilder::default()
        .with_app_id(WINDOW_ID)
        .with_title("docexplore")
        .with_inner_size([1848.0, 980.0])
        .with_min_inner_size([720.0, 400.0])
        .with_icon(icon);
    let options = eframe::NativeOptions { viewport, persist_window: false, ..Default::default() };
    eframe::run_native(
        "docexplore",
        options,
        Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx, state::path(), start)))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_lines() {
        let args = |list: &[&str]| parse(list.iter().map(|a| (*a).into())).map(Option::unwrap);
        assert_eq!(args(&["%f"]).unwrap(), Args::default());
        let found = args(&["--mermaid-backend=js", "--pdf", "file:///tmp/a%20b"]).unwrap();
        assert_eq!((found.path.unwrap(), found.mode), ("/tmp/a b".into(), Some(ModeName::Pdf)));
        assert_eq!(args(&["--export-pdf", "x/a.md"]).unwrap().export, Some(("x/a.md".into(), "x/a.pdf".into())));
        for bad in [&["--nope"][..], &["a", "b"], &["--export-pdf"], &["--export-pdf", "a", "b", "c"], &["--mermaid-backend", "c"]] {
            assert!(args(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_file_or_option_chooses_the_mode() {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().canonicalize().unwrap();
        for name in ["a.md", "b.pdf", "c.txt"] {
            std::fs::write(root.join(name), "x").unwrap();
        }
        let start = |name: &str, mode| starting_point(Some(root.join(name)), mode);
        let found = start("a.md", None).unwrap();
        assert_eq!(
            (found.mode, found.root.as_ref(), found.document),
            (Some(ModeName::Markdown), Some(&root), Some(root.join("a.md")))
        );
        assert_eq!(start("b.pdf", Some(ModeName::Pdf)).unwrap().mode, Some(ModeName::Pdf));
        assert_eq!(start("", None).unwrap().mode, None, "a folder opens in the mode used last");
        assert_eq!(start("", Some(ModeName::Markdown)).unwrap().mode, Some(ModeName::Markdown));
        for (name, mode) in [("c.txt", None), ("missing", None), ("a.md", Some(ModeName::Pdf))] {
            assert!(start(name, mode).is_err(), "{name}");
        }
    }
}
