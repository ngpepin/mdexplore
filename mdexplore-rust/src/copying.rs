//! Copying documents to the clipboard or to a folder.
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, percent_encode};
use std::{
    collections::HashSet,
    fs, io,
    path::{Path, PathBuf},
};

const PATH: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'/')
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'!')
    .remove(b'$')
    .remove(b'&')
    .remove(b'\'')
    .remove(b'(')
    .remove(b')')
    .remove(b'*')
    .remove(b'+')
    .remove(b',')
    .remove(b'=')
    .remove(b':')
    .remove(b'@');

pub fn file_uri(path: &Path) -> String {
    #[cfg(unix)]
    let bytes = std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str());
    #[cfg(not(unix))]
    let text = format!("/{}", path.to_string_lossy().replace('\\', "/"));
    #[cfg(not(unix))]
    let bytes = text.as_bytes();
    format!("file://{}", percent_encode(bytes, PATH))
}

/// A path from the command line: `~`, `file://` links and plain paths.
pub fn local_path(arg: &std::ffi::OsStr) -> PathBuf {
    let Some(text) = arg.to_str() else { return arg.into() };
    if text.starts_with("file:")
        && let Some(path) = url::Url::parse(text).ok().and_then(|u| u.to_file_path().ok())
    {
        return path;
    }
    match (text.strip_prefix('~'), crate::store::home()) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with('/') => home.join(rest.trim_start_matches('/')),
        _ => text.into(),
    }
}

/// Existing files, each once.
pub fn unique_files(files: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    files
        .into_iter()
        .filter(|p| p.is_file())
        .filter(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())))
        .collect()
}

/// Copy a file with its times; an existing file is replaced.
pub fn copy_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::copy(from, to)?;
    keep_times(from, to);
    Ok(())
}

/// Give `to` the modification time of `from`, if possible.
pub fn keep_times(from: &Path, to: &Path) {
    let Ok(times) = fs::metadata(from) else { return };
    let mut set = fs::FileTimes::new();
    if let Ok(time) = times.modified() {
        set = set.set_modified(time);
    }
    if let Ok(time) = times.accessed() {
        set = set.set_accessed(time);
    }
    let _ = fs::File::options().write(true).open(to).and_then(|file| file.set_times(set));
}

/// The clipboard as file managers and text fields read it.
struct Contents {
    uris: String,
    gnome: String,
    text: String,
}

impl Contents {
    fn new(files: &[PathBuf]) -> Self {
        let uris: Vec<String> = files.iter().map(|p| file_uri(p)).collect();
        let text: Vec<_> = files.iter().map(|p| p.to_string_lossy()).collect();
        Self { uris: uris.join("\r\n") + "\r\n", gnome: format!("copy\n{}", uris.join("\n")), text: text.join("\n") }
    }
}

/// Holds the clipboard while this program owns it.
#[derive(Default)]
pub struct Clipboard {
    #[cfg(target_os = "linux")]
    x11: Option<x11::Owner>,
    #[cfg(not(target_os = "linux"))]
    other: Option<arboard::Clipboard>,
}

impl Clipboard {
    /// Offer files for pasting.
    ///
    /// # Errors
    /// No clipboard can be reached.
    pub fn set_files(&mut self, files: &[PathBuf]) -> Result<(), String> {
        let contents = Contents::new(files);
        #[cfg(target_os = "linux")]
        {
            if std::env::var_os("WAYLAND_DISPLAY").is_some() && wayland(&contents).is_ok() {
                return Ok(());
            }
            self.x11 = None;
            self.x11 = Some(x11::Owner::start(contents).map_err(|e| e.to_string())?);
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (contents.uris, contents.gnome, contents.text);
            let clipboard = match &mut self.other {
                Some(clipboard) => clipboard,
                none => none.insert(arboard::Clipboard::new().map_err(|e| e.to_string())?),
            };
            clipboard.set().file_list(files).map_err(|e| e.to_string())
        }
    }
}

#[cfg(target_os = "linux")]
fn wayland(contents: &Contents) -> Result<(), wl_clipboard_rs::copy::Error> {
    use wl_clipboard_rs::copy::{MimeSource, MimeType, Options, Source};
    let offer = |mime: &str, text: &str| MimeSource {
        source: Source::Bytes(text.as_bytes().into()),
        mime_type: MimeType::Specific(mime.to_owned()),
    };
    let text = MimeSource { source: Source::Bytes(contents.text.as_bytes().into()), mime_type: MimeType::Text };
    let offers = vec![
        offer("text/uri-list", &contents.uris),
        offer("x-special/gnome-copied-files", &contents.gnome),
        text,
    ];
    Options::new().copy_multi(offers)
}

#[cfg(target_os = "linux")]
mod x11 {
    use super::Contents;
    use std::{error::Error, thread};
    use x11rb::{
        CURRENT_TIME,
        connection::Connection,
        protocol::{
            Event,
            xproto::{
                Atom, AtomEnum, ConnectionExt, CreateWindowAux, EventMask, PropMode, SELECTION_NOTIFY_EVENT,
                SelectionNotifyEvent, SelectionRequestEvent, WindowClass,
            },
        },
        rust_connection::RustConnection,
        wrapper::ConnectionExt as _,
    };

    x11rb::atom_manager! {
        Atoms: AtomsCookie {
            CLIPBOARD, TARGETS, UTF8_STRING, STOP: b"MDEXPLORE_STOP",
            URIS: b"text/uri-list", GNOME: b"x-special/gnome-copied-files",
            PLAIN: b"text/plain", PLAIN_UTF8: b"text/plain;charset=utf-8",
        }
    }

    /// Owns the X11 clipboard on a thread until dropped or replaced.
    pub struct Owner {
        window: u32,
        stop: Atom,
    }

    impl Owner {
        pub fn start(contents: Contents) -> Result<Self, Box<dyn Error>> {
            let (connection, screen) = x11rb::connect(None)?;
            let root = connection.setup().roots[screen].root;
            let atoms = Atoms::new(&connection)?.reply()?;
            let window = connection.generate_id()?;
            let (class, aux) = (WindowClass::INPUT_ONLY, CreateWindowAux::new());
            connection.create_window(0, window, root, 0, 0, 1, 1, 0, class, 0, &aux)?.check()?;
            connection.set_selection_owner(window, atoms.CLIPBOARD, CURRENT_TIME)?.check()?;
            if connection.get_selection_owner(atoms.CLIPBOARD)?.reply()?.owner != window {
                return Err("The clipboard is in use".into());
            }
            thread::Builder::new().name("clipboard".into()).spawn(move || {
                let _ = serve(&connection, &atoms, &contents);
            })?;
            Ok(Self { window, stop: atoms.STOP })
        }
    }

    impl Drop for Owner {
        fn drop(&mut self) {
            // Wakes the thread, which then gives up the clipboard.
            let stop = || -> Result<(), Box<dyn Error>> {
                let (connection, _) = x11rb::connect(None)?;
                let message = x11rb::protocol::xproto::ClientMessageEvent::new(32, self.window, self.stop, [0; 5]);
                connection.send_event(false, self.window, EventMask::NO_EVENT, message)?.check()?;
                Ok(())
            };
            let _ = stop();
        }
    }

    fn serve(connection: &RustConnection, atoms: &Atoms, contents: &Contents) -> Result<(), Box<dyn Error>> {
        loop {
            match connection.wait_for_event()? {
                Event::SelectionRequest(request) => answer(connection, atoms, contents, &request)?,
                Event::SelectionClear(event) if event.selection == atoms.CLIPBOARD => return Ok(()),
                Event::ClientMessage(event) if event.type_ == atoms.STOP => return Ok(()),
                _ => {}
            }
        }
    }

    fn answer(
        connection: &RustConnection,
        atoms: &Atoms,
        contents: &Contents,
        request: &SelectionRequestEvent,
    ) -> Result<(), Box<dyn Error>> {
        let property = if request.property == x11rb::NONE { request.target } else { request.property };
        let to = request.requestor;
        let text = [atoms.UTF8_STRING, atoms.PLAIN_UTF8, atoms.PLAIN];
        let mut done = property;
        if request.target == atoms.TARGETS {
            let targets = [&[atoms.TARGETS, atoms.URIS, atoms.GNOME][..], &text[..]].concat();
            connection.change_property32(PropMode::REPLACE, to, property, AtomEnum::ATOM, &targets)?;
        } else {
            let bytes = match request.target {
                target if target == atoms.URIS => contents.uris.as_bytes(),
                target if target == atoms.GNOME => contents.gnome.as_bytes(),
                target if text.contains(&target) => contents.text.as_bytes(),
                _ => {
                    done = x11rb::NONE;
                    &[]
                }
            };
            if done != x11rb::NONE {
                connection.change_property8(PropMode::REPLACE, to, property, request.target, bytes)?;
            }
        }
        let reply = SelectionNotifyEvent {
            response_type: SELECTION_NOTIFY_EVENT,
            sequence: 0,
            time: request.time,
            requestor: to,
            selection: request.selection,
            target: request.target,
            property: done,
        };
        connection.send_event(false, to, EventMask::NO_EVENT, reply)?;
        connection.flush()?;
        Ok(())
    }


}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uris_and_clipboard_text() {
        assert_eq!(file_uri(Path::new("/a b/é#1%.md")), "file:///a%20b/%C3%A9%231%25.md");
        let contents = Contents::new(&["/x/a.md".into(), "/x/b.md".into()]);
        assert_eq!(contents.uris, "file:///x/a.md\r\nfile:///x/b.md\r\n");
        assert_eq!(contents.gnome, "copy\nfile:///x/a.md\nfile:///x/b.md");
        assert_eq!(contents.text, "/x/a.md\n/x/b.md");
    }

    #[test]
    fn copies_keep_their_time() {
        let folder = tempfile::tempdir().unwrap();
        let (a, b) = (folder.path().join("a"), folder.path().join("b"));
        fs::write(&a, "x").unwrap();
        let time = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        fs::File::options().write(true).open(&a).unwrap().set_modified(time).unwrap();
        copy_file(&a, &b).unwrap();
        assert_eq!(fs::metadata(&b).unwrap().modified().unwrap(), time);
        assert_eq!(unique_files([a.clone(), b, a, folder.path().join("c")]).len(), 2);
    }
}
