//! The programs that draw diagrams: a version of each is built in, and newer
//! ones are downloaded to the cache folder when the user agrees. Diagrams are
//! always drawn on this computer.
use crate::{media, script, settings, store};
use base64::Engine as _;
use serde_json::Value;
use sha2::Digest;
use std::{
    borrow::Cow,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    Mermaid,
    Mmdr,
    PlantUml,
}

type Version = [u32; 3];

impl Part {
    pub const ALL: [Self; 3] = [Self::Mermaid, Self::Mmdr, Self::PlantUml];

    pub fn name(self) -> &'static str {
        match self {
            Self::Mermaid => "Mermaid",
            Self::Mmdr => "mmdr",
            Self::PlantUml => "PlantUML",
        }
    }

    /// Its folder in the cache.
    fn id(self) -> &'static str {
        match self {
            Self::Mermaid => "mermaid",
            Self::Mmdr => "mmdr",
            Self::PlantUml => "plantuml",
        }
    }

    /// The version in this executable.
    pub fn built_in(self) -> &'static str {
        match self {
            Self::Mermaid => "13.0.0",
            Self::Mmdr => "0.3.1",
            Self::PlantUml => "1.2026.10",
        }
    }

    /// The files kept of a download; without the first it is useless.
    fn files(self) -> &'static [&'static str] {
        match self {
            Self::Mermaid => &["mermaid.min.js", "LICENSE", "THIRD_PARTY_NOTICES"],
            Self::Mmdr => &["mmdr", "LICENSE"],
            Self::PlantUml => &["plantuml.js", "themes.js", "emoji.js", "openiconic.js", "LICENSE"],
        }
    }
}

/// One version of a program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    pub part: Part,
    pub version: String,
    /// `None` for the one that is built in.
    folder: Option<PathBuf>,
}

impl Package {
    fn built_in(part: Part) -> Self {
        Self { part, version: part.built_in().into(), folder: None }
    }

    pub fn file(&self, name: &str) -> Option<Cow<'static, str>> {
        if let Some(folder) = &self.folder
            && self.part.files().contains(&name)
            && let Ok(text) = fs::read_to_string(folder.join(name))
        {
            return Some(text.into());
        }
        let text = match (self.part, name) {
            (Part::Mermaid, "mermaid.min.js") => include_str!("../assets/renderers/mermaid/mermaid.min.js"),
            (Part::PlantUml, "plantuml.js") => include_str!("../assets/renderers/plantuml/plantuml.js"),
            (Part::PlantUml, "themes.js") => include_str!("../assets/renderers/plantuml/themes.js"),
            (Part::PlantUml, "emoji.js") => include_str!("../assets/renderers/plantuml/emoji.js"),
            (Part::PlantUml, "openiconic.js") => include_str!("../assets/renderers/plantuml/openiconic.js"),
            // Not part of the downloads.
            (Part::PlantUml, "c4.min.js") => include_str!("../assets/renderers/plantuml/c4.min.js"),
            _ => return None,
        };
        Some(text.into())
    }

    /// The downloaded program, if this is one that runs by itself.
    pub fn program(&self) -> Option<PathBuf> {
        (self.part == Part::Mmdr).then(|| self.folder.as_ref().map(|f| f.join("mmdr"))).flatten()
    }
}

/// Only released versions: three numbers.
fn parse(version: &str) -> Option<Version> {
    let mut numbers = version.split('.').map(|n| if n.len() < 9 { n.parse().ok() } else { None });
    let found = [numbers.next()??, numbers.next()??, numbers.next()??];
    numbers.next().is_none().then_some(found)
}

/// Where downloaded versions are kept.
pub fn folder() -> Option<PathBuf> {
    Some(store::cache_folder()?.join("renderers"))
}

/// The newest version of a program in `folder` or built in.
fn newest(part: Part, folder: Option<&Path>) -> Package {
    let own = Package::built_in(part);
    let least = parse(&own.version).unwrap_or_default();
    let entries = folder.and_then(|f| fs::read_dir(f.join(part.id())).ok()).into_iter().flatten().flatten();
    let found = entries.filter_map(|entry| {
        let name = entry.file_name().into_string().ok()?;
        let version = parse(&name).filter(|v| *v > least)?;
        entry.path().join(part.files()[0]).is_file().then(|| (version, name, entry.path()))
    });
    found.max().map_or(own, |(_, version, path)| Package { part, version, folder: Some(path) })
}

static IN_USE: RwLock<Vec<Package>> = RwLock::new(Vec::new());
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// The version of a program that draws diagrams now.
pub fn in_use(part: Part) -> Package {
    let find = |list: &[Package]| list.iter().find(|p| p.part == part).cloned();
    if let Some(found) = find(&IN_USE.read().unwrap_or_else(PoisonError::into_inner)) {
        return found;
    }
    let mut list = IN_USE.write().unwrap_or_else(PoisonError::into_inner);
    find(&list).unwrap_or_else(|| {
        // Tests must not depend on what this computer has downloaded.
        let package = newest(part, if cfg!(test) { None } else { folder() }.as_deref());
        list.push(package.clone());
        package
    })
}

/// Goes up when another version is used from now on.
pub fn changes() -> u64 {
    CHANGES.load(Ordering::Relaxed)
}

fn use_now(package: Package) {
    let mut list = IN_USE.write().unwrap_or_else(PoisonError::into_inner);
    list.retain(|p| p.part != package.part);
    list.push(package);
    CHANGES.fetch_add(1, Ordering::Relaxed);
}

// ---- newer versions -------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Update {
    pub part: Part,
    pub from: String,
    pub to: String,
    url: String,
    checksum: Checksum,
}

#[derive(Debug, Clone, PartialEq)]
enum Checksum {
    Sha256(Vec<u8>),
    Sha512(Vec<u8>),
}

impl Checksum {
    fn fits(&self, bytes: &[u8]) -> bool {
        match self {
            Self::Sha256(sum) => sha2::Sha256::digest(bytes).as_slice() == sum,
            Self::Sha512(sum) => sha2::Sha512::digest(bytes).as_slice() == sum,
        }
    }
}

#[cfg(test)]
impl Update {
    pub fn sample(part: Part, to: &str) -> Self {
        let checksum = Checksum::Sha256(Vec::new());
        Self { part, from: part.built_in().into(), to: to.into(), url: "https://127.0.0.1:1/".into(), checksum }
    }
}

/// Released builds of mmdr that can be unpacked here.
fn mmdr_target() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
        ("macos", "x86_64") => Some("x86_64-apple-darwin"),
        ("macos", "aarch64") => Some("aarch64-apple-darwin"),
        _ => None,
    }
}

fn latest_address(part: Part) -> Option<&'static str> {
    match part {
        Part::Mermaid => Some("https://registry.npmjs.org/mermaid/latest"),
        Part::PlantUml => Some("https://registry.npmjs.org/@plantuml/core/latest"),
        Part::Mmdr => {
            mmdr_target().map(|_| "https://api.github.com/repos/1jehuang/mermaid-rs-renderer/releases/latest")
        }
    }
}

/// Read the answer about the latest version; `None` if it is not newer than `from`.
fn read_latest(part: Part, from: &str, answer: &Value) -> Option<Update> {
    let (version, url, checksum) = if part == Part::Mmdr {
        let name = format!("mmdr-{}.tar.gz", mmdr_target()?);
        let asset = answer["assets"].as_array()?.iter().find(|a| a["name"].as_str() == Some(&name))?;
        let sum = asset["digest"].as_str()?.strip_prefix("sha256:")?;
        let bytes: Option<Vec<u8>> = (sum.len() == 64 && sum.is_ascii())
            .then(|| (0..32).map(|n| u8::from_str_radix(&sum[2 * n..2 * n + 2], 16).ok()).collect())?;
        let version = answer["tag_name"].as_str()?.trim_start_matches('v');
        (version, asset["browser_download_url"].as_str()?, Checksum::Sha256(bytes?))
    } else {
        let sums = answer["dist"]["integrity"].as_str()?;
        let sum = sums.split_whitespace().find_map(|s| s.strip_prefix("sha512-"))?;
        let bytes = base64::engine::general_purpose::STANDARD.decode(sum).ok()?;
        (answer["version"].as_str()?, answer["dist"]["tarball"].as_str()?, Checksum::Sha512(bytes))
    };
    let trusted = ["https://registry.npmjs.org/", "https://github.com/1jehuang/mermaid-rs-renderer/"];
    let newer = parse(version)? > parse(from)?;
    (newer && trusted.iter().any(|t| url.starts_with(t)))
        .then(|| Update { part, from: from.into(), to: version.into(), url: url.into(), checksum })
}

static WANTS_UPDATES: AtomicBool = AtomicBool::new(false);

/// The first window that draws diagrams should look for newer versions.
pub fn want_updates() {
    WANTS_UPDATES.store(settings::flag("MDEXPLORE_CHECK_RENDERER_UPDATES", true), Ordering::Relaxed);
}

/// True once after [`want_updates`].
pub fn wants_updates() -> bool {
    WANTS_UPDATES.swap(false, Ordering::Relaxed)
}

/// The versions in use, for people.
pub fn versions() -> String {
    Part::ALL.map(|part| format!("{} {}", part.name(), in_use(part).version)).join(", ")
}

/// Look for newer versions on the internet. Slow; without a connection there
/// are none.
pub fn find_updates() -> Vec<Update> {
    let skipped = folder().map(|f| read_skipped(&f)).unwrap_or(Value::Null);
    let look = |part: Part| {
        let answer = media::download(latest_address(part)?).ok()?;
        let update = read_latest(part, &in_use(part).version, &serde_json::from_slice(&answer).ok()?)?;
        let skip = skipped[part.id()].as_str().and_then(parse);
        (skip < parse(&update.to)).then_some(update)
    };
    std::thread::scope(|scope| {
        let jobs = Part::ALL.map(|part| scope.spawn(move || look(part)));
        jobs.into_iter().filter_map(|job| job.join().ok().flatten()).collect()
    })
}

fn read_skipped(folder: &Path) -> Value {
    let text = fs::read_to_string(folder.join("skipped.json")).unwrap_or_default();
    serde_json::from_str(&text).unwrap_or(Value::Null)
}

/// Do not offer these versions again, only later ones.
pub fn skip(updates: &[Update]) {
    let Some(folder) = folder() else { return };
    if let Err(error) = write_skipped(&folder, updates) {
        eprintln!("mdexplore: could not save the skipped versions: {error}");
    }
}

fn write_skipped(folder: &Path, updates: &[Update]) -> io::Result<()> {
    let mut skipped = match read_skipped(folder) {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    skipped.extend(updates.iter().map(|u| (u.part.id().to_owned(), Value::from(u.to.as_str()))));
    fs::create_dir_all(folder)?;
    store::atomic_write_text(&folder.join("skipped.json"), &Value::Object(skipped).to_string())
}

/// Download a newer version, try it out and use it from now on. Slow.
///
/// # Errors
/// It could not be downloaded, or does not work here; the old one stays.
pub fn install(update: &Update) -> Result<(), String> {
    let folder = folder().ok_or("There is no cache folder")?;
    let archive = media::download(&update.url)?;
    let package = unpack(update, &archive, &folder)?;
    use_now(package);
    Ok(())
}

fn unpack(update: &Update, archive: &[u8], folder: &Path) -> Result<Package, String> {
    let text = |e: io::Error| e.to_string();
    if !update.checksum.fits(archive) {
        return Err("The download is damaged".into());
    }
    let part = update.part;
    let home = folder.join(part.id());
    fs::create_dir_all(&home).map_err(text)?;
    let fresh = tempfile::Builder::new().prefix(".new-").tempdir_in(&home).map_err(text)?;
    let mut entries = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    for entry in entries.entries().map_err(text)? {
        let mut entry = entry.map_err(text)?;
        // Only known files, by their name alone, wherever they are in the archive.
        let path = entry.path().map_err(text)?.into_owned();
        let depth = path.components().count();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_owned();
        let place = if part == Part::Mermaid && name == "mermaid.min.js" { 3 } else { 2 };
        if !entry.header().entry_type().is_file() || depth > place || !part.files().contains(&name.as_str()) {
            continue;
        }
        let mut file = fs::File::create(fresh.path().join(&name)).map_err(text)?;
        io::copy(&mut entry, &mut file).map_err(text)?;
    }
    if !fresh.path().join(part.files()[0]).is_file() {
        return Err(format!("The download has no {}", part.files()[0]));
    }
    #[cfg(unix)]
    if part == Part::Mmdr {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(fresh.path().join("mmdr"), fs::Permissions::from_mode(0o755)).map_err(text)?;
    }
    let trial = Package { part, version: update.to.clone(), folder: Some(fresh.path().to_path_buf()) };
    try_out(&trial).map_err(|e| format!("Version {} does not work with this application: {e}", update.to))?;
    // Another instance may have done the same meanwhile.
    let place = home.join(&update.to);
    if place.exists() {
        fs::remove_dir_all(&place).map_err(text)?;
    }
    fs::rename(fresh.keep(), &place).map_err(text)?;
    // The one before the last may still be used by another instance.
    remove_old(part, &home, &update.from);
    Ok(Package { folder: Some(place), ..trial })
}

/// Remove versions older than `keep`.
fn remove_old(part: Part, home: &Path, keep: &str) {
    let Some(keep) = parse(keep) else { return };
    for entry in fs::read_dir(home).into_iter().flatten().flatten() {
        let old = entry.file_name().to_str().and_then(parse).is_some_and(|v| v < keep);
        if old && entry.path().join(part.files()[0]).is_file() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn try_out(package: &Package) -> Result<(), String> {
    match package.part {
        Part::Mermaid => script::try_out(script::Program::Mermaid, package),
        Part::PlantUml => script::try_out(script::Program::PlantUml, package),
        Part::Mmdr => {
            let code = "flowchart LR\n  A[Reader] -->|opens| B{Explorer}";
            let svg = media::mmdr(package, code, crate::style::Theme::Light)?;
            media::parse_svg(&svg, None)?;
            let whole = svg.contains("Reader") && svg.contains("Explorer");
            whole.then_some(()).ok_or_else(|| "A test diagram was not drawn completely".into())
        }
    }
}

#[cfg(test)]
#[path = "renderers_tests.rs"]
mod tests;
