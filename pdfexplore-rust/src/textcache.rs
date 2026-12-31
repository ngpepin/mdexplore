//! The extracted text of PDF files, kept in memory and on disk so that a
//! search does not have to read them again. Several running programs share the
//! folder: short locks protect it, and only one program at a time prepares or
//! removes entries while nobody is working.
use crate::{doc::guarded, searchtext::SearchText, textlayer};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use hayro_syntax::Pdf;
use mdexplore_rust::{
    jobs::Reply,
    settings,
    store::{FileLock, LockOptions, advisory_file_lock, atomic_write_text},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{self, ErrorKind, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const LOCK: &str = ".pdfexplore-text-cache.lock";
const LEASE: &str = ".pdfexplore-background.lock";
const ACTIVITY: &str = ".pdfexplore-activity";
const TRIM: &str = ".pdfexplore-trim-dirty";

/// When a file was last changed, in nanoseconds, and its size.
type Version = (u64, u64);

fn version(path: &Path) -> io::Result<Version> {
    let data = fs::metadata(path)?;
    if !data.is_file() {
        return Err(ErrorKind::NotFound.into());
    }
    let changed = data.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default();
    Ok((changed.as_nanos() as u64, data.len()))
}

fn gone(path: &Path) -> bool {
    version(path).is_err_and(|error| error.kind() == ErrorKind::NotFound)
}

fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The text of a whole file; empty if it cannot be opened, `None` if cancelled.
pub fn extract(path: &Path, cancelled: &dyn Fn() -> bool) -> Option<String> {
    let Ok(data) = fs::read(path) else { return Some(String::new()) };
    let Some(Ok(pdf)) = guarded(|| Pdf::new(data)) else { return Some(String::new()) };
    let reader = textlayer::Reader::default();
    let mut all = String::new();
    for page in pdf.pages().iter() {
        if cancelled() {
            return None;
        }
        let text = guarded(|| SearchText::new(&reader.page(page)).text).unwrap_or_default();
        if !text.is_empty() {
            if !all.is_empty() {
                all.push_str("\n\n");
            }
            all.push_str(&text);
        }
    }
    Some(all)
}

struct Kept {
    version: Version,
    text: Arc<str>,
    used: u64,
}

#[derive(Default)]
struct Memory {
    files: HashMap<PathBuf, Kept>,
    size: usize,
    clock: u64,
}

pub struct Limits {
    pub memory_files: usize,
    pub memory_bytes: usize,
    pub disk_files: usize,
    pub disk_bytes: u64,
}

impl Limits {
    pub fn load() -> Self {
        let number = |key: &str, default: f64| settings::number(&format!("app.{key}"), default).max(1.0);
        Self {
            memory_files: number("pdf_text_cache_max_entries", 2000.0) as usize,
            memory_bytes: number("pdf_text_cache_max_chars", 201_326_592.0) as usize,
            disk_files: number("pdf_text_disk_cache_max_files", 15_000.0) as usize,
            disk_bytes: number("pdf_text_disk_cache_max_bytes", 1_610_612_736.0) as u64,
        }
    }
}

pub struct TextCache {
    folder: Option<PathBuf>,
    limits: Limits,
    memory: Mutex<Memory>,
    /// Files known to have an entry on disk or in memory, and how often this changed.
    known: Mutex<HashSet<PathBuf>>,
    changes: AtomicU64,
}

/// Where the text is kept: apart from that of the Python program, which
/// extracts it differently.
pub fn default_folder() -> Option<PathBuf> {
    Some(mdexplore_rust::store::cache_folder()?.join("pdfexplore-rust-text-cache"))
}

impl TextCache {
    pub fn new(folder: Option<PathBuf>, limits: Limits) -> Self {
        let folder = folder.filter(|f| fs::create_dir_all(f).is_ok());
        Self { folder, limits, memory: Mutex::default(), known: Mutex::default(), changes: AtomicU64::new(0) }
    }

    /// The text of a file, from the cache if the file has not changed since.
    /// `None` if cancelled.
    pub fn text(&self, path: &Path, cancelled: &dyn Fn() -> bool) -> Option<Arc<str>> {
        loop {
            let Ok(before) = version(path) else { return Some("".into()) };
            if let Some(text) = self.find(path, before) {
                return Some(text);
            }
            // Only one program extracts a file; the others wait for its result.
            let _turn = self.folder.as_ref().and_then(|folder| {
                let name = format!(".pdfexplore-producer-{}.lock", &hex(path.as_os_str().as_encoded_bytes())[..2]);
                advisory_file_lock(&folder.join(name), &LockOptions { should_abort: Some(cancelled), ..LockOptions::default() })
            });
            if cancelled() {
                return None;
            }
            if let Some(text) = self.find(path, before) {
                return Some(text);
            }
            let text: Arc<str> = extract(path, cancelled)?.into();
            if version(path).ok() == Some(before) {
                self.keep(path, before, &text);
                let _ = self.store(path, before, &text);
                return Some(text);
            }
            if cancelled() {
                return None;
            }
        }
    }

    fn find(&self, path: &Path, version: Version) -> Option<Arc<str>> {
        {
            let mut memory = lock(&self.memory);
            memory.clock += 1;
            let clock = memory.clock;
            if let Some(kept) = memory.files.get_mut(path).filter(|k| k.version == version) {
                kept.used = clock;
                return Some(kept.text.clone());
            }
        }
        let text: Arc<str> = self.load(path, version)?.into();
        self.keep(path, version, &text);
        Some(text)
    }

    fn keep(&self, path: &Path, version: Version, text: &Arc<str>) {
        let mut memory = lock(&self.memory);
        memory.clock += 1;
        let kept = Kept { version, text: text.clone(), used: memory.clock };
        memory.size += text.len();
        if let Some(old) = memory.files.insert(path.to_path_buf(), kept) {
            memory.size -= old.text.len();
        }
        while memory.files.len() > 1
            && (memory.files.len() > self.limits.memory_files || memory.size > self.limits.memory_bytes)
        {
            let Some(oldest) = memory.files.iter().min_by_key(|(_, k)| k.used).map(|(p, _)| p.clone()) else { break };
            if let Some(old) = memory.files.remove(&oldest) {
                memory.size -= old.text.len();
            }
        }
        drop(memory);
        self.mark(path);
    }

    fn mark(&self, path: &Path) {
        if lock(&self.known).insert(path.to_path_buf()) {
            self.changes.fetch_add(1, Relaxed);
        }
    }

    /// Changes whenever [`Self::known`] does.
    pub fn changes(&self) -> u64 {
        self.changes.load(Relaxed)
    }

    /// Files whose text is known to be cached.
    pub fn known(&self) -> HashSet<PathBuf> {
        lock(&self.known).clone()
    }

    /// Look which files have an entry, without reading it.
    pub fn probe(&self, files: &[PathBuf]) {
        let (mut found, mut missing) = (Vec::new(), Vec::new());
        for path in files {
            let cached = version(path).is_ok_and(|v| self.entry(path, v).is_some_and(|e| e.is_file()));
            if cached { &mut found } else { &mut missing }.push(path);
        }
        // Text that could not be stored is still in memory.
        let memory = lock(&self.memory);
        missing.retain(|p| !memory.files.get(*p).is_some_and(|k| version(p).ok() == Some(k.version)));
        drop(memory);
        let mut known = lock(&self.known);
        let before = known.len();
        known.extend(found.into_iter().cloned());
        let removed = missing.iter().filter(|p| known.remove(**p)).count();
        if known.len() + removed != before || removed > 0 {
            self.changes.fetch_add(1, Relaxed);
        }
    }

    // ---- files -----------------------------------------------------------------

    fn entry(&self, path: &Path, (changed, size): Version) -> Option<PathBuf> {
        let mut key = path.as_os_str().as_encoded_bytes().to_vec();
        key.extend(format!("|{changed}|{size}").bytes());
        Some(self.folder.as_ref()?.join(format!("{}.txt.gz", hex(&key))))
    }

    fn lock(&self, exclusive: bool) -> Option<FileLock> {
        advisory_file_lock(&self.folder.as_ref()?.join(LOCK), &LockOptions { exclusive, ..LockOptions::default() })
    }

    fn load(&self, path: &Path, version: Version) -> Option<String> {
        let entry = self.entry(path, version)?;
        let (file, before) = {
            let _lock = self.lock(false)?;
            let file = File::open(&entry).ok()?;
            let before = file.metadata().ok()?;
            (file, before)
        };
        let mut text = String::new();
        if GzDecoder::new(io::BufReader::new(&file)).read_to_string(&mut text).is_err() {
            // Remove the broken entry, but not one that has just replaced it.
            let _lock = self.lock(true);
            let same = |now: fs::Metadata| now.modified().ok() == before.modified().ok() && now.len() == before.len();
            if fs::metadata(&entry).is_ok_and(same) {
                remove(&entry);
            }
            return None;
        }
        // The time of the last use decides what is removed first.
        let used = before.modified().ok().and_then(|t| t.elapsed().ok());
        if used.is_none_or(|t| t > Duration::from_secs(60)) {
            let _ = file.set_modified(SystemTime::now());
        }
        Some(text)
    }

    fn store(&self, path: &Path, version: Version, text: &str) -> io::Result<()> {
        let (Some(folder), Some(entry)) = (&self.folder, self.entry(path, version)) else { return Ok(()) };
        let mut temporary = tempfile::Builder::new().prefix(".pdfexplore-tmp-").tempfile_in(folder)?;
        let mut packed = GzEncoder::new(io::BufWriter::new(temporary.as_file_mut()), Compression::fast());
        packed.write_all(text.as_bytes())?;
        packed.finish()?.flush()?;
        let about = json!({ "version": 1, "source_path": path.to_string_lossy() }).to_string();
        let _lock = self.lock(true).ok_or_else(|| io::Error::other("the text cache is locked"))?;
        temporary.persist(&entry).map_err(|e| e.error)?;
        atomic_write_text(&about_path(&entry), &about)?;
        fs::write(folder.join(TRIM), format!("{}\n", std::process::id()))
    }

    // ---- maintenance ----------------------------------------------------------

    /// Forget files that no longer exist, a few at a time.
    fn collect(&self, cursor: &mut usize, busy: &dyn Fn() -> bool) {
        const BATCH: usize = 128;
        let kept: Vec<PathBuf> = lock(&self.memory).files.keys().cloned().collect();
        for path in kept.iter().filter(|p| gone(p)) {
            let mut memory = lock(&self.memory);
            if let Some(old) = memory.files.remove(path) {
                memory.size -= old.text.len();
            }
        }
        let Some(folder) = &self.folder else { return };
        let mut entries: Vec<PathBuf> = names(folder).filter(|p| p.to_string_lossy().ends_with(".meta.json")).collect();
        entries.sort();
        let from = if *cursor >= entries.len() { 0 } else { *cursor };
        *cursor = from + BATCH;
        for about in entries.into_iter().skip(from).take(BATCH) {
            if busy() {
                return;
            }
            let entry = PathBuf::from(about.to_string_lossy().trim_end_matches(".meta.json"));
            let source = fs::read_to_string(&about).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok());
            let source = source.and_then(|s| Some(PathBuf::from(s.get("source_path")?.as_str()?)));
            if !entry.is_file() || source.is_none_or(|s| !s.is_absolute() || gone(&s)) {
                let _lock = self.lock(true);
                remove(&entry);
            }
        }
        let known: Vec<PathBuf> = lock(&self.known).iter().cloned().collect();
        for path in known.iter().filter(|p| gone(p)) {
            lock(&self.known).remove(path);
            self.changes.fetch_add(1, Relaxed);
        }
    }

    /// Remove the entries used longest ago if there are too many.
    fn trim(&self, busy: &dyn Fn() -> bool) {
        let Some(folder) = &self.folder else { return };
        let mark = folder.join(TRIM);
        let Ok(asked) = fs::metadata(&mark).and_then(|m| m.modified()) else { return };
        let mut entries = Vec::new();
        let old = Duration::from_secs(3600);
        for path in names(folder) {
            if busy() {
                return;
            }
            let Ok(data) = fs::metadata(&path) else { continue };
            let Ok(used) = data.modified() else { continue };
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            if name.ends_with(".txt.gz") {
                entries.push((used, data.len(), path));
            } else if name.starts_with(".pdfexplore-tmp-") && used.elapsed().is_ok_and(|t| t > old) {
                // Left behind by a program that was stopped.
                let _ = fs::remove_file(path);
            }
        }
        entries.sort();
        let (mut count, mut size) = (entries.len(), entries.iter().map(|e| e.1).sum::<u64>());
        for (used, own, path) in entries {
            if count <= self.limits.disk_files && size <= self.limits.disk_bytes {
                break;
            }
            if busy() {
                return;
            }
            let _lock = self.lock(true);
            if fs::metadata(&path).and_then(|m| m.modified()).is_ok_and(|now| now == used) {
                remove(&path);
            }
            count -= 1;
            size -= own;
        }
        // Text stored meanwhile asks for another round.
        if fs::metadata(&mark).and_then(|m| m.modified()).is_ok_and(|now| now == asked) {
            let _ = fs::remove_file(mark);
        }
    }

    fn has(&self, path: &Path) -> bool {
        let Ok(version) = version(path) else { return true };
        lock(&self.memory).files.get(path).is_some_and(|k| k.version == version)
            || self.entry(path, version).is_some_and(|e| e.is_file())
    }
}

fn names(folder: &Path) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path())
}

fn about_path(entry: &Path) -> PathBuf {
    let mut name = entry.as_os_str().to_owned();
    name.push(".meta.json");
    name.into()
}

fn remove(entry: &Path) {
    let _ = fs::remove_file(entry);
    let _ = fs::remove_file(about_path(entry));
}

fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// Prepares text and tidies the cache while nobody uses the program, or
/// another copy of it.
pub struct Idle {
    shared: Arc<Shared>,
}

struct Shared {
    started: Instant,
    /// Milliseconds after `started` of the last input.
    input: AtomicU64,
    searching: AtomicBool,
    closed: AtomicBool,
    wanted: Mutex<(u64, Vec<PathBuf>)>,
}

pub struct IdleTimes {
    /// How long everything must be quiet.
    pub quiet: Duration,
    pub between_files: Duration,
    pub between_rounds: Duration,
    pub prefetch: bool,
}

impl IdleTimes {
    pub fn load() -> Self {
        let time = |key: &str, default: f64| {
            Duration::from_secs_f64(settings::number(&format!("app.{key}"), default).clamp(0.0, 86_400.0))
        };
        Self {
            quiet: time("prefetch_idle_seconds", 10.0),
            between_files: time("prefetch_batch_cooldown_seconds", 1.0),
            between_rounds: time("pdf_text_cache_gc_interval_seconds", 30.0),
            prefetch: settings::flag("app.prefetch_enabled", true),
        }
    }
}

impl Idle {
    /// `ready` is told about every file that was prepared.
    pub fn start(cache: Arc<TextCache>, times: IdleTimes, ready: Reply<PathBuf>) -> Self {
        let shared = Arc::new(Shared {
            started: Instant::now(),
            input: AtomicU64::new(0),
            searching: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            wanted: Mutex::default(),
        });
        let own = shared.clone();
        let work = move || own.work(&cache, &times, &ready);
        if let Err(error) = std::thread::Builder::new().name("idle".into()).stack_size(16 << 20).spawn(work) {
            eprintln!("pdfexplore: no text is prepared in advance: {error}");
        }
        Self { shared }
    }

    /// The user did something.
    pub fn touch(&self) {
        self.shared.input.store(self.shared.started.elapsed().as_millis() as u64, Relaxed);
    }

    pub fn searching(&self, on: bool) {
        self.shared.searching.store(on, Relaxed);
    }

    /// The files to prepare, most wanted first.
    pub fn want(&self, files: Vec<PathBuf>) {
        let mut wanted = lock(&self.shared.wanted);
        if wanted.1 != files {
            *wanted = (wanted.0 + 1, files);
        }
    }
}

impl Drop for Idle {
    fn drop(&mut self) {
        self.shared.closed.store(true, Relaxed);
    }
}

impl Shared {
    fn quiet(&self) -> Duration {
        self.started.elapsed().saturating_sub(Duration::from_millis(self.input.load(Relaxed)))
    }

    fn work(&self, cache: &TextCache, times: &IdleTimes, ready: &Reply<PathBuf>) {
        let activity = cache.folder.as_ref().map(|f| f.join(ACTIVITY));
        let mut told = None;
        let mut lease = None;
        let (mut last_round, mut last_file) = (Instant::now(), Instant::now());
        let (mut ticket, mut next, mut cursor) = (0, 0, 0);
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if self.closed.load(Relaxed) {
                return;
            }
            // Tell the other programs that somebody is working here.
            let input = self.input.load(Relaxed);
            if told != Some(input) {
                told = Some(input);
                if let Some(path) = &activity {
                    let _ = fs::write(path, b"");
                }
            }
            let mine = input;
            let others = || {
                let changed = activity.as_ref().and_then(|p| fs::metadata(p).ok()?.modified().ok()?.elapsed().ok());
                changed.unwrap_or(Duration::MAX)
            };
            let busy = || {
                self.closed.load(Relaxed)
                    || self.searching.load(Relaxed)
                    || self.input.load(Relaxed) != mine
                    || self.quiet() < times.quiet
                    || others() < times.quiet
            };
            if busy() {
                lease = None;
                continue;
            }
            let file_due = times.prefetch && last_file.elapsed() >= times.between_files;
            let round_due = last_round.elapsed() >= times.between_rounds;
            if !file_due && !round_due {
                continue;
            }
            if let (Some(folder), None) = (&cache.folder, &lease) {
                let options = LockOptions { blocking: false, ..LockOptions::default() };
                lease = advisory_file_lock(&folder.join(LEASE), &options);
                if lease.is_none() {
                    continue;
                }
            }
            if round_due {
                last_round = Instant::now();
                cache.collect(&mut cursor, &busy);
                cache.trim(&busy);
                // Files may have changed since they were prepared.
                next = 0;
            }
            if file_due {
                let wanted = {
                    let wanted = lock(&self.wanted);
                    if wanted.0 != ticket {
                        (ticket, next) = (wanted.0, 0);
                    }
                    wanted.1.get(next..).unwrap_or_default().to_vec()
                };
                for path in wanted {
                    if busy() {
                        break;
                    }
                    if !cache.has(&path) {
                        if cache.text(&path, &busy).is_some() {
                            next += 1;
                            ready.send(path);
                        }
                        break;
                    }
                    cache.mark(&path);
                    next += 1;
                }
                last_file = Instant::now();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Builder;
    use mdexplore_rust::jobs::Inbox;

    const NEVER: &dyn Fn() -> bool = &|| false;

    fn limits(files: usize) -> Limits {
        Limits { memory_files: files, memory_bytes: 1 << 20, disk_files: files, disk_bytes: 1 << 20 }
    }

    fn sample(path: &Path, text: &str) {
        let mut pdf = Builder::default();
        pdf.lines(&[text, "second line"]);
        pdf.lines(&["next page"]);
        fs::write(path, pdf.finish()).unwrap();
    }

    fn entries(folder: &Path) -> usize {
        names(folder).filter(|p| p.to_string_lossy().ends_with(".txt.gz")).count()
    }

    #[test]
    fn text_is_kept_until_the_file_changes() {
        let folder = tempfile::tempdir().unwrap();
        let (file, store) = (folder.path().join("a.pdf"), folder.path().join("cache"));
        sample(&file, "Hello there");
        let cache = TextCache::new(Some(store.clone()), limits(9));
        assert_eq!(&*cache.text(&file, NEVER).unwrap(), "Hello there second line\n\nnext page");
        assert_eq!((entries(&store), cache.known().len()), (1, 1));

        // Another program finds it on disk, even if the file is unreadable now.
        let again = TextCache::new(Some(store.clone()), limits(9));
        again.probe(std::slice::from_ref(&file));
        assert!(again.known().contains(&file));
        assert_eq!(again.load(&file, version(&file).unwrap()).unwrap().len(), 34);

        // A broken entry is replaced.
        let entry = again.entry(&file, version(&file).unwrap()).unwrap();
        fs::write(&entry, b"nonsense").unwrap();
        assert!(again.text(&file, NEVER).unwrap().starts_with("Hello"));
        assert!(again.load(&file, version(&file).unwrap()).is_some());

        sample(&file, "Changed text");
        assert!(cache.text(&file, NEVER).unwrap().starts_with("Changed"));
        cache.probe(std::slice::from_ref(&file));
        assert!(cache.known().contains(&file));
        assert!(cache.text(&file, &|| true).is_some(), "text at hand needs no work");
    }

    #[test]
    fn damaged_files_have_no_text_and_cancelled_work_leaves_none() {
        let folder = tempfile::tempdir().unwrap();
        let (file, store) = (folder.path().join("a.pdf"), folder.path().join("cache"));
        fs::write(&file, b"no PDF").unwrap();
        let cache = TextCache::new(Some(store.clone()), limits(9));
        assert_eq!(&*cache.text(&file, NEVER).unwrap(), "");
        assert_eq!(&*cache.text(&folder.path().join("none.pdf"), NEVER).unwrap(), "");
        sample(&file, "Hello");
        assert!(cache.text(&file, &|| true).is_none());
        assert_eq!(entries(&store), 1);
        // Without a folder the text is only kept in memory.
        let cache = TextCache::new(None, limits(9));
        assert!(cache.text(&file, NEVER).unwrap().starts_with("Hello"));
        assert!(cache.known().contains(&file));
    }

    #[test]
    fn old_and_orphaned_entries_are_removed() {
        let folder = tempfile::tempdir().unwrap();
        let store = folder.path().join("cache");
        let cache = TextCache::new(Some(store.clone()), limits(2));
        let files: Vec<PathBuf> = (0..4).map(|n| folder.path().join(format!("{n}.pdf"))).collect();
        for (n, file) in files.iter().enumerate() {
            sample(file, &format!("File {n}"));
            cache.text(file, NEVER).unwrap();
            let entry = File::open(cache.entry(file, version(file).unwrap()).unwrap()).unwrap();
            entry.set_modified(SystemTime::now() - Duration::from_secs(100 - n as u64)).unwrap();
        }
        assert_eq!((entries(&store), lock(&cache.memory).files.len()), (4, 2));
        cache.trim(NEVER);
        assert_eq!(entries(&store), 2);
        assert!(!cache.has(&files[0]) && cache.has(&files[3]));
        assert!(!store.join(TRIM).exists());
        fs::remove_file(&files[3]).unwrap();
        cache.collect(&mut 0, NEVER);
        assert_eq!((entries(&store), lock(&cache.memory).files.len()), (1, 1));
        assert!(!cache.known().contains(&files[3]));
    }

    #[test]
    fn files_are_prepared_when_nobody_works() {
        let folder = tempfile::tempdir().unwrap();
        let files: Vec<PathBuf> = (0..3).map(|n| folder.path().join(format!("{n}.pdf"))).collect();
        files.iter().for_each(|file| sample(file, "Text"));
        let cache = Arc::new(TextCache::new(Some(folder.path().join("cache")), limits(9)));
        let times = IdleTimes {
            quiet: Duration::from_millis(600),
            between_files: Duration::ZERO,
            between_rounds: Duration::from_secs(60),
            prefetch: true,
        };
        let inbox = Inbox::new(&eframe::egui::Context::default());
        let idle = Idle::start(cache.clone(), times, inbox.reply());
        idle.touch();
        idle.want(files.clone());
        std::thread::sleep(Duration::from_millis(400));
        assert!(cache.known().is_empty(), "the user is still busy");
        let start = Instant::now();
        let mut ready = Vec::new();
        while ready.len() < 3 && start.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(50));
            ready.extend(inbox.take());
        }
        assert_eq!(ready, files);
    }
}
