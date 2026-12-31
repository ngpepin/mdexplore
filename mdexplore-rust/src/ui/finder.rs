//! Searching many files on worker threads.
use crate::{
    jobs::{Inbox, Pool},
    search::Query,
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Reads the text of a document; `None` if it cannot be read. The function it
/// gets tells whether the text is not wanted any more.
pub type Reader = Arc<dyn Fn(&std::path::Path, &dyn Fn() -> bool) -> Option<Arc<str>> + Send + Sync>;

/// A document that matched.
#[derive(Debug, Clone)]
pub struct Found {
    pub path: PathBuf,
    pub key: PathBuf,
    pub hits: usize,
    pub by_name: bool,
}

struct Batch {
    ticket: u64,
    done: usize,
    found: Vec<Found>,
}

pub struct Finder {
    pool: Pool,
    inbox: Inbox<Batch>,
    ticket: Arc<AtomicU64>,
    pub threads: usize,
    chunk: usize,
    total: usize,
    done: usize,
    running: bool,
}

pub enum Progress {
    None,
    /// Some more files were searched.
    Some(Vec<Found>),
    /// The last files were searched.
    Last(Vec<Found>),
}

impl Finder {
    pub fn new(ctx: &eframe::egui::Context, threads: usize, chunk: usize) -> Self {
        Self {
            pool: Pool::new("search", threads),
            inbox: Inbox::new(ctx),
            ticket: Arc::default(),
            threads,
            chunk: chunk.max(1),
            total: 0,
            done: 0,
            running: false,
        }
    }

    pub fn cancel(&mut self) {
        self.ticket.fetch_add(1, Ordering::Relaxed);
        self.pool.clear();
        self.running = false;
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn progress(&self) -> (usize, usize) {
        (self.done, self.total)
    }

    /// Search `files`, given as shown and resolved paths.
    pub fn start(&mut self, query: Query, files: Vec<(PathBuf, PathBuf)>, reader: Reader) {
        self.cancel();
        let ticket = self.ticket.load(Ordering::Relaxed);
        (self.total, self.done, self.running) = (files.len(), 0, !files.is_empty());
        let query = Arc::new(query);
        for files in files.chunks(self.chunk) {
            let (files, query, reader) = (files.to_vec(), query.clone(), reader.clone());
            let (current, reply) = (self.ticket.clone(), self.inbox.reply());
            self.pool.run(move || {
                let mut found = Vec::new();
                let done = files.len();
                let cancelled = || current.load(Ordering::Relaxed) != ticket;
                for (path, key) in files {
                    let stem = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    let text = reader(&key, &cancelled).unwrap_or_default();
                    if cancelled() {
                        return;
                    }
                    if let Some(hits) = query.evaluate(&stem, &text) {
                        let by_name = query.filename_matches(&stem);
                        found.push(Found { path, key, hits, by_name });
                    }
                }
                reply.send(Batch { ticket, done, found });
            });
        }
    }

    pub fn poll(&mut self) -> Progress {
        let ticket = self.ticket.load(Ordering::Relaxed);
        let mut found = Vec::new();
        let mut any = false;
        for batch in self.inbox.take() {
            if batch.ticket == ticket && self.running {
                any = true;
                self.done += batch.done;
                found.extend(batch.found);
            }
        }
        if !any {
            return Progress::None;
        }
        if self.done >= self.total {
            self.running = false;
            return Progress::Last(found);
        }
        Progress::Some(found)
    }
}
