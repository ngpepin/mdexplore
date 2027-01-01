//! Reads the text of an open document on its own thread: pages on screen
//! first, then what is needed for copying, marks and search hits.
use crate::{
    doc::{Doc, guarded},
    pagetext::{copied, quads},
    searchtext::SearchText,
    textlayer::{PageText, Reader},
};
use mdexplore_rust::{jobs::Reply, search::Query};
use std::{
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
};

/// Hits per page that get a marker beside the document.
const MARKERS: usize = 48;

/// Page and unit, both from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Place {
    pub page: usize,
    pub unit: usize,
}

/// Left, bottom, right and top in a page's own units.
pub type Bounds = [f32; 4];

/// The smallest upright rectangle around a range of text.
pub fn bounds(text: &PageText, range: &Range<usize>) -> Option<Bounds> {
    let corners = quads(text, range).into_iter().flat_map(|q| q.corners);
    corners.fold(None, |all: Option<Bounds>, [x, y]| {
        let [a, b, c, d] = all.unwrap_or([x, y, x, y]);
        Some([a.min(x), b.min(y), c.max(x), d.max(y)])
    })
}

/// A mark whose place is wanted: its id, page and range.
pub type Mark = (String, usize, Range<usize>);

pub enum Found {
    Page(usize, Arc<PageText>),
    /// Search hits of a page, and where the first ones are.
    Hits { ticket: u64, page: usize, ranges: Vec<Range<usize>>, places: Vec<Bounds> },
    /// Where marks are; those outside of the text are missing.
    Marks { ticket: u64, places: Vec<(String, Bounds)> },
    Copied(String),
}

#[derive(Default)]
struct Queue {
    pages: Vec<usize>,
    copies: VecDeque<(Place, Place)>,
    marks: Option<(u64, Vec<Mark>)>,
    /// Ticket, query and the next page to search.
    search: Option<(u64, Arc<Query>, usize)>,
    closed: bool,
}

enum Job {
    Page(usize),
    Copy(Place, Place),
    Marks(u64, Vec<Mark>),
    Search(u64, Arc<Query>, usize),
}

impl Queue {
    fn next(&mut self, count: usize) -> Option<Job> {
        if let Some(page) = self.pages.pop() {
            return Some(Job::Page(page));
        }
        if let Some((from, to)) = self.copies.pop_front() {
            return Some(Job::Copy(from, to));
        }
        if let Some((ticket, marks)) = self.marks.take() {
            return Some(Job::Marks(ticket, marks));
        }
        let (ticket, query, page) = self.search.as_mut()?;
        let job = Job::Search(*ticket, query.clone(), *page);
        *page += 1;
        if *page >= count {
            self.search = None;
        }
        Some(job)
    }
}

struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// The thread. It ends when this is dropped.
pub struct TextWorker {
    shared: Arc<Shared>,
}

fn lock(shared: &Shared) -> MutexGuard<'_, Queue> {
    shared.queue.lock().unwrap_or_else(PoisonError::into_inner)
}

impl TextWorker {
    pub fn new(doc: &Arc<Doc>, reply: Reply<Found>) -> Self {
        let shared = Arc::new(Shared { queue: Mutex::default(), ready: Condvar::new() });
        let (doc, own) = (doc.clone(), shared.clone());
        let builder = std::thread::Builder::new().name("text".into()).stack_size(16 << 20);
        if let Err(error) = builder.spawn(move || work(&doc, &own, &reply)) {
            eprintln!("pdfexplore: could not start a thread for text: {error}");
        }
        Self { shared }
    }

    fn ask(&self, change: impl FnOnce(&mut Queue)) {
        change(&mut lock(&self.shared));
        self.shared.ready.notify_all();
    }

    /// Replace the list of pages wanted, most urgent first.
    pub fn pages(&self, mut pages: Vec<usize>) {
        pages.reverse();
        self.ask(|queue| queue.pages = pages);
    }

    pub fn copy(&self, from: Place, to: Place) {
        self.ask(|queue| queue.copies.push_back((from, to)));
    }

    pub fn marks(&self, ticket: u64, marks: Vec<Mark>) {
        self.ask(|queue| queue.marks = Some((ticket, marks)));
    }

    /// Search all pages from the first to the last, or stop searching.
    pub fn search(&self, ticket: u64, query: Option<Arc<Query>>) {
        self.ask(|queue| queue.search = query.map(|query| (ticket, query, 0)));
    }
}

impl Drop for TextWorker {
    fn drop(&mut self) {
        self.ask(|queue| *queue = Queue { closed: true, ..Queue::default() });
    }
}

fn work(doc: &Doc, shared: &Shared, reply: &Reply<Found>) {
    let reader = Reader::default();
    let read = |page: usize| guarded(|| reader.page(doc.page(page))).unwrap_or_default();
    loop {
        let job = {
            let mut queue = lock(shared);
            loop {
                if queue.closed {
                    return;
                }
                if let Some(job) = queue.next(doc.len()) {
                    break job;
                }
                queue = shared.ready.wait(queue).unwrap_or_else(PoisonError::into_inner);
            }
        };
        match job {
            Job::Page(page) => reply.send(Found::Page(page, Arc::new(read(page)))),
            Job::Copy(from, to) => {
                let mut parts = Vec::new();
                for page in from.page..=to.page.min(doc.len() - 1) {
                    let text = read(page);
                    let start = if page == from.page { from.unit } else { 0 };
                    let end = if page == to.page { to.unit } else { text.units.len() };
                    parts.push(copied(&text, &(start.min(end)..end)));
                }
                reply.send(Found::Copied(parts.join("\n")));
            }
            Job::Marks(ticket, mut marks) => {
                marks.sort_by_key(|m| m.1);
                let mut places = Vec::new();
                let mut last = (usize::MAX, PageText::default());
                for (id, page, range) in marks {
                    if page >= doc.len() {
                        continue;
                    }
                    if last.0 != page {
                        last = (page, read(page));
                    }
                    places.extend(bounds(&last.1, &range).map(|b| (id, b)));
                }
                reply.send(Found::Marks { ticket, places });
            }
            Job::Search(ticket, query, page) => {
                let text = read(page);
                let find = || {
                    let plain = SearchText::new(&text);
                    let hits = query.highlight_ranges(&plain.text);
                    hits.iter().map(|hit| plain.units(hit)).filter(|r| !r.is_empty()).collect::<Vec<_>>()
                };
                let ranges = guarded(find).unwrap_or_default();
                if !ranges.is_empty() {
                    // Too many markers would hide each other: spread them evenly.
                    let step = ranges.len().div_ceil(MARKERS);
                    let places = ranges.iter().step_by(step).filter_map(|r| bounds(&text, r)).collect();
                    reply.send(Found::Hits { ticket, page, ranges, places });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Builder;
    use mdexplore_rust::jobs::Inbox;

    #[test]
    fn pages_hits_marks_and_copies() {
        let mut pdf = Builder::default();
        for n in 0..5 {
            pdf.lines(&[&format!("Page {n} begins"), "with the word", "apple"]);
        }
        let doc = Arc::new(Doc::read(pdf.finish(), None).unwrap());
        let inbox = Inbox::new(&eframe::egui::Context::default());
        let worker = TextWorker::new(&doc, inbox.reply());
        let wait = |count: usize| {
            let mut found = Vec::new();
            for _ in 0..1000 {
                found.extend(inbox.take());
                if found.len() >= count {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(found.len(), count);
            found
        };
        worker.pages(vec![3]);
        assert!(matches!(&wait(1)[0], Found::Page(3, text) if text.string().starts_with("Page 3")));

        worker.copy(Place { page: 1, unit: 5 }, Place { page: 2, unit: 4 });
        assert!(matches!(&wait(1)[0], Found::Copied(text) if text == "1 begins\nwith the word\napple\nPage"));

        worker.search(7, Some(Arc::new(Query::new("\"word apple\"", 50))));
        let found = wait(5);
        let Found::Hits { ticket: 7, page: 0, ranges, places } = &found[0] else { panic!("no hits") };
        assert_eq!((ranges.len(), places.len()), (1, 1));
        assert_eq!(&reader_text(&doc)[ranges[0].clone()], "wordapple");
        assert!(places[0][3] < 740.0 && places[0][1] > 690.0, "{places:?}");

        worker.marks(2, vec![("a".into(), 4, 0..4), ("b".into(), 9, 0..4), ("c".into(), 0, 900..901)]);
        let Found::Marks { ticket: 2, places } = &wait(1)[0] else { panic!("no marks") };
        assert_eq!(places.len(), 1);
        assert_eq!(places[0].0, "a");
    }

    fn reader_text(doc: &Doc) -> String {
        Reader::default().page(doc.page(0)).string()
    }
}
