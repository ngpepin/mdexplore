//! Background work: closures run on worker threads and their results are
//! collected by the window once per frame.
use eframe::egui::Context;
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        mpsc::{Receiver, Sender, channel},
    },
    thread,
    time::{Duration, SystemTime},
};

type Job = Box<dyn FnOnce() + Send>;

struct Queue {
    jobs: Mutex<(VecDeque<Job>, bool)>,
    ready: Condvar,
}

/// A fixed set of threads that run jobs in order, newest urgent ones first.
pub struct Pool {
    queue: Arc<Queue>,
}

impl Pool {
    pub fn new(name: &str, threads: usize) -> Self {
        let queue = Arc::new(Queue { jobs: Mutex::new((VecDeque::new(), false)), ready: Condvar::new() });
        for index in 0..threads.clamp(1, 64) {
            let queue = queue.clone();
            // Deeply nested documents need more stack than the default.
            let builder = thread::Builder::new().name(format!("{name}-{index}")).stack_size(16 * 1024 * 1024);
            let run = move || {
                loop {
                    let job = {
                        let mut state = queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if state.1 {
                                return;
                            }
                            if let Some(job) = state.0.pop_front() {
                                break job;
                            }
                            state = queue.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            };
            if let Err(error) = builder.spawn(run) {
                eprintln!("mdexplore: could not start a worker thread: {error}");
            }
        }
        Self { queue }
    }

    pub fn run(&self, job: impl FnOnce() + Send + 'static) {
        self.queue.jobs.lock().unwrap_or_else(|e| e.into_inner()).0.push_back(Box::new(job));
        self.queue.ready.notify_one();
    }

    /// Run before anything already waiting.
    pub fn run_first(&self, job: impl FnOnce() + Send + 'static) {
        self.queue.jobs.lock().unwrap_or_else(|e| e.into_inner()).0.push_front(Box::new(job));
        self.queue.ready.notify_one();
    }

    pub fn clear(&self) {
        self.queue.jobs.lock().unwrap_or_else(|e| e.into_inner()).0.clear();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let mut state = self.queue.jobs.lock().unwrap_or_else(|e| e.into_inner());
        state.0.clear();
        state.1 = true;
        self.queue.ready.notify_all();
    }
}

/// Results travelling back to the window; sending one wakes it up.
pub struct Inbox<T> {
    sender: Sender<T>,
    receiver: Receiver<T>,
    wake: Context,
}

pub struct Reply<T> {
    sender: Sender<T>,
    wake: Context,
}

impl<T> Clone for Reply<T> {
    fn clone(&self) -> Self {
        Self { sender: self.sender.clone(), wake: self.wake.clone() }
    }
}

impl<T> Reply<T> {
    pub fn send(&self, value: T) {
        if self.sender.send(value).is_ok() {
            self.wake.request_repaint();
        }
    }
}

impl<T> Inbox<T> {
    pub fn new(wake: &Context) -> Self {
        let (sender, receiver) = channel();
        Self { sender, receiver, wake: wake.clone() }
    }

    pub fn reply(&self) -> Reply<T> {
        Reply { sender: self.sender.clone(), wake: self.wake.clone() }
    }

    pub fn take(&self) -> Vec<T> {
        self.receiver.try_iter().collect()
    }

    /// Wait for the next result; `None` if every sender is gone.
    pub fn wait(self) -> Option<T> {
        drop(self.sender);
        self.receiver.recv().ok()
    }
}

/// Time of the last change and size; `None` if the path does not exist.
pub type Stamp = Option<(SystemTime, u64)>;

pub fn stamp(path: &Path) -> Stamp {
    let data = std::fs::metadata(path).ok()?;
    Some((data.modified().ok()?, data.len()))
}

/// Looks for changed files and folders without waking the window for nothing.
pub struct Watcher {
    watched: Arc<Mutex<Vec<(PathBuf, Stamp)>>>,
    changes: Inbox<PathBuf>,
}

impl Watcher {
    pub fn new(ctx: &Context, every: Duration) -> Self {
        let watched: Arc<Mutex<Vec<(PathBuf, Stamp)>>> = Arc::default();
        let changes = Inbox::new(ctx);
        let (weak, reply) = (Arc::downgrade(&watched), changes.reply());
        let work = move || {
            loop {
                thread::sleep(every);
                let Some(watched) = weak.upgrade() else { return };
                let list = lock(&watched).clone();
                for (path, seen) in list {
                    let now = stamp(&path);
                    if now != seen {
                        for entry in lock(&watched).iter_mut().filter(|e| e.0 == path && e.1 == seen) {
                            entry.1 = now;
                            reply.send(path.clone());
                        }
                    }
                }
            }
        };
        if let Err(error) = thread::Builder::new().name("watch".into()).spawn(work) {
            eprintln!("Changed files will not be noticed: {error}");
        }
        Self { watched, changes }
    }

    /// Replace what is watched, given with its state when it was last read.
    pub fn watch(&self, list: Vec<(PathBuf, Stamp)>) {
        *lock(&self.watched) = list;
    }

    pub fn changed(&self) -> Vec<PathBuf> {
        self.changes.take()
    }
}

/// Open a file in another program, which goes on after this one has ended.
///
/// # Errors
/// The program cannot be started.
pub fn start_program(program: &Path, file: &Path) -> std::io::Result<()> {
    use std::process::{Command, Stdio};
    let mut command = Command::new(program);
    let mut child = command.arg(file).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    thread::spawn(move || child.wait());
    Ok(())
}

fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

