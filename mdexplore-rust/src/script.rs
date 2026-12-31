//! Runs the official diagram programs, which are written in JavaScript. Each
//! has engines of its own on their own threads: starting one takes about a
//! second, so it waits for more work before it ends. Scripts reach neither
//! files nor the network.
use crate::{drawn, renderers::Package, style::Theme, text};
use base64::Engine as _;
use image::ImageEncoder as _;
use quickjs_oxide::engine::api::core::{
    Context, HeapLimits, InterruptHandle, JsString, ModuleImportAttributes, ModuleLoader, ModuleScope, ModuleSource,
    Runtime, RuntimeError, RuntimeOptions, Scope, Value, declare_thread_stack,
};
use std::{
    sync::{
        Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const STACK: usize = 64 << 20;
const MAX_MEMORY: usize = 1 << 30;
/// An engine without work ends after this time, to give its memory back.
const IDLE: Duration = Duration::from_secs(90);
/// Includes the start of the engine. C4 diagrams take PlantUML many seconds.
const PATIENCE: Duration = Duration::from_secs(120);

const HOST: &str = include_str!("../assets/renderers/host.js");
const MERMAID_HOST: &str = include_str!("../assets/renderers/mermaid/host.js");
const MERMAID_FONT: &str = include_str!("../assets/renderers/mermaid/noto-sans.json");
const PLANTUML_HOST: &str = include_str!("../assets/renderers/plantuml/host.js");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Program {
    Mermaid,
    PlantUml,
}

struct Request {
    code: String,
    theme: Theme,
    reply: Sender<Result<String, String>>,
}

struct Engine {
    package: Package,
    requests: Sender<Request>,
    stop: InterruptHandle,
}

enum Outcome {
    Drawn(Result<String, String>),
    /// The engine had ended.
    Gone,
    Late,
}

impl Engine {
    fn start(program: Program, package: &Package) -> Result<Self, String> {
        let (requests, inbox) = channel();
        let (ready, started) = channel();
        let own = package.clone();
        let work = move || {
            declare_thread_stack(STACK);
            let options = RuntimeOptions::from(HeapLimits { max_bytes: MAX_MEMORY });
            let runtime = Runtime::with_options(options);
            let _ = ready.send(runtime.interrupt_handle());
            serve(program, &own, &runtime, &inbox);
        };
        let thread = std::thread::Builder::new().name("diagrams".into()).stack_size(STACK);
        thread.spawn(work).map_err(|e| e.to_string())?;
        let stop = started.recv().map_err(|_| "The script engine did not start")?;
        Ok(Self { package: package.clone(), requests, stop })
    }

    fn ask(&self, code: &str, theme: Theme, patience: Duration) -> Outcome {
        let (reply, answer) = channel();
        if self.requests.send(Request { code: code.to_owned(), theme, reply }).is_err() {
            return Outcome::Gone;
        }
        match answer.recv_timeout(patience) {
            Ok(result) => Outcome::Drawn(result),
            Err(RecvTimeoutError::Disconnected) => Outcome::Gone,
            Err(RecvTimeoutError::Timeout) => {
                self.stop.interrupt();
                Outcome::Late
            }
        }
    }
}

struct Engines<const N: usize> {
    slots: [Mutex<Option<Engine>>; N],
    next: AtomicUsize,
}

static MERMAID: Engines<1> = Engines { slots: [const { Mutex::new(None) }; 1], next: AtomicUsize::new(0) };
/// PlantUML is much slower than Mermaid.
static PLANTUML: Engines<3> = Engines { slots: [const { Mutex::new(None) }; 3], next: AtomicUsize::new(0) };

impl<const N: usize> Engines<N> {
    /// A free engine, one that has started already if possible, else the one
    /// of whose turn it is.
    fn slot(&self) -> MutexGuard<'_, Option<Engine>> {
        for need_started in [true, false] {
            for slot in &self.slots {
                if let Ok(slot) = slot.try_lock()
                    && (slot.is_some() || !need_started)
                {
                    return slot;
                }
            }
        }
        let turn = self.next.fetch_add(1, Ordering::Relaxed) % N;
        self.slots[turn].lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn draw(&self, program: Program, package: &Package, code: &str, theme: Theme) -> Result<String, String> {
        let mut slot = self.slot();
        for _ in 0..2 {
            let engine = match slot.take().filter(|engine| engine.package == *package) {
                Some(engine) => engine,
                None => Engine::start(program, package)?,
            };
            match engine.ask(code, theme, PATIENCE) {
                Outcome::Drawn(result) => {
                    *slot = Some(engine);
                    return result;
                }
                Outcome::Gone => {}
                Outcome::Late => return Err("Drawing takes too long".into()),
            }
        }
        Err("The renderer stopped unexpectedly".into())
    }
}

impl Program {
    /// Goes with its version in the names of kept pictures, which show the
    /// colours and fonts set here.
    fn host(self) -> &'static str {
        match self {
            Self::Mermaid => MERMAID_HOST,
            Self::PlantUml => PLANTUML_HOST,
        }
    }
}

/// Draw a diagram as SVG, or find it on disk. Slow; call it from a worker
/// thread.
///
/// # Errors
/// The diagram has mistakes, or the program does not work.
pub fn draw(program: Program, package: &Package, code: &str, theme: Theme) -> Result<String, String> {
    drawn::once(&[program.host(), &package.version, theme.name(), code], || match program {
        Program::Mermaid => MERMAID.draw(program, package, code, theme),
        Program::PlantUml => PLANTUML.draw(program, package, code, theme),
    })
}

/// Whether a downloaded program draws everyday diagrams with this application.
///
/// # Errors
/// It does not; the text says why.
pub fn try_out(program: Program, package: &Package) -> Result<(), String> {
    let samples: &[&str] = match program {
        Program::Mermaid => &[
            "flowchart LR\n  A[Reader] -->|opens| B{Explorer}",
            "sequenceDiagram\n  Reader->>Explorer: open",
            "classDiagram\n  Reader --> Explorer",
        ],
        Program::PlantUml => &[
            "@startuml\nReader -> Explorer : open\n@enduml",
            "@startuml\nclass Reader\nclass Explorer\nReader --> Explorer\n@enduml",
            "@startuml\n!include <C4/C4_Context>\nPerson(r, \"Reader\")\nSystem(e, \"Explorer\")\nRel(r, e, \"opens\")\n@enduml",
        ],
    };
    let engine = Engine::start(program, package)?;
    for sample in samples {
        let svg = match engine.ask(sample, Theme::Light, PATIENCE) {
            Outcome::Drawn(result) => result?,
            Outcome::Gone => return Err("The renderer stopped unexpectedly".into()),
            Outcome::Late => return Err("Drawing takes too long".into()),
        };
        crate::media::parse_svg(&svg, None)?;
        if !svg.contains("Reader") || !svg.contains("Explorer") {
            return Err("A test diagram was not drawn completely".into());
        }
    }
    Ok(())
}

// ---- inside the engine's thread -------------------------------------------

fn message(runtime: &Runtime, error: &RuntimeError) -> String {
    match error {
        RuntimeError::Exception(value) => runtime.print_value(value).unwrap_or_else(|_| "Unknown script error".into()),
        RuntimeError::Interrupted => "Drawing takes too long".into(),
        other => format!("{other:?}"),
    }
}

fn serve(program: Program, package: &Package, runtime: &Runtime, inbox: &Receiver<Request>) {
    let context = runtime.context();
    let prepared = prepare(program, package, runtime, &context).map_err(|e| message(runtime, &e));
    while let Ok(request) = inbox.recv_timeout(IDLE) {
        let result = match &prepared {
            Ok(()) => draw_one(runtime, &context, &request),
            Err(error) => Err(format!("{} {} could not be started: {error}", package.part.name(), package.version)),
        };
        let _ = request.reply.send(result);
    }
}

fn string(text: &str) -> Result<Value, RuntimeError> {
    Ok(Value::String(JsString::try_from_utf8(text)?))
}

fn prepare(program: Program, package: &Package, runtime: &Runtime, context: &Context) -> Result<(), RuntimeError> {
    context.eval_with_filename(HOST, "host.js")?;
    let global = context.global_object()?;
    match program {
        Program::Mermaid => {
            context.eval_with_filename(&package.file("mermaid.min.js").unwrap_or_default(), "mermaid.min.js")?;
            context.eval(&format!("const fontTable = {MERMAID_FONT}"))?;
            context.eval_with_filename(MERMAID_HOST, "mermaid-host.js")?;
        }
        Program::PlantUml => {
            context.define_function(&global, "measure", 5, measure)?;
            context.define_function(&global, "png", 3, png)?;
            let own = package.clone();
            context.define_function(&global, "readPart", 1, move |scope: &mut Scope<'_>| {
                let name = scope.arg(0);
                let name = scope.to_js_string(&name)?.to_utf8_lossy();
                own.file(&name).map_or(Ok(Value::Null), |text| string(&text))
            })?;
            context.eval_with_filename(PLANTUML_HOST, "plantuml-host.js")?;
            runtime.set_module_loader(OneModule(package.file("plantuml.js").unwrap_or_default().into_owned()))?;
            let start = "import * as library from 'plantuml.js'; globalThis.library = library;";
            context.execute_module(&context.compile_module_with_filename(start, "start.js")?)?;
            runtime.run_jobs()?;
        }
    }
    Ok(())
}

struct OneModule(String);

impl ModuleLoader for OneModule {
    fn load(&mut self, _: &mut ModuleScope<'_>, _: &str, _: &ModuleImportAttributes) -> Result<ModuleSource, Value> {
        Ok(ModuleSource::Source { text: std::mem::take(&mut self.0).into_bytes(), import_meta: Vec::new() })
    }
}

/// `measure(text, family, size, bold, italic)` returns width, ascent and descent.
fn measure(scope: &mut Scope<'_>) -> Result<Value, RuntimeError> {
    let (text, family) = (scope.arg(0), scope.arg(1));
    let text = scope.to_js_string(&text)?.to_utf8_lossy();
    let family = scope.to_js_string(&family)?.to_utf8_lossy().to_ascii_lowercase();
    let size = scope.arg(2);
    let size = scope.to_number(&size)?;
    let (bold, italic) = (scope.arg(3) == Value::Bool(true), scope.arg(4) == Value::Bool(true));
    let mono = family.contains("mono") || family.contains("courier");
    let [width, ascent, descent] = text::measure(&text, mono, bold, italic).map(|v| f64::from(v) * size);
    scope.eval(&format!("[{width:.4},{ascent:.4},{descent:.4}]"))
}

/// `png(bytes, width, height)` returns a picture as a data address; each
/// character of `bytes` stands for one byte.
fn png(scope: &mut Scope<'_>) -> Result<Value, RuntimeError> {
    let (bytes, width, height) = (scope.arg(0), scope.arg(1), scope.arg(2));
    let bytes: Vec<u8> = scope.to_js_string(&bytes)?.to_utf8_lossy().chars().map(|c| c as u8).collect();
    let (width, height) = (scope.to_number(&width)? as u32, scope.to_number(&height)? as u32);
    let mut file = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut file);
    let kind = image::ExtendedColorType::Rgba8;
    if bytes.len() as u64 != u64::from(width) * u64::from(height) * 4
        || encoder.write_image(&bytes, width, height, kind).is_err()
    {
        return string("data:,");
    }
    string(&format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(file)))
}

fn draw_one(runtime: &Runtime, context: &Context, request: &Request) -> Result<String, String> {
    let error = |e: RuntimeError| message(runtime, &e);
    let read = |name: &str| match context.eval(name) {
        Ok(Value::String(text)) => Ok(text.to_utf8_lossy()),
        Ok(_) => Err("Unexpected answer of the renderer".to_owned()),
        Err(e) => Err(error(e)),
    };
    let key = runtime.intern_property_key("code").map_err(error)?;
    let global = context.global_object().map_err(error)?;
    context.set_property(&global, &key, string(&request.code).map_err(error)?).map_err(error)?;
    let theme = request.theme.name();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
    context.eval(&format!("draw(code, '{theme}', {now})")).map_err(error)?;
    loop {
        runtime.run_jobs().map_err(error)?;
        match read("state")?.as_str() {
            "done" => return read("output"),
            "failed" => return Err(read("output")?),
            _ => {}
        }
        if context.eval("tick()").map_err(error)? != Value::Bool(true) {
            return Err("The renderer gave no answer".into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderers::{Part, in_use};

    #[test]
    fn a_slow_diagram_is_given_up() {
        let engine = Engine::start(Program::Mermaid, &in_use(Part::Mermaid)).unwrap();
        assert!(matches!(engine.ask("flowchart LR\n A-->B", Theme::Dark, Duration::ZERO), Outcome::Late));
        // The interrupted engine answers no more, or with an error.
        let next = engine.ask("flowchart LR\n A-->B", Theme::Dark, PATIENCE);
        assert!(!matches!(next, Outcome::Drawn(Ok(_)) | Outcome::Late));
        // Another one takes its place.
        assert!(draw(Program::Mermaid, &in_use(Part::Mermaid), "flowchart LR\n A-->B", Theme::Dark).is_ok());
    }
}
