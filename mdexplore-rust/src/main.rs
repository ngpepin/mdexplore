use eframe::egui;
use egui_commonmark::{CommonMarkCache, CommonMarkViewer};
use mdexplore_rust::{forms, persistence, render, search::Query};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

const COLORS: [(&str, &str); 9] = [
    ("Yellow", "#f5d34f"),
    ("Green", "#78d389"),
    ("Blue", "#7bb9ff"),
    ("Orange", "#f6a05f"),
    ("Purple", "#bb9df5"),
    ("Violet", "#7D12FF"),
    ("Light Gray", "#d1d5db"),
    ("Medium Gray", "#9ca3af"),
    ("Red", "#ef7d7d"),
];
fn markdown(p: &Path) -> bool {
    p.is_file()
        && p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("md"))
}
fn label(p: &Path) -> String {
    p.file_name()
        .unwrap_or(p.as_os_str())
        .to_string_lossy()
        .into_owned()
}
fn children(p: &Path) -> Vec<PathBuf> {
    let mut v: Vec<_> = fs::read_dir(p)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir() || markdown(p))
        .collect();
    v.sort_by_key(|p| (!p.is_dir(), label(p).to_lowercase()));
    v
}
fn stamp(p: &Path) -> Option<(SystemTime, u64)> {
    let m = fs::metadata(p).ok()?;
    Some((m.modified().ok()?, m.len()))
}
fn color(p: &Path) -> Option<egui::Color32> {
    let m = persistence::files(&p.parent()?.join(".mdexplore-colors.json"));
    let s = m.get(&label(p))?.as_str()?.strip_prefix('#')?;
    if s.len() != 6 {
        return None;
    }
    let n = u32::from_str_radix(s, 16).ok()?;
    Some(egui::Color32::from_rgb(
        (n >> 16) as u8,
        (n >> 8) as u8,
        n as u8,
    ))
}
#[derive(Default)]
struct Document {
    source: String,
    preview: String,
    stamp: Option<(SystemTime, u64)>,
    diagrams: Vec<(String, Vec<u8>)>,
}
impl Document {
    fn load(path: &Path) -> std::io::Result<Self> {
        let source = fs::read_to_string(path)?;
        let (preview, diagrams) = prepare_preview(&source, path);
        Ok(Self {
            source,
            preview,
            stamp: stamp(path),
            diagrams,
        })
    }
}
fn prepare_preview(source: &str, path: &Path) -> (String, Vec<(String, Vec<u8>)>) {
    use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
    let mut edits = Vec::new();
    let mut diagrams = Vec::new();
    let mut parser = Parser::new_ext(source, Options::all()).into_offset_iter();
    while let Some((event, range)) = parser.next() {
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(lang)))
                if matches!(lang.as_ref(), "mermaid" | "plantuml" | "puml" | "svg") =>
            {
                let mut code = String::new();
                let mut end = range.end;
                for (event, r) in parser.by_ref() {
                    end = end.max(r.end);
                    if event == Event::End(TagEnd::CodeBlock) {
                        break;
                    }
                    if let Event::Text(t) = event {
                        code.push_str(&t);
                    }
                }
                let result = match lang.as_ref() {
                    "mermaid" => mermaid_rs_renderer::render(&code).map_err(|e| e.to_string()),
                    "svg" => Ok(code),
                    _ => {
                        let code = if code.contains("@start") {
                            code
                        } else {
                            format!("@startuml\n{code}\n@enduml")
                        };
                        plantuml_core::render(&code).map_err(|e| e.to_string())
                    }
                };
                if let Ok(svg) = result {
                    let uri = format!("bytes://diagram-{}-{}.svg", diagrams.len(), range.start);
                    diagrams.push((uri.clone(), svg.into_bytes()));
                    edits.push((range.start..end, format!("\n\n![Diagram]({uri})\n\n")));
                }
            }
            Event::InlineMath(tex) | Event::DisplayMath(tex) => {
                if let Ok(svg) = mathra::tex_to_svg(&tex) {
                    let uri = format!("bytes://math-{}-{}.svg", diagrams.len(), range.start);
                    diagrams.push((uri.clone(), svg.into_bytes()));
                    edits.push((range, format!("![Equation]({uri})")));
                }
            }
            Event::Start(Tag::Image { dest_url, .. }) => {
                let dest = dest_url.as_ref();
                if !dest.contains(':') && !dest.starts_with('#') {
                    if let Some(parent) = path.parent() {
                        if let Ok(uri) = url::Url::from_file_path(parent.join(dest)) {
                            let raw = &source[range.clone()];
                            if let Some(pos) = raw.rfind(dest) {
                                let start = range.start + pos;
                                edits.push((start..start + dest.len(), uri.to_string()));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut result = source.to_owned();
    edits.sort_by_key(|(r, _)| r.start);
    for (range, value) in edits.into_iter().rev() {
        result.replace_range(range, &value);
    }
    (result, diagrams)
}
struct App {
    root: PathBuf,
    current: Option<PathBuf>,
    doc: Document,
    cache: CommonMarkCache,
    dirs: HashMap<PathBuf, Vec<PathBuf>>,
    query: String,
    counts: HashMap<PathBuf, usize>,
    status: String,
    root_input: String,
    copy_input: String,
    show_root: bool,
    show_copy: bool,
    show_forms: bool,
    field_index: usize,
    draft: String,
    checked: bool,
    last_poll: Instant,
    zoom: f32,
    source_mode: bool,
}
impl App {
    fn new(root: PathBuf, file: Option<PathBuf>) -> Self {
        let mut a = Self {
            root,
            current: None,
            doc: Document::default(),
            cache: CommonMarkCache::default(),
            dirs: HashMap::new(),
            query: String::new(),
            counts: HashMap::new(),
            status: "Ready".into(),
            root_input: String::new(),
            copy_input: String::new(),
            show_root: false,
            show_copy: false,
            show_forms: false,
            field_index: 0,
            draft: String::new(),
            checked: false,
            last_poll: Instant::now(),
            zoom: 1.0,
            source_mode: false,
        };
        if let Some(p) = file {
            a.open(p);
        }
        a
    }
    fn open(&mut self, p: PathBuf) {
        match Document::load(&p) {
            Ok(doc) => {
                self.doc = doc;
                self.current = Some(p.clone());
                self.cache = CommonMarkCache::default();
                self.status = p.display().to_string();
            }
            Err(e) => self.status = e.to_string(),
        }
    }
    fn refresh(&mut self) {
        self.dirs.clear();
        if let Some(p) = self.current.clone() {
            self.open(p);
        }
        self.scan();
    }
    fn scan(&mut self) {
        self.counts.clear();
        if self.query.trim().is_empty() {
            return;
        }
        let q = Query::new(&self.query, 50);
        for p in self.dirs.values().flatten().filter(|p| markdown(p)) {
            if let Ok(s) = fs::read_to_string(p) {
                if let Some(n) = q.evaluate(&label(p), &s) {
                    self.counts.insert(p.clone(), n);
                }
            }
        }
        self.status = format!("{} matching files", self.counts.len());
    }
    fn tree(&mut self, ui: &mut egui::Ui, path: &Path) {
        let entries = self
            .dirs
            .entry(path.to_owned())
            .or_insert_with(|| children(path))
            .clone();
        for p in entries {
            if p.is_dir() {
                let canonical = p.canonicalize().ok();
                if p.ancestors()
                    .skip(1)
                    .any(|a| a.canonicalize().ok() == canonical)
                {
                    continue;
                }
                egui::CollapsingHeader::new(label(&p))
                    .id_salt(&p)
                    .show(ui, |ui| self.tree(ui, &p));
            } else {
                let mut name = label(&p);
                if let Some(n) = self.counts.get(&p) {
                    name = format!("[{n}] {name}");
                }
                let mut text = egui::RichText::new(name);
                if let Some(c) = color(&p) {
                    text = text.background_color(c).color(egui::Color32::BLACK);
                }
                if ui
                    .selectable_label(self.current.as_ref() == Some(&p), text)
                    .clicked()
                {
                    self.open(p.clone());
                }
            }
        }
    }
    fn field(&mut self) {
        if let Ok(fields) = forms::parse(&self.doc.source) {
            if let Some(f) = fields.get(self.field_index) {
                self.draft = f.value.as_str().unwrap_or_default().to_owned();
                self.checked = f.value.as_bool().unwrap_or(false);
            }
        }
    }
    fn copy(&mut self) {
        if let Some(path) = self.current.as_ref() {
            let result = (|| -> std::io::Result<()> {
                use std::io::Write;
                let dir = PathBuf::from(&self.copy_input);
                let mut f = tempfile::NamedTempFile::new_in(&dir)?;
                f.as_file()
                    .set_permissions(fs::metadata(path)?.permissions())?;
                f.write_all(&fs::read(path)?)?;
                f.as_file().sync_all()?;
                f.persist_noclobber(dir.join(label(path)))
                    .map_err(|e| e.error)?;
                Ok(())
            })();
            self.status = match result {
                Ok(()) => "Copied file".into(),
                Err(e) => e.to_string(),
            };
        }
    }
}
impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        ctx.request_repaint_after(Duration::from_millis(1200));
        if self.last_poll.elapsed() > Duration::from_millis(1200) {
            self.last_poll = Instant::now();
            if let Some(p) = self.current.clone() {
                if stamp(&p) != self.doc.stamp {
                    self.open(p);
                }
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F5)) {
            self.refresh();
        }
        egui::Panel::top("tools").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("↑").clicked() {
                    if let Some(p) = self.root.parent() {
                        self.root = p.to_owned();
                        self.refresh();
                    }
                }
                if ui.button("Root / Recent").clicked() {
                    self.root_input = self.root.display().to_string();
                    self.show_root = true;
                }
                if ui.button("Refresh").clicked() {
                    self.refresh();
                }
                if ui.button("Copy text").clicked() {
                    ctx.copy_text(self.doc.source.clone());
                }
                if ui.button("Copy to directory").clicked() {
                    self.show_copy = true;
                }
                if ui.button("PDF").clicked() {
                    if let Some(p) = self.current.as_ref() {
                        let output = p.with_extension("pdf");
                        self.status = match mdexplore_rust::pdf::save(&self.doc.source, &output) {
                            Ok(()) => format!("Exported {}", output.display()),
                            Err(e) => e.to_string(),
                        };
                    }
                }
                if ui.button("Forms").clicked() {
                    self.field_index = 0;
                    self.field();
                    self.show_forms = true;
                }
                if ui.button("−").clicked() {
                    self.zoom = (self.zoom - 0.1).max(0.5);
                }
                if ui.button("+").clicked() {
                    self.zoom = (self.zoom + 0.1).min(3.0);
                }
                ui.checkbox(&mut self.source_mode, "Source");
                if ui.text_edit_singleline(&mut self.query).changed() {
                    self.scan();
                }
                if let Some(p) = self.current.clone() {
                    ui.menu_button("Color", |ui| {
                        for (name, value) in COLORS.into_iter().chain([("None", "")]) {
                            if ui.button(name).clicked() {
                                if let Err(e) = persistence::update_entry(
                                    &p.parent().unwrap().join(".mdexplore-colors.json"),
                                    &label(&p),
                                    (!value.is_empty()).then(|| serde_json::json!(value)),
                                ) {
                                    self.status = e.to_string();
                                }
                                ui.close();
                            }
                        }
                    });
                }
            });
        });
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.label(&self.status);
        });
        egui::Panel::left("tree")
            .default_size(330.0)
            .resizable(true)
            .show(ui, |ui| {
                ui.label(self.root.display().to_string());
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let root = self.root.clone();
                    self.tree(ui, &root);
                });
            });
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::both().show(ui, |ui| {
                ui.style_mut().override_font_id =
                    Some(egui::FontId::proportional(16.0 * self.zoom));
                if self.source_mode {
                    let q = Query::new(&self.query, 50);
                    let mut job = egui::text::LayoutJob::default();
                    let normal = egui::TextFormat {
                        font_id: egui::FontId::monospace(14.0 * self.zoom),
                        color: ui.visuals().text_color(),
                        ..Default::default()
                    };
                    let mut pos = 0;
                    for r in q.highlight_ranges(&self.doc.source) {
                        job.append(&self.doc.source[pos..r.start], 0.0, normal.clone());
                        let mut f = normal.clone();
                        f.background = egui::Color32::YELLOW;
                        f.color = egui::Color32::BLACK;
                        job.append(&self.doc.source[r.clone()], 0.0, f);
                        pos = r.end;
                    }
                    job.append(&self.doc.source[pos..], 0.0, normal);
                    ui.label(job);
                } else {
                    for (uri, data) in &self.doc.diagrams {
                        ctx.include_bytes(uri.clone(), data.clone());
                    }
                    CommonMarkViewer::new().show(ui, &mut self.cache, &self.doc.preview);
                }
            });
        });
        if self.show_root {
            let mut open = true;
            egui::Window::new("Choose root")
                .open(&mut open)
                .show(&ctx, |ui| {
                    ui.text_edit_singleline(&mut self.root_input);
                    for p in persistence::recent_roots(&persistence::read_config(
                        &persistence::home().join(".mdexplore.cfg"),
                    )) {
                        if ui.button(p.display().to_string()).clicked() {
                            self.root_input = p.display().to_string();
                        }
                    }
                    if ui.button("Open").clicked() {
                        if let Ok(p) = PathBuf::from(&self.root_input).canonicalize() {
                            if p.is_dir() {
                                self.root = p;
                                self.refresh();
                                self.show_root = false;
                            }
                        }
                    }
                });
            self.show_root &= open;
        }
        if self.show_copy {
            let mut open = true;
            egui::Window::new("Copy to directory")
                .open(&mut open)
                .show(&ctx, |ui| {
                    ui.text_edit_singleline(&mut self.copy_input);
                    if ui.button("Copy").clicked() {
                        self.copy();
                        self.show_copy = false;
                    }
                });
            self.show_copy &= open;
        }
        if self.show_forms {
            let mut open = true;
            egui::Window::new("Markdown form")
                .open(&mut open)
                .show(&ctx, |ui| match forms::parse(&self.doc.source) {
                    Ok(fields) if !fields.is_empty() => {
                        self.field_index = self.field_index.min(fields.len() - 1);
                        let before = self.field_index;
                        egui::ComboBox::from_id_salt("field")
                            .selected_text(&fields[self.field_index].id)
                            .show_ui(ui, |ui| {
                                for (i, f) in fields.iter().enumerate() {
                                    ui.selectable_value(&mut self.field_index, i, &f.id);
                                }
                            });
                        if before != self.field_index {
                            self.field();
                        }
                        let f = &fields[self.field_index];
                        if f.kind == forms::Kind::Check {
                            ui.checkbox(&mut self.checked, &f.label);
                        } else if f.kind == forms::Kind::Field {
                            ui.text_edit_singleline(&mut self.draft);
                        } else {
                            ui.text_edit_multiline(&mut self.draft);
                        }
                        if ui.button("Save field").clicked() {
                            if let Some(p) = self.current.clone() {
                                let value = if f.kind == forms::Kind::Check {
                                    serde_json::json!(self.checked)
                                } else {
                                    serde_json::json!(self.draft)
                                };
                                match forms::save(&p, &self.doc.source, &f.id, &value) {
                                    Ok(_) => {
                                        self.open(p);
                                        self.show_forms = false;
                                    }
                                    Err(e) => self.status = e.to_string(),
                                }
                            }
                        }
                    }
                    Ok(_) => {
                        ui.label("No editable fields");
                    }
                    Err(e) => {
                        ui.label(e.to_string());
                    }
                });
            self.show_forms &= open;
        }
    }
}
impl Drop for App {
    fn drop(&mut self) {
        let _ = persistence::remember_root(&persistence::home().join(".mdexplore.cfg"), &self.root);
    }
}
fn main() {
    let mut args = std::env::args().skip(1);
    let target = match args.next() {
        Some(a) if a == "--version" => {
            println!("mdexplore-rust {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some(a) if a == "--help" || a == "-h" => {
            println!("Usage: mdexplore-rust [PATH] | --render-html FILE | --version");
            return;
        }
        Some(a) if a == "--render-html" => {
            let p = args.next().expect("Missing file");
            match fs::read_to_string(&p) {
                Ok(s) => println!("{}", render::render(&s, &p)),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        a => a,
    };
    let home = persistence::home();
    let cfg = persistence::read_config(&home.join(".mdexplore.cfg"));
    let path = target
        .map(|s| {
            url::Url::parse(&s)
                .ok()
                .and_then(|u| u.to_file_path().ok())
                .unwrap_or_else(|| PathBuf::from(s))
        })
        .or_else(|| cfg["default_root"].as_str().map(PathBuf::from))
        .unwrap_or(home.clone());
    let file = path.canonicalize().ok().filter(|p| markdown(p));
    let root = if path.is_file() {
        path.parent().unwrap_or(&home).to_owned()
    } else {
        path
    };
    let root = root
        .canonicalize()
        .ok()
        .filter(|p| p.is_dir())
        .unwrap_or(home);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1440.0, 900.0]),
        ..Default::default()
    };
    if let Err(e) = eframe::run_native(
        "mdexplore-rust",
        options,
        Box::new(move |cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            Ok(Box::new(App::new(root, file)))
        }),
    ) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
