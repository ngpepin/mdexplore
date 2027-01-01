//! Loads pictures and renders diagrams and formulas to vector trees.
use crate::{
    layout::Natural,
    markdown::MediaSource,
    renderers::{self, Package, Part},
    script::{self, Program},
    style::Theme,
};
use base64::Engine as _;
use regex::{Captures, Regex};
use resvg::usvg;
use std::{
    collections::HashSet,
    fs,
    io::Read as _,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Formulas are drawn at this many units per em.
const MATH_EM: f64 = 40.0;
const MAX_DOWNLOAD: u64 = 64 * 1024 * 1024;
const PICTURE_PATIENCE: Duration = Duration::from_secs(20);
const PROGRAM_PATIENCE: Duration = Duration::from_secs(180);
const MAX_PIXELS: u64 = 120_000_000;

/// What draws a Mermaid diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Drawer {
    /// The official Mermaid.
    #[default]
    Official,
    /// The fast renderer written in Rust.
    Mmdr,
}

static PREFER_MMDR: AtomicBool = AtomicBool::new(false);

impl Drawer {
    /// The one for diagrams that were not switched.
    pub fn preferred() -> Self {
        if PREFER_MMDR.load(Ordering::Relaxed) { Self::Mmdr } else { Self::Official }
    }

    /// `js` is the official Mermaid and `rust` is mmdr, as in the Python program.
    ///
    /// # Errors
    /// The name is unknown.
    pub fn prefer(name: &str) -> Result<(), String> {
        match name {
            "js" | "rust" => PREFER_MMDR.store(name == "rust", Ordering::Relaxed),
            _ => return Err(format!("Unknown Mermaid backend: {name} (use js or rust)")),
        }
        Ok(())
    }

    pub fn other(self) -> Self {
        match self {
            Self::Official => Self::Mmdr,
            Self::Mmdr => Self::Official,
        }
    }

    /// Names the change to the other one.
    pub fn switch_text(self) -> &'static str {
        match self {
            Self::Official => "Draw with mmdr",
            Self::Mmdr => "Draw with the official Mermaid",
        }
    }

    pub fn part(self) -> Part {
        match self {
            Self::Official => Part::Mermaid,
            Self::Mmdr => Part::Mmdr,
        }
    }
}

/// Which renderer each Mermaid diagram uses: the preferred one, apart from the
/// diagrams that were switched to the other.
#[derive(Debug, Clone, Default)]
pub struct Drawers {
    switched: HashSet<String>,
}

impl Drawers {
    pub fn of(&self, source: &MediaSource) -> Drawer {
        let switched = !self.switched.is_empty() && self.switched.contains(&source.key());
        if switched { Drawer::preferred().other() } else { Drawer::preferred() }
    }

    pub fn switch(&mut self, source: &MediaSource) {
        let key = source.key();
        if !self.switched.remove(&key) {
            self.switched.insert(key);
        }
    }
}

#[derive(Clone)]
pub enum Loaded {
    Pending,
    Failed(String),
    Vector { tree: Arc<usvg::Tree>, svg: Arc<str>, natural: Natural },
    Raster { image: Arc<image::RgbaImage>, bytes: Arc<[u8]>, mime: &'static str },
}

impl Loaded {
    pub fn natural(&self) -> Natural {
        match self {
            Self::Vector { natural, .. } => *natural,
            Self::Raster { image, .. } => Natural {
                w: image.width() as f32,
                h: image.height() as f32,
                baseline: None,
                em: false,
                capped: true,
                label: false,
            },
            Self::Pending | Self::Failed(_) => {
                Natural { w: 160.0, h: 28.0, baseline: Some(19.0), em: false, capped: false, label: false }
            }
        }
    }
}

pub use usvg::fontdb;

/// The built-in fonts and those of the system.
pub static FONTS: LazyLock<Arc<usvg::fontdb::Database>> = LazyLock::new(|| {
    use crate::text::{
        MONO_BOLD, MONO_REGULAR, SANS_BOLD, SANS_BOLD_ITALIC, SANS_ITALIC, SANS_REGULAR, SYMBOLS,
    };
    let mut db = usvg::fontdb::Database::new();
    for font in [SANS_REGULAR, SANS_BOLD, SANS_ITALIC, SANS_BOLD_ITALIC, MONO_REGULAR, MONO_BOLD, SYMBOLS] {
        db.load_font_source(usvg::fontdb::Source::Binary(Arc::new(font)));
    }
    db.load_system_fonts();
    db.set_sans_serif_family("Noto Sans");
    db.set_monospace_family("Noto Sans Mono");
    Arc::new(db)
});

pub fn parse_svg(svg: &str, base: Option<&Path>) -> Result<usvg::Tree, String> {
    let options = usvg::Options {
        fontdb: FONTS.clone(),
        font_family: "Noto Sans".into(),
        resources_dir: base.map(Path::to_path_buf),
        ..Default::default()
    };
    usvg::Tree::from_str(svg, &options).map_err(|e| e.to_string())
}

/// Cache key that separates themes and renderers only where the result depends on them.
pub fn key(source: &MediaSource, base: &Path, theme: Theme, drawer: Drawer) -> String {
    let mut key = source.key();
    match source {
        MediaSource::Mermaid(_) | MediaSource::Math { .. } => {
            key.push(match theme {
                Theme::Dark => 'd',
                Theme::Light => 'l',
                Theme::Print => 'p',
            });
        }
        MediaSource::Image(link) if !link.contains("://") && !link.starts_with("data:") => {
            key.push('@');
            key.push_str(&base.to_string_lossy());
        }
        _ => {}
    }
    let part = match source {
        MediaSource::Mermaid(_) => drawer.part(),
        MediaSource::PlantUml(_) => Part::PlantUml,
        _ => return key,
    };
    format!("{key}/{}/{}", part.name(), renderers::in_use(part).version)
}

/// Render or read one item. Slow; call it from a worker thread.
pub fn load(source: &MediaSource, base: &Path, theme: Theme, drawer: Drawer) -> Loaded {
    // Third-party renderers may panic on unusual input; show that as an error.
    let work = || match source {
        MediaSource::Image(link) => {
            let bytes = fetch(link, base)?;
            decode(bytes, Some(base))
        }
        MediaSource::Svg(svg) => vector(svg.clone(), Some(base), true),
        MediaSource::Mermaid(code) => mermaid(code, theme, drawer).and_then(|svg| vector(svg, None, false)),
        MediaSource::PlantUml(code) => plantuml(code).and_then(|svg| vector(svg, None, false)),
        MediaSource::Math { tex, display } => math(tex, *display, theme),
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
        Ok(Ok(loaded)) => loaded,
        Ok(Err(message)) => Loaded::Failed(message),
        Err(_) => Loaded::Failed("The renderer could not handle this input".into()),
    }
}

fn vector(svg: String, base: Option<&Path>, capped: bool) -> Result<Loaded, String> {
    let tree = parse_svg(&svg, base)?;
    let size = tree.size();
    let natural = Natural { w: size.width(), h: size.height(), baseline: None, em: false, capped, label: false };
    Ok(Loaded::Vector { tree: Arc::new(tree), svg: svg.into(), natural })
}

pub fn decode(bytes: Vec<u8>, base: Option<&Path>) -> Result<Loaded, String> {
    // Known pictures first: their metadata may contain XML.
    let format = match image::guess_format(&bytes) {
        Ok(format) => format,
        Err(error) => {
            let head = String::from_utf8_lossy(&bytes[..bytes.len().min(1024)]);
            if head.contains("<svg") || head.trim_start_matches('\u{feff}').trim_start().starts_with("<?xml") {
                let text = String::from_utf8(bytes).map_err(|_| "SVG is not valid UTF-8".to_owned())?;
                return vector(text, base, true);
            }
            return Err(error.to_string());
        }
    };
    let reader = image::ImageReader::with_format(std::io::Cursor::new(&bytes), format);
    let (w, h) = reader.into_dimensions().map_err(|e| e.to_string())?;
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err(format!("Image is too large ({w} × {h})"));
    }
    use image::ImageDecoder;
    let reader = image::ImageReader::with_format(std::io::Cursor::new(&bytes), format);
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    // Cameras store pictures as taken and note how the camera was held.
    let turned = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    image.apply_orientation(turned);
    // The file itself goes into a PDF only when it shows the same picture.
    let upright = turned == image::metadata::Orientation::NoTransforms;
    let mime = if upright { format.to_mime_type() } else { "" };
    Ok(Loaded::Raster { image: Arc::new(image.to_rgba8()), bytes: bytes.into(), mime })
}

/// Whether a picture has dark lines and no background, so that nothing of it
/// can be seen on a dark page.
pub fn is_dark_on_clear(loaded: &Loaded) -> bool {
    let small;
    let (pixels, step) = match loaded {
        Loaded::Raster { image, .. } => (image.as_raw().as_slice(), (image.width() * image.height() / 20_000).max(1)),
        Loaded::Vector { tree, .. } => {
            let size = tree.size();
            let scale = 160.0 / size.width().max(size.height()).max(1.0);
            let side = |v: f32| (v * scale).round().max(1.0) as u32;
            let Some(image) = rasterize(tree, side(size.width()), side(size.height())) else { return false };
            small = image.take();
            (small.as_slice(), 1)
        }
        _ => return false,
    };
    // Drawn pictures already have their colours multiplied by the opacity.
    let multiplied = matches!(loaded, Loaded::Vector { .. });
    let (mut count, mut opaque, mut light) = (0.0_f32, 0.0_f32, 0.0_f32);
    for pixel in pixels.chunks_exact(4).step_by(step as usize) {
        let alpha = f32::from(pixel[3]) / 255.0;
        count += 1.0;
        opaque += alpha;
        light += if multiplied { 1.0 } else { alpha } * crate::style::Rgba(pixel[0], pixel[1], pixel[2], 255).luminance();
    }
    opaque > 0.0 && opaque < 0.8 * count && light / opaque < 0.3
}

/// Local path an image or document link refers to, if it is not remote.
pub fn local_path(link: &str, base: &Path) -> Option<PathBuf> {
    let link = link.trim();
    if let Ok(url) = url::Url::parse(link) {
        // A one-letter scheme is a Windows drive, not a URL.
        if url.scheme().len() > 1 {
            return (url.scheme() == "file").then(|| url.to_file_path().ok()).flatten();
        }
    }
    let plain = link.split(['?', '#']).next().unwrap_or_default();
    let decode = |s: &str| percent_encoding::percent_decode_str(s).decode_utf8_lossy().into_owned();
    let exact = base.join(decode(link));
    if exact.exists() {
        return Some(exact);
    }
    (!plain.is_empty()).then(|| base.join(decode(plain)))
}

pub fn fetch(link: &str, base: &Path) -> Result<Vec<u8>, String> {
    if let Some(data) = link.strip_prefix("data:") {
        let (kind, body) = data.split_once(',').ok_or("Malformed data URI")?;
        if kind.ends_with(";base64") {
            return decode_base64(body).ok_or_else(|| "Malformed base64 data".into());
        }
        return Ok(percent_encoding::percent_decode_str(body).collect());
    }
    if link.starts_with("http://") || link.starts_with("https://") || link.starts_with("//") {
        let link = if link.starts_with("//") { format!("https:{link}") } else { link.to_owned() };
        return download_within(&link, PICTURE_PATIENCE);
    }
    let path = local_path(link, base).ok_or("Unsupported image address")?;
    let size = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !size.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let text = percent_encoding::percent_decode_str(text).decode_utf8_lossy();
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let compact = compact.trim_end_matches('=');
    [&base64::engine::general_purpose::STANDARD_NO_PAD, &base64::engine::general_purpose::URL_SAFE_NO_PAD]
        .into_iter()
        .find_map(|engine| engine.decode(compact).ok())
}

static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    let provider = Arc::new(rustls_graviola::default_provider());
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(provider)
        .build();
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        // Picture hosts need not learn which program is asking.
        .user_agent("Mozilla/5.0")
        .tls_config(tls)
        .build()
        .into()
});

fn download_within(link: &str, patience: Duration) -> Result<Vec<u8>, String> {
    let request = AGENT.get(link).config().timeout_global(Some(patience)).build();
    let mut response = request.call().map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let mut body = response.body_mut().as_reader().take(MAX_DOWNLOAD + 1);
    body.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_DOWNLOAD {
        return Err("The file is too large".into());
    }
    Ok(bytes)
}

/// Get something larger than a picture.
pub fn download(link: &str) -> Result<Vec<u8>, String> {
    download_within(link, PROGRAM_PATIENCE)
}

fn mermaid(code: &str, theme: Theme, drawer: Drawer) -> Result<String, String> {
    match drawer {
        Drawer::Official => script::draw(Program::Mermaid, &renderers::in_use(Part::Mermaid), code, theme),
        Drawer::Mmdr => mmdr(&renderers::in_use(Part::Mmdr), code, theme),
    }
}

/// A quoted Mermaid label with line breaks in it, after the bracket of its shape.
static LONG_LABEL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([\[({|]")([^"\n]*\n[^"]*)""#).expect("valid pattern"));

/// Draw with mmdr: the one that is built in, or a downloaded newer one.
pub fn mmdr(package: &Package, code: &str, theme: Theme) -> Result<String, String> {
    // The renderer reads line by line; quoted labels may span several lines.
    let code = LONG_LABEL.replace_all(code.trim_matches('\n'), |c: &Captures| {
        let lines: Vec<_> = c[2].lines().map(str::trim).collect();
        format!("{}{}\"", &c[1], lines.join("<br/>"))
    });
    let colors = mermaid_theme(theme);
    if let Some(program) = package.program() {
        return run_mmdr(&program, &code, &colors);
    }
    let options = mermaid_rs_renderer::RenderOptions { theme: colors, ..Default::default() };
    mermaid_rs_renderer::render_with_options(&code, options).map_err(|e| e.to_string())
}

fn run_mmdr(program: &Path, code: &str, colors: &mermaid_rs_renderer::Theme) -> Result<String, String> {
    use std::{io::Write as _, process::{Command, Stdio}};
    let text = |e: std::io::Error| e.to_string();
    let mut variables = serde_json::json!({
        "background": colors.background,
        "primaryColor": colors.primary_color,
        "primaryBorderColor": colors.primary_border_color,
        "primaryTextColor": colors.primary_text_color,
        "secondaryColor": colors.secondary_color,
        "tertiaryColor": colors.tertiary_color,
        "lineColor": colors.line_color,
        "textColor": colors.text_color,
        "edgeLabelBackground": colors.edge_label_background,
        "clusterBkg": colors.cluster_background,
        "clusterBorder": colors.cluster_border,
        "actorBkg": colors.sequence_actor_fill,
        "actorBorder": colors.sequence_actor_border,
        "actorLine": colors.sequence_actor_line,
        "noteBkg": colors.sequence_note_fill,
        "noteBorderColor": colors.sequence_note_border,
        "fontFamily": colors.font_family,
    });
    for (index, color) in colors.pie_colors.iter().enumerate() {
        variables[format!("pie{}", index + 1)] = color.as_str().into();
    }
    let mut config = tempfile::Builder::new().suffix(".json").tempfile().map_err(text)?;
    let settings = serde_json::json!({ "theme": "base", "themeVariables": variables });
    config.write_all(settings.to_string().as_bytes()).map_err(text)?;
    let mut child = Command::new(program)
        .args(["-i", "-", "-e", "svg", "-c"])
        .arg(config.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(text)?;
    // It reads everything before it writes.
    let written = child.stdin.take().map_or(Ok(()), |mut input| input.write_all(code.as_bytes()));
    let result = child.wait_with_output().map_err(text)?;
    if !result.status.success() {
        let message = String::from_utf8_lossy(&result.stderr).trim().to_owned();
        return Err(if message.is_empty() { "mmdr failed".into() } else { message });
    }
    written.map_err(text)?;
    String::from_utf8(result.stdout).map_err(|e| e.to_string())
}

fn mermaid_theme(theme: Theme) -> mermaid_rs_renderer::Theme {
    let mut out = mermaid_rs_renderer::Theme::mermaid_default();
    out.font_family = "Noto Sans, DejaVu Sans, sans-serif".into();
    let mut set = |fields: [&str; 17]| {
        let targets = [
            &mut out.background,
            &mut out.primary_color,
            &mut out.primary_border_color,
            &mut out.primary_text_color,
            &mut out.secondary_color,
            &mut out.tertiary_color,
            &mut out.line_color,
            &mut out.edge_label_background,
            &mut out.cluster_background,
            &mut out.cluster_border,
            &mut out.sequence_actor_fill,
            &mut out.sequence_actor_border,
            &mut out.sequence_actor_line,
            &mut out.sequence_note_fill,
            &mut out.sequence_note_border,
            &mut out.sequence_activation_fill,
            &mut out.text_color,
        ];
        for (target, value) in targets.into_iter().zip(fields) {
            *target = value.into();
        }
    };
    match theme {
        Theme::Dark => {
            set([
                "#191919", "#1e293b", "#93c5fd", "#e5e7eb", "#172554", "#191919", "#d1d5db", "#191919",
                "#1f2937", "#94a3b8", "#1e293b", "#93c5fd", "#d1d5db", "#1f2937", "#93c5fd", "#334155",
                "#e5e7eb",
            ]);
            out.pie_title_text_color = "#e5e7eb".into();
            out.pie_section_text_color = "#0f172a".into();
            out.pie_legend_text_color = "#e5e7eb".into();
            out.pie_stroke_color = "#0f172a".into();
            out.pie_outer_stroke_color = "#94a3b8".into();
            let fills = [
                "#93c5fd", "#86efac", "#fcd34d", "#fca5a5", "#c4b5fd", "#67e8f9", "#fdba74", "#f9a8d4",
                "#a5b4fc", "#bef264", "#5eead4", "#d8b4fe",
            ];
            out.pie_colors = fills.map(str::to_owned);
        }
        Theme::Light => set([
            "#f9fafb", "#ffffff", "#1f2937", "#111827", "#f1f5f9", "#e2e8f0", "#1f2937", "#f9fafb", "#f1f5f9",
            "#334155", "#ffffff", "#1f2937", "#1f2937", "#eef2ff", "#334155", "#e2e8f0", "#111827",
        ]),
        Theme::Print => {
            set([
                "#ffffff", "#f3f4f6", "#4b5563", "#111827", "#e5e7eb", "#f9fafb", "#374151", "#ffffff",
                "#f9fafb", "#9ca3af", "#f3f4f6", "#4b5563", "#6b7280", "#f3f4f6", "#6b7280", "#e5e7eb",
                "#111827",
            ]);
            let grays = [
                "#e5e7eb", "#9ca3af", "#d1d5db", "#6b7280", "#f3f4f6", "#b0b5bd", "#c4c9d1", "#858c98",
                "#eceef1", "#a6acb6", "#dadde2", "#7a818d",
            ];
            out.pie_colors = grays.map(str::to_owned);
        }
    }
    out
}

/// The C4 macros on the web, which are also part of the renderer.
static C4_ADDRESS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^([ \t]*)!include\w*[ \t]+https?://\S+/C4-PlantUML/\S*?(C4(?:_\w+)?)\.puml[ \t]*$").expect("valid pattern")
});

fn plantuml(code: &str) -> Result<String, String> {
    let code = C4_ADDRESS.replace_all(code, "$1!include <C4/$2>");
    let package = renderers::in_use(Part::PlantUml);
    // Always light: authors choose their colours for white paper.
    let svg = script::draw(Program::PlantUml, &package, &code, Theme::Light)?;
    plantuml_error(&svg).map_or(Ok(svg), Err)
}

/// PlantUML reports mistakes with a picture; this is what it says.
fn plantuml_error(svg: &str) -> Option<String> {
    if !(svg.contains(">PlantUML version ") && svg.contains(">[From ")) {
        return None;
    }
    let tree = roxmltree::Document::parse(svg).ok()?;
    let mut texts = tree.descendants().filter(|n| n.has_tag_name("text"));
    let mut next = |start: &str| texts.next()?.text()?.trim().strip_prefix(start).map(str::to_owned);
    next("PlantUML version ")?;
    let place = next("[From ")?;
    let line = place.rsplit_once("(line ").map(|(_, line)| line.trim_end_matches([')', ']', ' ']));
    let reason = texts.filter(|n| n.attribute("fill") == Some("#FF0000")).filter_map(|n| n.text()).last()?;
    let reason = reason.split("(Assumed diagram type").next().unwrap_or(reason).trim();
    Some(line.map_or_else(|| reason.to_owned(), |line| format!("{reason} (line {line})")))
}

fn math(tex: &str, display: bool, theme: Theme) -> Result<Loaded, String> {
    use crate::style::Ink;
    let ast = crate::formula::parse(tex)?;
    let color = theme.resolve(Ink::Fg);
    let part = |v: u8| f32::from(v) / 255.0;
    let options = ratex_layout::LayoutOptions {
        style: if display { ratex_types::MathStyle::Display } else { ratex_types::MathStyle::Text },
        color: ratex_types::Color { r: part(color.0), g: part(color.1), b: part(color.2), a: 1.0 },
        ..Default::default()
    };
    let layout = ratex_layout::layout(&ast, &options);
    let padding = 2.0;
    let svg = ratex_svg::render_to_svg(
        &ratex_layout::to_display_list(&layout),
        &ratex_svg::SvgOptions {
            font_size: MATH_EM,
            padding,
            stroke_width: 1.5,
            embed_glyphs: true,
            font_dir: String::new(),
        },
    );
    let tree = parse_svg(&svg, None)?;
    // KaTeX sets formulas 1.21 times larger than the surrounding text.
    let em = |units: f64| ((units * MATH_EM + 2.0 * padding) / MATH_EM * 1.21) as f32;
    let natural = Natural {
        w: em(layout.width),
        h: em(layout.height + layout.depth),
        baseline: Some(((layout.height * MATH_EM + padding) / MATH_EM * 1.21) as f32),
        em: true,
        capped: false,
        label: false,
    };
    Ok(Loaded::Vector { tree: Arc::new(tree), svg: svg.into(), natural })
}

/// Rasterise a vector tree at a pixel size, premultiplied.
pub fn rasterize(tree: &usvg::Tree, width: u32, height: u32) -> Option<resvg::tiny_skia::Pixmap> {
    let size = tree.size();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(width.max(1), height.max(1))?;
    let scale = resvg::tiny_skia::Transform::from_scale(
        width as f32 / size.width(),
        height as f32 / size.height(),
    );
    resvg::render(tree, scale, &mut pixmap.as_mut());
    Some(pixmap)
}

/// Encode an item as PNG, vectors at twice their natural size.
pub fn to_png(loaded: &Loaded) -> Result<Vec<u8>, String> {
    let rgba = to_rgba(loaded)?;
    let mut out = std::io::Cursor::new(Vec::new());
    rgba.write_to(&mut out, image::ImageFormat::Png).map_err(|e| e.to_string())?;
    Ok(out.into_inner())
}

pub fn to_rgba(loaded: &Loaded) -> Result<image::RgbaImage, String> {
    match loaded {
        Loaded::Raster { image, .. } => Ok((**image).clone()),
        Loaded::Vector { tree, .. } => {
            let size = tree.size();
            let scale = (8000.0 / size.width().max(size.height())).min(2.0);
            let (w, h) = ((size.width() * scale).ceil() as u32, (size.height() * scale).ceil() as u32);
            let pixmap = rasterize(tree, w, h).ok_or("Image has no size")?;
            let pixels = pixmap.pixels().iter().flat_map(|p| {
                let c = p.demultiply();
                [c.red(), c.green(), c.blue(), c.alpha()]
            });
            image::RgbaImage::from_raw(pixmap.width(), pixmap.height(), pixels.collect())
                .ok_or_else(|| "Image has no size".into())
        }
        Loaded::Pending => Err("The image is still loading".into()),
        Loaded::Failed(message) => Err(message.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formulas_have_a_baseline_and_bad_ones_fail() {
        let good = load(&MediaSource::Math { tex: "x^2".into(), display: false }, Path::new("."), Theme::Light, Drawer::Official);
        let natural = good.natural();
        assert!(natural.em && natural.baseline.unwrap() < natural.h && natural.w > 0.5);
        let bad = load(&MediaSource::Math { tex: r"\nope{x}".into(), display: false }, Path::new("."), Theme::Light, Drawer::Official);
        assert!(matches!(bad, Loaded::Failed(_)));
    }

    #[test]
    fn labels_on_lines_have_the_colour_of_the_page() {
        let source = MediaSource::Mermaid("flowchart LR\n  A -->|yes| B\n".into());
        for theme in [Theme::Light, Theme::Dark, Theme::Print] {
            let crate::style::Rgba(r, g, b, _) = theme.resolve(crate::style::Ink::Bg);
            let page = format!("#{r:02x}{g:02x}{b:02x}");
            for drawer in [Drawer::Official, Drawer::Mmdr] {
                let Loaded::Vector { svg, .. } = load(&source, Path::new("."), theme, drawer) else {
                    panic!("not drawn by {drawer:?}");
                };
                assert!(svg.to_ascii_lowercase().contains(&page), "{drawer:?} without {page}: {svg}");
            }
        }
    }

    #[test]
    fn both_renderers_draw_labels_over_several_lines() {
        let source = MediaSource::Mermaid("flowchart LR\n  A[\"Zone 0\n    raw data\n    logs\"] --> B[Next]\n".into());
        for theme in [Theme::Light, Theme::Dark, Theme::Print] {
            let [official, mmdr] = [Drawer::Official, Drawer::Mmdr].map(|drawer| {
                let Loaded::Vector { svg, .. } = load(&source, Path::new("."), theme, drawer) else {
                    panic!("not drawn by {drawer:?}");
                };
                assert!(["Zone 0", "raw data", "logs", "Next"].iter().all(|t| svg.contains(t)), "{drawer:?}: {svg}");
                svg
            });
            assert_ne!(official, mmdr);
        }
    }

    #[test]
    fn mistakes_in_diagrams_are_explained() {
        let failure = |source: MediaSource| match load(&source, Path::new("."), Theme::Dark, Drawer::Official) {
            Loaded::Failed(message) => message,
            _ => panic!("no failure"),
        };
        let mermaid = failure(MediaSource::Mermaid("flowchart LR\n  A[one (two)] --> B".into()));
        assert!(mermaid.contains("line 2"), "{mermaid}");
        let plantuml = failure(MediaSource::PlantUml("@startuml\nclass A {\n}\nwhat is this\n@enduml".into()));
        assert!(plantuml.contains("Syntax Error?") && plantuml.contains("(line 4)"), "{plantuml}");
        assert!(!plantuml.contains("Assumed"), "{plantuml}");
        let missing = failure(MediaSource::PlantUml("@startuml\n!include https://example.com/a.puml\nA -> B\n@enduml".into()));
        assert!(missing.contains("cannot include"), "{missing}");
    }

    #[test]
    fn plantuml_finds_its_themes_icons_and_pictures() {
        for (code, wanted) in [
            ("@startuml\n!theme cerulean\nA -> B : hello\n@enduml", "hello"),
            ("@startuml\nA -> B : <&heart> hello\n@enduml", "hello"),
            ("@startuml\nA -> B : <:smile:> hello\n@enduml", "hello"),
            ("@startuml\nsprite $s [4x4/16] {\n0FF0\nFFFF\nFFFF\n0FF0\n}\nA -> B : <$s> hello\n@enduml", "data:image/png;base64,"),
        ] {
            let svg = plantuml(code).unwrap_or_else(|e| panic!("{code}: {e}"));
            assert!(svg.contains(wanted), "{code}: {svg}");
            parse_svg(&svg, None).unwrap();
        }
    }

    #[test]
    fn a_switched_diagram_uses_the_other_renderer_until_switched_back() {
        let [one, two] = ["flowchart LR\nA-->B", "flowchart LR\nB-->A"].map(|c| MediaSource::Mermaid(c.into()));
        let mut drawers = Drawers::default();
        let key = |drawers: &Drawers| key(&one, Path::new("."), Theme::Dark, drawers.of(&one));
        let first = key(&drawers);
        drawers.switch(&one);
        assert_eq!((drawers.of(&one), drawers.of(&two)), (Drawer::Mmdr, Drawer::Official));
        assert_ne!(key(&drawers), first);
        drawers.switch(&one);
        assert_eq!(key(&drawers), first);
        assert!(Drawer::prefer("java").is_err());
    }

    #[test]
    fn c4_diagrams_need_no_download() {
        let code = "@startuml\n!include https://raw.githubusercontent.com/plantuml-stdlib/C4-PlantUML/master/C4_Container.puml\nPerson(u, \"Reader\")\nSystem(s, \"Explorer\")\nRel(u, s, \"Opens\")\n@enduml";
        let Loaded::Vector { svg, .. } = load(&MediaSource::PlantUml(code.into()), Path::new("."), Theme::Light, Drawer::Official) else {
            panic!("not drawn");
        };
        assert!(svg.contains("Reader") && svg.contains("Explorer") && svg.contains("Opens"));
    }

    #[test]
    fn secure_addresses_have_root_certificates() {
        // Nothing listens there: the attempt must fail to connect, not for want
        // of certificates.
        let error = download_within("https://127.0.0.1:9/x.png", PICTURE_PATIENCE).unwrap_err();
        assert!(!error.contains("root certs") && !error.contains("WebPki"), "{error}");
    }

    #[test]
    fn photos_are_turned_as_the_camera_was_held() {
        use image::ImageEncoder;
        // Red above blue, to be turned right by 90 degrees.
        let picture = image::RgbImage::from_fn(32, 64, |_, y| if y < 32 { image::Rgb([255, 0, 0]) } else { image::Rgb([0, 0, 255]) });
        let jpeg = |orientation: u8| {
            let mut bytes = Vec::new();
            let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95);
            let exif = [b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".as_slice(), &[orientation, 0, 0, 0, 0, 0, 0]].concat();
            encoder.set_exif_metadata(exif).unwrap();
            encoder.write_image(&picture, 32, 64, image::ExtendedColorType::Rgb8).unwrap();
            match decode(bytes, None).unwrap() {
                Loaded::Raster { image, mime, .. } => (image, mime),
                _ => panic!("not a picture"),
            }
        };
        let (image, mime) = jpeg(1);
        assert_eq!((image.dimensions(), mime), ((32, 64), "image/jpeg"));
        let (image, mime) = jpeg(6);
        assert_eq!((image.dimensions(), mime), ((64, 32), ""));
        assert!(image.get_pixel(60, 16)[0] > 200 && image.get_pixel(4, 16)[2] > 200);
    }

    #[test]
    fn dark_drawings_without_a_background_are_recognised() {
        let svg = |inside: &str| {
            let text = format!("<svg xmlns='http://www.w3.org/2000/svg' width='100' height='100'>{inside}</svg>");
            is_dark_on_clear(&decode(text.into_bytes(), None).unwrap())
        };
        let lines = "<path d='M10 10L90 90M90 10L10 90' stroke='#111' stroke-width='6'/>";
        assert!(svg(lines));
        assert!(!svg(&format!("<rect width='100' height='100' fill='white'/>{lines}")), "it has a background");
        assert!(!svg(&lines.replace("#111", "#eee")), "it is made for dark pages");
        assert!(!svg("<rect x='10' y='10' width='80' height='80' fill='#2a7de1'/>"), "it can be seen");
    }

    #[test]
    fn data_uris_and_files() {
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
        assert!(matches!(load(&MediaSource::Image(png.into()), Path::new("."), Theme::Dark, Drawer::Official), Loaded::Raster { .. }));
        let missing = load(&MediaSource::Image("nope.png".into()), Path::new("/"), Theme::Dark, Drawer::Official);
        assert!(matches!(missing, Loaded::Failed(_)));
        // A picture whose metadata mentions SVG is still a picture.
        let mut bytes = fetch(png, Path::new(".")).unwrap();
        bytes.extend(b"<?xml version=\"1.0\"?><svg \xff");
        assert!(matches!(decode(bytes, None), Ok(Loaded::Raster { .. })));
        assert!(matches!(decode(b"<svg \xff".to_vec(), None), Err(e) if e.contains("UTF-8")));
        assert_eq!(local_path("a%20b.md#x", Path::new("/d")), Some(PathBuf::from("/d/a b.md")));
        assert_eq!(local_path("https://example.com/x", Path::new("/d")), None);
    }
}
