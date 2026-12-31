//! Markdown to document tree. Follows the order of operations of the Python
//! renderer so that source lines, saved highlight offsets and special blocks
//! line up between the two applications.
use crate::{
    readiness,
    dil,
    dom::{Data, DocText, Dom, Id, ROOT},
    forms, syntax,
};
use regex::{Captures, Regex};
use sha1::{Digest, Sha1};
use std::{collections::HashMap, ops::Range, sync::LazyLock};

macro_rules! regex {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pattern).expect("valid pattern"));
    };
}

regex!(FENCE, r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$");
regex!(QUOTED, r"^[ \t]{0,3}>");
regex!(NESTED_QUOTE, r"^([ \t]{0,3}>[ \t]?)>([ \t]|$)");
regex!(WRITING_OPEN, r"^[ \t]{0,3}:::writing\{[^{}\r\n]*\}[ \t]*$");
regex!(WRITING_CLOSE, r"^[ \t]{0,3}:::[ \t]*$");
regex!(SVG_OPEN, r"(?i)^[ \t]{0,3}<svg\b");
regex!(SVG_CLOSE, r"(?i)</svg\s*>");
regex!(FILTERED_TAG, r"(?is)</?(?:script|title|textarea|style|xmp|iframe|noembed|noframes|plaintext)\b[^>]*>");
// Titles of ChatGPT cards that were exported without a code fence.
regex!(CARD_TITLE, r"(?im)^([ \t]*)<title\b[^<>]*>([^<]*)</title\s*>");
regex!(CLOSED_TAG, r#"<([A-Za-z][\w:-]*)((?:\s(?:[^<>"']|"[^"]*"|'[^']*')*)?)/>"#);
regex!(DISPLAY_MATH, r"(?s)(?:^|[^\\])\$\$(.+?)[^\\]\$\$|(?s)(?:^|[^\\])\$\$[^\\]\$\$");
regex!(INLINE_MATH, r"(?:^|[^\\\d$])\$[^$\s\n](?:[^$\n]{0,400}?[^$\s\\\n])?\$(?:[^\d$]|$)");
regex!(TILDES, r"\\?~+");
regex!(MEDIA_TOKEN, r"^mdxmedia(\d+)$");

/// What an embedded picture, diagram or formula is made from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MediaSource {
    Image(String),
    Svg(String),
    Mermaid(String),
    PlantUml(String),
    Math { tex: String, display: bool },
}

impl MediaSource {
    /// Stable identity for caches.
    pub fn key(&self) -> String {
        let (kind, text) = match self {
            Self::Image(s) => ("i", s),
            Self::Svg(s) => ("s", s),
            Self::Mermaid(s) => ("m", s),
            Self::PlantUml(s) => ("p", s),
            Self::Math { tex, display } => (if *display { "D" } else { "d" }, tex),
        };
        kind.to_owned() + &hex(&Sha1::digest(text.as_bytes()))
    }

    pub fn is_diagram(&self) -> bool {
        matches!(self, Self::Mermaid(_) | Self::PlantUml(_))
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Clone)]
pub struct Media {
    pub source: MediaSource,
    pub alt: String,
}

/// A parsed document, ready for layout.
pub struct Document {
    pub dom: Dom,
    pub text: DocText,
    pub media: Vec<Media>,
    pub fields: Vec<forms::Field>,
    pub form_error: Option<String>,
    /// Syntax colouring of code text nodes.
    pub code: HashMap<Id, Vec<(Range<usize>, syntax::Token)>>,
    pub total_lines: usize,
    pub source: String,
}

fn split_lines(text: &str) -> Vec<&str> {
    text.split_inclusive('\n').collect()
}

fn body(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

/// Tracks fenced code blocks while scanning lines.
#[derive(Default)]
struct Fences {
    open: Option<(char, usize)>,
}

impl Fences {
    /// True when the line is a fence marker or lies inside a fence.
    fn consumes(&mut self, content: &str) -> bool {
        let captures = FENCE.captures(content);
        if let Some((mark, length)) = self.open {
            if captures.is_some_and(|c| {
                c[1].starts_with(mark) && c[1].len() >= length && c[2].trim().is_empty()
            }) {
                self.open = None;
            }
            return true;
        }
        if let Some(c) = captures {
            self.open = c[1].chars().next().map(|mark| (mark, c[1].len()));
            return true;
        }
        false
    }
}

/// Normalize supported export artifacts without changing source line numbers.
pub fn prepare(source: &str) -> String {
    let lines = split_lines(source);
    let mut out: Vec<String> = lines.iter().map(|s| (*s).to_owned()).collect();
    let mut dollars = Vec::new();
    let mut writing = false;
    let mut user_callout = false;
    let mut fences = Fences::default();
    for (index, line) in lines.iter().enumerate() {
        let mut content = body(line).to_owned();
        let ending = &line[content.len()..];
        let quoted = QUOTED.is_match(&content);
        if user_callout {
            if quoted {
                let rewritten = NESTED_QUOTE.replace(&content, r"${1}\>${2}").into_owned();
                if rewritten != content {
                    out[index] = format!("{rewritten}{ending}");
                    content = rewritten;
                }
            } else {
                user_callout = false;
            }
        }
        if quoted && content.contains("cgpt-user-callout-marker") {
            user_callout = true;
        }
        if fences.consumes(&content) {
            continue;
        }
        if WRITING_OPEN.is_match(&content) {
            out[index] = ending.to_owned();
            writing = true;
        } else if writing && WRITING_CLOSE.is_match(&content) {
            out[index] = ending.to_owned();
            writing = false;
        } else if content.trim() == "$" {
            dollars.push(index);
        }
    }
    // Lone `$` lines are accepted as display-math fences, in pairs only.
    for pair in dollars.chunks_exact(2) {
        for &index in pair {
            let content = body(lines[index]);
            let indent = &content[..content.len() - content.trim_start_matches([' ', '\t']).len()];
            out[index] = format!("{indent}$${}", &lines[index][content.len()..]);
        }
    }
    out.concat()
}

/// Whether the text contains TeX the dollar-math rules would recognise.
pub fn contains_math(text: &str) -> bool {
    text.contains('$') && (DISPLAY_MATH.is_match(text) || INLINE_MATH.is_match(text))
}

/// The looser test the Python app uses to pick its Markdown engine. Text that
/// passes it keeps straight quotes and plain dots, even where it is not TeX.
fn math_hint(text: &str) -> bool {
    if DISPLAY_MATH.is_match(text) {
        return true;
    }
    let bytes = text.as_bytes();
    let digit = |at: usize| text[at..].chars().next().is_some_and(char::is_numeric);
    text.match_indices('$').any(|(at, _)| {
        if text[..at].chars().next_back().is_some_and(|c| c == '\\' || c.is_numeric()) || bytes.get(at + 1) == Some(&b'$') {
            return false;
        }
        let mut before = '$';
        for (count, (offset, c)) in text[at + 1..].char_indices().enumerate() {
            match c {
                '\n' => return false,
                '$' if before != '\\' => return count > 0 && !digit(at + 2 + offset),
                _ if count > 400 => return false,
                _ => before = c,
            }
        }
        false
    })
}

pub fn prepare_plantuml(code: &str) -> String {
    let normalized = code.replace("\r\n", "\n");
    let normalized = normalized.trim_matches('\n');
    if normalized.is_empty() {
        return "@startuml\n@enduml\n".into();
    }
    if normalized.lines().any(|l| l.trim().to_lowercase().starts_with("@start")) {
        format!("{normalized}\n")
    } else {
        format!("@startuml\n{normalized}\n@enduml\n")
    }
}

/// Validate one embedded SVG and give it the attributes a renderer needs.
pub fn sanitize_svg(markup: &str) -> Result<String, String> {
    let source = markup.replace("\r\n", "\n").replace('\r', "\n").trim().to_owned();
    if source.is_empty() {
        return Err("Embedded SVG is empty".into());
    }
    let expanded = dil::expand_dil_svg(&source)
        .or_else(|_| dil::expand_atlas(&source))
        .map_err(|e| format!("Unsupported ChatGPT DIL SVG template: {e}"))?;
    let mut source = dil::normalize_svg_attributes(&expanded);
    if let Some(at) = source.find("<svg") {
        let end = source[at..].find('>').map_or(source.len(), |i| at + i);
        let open = &source[at..end];
        let mut extra = String::new();
        if !open.contains("xmlns=") {
            extra.push_str(" xmlns=\"http://www.w3.org/2000/svg\"");
        }
        if open.contains("xlink:") || source.contains("xlink:href") {
            if !open.contains("xmlns:xlink") {
                extra.push_str(" xmlns:xlink=\"http://www.w3.org/1999/xlink\"");
            }
        }
        if !open.contains("font-family") {
            extra.push_str(" font-family=\"Arial, Helvetica, sans-serif\"");
        }
        source.insert_str(at + 4, &extra);
    }
    let options = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let parsed = roxmltree::Document::parse_with_options(&source, options)
        .map_err(|e| format!("Invalid embedded SVG: {e}"))?;
    if !parsed.root_element().tag_name().name().eq_ignore_ascii_case("svg") {
        return Err("Embedded SVG must have an <svg> root element".into());
    }
    Ok(source)
}

struct Builder {
    media: Vec<Media>,
}

impl Builder {
    fn add(&mut self, source: MediaSource, alt: &str) -> usize {
        self.media.push(Media { source, alt: alt.to_owned() });
        self.media.len() - 1
    }

    fn svg_fence_html(&mut self, code: &str, lines: &str) -> String {
        match sanitize_svg(code) {
            Ok(svg) => {
                let index = self.add(MediaSource::Svg(svg), "Embedded SVG image");
                format!(
                    "<div class=\"mdexplore-fence mdexplore-svg-fence\"{lines}>\
                     <img class=\"mdexplore-embedded-svg\" src=\"mdxmedia{index}\"></div>\n"
                )
            }
            Err(error) => format!(
                "<div class=\"mdexplore-fence mdexplore-svg-error\"{lines}>\
                 <div class=\"mdexplore-svg-error-message\">{}</div>\
                 <pre><code class=\"language-svg\">{}</code></pre></div>\n",
                escape(&error),
                escape(code)
            ),
        }
    }

    /// Replace standalone raw `<svg>` blocks outside code fences.
    fn raw_svg_blocks(&mut self, markdown: &str) -> String {
        let lines = split_lines(markdown);
        let mut out = String::with_capacity(markdown.len());
        let mut fences = Fences::default();
        let mut index = 0;
        while index < lines.len() {
            let content = body(lines[index]);
            if fences.consumes(content) || !SVG_OPEN.is_match(content) {
                out.push_str(lines[index]);
                index += 1;
                continue;
            }
            let Some(end) = (index..lines.len()).find(|i| SVG_CLOSE.is_match(lines[*i])) else {
                out.push_str(lines[index]);
                index += 1;
                continue;
            };
            let svg = lines[index..=end].concat();
            let attrs = format!(" data-md-line-start=\"{index}\" data-md-line-end=\"{}\"", end + 1);
            let html = self.svg_fence_html(svg.trim_matches(['\r', '\n']), &attrs);
            // One HTML line: blank lines inside would end the HTML block.
            out.push_str(&html.trim_end().replace('\n', "&#10;"));
            for line in &lines[index..=end] {
                out.push_str(&line[body(line).len()..]);
            }
            index = end + 1;
        }
        out
    }
}

pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

/// `tex` selects the rules the Python app applies to documents with formulas.
/// It reads those with a parser that leaves quotes, dots and bare addresses
/// alone; saved highlight offsets depend on the same text.
fn options(math: bool, tex: bool) -> comrak::Options<'static> {
    let mut options = comrak::Options::default();
    options.extension.table = true;
    options.extension.strikethrough = true;
    options.extension.tasklist = true;
    options.extension.autolink = true;
    options.extension.math_dollars = math;
    options.extension.math_dollars_block = math;
    options.parse.smart = !tex;
    options.render.sourcepos = true;
    options.render.r#unsafe = true;
    options
}

/// Convert to HTML with two exceptions to the parser's rules: `<<` does not
/// become `«`, and only `~~text~~` is struck through. Home folders in shell
/// prompts and "about" signs would pair up otherwise.
fn to_html(text: &str, options: &comrak::Options<'static>) -> String {
    let chevrons = options.parse.smart && (text.contains("<<") || text.contains(">>"));
    let mut source = std::borrow::Cow::Borrowed(text);
    if chevrons {
        source = source.replace('«', "\u{e0f0}").replace('»', "\u{e0f1}").into();
    }
    // A lone tilde is parsed as another punctuation mark the text does not use.
    let lone = TILDES.find_iter(text).any(|m| m.as_str() == "~");
    let tilde = lone.then(|| "\u{2053}\u{2055}\u{2058}\u{2059}\u{205b}".chars().find(|c| !text.contains(*c))).flatten();
    if let Some(mark) = tilde {
        let hidden = TILDES.replace_all(&source, |c: &Captures| if &c[0] == "~" { mark.to_string() } else { c[0].to_owned() });
        source = hidden.into_owned().into();
    }
    let mut html = comrak::markdown_to_html(&source, options);
    if chevrons {
        html = html.replace('«', "&lt;&lt;").replace('»', "&gt;&gt;").replace('\u{e0f0}', "«").replace('\u{e0f1}', "»");
    }
    if let Some(mark) = tilde {
        let escaped: String = mark.to_string().bytes().map(|b| format!("%{b:02X}")).collect();
        html = html.replace(mark, "~").replace(&escaped, "~");
    }
    html
}

/// Inline Markdown for text inside exported cards.
fn inline(text: &str) -> String {
    let mut options = options(false, false);
    options.render.sourcepos = false;
    let html = to_html(text, &options);
    let html = html.trim();
    html.strip_prefix("<p>").and_then(|h| h.strip_suffix("</p>")).unwrap_or(html).to_owned()
}

/// Parse and prepare one Markdown document.
pub fn parse(source: &str) -> Document {
    parse_with(source, &Default::default())
}

/// Like [`parse`], with the answers given in a readiness questionnaire.
pub fn parse_with(source: &str, answers: &readiness::Answers) -> Document {
    let (fields, form_error) = match forms::parse_fields(source) {
        Ok(fields) => (fields, None),
        Err(error) => (Vec::new(), Some(error)),
    };
    let token = format!("MDFORM{}", hex(&Sha1::digest(source.as_bytes())));
    let mut text = source.to_owned();
    for (index, field) in fields.iter().enumerate().rev() {
        let newlines = source[field.range.clone()].matches('\n').count();
        text.replace_range(
            field.range.clone(),
            &format!("{token}{index}END{}", "\n".repeat(newlines)),
        );
    }
    let mut text = prepare(&text);

    let builder = std::cell::RefCell::new(Builder { media: Vec::new() });
    text = dil::render_atlas_cards(&text, &|svg| builder.borrow_mut().svg_fence_html(svg, ""), &inline);
    text = builder.borrow_mut().raw_svg_blocks(&text);
    text = dil::render_known_dil_widgets(&text);
    text = dil::normalize_dil_markdown(&text);

    let tex = math_hint(&text);
    let html = to_html(&text, &options(contains_math(&text), tex));
    let html = CARD_TITLE.replace_all(&html, "$1<div><strong>$2</strong></div>");
    let html = FILTERED_TAG.replace_all(&html, |c: &Captures| {
        c[0].replace('<', "&lt;").replace('>', "&gt;")
    });
    let mut html = html.into_owned();
    if !fields.is_empty() {
        for (index, field) in fields.iter().enumerate() {
            html = html.replacen(&format!("{token}{index}END"), &field_html(index, field), 1);
        }
    }

    let mut dom = Dom::parse(&close_tags(&html));
    let mut builder = builder.into_inner();
    replace_special_blocks(&mut dom, &mut builder);
    dom.transform_callouts();
    if tex {
        // The parser the Python app uses for these leaves the brackets as text.
        dom.transform_tasks();
    }
    readiness::fill(&mut dom, answers);
    let (code, breaks) = highlight_code(&dom);
    let doc_text = DocText::with_breaks(&dom, &breaks);
    Document {
        dom,
        text: doc_text,
        media: builder.media,
        fields,
        form_error,
        code,
        total_lines: source.matches('\n').count() + 1,
        source: source.to_owned(),
    }
}

/// End tags for `<name/>`. HTML ignores the slash, so that the element would
/// contain the rest of the document.
fn close_tags(html: &str) -> std::borrow::Cow<'_, str> {
    const EMPTY: [&str; 14] = [
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
    ];
    CLOSED_TAG.replace_all(html, |c: &Captures| {
        let (name, attributes) = (&c[1], &c[2]);
        // The slash belongs to an address without quotes: `<a href=x.org/>`.
        let address = attributes.contains('=') && !attributes.ends_with(['"', '\'', '}', ' ', '\n', '\t']);
        if address || EMPTY.contains(&name.to_ascii_lowercase().as_str()) {
            return c[0].to_owned();
        }
        format!("<{name}{attributes}></{name}>")
    })
}

fn field_html(index: usize, field: &forms::Field) -> String {
    match field.kind {
        forms::FieldKind::Check => format!(
            "<label class=\"mdform-region\" data-mdform=\"{index}\"><input type=\"checkbox\"{}> {}</label>",
            if field.value == forms::FieldValue::Check(true) { " checked" } else { "" },
            escape(&field.label)
        ),
        _ => {
            let value = match &field.value {
                forms::FieldValue::Text(value) => value.as_str(),
                forms::FieldValue::Check(_) => "",
            };
            let (shown, empty) =
                if value.is_empty() { (field.placeholder.as_str(), " mdform-empty") } else { (value, "") };
            let block = if field.kind == forms::FieldKind::Text { " mdform-text" } else { "" };
            format!(
                "<button class=\"mdform-region{block}{empty}\" data-mdform=\"{index}\">{}</button>",
                escape(shown)
            )
        }
    }
}

/// What inserting a form field after the text `raw` needs to know, if the
/// selection is inside one paragraph, heading, list item or table cell.
pub fn insertion_selection(doc: &Document, raw: Range<usize>) -> Option<crate::insertion::Selection> {
    let (dom, text) = (&doc.dom, &doc.text);
    let selected = text.raw.get(raw.clone())?.to_owned();
    if selected.trim().is_empty() {
        return None;
    }
    let node_at = |offset: usize| {
        let after = text.nodes.partition_point(|(_, start)| *start <= offset);
        after.checked_sub(1).map(|n| text.nodes[n].0)
    };
    let (first, last) = (node_at(raw.start)?, node_at(raw.end - 1)?);
    let closed = |dom: &Dom, id: Id| dom.has_class(id, "mdform-region") || matches!(dom.tag(id), "pre" | "code");
    if [first, last].iter().any(|id| dom.ancestor(*id, closed).is_some()) {
        return None;
    }
    let cell_of = |id: Id| dom.ancestor(id, |dom, id| matches!(dom.tag(id), "td" | "th"));
    let cell = cell_of(first);
    let is_block = |dom: &Dom, id: Id| matches!(dom.tag(id), "p" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "li");
    let block = cell.or_else(|| dom.ancestor(first, is_block))?;
    if dom.ancestor(last, |_, id| id == block).is_none() || cell_of(last) != cell {
        return None;
    }
    let has_lines = |dom: &Dom, id: Id| dom.source_lines(id).is_some();
    let lines = |id: Id| dom.source_lines(id);
    let tagged = if has_lines(dom, block) { block } else { dom.ancestor(block, has_lines)? };
    let content = dom.text_content(block);
    let start = text.node_start(*dom.text_nodes(block).first()?)?;
    let table = match cell {
        None => None,
        Some(cell) => {
            let table = dom.ancestor(cell, |dom, id| dom.tag(id) == "table")?;
            let row = dom.ancestor(cell, |dom, id| dom.tag(id) == "tr")?;
            let rows: Vec<Id> = dom.elements(table).into_iter().filter(|id| dom.tag(*id) == "tr").collect();
            let cells = dom.nodes[row].children.iter().filter(|id| matches!(dom.tag(**id), "td" | "th"));
            Some(crate::insertion::TableCell {
                start_line: lines(table)?.start as usize,
                row: rows.iter().position(|id| *id == row)?,
                column: cells.into_iter().position(|id| *id == cell)?,
            })
        }
    };
    let lines = lines(tagged)?;
    Some(crate::insertion::Selection {
        occurrence: text.raw[start..raw.start].matches(&selected).count(),
        occurrences: content.matches(&selected).count(),
        text: selected,
        start_line: lines.start as usize,
        end_line: lines.end as usize,
        table,
    })
}

/// Language named by a code element or its parent.
pub fn code_language(dom: &Dom, code: Id) -> Option<String> {
    dom.attr(code, "class")?
        .split_ascii_whitespace()
        .find_map(|c| c.to_ascii_lowercase().strip_prefix("language-").map(str::to_owned))
        .filter(|language| !language.is_empty())
}

fn replace_special_blocks(dom: &mut Dom, builder: &mut Builder) {
    for id in dom.elements(ROOT) {
        // Skip nodes detached by an earlier replacement.
        if dom.ancestor(id, |_, node| node == ROOT).is_none() {
            continue;
        }
        match dom.tag(id) {
            "img" => {
                let src = dom.attr(id, "src").unwrap_or_default().to_owned();
                let index = match MEDIA_TOKEN.captures(&src).and_then(|c| c[1].parse::<usize>().ok()) {
                    Some(index) if index < builder.media.len() => index,
                    _ => {
                        let alt = dom.attr(id, "alt").unwrap_or_default().to_owned();
                        builder.add(MediaSource::Image(src), &alt)
                    }
                };
                dom.set_attr(id, "data-media", index.to_string());
            }
            "svg" => {
                let markup = serialize_svg(dom, id);
                let class = "mdexplore-embedded-svg".to_owned();
                match sanitize_svg(&markup) {
                    Ok(svg) => {
                        let index = builder.add(MediaSource::Svg(svg), "Embedded SVG image");
                        dom.nodes[id].children.clear();
                        dom.nodes[id].data = Data::Element {
                            tag: "img".into(),
                            attrs: vec![
                                ("class".into(), class),
                                ("data-media".into(), index.to_string()),
                            ],
                        };
                    }
                    Err(_) => dom.detach(id),
                }
            }
            "span" | "div" | "code" if dom.attr(id, "data-math-style").is_some() => {
                let display = dom.attr(id, "data-math-style") == Some("display");
                let tex = dom.text_content(id).trim().to_owned();
                if crate::formula::mistaken(&tex, display) {
                    show_source(dom, id, &tex, display);
                    continue;
                }
                make_media(dom, builder, id, MediaSource::Math { tex, display });
            }
            "pre" => {
                let Some(code) = dom.nodes[id].children.iter().copied().find(|c| dom.tag(*c) == "code")
                else {
                    continue;
                };
                let language = code_language(dom, code).unwrap_or_default();
                let text = dom.text_content(code);
                match language.as_str() {
                    "mermaid" => {
                        let source = text.replace("\r\n", "\n").trim_matches('\n').to_owned();
                        make_media(dom, builder, id, MediaSource::Mermaid(source));
                    }
                    "plantuml" | "puml" | "uml" => {
                        let source = MediaSource::PlantUml(prepare_plantuml(&text));
                        make_media(dom, builder, id, source);
                    }
                    "svg" => match sanitize_svg(&text) {
                        Ok(svg) => {
                            make_media(dom, builder, id, MediaSource::Svg(svg));
                        }
                        Err(error) => {
                            let message = dom.append_element(
                                id,
                                "div",
                                vec![("class".into(), "mdexplore-svg-error-message".into())],
                            );
                            dom.append_text(message, format!("{error}\n"));
                            let last = dom.nodes[id].children.pop();
                            dom.nodes[id].children.extend(last.into_iter().rev());
                            dom.nodes[id].children.rotate_right(1);
                        }
                    },
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// Show text between dollar signs that is no formula as it is written. The text
/// of the document stays what it is for a formula, for the sake of offsets.
fn show_source(dom: &mut Dom, id: Id, tex: &str, display: bool) {
    let text = crate::formula::text(tex, display);
    let mut attrs = vec![("data-tex".to_owned(), tex.to_owned())];
    if let Some(lines) = dom.source_lines(id) {
        attrs.push(("data-md-line-start".into(), lines.start.to_string()));
        attrs.push(("data-md-line-end".into(), lines.end.to_string()));
    }
    dom.nodes[id].children.clear();
    dom.append_text(id, text);
    let tag = if display { "mdx-source-block" } else { "mdx-source" };
    dom.nodes[id].data = Data::Element { tag: tag.into(), attrs };
}

fn make_media(dom: &mut Dom, builder: &mut Builder, id: Id, source: MediaSource) {
    let alt = match &source {
        MediaSource::Mermaid(_) => "Mermaid diagram",
        MediaSource::PlantUml(_) => "PlantUML diagram",
        MediaSource::Svg(_) => "Embedded SVG image",
        MediaSource::Math { tex, .. } => tex,
        MediaSource::Image(_) => "",
    }
    .to_owned();
    let lines = dom.source_lines(id);
    let index = builder.add(source, &alt);
    let text = match &builder.media[index].source {
        MediaSource::Math { tex, display } => crate::formula::text(tex, *display),
        _ => String::new(),
    };
    dom.nodes[id].children.clear();
    if !text.is_empty() {
        dom.append_text(id, text);
    }
    let mut attrs = vec![("data-media".to_owned(), index.to_string())];
    if let Some(lines) = lines {
        attrs.push(("data-md-line-start".into(), lines.start.to_string()));
        attrs.push(("data-md-line-end".into(), lines.end.to_string()));
    }
    dom.nodes[id].data = Data::Element { tag: "mdx-media".into(), attrs };
}

fn serialize_svg(dom: &Dom, root: Id) -> String {
    // Iterative so that nesting depth cannot exhaust the stack.
    enum Step {
        Open(Id),
        Close(Id),
    }
    let mut out = String::new();
    let mut stack = vec![Step::Open(root)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Close(id) => {
                out.push_str("</");
                out.push_str(dom.tag(id));
                out.push('>');
            }
            Step::Open(id) => match &dom.nodes[id].data {
                Data::Text(text) => out.push_str(&escape(text)),
                Data::Element { tag, attrs } => {
                    out.push('<');
                    out.push_str(tag);
                    for (key, value) in attrs {
                        if key != "data-sourcepos" {
                            out.push_str(&format!(" {key}=\"{}\"", escape(value)));
                        }
                    }
                    out.push('>');
                    stack.push(Step::Close(id));
                    stack.extend(dom.nodes[id].children.iter().rev().map(|c| Step::Open(*c)));
                }
            },
        }
    }
    out
}

type CodeSpans = HashMap<Id, Vec<(Range<usize>, syntax::Token)>>;

/// Colours of the code blocks, and the line ends at which the Python app's
/// coloured code starts a new text node.
fn highlight_code(dom: &Dom) -> (CodeSpans, HashMap<Id, Vec<usize>>) {
    let (mut colors, mut breaks) = (HashMap::new(), HashMap::new());
    for id in dom.elements(ROOT) {
        if dom.tag(id) != "code" || !dom.nodes[id].parent.is_some_and(|p| dom.tag(p) == "pre") {
            continue;
        }
        let [text] = dom.nodes[id].children[..] else { continue };
        let Some(code) = dom.text(text) else { continue };
        let language = code_language(dom, id);
        let spans = syntax::highlight(language.as_deref(), code);
        breaks.insert(text, syntax::node_breaks(language.as_deref(), code, spans.as_deref()));
        if let Some(spans) = spans {
            colors.insert(text, spans);
        }
    }
    (colors, breaks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_of_cards_are_shown_without_their_tags() {
        let doc = parse("<box gap={1}>\n  <title size=\"md\">One day</title>\n  <caption>Used</caption>\n</box>\n\nThe <title> tag.\n");
        let text = doc.text.preview_text();
        assert!(text.contains("One day") && !text.contains("size=") && !text.contains("</title>"), "{text}");
        assert!(text.contains("The <title> tag."), "{text}");
    }

    #[test]
    fn task_items_keep_their_text() {
        let list = "- [ ] open\n- [x] done\n\n<input type=\"checkbox\" disabled> loose\n";
        assert!(!parse(list).text.raw.contains('['));
        let doc = parse(&format!("{list}\n$$x$$\n"));
        assert!(doc.text.raw.contains("[ ] open") && doc.text.raw.contains("[x] done"), "{}", doc.text.raw);
        assert_eq!(doc.text.raw.matches('[').count(), 2);
    }

    #[test]
    fn documents_with_formulas_follow_the_python_parser() {
        let tex = |source: &str| -> Vec<(String, bool)> {
            let media = parse(source).media.into_iter();
            media.filter_map(|m| match m.source { MediaSource::Math { tex, display } => Some((tex, display)), _ => None }).collect()
        };
        for block in ["$$\nx^2\n$$\n", "$\nx^2\n$\n", "- a\n\n  $$\n  x^2\n  $$\n", "> $$\n> x^2\n> $$\n"] {
            assert_eq!(tex(block), [("x^2".to_owned(), true)], "{block}");
        }
        let doc = parse("$a$ ~one~ and ~~two~~ at www.example.com or a@b.org\n");
        assert_eq!(doc.text.raw.trim(), "a ~one~ and two at www.example.com or a@b.org");
        assert_eq!(doc.dom.elements(ROOT).iter().filter(|id| doc.dom.tag(**id) == "a").count(), 2);
        assert_eq!(doc.dom.elements(ROOT).iter().filter(|id| doc.dom.tag(**id) == "del").count(), 1);
        let plain = parse("me@host:~/a$ cd ~/b and ~~two~~ at www.example.com\n");
        assert_eq!(plain.text.raw.trim(), "me@host:~/a$ cd ~/b and two at www.example.com");
        assert_eq!(plain.dom.elements(ROOT).iter().filter(|id| matches!(plain.dom.tag(**id), "a" | "del")).count(), 2);
    }

    #[test]
    fn saved_offsets_count_code_indentation_by_language() {
        let counted = |source: &str| parse(source).text.preview_text();
        assert_eq!(counted("```yaml\na:\n  b: 1\n```\n"), "a:  b: 1");
        assert_eq!(counted("```python\nif x:\n    y = 1\n```\n"), "if x:y = 1");
        assert_eq!(counted("```\nplain\n  text\n```\n"), "plaintext");
    }

    #[test]
    fn insertion_points_follow_the_selection() {
        let source = "# Plan\n\nCall me and call me *back* soon.\n\n| A | B |\n|---|---|\n| x | y z |\n\n`code` here\n";
        let doc = parse(source);
        let at = |text: &str, nth: usize| {
            let start = doc.text.raw.match_indices(text).nth(nth).unwrap().0;
            insertion_selection(&doc, start..start + text.len())
        };
        let found = at("call me", 0).unwrap();
        assert_eq!((found.start_line, found.end_line, found.occurrence, found.occurrences), (2, 3, 0, 1));
        assert_eq!(at("me", 1).unwrap().occurrence, 1);
        assert!(at("me back", 0).is_some());
        let cell = at("z", 0).unwrap().table.unwrap();
        assert_eq!((cell.start_line, cell.row, cell.column), (4, 1, 1));
        assert!(at("code", 0).is_none());
        assert!(insertion_selection(&doc, 0..doc.text.raw.len()).is_none());
        // The result is accepted by the writer.
        let request = crate::insertion::InsertRequest {
            revision: forms::revision(source),
            kind: crate::insertion::InsertKind::Check,
            label: None,
            new_column: true,
            selection: at("z", 0).unwrap(),
        };
        assert!(crate::insertion::apply_insert(source, &request).unwrap().contains("mdform:check"));
    }

    #[test]
    fn preparation_keeps_line_numbers() {
        let source = ":::writing{x=1}\ntext\n:::\n\n$\na+b\n$\n\n```\n$\n:::writing{y}\n```\n$\n";
        let out = prepare(source);
        assert_eq!(out.matches('\n').count(), source.matches('\n').count());
        assert_eq!(out, "\ntext\n\n\n$$\na+b\n$$\n\n```\n$\n:::writing{y}\n```\n$\n");
        let user = "> [!INFO] <!-- cgpt-user-callout-marker -->\n> > pasted\n\n> > nested\n";
        assert_eq!(prepare(user), "> [!INFO] <!-- cgpt-user-callout-marker -->\n> \\> pasted\n\n> > nested\n");
    }

    #[test]
    fn smart_punctuation_leaves_chevrons() {
        assert_eq!(parse("a << b \"q\" «x» -- c").text.raw.trim(), "a << b “q” «x» – c");
        assert_eq!(parse("$x$ \"q\" -- c").text.raw.trim(), "x \"q\" -- c");
    }

    #[test]
    fn a_tag_that_closes_itself_contains_nothing() {
        let doc = parse("<card>\n\n<icon name=\"a > b\" />\n\nOne <a name='x'/>two<br/>three\n\n</card>\n\nAfter\n");
        for id in doc.dom.elements(ROOT) {
            let text = doc.dom.text_content(id);
            match doc.dom.tag(id) {
                "icon" | "a" => assert_eq!(text, ""),
                "card" => assert!(text.contains("three") && !text.contains("After"), "{text}"),
                _ => {}
            }
        }
        assert_eq!(close_tags("<a href=x.org/>x</a> <br/> <P/>"), "<a href=x.org/>x</a> <br/> <P></P>");
    }

    #[test]
    fn prices_are_not_math() {
        assert!(!contains_math("Costs $12 and $15 today"));
        assert!(!contains_math("From US$5 to $9."));
        assert!(contains_math("Let $x + y$ be"));
        assert!(contains_math("$$\nE=mc^2\n$$"));
        assert!(!contains_math(r"escaped \$x$ no"));
        assert!(math_hint("cp $T $B") && !math_hint("Costs $12 and $15 today") && !math_hint("a $b"));
    }

    #[test]
    fn special_blocks_become_media_with_lines() {
        let doc = parse("# T\n\n```mermaid\ngraph TD; A-->B\n```\n\n```puml\nA -> B\n```\n\n<svg viewBox=\"0 0 4 4\">\n<rect width=\"4\" height=\"4\"/>\n</svg>\n\n![a](b.png)\n");
        let kinds: Vec<_> = doc.media.iter().map(|m| m.source.clone()).collect();
        assert!(kinds.contains(&MediaSource::Mermaid("graph TD; A-->B".into())));
        assert!(kinds.contains(&MediaSource::PlantUml("@startuml\nA -> B\n@enduml\n".into())));
        assert!(kinds.contains(&MediaSource::Image("b.png".into())));
        assert_eq!(kinds.len(), 4);
        let mermaid = doc.dom.elements(ROOT).into_iter().find(|i| doc.dom.tag(*i) == "mdx-media").unwrap();
        assert_eq!(doc.dom.source_lines(mermaid), Some(2..5));
    }

    #[test]
    fn scripts_are_shown_as_text() {
        let doc = parse("before\n\n<script>alert('x')</script>\n\nafter\n");
        assert!(doc.text.raw.contains("<script>alert('x')</script>"));
        assert!(doc.dom.elements(ROOT).iter().all(|i| doc.dom.tag(*i) != "script"));
    }
}
