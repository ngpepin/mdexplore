//! A compact HTML tree. The rendered document, saved highlight offsets and
//! source-line mapping all refer to this tree, so it keeps text exactly as
//! the HTML parser produced it.
use html5ever::{
    LocalName, QualName, local_name, ns, parse_fragment, tendril::TendrilSink,
    tree_builder::TreeBuilderOpts,
};
use markup5ever_rcdom::{Handle, NodeData, RcDom};
use std::ops::Range;

pub type Id = usize;

#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    Element { tag: String, attrs: Vec<(String, String)> },
    Text(String),
}

#[derive(Debug, Clone)]
pub struct Node {
    pub parent: Option<Id>,
    pub children: Vec<Id>,
    pub data: Data,
}

#[derive(Debug, Clone)]
pub struct Dom {
    pub nodes: Vec<Node>,
}

pub const ROOT: Id = 0;
/// Deeper nesting than this is flattened, so hostile input cannot exhaust the stack.
const MAX_DEPTH: usize = 180;

impl Dom {
    pub fn parse(html: &str) -> Self {
        let parser = parse_fragment(
            RcDom::default(),
            html5ever::ParseOpts {
                tree_builder: TreeBuilderOpts { scripting_enabled: false, ..Default::default() },
                ..Default::default()
            },
            QualName::new(None, ns!(html), local_name!("div")),
            Vec::new(),
            false,
        );
        let rc = parser.one(html);
        let mut dom = Dom {
            nodes: vec![Node {
                parent: None,
                children: Vec::new(),
                data: Data::Element { tag: "main".into(), attrs: Vec::new() },
            }],
        };
        // The fragment parser wraps its result in one synthetic <html> element.
        // Import iteratively: the input controls the nesting depth.
        let mut stack: Vec<(Handle, Id, usize)> = Vec::new();
        for child in rc.document.children.borrow().iter().rev() {
            match &child.data {
                NodeData::Element { name, .. } if name.local == LocalName::from("html") => {
                    let inner = child.children.borrow();
                    stack.extend(inner.iter().rev().map(|c| (c.clone(), ROOT, 0)));
                }
                _ => stack.push((child.clone(), ROOT, 0)),
            }
        }
        while let Some((handle, parent, depth)) = stack.pop() {
            match &handle.data {
                NodeData::Text { contents } => {
                    let text = contents.borrow().to_string();
                    dom.append_text(parent, text);
                }
                NodeData::Element { name, attrs, .. } => {
                    let target = if depth < MAX_DEPTH {
                        let attrs = attrs
                            .borrow()
                            .iter()
                            .map(|a| (a.name.local.to_string(), a.value.to_string()))
                            .collect();
                        dom.append_element(parent, &name.local, attrs)
                    } else {
                        parent
                    };
                    let children = handle.children.borrow();
                    stack.extend(children.iter().rev().map(|c| (c.clone(), target, depth + 1)));
                }
                _ => {}
            }
        }
        dom
    }

    pub fn append_element(&mut self, parent: Id, tag: &str, attrs: Vec<(String, String)>) -> Id {
        let id = self.nodes.len();
        self.nodes.push(Node {
            parent: Some(parent),
            children: Vec::new(),
            data: Data::Element { tag: tag.to_ascii_lowercase(), attrs },
        });
        self.nodes[parent].children.push(id);
        id
    }

    pub fn append_text(&mut self, parent: Id, text: String) -> Id {
        let id = self.nodes.len();
        self.nodes.push(Node { parent: Some(parent), children: Vec::new(), data: Data::Text(text) });
        self.nodes[parent].children.push(id);
        id
    }

    pub fn tag(&self, id: Id) -> &str {
        match &self.nodes[id].data {
            Data::Element { tag, .. } => tag,
            Data::Text(_) => "",
        }
    }

    pub fn text(&self, id: Id) -> Option<&str> {
        match &self.nodes[id].data {
            Data::Text(text) => Some(text),
            Data::Element { .. } => None,
        }
    }

    pub fn attr(&self, id: Id, name: &str) -> Option<&str> {
        match &self.nodes[id].data {
            Data::Element { attrs, .. } => {
                attrs.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
            }
            Data::Text(_) => None,
        }
    }

    pub fn set_attr(&mut self, id: Id, name: &str, value: impl Into<String>) {
        if let Data::Element { attrs, .. } = &mut self.nodes[id].data {
            let value = value.into();
            match attrs.iter_mut().find(|(key, _)| key == name) {
                Some(entry) => entry.1 = value,
                None => attrs.push((name.to_owned(), value)),
            }
        }
    }

    pub fn has_class(&self, id: Id, class: &str) -> bool {
        self.attr(id, "class").is_some_and(|v| v.split_ascii_whitespace().any(|c| c == class))
    }

    /// Text of a subtree, like the DOM `textContent` property.
    pub fn text_content(&self, id: Id) -> String {
        let mut out = String::new();
        for node in self.text_nodes(id) {
            out.push_str(self.text(node).unwrap_or_default());
        }
        out
    }

    /// Text nodes below `id` in document order.
    pub fn text_nodes(&self, id: Id) -> Vec<Id> {
        let mut out = Vec::new();
        let mut stack = vec![id];
        while let Some(node) = stack.pop() {
            match &self.nodes[node].data {
                Data::Text(_) => out.push(node),
                Data::Element { .. } => stack.extend(self.nodes[node].children.iter().rev()),
            }
        }
        out
    }

    /// All elements below `id` (excluding it) in document order.
    pub fn elements(&self, id: Id) -> Vec<Id> {
        let mut out = Vec::new();
        let mut stack: Vec<Id> = self.nodes[id].children.iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            if matches!(self.nodes[node].data, Data::Element { .. }) {
                out.push(node);
                stack.extend(self.nodes[node].children.iter().rev());
            }
        }
        out
    }

    pub fn detach(&mut self, id: Id) {
        if let Some(parent) = self.nodes[id].parent.take() {
            self.nodes[parent].children.retain(|child| *child != id);
        }
    }

    pub fn ancestor(&self, mut id: Id, matches: impl Fn(&Self, Id) -> bool) -> Option<Id> {
        loop {
            if matches(self, id) {
                return Some(id);
            }
            id = self.nodes[id].parent?;
        }
    }

    /// Zero-based source lines `[start, end)` recorded for one block element.
    pub fn source_lines(&self, id: Id) -> Option<Range<u32>> {
        if let (Some(start), Some(end)) =
            (self.attr(id, "data-md-line-start"), self.attr(id, "data-md-line-end"))
        {
            return Some(start.parse().ok()?..end.parse().ok()?);
        }
        let (start, end) = self.attr(id, "data-sourcepos")?.split_once('-')?;
        let start: u32 = start.split(':').next()?.parse().ok()?;
        let end: u32 = end.split(':').next()?.parse().ok()?;
        Some(start.saturating_sub(1)..end.max(start))
    }

    /// Keep the `[x]` of task list items in the document text, where saved
    /// highlight positions count it, and mark it to be drawn as a check box.
    pub fn transform_tasks(&mut self) {
        for id in self.elements(ROOT) {
            let Some(parent) = self.nodes[id].parent else { continue };
            let task = self.tag(id) == "input"
                && self.attr(id, "type") == Some("checkbox")
                && self.attr(id, "disabled").is_some()
                && self.nodes[parent].children.first() == Some(&id)
                && self.ancestor(parent, |dom, id| dom.tag(id) == "li").is_some();
            if task {
                let checked = self.attr(id, "checked").is_some();
                let attrs = vec![("data-checked".to_owned(), u8::from(checked).to_string())];
                self.nodes[id].data = Data::Element { tag: "mdx-task".into(), attrs };
                self.append_text(id, if checked { "[x]" } else { "[ ]" }.into());
            }
        }
    }

    /// Turn `> [!NOTE]` blockquotes into callout elements.
    pub fn transform_callouts(&mut self) {
        let quotes: Vec<Id> =
            self.elements(ROOT).into_iter().filter(|id| self.tag(*id) == "blockquote").collect();
        for quote in quotes {
            self.transform_callout(quote);
        }
    }

    fn transform_callout(&mut self, quote: Id) -> Option<()> {
        let first = *self.nodes[quote]
            .children
            .iter()
            .find(|id| matches!(self.nodes[**id].data, Data::Element { .. }))?;
        let text = self.text_content(first);
        let first_line = text.split('\n').next().unwrap_or_default().trim();
        let (raw_kind, rest) = first_line.strip_prefix("[!")?.split_once(']')?;
        if raw_kind.is_empty()
            || !raw_kind.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return None;
        }
        let rest = rest.trim_start();
        let after_fold = rest.strip_prefix(['+', '-']).unwrap_or(rest);
        // A title must be separated from the marker (or its fold sign) by a space.
        let spaced = after_fold.is_empty()
            || after_fold.starts_with(char::is_whitespace)
            || (after_fold.len() == rest.len() && first_line.contains("] "));
        if !spaced {
            return None;
        }
        let custom = after_fold.trim().to_owned();
        let kind = raw_kind.to_ascii_lowercase();
        let style = match kind.as_str() {
            "tip" | "important" | "warning" | "caution" => kind.as_str(),
            _ => "note",
        };
        let title = if custom.is_empty() {
            let mut chars = kind.chars();
            chars.next().map(|c| c.to_ascii_uppercase().to_string() + chars.as_str()).unwrap_or_default()
        } else {
            custom
        };
        let icon = match style {
            "tip" => "+",
            "important" | "warning" | "caution" => "!",
            _ => "i",
        };

        // Remove the marker line only, keeping inline markup of the body.
        let mut remove = text.find('\n').map_or(text.len(), |i| i + 1);
        for node in self.text_nodes(first) {
            if remove == 0 {
                break;
            }
            if let Data::Text(value) = &mut self.nodes[node].data {
                if value.len() <= remove {
                    remove -= value.len();
                    value.clear();
                } else {
                    value.drain(..remove);
                    remove = 0;
                }
            }
        }
        while let Some(child) = self.nodes[first].children.first().copied() {
            let blank = self.text(child).is_some_and(|t| t.trim().is_empty());
            if blank || self.tag(child) == "br" {
                self.detach(child);
            } else {
                break;
            }
        }
        let has_elements = self.nodes[first].children.iter().any(|c| self.text(*c).is_none());
        if !has_elements && self.text_content(first).trim().is_empty() {
            self.detach(first);
        }

        let children = std::mem::take(&mut self.nodes[quote].children);
        if let Data::Element { tag, attrs } = &mut self.nodes[quote].data {
            *tag = "div".into();
            attrs.retain(|(key, _)| key != "class");
            attrs.push(("class".into(), format!("mdexplore-callout mdexplore-callout-{style}")));
        }
        let class = |name: &str| vec![("class".to_owned(), name.to_owned())];
        let header = self.append_element(quote, "div", class("mdexplore-callout-title"));
        let icon_node = self.append_element(header, "span", class("mdexplore-callout-icon"));
        self.append_text(icon_node, icon.to_owned());
        let label = self.append_element(header, "span", class("mdexplore-callout-title-text"));
        self.append_text(label, title);
        let body = self.append_element(quote, "div", class("mdexplore-callout-content"));
        for child in children {
            self.nodes[child].parent = Some(body);
            self.nodes[body].children.push(child);
        }
        Some(())
    }
}

/// One run of text produced by splitting on whitespace the way saved
/// highlight offsets are counted. The line ends listed in `breaks` are kept
/// apart from the white space around them.
fn pieces<'a>(text: &'a str, breaks: &'a [usize]) -> impl Iterator<Item = (Range<usize>, bool)> + 'a {
    let mut pos = 0;
    std::iter::from_fn(move || {
        let rest = &text[pos..];
        let first = rest.chars().next()?;
        let space = js_space(first);
        let mut len = rest.find(|c| js_space(c) != space).unwrap_or(rest.len());
        let start = pos;
        if space && !breaks.is_empty() {
            let next = breaks[breaks.partition_point(|at| *at < start)..].first().copied();
            if let Some(at) = next.filter(|at| *at < start + len) {
                len = (at - start).max(1);
            }
        }
        pos += len;
        let countable = !space || !rest[..len].contains(['\r', '\n', '\t']);
        Some((start..pos, countable))
    })
}

/// JavaScript's `\s` class.
pub fn js_space(c: char) -> bool {
    matches!(c, '\u{9}'..='\u{d}' | ' ' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}')
}

/// Document text in reading order, addressable three ways: as byte offsets
/// into `raw` (used internally), as DOM nodes, and as the UTF-16 "preview
/// offsets" stored in highlight and note sidecars.
#[derive(Debug, Clone, Default)]
pub struct DocText {
    pub raw: String,
    /// `(node, start of its text in raw)`, ascending.
    pub nodes: Vec<(Id, usize)>,
    /// `(raw range, first preview offset)` of each countable run, ascending.
    runs: Vec<(Range<usize>, usize)>,
    pub preview_len: usize,
}

impl DocText {
    #[cfg(test)]
    pub fn new(dom: &Dom) -> Self {
        Self::with_breaks(dom, &Default::default())
    }

    /// `breaks` lists, for text nodes that are several nodes in the Python app,
    /// the line ends standing alone there.
    pub fn with_breaks(dom: &Dom, breaks: &std::collections::HashMap<Id, Vec<usize>>) -> Self {
        let mut out = DocText::default();
        for node in dom.text_nodes(ROOT) {
            let text = dom.text(node).unwrap_or_default();
            let base = out.raw.len();
            out.nodes.push((node, base));
            out.raw.push_str(text);
            for (range, countable) in pieces(text, breaks.get(&node).map_or(&[], Vec::as_slice)) {
                if countable {
                    let units = text[range.clone()].encode_utf16().count();
                    let raw = base + range.start..base + range.end;
                    match out.runs.last_mut() {
                        Some((last, _)) if last.end == raw.start => last.end = raw.end,
                        _ => out.runs.push((raw, out.preview_len)),
                    }
                    out.preview_len += units;
                }
            }
        }
        out
    }

    /// Preview offset of a raw byte position; positions inside uncounted
    /// whitespace map to the end of the preceding run.
    pub fn raw_to_preview(&self, raw: usize) -> usize {
        let index = self.runs.partition_point(|(range, _)| range.start <= raw);
        if index == 0 {
            return 0;
        }
        let (range, first) = &self.runs[index - 1];
        let mut end = raw.min(range.end);
        while !self.raw.is_char_boundary(end) {
            end -= 1;
        }
        first + self.raw[range.start..end].encode_utf16().count()
    }

    /// Raw byte range covered by a preview range.
    pub fn preview_to_raw(&self, range: Range<usize>) -> Range<usize> {
        let start = self.preview_position(range.start, false);
        let end = self.preview_position(range.end, true);
        start..end.max(start)
    }

    fn preview_position(&self, offset: usize, end: bool) -> usize {
        // An end offset on a run boundary belongs to the earlier run.
        let index = self.runs.partition_point(|(_, first)| {
            if end { *first < offset } else { *first <= offset }
        });
        if index == 0 {
            return self.runs.first().map_or(0, |(range, _)| range.start);
        }
        let (range, first) = &self.runs[index - 1];
        let mut units = offset - first;
        for (at, c) in self.raw[range.clone()].char_indices() {
            if units == 0 {
                return range.start + at;
            }
            units = units.saturating_sub(c.len_utf16());
        }
        range.end
    }

    /// The countable text only: the string that preview offsets index.
    pub fn preview_text(&self) -> String {
        self.runs.iter().map(|(range, _)| &self.raw[range.clone()]).collect()
    }

    /// Preview offsets where the text of another paragraph, list item, table
    /// cell and so on starts.
    pub fn block_starts(&self, dom: &Dom) -> Vec<usize> {
        let block = |node: Id| {
            dom.ancestor(node, |dom, id| {
                matches!(
                    dom.tag(id),
                    "p" | "li" | "td" | "th" | "pre" | "div" | "blockquote" | "summary" | "dt" | "dd" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                )
            })
        };
        let mut last = None;
        let mut starts = Vec::new();
        for (node, start) in &self.nodes {
            let here = block(*node);
            if last != Some(here) {
                starts.push(self.raw_to_preview(*start));
                last = Some(here);
            }
        }
        starts.dedup();
        starts
    }

    pub fn node_start(&self, node: Id) -> Option<usize> {
        self.nodes.iter().find(|(id, _)| *id == node).map(|(_, start)| *start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_offsets_skip_line_breaks_and_count_utf16() {
        let dom = Dom::parse("<p>a b\n  c</p>\n<p>\u{1F600}x\ty</p>");
        let text = DocText::new(&dom);
        assert_eq!(text.raw, "a b\n  c\n\u{1F600}x\ty");
        assert_eq!(text.preview_text(), "a bc\u{1F600}xy");
        assert_eq!(text.preview_len, 4 + 2 + 2);
        for (index, _) in text.raw.char_indices() {
            let preview = text.raw_to_preview(index);
            assert!(preview <= text.preview_len);
        }
        let raw = text.preview_to_raw(3..6);
        assert_eq!(&text.raw[raw], "c\n\u{1F600}");
        assert_eq!(&text.raw[text.preview_to_raw(0..3)], "a b");
        assert_eq!(&text.raw[text.preview_to_raw(6..8)], "x\ty");
    }

    #[test]
    fn callouts_follow_browser_rules() {
        let mut dom = Dom::parse(
            "<blockquote data-sourcepos=\"1:1-3:4\"><p>[!INFO] My <b>title</b>\nBody <i>x</i></p></blockquote>\
             <blockquote><p>[!warning]</p><p>B</p></blockquote><blockquote><p>plain</p></blockquote>",
        );
        dom.transform_callouts();
        let callouts: Vec<Id> =
            dom.elements(ROOT).into_iter().filter(|i| dom.has_class(*i, "mdexplore-callout")).collect();
        assert_eq!(callouts.len(), 2);
        assert_eq!(dom.text_content(callouts[0]), "iMy titleBody x");
        assert!(dom.has_class(callouts[0], "mdexplore-callout-note"));
        assert_eq!(dom.source_lines(callouts[0]), Some(0..3));
        assert_eq!(dom.text_content(callouts[1]), "!WarningB");
        assert_eq!(dom.elements(ROOT).iter().filter(|i| dom.tag(**i) == "blockquote").count(), 1);
    }

    #[test]
    fn deep_nesting_is_bounded() {
        let html = "<div>".repeat(20_000) + "x";
        let dom = Dom::parse(&html);
        assert_eq!(dom.text_content(ROOT), "x");
    }
}
