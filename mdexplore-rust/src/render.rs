use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd, html};
pub fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn safe_destination(destination: &str, image: bool) -> bool {
    let value = destination.trim();
    match url::Url::parse(value) {
        Ok(parsed) => match parsed.scheme() {
            "http" | "https" | "file" => true,
            "mailto" => !image,
            "data" => image && value.to_ascii_lowercase().starts_with("data:image/"),
            _ => false,
        },
        Err(_) => !value.contains(':') || value.starts_with("./") || value.starts_with("../"),
    }
}

pub fn render(source: &str, title: &str) -> String {
    let options = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_FOOTNOTES
        | Options::ENABLE_MATH
        | Options::ENABLE_GFM;
    let mut events = Vec::new();
    let mut parser = Parser::new_ext(source, options).into_offset_iter();
    while let Some((event, range)) = parser.next() {
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Fenced(ref lang)))
                if lang.as_ref() == "mermaid" =>
            {
                let mut code = String::new();
                for (item, _) in parser.by_ref() {
                    if item == Event::End(TagEnd::CodeBlock) {
                        break;
                    }
                    if let Event::Text(text) = item {
                        code.push_str(&text);
                    }
                }
                let line = source[..range.start]
                    .bytes()
                    .filter(|b| *b == b'\n')
                    .count();
                events.push(Event::Html(
                    format!(
                        "<pre class=\"mermaid\" data-source-line=\"{line}\">{}</pre>",
                        escape(&code)
                    )
                    .into(),
                ));
            }
            Event::InlineMath(text) => {
                events.push(Event::Html(
                    format!("<span class=\"math\">\\({}\\)</span>", escape(&text)).into(),
                ));
            }
            Event::DisplayMath(text) => {
                events.push(Event::Html(
                    format!("<div class=\"math\">\\[{}\\]</div>", escape(&text)).into(),
                ));
            }
            Event::Html(text) | Event::InlineHtml(text) => events.push(Event::Text(text)),
            Event::Start(Tag::Link {
                link_type,
                dest_url,
                title,
                id,
            }) => {
                let dest_url = if safe_destination(&dest_url, false) {
                    dest_url
                } else {
                    "#".into()
                };
                events.push(Event::Start(Tag::Link {
                    link_type,
                    dest_url,
                    title,
                    id,
                }));
            }
            Event::Start(Tag::Image {
                link_type,
                dest_url,
                title,
                id,
            }) => {
                let dest_url = if safe_destination(&dest_url, true) {
                    dest_url
                } else {
                    "".into()
                };
                events.push(Event::Start(Tag::Image {
                    link_type,
                    dest_url,
                    title,
                    id,
                }));
            }
            other => events.push(other),
        }
    }
    let mut body = String::new();
    html::push_html(&mut body, events.into_iter());
    let document = format!(
        r#"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file: data: https: http:; style-src 'unsafe-inline' file:; script-src 'none'; font-src file: data:;"><title>{}</title><style>html{{color-scheme:light dark}}body{{font:16px/1.55 'Noto Sans',sans-serif;margin:0}}main{{max-width:980px;margin:auto;padding:24px 28px 64px}}img,svg{{max-width:100%;height:auto}}pre{{overflow:auto;padding:12px;background:rgba(128,128,128,.12);border-radius:6px}}code{{font-family:monospace}}table{{border-collapse:collapse}}td,th{{border:1px solid #888;padding:6px 10px}}blockquote{{border-left:4px solid #789;padding-left:14px}}a{{color:#528dd0}}@media print{{html{{color-scheme:light}}body{{color:#111;background:white}}main{{max-width:none;padding:0}}}}</style></head><body><main>{}</main></body></html>"#,
        escape(title),
        body
    );
    document
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn markdown_and_untrusted_html() {
        let result = render("# Title\n\n**bold**\n\n<script>alert(1)</script>", "A & B");
        assert!(result.contains("<h1>Title</h1>"));
        assert!(result.contains("<strong>bold</strong>"));
        assert!(!result.contains("<script>alert(1)</script>"));
    }
    #[test]
    fn unsafe_link_is_neutralized() {
        let result = render(
            "[unsafe](javascript:alert%281%29) [safe](./other.md)",
            "Links",
        );
        assert!(!result.contains("href=\"javascript:"));
        assert!(result.contains("href=\"./other.md\""));
    }
}
