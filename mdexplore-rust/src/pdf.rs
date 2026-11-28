//! Basic paginated text export, implemented without a browser or external PDF process.
use pdf_writer::{Content, Finish, Name, Pdf, Rect, Ref, Str};
use pulldown_cmark::{Event, Options, Parser};
use std::{
    io::{self, Write},
    path::Path,
};

pub fn render(source: &str) -> Vec<u8> {
    let mut plain = String::new();
    for event in Parser::new_ext(source, Options::all()) {
        match event {
            Event::Text(t) | Event::Code(t) | Event::InlineMath(t) | Event::DisplayMath(t) => {
                plain.push_str(&t)
            }
            Event::SoftBreak | Event::HardBreak | Event::End(_) => plain.push('\n'),
            _ => {}
        }
    }
    let mut lines = Vec::new();
    for line in plain.lines() {
        let chars: Vec<_> = line
            .chars()
            .map(|c| {
                if c.is_ascii() && !c.is_ascii_control() {
                    c
                } else if c == '\t' {
                    ' '
                } else {
                    '?'
                }
            })
            .collect();
        if chars.is_empty() {
            lines.push(String::new());
        } else {
            for chunk in chars.chunks(88) {
                lines.push(chunk.iter().collect::<String>());
            }
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    let mut pdf = Pdf::new();
    let catalog = Ref::new(1);
    let tree = Ref::new(2);
    let font = Ref::new(3);
    let pages = lines.chunks(48).collect::<Vec<_>>();
    pdf.catalog(catalog).pages(tree);
    pdf.pages(tree)
        .kids((0..pages.len()).map(|i| Ref::new(4 + i as i32 * 2)))
        .count(pages.len() as i32);
    pdf.type1_font(font).base_font(Name(b"Courier"));
    for (i, lines) in pages.iter().enumerate() {
        let page_id = Ref::new(4 + i as i32 * 2);
        let stream_id = Ref::new(5 + i as i32 * 2);
        let mut page = pdf.page(page_id);
        page.media_box(Rect::new(0.0, 0.0, 595.0, 842.0));
        page.parent(tree);
        page.contents(stream_id);
        page.resources().fonts().pair(Name(b"F1"), font);
        page.finish();
        let mut content = Content::new();
        content.begin_text();
        content.set_font(Name(b"F1"), 10.0);
        content.next_line(32.0, 800.0);
        for line in *lines {
            content.show(Str(line.as_bytes()));
            content.next_line(0.0, -15.0);
        }
        content.end_text();
        content.begin_text();
        content.set_font(Name(b"F1"), 9.0);
        content.next_line(260.0, 24.0);
        let footer = format!("{} / {}", i + 1, pages.len());
        content.show(Str(footer.as_bytes()));
        content.end_text();
        pdf.stream(stream_id, &content.finish());
    }
    pdf.finish()
}
pub fn save(source: &str, path: &Path) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::other("Missing parent"))?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(&render(source))?;
    file.as_file().sync_all()?;
    file.persist_noclobber(path).map_err(|e| e.error)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn export_is_paginated_and_non_overwriting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.pdf");
        let source = "Hello world\n\n".repeat(100);
        save(&source, &path).unwrap();
        let data = std::fs::read(&path).unwrap();
        assert!(data.starts_with(b"%PDF-"));
        assert!(data.windows(11).any(|w| w == b"Hello world"));
        assert!(save("replacement", &path).is_err());
        assert_eq!(std::fs::read(path).unwrap(), data);
    }
}
