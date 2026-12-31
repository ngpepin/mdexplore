//! Small PDF files for tests.
use std::fmt::Write;

#[derive(Default)]
pub struct Builder {
    pages: Vec<(f64, f64, String, String)>,
    links: Vec<(usize, [f64; 4], String)>,
    comments: Vec<(usize, String)>,
    names: Vec<(String, String)>,
}

impl Builder {
    /// Add a page of this size, drawn by a content stream that may use font `/F`.
    pub fn page(&mut self, width: f64, height: f64, content: &str) {
        self.pages.push((width, height, content.to_owned(), String::new()));
    }

    /// Add entries to the dictionary of the last page.
    pub fn with(&mut self, entries: &str) {
        self.pages.last_mut().unwrap().3 += entries;
    }

    /// Add a link; `{page:2}` stands for the reference to the third page.
    pub fn link(&mut self, page: usize, area: [f64; 4], action: &str) {
        self.links.push((page, area, action.to_owned()));
    }

    /// Add an annotation without an appearance of its own.
    pub fn comment(&mut self, page: usize, entries: &str) {
        self.comments.push((page, entries.to_owned()));
    }

    pub fn name(&mut self, name: &str, destination: &str) {
        self.names.push((name.to_owned(), destination.to_owned()));
    }

    /// Lines of text from the top of a page down, 14 units apart.
    pub fn lines(&mut self, lines: &[&str]) {
        let mut content = String::from("BT /F 12 Tf 14 TL 50 740 Td");
        for line in lines {
            let _ = write!(content, " ({}) Tj T*", line.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)"));
        }
        self.page(612.0, 792.0, &(content + " ET"));
    }

    pub fn finish(self) -> Vec<u8> {
        // Objects 1 to 3 are the catalog, the page tree and the font.
        let page_id = |n: usize| 4 + 2 * n;
        let resolve = |text: &str| {
            let mut text = text.to_owned();
            for n in 0..self.pages.len() {
                text = text.replace(&format!("{{page:{n}}}"), &format!("{} 0 R", page_id(n)));
            }
            text
        };
        let mut names = self.names.clone();
        names.sort();
        let names: String = names.iter().map(|(name, to)| format!("({name}) {} ", resolve(to))).collect();
        let kids: String = (0..self.pages.len()).map(|n| format!("{} 0 R ", page_id(n))).collect();
        let mut objects = vec![
            format!("<< /Type /Catalog /Pages 2 0 R /Names << /Dests << /Names [{names}] >> >> >>"),
            format!("<< /Type /Pages /Count {} /Kids [{kids}] >>", self.pages.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        ];
        for (n, (width, height, content, extra)) in self.pages.iter().enumerate() {
            let mut links = String::new();
            for (_, [a, b, c, d], action) in self.links.iter().filter(|l| l.0 == n) {
                let _ = write!(links, "<< /Type /Annot /Subtype /Link /Rect [{a} {b} {c} {d}] {} >>", resolve(action));
            }
            for (_, entries) in self.comments.iter().filter(|c| c.0 == n) {
                let _ = write!(links, "<< /Type /Annot {entries} >>");
            }
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Contents {} 0 R \
                 /Resources << /Font << /F 3 0 R >> >> /Annots [{links}] {extra} >>",
                page_id(n) + 1
            ));
            objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
        }
        let mut out = String::from("%PDF-1.7\n");
        let mut places = Vec::new();
        for (n, object) in objects.iter().enumerate() {
            places.push(out.len());
            let _ = write!(out, "{} 0 obj\n{object}\nendobj\n", n + 1);
        }
        let start = out.len();
        let _ = write!(out, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
        for place in places {
            let _ = writeln!(out, "{place:010} 00000 n ");
        }
        let _ = write!(out, "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n", objects.len() + 1);
        out.into_bytes()
    }
}
