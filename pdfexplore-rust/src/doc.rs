//! An open PDF file: its pages, and where its links lead.
use hayro_syntax::{
    DecryptionError, LoadPdfError, Pdf,
    object::{Array, Dict, MaybeRef, Name, ObjRef, Object, Rect, String as PdfString},
    page::Page,
};
use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::OnceLock,
};

use crate::textlayer::Matrix;

/// A page as shown before zoom and extra rotation: in points, y downwards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageShape {
    pub size: [f64; 2],
    /// From the page's own units.
    pub matrix: Matrix,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Fit {
    /// Go to a point, `None` where it stays as it is, at a zoom if given.
    Point { x: Option<f64>, y: Option<f64>, zoom: Option<f64> },
    Page,
    Width(Option<f64>),
    Height(Option<f64>),
    Area([f64; 4]),
}

/// A place in the document; `page` counts from 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Destination {
    pub page: usize,
    pub fit: Fit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Place(Destination),
    Web(String),
    Next,
    Previous,
    First,
    Last,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// In the page's own units: left, bottom, right, top.
    pub area: [f64; 4],
    pub target: Target,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenError {
    /// A password is needed; `true` if the one given was wrong.
    Password(bool),
    Other(String),
}

pub struct Doc {
    pub pdf: Pdf,
    pub shapes: Vec<PageShape>,
    links: Vec<OnceLock<Vec<Link>>>,
    /// Page numbers by object number, for link destinations.
    numbers: OnceLock<HashMap<ObjRef, usize>>,
}

/// Run a parser that may give up on a broken file by panicking.
pub fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(work)).ok()
}

impl Doc {
    /// Open a PDF file. The file is only read.
    ///
    /// # Errors
    /// A password is needed, or the file cannot be read or understood.
    pub fn open(path: &Path, password: Option<&str>) -> Result<Self, OpenError> {
        let data = std::fs::read(path).map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => OpenError::Other("The PDF file is missing.".into()),
            _ => OpenError::Other(format!("The PDF file cannot be read: {error}")),
        })?;
        Self::read(data, password)
    }

    pub fn read(data: Vec<u8>, password: Option<&str>) -> Result<Self, OpenError> {
        let load = || {
            let pdf = Pdf::new_with_password(data, password.unwrap_or_default())?;
            let shapes: Vec<PageShape> = pdf.pages().iter().map(shape).collect();
            Ok((pdf, shapes))
        };
        let (pdf, shapes) = match guarded(load) {
            Some(Ok(found)) => found,
            Some(Err(LoadPdfError::Decryption(DecryptionError::PasswordProtected))) => {
                return Err(OpenError::Password(password.is_some()));
            }
            Some(Err(LoadPdfError::Decryption(error))) => {
                return Err(OpenError::Other(format!("The PDF file cannot be decrypted: {error}.")));
            }
            Some(Err(LoadPdfError::Invalid)) | None => {
                return Err(OpenError::Other("Invalid or corrupted PDF file.".into()));
            }
        };
        if shapes.is_empty() {
            return Err(OpenError::Other("The PDF file has no pages.".into()));
        }
        let links = shapes.iter().map(|_| OnceLock::new()).collect();
        Ok(Self { pdf, shapes, links, numbers: OnceLock::new() })
    }

    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    pub fn page(&self, index: usize) -> &Page<'_> {
        &self.pdf.pages()[index]
    }

    /// The links of a page, topmost last.
    pub fn links(&self, index: usize) -> &[Link] {
        let read = || guarded(|| self.read_links(self.page(index))).unwrap_or_default();
        self.links[index].get_or_init(read)
    }

    fn read_links(&self, page: &Page<'_>) -> Vec<Link> {
        let Some(annotations) = page.raw().get::<Array>("Annots") else { return Vec::new() };
        let read = |item: Dict| {
            let hidden = item.get::<i32>("F").unwrap_or(0) & (2 | 32) != 0;
            if hidden || &*item.get::<Name>("Subtype")? != b"Link" {
                return None;
            }
            let area = item.get::<Rect>("Rect")?;
            let area = [area.x0.min(area.x1), area.y0.min(area.y1), area.x0.max(area.x1), area.y0.max(area.y1)];
            let target = match item.get::<Dict>("A") {
                Some(action) => self.action(&action),
                None => self.destination(&item.get::<Object>("Dest")?).map(Target::Place),
            };
            Some(Link { area, target: target? })
        };
        annotations.filter_iter::<Dict>().filter_map(read).collect()
    }

    fn action(&self, action: &Dict) -> Option<Target> {
        match &*action.get::<Name>("S")? {
            b"URI" => {
                let bytes = action.get::<PdfString>("URI")?;
                web_address(&pdf_text(bytes.as_bytes())).map(Target::Web)
            }
            b"GoTo" => self.destination(&action.get::<Object>("D")?).map(Target::Place),
            b"Named" => match &*action.get::<Name>("N")? {
                b"NextPage" => Some(Target::Next),
                b"PrevPage" => Some(Target::Previous),
                b"FirstPage" => Some(Target::First),
                b"LastPage" => Some(Target::Last),
                _ => None,
            },
            _ => None,
        }
    }

    fn destination(&self, value: &Object) -> Option<Destination> {
        match value {
            Object::Array(items) => self.explicit(items),
            Object::Name(name) => self.named(name),
            Object::String(name) => self.named(name.as_bytes()),
            Object::Dict(dict) => self.explicit(&dict.get::<Array>("D")?),
            _ => None,
        }
    }

    fn named(&self, name: &[u8]) -> Option<Destination> {
        let explicit = |found: Object| match found {
            Object::Array(items) => self.explicit(&items),
            Object::Dict(dict) => self.explicit(&dict.get::<Array>("D")?),
            _ => None,
        };
        let xref = self.pdf.xref();
        let root = xref.get::<Dict>(xref.root_id())?;
        if let Some(found) = root.get::<Dict>("Dests").and_then(|all| all.get::<Object>(name)) {
            return explicit(found);
        }
        let mut stack = vec![root.get::<Dict>("Names")?.get::<Dict>("Dests")?];
        // A broken tree may contain itself.
        for _ in 0..100_000 {
            let node = stack.pop()?;
            if let Some(names) = node.get::<Array>("Names") {
                let items: Vec<Object> = names.iter::<Object>().collect();
                for pair in items.chunks_exact(2) {
                    if matches!(&pair[0], Object::String(own) if own.as_bytes() == name) {
                        return explicit(pair[1].clone());
                    }
                }
            }
            for child in node.get::<Array>("Kids").iter().flat_map(|kids| kids.filter_iter::<Dict>()) {
                let limits = child.get::<Array>("Limits").map(|l| l.filter_iter::<PdfString>().collect::<Vec<_>>());
                let outside = matches!(limits.as_deref(), Some([low, high])
                    if name < low.as_bytes() || name > high.as_bytes());
                if !outside {
                    stack.push(child);
                }
            }
        }
        None
    }

    fn explicit(&self, items: &Array) -> Option<Destination> {
        let first = items.raw_iter().next()?;
        let page = match first {
            MaybeRef::Ref(id) => *self.page_numbers().get(&id)?,
            MaybeRef::NotRef(Object::Number(number)) => number.as_i64().try_into().ok()?,
            MaybeRef::NotRef(_) => return None,
        };
        if page >= self.len() {
            return None;
        }
        let items: Vec<Object> = items.iter::<Object>().skip(1).collect();
        let number = |i: usize| match items.get(i) {
            Some(Object::Number(n)) => Some(n.as_f64()).filter(|n| n.is_finite()),
            _ => None,
        };
        let Some(Object::Name(kind)) = items.first() else {
            return Some(Destination { page, fit: Fit::Point { x: None, y: None, zoom: None } });
        };
        let fit = match &**kind {
            b"Fit" | b"FitB" => Fit::Page,
            b"FitH" | b"FitBH" => Fit::Width(number(1)),
            b"FitV" | b"FitBV" => Fit::Height(number(1)),
            b"FitR" => Fit::Area([number(1)?, number(2)?, number(3)?, number(4)?]),
            _ => Fit::Point { x: number(1), y: number(2), zoom: number(3).filter(|z| *z > 0.0) },
        };
        Some(Destination { page, fit })
    }

    fn page_numbers(&self) -> &HashMap<ObjRef, usize> {
        self.numbers.get_or_init(|| {
            let id = |(n, page): (usize, &Page<'_>)| {
                let id = page.raw().obj_id()?;
                Some((ObjRef::new(id.obj_number, id.gen_number), n))
            };
            self.pdf.pages().iter().enumerate().filter_map(id).collect()
        })
    }
}

fn shape(page: &Page<'_>) -> PageShape {
    let (width, height) = page.render_dimensions();
    PageShape { size: [width.into(), height.into()], matrix: page.initial_transform(true).as_coeffs() }
}

/// Text in a PDF object: UTF-16 or UTF-8 with a mark, else Latin 1.
fn pdf_text(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(b"\xfe\xff") {
        let units: Vec<u16> = rest.chunks_exact(2).map(|p| u16::from_be_bytes([p[0], p[1]])).collect();
        return String::from_utf16_lossy(&units);
    }
    let rest = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    std::str::from_utf8(rest).map_or_else(|_| rest.iter().map(|b| char::from(*b)).collect(), str::to_owned)
}

/// Addresses that a click may open.
fn web_address(text: &str) -> Option<String> {
    let text = text.trim();
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("www.") {
        return Some(format!("http://{text}"));
    }
    let known = ["http://", "https://", "ftp://", "mailto:", "tel:"];
    known.iter().any(|scheme| lower.starts_with(scheme)).then(|| text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Builder;

    #[test]
    fn links_lead_to_places_and_addresses() {
        let mut pdf = Builder::default();
        for n in 0..4 {
            pdf.page(300.0, 400.0, &format!("BT /F 20 Tf 20 300 Td (Page {n}) Tj ET"));
        }
        pdf.link(0, [10.0, 20.0, 110.0, 40.0], "/A << /S /URI /URI (https://example.org/a?b=1) >>");
        pdf.link(0, [10.0, 60.0, 110.0, 80.0], "/Dest [{page:2} /XYZ null 350 1.5]");
        pdf.link(0, [10.0, 90.0, 110.0, 99.0], "/A << /S /GoTo /D (chapter) >>");
        pdf.link(1, [0.0, 0.0, 9.0, 9.0], "/A << /S /Named /N /LastPage >>");
        pdf.link(1, [0.0, 0.0, 9.0, 9.0], "/A << /S /URI /URI (javascript:alert\\(1\\)) >>");
        pdf.link(1, [0.0, 0.0, 9.0, 9.0], "/Dest [99 /Fit]");
        pdf.name("chapter", "[{page:3} /FitH 200]");
        let doc = Doc::read(pdf.finish(), None).unwrap();
        assert_eq!(doc.len(), 4);
        assert_eq!(doc.shapes[0].size, [300.0, 400.0]);
        let targets: Vec<Target> = doc.links(0).iter().map(|l| l.target.clone()).collect();
        let point = Fit::Point { x: None, y: Some(350.0), zoom: Some(1.5) };
        assert_eq!(targets, [
            Target::Web("https://example.org/a?b=1".into()),
            Target::Place(Destination { page: 2, fit: point }),
            Target::Place(Destination { page: 3, fit: Fit::Width(Some(200.0)) }),
        ]);
        assert_eq!(doc.links(0)[1].area, [10.0, 60.0, 110.0, 80.0]);
        assert_eq!(doc.links(1).iter().map(|l| l.target.clone()).collect::<Vec<_>>(), [Target::Last]);
        assert!(doc.links(2).is_empty());
    }

    #[test]
    fn unreadable_files_are_reported() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.pdf");
        let error = |found: Result<Doc, OpenError>| found.err().unwrap();
        assert_eq!(error(Doc::open(&file, None)), OpenError::Other("The PDF file is missing.".into()));
        for data in [&b""[..], b"hello", b"%PDF-1.4\n%%EOF"] {
            std::fs::write(&file, data).unwrap();
            assert!(matches!(error(Doc::open(&file, None)), OpenError::Other(_)));
        }
    }

    #[test]
    fn addresses() {
        assert_eq!(web_address(" www.example.org ").as_deref(), Some("http://www.example.org"));
        assert_eq!(web_address("MAILTO:a@b.c").as_deref(), Some("MAILTO:a@b.c"));
        for bad in ["file:///etc/passwd", "javascript:x", "a.pdf", ""] {
            assert_eq!(web_address(bad), None);
        }
        assert_eq!(pdf_text(b"\xfe\xff\x00h\x20\xac"), "h\u{20ac}");
        assert_eq!(pdf_text(b"caf\xe9"), "caf\u{e9}");
    }
}
