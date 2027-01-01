//! The text of a page as people type it when they search: ligatures are
//! spelled out and lines are separated by spaces.
use crate::textlayer::PageText;
use std::ops::Range;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Default)]
pub struct SearchText {
    pub text: String,
    /// For each byte of the text, the units of the page it comes from.
    places: Vec<[u32; 2]>,
}

/// Characters that pdf.js spells out, too: ligatures, Arabic presentation
/// forms, special spaces and a few signs.
fn has_plain_form(c: char) -> bool {
    matches!(c,
        '\u{a0}' | '\u{b5}' | '\u{37e}' | '\u{eb3}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{2126}'
        | '\u{fb00}'..='\u{fdfb}' | '\u{fe70}'..='\u{fefc}')
}

impl SearchText {
    pub fn new(page: &PageText) -> Self {
        let mut out = Self::default();
        out.text.reserve(page.units.len() + page.runs.len());
        let mut line_ends = page.runs.iter().filter(|r| r.ends_line).map(|r| r.end).peekable();
        let mut at = 0;
        for c in char::decode_utf16(page.units.iter().copied()) {
            while line_ends.next_if(|end| *end <= at).is_some() {
                out.separate(at);
            }
            let units = c.as_ref().map_or(1, |c| c.len_utf16());
            let c = c.unwrap_or(char::REPLACEMENT_CHARACTER);
            if has_plain_form(c) {
                out.text.extend(std::iter::once(c).nfkc());
            } else {
                out.text.push(c);
            }
            out.places.resize(out.text.len(), [at as u32, (at + units) as u32]);
            at += units;
        }
        out
    }

    fn separate(&mut self, at: usize) {
        if !self.text.is_empty() && !self.text.ends_with(char::is_whitespace) {
            self.text.push(' ');
            self.places.push([at as u32; 2]);
        }
    }

    /// The units of the page for a part of the text.
    pub fn units(&self, bytes: &Range<usize>) -> Range<usize> {
        if bytes.is_empty() || bytes.end > self.places.len() {
            return 0..0;
        }
        self.places[bytes.start][0] as usize..self.places[bytes.end - 1][1] as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textlayer::Run;

    #[test]
    fn matches_lead_back_to_the_page() {
        let units: Vec<u16> = "of\u{fb01}ce\u{1f600}endof line".encode_utf16().collect();
        let end = "of\u{fb01}ce\u{1f600}end".encode_utf16().count();
        let run = |start, end, ends_line| Run { start, end, ends_line, ..Run::default() };
        let page = PageText { spans: Vec::new(), runs: vec![run(0, end, true), run(end, units.len(), true)], units };
        let found = SearchText::new(&page);
        assert_eq!(found.text, "office\u{1f600}end of line");
        let units_of = |text: &str| {
            let at = found.text.find(text).unwrap();
            found.units(&(at..at + text.len()))
        };
        assert_eq!(units_of("office"), 0..5);
        assert_eq!(units_of("fi"), 2..3);
        assert_eq!(units_of("\u{1f600}"), 5..7);
        assert_eq!(units_of("end of"), 7..12);
        assert_eq!(found.units(&(3..3)), 0..0);
    }
}
