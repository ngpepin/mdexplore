//! Placing saved highlights and notes in the current document text.
//!
//! A saved range counts UTF-16 units of the rendered text and carries the text
//! it covered. After an edit the text is looked up again; ranges saved by old
//! versions count characters of the Markdown source instead.
use crate::store::{MAX_ANCHOR, OffsetSpace};
use regex::Regex;
use std::{ops::Range, sync::LazyLock};

/// A saved range before it is placed.
#[derive(Debug, Clone)]
pub struct Saved<'a> {
    pub range: Range<usize>,
    pub anchor: Option<&'a str>,
    /// The anchor is the exact beginning of the range, which is longer.
    pub beginning: bool,
    pub space: Option<OffsetSpace>,
}

/// The rendered text without white space, with the way back to its offsets.
pub struct Index {
    units: Vec<u16>,
    compact: String,
    /// UTF-16 offset in the full text for each byte of `compact`.
    offsets: Vec<u32>,
    /// Where each paragraph, list item, table cell and so on starts.
    blocks: Vec<usize>,
}

macro_rules! regexes {
    ($($name:ident = $pattern:literal;)*) => {
        $(static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pattern).unwrap());)*
    };
}

regexes! {
    IMAGE = r"!\[([^\]]*)\]\([^)]+\)";
    LINK = r"\[([^\]]+)\]\([^)]+\)";
    CALLOUT = r"(?m)^\s{0,3}>\s*\[![^\]]+\]\s*";
    QUOTE = r"(?m)^\s{0,3}>\s*";
    LIST = r"(?m)^\s{0,3}(?:[-*+]\s+|\d+\.\s+)";
    HEADING = r"(?m)^\s{0,3}#{1,6}\s*";
    FENCE = r"^(?:`{3,}|~{3,})[\w+#.-]*\s";
    NEXT_LINE = r" (?:[-*+]|\d+\.|\|.*) ";
    TAG = r"<[^>]+>";
    ESCAPED = r"\\([\\`*_{}\[\]()#+\-.!])";
}

fn collapse(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Curly quotes count as straight ones: the two programs, and versions of
/// them, do not always turn a quotation mark the same way.
fn plain_quote(c: char) -> char {
    match c {
        '\u{201c}' | '\u{201d}' => '"',
        '\u{2018}' | '\u{2019}' => '\'',
        _ => c,
    }
}

fn compact(text: &str) -> String {
    text.chars().filter(|c| !crate::dom::js_space(*c)).map(plain_quote).collect()
}

fn units(text: &str) -> usize {
    text.encode_utf16().count()
}

/// The text a piece of Markdown shows, roughly.
fn shown_text(markdown: &str) -> String {
    let mut text = html_unescape(markdown);
    for (pattern, with) in [
        (&IMAGE, "$1"),
        (&LINK, "$1"),
        (&CALLOUT, ""),
        (&QUOTE, ""),
        (&LIST, ""),
        (&HEADING, ""),
        (&TAG, ""),
    ] {
        text = pattern.replace_all(&text, with).into_owned();
    }
    text.retain(|c| !matches!(c, '`' | '*' | '_' | '~'));
    collapse(&ESCAPED.replace_all(&text, "$1")).chars().take(480).collect()
}

fn html_unescape(text: &str) -> String {
    let mut out = text.to_owned();
    for (from, to) in [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&nbsp;", " "), ("&amp;", "&")] {
        out = out.replace(from, to);
    }
    out
}

fn push(candidates: &mut Vec<String>, text: &str, least: usize) {
    let text = collapse(text);
    if text.chars().count() >= least && !candidates.contains(&text) {
        candidates.push(text);
    }
}

fn trim_marks(text: &str) -> &str {
    text.trim_matches(|c: char| !c.is_alphanumeric())
}

/// Texts to look for when the range counts source characters.
fn source_candidates(source: &[char], range: &Range<usize>) -> [Vec<String>; 2] {
    let start = range.start.min(source.len());
    let end = range.end.clamp(start, source.len());
    let piece = |a: usize, b: usize| shown_text(&source[a..b].iter().collect::<String>());
    let mut direct = Vec::new();
    if end > start {
        let room = (source.len() - end).min(128);
        for extra in (0..=8).chain([10, 12, 16, 24, 32, 48, 64, 96, 128]).filter(|n| *n <= room) {
            let stop = end + extra;
            let text = piece(start, stop);
            push(&mut direct, &text, 3);
            let cut_word = stop < source.len() && source[stop - 1].is_alphanumeric() && source[stop].is_alphanumeric();
            if cut_word && let Some((whole, _)) = text.rsplit_once(' ') {
                push(&mut direct, whole, 3);
            }
        }
    }
    let around = piece(start.saturating_sub(80), (end + 80).min(source.len()));
    let mut context = Vec::new();
    push(&mut context, &around, 12);
    push(&mut context, trim_marks(&around), 12);
    let letters: Vec<char> = around.chars().collect();
    let words = letters.iter().enumerate().filter(|(_, c)| **c == ' ').map(|(n, _)| n + 1);
    for start in std::iter::once(0).chain(words).take(16) {
        for width in [72, 120, 220] {
            let text: String = letters[start..(start + width).min(letters.len())].iter().collect();
            push(&mut context, &text, 12);
        }
    }
    if letters.len() > 220 {
        push(&mut context, &letters[letters.len() - 220..].iter().collect::<String>(), 12);
    }
    [direct, context]
}

impl Index {
    pub fn new(text: &str) -> Self {
        let mut out = Self { units: text.encode_utf16().collect(), compact: String::new(), offsets: Vec::new(), blocks: Vec::new() };
        let mut at = 0;
        for c in text.chars() {
            if !crate::dom::js_space(c) {
                out.compact.push(plain_quote(c));
                out.offsets.resize(out.compact.len(), at);
            }
            at += c.len_utf16() as u32;
        }
        out
    }

    pub fn with_blocks(mut self, starts: Vec<usize>) -> Self {
        self.blocks = starts;
        self
    }

    /// The text of a range, white space included.
    pub fn text(&self, range: &Range<usize>) -> String {
        let end = range.end.min(self.units.len());
        String::from_utf16_lossy(&self.units[range.start.min(end)..end])
    }

    /// The occurrence of any candidate that fits the saved range best.
    fn find(&self, candidates: &[String], least: usize, range: &Range<usize>) -> Option<Range<usize>> {
        let wanted = range.len().max(1);
        let mut best = None;
        for candidate in candidates {
            let short = compact(candidate);
            if units(&short) < least {
                continue;
            }
            let length = units(candidate);
            let last = short.chars().next_back().map_or(1, char::len_utf16);
            let mut from = 0;
            while let Some(found) = self.compact[from..].find(&short) {
                let at = from + found;
                let start = self.offsets[at] as usize;
                let end = self.offsets[at + short.len() - 1] as usize + last;
                let score = (length.abs_diff(wanted), usize::MAX - length, start.abs_diff(range.start), start);
                if best.as_ref().is_none_or(|(old, _)| score < *old) {
                    best = Some((score, start..end));
                }
                from = at + short.chars().next().map_or(1, char::len_utf8);
            }
        }
        best.map(|(_, range)| range)
    }

    /// Find the blocks whose Markdown source was saved, as the Python app does.
    fn find_source(&self, anchor: &str, cut: bool, range: &Range<usize>) -> Option<(Range<usize>, bool)> {
        let anchor = FENCE.replace(anchor, "");
        let shown = shown_text(anchor.trim_end_matches('`'));
        let whole = if cut {
            // The end may be half a word or half a link.
            shown.chars().take(shown.chars().count() * 3 / 4).collect()
        } else {
            shown.clone()
        };
        // Marks of lists and tables on later lines are not shown; the text
        // before them has to do.
        let first = NEXT_LINE.find(&shown).map_or("", |mark| &shown[..mark.start()]);
        [(whole.as_str(), cut), (first, true)].into_iter().find_map(|(text, cut)| {
            let short = compact(text);
            if units(&short) < 12 {
                return None;
            }
            let last = short.chars().next_back().map_or(1, char::len_utf16);
            let places = self.compact.match_indices(&short);
            let places = places.map(|(at, _)| self.offsets[at] as usize..self.offsets[at + short.len() - 1] as usize + last);
            Some((places.min_by_key(|found| found.start.abs_diff(range.start))?, cut))
        })
    }

    /// Place a range given where its saved text is now. That can be the text of
    /// the range itself or of the blocks it was made in, of which it may cover
    /// only a part. If the text was `cut`, the last block goes on after it.
    fn settle(&self, text: Range<usize>, cut: bool, range: &Range<usize>) -> Option<Range<usize>> {
        let length = range.len();
        let mut end = text.end;
        if cut {
            let next = self.blocks.partition_point(|start| *start <= text.start);
            end = end.max(self.blocks.get(next).copied().unwrap_or(self.units.len()));
            if (text.start..end).contains(&range.start) {
                return Some(range.start..range.end.min(self.units.len()));
            }
        } else if text.len().abs_diff(length) <= 2.max(length / 50) {
            return Some(text);
        } else if length > text.len() {
            return None;
        }
        let start = range.start.clamp(text.start, text.start.max(end.saturating_sub(length)));
        Some(start..(start + length).min(self.units.len()))
    }

    /// Where a saved range is in this text. The flag says whether it was found;
    /// otherwise the saved numbers are returned as they are.
    pub fn place(&self, saved: &Saved, source: &[char]) -> (Range<usize>, bool) {
        let here = compact(&self.text(&saved.range));
        let same = |candidates: &[String]| !here.is_empty() && candidates.iter().any(|c| compact(c) == here);
        if saved.space == Some(OffsetSpace::Preview) {
            let mut candidates = Vec::new();
            let anchor = saved.anchor.unwrap_or_default();
            // A longer text was cut when it was saved, perhaps before a space.
            let cut = saved.beginning || anchor.chars().count() + 1 >= MAX_ANCHOR;
            if cut && here.starts_with(&compact(anchor)) {
                return (saved.range.clone(), true);
            }
            push(&mut candidates, anchor, 3);
            push(&mut candidates, trim_marks(anchor), 3);
            if candidates.is_empty() || same(&candidates) {
                return (saved.range.clone(), true);
            }
            let found = self.find(&candidates, 3, &saved.range).map(|found| (found, cut));
            let found = found.or_else(|| self.find_source(anchor, cut, &saved.range));
            let found = found.and_then(|(text, cut)| {
                if saved.beginning {
                    // It starts where its beginning is, not where it was in the block.
                    return Some(text.start..(text.start + saved.range.len()).min(self.units.len()));
                }
                self.settle(text, cut, &saved.range)
            });
            return found.map_or((saved.range.clone(), false), |range| (range, true));
        }
        let [direct, context] = source_candidates(source, &saved.range);
        if saved.space.is_none() && same(&direct) {
            return (saved.range.clone(), true);
        }
        let found = self.find(&direct, 3, &saved.range).or_else(|| self.find(&context, 8, &saved.range));
        found.map_or((saved.range.clone(), false), |range| (range, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(range: Range<usize>, anchor: Option<&str>, space: Option<OffsetSpace>) -> Saved<'_> {
        Saved { range, anchor, beginning: false, space }
    }

    #[test]
    fn unchanged_moved_and_lost_text() {
        let index = Index::new("Alpha beta 😀 gamma\n\ndelta beta  gamma end");
        let preview = Some(OffsetSpace::Preview);
        assert_eq!(index.place(&saved(6..10, Some("beta"), preview), &[]), (6..10, true));
        // The nearest of several equal texts wins; spaces are ignored.
        assert_eq!(index.place(&saved(27..38, Some("beta gamma"), preview), &[]), (27..38, true));
        assert_eq!(index.place(&saved(20..30, Some("beta gamma"), preview), &[]), (27..38, true));
        assert_eq!(index.text(&(27..38)), "beta  gamma");
        assert_eq!(index.place(&saved(0..8, Some("😀 gamma"), preview), &[]), (11..19, true));
        assert_eq!(index.place(&saved(3..9, Some("nowhere to be found"), preview), &[]), (3..9, false));
        assert_eq!(index.place(&saved(3..9, None, preview), &[]), (3..9, true));
        // Quotation marks may have been turned another way.
        let index = Index::new("one (“two”) three");
        assert_eq!(index.place(&saved(0..7, Some("(\"two”)"), preview), &[]), (4..11, true));
    }

    #[test]
    fn anchors_with_markdown_source_find_their_blocks() {
        let index = Index::new("Intro text.\nRun this now please:\nsudo apt purge launcher\nThen say hello to **all** of them, twice.");
        let place = |range: Range<usize>, anchor: &str| {
            let (range, found) = index.place(&saved(range, Some(anchor), Some(OffsetSpace::Preview)), &[]);
            (index.text(&range), found)
        };
        // Whole blocks, saved when the text before them was shorter.
        assert_eq!(place(25..48, "```bash sudo apt purge launcher ```"), ("sudo apt purge launcher".into(), true));
        assert_eq!(place(5..25, "## Run **this now** please:"), ("Run this now please:".into(), true));
        // Part of a block stays part of it.
        assert_eq!(place(21..25, "Run `this` now please:"), ("now ".into(), true));
        assert_eq!(place(2..6, "Run `this` now please:"), ("Run ".into(), true));
        assert_eq!(place(2..6, "## Something *else* entirely"), ("tro ".into(), false));
        // So it does when the block has no marks at all.
        assert_eq!(place(57..61, "Then say hello to **all** of them, twice."), ("Then".into(), true));
        assert_eq!(place(75..79, "Then say hello to **all** of them, twice."), (index.text(&(75..79)), true));
    }

    #[test]
    fn part_of_a_long_block_stays_where_it_is() {
        let long: String = (0..150).map(|n| format!("word{n} ")).collect();
        let text = format!("Before.{long}After this comes more text.");
        let index = Index::new(&text).with_blocks(vec![0, 7, 7 + long.len()]);
        let anchor: String = format!("**{}**{}", &long[..9], &long[9..]).chars().take(480).collect();
        let place = |range: Range<usize>| index.place(&saved(range, Some(&anchor), Some(OffsetSpace::Preview)), &[]);
        // Beyond the saved part of the block, but still in it.
        assert_eq!(place(900..950), (900..950, true));
        assert_eq!(place(40..60), (40..60, true));
        // Outside: the nearest end of the block.
        assert_eq!(place(0..50), (7..57, true));
        let end = 7 + long.len();
        assert_eq!(place(end + 5..end + 25), (end - 20..end, true));
        // A list after the first paragraph has marks that are not shown.
        let index = Index::new("Something newThree service pillars:OneTwo").with_blocks(vec![0, 13, 35, 38]);
        let saved = saved(5..33, Some("## Three **service** pillars: 1. One 2. Two"), Some(OffsetSpace::Preview));
        assert_eq!(index.place(&saved, &[]), (13..41, true));
    }

    #[test]
    fn ranges_in_the_source_are_translated() {
        let source: Vec<char> = "# Title\n\nSome **bold words** and a [link](http://x.y) here.".chars().collect();
        let index = Index::new("Title\nSome bold words and a link here.");
        let at = source.iter().collect::<String>().find("**bold").unwrap();
        let (range, found) = index.place(&saved(at..at + 14, None, Some(OffsetSpace::Source)), &source);
        assert!(found);
        // As before, the text closest to the saved length wins, marks included.
        assert_eq!(index.text(&range), "bold words and");
        assert_eq!(shown_text("> [!NOTE] *a* `b` \\- c [d](e)"), "a b - c d");
    }
}
