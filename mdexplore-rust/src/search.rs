//! Search-query parsing, matching, hit counting and highlighting.
//!
//! Matching and counting follow `mdexplore_app/search.py`; highlighting follows
//! `assets/js/preview/highlight_search_terms.js`. The two differ on purpose in
//! the original: Python patterns are Unicode-aware, while the preview script
//! uses ASCII `\w`, UTF-16 case mapping and treats curly apostrophes as `'`.
//!
//! Callers pass the file *stem* (`Path::file_stem`) as `file_name`, as the
//! Python search worker does.

use regex::{Regex, RegexBuilder};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    ops::Range,
    sync::LazyLock,
};

/// Deepest accepted nesting of parentheses. Python hits its recursion limit at
/// a similar depth; deeper queries use the all-terms fallback.
const MAX_QUERY_DEPTH: usize = 180;
/// Larger NEAR groups never match. Python fails from about 986 to 990 terms on,
/// depending on how deep its caller's stack is (recursion limit).
const MAX_NEAR_TERMS: usize = 980;

/// One searchable term of a query.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Term {
    pub text: String,
    pub case_sensitive: bool,
}

// ---------------------------------------------------------------------------
// Python string semantics

/// `str.isspace` / `\s`: Unicode white space plus the four ASCII separators.
pub(crate) fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
pub(crate) fn py_strip(text: &str) -> &str {
    text.trim_matches(py_is_space)
}

/// Python's `\w`: letters, every kind of number, and underscore. Unlike the
/// `regex` crate's `\w` it excludes combining marks and joiners.
fn py_is_word(c: char) -> bool {
    static WORD: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"\A[\p{L}\p{N}]\z").ok());
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    match WORD.as_ref() {
        Some(word) => word.is_match(c.encode_utf8(&mut [0; 4])),
        None => c.is_alphanumeric(),
    }
}

/// Characters whose `str.casefold()` differs from `str.lower()`, excluding
/// Cherokee, which [`casefold`] handles by range.
#[rustfmt::skip]
const CASEFOLD_EXCEPTIONS: &[(char, &str)] = &[
    ('\u{b5}', "\u{3bc}"), ('\u{df}', "ss"), ('\u{149}', "\u{2bc}n"), ('\u{17f}', "s"),
    ('\u{1f0}', "j\u{30c}"), ('\u{345}', "\u{3b9}"), ('\u{390}', "\u{3b9}\u{308}\u{301}"),
    ('\u{3b0}', "\u{3c5}\u{308}\u{301}"), ('\u{3c2}', "\u{3c3}"), ('\u{3d0}', "\u{3b2}"),
    ('\u{3d1}', "\u{3b8}"), ('\u{3d5}', "\u{3c6}"), ('\u{3d6}', "\u{3c0}"), ('\u{3f0}', "\u{3ba}"),
    ('\u{3f1}', "\u{3c1}"), ('\u{3f5}', "\u{3b5}"), ('\u{587}', "\u{565}\u{582}"),
    ('\u{1c80}', "\u{432}"), ('\u{1c81}', "\u{434}"), ('\u{1c82}', "\u{43e}"),
    ('\u{1c83}', "\u{441}"), ('\u{1c84}', "\u{442}"), ('\u{1c85}', "\u{442}"),
    ('\u{1c86}', "\u{44a}"), ('\u{1c87}', "\u{463}"), ('\u{1c88}', "\u{a64b}"),
    ('\u{1e96}', "h\u{331}"), ('\u{1e97}', "t\u{308}"), ('\u{1e98}', "w\u{30a}"),
    ('\u{1e99}', "y\u{30a}"), ('\u{1e9a}', "a\u{2be}"), ('\u{1e9b}', "\u{1e61}"),
    ('\u{1e9e}', "ss"), ('\u{1f50}', "\u{3c5}\u{313}"), ('\u{1f52}', "\u{3c5}\u{313}\u{300}"),
    ('\u{1f54}', "\u{3c5}\u{313}\u{301}"), ('\u{1f56}', "\u{3c5}\u{313}\u{342}"),
    ('\u{1f80}', "\u{1f00}\u{3b9}"), ('\u{1f81}', "\u{1f01}\u{3b9}"),
    ('\u{1f82}', "\u{1f02}\u{3b9}"), ('\u{1f83}', "\u{1f03}\u{3b9}"),
    ('\u{1f84}', "\u{1f04}\u{3b9}"), ('\u{1f85}', "\u{1f05}\u{3b9}"),
    ('\u{1f86}', "\u{1f06}\u{3b9}"), ('\u{1f87}', "\u{1f07}\u{3b9}"),
    ('\u{1f88}', "\u{1f00}\u{3b9}"), ('\u{1f89}', "\u{1f01}\u{3b9}"),
    ('\u{1f8a}', "\u{1f02}\u{3b9}"), ('\u{1f8b}', "\u{1f03}\u{3b9}"),
    ('\u{1f8c}', "\u{1f04}\u{3b9}"), ('\u{1f8d}', "\u{1f05}\u{3b9}"),
    ('\u{1f8e}', "\u{1f06}\u{3b9}"), ('\u{1f8f}', "\u{1f07}\u{3b9}"),
    ('\u{1f90}', "\u{1f20}\u{3b9}"), ('\u{1f91}', "\u{1f21}\u{3b9}"),
    ('\u{1f92}', "\u{1f22}\u{3b9}"), ('\u{1f93}', "\u{1f23}\u{3b9}"),
    ('\u{1f94}', "\u{1f24}\u{3b9}"), ('\u{1f95}', "\u{1f25}\u{3b9}"),
    ('\u{1f96}', "\u{1f26}\u{3b9}"), ('\u{1f97}', "\u{1f27}\u{3b9}"),
    ('\u{1f98}', "\u{1f20}\u{3b9}"), ('\u{1f99}', "\u{1f21}\u{3b9}"),
    ('\u{1f9a}', "\u{1f22}\u{3b9}"), ('\u{1f9b}', "\u{1f23}\u{3b9}"),
    ('\u{1f9c}', "\u{1f24}\u{3b9}"), ('\u{1f9d}', "\u{1f25}\u{3b9}"),
    ('\u{1f9e}', "\u{1f26}\u{3b9}"), ('\u{1f9f}', "\u{1f27}\u{3b9}"),
    ('\u{1fa0}', "\u{1f60}\u{3b9}"), ('\u{1fa1}', "\u{1f61}\u{3b9}"),
    ('\u{1fa2}', "\u{1f62}\u{3b9}"), ('\u{1fa3}', "\u{1f63}\u{3b9}"),
    ('\u{1fa4}', "\u{1f64}\u{3b9}"), ('\u{1fa5}', "\u{1f65}\u{3b9}"),
    ('\u{1fa6}', "\u{1f66}\u{3b9}"), ('\u{1fa7}', "\u{1f67}\u{3b9}"),
    ('\u{1fa8}', "\u{1f60}\u{3b9}"), ('\u{1fa9}', "\u{1f61}\u{3b9}"),
    ('\u{1faa}', "\u{1f62}\u{3b9}"), ('\u{1fab}', "\u{1f63}\u{3b9}"),
    ('\u{1fac}', "\u{1f64}\u{3b9}"), ('\u{1fad}', "\u{1f65}\u{3b9}"),
    ('\u{1fae}', "\u{1f66}\u{3b9}"), ('\u{1faf}', "\u{1f67}\u{3b9}"),
    ('\u{1fb2}', "\u{1f70}\u{3b9}"), ('\u{1fb3}', "\u{3b1}\u{3b9}"), ('\u{1fb4}', "\u{3ac}\u{3b9}"),
    ('\u{1fb6}', "\u{3b1}\u{342}"), ('\u{1fb7}', "\u{3b1}\u{342}\u{3b9}"),
    ('\u{1fbc}', "\u{3b1}\u{3b9}"), ('\u{1fbe}', "\u{3b9}"), ('\u{1fc2}', "\u{1f74}\u{3b9}"),
    ('\u{1fc3}', "\u{3b7}\u{3b9}"), ('\u{1fc4}', "\u{3ae}\u{3b9}"), ('\u{1fc6}', "\u{3b7}\u{342}"),
    ('\u{1fc7}', "\u{3b7}\u{342}\u{3b9}"), ('\u{1fcc}', "\u{3b7}\u{3b9}"),
    ('\u{1fd2}', "\u{3b9}\u{308}\u{300}"), ('\u{1fd3}', "\u{3b9}\u{308}\u{301}"),
    ('\u{1fd6}', "\u{3b9}\u{342}"), ('\u{1fd7}', "\u{3b9}\u{308}\u{342}"),
    ('\u{1fe2}', "\u{3c5}\u{308}\u{300}"), ('\u{1fe3}', "\u{3c5}\u{308}\u{301}"),
    ('\u{1fe4}', "\u{3c1}\u{313}"), ('\u{1fe6}', "\u{3c5}\u{342}"),
    ('\u{1fe7}', "\u{3c5}\u{308}\u{342}"), ('\u{1ff2}', "\u{1f7c}\u{3b9}"),
    ('\u{1ff3}', "\u{3c9}\u{3b9}"), ('\u{1ff4}', "\u{3ce}\u{3b9}"), ('\u{1ff6}', "\u{3c9}\u{342}"),
    ('\u{1ff7}', "\u{3c9}\u{342}\u{3b9}"), ('\u{1ffc}', "\u{3c9}\u{3b9}"), ('\u{fb00}', "ff"),
    ('\u{fb01}', "fi"), ('\u{fb02}', "fl"), ('\u{fb03}', "ffi"), ('\u{fb04}', "ffl"),
    ('\u{fb05}', "st"), ('\u{fb06}', "st"), ('\u{fb13}', "\u{574}\u{576}"),
    ('\u{fb14}', "\u{574}\u{565}"), ('\u{fb15}', "\u{574}\u{56b}"), ('\u{fb16}', "\u{57e}\u{576}"),
    ('\u{fb17}', "\u{574}\u{56d}"),
];

/// `str.casefold()`.
pub fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
        } else if let Ok(index) = CASEFOLD_EXCEPTIONS.binary_search_by_key(&c, |entry| entry.0) {
            out.push_str(CASEFOLD_EXCEPTIONS[index].1);
        } else {
            match c {
                // Cherokee folds to its capital letters.
                '\u{13a0}'..='\u{13f5}' => out.push(c),
                '\u{13f8}'..='\u{13fd}' => out.push(shift_char(c, -8)),
                '\u{ab70}'..='\u{abbf}' => out.push(shift_char(c, 0x13a0 - 0xab70)),
                _ => out.extend(c.to_lowercase()),
            }
        }
    }
    out
}

fn shift_char(c: char, delta: i32) -> char {
    (c as u32)
        .checked_add_signed(delta)
        .and_then(char::from_u32)
        .unwrap_or(c)
}

// ---------------------------------------------------------------------------
// Case-insensitive character classes

/// `sre_compile._equivalences`: lower-case letters Python's IGNORECASE treats
/// as equal even though neither lower-cases to the other.
const PY_EQUIVALENCES: &[&[char]] = &[
    &['i', '\u{131}'],
    &['s', '\u{17f}'],
    &['\u{b5}', '\u{3bc}'],
    &['\u{345}', '\u{3b9}', '\u{1fbe}'],
    &['\u{390}', '\u{1fd3}'],
    &['\u{3b0}', '\u{1fe3}'],
    &['\u{3b2}', '\u{3d0}'],
    &['\u{3b5}', '\u{3f5}'],
    &['\u{3b8}', '\u{3d1}'],
    &['\u{3ba}', '\u{3f0}'],
    &['\u{3c0}', '\u{3d6}'],
    &['\u{3c1}', '\u{3f1}'],
    &['\u{3c2}', '\u{3c3}'],
    &['\u{3c6}', '\u{3d5}'],
    &['\u{432}', '\u{1c80}'],
    &['\u{434}', '\u{1c81}'],
    &['\u{43e}', '\u{1c82}'],
    &['\u{441}', '\u{1c83}'],
    &['\u{442}', '\u{1c84}', '\u{1c85}'],
    &['\u{44a}', '\u{1c86}'],
    &['\u{463}', '\u{1c87}'],
    &['\u{1c88}', '\u{a64b}'],
    &['\u{1e61}', '\u{1e9b}'],
    &['\u{fb05}', '\u{fb06}'],
];

/// `Py_UNICODE_TOLOWER`: the first character of the full lower-case mapping.
fn py_lower_char(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

/// Every character Python's IGNORECASE accepts for the pattern character `c`.
fn py_case_class(c: char) -> Vec<char> {
    // Lower-case letter -> other characters that lower-case to it. All cased
    // scripts live below U+20000.
    static VARIANTS: LazyLock<HashMap<char, Vec<char>>> = LazyLock::new(|| {
        let mut map: HashMap<char, Vec<char>> = HashMap::new();
        for c in '\0'..='\u{1ffff}' {
            let lower = py_lower_char(c);
            if lower != c {
                map.entry(lower).or_default().push(c);
            }
        }
        map
    });
    let lower = py_lower_char(c);
    if lower == c && c.to_uppercase().next() == Some(c) {
        return vec![c];
    }
    let mut class = Vec::new();
    let same = PY_EQUIVALENCES
        .iter()
        .find(|group| group.contains(&lower))
        .copied()
        .unwrap_or(&[]);
    for &member in std::iter::once(&lower).chain(same.iter().filter(|m| **m != lower)) {
        class.push(member);
        class.extend(VARIANTS.get(&member).into_iter().flatten());
    }
    class
}

/// ECMAScript `Canonicalize` for a non-`u` RegExp with the `i` flag.
fn js_canonicalize(c: char) -> char {
    if c as u32 > 0xffff {
        return c; // Matched as two uncased surrogate code units.
    }
    let mut upper = c.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(u), None) if u as u32 <= 0xffff && (c.is_ascii() || !u.is_ascii()) => u,
        _ => c,
    }
}

/// Every character a JavaScript `/x/i` accepts for the pattern character `c`.
fn js_case_class(c: char) -> Vec<char> {
    static VARIANTS: LazyLock<HashMap<char, Vec<char>>> = LazyLock::new(|| {
        let mut map: HashMap<char, Vec<char>> = HashMap::new();
        for c in '\0'..='\u{ffff}' {
            let canonical = js_canonicalize(c);
            if canonical != c {
                map.entry(canonical).or_default().push(c);
            }
        }
        map
    });
    let canonical = js_canonicalize(c);
    let mut class = vec![canonical];
    class.extend(VARIANTS.get(&canonical).into_iter().flatten());
    class
}

fn push_class(pattern: &mut String, class: &[char]) {
    pattern.push('[');
    for c in class {
        pattern.push_str(&format!("\\x{{{:x}}}", *c as u32));
    }
    pattern.push(']');
}

// ---------------------------------------------------------------------------
// Dialects and term patterns

/// The rules that differ between the Python matcher and the preview script.
#[derive(Debug)]
struct Dialect {
    is_space: fn(char) -> bool,
    is_word: fn(char) -> bool,
    case_class: fn(char) -> Vec<char>,
    /// Treat `'`, `‘`, `’` and `ʼ` as the same character.
    fold_apostrophes: bool,
}

static PYTHON: Dialect = Dialect {
    is_space: py_is_space,
    is_word: py_is_word,
    case_class: py_case_class,
    fold_apostrophes: false,
};

static PREVIEW: Dialect = Dialect {
    is_space: js_is_space,
    is_word: js_is_word,
    case_class: js_case_class,
    fold_apostrophes: true,
};

const APOSTROPHES: [char; 4] = ['\'', '\u{2018}', '\u{2019}', '\u{2bc}'];

fn js_is_space(c: char) -> bool {
    c == '\u{feff}' || (c != '\u{85}' && c.is_whitespace())
}

fn js_is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// A literal term with optional word-boundary requirements on either side.
#[derive(Clone, Debug)]
struct Pattern {
    regex: Option<Regex>,
    left: bool,
    right: bool,
    is_word: fn(char) -> bool,
    has_newline: bool,
}

impl Pattern {
    /// Port of `compile_term_pattern` / `buildTermPattern`. One leading or
    /// trailing space means "boundary here"; `near` adds whole-word matching.
    fn new(term: &Term, near: bool, dialect: &Dialect) -> Self {
        let text = term.text.as_str();
        let mut left = text.len() - text.trim_start_matches(' ').len() == 1;
        let mut right = text.len() - text.trim_end_matches(' ').len() == 1;
        let mut core = text;
        if left {
            core = core.strip_prefix(' ').unwrap_or(core);
        }
        if right {
            core = core.strip_suffix(' ').unwrap_or(core);
        }
        if core.is_empty() {
            core = text;
            left = false;
            right = false;
        } else if near && !left && !right && core.chars().all(dialect.is_word) {
            left = true;
            right = true;
        }
        let mut source = String::new();
        for c in core.chars() {
            if dialect.fold_apostrophes && APOSTROPHES.contains(&c) {
                push_class(&mut source, &APOSTROPHES);
            } else if term.case_sensitive {
                push_class(&mut source, &[c]);
            } else {
                push_class(&mut source, &(dialect.case_class)(c));
            }
        }
        let regex = if core.is_empty() {
            None
        } else {
            RegexBuilder::new(&source).size_limit(1 << 30).build().ok()
        };
        Self {
            regex,
            left,
            right,
            is_word: dialect.is_word,
            has_newline: core.contains('\n'),
        }
    }

    fn find_at(&self, text: &str, mut from: usize) -> Option<(usize, usize)> {
        let regex = self.regex.as_ref()?;
        loop {
            let found = regex.find_at(text, from)?;
            let (start, end) = (found.start(), found.end());
            let word_before = || text[..start].chars().next_back().is_some_and(self.is_word);
            let word_after = || text[end..].chars().next().is_some_and(self.is_word);
            if (self.left && word_before()) || (self.right && word_after()) {
                // Retry one character on: a later match may overlap this one.
                from = start + text[start..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            return Some((start, end));
        }
    }

    fn is_match(&self, text: &str) -> bool {
        self.find_at(text, 0).is_some()
    }

    fn find_iter<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (usize, usize)> + 'a {
        let mut from = 0;
        std::iter::from_fn(move || {
            let found = self.find_at(text, from)?;
            from = found.1;
            Some(found)
        })
    }
}

// ---------------------------------------------------------------------------
// NEAR windows

/// One term occurrence: byte range plus the words it starts and ends in.
#[derive(Clone, Copy, Debug)]
struct Occurrence {
    start: usize,
    end: usize,
    first: usize,
    last: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Window {
    start: usize,
    end: usize,
    span: usize,
    group: usize,
}

fn word_starts(text: &str, is_space: fn(char) -> bool) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut in_word = false;
    for (index, c) in text.char_indices() {
        let space = is_space(c);
        if !space && !in_word {
            starts.push(index);
        }
        in_word = !space;
    }
    starts
}

fn occurrences(pattern: &Pattern, text: &str, words: &[usize]) -> Vec<Occurrence> {
    let mut hint = 0;
    pattern
        .find_iter(text)
        .filter_map(|(start, end)| {
            // Matches ascend, so the previous word index is a lower bound.
            hint += words[hint..].partition_point(|word| *word <= start);
            let first = hint.checked_sub(1)?;
            let last = first + words[hint..].partition_point(|word| *word < end);
            Some(Occurrence { start, end, first, last })
        })
        .collect()
}

/// Greedy-looking but order-sensitive depth-first assignment from the original.
///
/// Its pruning discards some assignments that would shrink a window, so the
/// visit order is part of the observable result and is kept. Everything added
/// here (range limits, feasibility and bound checks, visited states) only skips
/// branches that cannot change `best`, which keeps large documents fast.
struct Assignment<'a> {
    lists: Vec<&'a [Occurrence]>,
    gap: usize,
    /// Whether two terms can start at the same position.
    shared_starts: bool,
    used: Vec<usize>,
    best: Option<Best>,
    seen: HashSet<(usize, Partial, Vec<usize>)>,
}

#[derive(Clone, Copy)]
struct Best {
    start: usize,
    end: usize,
    first: usize,
    span: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Partial {
    start: usize,
    end: usize,
    first: usize,
    last: usize,
}

impl Assignment<'_> {
    /// Whether the terms from `level` on can join `partial` within the gap,
    /// ignoring the rule that every term needs its own start position.
    fn feasible(&self, level: usize, partial: Partial) -> bool {
        let mut from = partial.last.saturating_sub(self.gap);
        loop {
            let mut low = partial.first;
            let mut high = partial.last;
            for list in &self.lists[level..] {
                let Some(next) = list.get(list.partition_point(|o| o.first < from)) else {
                    return false;
                };
                low = low.min(next.first);
                high = high.max(next.last);
            }
            if high - low <= self.gap {
                return true;
            }
            from = low + 1;
            if from > partial.first {
                return false;
            }
        }
    }

    /// Whether completing `partial` could still beat the best window found.
    fn can_improve(&self, level: usize, partial: Partial) -> bool {
        let Some(best) = self.best else { return true };
        let from = partial.last.saturating_sub(self.gap);
        let mut lowest = partial.start;
        for list in &self.lists[level..] {
            if let Some(next) = list.get(list.partition_point(|o| o.first < from)) {
                lowest = lowest.min(next.start);
            }
        }
        lowest < best.start
            || (lowest == best.start
                && (partial.last.saturating_sub(best.first), partial.end) < (best.span, best.end))
    }

    fn visit(&mut self, level: usize, partial: Partial) {
        let Some(&list) = self.lists.get(level) else {
            let span = partial.last - partial.first;
            let better = self.best.is_none_or(|best| {
                (partial.start, span, partial.end) < (best.start, best.span, best.end)
            });
            if better {
                self.best = Some(Best {
                    start: partial.start,
                    end: partial.end,
                    first: partial.first,
                    span,
                });
            }
            return;
        };
        let from = partial.last.saturating_sub(self.gap);
        let begin = list.partition_point(|o| o.first < from);
        for item in &list[begin..] {
            // Once candidates start after the window start, its start is fixed
            // and its end only grows, so a rejected candidate ends the scan.
            let settled = item.start >= partial.start;
            let next = Partial {
                start: partial.start.min(item.start),
                end: partial.end.max(item.end),
                first: partial.first.min(item.first),
                last: partial.last.max(item.last),
            };
            let span = next.last - next.first;
            if span > self.gap {
                if settled {
                    break;
                }
                continue;
            }
            if self.shared_starts && self.used.contains(&item.start) {
                continue;
            }
            if let Some(best) = self.best {
                if next.start > best.start && partial.start > best.start {
                    break;
                }
                if next.start > best.start || (next.start == best.start && span > best.span) {
                    if settled {
                        break;
                    }
                    continue;
                }
            }
            if !self.can_improve(level + 1, next) || !self.feasible(level + 1, next) {
                if settled {
                    break;
                }
                continue;
            }
            self.used.push(item.start);
            let mut relevant = Vec::new();
            if self.shared_starts {
                let rest = &self.lists[level + 1..];
                relevant.extend(self.used.iter().copied().filter(|start| {
                    rest.iter()
                        .any(|list| list.binary_search_by_key(start, |o| o.start).is_ok())
                }));
                relevant.sort_unstable();
            }
            if self.seen.insert((level + 1, next, relevant)) {
                self.visit(level + 1, next);
            }
            self.used.pop();
        }
    }
}

/// Port of `earliest_window_for_group` over precomputed occurrences.
fn earliest_window(
    lists: &[Vec<Occurrence>],
    min_start: usize,
    gap: usize,
    shared_starts: bool,
) -> Option<Best> {
    let mut remaining: Vec<&[Occurrence]> = lists
        .iter()
        .map(|list| &list[list.partition_point(|o| o.start < min_start)..])
        .collect();
    if remaining.iter().any(|list| list.is_empty()) {
        return None;
    }
    remaining.sort_by_key(|list| list.len());
    let anchors = remaining[0];
    let mut search = Assignment {
        lists: remaining,
        gap,
        shared_starts,
        used: Vec::new(),
        best: None,
        seen: HashSet::new(),
    };
    for anchor in anchors {
        let partial = Partial {
            start: anchor.start,
            end: anchor.end,
            first: anchor.first,
            last: anchor.last,
        };
        if anchor.last - anchor.first > gap || !search.feasible(1, partial) {
            continue;
        }
        search.used.push(anchor.start);
        search.visit(1, partial);
        search.used.pop();
        if search.best.is_some() {
            // Later anchors start after this window and cannot improve it.
            return search.best;
        }
        search.seen.clear();
    }
    None
}

/// Port of `collect_near_focus_windows`: non-overlapping windows per group, in
/// document order. `first_only` stops at the first window of any group.
fn near_windows(
    text: &str,
    groups: &[&[Pattern]],
    gap: usize,
    dialect: &Dialect,
    first_only: bool,
) -> Vec<Window> {
    let mut windows = Vec::new();
    if text.is_empty() || groups.is_empty() {
        return windows;
    }
    let words = word_starts(text, dialect.is_space);
    for (group, patterns) in groups.iter().enumerate() {
        if patterns.is_empty() || patterns.len() > MAX_NEAR_TERMS {
            continue;
        }
        let mut lists = Vec::with_capacity(patterns.len());
        for pattern in *patterns {
            let list = occurrences(pattern, text, &words);
            if list.is_empty() {
                break;
            }
            lists.push(list);
        }
        if lists.len() < patterns.len() {
            continue;
        }
        let shared_starts = {
            let mut seen = HashSet::new();
            lists.iter().flatten().any(|o| !seen.insert(o.start))
        };
        let mut min_start = 0;
        while let Some(best) = earliest_window(&lists, min_start, gap, shared_starts) {
            windows.push(Window {
                start: best.start,
                end: best.end,
                span: best.span,
                group,
            });
            if first_only {
                return windows;
            }
            min_start = best.end.max(min_start + 1);
        }
    }
    windows.sort_by_key(|w| (w.start, w.span, w.end));
    windows
}

// ---------------------------------------------------------------------------
// Tokenizer and parser

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Term(Term),
    And,
    Or,
    Not,
    Near,
    Open,
    Close,
    Comma,
}

fn tokenize(query: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut chars = query.chars().peekable();
    while let Some(c) = chars.next() {
        if py_is_space(c) {
            continue;
        }
        tokens.push(match c {
            '(' => Token::Open,
            ')' => Token::Close,
            ',' => Token::Comma,
            '"' | '\'' => {
                let mut text = String::new();
                while let Some(current) = chars.next() {
                    if current == '\\'
                        && let Some(escaped) = chars.next_if(|n| *n == c || *n == '\\')
                    {
                        text.push(escaped);
                        continue;
                    }
                    if current == c {
                        break;
                    }
                    text.push(current);
                }
                Token::Term(Term {
                    text,
                    case_sensitive: c == '\'',
                })
            }
            _ => {
                let mut text = String::from(c);
                while let Some(next) = chars.next_if(|n| !py_is_space(*n) && !"(),".contains(*n)) {
                    text.push(next);
                }
                match text.to_uppercase().as_str() {
                    "AND" => Token::And,
                    "OR" => Token::Or,
                    "NOT" => Token::Not,
                    // `CLOSE(...)` is the legacy spelling of `NEAR(...)`.
                    "NEAR" | "CLOSE" => Token::Near,
                    _ => Token::Term(Term {
                        text,
                        case_sensitive: false,
                    }),
                }
            }
        });
    }
    tokens
}

fn is_blank(term: &Term) -> bool {
    py_strip(&term.text).is_empty()
}

/// Unique non-blank terms, longest first.
fn extract_terms(tokens: &[Token]) -> Vec<Term> {
    let mut seen = HashSet::new();
    let mut terms: Vec<Term> = tokens
        .iter()
        .filter_map(|token| match token {
            Token::Term(term) if !is_blank(term) => Some(term),
            _ => None,
        })
        .filter(|term| {
            let key = if term.case_sensitive {
                term.text.clone()
            } else {
                casefold(&term.text)
            };
            seen.insert((term.case_sensitive, key))
        })
        .cloned()
        .collect();
    terms.sort_by_key(|term| std::cmp::Reverse(term.text.chars().count()));
    terms
}

/// `NEAR(...)` groups found anywhere in the query, even in a malformed one.
fn extract_near_groups(tokens: &[Token]) -> Vec<Vec<Term>> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] != Token::Near || tokens.get(i + 1) != Some(&Token::Open) {
            i += 1;
            continue;
        }
        let mut group = Vec::new();
        let mut valid = false;
        i += 2;
        while let Some(token) = tokens.get(i) {
            i += 1;
            match token {
                Token::Comma => {}
                Token::Term(term) => {
                    if !is_blank(term) {
                        group.push(term.clone());
                    }
                }
                other => {
                    valid = *other == Token::Close;
                    break;
                }
            }
        }
        if valid && group.len() >= 2 {
            groups.push(group);
        }
    }
    groups
}

#[derive(Clone, Debug)]
enum Expr {
    /// `""` never matches.
    Never,
    Term(Pattern),
    Near(Vec<Pattern>),
    Not(Box<Expr>),
    All(Vec<Expr>),
    Any(Vec<Expr>),
}

/// The query is malformed; use the all-terms fallback.
struct Malformed;

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn eat(&mut self, token: &Token) -> bool {
        let found = self.peek() == Some(token);
        self.pos += usize::from(found);
        found
    }

    fn starts_expression(&self) -> bool {
        match self.peek() {
            Some(Token::Term(_) | Token::Open | Token::Near | Token::Not) => true,
            Some(Token::And | Token::Or) => self.tokens.get(self.pos + 1) == Some(&Token::Open),
            _ => false,
        }
    }

    fn expression(&mut self, implicit_and: bool) -> Result<Expr, Malformed> {
        self.depth += 1;
        if self.depth > MAX_QUERY_DEPTH {
            return Err(Malformed);
        }
        let mut items = vec![self.conjunction(implicit_and)?];
        while self.eat(&Token::Or) {
            items.push(self.conjunction(implicit_and)?);
        }
        self.depth -= 1;
        Ok(join(items, Expr::Any))
    }

    fn conjunction(&mut self, implicit_and: bool) -> Result<Expr, Malformed> {
        let mut items = vec![self.negation()?];
        // An explicit AND wins over reading `AND (` as the start of a call.
        while self.eat(&Token::And) || (implicit_and && self.starts_expression()) {
            items.push(self.negation()?);
        }
        Ok(join(items, Expr::All))
    }

    fn negation(&mut self) -> Result<Expr, Malformed> {
        let mut negated = false;
        while self.eat(&Token::Not) {
            negated = !negated;
        }
        let operand = self.primary()?;
        Ok(if negated {
            Expr::Not(Box::new(operand))
        } else {
            operand
        })
    }

    fn primary(&mut self) -> Result<Expr, Malformed> {
        let token = self.peek().cloned().ok_or(Malformed)?;
        self.pos += 1;
        match token {
            Token::Term(term) if term.text.is_empty() => Ok(Expr::Never),
            Token::Term(term) => Ok(Expr::Term(Pattern::new(&term, false, &PYTHON))),
            Token::Near => self.near_call(),
            Token::And if self.eat(&Token::Open) => self.logic_call(Expr::All),
            Token::Or if self.eat(&Token::Open) => self.logic_call(Expr::Any),
            Token::Open => {
                let inner = self.expression(true)?;
                if self.eat(&Token::Close) {
                    Ok(inner)
                } else {
                    Err(Malformed)
                }
            }
            _ => Err(Malformed),
        }
    }

    fn logic_call(&mut self, combine: fn(Vec<Expr>) -> Expr) -> Result<Expr, Malformed> {
        let mut items = Vec::new();
        while !self.eat(&Token::Close) {
            if !self.eat(&Token::Comma) {
                items.push(self.expression(false)?);
            }
        }
        if items.is_empty() {
            return Err(Malformed);
        }
        Ok(join(items, combine))
    }

    fn near_call(&mut self) -> Result<Expr, Malformed> {
        if !self.eat(&Token::Open) {
            return Err(Malformed);
        }
        let mut patterns = Vec::new();
        while !self.eat(&Token::Close) {
            match self.peek() {
                Some(Token::Comma) => {}
                Some(Token::Term(term)) => {
                    if !is_blank(term) {
                        patterns.push(Pattern::new(term, true, &PYTHON));
                    }
                }
                _ => return Err(Malformed),
            }
            self.pos += 1;
        }
        if patterns.len() < 2 {
            return Err(Malformed);
        }
        Ok(Expr::Near(patterns))
    }
}

fn join(mut items: Vec<Expr>, combine: fn(Vec<Expr>) -> Expr) -> Expr {
    match items.pop() {
        Some(only) if items.is_empty() => only,
        Some(last) => {
            items.push(last);
            combine(items)
        }
        None => Expr::Never,
    }
}

// ---------------------------------------------------------------------------
// Public API

/// A compiled search query.
#[derive(Clone, Debug)]
pub struct Query {
    gap: usize,
    empty: bool,
    expression: Expr,
    terms: Vec<Term>,
    term_patterns: Vec<Pattern>,
    near_groups: Vec<Vec<Term>>,
    near_patterns: Vec<Vec<Pattern>>,
    preview_terms: Vec<Pattern>,
    preview_groups: Vec<Vec<Pattern>>,
}

impl Query {
    /// Compile `text`. Surrounding white space is ignored, as in the search
    /// box. A malformed query matches files containing all of its terms.
    /// `near_gap` is the largest word distance inside `NEAR(...)` (50 in the
    /// default settings).
    pub fn new(text: &str, near_gap: usize) -> Self {
        let tokens = tokenize(py_strip(text));
        let terms = extract_terms(&tokens);
        let near_groups = extract_near_groups(&tokens);
        let compile = |terms: &[Term], near: bool, dialect: &Dialect| -> Vec<Pattern> {
            terms
                .iter()
                .map(|term| Pattern::new(term, near, dialect))
                .collect()
        };
        let term_patterns = compile(&terms, false, &PYTHON);

        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            depth: 0,
        };
        let expression = match parser.expression(true) {
            Ok(expression) if parser.pos == tokens.len() => expression,
            _ => Expr::All(term_patterns.iter().cloned().map(Expr::Term).collect()),
        };

        // The preview script drops terms that JavaScript considers blank.
        let visible = |term: &&Term| !term.text.chars().all(js_is_space);
        let preview_terms: Vec<Term> = terms.iter().filter(visible).cloned().collect();
        let preview_groups = near_groups
            .iter()
            .map(|group| group.iter().filter(visible).cloned().collect::<Vec<_>>())
            .filter(|group| group.len() >= 2)
            .map(|group| compile(&group, true, &PREVIEW))
            .collect();

        Self {
            gap: near_gap,
            empty: tokens.is_empty(),
            expression,
            term_patterns,
            near_patterns: near_groups
                .iter()
                .map(|group| compile(group, true, &PYTHON))
                .collect(),
            preview_terms: compile(&preview_terms, false, &PREVIEW),
            preview_groups,
            terms,
            near_groups,
        }
    }

    /// Whether the query contains no tokens. An empty query matches everything.
    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// Unique non-blank terms, longest first.
    pub fn terms(&self) -> Vec<Term> {
        self.terms.clone()
    }

    /// Terms of each complete `NEAR(...)` call, in query order.
    pub fn near_groups(&self) -> Vec<Vec<Term>> {
        self.near_groups.clone()
    }

    /// Whether a file matches. Inline image data is ignored.
    pub fn matches(&self, file_name: &str, content: &str) -> bool {
        self.matches_stripped(file_name, &strip_inline_image_data_uris(content, false))
    }

    /// The number shown beside a file: 0 if it does not match, otherwise its
    /// hits in name and content (or its NEAR windows), and at least 1.
    pub fn hit_count(&self, file_name: &str, content: &str) -> usize {
        self.evaluate(file_name, content).unwrap_or(0)
    }

    /// [`matches`](Self::matches) and [`hit_count`](Self::hit_count) in one
    /// pass: `None` if the file does not match.
    pub fn evaluate(&self, file_name: &str, content: &str) -> Option<usize> {
        let content = strip_inline_image_data_uris(content, false);
        self.matches_stripped(file_name, &content)
            .then(|| self.count_stripped(file_name, &content).max(1))
    }

    /// Whether a *matching* file's name is shown as a match (yellow): any term
    /// occurs in the name, regardless of operators such as NOT.
    pub fn filename_matches(&self, file_name: &str) -> bool {
        self.term_patterns.iter().any(|p| p.is_match(file_name))
    }

    /// Byte ranges to highlight in one document's text: every term, or only the
    /// terms inside NEAR windows if the query has any `NEAR(...)` group.
    pub fn highlight_ranges(&self, text: &str) -> Vec<Range<usize>> {
        self.highlight_segments(&[text]).pop().unwrap_or_default()
    }

    /// Like [`highlight_ranges`](Self::highlight_ranges) for a document split
    /// into text runs (the preview's text nodes). Terms match within one run;
    /// NEAR windows span runs. Ranges are relative to their own run.
    pub fn highlight_segments(&self, segments: &[&str]) -> Vec<Vec<Range<usize>>> {
        let mut result = vec![Vec::new(); segments.len()];
        if self.preview_terms.is_empty() {
            return result;
        }
        let shown: Vec<bool> = segments
            .iter()
            .map(|text| !text.chars().all(js_is_space))
            .collect();
        let mut offsets = vec![0; segments.len()];
        let mut windows = Vec::new();
        if !self.preview_groups.is_empty() {
            let mut full = String::with_capacity(segments.iter().map(|s| s.len() + 1).sum());
            for (index, text) in segments.iter().enumerate().filter(|(i, _)| shown[*i]) {
                offsets[index] = full.len();
                full.push_str(text);
                full.push('\n');
            }
            let groups: Vec<&[Pattern]> = self.preview_groups.iter().map(Vec::as_slice).collect();
            windows = near_windows(&full, &groups, self.gap, &PREVIEW, false);
            if windows.is_empty() {
                return result;
            }
        }
        // Windows of one group ascend and never overlap.
        let by_group: Vec<Vec<Window>> = (0..self.preview_groups.len())
            .map(|group| windows.iter().filter(|w| w.group == group).copied().collect())
            .collect();
        for (index, text) in segments.iter().enumerate().filter(|(i, _)| shown[*i]) {
            let mut found = Vec::new();
            if self.preview_groups.is_empty() {
                for pattern in &self.preview_terms {
                    found.extend(pattern.find_iter(text));
                }
            }
            let offset = offsets[index];
            for (patterns, windows) in self.preview_groups.iter().zip(&by_group) {
                let near_run = windows.partition_point(|w| w.end <= offset);
                if windows
                    .get(near_run)
                    .is_none_or(|w| w.start >= offset + text.len())
                {
                    continue;
                }
                for pattern in patterns {
                    found.extend(pattern.find_iter(text).filter(|(start, end)| {
                        let next = windows.partition_point(|w| w.end < offset + end);
                        windows.get(next).is_some_and(|w| w.start <= offset + start)
                    }));
                }
            }
            found.sort_unstable_by_key(|(start, end)| (*start, std::cmp::Reverse(*end)));
            let mut last_end = 0;
            for (start, end) in found {
                if start >= last_end {
                    result[index].push(start..end);
                    last_end = end;
                }
            }
        }
        result
    }

    /// Byte ranges of the qualifying `NEAR(...)` windows used for matching and
    /// counting, in document order.
    pub fn near_windows(&self, text: &str) -> Vec<Range<usize>> {
        let groups: Vec<&[Pattern]> = self.near_patterns.iter().map(Vec::as_slice).collect();
        near_windows(text, &groups, self.gap, &PYTHON, false)
            .into_iter()
            .map(|w| w.start..w.end)
            .collect()
    }

    fn matches_stripped(&self, name: &str, content: &str) -> bool {
        self.holds(&self.expression, name, content)
    }

    fn holds(&self, expression: &Expr, name: &str, content: &str) -> bool {
        match expression {
            Expr::Never => false,
            Expr::Term(pattern) => pattern.is_match(name) || pattern.is_match(content),
            Expr::Near(patterns) => {
                let stream = near_stream(name, content);
                !near_windows(&stream, &[patterns], self.gap, &PYTHON, true).is_empty()
            }
            Expr::Not(operand) => !self.holds(operand, name, content),
            Expr::All(items) => items.iter().all(|item| self.holds(item, name, content)),
            Expr::Any(items) => items.iter().any(|item| self.holds(item, name, content)),
        }
    }

    fn count_stripped(&self, name: &str, content: &str) -> usize {
        if !self.near_groups.is_empty() {
            return self.near_windows(&near_stream(name, content)).len();
        }
        let mut joined = None;
        self.term_patterns
            .iter()
            .map(|pattern| {
                if pattern.has_newline {
                    // Only such a term can match across the name separator.
                    let joined = joined.get_or_insert_with(|| format!("{name}\n{content}"));
                    pattern.find_iter(joined).count()
                } else {
                    pattern.find_iter(name).count() + pattern.find_iter(content).count()
                }
            })
            .sum()
    }
}

/// NEAR treats the file name as the document's first line.
fn near_stream<'a>(name: &'a str, content: &'a str) -> Cow<'a, str> {
    match (name.is_empty(), content.is_empty()) {
        (_, true) => Cow::Borrowed(name),
        (true, false) => Cow::Borrowed(content),
        (false, false) => Cow::Owned(format!("{name}\n{content}")),
    }
}

/// Remove inline image payloads (`data:image/...;base64,...`) before searching.
///
/// Each payload becomes one space, or with `preserve_line_structure` spaces and
/// the original line breaks so that byte offsets stay valid.
pub fn strip_inline_image_data_uris(text: &str, preserve_line_structure: bool) -> Cow<'_, str> {
    static DATA_URI: LazyLock<Option<Regex>> = LazyLock::new(|| {
        // Python's IGNORECASE classes, spelled out.
        let mut source = String::new();
        let literal = |text: &str, source: &mut String| {
            for c in text.chars() {
                push_class(source, &py_case_class(c));
            }
        };
        let letters = r"a-zA-Z0-9\x{130}\x{131}\x{17f}\x{212a}";
        literal("data:image/", &mut source);
        source.push_str(&format!(r"[{letters}.+\-]+"));
        literal(";base64,", &mut source);
        source.push_str(&format!(r"[{letters}+/=_\r\n\-]+"));
        Regex::new(&source).ok()
    });
    let Some(regex) = DATA_URI.as_ref() else {
        return Cow::Borrowed(text);
    };
    if !preserve_line_structure {
        return regex.replace_all(text, " ");
    }
    regex.replace_all(text, |found: &regex::Captures| {
        found[0]
            .bytes()
            .map(|b| if matches!(b, b'\r' | b'\n') { b as char } else { ' ' })
            .collect::<String>()
    })
}
