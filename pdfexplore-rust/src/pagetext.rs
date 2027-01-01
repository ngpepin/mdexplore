//! What the viewer needs from the text of a page: places of characters, the
//! character at a point, words and lines, and text to copy.
use crate::textlayer::{PageText, Run, Span};
use std::ops::Range;

type Point = [f32; 2];

/// A piece of a line of text, in the page's own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    /// Lower left, lower right, upper right, upper left, seen along the line.
    pub corners: [Point; 4],
}

impl Quad {
    pub fn center(&self) -> Point {
        let mean = |i: usize| self.corners.iter().map(|c| c[i]).sum::<f32>() / 4.0;
        [mean(0), mean(1)]
    }
}

fn add(a: Point, b: Point, factor: f32) -> Point {
    [a[0] + b[0] * factor, a[1] + b[1] * factor]
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

/// The direction in which a piece of text is written on the page, which for
/// right-to-left text is not that of its characters in reading order.
fn direction(spans: &[Span]) -> Option<Point> {
    let long = |s: &Span| (s.end[0] - s.start[0]).hypot(s.end[1] - s.start[1]);
    let widest = spans.iter().max_by(|a, b| long(a).total_cmp(&long(b)))?;
    let length = long(widest);
    (length > 0.0).then(|| [(widest.end[0] - widest.start[0]) / length, (widest.end[1] - widest.start[1]) / length])
}

/// The stretches of the line that characters take up, measured along it from
/// the start of the first one. Reading order may jump within a line of
/// right-to-left text; other text takes up one stretch.
fn stretches(spans: &[Span], along: Point) -> Vec<(f32, f32)> {
    let Some(first) = spans.first() else { return Vec::new() };
    let place = |p: Point| dot([p[0] - first.start[0], p[1] - first.start[1]], along);
    let parts = spans.iter().map(|s| (place(s.start).min(place(s.end)), place(s.start).max(place(s.end))));
    let mut out: Vec<(f32, f32)> = parts.collect();
    let turns = out.windows(2).any(|w| w[1].0 < w[0].0 - 0.01);
    if !turns {
        let last = spans.last().map_or(0.0, |s| place(s.end));
        return vec![(0.0, last)];
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    let gap = out.iter().map(|(a, b)| b - a).fold(0.0, f32::max) * 0.5;
    out.dedup_by(|next, last| {
        let joined = next.0 <= last.1 + gap;
        if joined {
            last.1 = last.1.max(next.1);
        }
        joined
    });
    out
}

/// Rectangles for each run of text that a range touches.
pub fn quads(text: &PageText, range: &Range<usize>) -> Vec<Quad> {
    let first = text.runs.partition_point(|r| r.end <= range.start);
    let touched = text.runs[first..].iter().take_while(|r| r.start < range.end);
    let quads = |run: &Run| {
        let part = range.start.max(run.start)..range.end.min(run.end).min(text.spans.len());
        let spans = if part.is_empty() { &[][..] } else { &text.spans[part] };
        let (up, down) = (run.ascent, run.ascent - 1.0);
        let (upward, along) = (run.up, direction(spans).unwrap_or_default());
        let quad = move |(from, to): (f32, f32)| {
            let (from, to) = (add(spans[0].start, along, from), add(spans[0].start, along, to));
            let corners = [add(from, upward, down), add(to, upward, down), add(to, upward, up), add(from, upward, up)];
            (from != to).then_some(Quad { corners })
        };
        let stretches = if along == [0.0; 2] { Vec::new() } else { stretches(spans, along) };
        stretches.into_iter().filter_map(quad)
    };
    touched.flat_map(quads).collect()
}

/// A place in the text near a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The boundary between two characters that is closest.
    pub boundary: usize,
    /// The character under the point, or the nearest one.
    pub unit: usize,
    /// Whether the point is on the text.
    pub inside: bool,
}

pub fn hit(text: &PageText, at: Point) -> Option<Hit> {
    let mut best: Option<(f32, &Run, f32, bool)> = None;
    for run in text.runs.iter().filter(|r| r.start < r.end && r.end <= text.spans.len()) {
        let spans = &text.spans[run.start..run.end];
        let height = run.up[0].hypot(run.up[1]);
        let Some(along) = direction(spans).filter(|_| height > 0.0) else { continue };
        let taken = stretches(spans, along);
        let (Some(first), Some(last)) = (taken.first(), taken.last()) else { continue };
        let away = [at[0] - spans[0].start[0], at[1] - spans[0].start[1]];
        let t = dot(away, along);
        let v = dot(away, run.up) / height;
        let (low, high) = ((run.ascent - 1.0) * height, run.ascent * height);
        let beside = (first.0 - t).max(t - last.1).max(0.0);
        let above = (low - v).max(v - high).max(0.0);
        // A line at the same height is nearer than one above or below.
        let distance = above * 4.0 + beside * 0.05;
        if best.is_none_or(|b| distance < b.0) {
            best = Some((distance, run, t, beside == 0.0 && above == 0.0));
        }
    }
    let (_, run, t, inside) = best?;
    let from = text.spans[run.start].start;
    let along = direction(&text.spans[run.start..run.end])?;
    let place = |p: Point| dot([p[0] - from[0], p[1] - from[1]], along);
    let mut found = (f32::INFINITY, run.start);
    for unit in run.start..run.end {
        let span = &text.spans[unit];
        let (a, b) = (place(span.start), place(span.end));
        let distance = (a.min(b) - t).max(t - a.max(b)).max(0.0);
        if distance < found.0 {
            found = (distance, unit);
        }
    }
    let unit = found.1;
    let span = &text.spans[unit];
    let after = (place(span.end) - t).abs() < (place(span.start) - t).abs();
    // The next character may be on the other side.
    let near = [unit.wrapping_sub(1), unit, unit + 1].map(|n| (run.start..run.end).contains(&n).then(|| place(text.spans[n].start)));
    let backwards = match near {
        [_, Some(own), Some(next)] => next < own - 0.01,
        [Some(before), Some(own), None] => own < before - 0.01,
        _ => false,
    };
    let after = after != backwards;
    let mut boundary = unit + usize::from(after);
    if text.units.get(boundary).is_some_and(|u| (0xdc00..0xe000).contains(u)) {
        // Not into the middle of a character.
        boundary += 1;
    }
    Some(Hit { boundary, unit, inside })
}

/// The start of the line a unit is in.
fn line_start(text: &PageText, unit: usize) -> usize {
    let before = text.runs.iter().take_while(|r| r.end <= unit).filter(|r| r.ends_line);
    before.last().map_or(0, |r| r.end)
}

/// The line of text around a unit.
pub fn line(text: &PageText, unit: usize) -> Range<usize> {
    let end = text.runs.iter().find(|r| r.end > unit && r.ends_line).map_or(text.units.len(), |r| r.end);
    line_start(text, unit)..end
}

/// The word around a unit, or the character itself if it is no part of a word.
pub fn word(text: &PageText, unit: usize) -> Range<usize> {
    let line = line(text, unit);
    let units = &text.units[line.clone()];
    let mut from = line.start;
    let mut word: Option<Range<usize>> = None;
    for c in char::decode_utf16(units.iter().copied()) {
        let c = c.unwrap_or(' ');
        let to = from + c.len_utf16();
        if c.is_alphanumeric() || matches!(c, '_' | '\'' | '\u{2019}') || unicode_general_category::get_general_category(c) == unicode_general_category::GeneralCategory::NonspacingMark {
            word = Some(word.map_or(from, |w| w.start)..to);
        } else {
            if (from..to).contains(&unit) {
                return from..to;
            }
            if let Some(found) = word.take().filter(|w| w.contains(&unit)) {
                return found;
            }
        }
        from = to;
    }
    word.filter(|w| w.contains(&unit)).unwrap_or(unit..unit + 1)
}

/// The text of a range, with a new line where one ends.
pub fn copied(text: &PageText, range: &Range<usize>) -> String {
    let range = range.start..range.end.min(text.units.len());
    let mut out = String::new();
    let mut from = range.start;
    for end in text.runs.iter().filter(|r| r.ends_line).map(|r| r.end) {
        if end > from && end < range.end {
            out.push_str(&String::from_utf16_lossy(&text.units[from..end]));
            out.push('\n');
            from = end;
        }
    }
    if from < range.end {
        out.push_str(&String::from_utf16_lossy(&text.units[from..range.end]));
    }
    out
}

/// A range without the spaces at its ends.
pub fn trimmed(text: &PageText, range: Range<usize>) -> Range<usize> {
    let space = |unit: &u16| char::from_u32(u32::from(*unit)).is_some_and(char::is_whitespace);
    let units = &text.units[range.start..range.end.min(text.units.len())];
    let front = units.iter().take_while(|u| space(u)).count();
    let back = units.iter().skip(front).rev().take_while(|u| space(u)).count();
    range.start + front..range.start + units.len() - back
}

/// Join the pieces of one line, seen on a page that is not turned.
pub fn merge_lines(quads: Vec<Quad>) -> Vec<Quad> {
    let mut out: Vec<Quad> = Vec::new();
    for quad in quads {
        if let Some(last) = out.last_mut() {
            let ([_, b, c, _], [a2, b2, c2, d2]) = (last.corners, quad.corners);
            let level = (b[1] - a2[1]).abs().max((c[1] - d2[1]).abs());
            let height = (c[1] - b[1]).abs();
            let flat = (last.corners[0][1] - b[1]).abs() < 0.01 && (a2[1] - b2[1]).abs() < 0.01;
            if flat && level <= height * 0.25 && (a2[0] - b[0]).abs() <= 0.5 {
                last.corners[1] = [b2[0], last.corners[0][1]];
                last.corners[2] = [c2[0], last.corners[3][1]];
                continue;
            }
        }
        out.push(quad);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{doc::Doc, sample::Builder, textlayer::Reader};

    fn sample() -> PageText {
        let mut pdf = Builder::default();
        pdf.lines(&["First line (with words).", "don't stop", "last"]);
        let doc = Doc::read(pdf.finish(), None).unwrap();
        Reader::default().page(doc.page(0))
    }

    fn find(text: &PageText, part: &str) -> Range<usize> {
        let at = text.string().find(part).unwrap();
        at..at + part.len()
    }

    #[test]
    fn points_lead_to_characters_and_back() {
        let text = sample();
        for part in ["First", "with", "stop", "last"] {
            let range = find(&text, part);
            let quad = quads(&text, &range)[0];
            let [x, y] = quad.center();
            let found = hit(&text, [x, y]).unwrap();
            assert!(found.inside && range.contains(&found.unit), "{part}");
            let start = hit(&text, [quad.corners[0][0] + 0.1, y]).unwrap();
            assert_eq!((start.boundary, start.unit), (range.start, range.start));
            let end = hit(&text, [quad.corners[1][0] - 0.1, y]).unwrap();
            assert_eq!((end.boundary, end.unit), (range.end, range.end - 1));
            assert_eq!(word(&text, found.unit), range);
        }
        // Beside, below and above the text.
        let last = find(&text, "last");
        let quad = quads(&text, &last)[0];
        assert_eq!(hit(&text, [600.0, quad.center()[1]]).unwrap(), Hit { boundary: last.end, unit: last.end - 1, inside: false });
        assert_eq!(hit(&text, [0.0, 0.0]).unwrap().boundary, last.start);
        assert_eq!(hit(&text, [0.0, 790.0]).unwrap().boundary, 0);
        assert_eq!(hit(&PageText::default(), [0.0, 0.0]), None);
    }

    #[test]
    fn right_to_left_text_is_marked_as_a_whole() {
        // Four letters, the first of them on the right, and a number to the left
        // of them that is read from left to right.
        let at = |x: f32| Span { start: [x, 0.0], end: [x + 10.0, 0.0] };
        let text = PageText {
            units: "\u{5d0}\u{5d1}\u{5d2}\u{5d3} 12".encode_utf16().collect(),
            spans: vec![at(60.0), at(50.0), at(40.0), at(30.0), at(20.0), at(0.0), at(10.0)],
            runs: vec![Run { start: 0, end: 7, up: [0.0, 10.0], ascent: 0.8, ends_line: true }],
        };
        let areas = |range: Range<usize>| {
            let mut found: Vec<(f32, f32)> = quads(&text, &range).iter().map(|q| (q.corners[0][0], q.corners[1][0])).collect();
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            found
        };
        assert_eq!(areas(0..4), [(30.0, 70.0)]);
        assert_eq!(areas(1..3), [(40.0, 60.0)]);
        assert_eq!(areas(0..1), [(60.0, 70.0)]);
        assert_eq!(areas(0..7), [(0.0, 70.0)]);
        // The first letter and the last digit, without what is between them.
        assert_eq!(areas(3..6), [(0.0, 10.0), (20.0, 40.0)]);
        let boundary = |x: f32| hit(&text, [x, 3.0]).unwrap().boundary;
        assert_eq!([boundary(69.0), boundary(61.0), boundary(31.0), boundary(1.0), boundary(19.0)], [0, 1, 4, 5, 7]);
    }

    #[test]
    fn words_lines_and_copies() {
        let text = sample();
        let whole = text.string();
        assert_eq!(whole, "First line (with words).don't stoplast");
        assert_eq!(&whole[word(&text, find(&text, "n't").start)], "don't");
        assert_eq!(&whole[word(&text, find(&text, "(").start)], "(");
        assert_eq!(&whole[line(&text, find(&text, "stop").start)], "don't stop");
        assert_eq!(copied(&text, &(6..whole.len())), "line (with words).\ndon't stop\nlast");
        assert_eq!(copied(&text, &find(&text, "don't stop")), "don't stop");
        assert_eq!(trimmed(&text, find(&text, " stop")), find(&text, "stop"));
        assert_eq!(quads(&text, &(0..whole.len())).len(), 3);
        assert!(quads(&text, &(4..4)).is_empty() && quads(&text, &(900..950)).is_empty());
    }
}
