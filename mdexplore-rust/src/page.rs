//! Splits a continuous layout into pages without re-arranging it: each page
//! shows one vertical slice.
use crate::layout::{Item, Laid, Section};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Page {
    pub y0: f32,
    pub y1: f32,
    /// Section shown alone on a landscape page, with any heading before it.
    pub landscape: Option<usize>,
    /// Table header repeated above the slice.
    pub header: Option<(f32, f32)>,
}

impl Page {
    fn new(y0: f32, y1: f32) -> Self {
        Self { y0, y1, landscape: None, header: None }
    }

    pub fn header_height(&self) -> f32 {
        self.header.map_or(0.0, |(y0, y1)| y1 - y0 - 1.0)
    }
}

pub struct Rules<'a> {
    pub height: f32,
    /// Move top-level blocks to the next page whole whenever they fit on one.
    pub whole: bool,
    pub repeat_headers: bool,
    pub landscape: &'a dyn Fn(&Section) -> bool,
}

pub fn paginate(laid: &Laid, rules: &Rules<'_>) -> Vec<Page> {
    let sections = &laid.sections;
    let mut pages = Vec::new();
    let mut start = sections.first().map_or(0.0, |s| s.y0);
    // First section that begins on the current page.
    let mut opened = 0;
    let mut index = 0;
    let mut header = None;
    while index < sections.len() {
        let section = &sections[index];
        if (rules.landscape)(section) {
            let lead = lead_in(sections, index, opened);
            // A line on a page of its own divides nothing.
            let empty = sections[opened..lead].iter().all(|s| s.divider) && header.is_none();
            if sections[lead].y0 > start + 0.5 && !empty {
                pages.push(Page { header, ..Page::new(start, sections[lead].y0) });
            }
            pages.push(Page { landscape: Some(index), ..Page::new(sections[lead].y0, section.y1) });
            index += 1;
            opened = index;
            header = None;
            start = sections.get(index).map_or(section.y1, |s| s.y0);
            continue;
        }
        let room = rules.height - header.map_or(0.0, |(y0, y1): (f32, f32)| y1 - y0);
        if section.y1 <= start + room + 0.5 {
            index += 1;
            continue;
        }
        let limit = start + room;
        let height = section.y1 - section.y0;
        let fits = height <= rules.height;
        let lead = lead_in(sections, index, opened);
        let lead_y = sections[lead].y0;
        let can_move = lead_y > start + 0.5;
        let cut = if fits && (rules.whole || section.keep) { None } else { best_cut(section, start, limit, !fits) };
        let at = match cut {
            Some(cut) => cut,
            None if can_move => lead_y,
            // An oversize item.
            None => between_lines(laid, start, limit),
        };
        if at <= section.y0 + 0.5 {
            // The block, with its headings, starts the next page.
            opened = lead;
            index = lead;
        } else {
            opened = index;
        }
        pages.push(Page { header, ..Page::new(start, at) });
        start = at;
        // The outermost table that continues on the next page.
        let continues = |(y0, y1, end): &&(f32, f32, f32)| {
            rules.repeat_headers && at >= *y1 - 1.5 && at < *end - 0.5 && y1 - y0 < rules.height / 3.0
        };
        header = section.headers.iter().rev().find(continues).map(|(y0, y1, _)| (*y0, *y1));
    }
    let end = sections.last().map_or(laid.height, |s| s.y1);
    let only_line = pages.last().is_some_and(|p| p.landscape.is_some()) && sections[opened..].iter().all(|s| s.divider);
    if (end > start + 0.5 && !only_line) || pages.is_empty() {
        pages.push(Page { header, ..Page::new(start, end.max(start)) });
    }
    pages
}

/// Headings directly before a section travel with it.
fn lead_in(sections: &[Section], index: usize, opened: usize) -> usize {
    let mut lead = index;
    while lead > opened && sections[lead - 1].keep_next {
        lead -= 1;
    }
    lead
}

/// Last allowed cut before the limit, leaving at least two lines on each side.
fn best_cut(section: &Section, start: f32, limit: f32, forced: bool) -> Option<f32> {
    let cuts = &section.cuts;
    let last = cuts.partition_point(|c| *c <= limit + 0.5);
    let (mut from, mut to) = (usize::from(cuts.len() > 2), last);
    if cuts.len() > 2 {
        to = to.min(cuts.len() - 1);
    }
    if forced && cuts[from.min(last)..to.max(from.min(last))].iter().all(|c| *c <= start + 0.5) {
        (from, to) = (0, last);
    }
    cuts.get(from..to)?.iter().rev().copied().find(|c| *c > start + 0.5 && *c > section.y0 + 0.5)
}

/// Where to divide an item without allowed cuts, such as a table row taller
/// than a page: above the lowest line that would not fit. Only pictures larger
/// than a page are sliced.
fn between_lines(laid: &Laid, start: f32, limit: f32) -> f32 {
    let near = |y0: f32, y1: f32| y1 > start && y0 < limit + 1.0;
    let mut solid: Vec<(f32, f32)> = laid
        .lines
        .iter()
        .map(|l| (l.rect.y, l.rect.bottom()))
        .filter(|(y0, y1)| near(*y0, *y1))
        .collect();
    solid.extend(laid.visible(start, limit).into_iter().filter_map(|i| match &laid.entries[i as usize].item {
        Item::Media { rect, .. } if rect.h < limit - start => Some((rect.y, rect.bottom())),
        _ => None,
    }));
    let clear = |y: f32| y > start + (limit - start) / 4.0 && y <= limit + 0.5 && solid.iter().all(|(y0, y1)| *y0 > y - 1.0 || *y1 < y + 1.0);
    if clear(limit) {
        return limit;
    }
    solid.iter().map(|(y0, _)| *y0).filter(|y| clear(*y)).fold(None, |best: Option<f32>, y| Some(best.map_or(y, |b| b.max(y)))).unwrap_or(limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(y0: f32, y1: f32, cuts: &[f32]) -> Section {
        Section { y0, y1, keep: false, keep_next: false, divider: false, cuts: cuts.to_vec(), media: None, headers: Vec::new() }
    }

    fn pages(sections: Vec<Section>, height: f32, whole: bool) -> Vec<(f32, f32)> {
        let end = sections.last().unwrap().y1;
        let laid = Laid { sections, height: end, ..Default::default() };
        let rules = Rules { height, whole, repeat_headers: true, landscape: &|s| s.media.is_some() };
        paginate(&laid, &rules).iter().map(|p| (p.y0, p.y1)).collect()
    }

    #[test]
    fn long_paragraphs_split_at_lines() {
        let cuts: Vec<f32> = (1..10).map(|i| i as f32 * 20.0).collect();
        assert_eq!(pages(vec![section(0.0, 200.0, &cuts)], 90.0, false), [(0.0, 80.0), (80.0, 160.0), (160.0, 200.0)]);
    }

    #[test]
    fn headings_move_with_what_follows() {
        let mut heading = section(60.0, 80.0, &[]);
        heading.keep_next = true;
        let list = vec![section(0.0, 50.0, &[]), heading, section(85.0, 150.0, &[])];
        assert_eq!(pages(list, 100.0, false), [(0.0, 60.0), (60.0, 150.0)]);
    }

    #[test]
    fn whole_blocks_move_and_oversize_ones_slice() {
        let list = vec![section(0.0, 60.0, &[]), section(70.0, 130.0, &[90.0, 100.0, 110.0]), section(140.0, 400.0, &[])];
        assert_eq!(pages(list, 100.0, true), [(0.0, 70.0), (70.0, 140.0), (140.0, 240.0), (240.0, 340.0), (340.0, 400.0)]);
    }

    #[test]
    fn rows_taller_than_a_page_split_between_lines() {
        use crate::layout::{Line, Rect};
        let line = |x: f32, y: f32| Line { rect: Rect::new(x, y, 50.0, 20.0), stops: 0..0, raw: 0..0, gap: None, scroll: None, baseline: y + 15.0 };
        // The lines of the second column are a little lower.
        let lines = (0..11).flat_map(|i| [line(0.0, i as f32 * 20.0), line(60.0, i as f32 * 20.0 + 0.5)]).collect();
        let laid = Laid { sections: vec![section(0.0, 221.0, &[])], lines, height: 221.0, ..Default::default() };
        let rules = Rules { height: 90.0, whole: true, repeat_headers: true, landscape: &|_| false };
        let ends: Vec<f32> = paginate(&laid, &rules).iter().map(|p| p.y1).collect();
        assert_eq!(ends, [80.5, 160.5, 221.0]);
    }

    #[test]
    fn table_headers_repeat() {
        let cuts: Vec<f32> = (1..10).map(|i| i as f32 * 20.0).collect();
        let mut table = section(0.0, 200.0, &cuts);
        table.headers = vec![(0.0, 21.0, 200.0)];
        let laid = Laid { sections: vec![table.clone()], height: 200.0, ..Default::default() };
        let pages = paginate(&laid, &Rules { height: 100.0, whole: true, repeat_headers: true, landscape: &|_| false });
        let ends: Vec<_> = pages.iter().map(|p| (p.y1, p.header.is_some())).collect();
        assert_eq!(ends, [(100.0, false), (160.0, true), (200.0, true)]);
        // A small table at the start of a long list ends before the page does.
        table.headers = vec![(0.0, 21.0, 60.0)];
        let laid = Laid { sections: vec![table], height: 200.0, ..Default::default() };
        let pages = paginate(&laid, &Rules { height: 100.0, whole: true, repeat_headers: true, landscape: &|_| false });
        assert!(pages.iter().all(|p| p.header.is_none()));
    }

    #[test]
    fn landscape_sections_stand_alone() {
        let mut wide = section(50.0, 90.0, &[]);
        wide.media = Some(0);
        let list = vec![section(0.0, 40.0, &[]), wide, section(100.0, 120.0, &[])];
        assert_eq!(pages(list, 500.0, false), [(0.0, 50.0), (50.0, 90.0), (100.0, 120.0)]);
    }

    #[test]
    fn a_line_between_landscape_sections_gets_no_page() {
        let wide = |y0: f32| Section { media: Some(0), ..section(y0, y0 + 40.0, &[]) };
        let line = |y0: f32| Section { divider: true, ..section(y0, y0 + 1.0, &[]) };
        let heading = Section { keep_next: true, ..section(70.0, 90.0, &[]) };
        let list = vec![wide(0.0), line(50.0), heading, wide(100.0), line(150.0), section(160.0, 180.0, &[])];
        assert_eq!(pages(list, 500.0, false), [(0.0, 40.0), (70.0, 140.0), (150.0, 180.0)]);
        assert_eq!(pages(vec![wide(0.0), line(50.0)], 500.0, false), [(0.0, 40.0)]);
    }
}
