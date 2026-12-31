//! Where pages are placed for each layout and zoom, with the distances pdf.js
//! uses, so that saved positions mean the same in both programs.
use crate::state::{MAX_SCALE, MIN_SCALE, Pages, Scale};

/// Pixels of a point (1/72 inch) at scale 1.
pub const PIXELS: f64 = 96.0 / 72.0;
/// Between two pages, and before the first one.
pub const GAP: f64 = 11.0;
const EDGE: f64 = 10.0;
/// Kept free beside a page that fills the width, and above and below one that
/// fills the height.
const SIDES: f64 = 40.0;
const ENDS: f64 = 5.0;
const THREE_UP: f64 = 3.0;
const SIX_UP: f64 = 6.3;

/// A rectangle in the scrolled area.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Area {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Area {
    pub fn right(&self) -> f64 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }

    pub fn center(&self) -> [f64; 2] {
        [self.x + self.w / 2.0, self.y + self.h / 2.0]
    }

    /// How far a point is outside.
    pub fn distance(&self, [x, y]: [f64; 2]) -> f64 {
        let beyond = |at: f64, from: f64, to: f64| (from - at).max(at - to).max(0.0);
        beyond(x, self.x, self.right()).hypot(beyond(y, self.y, self.bottom()))
    }

    /// The part of this rectangle that lies in another one.
    pub fn share_in(&self, other: &Area) -> f64 {
        let w = (self.right().min(other.right()) - self.x.max(other.x)).max(0.0);
        let h = (self.bottom().min(other.bottom()) - self.y.max(other.y)).max(0.0);
        w * h / (self.w * self.h).max(1.0)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Placement {
    pub pages: Vec<Area>,
    pub size: [f64; 2],
}

fn on_screen(size: [f64; 2], scale: f64) -> [f64; 2] {
    size.map(|side| (side * scale * PIXELS).round().max(1.0))
}

/// Place pages of these sizes, in points, in an area `width` pixels wide.
pub fn place(sizes: &[[f64; 2]], pages: Pages, scale: f64, width: f64) -> Placement {
    let sizes: Vec<[f64; 2]> = sizes.iter().map(|s| on_screen(*s, scale)).collect();
    let mut rows: Vec<std::ops::Range<usize>> = Vec::new();
    match pages {
        Pages::Single => rows.extend((0..sizes.len()).map(|n| n..n + 1)),
        Pages::Two => {
            rows.push(0..sizes.len().min(1));
            rows.extend((1..sizes.len()).step_by(2).map(|n| n..(n + 2).min(sizes.len())));
        }
        Pages::Three | Pages::Six => {
            let mut from = 0;
            let mut used = 0.0;
            for (n, size) in sizes.iter().enumerate() {
                // Rounding must not push the last page of a row to the next one.
                if n > from && used + size[0] + GAP > width - 7.0 + 3.0 {
                    rows.push(from..n);
                    (from, used) = (n, 0.0);
                }
                used += size[0] + GAP;
            }
            rows.push(from..sizes.len());
        }
    }
    let mut out = Placement { pages: Vec::with_capacity(sizes.len()), size: [width, 0.0] };
    let mut y = EDGE;
    for row in rows.into_iter().filter(|r| !r.is_empty()) {
        let row = &sizes[row];
        let height = row.iter().map(|s| s[1]).fold(0.0, f64::max);
        let wide: f64 = row.iter().map(|s| s[0]).sum::<f64>() + GAP * (row.len() - 1) as f64;
        let mut x = ((width - wide) / 2.0).max(EDGE - 1.0).round();
        // Rows that were allowed to be a little too wide need no scrolling.
        let needed = x + wide + EDGE - 1.0;
        if needed > width + 4.0 || (pages == Pages::Single && needed > width) {
            out.size[0] = out.size[0].max(needed);
        }
        for [w, h] in row {
            out.pages.push(Area { x, y: y + ((height - h) / 2.0).round(), w: *w, h: *h });
            x += w + GAP;
        }
        y += height + GAP;
    }
    out.size[1] = y - GAP + EDGE - 1.0;
    out
}

/// The scale at which one page of this size, in points, appears in `area`.
pub fn resolve(scale: Scale, size: [f64; 2], area: [f64; 2]) -> f64 {
    let width = (area[0] - SIDES) / (size[0] * PIXELS);
    let height = (area[1] - ENDS) / (size[1] * PIXELS);
    let found = match scale {
        Scale::PageWidth => width,
        Scale::PageHeight => height,
        Scale::PageFit => width.min(height),
        Scale::Number(n) => n,
    };
    if found.is_finite() { found.clamp(MIN_SCALE, MAX_SCALE) } else { 1.0 }
}

/// The scale of the pages in a layout. `zoom` is how much larger they are than
/// when the layout was chosen.
pub fn layout_scale(pages: Pages, scale: Scale, zoom: f64, size: [f64; 2], area: [f64; 2]) -> f64 {
    let wide = resolve(Scale::PageWidth, size, area);
    let found = match pages {
        Pages::Single => return resolve(scale, size, area),
        Pages::Two => wide / 2.0,
        Pages::Three => wide / THREE_UP,
        // In a narrow window the gaps need more room than that leaves.
        Pages::Six => (wide / SIX_UP).min((area[0] - 7.0 - 6.0 * GAP) / 6.0 / (size[0] * PIXELS)),
    };
    (found * zoom).clamp(MIN_SCALE, MAX_SCALE)
}

/// The page to keep when a layout changes: the one nearest to the middle of
/// `view`. Of facing pages it is the left one.
pub fn center_page(placed: &Placement, pages: Pages, view: &Area) -> usize {
    let [x, y] = view.center();
    let nearest = |distance: &dyn Fn(&Area) -> f64| {
        let all = placed.pages.iter().map(distance).enumerate();
        all.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, 0.0))
    };
    if pages != Pages::Two {
        return nearest(&|p| (p.center()[0] - x).hypot(p.center()[1] - y)).0;
    }
    let (_, least) = nearest(&|p| (p.center()[1] - y).abs());
    let lowest = placed.pages.iter().map(|p| p.h).fold(f64::INFINITY, f64::min);
    let close = least + (lowest * 0.1).max(2.0);
    placed.pages.iter().position(|p| (p.center()[1] - y).abs() <= close).unwrap_or(0)
}

/// The page of which most is visible; `before` stays while all of it is.
pub fn main_page(placed: &Placement, view: &Area, before: usize) -> usize {
    if placed.pages.get(before).is_some_and(|p| p.share_in(view) > 0.999) {
        return before;
    }
    let first = placed.pages.partition_point(|p| p.bottom() <= view.y);
    let mut best = (first.min(placed.pages.len().saturating_sub(1)), 0.0);
    for (n, page) in placed.pages.iter().enumerate().skip(first).take_while(|(_, p)| p.y < view.bottom()) {
        let share = page.share_in(view);
        if share > best.1 + 0.001 {
            best = (n, share);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const LETTER: [f64; 2] = [612.0, 792.0];

    #[test]
    fn single_pages_follow_each_other() {
        let area = [1000.0, 700.0];
        let scale = resolve(Scale::PageWidth, LETTER, area);
        let placed = place(&[LETTER; 3], Pages::Single, scale, area[0]);
        assert_eq!(placed.pages[0], Area { x: 20.0, y: 10.0, w: 960.0, h: 1242.0 });
        assert_eq!(placed.pages[1].y, 10.0 + 1242.0 + 11.0);
        assert_eq!(placed.size, [1000.0, 10.0 + 3.0 * 1242.0 + 2.0 * 11.0 + 9.0]);
        let wide = place(&[LETTER], Pages::Single, 2.0, area[0]);
        assert_eq!((wide.pages[0].x, wide.size[0]), (9.0, 1632.0 + 18.0));
        assert_eq!(resolve(Scale::PageFit, LETTER, area), (695.0 / 1056.0));
        assert_eq!(resolve(Scale::PageWidth, LETTER, [10.0, 10.0]), MIN_SCALE);
    }

    #[test]
    fn rows_hold_the_wanted_number_of_pages() {
        for width in (500..2600).step_by(37) {
            let area = [f64::from(width), 900.0];
            for (pages, count) in [(Pages::Three, 3), (Pages::Six, 6)] {
                let scale = layout_scale(pages, Scale::PageWidth, 1.0, LETTER, area);
                let placed = place(&[LETTER; 20], pages, scale, area[0]);
                let row = placed.pages.iter().filter(|p| p.y == placed.pages[0].y).count();
                assert!(row == count || scale == MIN_SCALE, "{width} {pages:?} {row}");
                assert!(placed.size[0] <= area[0] + 4.0);
            }
        }
        let scale = layout_scale(Pages::Three, Scale::PageWidth, 1.5, LETTER, [1000.0, 900.0]);
        assert_eq!(place(&[LETTER; 5], Pages::Three, scale, 1000.0).pages.iter().filter(|p| p.y == 10.0).count(), 2);
    }

    #[test]
    fn facing_pages_start_after_the_cover() {
        let area = [1200.0, 900.0];
        let scale = layout_scale(Pages::Two, Scale::PageWidth, 1.0, LETTER, area);
        let placed = place(&[LETTER; 6], Pages::Two, scale, area[0]);
        let rows: Vec<f64> = placed.pages.iter().map(|p| p.y).collect();
        assert!(rows[0] < rows[1] && rows[1] == rows[2] && rows[2] < rows[3] && rows[3] == rows[4] && rows[4] < rows[5]);
        assert_eq!(placed.pages[2].x - placed.pages[1].right(), GAP);
        let middle = Area { x: 0.0, y: rows[3] - 100.0, w: area[0], h: area[1] };
        assert_eq!(center_page(&placed, Pages::Two, &middle), 3);
        let start = Area { w: area[0], h: 500.0, ..Area::default() };
        assert_eq!(center_page(&placed, Pages::Two, &start), 0);
    }

    #[test]
    fn the_most_visible_page_is_current() {
        let placed = place(&[LETTER; 5], Pages::Single, 0.25, 800.0);
        let view = |y| Area { x: 0.0, y, w: 800.0, h: 600.0 };
        assert_eq!(main_page(&placed, &view(0.0), 0), 0);
        assert_eq!(main_page(&placed, &view(0.0), 1), 1);
        assert_eq!(main_page(&placed, &view(200.0), 0), 1);
        assert_eq!(main_page(&placed, &view(9999.0), 0), 4);
        assert_eq!(main_page(&Placement::default(), &view(0.0), 3), 0);
    }
}
