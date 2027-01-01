//! Draws comments that other programs left in a PDF file without saying what
//! they look like: highlighter strokes, underlines, shapes and frames of links.
use hayro::{
    kurbo::{Affine, BezPath, Circle, Point, Rect, Shape, Stroke},
    vello_cpu::{
        RenderContext,
        color::{AlphaColor, Srgb},
        peniko::{BlendMode, Compose, Mix},
    },
};
use hayro_syntax::{
    object::{Array, Dict, Name, Object, Rect as Area},
    page::Page,
};

type Color = AlphaColor<Srgb>;

fn numbers(dict: &Dict, key: &str) -> Vec<f64> {
    let items = dict.get::<Array>(key);
    items.iter().flat_map(|list| list.iter::<Object>()).filter_map(|item| number(&item)).collect()
}

fn number(item: &Object) -> Option<f64> {
    match item {
        Object::Number(n) => Some(n.as_f64()).filter(|n| n.is_finite()),
        _ => None,
    }
}

fn points(values: &[f64]) -> Vec<Point> {
    values.chunks_exact(2).map(|p| Point::new(p[0], p[1])).collect()
}

/// A colour of one, three or four parts: grey, RGB or CMYK.
fn color(dict: &Dict, key: &str, opacity: f64) -> Option<Color> {
    let parts: Vec<f64> = numbers(dict, key).into_iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let [r, g, b] = match parts[..] {
        [grey] => [grey; 3],
        [r, g, b] => [r, g, b],
        [c, m, y, k] => [c, m, y].map(|v| (1.0 - v) * (1.0 - k)),
        _ => return None,
    };
    Some(Color::new([r as f32, g as f32, b as f32, opacity as f32]))
}

fn has_appearance(dict: &Dict) -> bool {
    dict.get::<Dict>("AP").and_then(|looks| looks.get::<Object>("N")).is_some()
}

fn line(points: &[Point], close: bool) -> BezPath {
    let mut path = BezPath::new();
    for (n, point) in points.iter().enumerate() {
        if n == 0 { path.move_to(*point) } else { path.line_to(*point) }
    }
    if close && !points.is_empty() {
        path.close_path();
    }
    path
}

/// Corners in the order around the area, whichever order the file has.
fn around(corners: &[Point]) -> Vec<Point> {
    let count = corners.len() as f64;
    let middle = Point::new(corners.iter().map(|p| p.x).sum::<f64>() / count, corners.iter().map(|p| p.y).sum::<f64>() / count);
    let mut sorted = corners.to_vec();
    sorted.sort_by(|a, b| (*a - middle).atan2().total_cmp(&(*b - middle).atan2()));
    sorted
}

/// How a highlighter mixes its colour with the page.
pub fn film() -> BlendMode {
    BlendMode::new(Mix::Multiply, Compose::SrcOver)
}

/// Whether a page has highlights that come with an appearance of their own.
pub fn has_highlight(page: &Page<'_>) -> bool {
    let all = page.raw().get::<Array>("Annots");
    let marks = |dict: &Dict| dict.get::<Name>("Subtype").is_some_and(|kind| &*kind == b"Highlight");
    all.is_some_and(|all| all.filter_iter::<Dict>().any(|dict| marks(&dict) && has_appearance(&dict)))
}

/// Draw them on a page drawn with `matrix`.
pub fn draw(page: &Page<'_>, context: &mut RenderContext, matrix: Affine) {
    let Some(all) = page.raw().get::<Array>("Annots") else { return };
    let mut first = true;
    for dict in all.filter_iter::<Dict>() {
        let hidden = dict.get::<i32>("F").unwrap_or(0) & (2 | 32) != 0;
        let Some(kind) = dict.get::<Name>("Subtype").filter(|_| !hidden && !has_appearance(&dict)) else { continue };
        if std::mem::take(&mut first) {
            context.reset_mask();
            context.set_transform(matrix);
        }
        comment(&dict, &kind, context);
        context.set_blend_mode(BlendMode::default());
    }
}

fn comment(dict: &Dict, kind: &[u8], context: &mut RenderContext) {
    let opacity = dict.get::<f64>("CA").unwrap_or(1.0).clamp(0.0, 1.0);
    let border = numbers(dict, "Border");
    let given = dict.get::<Dict>("BS").and_then(|style| style.get::<f64>("W")).or(border.get(2).copied());
    let width = given.unwrap_or(1.0).clamp(0.0, 100.0);
    let ink = color(dict, "C", opacity);
    let quads: Vec<Vec<Point>> = numbers(dict, "QuadPoints").chunks_exact(8).map(points).collect();
    let area = dict.get::<Area>("Rect").map(|r| Rect::new(r.x0, r.y0, r.x1, r.y1).abs());
    let mut stroke = |path: &BezPath, color: Color, width: f64| {
        context.set_paint(color);
        context.set_stroke(Stroke::new(width));
        context.stroke_path(path);
    };
    let black = Color::new([0.0, 0.0, 0.0, opacity as f32]);
    match kind {
        b"Highlight" => {
            context.set_blend_mode(film());
            context.set_paint(ink.unwrap_or(Color::new([1.0, 1.0, 0.0, opacity as f32])));
            for quad in quads {
                context.fill_path(&line(&around(&quad), true));
            }
        }
        b"Underline" | b"Squiggly" | b"StrikeOut" => {
            for quad in quads {
                // The upper corners come first, then the lower ones.
                let height = (quad[0] - quad[2]).hypot();
                let up = if kind == b"StrikeOut" { 0.5 } else { 0.08 };
                let ends = [quad[2].lerp(quad[0], up), quad[3].lerp(quad[1], up)];
                stroke(&line(&ends, false), ink.unwrap_or(black), (height * 0.06).clamp(0.5, 3.0));
            }
        }
        b"Square" | b"Circle" => {
            let Some(area) = area else { return };
            let area = area.inset(-width / 2.0);
            if area.width() <= 0.0 || area.height() <= 0.0 {
                return;
            }
            let path = if kind == b"Square" {
                area.to_path(0.1)
            } else {
                let round = Affine::translate(area.center().to_vec2())
                    * Affine::scale_non_uniform(area.width() / 2.0, area.height() / 2.0);
                round * Circle::new(Point::ZERO, 1.0).to_path(0.001)
            };
            if let Some(inside) = color(dict, "IC", opacity) {
                context.set_paint(inside);
                context.fill_path(&path);
            }
            if let Some(ink) = ink.filter(|_| width > 0.0) {
                context.set_paint(ink);
                context.set_stroke(Stroke::new(width));
                context.stroke_path(&path);
            }
        }
        b"Line" => stroke(&line(&points(&numbers(dict, "L")), false), ink.unwrap_or(black), width),
        b"PolyLine" | b"Polygon" => {
            let path = line(&points(&numbers(dict, "Vertices")), kind == b"Polygon");
            stroke(&path, ink.unwrap_or(black), width);
        }
        b"Ink" => {
            let Some(strokes) = dict.get::<Array>("InkList") else { return };
            for part in strokes.filter_iter::<Array>() {
                let values: Vec<f64> = part.iter::<Object>().filter_map(|item| number(&item)).collect();
                stroke(&line(&points(&values), false), ink.unwrap_or(black), width);
            }
        }
        // Frames around links, but only if the file asks for one.
        b"Link" => {
            if let (Some(ink), Some(area), Some(width)) = (ink, area, given.filter(|w| *w > 0.0)) {
                stroke(&area.to_path(0.1), ink, width);
            }
        }
        _ => {}
    }
}
