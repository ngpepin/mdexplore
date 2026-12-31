//! The text of a page, with the place of every character.
//!
//! A port of `getTextContent` in pdf.js 4.4.168. Highlights and notes are
//! stored as UTF-16 positions in the text it produces, so where it breaks
//! runs and puts in spaces has to stay exactly the same.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use hayro_syntax::{
    content::UntypedIter,
    object::{Dict, MaybeRef, Name, ObjRef, Object, Stream},
    page::Page,
};

use crate::{
    bidi,
    font::{self, Font, IDENTITY},
};

pub type Matrix = [f64; 6];

const UNIT: Matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
/// How deep form objects may contain each other.
const MAX_DEPTH: usize = 24;

/// `b` applied first, then `a`.
fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    [
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    ]
}

fn translate(m: &mut Matrix, x: f64, y: f64) {
    m[4] += m[0] * x + m[2] * y;
    m[5] += m[1] * x + m[3] * y;
}

/// Where a character starts and ends on its baseline, in page units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

/// A piece of text in one font along one line.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// Its characters in the page's text.
    pub start: usize,
    pub end: usize,
    /// From the bottom of the line to its top, and where the baseline is.
    pub up: [f32; 2],
    pub ascent: f32,
    /// The line ends after this run.
    pub ends_line: bool,
}

#[derive(Clone, Debug, Default)]
pub struct PageText {
    /// UTF-16, the unit in which positions are stored.
    pub units: Vec<u16>,
    /// The place of each unit.
    pub spans: Vec<Span>,
    pub runs: Vec<Run>,
}

impl PageText {
    pub fn string(&self) -> String {
        String::from_utf16_lossy(&self.units)
    }
}

/// Reads pages of one document, keeping its fonts.
#[derive(Default)]
pub struct Reader {
    fonts: RefCell<HashMap<ObjRef, Rc<Font>>>,
}

impl Reader {
    pub fn page(&self, page: &Page) -> PageText {
        let mut out = PageText::default();
        let view = page.intersected_crop_box();
        let view = if view.x1 > view.x0 && view.y1 > view.y0 {
            view
        } else {
            page.media_box()
        };
        if let Some(data) = page.page_stream() {
            let resources = resources(page.raw());
            let mut layer = Layer::new(self, &mut out, [view.x0, view.y0, view.x1, view.y1]);
            layer.read(data, &resources, 0);
        }
        out
    }

    fn font(&self, resources: &Dict, name: &[u8]) -> Rc<Font> {
        let entry = resources
            .get::<Dict>("Font")
            .and_then(|fonts| Some((fonts.get_raw::<Object>(name)?, fonts)));
        let Some((entry, fonts)) = entry else {
            return Rc::new(Font::read(None));
        };
        let read = || Rc::new(Font::read(fonts.get::<Dict>(name).as_ref()));
        match entry {
            MaybeRef::Ref(id) => {
                if let Some(font) = self.fonts.borrow().get(&id) {
                    return font.clone();
                }
                let font = read();
                self.fonts.borrow_mut().insert(id, font.clone());
                font
            }
            MaybeRef::NotRef(_) => read(),
        }
    }
}

/// The page's own resources, or those it inherits.
fn resources<'a>(page: &Dict<'a>) -> Dict<'a> {
    let mut at = page.clone();
    for _ in 0..64 {
        if let Some(found) = at.get::<Dict<'a>>("Resources") {
            return found;
        }
        match at.get::<Dict<'a>>("Parent") {
            Some(parent) => at = parent,
            None => break,
        }
    }
    Dict::empty()
}

#[derive(Clone)]
struct State {
    ctm: Matrix,
    font: Option<Rc<Font>>,
    font_name: Option<Vec<u8>>,
    size: f64,
    font_matrix: Matrix,
    text: Matrix,
    line: Matrix,
    char_spacing: f64,
    word_spacing: f64,
    leading: f64,
    stretch: f64,
    rise: f64,
}

impl State {
    fn new() -> Self {
        Self {
            ctm: UNIT,
            font: None,
            font_name: None,
            size: 0.0,
            font_matrix: IDENTITY,
            text: UNIT,
            line: UNIT,
            char_spacing: 0.0,
            word_spacing: 0.0,
            leading: 0.0,
            stretch: 1.0,
            rise: 0.0,
        }
    }

    fn next_line(&mut self) {
        translate(&mut self.line, 0.0, -self.leading);
        self.text = self.line;
    }

    /// How far a unit of text space goes on the page along the line.
    fn advance_scale(&self) -> f64 {
        self.ctm[0].hypot(self.ctm[1]) * self.line[0].hypot(self.line[1])
    }

    fn set_font(&mut self, name: Option<Vec<u8>>, size: f64, font: Rc<Font>) {
        self.font_name = name;
        self.size = size;
        self.font_matrix = font.matrix;
        self.font = Some(font);
    }
}

/// The run being put together.
#[derive(Default)]
struct Current {
    started: bool,
    units: Vec<u16>,
    spans: Vec<Span>,
    up: [f32; 2],
    ascent: f32,
    width: f64,
    height: f64,
    vertical: bool,
    /// The place after the last character; stays when a run ends.
    previous: Option<Matrix>,
    scale: f64,
    size: f64,
    ends_line: bool,
}

struct Layer<'r> {
    reader: &'r Reader,
    out: &'r mut PageText,
    view: [f64; 4],
    states: Vec<State>,
    state: State,
    run: Current,
    /// Whether each of the last two characters was a space, oldest first.
    spaces: [bool; 2],
}

fn position(m: &Matrix) -> [f32; 2] {
    [m[4] as f32, m[5] as f32]
}

impl<'r> Layer<'r> {
    fn new(reader: &'r Reader, out: &'r mut PageText, view: [f64; 4]) -> Self {
        Self {
            reader,
            out,
            view,
            states: Vec::new(),
            state: State::new(),
            run: Current::default(),
            spaces: [true; 2],
        }
    }

    fn read(&mut self, data: &[u8], resources: &Dict, depth: usize) {
        let mut operations = UntypedIter::new(data);
        let objects = resources.get::<Dict>("XObject");
        while let Some(operation) = operations.next() {
            let operator: &[u8] = &operation.operator;
            let count = match operator {
                b"q" | b"Q" | b"BT" | b"T*" | b"EMC" => 0,
                b"Ts" | b"Tz" | b"TL" | b"Tc" | b"Tw" | b"TJ" | b"Tj" | b"'" | b"Do" | b"gs"
                | b"BMC" => 1,
                b"Tf" | b"Td" | b"TD" | b"BDC" => 2,
                b"\"" => 3,
                b"cm" | b"Tm" => 6,
                _ => continue,
            };
            // Of too many operands the last ones count.
            let operands: Vec<&Object> = operation.operands().collect();
            let Some(skip) = operands.len().checked_sub(count) else {
                continue;
            };
            let operands = &operands[skip..];
            let number = |i: usize| match operands[i] {
                Object::Number(n) => n.as_f64(),
                _ => 0.0,
            };
            let matrix = || std::array::from_fn(number);
            match operator {
                b"q" => self.states.push(self.state.clone()),
                b"Q" => {
                    if let Some(state) = self.states.pop() {
                        let before = std::mem::replace(&mut self.state, state);
                        let same_font = match (&before.font, &self.state.font) {
                            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
                            (None, None) => true,
                            _ => false,
                        };
                        if !same_font
                            || before.size != self.state.size
                            || before.font_name != self.state.font_name
                        {
                            self.flush();
                        }
                    }
                }
                b"cm" => self.state.ctm = multiply(&self.state.ctm, &matrix()),
                b"BT" => (self.state.text, self.state.line) = (UNIT, UNIT),
                b"Tf" => {
                    let Object::Name(name) = operands[0] else {
                        continue;
                    };
                    let size = number(1);
                    if self.state.font.is_some()
                        && self.state.font_name.as_deref() == Some(&**name)
                        && self.state.size == size
                    {
                        continue;
                    }
                    self.flush();
                    let font = self.reader.font(resources, name);
                    self.state.set_font(Some(name.to_vec()), size, font);
                }
                b"Ts" => self.state.rise = number(0),
                b"Tz" => self.state.stretch = number(0) / 100.0,
                b"TL" => self.state.leading = number(0),
                b"Tc" => self.state.char_spacing = number(0),
                b"Tw" => self.state.word_spacing = number(0),
                b"Td" | b"TD" => {
                    if operator == b"TD" {
                        self.state.leading = -number(1);
                    }
                    translate(&mut self.state.line, number(0), number(1));
                    self.state.text = self.state.line;
                }
                b"T*" => self.state.next_line(),
                b"Tm" => {
                    self.state.text = matrix();
                    self.state.line = self.state.text;
                    self.update_scale();
                }
                b"BMC" | b"BDC" | b"EMC" => self.flush(),
                b"Tj" | b"'" | b"\"" | b"TJ" => {
                    let Some(font) = self.state.font.clone() else {
                        continue;
                    };
                    if operator == b"\"" {
                        self.state.word_spacing = number(0);
                        self.state.char_spacing = number(1);
                    }
                    if operator == b"'" || operator == b"\"" {
                        self.state.next_line();
                    }
                    match operands[count - 1] {
                        Object::String(text) => self.show(&font, text.as_bytes(), 0.0),
                        Object::Array(items) => self.show_spaced(&font, items),
                        _ => {}
                    }
                }
                b"Do" => {
                    self.flush();
                    let Object::Name(name) = operands[0] else {
                        continue;
                    };
                    let form = objects.as_ref().and_then(|o| o.get::<Stream>(&**name));
                    if let Some(form) = form.filter(|_| depth < MAX_DEPTH) {
                        self.form(&form, resources, depth);
                    }
                }
                b"gs" => {
                    let Object::Name(name) = operands[0] else {
                        continue;
                    };
                    let states = resources.get::<Dict>("ExtGState");
                    let state = states.and_then(|states| states.get::<Dict>(&**name));
                    let font = state.and_then(|state| state.get::<hayro_syntax::object::Array>("Font"));
                    if let Some(font) = font {
                        let mut items = font.flex_iter();
                        let dict = items.next::<Dict>();
                        let size = items.next::<hayro_syntax::object::Number>();
                        self.flush();
                        let size = size.map_or(0.0, |n| n.as_f64());
                        let font = Rc::new(Font::read(dict.as_ref()));
                        self.state.set_font(None, size, font);
                    }
                }
                _ => {}
            }
        }
        self.flush();
    }

    /// Reads a form with runs of its own; only its text joins the page's.
    fn form(&mut self, form: &Stream, resources: &Dict, depth: usize) {
        let dict = form.dict();
        let is_form = dict.get::<Name>("Subtype").is_some_and(|kind| &*kind == b"Form");
        let Some(data) = is_form.then(|| form.decoded_data().ok()).flatten() else {
            return;
        };
        let mut state = self.state.clone();
        if let Some(matrix) = font::numbers(dict, "Matrix").and_then(|m| m.try_into().ok()) {
            state.ctm = multiply(&state.ctm, &matrix);
        }
        let own = dict.get::<Dict>("Resources");
        let mut inner = Layer {
            state,
            ..Layer::new(self.reader, self.out, self.view)
        };
        inner.read(&data, own.as_ref().unwrap_or(resources), depth + 1);
    }

    fn show_spaced(&mut self, font: &Font, items: &hayro_syntax::object::Array) {
        let sign = if font.vertical { 1.0 } else { -1.0 };
        let factor = sign * self.state.size / 1000.0;
        let mut text = Vec::new();
        for item in items.iter::<Object>() {
            match item {
                Object::String(part) => text.extend_from_slice(part.as_bytes()),
                Object::Number(n) if n.as_f64() != 0.0 => {
                    self.show(font, &text, n.as_f64() * factor);
                    text.clear();
                }
                _ => {}
            }
        }
        if !text.is_empty() {
            self.show(font, &text, 0.0);
        }
    }

    /// Where the next character goes, at the size of the font.
    fn place(&self, font: &Font) -> Matrix {
        let state = &self.state;
        let mut height = state.size;
        if let Some(type3) = &font.type3
            && (state.size <= 1.0 || type3.from_glyphs)
            && state.font_matrix != IDENTITY
            && type3.height > 0.0
        {
            height *= type3.height * state.font_matrix[3].abs();
        }
        let own = [state.size * state.stretch, 0.0, 0.0, height, 0.0, state.rise];
        multiply(&state.ctm, &multiply(&state.text, &own))
    }

    fn move_on(&mut self, font: &Font, distance: f64) {
        if font.vertical {
            translate(&mut self.state.text, 0.0, -distance);
        } else {
            translate(&mut self.state.text, distance * self.state.stretch, 0.0);
        }
    }

    fn show(&mut self, font: &Font, text: &[u8], extra: f64) {
        if text.is_empty() {
            let spacing = self.state.char_spacing + extra;
            if spacing != 0.0 {
                self.move_on(font, spacing);
            }
            return;
        }
        let scale = self.state.font_matrix[0] * self.state.size;
        let glyphs = font.glyphs(text);
        let count = glyphs.len();
        for (i, glyph) in glyphs.iter().enumerate() {
            if glyph.is_format {
                continue;
            }
            let mut spacing = self.state.char_spacing;
            if i + 1 == count {
                spacing += extra;
            }
            let mut size = glyph.width * scale;
            if glyph.is_space {
                spacing += if font.vertical { -size } else { size };
                self.move_on(font, spacing + self.state.word_spacing);
                self.remember(true);
                continue;
            }
            if !glyph.is_mark && !self.compare(font, size) {
                if font.vertical {
                    translate(&mut self.state.text, 0.0, size);
                } else {
                    translate(&mut self.state.text, size * self.state.stretch, 0.0);
                }
                continue;
            }
            self.start(font);
            let from = self.place(font);
            if glyph.is_mark {
                size = 0.0;
            }
            if font.vertical {
                translate(&mut self.state.text, 0.0, size);
                size = size.abs();
                self.run.height += size;
            } else {
                size *= self.state.stretch;
                translate(&mut self.state.text, size, 0.0);
                self.run.width += size;
            }
            let to = self.place(font);
            if size != 0.0 {
                self.run.previous = Some(to);
            }
            let space = !self.spaces[0] && self.spaces[1];
            self.remember(glyph.text == [0x20]);
            let start = position(&from);
            if space {
                let before = self.run.spans.last().map_or(start, |span| span.end);
                self.run.push(0x20, before, start);
            }
            for unit in &glyph.text {
                self.run.push(*unit, start, position(&to));
            }
            if spacing != 0.0 {
                self.move_on(font, spacing);
            }
        }
    }

    fn remember(&mut self, space: bool) {
        self.spaces = [self.spaces[1], space];
    }

    fn forget(&mut self) {
        self.spaces = [true; 2];
    }

    fn start(&mut self, font: &Font) {
        if self.run.started {
            return;
        }
        let at = self.place(font);
        let run = &mut self.run;
        let across = [at[0].hypot(at[1]), at[2].hypot(at[3])];
        run.vertical = font.vertical;
        (run.width, run.height) = if font.vertical {
            (across[0], 0.0)
        } else {
            (0.0, across[1])
        };
        // Vertical lines are as wide as the font is large, around their middle.
        run.up = if font.vertical { [at[0] as f32, at[1] as f32] } else { [at[2] as f32, at[3] as f32] };
        run.ascent = if font.vertical { 0.5 } else { font.ascent as f32 };
        run.scale = self.state.advance_scale();
        run.size = self.state.size;
        run.ends_line = false;
        run.started = true;
    }

    fn update_scale(&mut self) {
        let scale = self.state.advance_scale();
        let run = &mut self.run;
        if run.started && scale != run.scale {
            if run.vertical {
                run.height = 0.0;
            } else {
                run.width = 0.0;
            }
            run.scale = scale;
        }
    }

    fn flush(&mut self) {
        if !self.run.started {
            return;
        }
        let start = self.out.units.len();
        let units = std::mem::take(&mut self.run.units);
        let spans = std::mem::take(&mut self.run.spans);
        let order = if self.run.vertical {
            None
        } else {
            bidi::reading_order(&units)
        };
        match order {
            Some(order) => {
                self.out.units.extend(order.iter().map(|i| units[*i]));
                self.out.spans.extend(order.iter().map(|i| spans[*i]));
            }
            None => {
                self.out.units.extend(units);
                self.out.spans.extend(spans);
            }
        }
        self.run.started = false;
        self.push_run(start, self.run.ends_line);
    }

    fn push_run(&mut self, start: usize, ends_line: bool) {
        self.out.runs.push(Run {
            start,
            end: self.out.units.len(),
            up: self.run.up,
            ascent: self.run.ascent,
            ends_line,
        });
    }

    /// A space as a run of its own, from the last character to the next one.
    fn push_space(&mut self, to: &Matrix) {
        let start = self.out.units.len();
        let from = self.run.previous.as_ref().map_or(position(to), position);
        self.out.units.push(0x20);
        self.out.spans.push(Span {
            start: from,
            end: position(to),
        });
        self.push_run(start, false);
    }

    fn end_line(&mut self) {
        self.forget();
        if self.run.started {
            self.run.ends_line = true;
            self.flush();
        } else {
            self.push_run(self.out.units.len(), true);
        }
    }

    /// Whether to put a wide gap inside the run, as opposed to between runs.
    fn fake_space(&mut self, gap: f64, sign: f64, to: &Matrix) -> bool {
        let size = self.run.size;
        if sign * size * 0.102 <= gap && gap <= sign * size * 0.6 {
            if self.run.started {
                self.forget();
                let before = self.run.previous.as_ref().map_or(position(to), position);
                self.run.push(0x20, before, position(to));
            }
            return false;
        }
        self.flush();
        self.forget();
        self.push_space(to);
        true
    }

    /// Compares the place of the next glyph with where the last one ended, and
    /// ends the run or puts in a space accordingly. False if it is off the page.
    fn compare(&mut self, font: &Font, glyph: f64) -> bool {
        let at = self.place(font);
        let [mut x, mut y] = [at[4], at[5]];
        let [left, bottom, right, top] = self.view;
        let outside = if font.vertical {
            x < left || x > right || y + glyph < bottom || y > top
        } else {
            x + glyph < left || x > right || y < bottom || y > top
        };
        if outside {
            return false;
        }
        let Some(previous) = self.run.previous else {
            return true;
        };
        let [mut last_x, mut last_y] = [previous[4], previous[5]];
        if last_x == x && last_y == y {
            return true;
        }
        if at[0] != 0.0 && at[1] == 0.0 && at[2] == 0.0 {
            if at[0] < 0.0 {
                [x, y, last_x, last_y] = [-x, -y, -last_x, -last_y];
            }
        } else if at[1] != 0.0 && at[0] == 0.0 && at[3] == 0.0 {
            [x, y, last_x, last_y] = if at[1] > 0.0 {
                [y, x, last_y, last_x]
            } else {
                [-y, -x, -last_y, -last_x]
            };
        } else {
            let unrotate = |x: f64, y: f64, m: &Matrix| {
                let scale = m[0].hypot(m[1]);
                [
                    (m[0] * x + m[1] * y) / scale,
                    (m[2] * x + m[3] * y) / scale,
                ]
            };
            [x, y] = unrotate(x, y, &at);
            [last_x, last_y] = unrotate(last_x, last_y, &previous);
        }

        // `along` the line and `across` it, and the size of the run in both.
        let run = &self.run;
        let (along, across, length, thickness) = if font.vertical {
            ((last_y - y) / run.scale, x - last_x, run.height, run.width)
        } else {
            ((x - last_x) / run.scale, y - last_y, run.width, run.height)
        };
        let sign = if length == 0.0 { 0.0 } else { length.signum() };
        if along < sign * run.size * -0.2 {
            if across.abs() > 0.5 * thickness {
                self.end_line();
            } else {
                self.forget();
                self.flush();
            }
            return true;
        }
        if across.abs() > thickness {
            self.end_line();
            return true;
        }
        if along <= sign * run.size * 0.03 {
            self.forget();
        }
        if along <= sign * self.run.size * 0.102 {
            if !self.spaces[0] && self.spaces[1] {
                self.forget();
                self.flush();
                self.push_space(&at);
            } else {
                self.lengthen(along);
            }
        } else if !self.fake_space(along, sign, &at) {
            if self.run.units.is_empty() {
                self.forget();
                self.push_space(&at);
            } else {
                self.lengthen(along);
            }
        }
        if across.abs() > thickness * 0.25 {
            self.flush();
        }
        true
    }

    fn lengthen(&mut self, by: f64) {
        if self.run.vertical {
            self.run.height += by;
        } else {
            self.run.width += by;
        }
    }
}

impl Current {
    fn push(&mut self, unit: u16, start: [f32; 2], end: [f32; 2]) {
        self.units.push(unit);
        self.spans.push(Span { start, end });
    }
}
