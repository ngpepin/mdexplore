//! Fonts as the text layer needs them: codes, widths and Unicode.
//!
//! This follows pdf.js step by step. Highlights are stored as positions in
//! the text it extracts, so an "improvement" here would move them.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use hayro_syntax::{
    content::UntypedIter,
    object::{Array, Dict, Name, Number, Object, Stream},
};
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::{
    cmap::{CodeMap, Target},
    fontdata, fontfile,
};

type Units = Vec<u16>;

pub struct Glyph {
    pub text: Units,
    /// Advance in thousandths of the font size (or in Type 3 font units).
    pub width: f64,
    pub is_space: bool,
    /// A combining mark, which takes no room of its own.
    pub is_mark: bool,
    pub is_format: bool,
}

/// A font whose glyphs are little page descriptions.
pub struct Type3 {
    pub height: f64,
    pub from_glyphs: bool,
}

pub struct Font {
    pub vertical: bool,
    pub matrix: [f64; 6],
    pub type3: Option<Type3>,
    /// Part of the line height that is above the baseline.
    pub ascent: f64,
    /// pdf.js extracts nothing from fonts it cannot make sense of.
    broken: bool,
    cmap: Option<CodeMap>,
    widths: HashMap<u32, f64>,
    default_width: f64,
    vertical_widths: HashMap<u32, f64>,
    to_unicode: ToUnicode,
    glyphs: RefCell<HashMap<(u32, u8), Rc<Glyph>>>,
}

enum ToUnicode {
    Identity { first: u32, last: u32 },
    Map(HashMap<u32, Units>),
    /// Through the glyph numbers of one of Adobe's character collections.
    Collection(CodeMap),
}

pub const IDENTITY: [f64; 6] = [0.001, 0.0, 0.0, 0.001, 0.0, 0.0];
const SYMBOLIC: i32 = 4;
const NONSYMBOLIC: i32 = 32;

pub fn numbers<'a>(dict: &Dict<'a>, key: &str) -> Option<Vec<f64>> {
    let items: Vec<Object<'a>> = dict.get::<Array<'a>>(key)?.iter::<Object<'a>>().collect();
    items
        .into_iter()
        .map(|item| item.into_number().map(|n| n.as_f64()))
        .collect()
}

fn text_of(bytes: &[u8]) -> String {
    std::str::from_utf8(bytes).map_or_else(
        |_| bytes.iter().map(|b| *b as char).collect(),
        str::to_owned,
    )
}

fn name<'a>(dict: &Dict<'a>, key: &str) -> Option<String> {
    dict.get::<Name<'a>>(key).map(|name| text_of(&name))
}

/// A name that some files give as a string.
fn font_name<'a>(dict: &Dict<'a>, key: &str) -> Option<String> {
    match dict.get::<Object<'a>>(key)? {
        Object::Name(name) => Some(text_of(&name)),
        Object::String(text) => Some(text_of(text.as_bytes())),
        _ => None,
    }
}

fn number<'a>(dict: &Dict<'a>, key: &str) -> Option<f64> {
    dict.get::<Number>(key).map(|n| n.as_f64())
}

fn integer<'a>(dict: &Dict<'a>, key: &str) -> Option<i64> {
    number(dict, key)
        .filter(|n| n.fract() == 0.0)
        .map(|n| n as i64)
}

fn units(code: u32) -> Units {
    let c = char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
    c.encode_utf16(&mut [0; 2]).to_vec()
}

impl Glyph {
    fn new(text: Units, width: f64) -> Self {
        let mut chars = char::decode_utf16(text.iter().copied())
            .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER));
        let first = chars.next().unwrap_or('x');
        let is_space = matches!(first, '\t'..='\r' | '\u{feff}' | '\u{2028}' | '\u{2029}')
            || get_general_category(first) == GeneralCategory::SpaceSeparator;
        // The first of the three that matches from the left counts.
        let mark = |c| get_general_category(c) == GeneralCategory::NonspacingMark;
        let is_mark = !is_space && (mark(first) || chars.clone().any(mark));
        let last = chars.last().unwrap_or(first);
        let is_format = !is_space && !is_mark && get_general_category(last) == GeneralCategory::Format;
        Self {
            text,
            width,
            is_space,
            is_mark,
            is_format,
        }
    }
}

/// How codes of a simple font map to glyph names.
struct Encoding {
    base: Option<&'static str>,
    default: &'static [&'static str],
    differences: HashMap<u32, String>,
}

impl Encoding {
    fn is_given(&self) -> bool {
        self.base.is_some() || !self.differences.is_empty()
    }

    fn read(dict: &Dict, font: &str, kind: &str, flags: i32, embedded: bool) -> Self {
        let mut differences = HashMap::new();
        let mut base = None;
        match dict.get::<Object>("Encoding") {
            Some(Object::Name(name)) => base = Some(text_of(&name)),
            Some(Object::Dict(encoding)) => {
                base = name(&encoding, "BaseEncoding");
                let mut code = 0;
                let entries = encoding.get::<Array>("Differences");
                for entry in entries.iter().flat_map(|a| a.iter::<Object>()) {
                    match entry {
                        Object::Number(n) => code = n.as_i64().max(0) as u32,
                        Object::Name(name) => {
                            differences.insert(code, text_of(&name));
                            code += 1;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        let symbols = fontdata::is_symbol_font(font);
        let base = ["MacRomanEncoding", "MacExpertEncoding", "WinAnsiEncoding"]
            .into_iter()
            .find(|name| base.as_deref() == Some(name) && !(symbols && !embedded));
        let lower = font.to_lowercase();
        let default = if let Some(base) = base {
            base
        } else if flags & SYMBOLIC != 0 || symbols {
            match () {
                _ if embedded => "MacRomanEncoding",
                _ if lower.contains("symbol") => "SymbolSetEncoding",
                _ if lower.contains("dingbats") => "ZapfDingbatsEncoding",
                _ if lower.contains("wingdings") => "WinAnsiEncoding",
                _ => "MacRomanEncoding",
            }
        } else if kind == "TrueType" && flags & NONSYMBOLIC == 0 {
            "WinAnsiEncoding"
        } else {
            "StandardEncoding"
        };
        Self {
            base,
            default: fontdata::encoding(default),
            differences,
        }
    }

    fn glyph_names(&self) -> impl Iterator<Item = (u32, &str)> {
        let default = (0..)
            .zip(self.default)
            .filter(|(code, _)| self.differences.get(code).is_none_or(|n| n == ".notdef"))
            .map(|(code, name)| (code, *name));
        let differences = self
            .differences
            .iter()
            .filter(|(_, name)| *name != ".notdef")
            .map(|(code, name)| (*code, name.as_str()));
        default.chain(differences).filter(|(_, n)| !n.is_empty())
    }

    fn to_unicode(&self) -> HashMap<u32, Units> {
        self.named_codes(false)
            .or_else(|| self.named_codes(true))
            .unwrap_or_default()
    }

    /// `None` if names like `c1f` show that their numbers are hexadecimal.
    fn named_codes(&self, hexadecimal: bool) -> Option<HashMap<u32, Units>> {
        let mut out = HashMap::new();
        for (code, name) in self.glyph_names() {
            if let Some(unicode) = fontdata::glyph_code(name) {
                out.insert(code, vec![unicode as u16]);
                continue;
            }
            let length = name.chars().count();
            let digits = name.get(1..).unwrap_or("");
            let value = match name.as_bytes()[0] {
                b'G' if length == 3 => fontdata::parse_hex(digits),
                b'g' if length == 5 => fontdata::parse_hex(digits),
                b'C' | b'c' if (3..=4).contains(&length) => {
                    if hexadecimal {
                        fontdata::parse_hex(digits)
                    } else {
                        let decimal = digits.parse::<u32>().ok();
                        if decimal.is_none() && fontdata::parse_hex(digits).is_some() {
                            return None;
                        }
                        decimal
                    }
                }
                b'u' => fontdata::unicode_for_glyph(name),
                _ => {
                    if ["f_h", "f_t", "T_h"].contains(&name) {
                        out.insert(code, name.replace('_', "").encode_utf16().collect());
                    }
                    None
                }
            };
            let Some(value) = value.filter(|value| (1..=0x10ffff).contains(value)) else {
                continue;
            };
            let standard = self
                .base
                .filter(|_| value == code)
                .and_then(|base| fontdata::encoding(base).get(code as usize))
                .filter(|name| !name.is_empty())
                .and_then(|name| fontdata::glyph_code(name));
            out.insert(code, units(standard.unwrap_or(value)));
        }
        Some(out)
    }

    /// Adds what the font program itself says about its codes.
    fn add_built_in(
        &self,
        map: &mut HashMap<u32, Units>,
        names: HashMap<u32, String>,
        from_windows: bool,
    ) {
        let windows = fontdata::encoding("WinAnsiEncoding");
        if from_windows && self.default != windows {
            for (code, name) in (0..).zip(windows) {
                if let Some(unicode) = fontdata::glyph_code(name) {
                    map.insert(code, vec![unicode as u16]);
                }
            }
        }
        for (code, name) in names {
            if self.base.is_none()
                && !self.differences.contains_key(&code)
                && let Some(unicode) = fontdata::unicode_for_glyph(&name)
            {
                map.insert(code, vec![unicode as u16]);
            }
        }
    }

    fn widths(&self, by_name: &HashMap<&str, f64>) -> HashMap<u32, f64> {
        let width = |name: &str| by_name.get(name).copied().filter(|w| *w != 0.0);
        (0..256)
            .filter_map(|code| {
                let own = self.differences.get(&code).and_then(|name| width(name));
                Some((code, own.or_else(|| width(self.default[code as usize]))?))
            })
            .collect()
    }
}

impl Font {
    pub fn read(dict: Option<&Dict>) -> Self {
        match dict {
            Some(dict) => Self::from_dict(dict).unwrap_or_else(Self::broken),
            None => Self::missing(),
        }
    }

    fn broken() -> Self {
        Self {
            broken: true,
            ..Self::missing()
        }
    }

    /// What pdf.js uses for a font that is not there at all.
    fn missing() -> Self {
        let encoding = Encoding {
            base: Some("WinAnsiEncoding"),
            default: fontdata::encoding("WinAnsiEncoding"),
            differences: HashMap::new(),
        };
        let (widths, default_width) = fontdata::base_font_widths("Helvetica");
        Self {
            vertical: false,
            matrix: IDENTITY,
            type3: None,
            ascent: 0.8,
            broken: false,
            cmap: None,
            widths: encoding.widths(widths),
            default_width,
            vertical_widths: HashMap::new(),
            to_unicode: ToUnicode::Map(encoding.to_unicode()),
            glyphs: Default::default(),
        }
    }

    fn from_dict(base: &Dict) -> Option<Self> {
        let mut kind = name(base, "Subtype")?;
        let mut dict = base.clone();
        let mut composite = kind == "Type0";
        if composite {
            dict = match base.get::<Object>("DescendantFonts")? {
                Object::Array(fonts) => fonts.iter::<Dict>().next()?,
                Object::Dict(font) => font,
                _ => return None,
            };
            kind = name(&dict, "Subtype")?;
        }
        let type3 = kind == "Type3";
        let first = integer(&dict, "FirstChar").unwrap_or(0).max(0) as u32;
        let last = integer(&dict, "LastChar")
            .map_or(if composite { 0xffff } else { 0xff }, |n| n.max(0) as u32);
        let to_unicode = dict
            .get::<Object>("ToUnicode")
            .or_else(|| base.get("ToUnicode"));
        let descriptor = dict.get::<Dict>("FontDescriptor");

        let font_name = match (&descriptor, type3) {
            (None, true) => "Type3".to_owned(),
            (None, false) => name(&dict, "BaseFont")?.replace([',', '_'], "-"),
            (Some(descriptor), _) => {
                let own = font_name(descriptor, "FontName");
                match (own, font_name(&dict, "BaseFont")) {
                    (Some(own), Some(base)) if !type3 && own != base => {
                        let doubtful = base.starts_with(&own)
                            || !fontdata::is_known_font(&own) && fontdata::is_known_font(&base);
                        if doubtful { base } else { own }
                    }
                    (own, base) => own.or(base)?,
                }
            }
        };
        if descriptor.is_none() && !type3 {
            // pdf.js treats composite fonts without a descriptor as simple ones.
            composite = false;
        }

        let flags = match &descriptor {
            Some(descriptor) => integer(descriptor, "Flags").unwrap_or(0) as i32,
            None if type3 => 0,
            None => {
                let family = font_name.split('-').next().unwrap_or("");
                if fontdata::is_symbol_font(family) {
                    SYMBOLIC
                } else {
                    NONSYMBOLIC
                }
            }
        };
        let file = descriptor.as_ref().and_then(|descriptor| {
            ["FontFile", "FontFile2", "FontFile3"]
                .iter()
                .find_map(|key| descriptor.get::<Stream>(*key))
        });
        let data = file.as_ref().and_then(|file| file.decoded_data().ok());
        let data = data.filter(|data| !data.is_empty());

        let encoding_name = name(base, "Encoding");
        let cmap = if composite {
            Some(match base.get::<Object>("Encoding")? {
                Object::Name(name) => CodeMap::predefined(&name)?,
                Object::Stream(stream) => CodeMap::parse(&stream.decoded_data().ok()?)?,
                _ => return None,
            })
        } else {
            None
        };
        let vertical = cmap.as_ref().is_some_and(CodeMap::vertical);

        let encoding = Encoding::read(&dict, &font_name, &kind, flags, file.is_some());
        let given = to_unicode.and_then(ToUnicode::read);
        let included = given.is_some();
        let mut to_unicode = match (given, &cmap) {
            (Some(given), _) => given,
            (None, None) => ToUnicode::Map(encoding.to_unicode()),
            (None, Some(cmap)) => {
                let info = dict.get::<Dict>("CIDSystemInfo");
                let text = |key: &str| {
                    let value = info.as_ref()?.get::<hayro_syntax::object::String>(key)?;
                    Some(text_of(value.as_bytes()))
                };
                let (registry, ordering) = (text("Registry"), text("Ordering"));
                let known = registry.as_deref() == Some("Adobe")
                    && ["GB1", "CNS1", "Japan1", "Korea1"].contains(&ordering.as_deref().unwrap_or(""));
                if cmap.is_predefined() || known {
                    let name = format!("{}-{}-UCS2", registry?, ordering?);
                    ToUnicode::Collection(CodeMap::predefined(name.as_bytes())?)
                } else {
                    ToUnicode::Identity { first, last }
                }
            }
        };

        if !type3 {
            match &data {
                None if descriptor.is_some() => {
                    let identity = encoding_name.is_some_and(|name| name.starts_with("Identity-"));
                    if kind == "CIDFontType2" && identity {
                        to_unicode.for_missing_font(&font_name, &dict, cmap.as_ref());
                    }
                }
                None => {}
                Some(data) if !included => {
                    if let ToUnicode::Map(map) = &mut to_unicode {
                        let built_in = fontfile::read(data, composite);
                        let from_windows = built_in.windows_only
                            && !composite
                            && !encoding.is_given()
                            && flags & SYMBOLIC != 0;
                        encoding.add_built_in(map, built_in.names, from_windows);
                    }
                }
                Some(_) => {}
            }
            if included
                && !composite
                && encoding.is_given()
                && let ToUnicode::Map(map) = &mut to_unicode
            {
                for (code, text) in encoding.to_unicode() {
                    map.entry(code).or_insert(text);
                }
            }
        }

        let mut widths = HashMap::new();
        let mut vertical_widths = HashMap::new();
        let default_width;
        if composite {
            default_width = number(&dict, "DW").map_or(1000.0, f64::ceil);
            read_widths(&dict, "W", 1, &mut widths);
            if vertical {
                read_widths(&dict, "W2", 3, &mut vertical_widths);
            }
        } else if let Some(given) = dict.get::<Array>("Widths") {
            for (code, width) in (first..).zip(given.iter::<Object>()) {
                if let Some(width) = width.into_number() {
                    widths.insert(code, width.as_f64());
                }
            }
            default_width = match &descriptor {
                Some(descriptor) => number(descriptor, "MissingWidth").unwrap_or(0.0),
                None if type3 => 0.0,
                None => fontdata::base_font_widths(&font_name).1,
            };
        } else {
            let base = match descriptor {
                Some(_) => name(&dict, "BaseFont"),
                None => Some(font_name.clone()),
            };
            match base {
                Some(base) => {
                    let (by_name, other) = fontdata::base_font_widths(&base);
                    widths = encoding.widths(by_name);
                    default_width = other;
                }
                None => default_width = 0.0,
            }
        }

        let ascent = descriptor
            .as_ref()
            .and_then(|d| Some((number(d, "Ascent")?, number(d, "Descent")?.abs())))
            .filter(|(up, down)| (500.0..3000.0).contains(&(up + down)))
            .map_or(0.8, |(up, down)| (up / (up + down)).clamp(0.65, 0.9));
        let matrix = numbers(&dict, "FontMatrix")
            .and_then(|m| m.try_into().ok())
            .unwrap_or(IDENTITY);
        let type3 = type3.then(|| {
            let bounds = descriptor.as_ref().and_then(|d| numbers(d, "FontBBox"));
            let bounds = bounds.or_else(|| numbers(&dict, "FontBBox"));
            Type3::read(&dict, bounds.and_then(|b| b.try_into().ok()).unwrap_or_default())
        });
        Some(Self {
            vertical,
            matrix,
            type3,
            ascent,
            broken: false,
            cmap,
            widths,
            default_width,
            vertical_widths,
            to_unicode,
            glyphs: Default::default(),
        })
    }

    /// The glyphs for a string shown with this font.
    pub fn glyphs(&self, text: &[u8]) -> Vec<Rc<Glyph>> {
        let mut out = Vec::new();
        let mut at = if self.broken { text.len() } else { 0 };
        while at < text.len() {
            let (code, bytes) = match &self.cmap {
                Some(cmap) => cmap.read(text, at),
                None => (text[at] as u32, 1),
            };
            at += bytes as usize;
            let mut known = self.glyphs.borrow_mut();
            let glyph = known
                .entry((code, bytes))
                .or_insert_with(|| Rc::new(self.glyph(code, bytes)));
            out.push(glyph.clone());
        }
        out
    }

    fn glyph(&self, code: u32, bytes: u8) -> Glyph {
        let cid = match self.cmap.as_ref().and_then(|cmap| cmap.lookup(code, bytes)) {
            None => Some(code),
            Some(Target::Code(cid)) => Some(cid),
            Some(Target::Bytes(cid)) => match *cid {
                [low] => Some(low as u32),
                [high, low] => Some((high as u32) << 8 | low as u32),
                _ => None,
            },
        };
        let width = |widths: &HashMap<u32, f64>| cid.and_then(|cid| widths.get(&cid)).copied();
        let mut advance = width(&self.widths).unwrap_or(self.default_width);
        if self.vertical {
            advance = width(&self.vertical_widths).unwrap_or(-advance);
        }
        let text = match &self.to_unicode {
            ToUnicode::Identity { first, last } => {
                (*first..=*last).contains(&code).then(|| vec![code as u16])
            }
            ToUnicode::Map(map) => map.get(&code).cloned(),
            ToUnicode::Collection(unicode) => match cid {
                Some(cid) => unicode.unicode(cid),
                None => None,
            },
        };
        let text = text.filter(|text| !text.is_empty());
        Glyph::new(text.unwrap_or_else(|| vec![code as u16]), advance)
    }
}

/// `W` and `W2`: `first [w …]` or `first last w`, with `size` numbers for each
/// glyph, of which the first is its advance.
fn read_widths(dict: &Dict, key: &str, size: usize, out: &mut HashMap<u32, f64>) {
    let Some(entries) = dict.get::<Array>(key) else {
        return;
    };
    let mut entries = entries.iter::<Object>();
    while let Some(first) = entries.next().and_then(Object::into_number) {
        let first = first.as_i64().max(0) as u32;
        match entries.next() {
            Some(Object::Array(widths)) => {
                let widths: Vec<_> = widths.iter::<Object>().collect();
                for (code, width) in (first..).zip(widths.chunks(size)) {
                    if let Object::Number(width) = &width[0] {
                        out.insert(code, width.as_f64());
                    }
                }
            }
            Some(Object::Number(last)) => {
                let last = (last.as_i64().max(0) as u32).min(0xffff);
                let width = entries.next();
                entries.by_ref().take(size - 1).for_each(drop);
                if let Some(width) = width.and_then(Object::into_number) {
                    out.extend((first..=last).map(|code| (code, width.as_f64())));
                }
            }
            _ => return,
        }
    }
}

impl Type3 {
    /// pdf.js measures the glyphs if the font's own bounds are much too small.
    fn read(dict: &Dict, bounds: [f64; 4]) -> Self {
        let size = |b: &[f64; 4]| (b[2] - b[0]).hypot(b[3] - b[1]);
        let mut measured: Option<[f64; 4]> = None;
        if let Some(glyphs) = dict.get::<Dict>("CharProcs") {
            for key in glyphs.keys() {
                let stream = glyphs.get::<Stream>(&*key);
                let Some(data) = stream.as_ref().and_then(|s| s.decoded_data().ok()) else {
                    continue;
                };
                let mut operations = UntypedIter::new(&data);
                let Some(operation) = operations.next().filter(|op| **op.operator == *b"d1") else {
                    continue;
                };
                let values: Vec<f64> = operation
                    .operands()
                    .filter_map(|value| value.clone().into_number())
                    .map(|n| n.as_f64())
                    .collect();
                let [_, _, x0, y0, x1, y1] = values[..] else {
                    continue;
                };
                let b = [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)];
                let empty = b[0] == b[2] || b[1] == b[3];
                if !empty && (size(&bounds) == 0.0 || (size(&b) / size(&bounds)).round() >= 10.0) {
                    let m = measured.get_or_insert(b);
                    *m = [m[0].min(b[0]), m[1].min(b[1]), m[2].max(b[2]), m[3].max(b[3])];
                }
            }
        }
        let used = measured.unwrap_or(bounds);
        Self {
            height: (used[3] - used[1]).abs(),
            from_glyphs: measured.is_some(),
        }
    }
}

impl ToUnicode {
    fn read(object: Object) -> Option<Self> {
        let map = match object {
            Object::Name(name) => CodeMap::predefined(&name)?,
            Object::Stream(stream) => CodeMap::parse(&stream.decoded_data().ok()?)?,
            _ => return None,
        };
        if let CodeMap::Identity { .. } = map {
            return Some(Self::Identity {
                first: 0,
                last: 0xffff,
            });
        }
        let map = map.to_unicode();
        (!map.is_empty()).then_some(Self::Map(map))
    }

    /// Fonts such as Arial that are not embedded: glyph numbers stand for the
    /// glyphs they have in the common version, and only the first character of
    /// each entry of the font's own map counts.
    fn for_missing_font(&mut self, name: &str, dict: &Dict, cmap: Option<&CodeMap>) {
        let normalized = fontdata::normalize_name(name);
        let standard = |name: &str| fontdata::standard_font(name).is_some();
        if !standard(&normalized) && !fontdata::similar_font(&normalized).is_some_and(standard) {
            return;
        }
        let mut map = fontdata::standard_glyph_ids(name);
        if let Some(glyphs) = dict.get::<Stream>("CIDToGIDMap")
            && let Ok(glyphs) = glyphs.decoded_data()
        {
            for code in map.values_mut() {
                let at = *code as usize * 2;
                if let Some(&[high, low]) = glyphs.get(at..at + 2)
                    && (high, low) != (0, 0)
                {
                    *code = (high as u32) << 8 | low as u32;
                }
            }
        }
        let mut out: HashMap<_, _> = map
            .into_iter()
            .map(|(code, unicode)| (code, vec![unicode as u16]))
            .collect();
        match &*self {
            Self::Identity { .. } => {}
            Self::Map(own) => {
                let first = own.iter().map(|(code, text)| (*code, text[..text.len().min(1)].to_vec()));
                out.extend(first);
            }
            Self::Collection(unicode) => {
                for code in 0..0x10000 {
                    let cid = cmap.and_then(|cmap| cmap.lookup(code, 2));
                    if let Some(Target::Code(cid)) = cid
                        && let Some(text) = unicode.unicode(cid)
                    {
                        out.insert(code, text[..text.len().min(1)].to_vec());
                    }
                }
            }
        }
        *self = Self::Map(out);
    }
}
