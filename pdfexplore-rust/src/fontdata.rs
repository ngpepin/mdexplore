//! Encodings, glyph names and standard font widths, as pdf.js has them.

use std::{collections::HashMap, sync::LazyLock};

type Names = HashMap<&'static str, &'static str>;

#[derive(Default)]
pub struct Tables {
    encodings: HashMap<&'static str, Vec<&'static str>>,
    lists: HashMap<&'static str, Vec<&'static str>>,
    maps: HashMap<&'static str, Names>,
    widths: HashMap<&'static str, HashMap<&'static str, f64>>,
    glyphs: HashMap<&'static str, u32>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut tables = Tables::default();
    for line in include_str!("../assets/text-data.txt").lines() {
        let mut words = line.split(' ');
        let (Some(kind), Some(name)) = (words.next(), words.next()) else {
            continue;
        };
        let mut pairs = words.clone().filter_map(|word| word.rsplit_once('='));
        match kind {
            "encoding" => {
                let mut codes = vec![""; 256];
                for (code, glyph) in pairs {
                    codes[code.parse::<usize>().unwrap()] = glyph;
                }
                tables.encodings.insert(name, codes);
            }
            "list" => _ = tables.lists.insert(name, words.collect()),
            "widths" => {
                let widths = pairs.map(|(glyph, width)| (glyph, width.parse().unwrap()));
                tables.widths.insert(name, widths.collect());
            }
            _ if name == "glyphs" => {
                tables.glyphs = pairs
                    .by_ref()
                    .map(|(glyph, code)| (glyph, code.parse().unwrap()))
                    .collect();
            }
            _ => _ = tables.maps.insert(name, pairs.collect()),
        }
    }
    tables
});

/// The glyph names of an encoding by character code, `""` where it has none.
pub fn encoding(name: &str) -> &'static [&'static str] {
    &TABLES.encodings[name]
}

pub fn list(name: &str) -> &'static [&'static str] {
    &TABLES.lists[name]
}

pub fn glyph_code(name: &str) -> Option<u32> {
    TABLES.glyphs.get(name).copied()
}

/// Unicode for a glyph name, also in the `uniXXXX` and `uXXXX` forms.
pub fn unicode_for_glyph(name: &str) -> Option<u32> {
    if let Some(code) = glyph_code(name) {
        return Some(code);
    }
    let rest = name.strip_prefix('u')?;
    let hex = match name.len() {
        7 if rest.starts_with("ni") => &rest[2..],
        5..=7 => rest,
        _ => return None,
    };
    if hex.chars().any(|c| c.is_lowercase()) {
        return None;
    }
    parse_hex(hex)
}

/// JavaScript's `parseInt(text, 16)`: the leading digits count.
pub fn parse_hex(text: &str) -> Option<u32> {
    let end = text
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(text.len());
    u32::from_str_radix(&text[..end], 16).ok()
}

pub fn normalize_name(name: &str) -> String {
    name.replace([',', '_'], "-")
        .replace(char::is_whitespace, "")
}

/// The standard font a (normalized) name stands for.
pub fn standard_font(name: &str) -> Option<&'static str> {
    TABLES.maps["standard"].get(name).copied()
}

pub fn similar_font(name: &str) -> Option<&'static str> {
    TABLES.maps["similar"].get(name).copied()
}

fn listed(list_name: &str, name: &str) -> bool {
    let name = name.replace(' ', "_");
    list(list_name).iter().any(|entry| *entry == name)
}

pub fn is_symbol_font(name: &str) -> bool {
    listed("symbols", name)
}

pub fn is_known_font(name: &str) -> bool {
    let name = normalize_name(name);
    standard_font(&name).is_some()
        || similar_font(&name).is_some()
        || listed("serif", &name)
        || is_symbol_font(&name)
}

/// Glyph widths of the standard font closest to `name`, and the width of
/// glyphs that are not listed.
pub fn base_font_widths(name: &str) -> (&'static HashMap<&'static str, f64>, f64) {
    let found = standard_font(name).unwrap_or(name);
    let widths = TABLES.widths.get(found).unwrap_or_else(|| {
        let family = name.split('-').next().unwrap_or(name);
        let serif = listed("serif", family) || family.to_lowercase().contains("serif");
        &TABLES.widths[if serif { "Times-Roman" } else { "Helvetica" }]
    });
    (widths, widths.get("*").copied().unwrap_or(0.0))
}

/// Unicode by glyph number for fonts that are named but not embedded.
pub fn standard_glyph_ids(name: &str) -> HashMap<u32, u32> {
    let compact = name.to_lowercase().replace('-', "");
    let mut maps = vec!["glyph-ids"];
    if compact.contains("arialblack") {
        maps.push("glyph-ids-arial-black");
    } else if compact.contains("calibri") {
        maps.push("glyph-ids-calibri");
    }
    maps.iter()
        .flat_map(|map| &TABLES.maps[map])
        .map(|(id, code)| (id.parse().unwrap(), code.parse().unwrap()))
        .collect()
}
