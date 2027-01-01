//! What an embedded font program says about its own character codes.

use std::collections::HashMap;

use crate::fontdata;

#[derive(Default)]
pub struct BuiltIn {
    /// Glyph names by character code, from Type 1 and CFF fonts.
    pub names: HashMap<u32, String>,
    /// A TrueType font whose name table only has Windows English entries.
    pub windows_only: bool,
}

pub fn read(data: &[u8], composite: bool) -> BuiltIn {
    let names = match data {
        [0, 1, 0, 0, ..] | [b't', b'r', b'u', b'e', ..] | [b'O', b'T', b'T', b'O', ..] => {
            match table(data, b"CFF ") {
                Some(cff) if data[0] == b'O' && !composite => cff_names(cff),
                _ => {
                    return BuiltIn {
                        windows_only: table(data, b"name").is_some_and(only_windows_names),
                        ..Default::default()
                    };
                }
            }
        }
        [b'%', b'!', ..] | [0x80, 1, ..] => type1_names(data),
        [major, _, _, 1..=4, ..] if *major >= 1 => cff_names(data),
        _ => None,
    };
    BuiltIn {
        names: names.unwrap_or_default(),
        ..Default::default()
    }
}

fn u16_at(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..at + 2)?;
    Some((bytes[0] as usize) << 8 | bytes[1] as usize)
}

fn u32_at(data: &[u8], at: usize) -> Option<usize> {
    Some(u16_at(data, at)? << 16 | u16_at(data, at + 2)?)
}

fn table<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let entry = (0..u16_at(data, 4)?)
        .map(|i| 12 + i * 16)
        .find(|at| data.get(*at..at + 4) == Some(tag))?;
    let start = u32_at(data, entry + 8)?;
    let end = start.checked_add(u32_at(data, entry + 12)?)?;
    data.get(start..end.min(data.len()))
}

fn only_windows_names(table: &[u8]) -> bool {
    if u16_at(table, 0) != Some(0) {
        return false;
    }
    let mut windows = false;
    for i in 0..u16_at(table, 2).unwrap_or(0) {
        let at = 6 + i * 12;
        let field = |n: usize| u16_at(table, at + n * 2);
        match (field(0), field(1), field(2)) {
            (Some(1), Some(0), Some(0)) => return false,
            (Some(3), Some(1), Some(0x409)) => windows = true,
            (None, ..) => break,
            _ => {}
        }
    }
    windows
}

/// Reads `/Encoding` in the readable part of a Type 1 font.
fn type1_names(data: &[u8]) -> Option<HashMap<u32, String>> {
    let mut at = 0;
    let mut token = || {
        loop {
            match *data.get(at)? {
                b'%' if at > 6 => {
                    while !matches!(data.get(at), None | Some(b'\n' | b'\r')) {
                        at += 1;
                    }
                }
                b if b.is_ascii_whitespace() || b == 0 => at += 1,
                _ => break,
            }
        }
        let start = at;
        let special = |b: u8| b"/()<>[]{}%".contains(&b);
        if special(data[at]) {
            at += 1;
        } else {
            while data
                .get(at)
                .is_some_and(|b| !special(*b) && !b.is_ascii_whitespace() && *b != 0)
            {
                at += 1;
            }
        }
        Some(String::from_utf8_lossy(&data[start..at]).into_owned())
    };
    loop {
        match token()?.as_str() {
            "/" => {}
            "eexec" => return None,
            _ => continue,
        }
        if token()? == "Encoding" {
            break;
        }
    }
    let kind = token()?;
    let Ok(size) = kind.parse::<usize>() else {
        return (kind == "StandardEncoding").then(|| named(fontdata::encoding(&kind)));
    };
    token()?;
    let mut names = HashMap::new();
    for _ in 0..size {
        loop {
            match token()?.as_str() {
                "dup" => break,
                "def" => return Some(names),
                _ => {}
            }
        }
        let index = token()?.parse().unwrap_or(0);
        token()?;
        names.insert(index, token()?);
        token()?;
    }
    Some(names)
}

fn named(encoding: &[&str]) -> HashMap<u32, String> {
    (0..)
        .zip(encoding)
        .filter(|(_, name)| !name.is_empty())
        .map(|(code, name)| (code, name.to_string()))
        .collect()
}

/// The items of a CFF index, and where it ends.
fn cff_index(data: &[u8], at: usize) -> Option<(Vec<&[u8]>, usize)> {
    let count = u16_at(data, at)?;
    if count == 0 {
        return Some((Vec::new(), at + 2));
    }
    let size = *data.get(at + 2)? as usize;
    let offset = |i: usize| {
        let start = at + 3 + i * size;
        let bytes = data.get(start..start + size)?;
        Some(bytes.iter().fold(0, |n, b| n << 8 | *b as usize))
    };
    let base = at + 2 + (count + 1) * size;
    let items = (0..count).map(|i| data.get(base + offset(i)?..base + offset(i + 1)?));
    Some((items.collect::<Option<_>>()?, base + offset(count)?))
}

/// The integer operands of a CFF dictionary by operator.
fn cff_dict(data: &[u8]) -> HashMap<u16, Vec<i64>> {
    let mut out = HashMap::new();
    let mut operands = Vec::new();
    let mut bytes = data.iter().map(|b| *b as i64);
    while let Some(first) = bytes.next() {
        let mut next = || bytes.next().unwrap_or(0);
        match first {
            0..=21 => {
                let operator = if first == 12 { 1200 + next() } else { first };
                out.insert(operator as u16, std::mem::take(&mut operands));
            }
            28 => operands.push((next() << 8 | next()) as i16 as i64),
            29 => {
                operands.push((next() << 24 | next() << 16 | next() << 8 | next()) as i32 as i64)
            }
            30 => {
                // A real number: digits in half bytes up to 15.
                bytes.find(|byte| byte & 15 == 15);
                operands.push(0);
            }
            32..=246 => operands.push(first - 139),
            247..=250 => operands.push((first - 247) * 256 + next() + 108),
            251..=254 => operands.push(-(first - 251) * 256 - next() - 108),
            _ => {}
        }
    }
    out
}

fn cff_names(data: &[u8]) -> Option<HashMap<u32, String>> {
    let data = &data[data.iter().position(|b| *b == 1)?..];
    let (_, at) = cff_index(data, *data.get(2)? as usize)?;
    let (dicts, at) = cff_index(data, at)?;
    let (strings, _) = cff_index(data, at)?;
    let top = cff_dict(dicts.first()?);
    if top.contains_key(&1230) {
        return None;
    }
    let offset = |key: u16| top.get(&key).and_then(|v| v.first()).copied().unwrap_or(0) as usize;
    let string = |id: usize| -> String {
        let standard = fontdata::list("CFFStandardStrings");
        match standard.get(id) {
            Some(name) => name.to_string(),
            None => strings.get(id - standard.len()).map_or_else(
                || ".notdef".into(),
                |name| name.iter().map(|b| *b as char).collect(),
            ),
        }
    };

    let glyphs = u16_at(data, offset(17))?;
    let byte = |at: usize| data.get(at).map(|b| *b as usize);
    let charset: Vec<String> = match offset(15) {
        n @ 0..=2 => {
            let name = ["ISOAdobeCharset", "ExpertCharset", "ExpertSubsetCharset"][n];
            fontdata::list(name).iter().map(|n| n.to_string()).collect()
        }
        mut at => {
            let format = byte(at)?;
            at += 1;
            let mut names = vec![".notdef".to_string()];
            while names.len() < glyphs {
                let first = u16_at(data, at)?;
                at += 2;
                let more = match format {
                    0 => 0,
                    1 => byte(at)?,
                    _ => u16_at(data, at)?,
                };
                at += format.min(2);
                names.extend((first..=first + more).map(string));
            }
            names
        }
    };

    let mut codes: HashMap<u32, usize> = HashMap::new();
    match offset(16) {
        n @ 0..=1 => {
            let name = ["StandardEncoding", "ExpertEncoding"][n];
            let base = fontdata::encoding(name);
            for (glyph, name) in charset.iter().enumerate() {
                if let Some(code) = base.iter().position(|n| n == name) {
                    codes.insert(code as u32, glyph);
                }
            }
        }
        mut at => {
            let format = byte(at)?;
            let count = byte(at + 1)?;
            at += 2;
            let mut glyph = 1;
            for _ in 0..count {
                let first = byte(at)?;
                at += 1;
                let more = if format & 0x7f == 0 {
                    0
                } else {
                    at += 1;
                    byte(at - 1)?
                };
                for code in first..=first + more {
                    codes.insert(code as u32, glyph);
                    glyph += 1;
                }
            }
            if format & 0x80 != 0 {
                for i in 0..byte(at)? {
                    let name = string(u16_at(data, at + 2 + i * 3)?);
                    if let Some(glyph) = charset.iter().position(|n| *n == name) {
                        codes.insert(byte(at + 1 + i * 3)? as u32, glyph);
                    }
                }
            }
        }
    }
    codes.retain(|_, glyph| *glyph < charset.len());
    let name = |(code, glyph): (u32, usize)| (code, charset[glyph].clone());
    Some(codes.into_iter().map(name).collect())
}
