//! Character maps: how a font's bytes split into codes, and what they map to.
//!
//! Embedded maps are read with pdf.js's rules, including its handling of
//! malformed ones, so that the extracted text has the same length.

use std::{collections::HashMap, rc::Rc};

use hayro_cmap::{BfString, CMap, CMapName, WritingMode};

/// The widest range pdf.js expands.
const MAX_RANGE: u32 = (1 << 24) - 1;

#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Code(u32),
    Bytes(Rc<[u8]>),
}

pub enum CodeMap {
    /// Two-byte codes that are the glyph numbers.
    Identity { vertical: bool },
    /// One of the maps defined by the PDF standard.
    Predefined(Box<CMap>),
    Embedded(Embedded),
}

#[derive(Default)]
pub struct Embedded {
    name: String,
    vertical: bool,
    /// Lowest and highest code for codes of one to four bytes.
    ranges: [Vec<(u32, u32)>; 4],
    map: HashMap<u32, Target>,
    base: Option<Box<CodeMap>>,
}

impl CodeMap {
    pub fn predefined(name: &[u8]) -> Option<Self> {
        match name {
            b"Identity-H" => Some(Self::Identity { vertical: false }),
            b"Identity-V" => Some(Self::Identity { vertical: true }),
            _ => {
                let data = hayro_cmap::load_embedded(CMapName::from_bytes(name))?;
                CMap::parse(data, |name| hayro_cmap::load_embedded(name))
                    .map(|map| Self::Predefined(Box::new(map)))
            }
        }
    }

    pub fn parse(data: &[u8]) -> Option<Self> {
        let map = Embedded::parse(data)?;
        let identity = matches!(map.name.as_str(), "Identity-H" | "Identity-V")
            && map.map.len() == 0x10000
            && map.map.iter().all(|(code, to)| *to == Target::Code(*code));
        if identity {
            return Self::predefined(map.name.as_bytes());
        }
        Some(Self::Embedded(map))
    }

    pub fn vertical(&self) -> bool {
        match self {
            Self::Identity { vertical } => *vertical,
            Self::Predefined(map) => map.metadata().writing_mode == Some(WritingMode::Vertical),
            Self::Embedded(map) => map.vertical,
        }
    }

    /// Whether the map comes with the PDF standard, other than the identity.
    pub fn is_predefined(&self) -> bool {
        matches!(self, Self::Predefined(_))
    }

    /// Everything the map gives as Unicode, in UTF-16.
    pub fn to_unicode(&self) -> HashMap<u32, Vec<u16>> {
        let unicode = |code| Some((code, self.unicode(code)?));
        match self {
            Self::Embedded(map) if map.base.is_none() => {
                map.map.keys().copied().filter_map(unicode).collect()
            }
            _ => (0..0x10000).filter_map(unicode).collect(),
        }
    }

    pub fn lookup(&self, code: u32, bytes: u8) -> Option<Target> {
        match self {
            Self::Identity { .. } => (code <= 0xffff).then_some(Target::Code(code)),
            Self::Predefined(map) => map.lookup_cid_code(code, bytes).map(Target::Code),
            Self::Embedded(map) => map.map.get(&code).cloned().or_else(|| {
                let base = map.base.as_ref()?;
                base.lookup(code, bytes)
            }),
        }
    }

    /// The code at `at` and the number of bytes it takes.
    pub fn read(&self, text: &[u8], at: usize) -> (u32, u8) {
        let mut code = 0u32;
        for n in 0..4u8 {
            let byte = text.get(at + n as usize).copied().unwrap_or(0);
            code = code << 8 | byte as u32;
            if self.in_codespace(code, n + 1) {
                return (code, n + 1);
            }
        }
        (0, 1)
    }

    fn in_codespace(&self, code: u32, bytes: u8) -> bool {
        match self {
            Self::Identity { .. } => bytes == 2 && code <= 0xffff,
            Self::Predefined(map) => std::iter::successors(Some(&**map), |map| map.base())
                .find(|map| !map.codespace_ranges().is_empty())
                .is_some_and(|map| {
                    map.codespace_ranges().iter().any(|range| {
                        range.byte_len() == bytes && (range.low()..=range.high()).contains(&code)
                    })
                }),
            Self::Embedded(map) => {
                if map.ranges.iter().all(Vec::is_empty) {
                    return map
                        .base
                        .as_ref()
                        .is_some_and(|base| base.in_codespace(code, bytes));
                }
                map.ranges[bytes as usize - 1]
                    .iter()
                    .any(|(low, high)| (*low..=*high).contains(&code))
            }
        }
    }

    /// What a map to Unicode gives for `code`, in UTF-16.
    pub fn unicode(&self, code: u32) -> Option<Vec<u16>> {
        match self {
            Self::Identity { .. } => (code <= 0xffff).then(|| vec![code as u16]),
            Self::Predefined(map) => map.lookup_bf_string(code).map(|text| match text {
                BfString::Char(c) => c.encode_utf16(&mut [0; 2]).to_vec(),
                BfString::String(text) => text.encode_utf16().collect(),
            }),
            Self::Embedded(map) => match map.map.get(&code) {
                Some(Target::Code(code)) => {
                    let c = char::from_u32(*code).unwrap_or(char::REPLACEMENT_CHARACTER);
                    Some(c.encode_utf16(&mut [0; 2]).to_vec())
                }
                Some(Target::Bytes(bytes)) => Some(decode_utf16(bytes)),
                None => map.base.as_ref()?.unicode(code),
            },
        }
    }
}

/// Big-endian UTF-16 as pdf.js reads it: whatever follows the first half of a
/// surrogate pair completes it.
fn decode_utf16(bytes: &[u8]) -> Vec<u16> {
    let mut units = bytes
        .chunks(2)
        .map(|pair| (pair[0] as u16) << 8 | pair.get(1).copied().unwrap_or(0) as u16);
    let mut out = Vec::new();
    while let Some(unit) = units.next() {
        if unit & 0xf800 == 0xd800 {
            let next = units.next().unwrap_or(0);
            out.extend([0xd800 | unit & 0x3ff, 0xdc00 | next & 0x3ff]);
        } else {
            out.push(unit);
        }
    }
    out
}

fn code_of(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |code, b| code << 8 | *b as u32)
}

#[derive(Debug, PartialEq)]
enum Token {
    Bytes(Vec<u8>),
    Name(Vec<u8>),
    Number(f64),
    Word(Vec<u8>),
}

struct Lexer<'a> {
    data: &'a [u8],
    at: usize,
}

fn is_space(b: u8) -> bool {
    matches!(b, 0 | 9 | 10 | 12 | 13 | 32)
}

fn is_delimiter(b: u8) -> bool {
    is_space(b)
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

impl Lexer<'_> {
    fn peek(&self) -> Option<u8> {
        self.data.get(self.at).copied()
    }

    fn word(&mut self) -> Vec<u8> {
        let start = self.at;
        while self.peek().is_some_and(|b| !is_delimiter(b)) {
            self.at += 1;
        }
        self.data[start..self.at].to_vec()
    }

    fn next(&mut self) -> Option<Token> {
        loop {
            match self.peek()? {
                b'%' => {
                    while self.peek().is_some_and(|b| b != b'\n' && b != b'\r') {
                        self.at += 1;
                    }
                }
                b if is_space(b) => self.at += 1,
                _ => break,
            }
        }
        let first = self.peek()?;
        match first {
            b'/' => {
                self.at += 1;
                Some(Token::Name(self.word()))
            }
            b'(' => Some(Token::Bytes(self.string())),
            b'<' if self.data.get(self.at + 1) != Some(&b'<') => {
                self.at += 1;
                let mut out = Vec::new();
                let mut half = None;
                while let Some(b) = self.peek() {
                    self.at += 1;
                    if b == b'>' {
                        break;
                    }
                    let Some(digit) = (b as char).to_digit(16) else {
                        continue;
                    };
                    match half.take() {
                        Some(high) => out.push((high << 4 | digit) as u8),
                        None => half = Some(digit),
                    }
                }
                Some(Token::Bytes(out))
            }
            b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b')' => {
                let double = matches!(first, b'<' | b'>') && self.data.get(self.at + 1) == Some(&first);
                self.at += 1 + usize::from(double);
                Some(Token::Word(vec![first]))
            }
            b'0'..=b'9' | b'+' | b'-' | b'.' => {
                let start = self.at;
                self.at += 1;
                while self
                    .peek()
                    .is_some_and(|b| b.is_ascii_digit() || b == b'.' || b == b'-')
                {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.data[start..self.at]).unwrap_or("");
                Some(Token::Number(text.parse().unwrap_or(0.0)))
            }
            _ => Some(Token::Word(self.word())),
        }
    }

    fn string(&mut self) -> Vec<u8> {
        self.at += 1;
        let mut out = Vec::new();
        let mut depth = 1;
        while let Some(b) = self.peek() {
            self.at += 1;
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                b'\\' => {
                    let Some(escaped) = self.peek() else { break };
                    self.at += 1;
                    match escaped {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'\n' | b'\r' => {}
                        b'0'..=b'7' => {
                            let mut value = (escaped - b'0') as u32;
                            for _ in 0..2 {
                                let Some(digit @ b'0'..=b'7') = self.peek() else {
                                    break;
                                };
                                self.at += 1;
                                value = value << 3 | (digit - b'0') as u32;
                            }
                            out.push(value as u8);
                        }
                        other => out.push(other),
                    }
                    continue;
                }
                _ => {}
            }
            out.push(b);
        }
        out
    }
}

impl Embedded {
    fn parse(data: &[u8]) -> Option<Self> {
        let mut map = Self::default();
        let mut lexer = Lexer { data, at: 0 };
        let mut previous = None;
        let mut base = None;
        while let Some(token) = lexer.next() {
            match token {
                Token::Name(name) => {
                    match name.as_slice() {
                        b"WMode" => {
                            if let Some(Token::Number(mode)) = lexer.next() {
                                map.vertical = mode != 0.0;
                            }
                        }
                        b"CMapName" => {
                            if let Some(Token::Name(name)) = lexer.next() {
                                map.name = String::from_utf8_lossy(&name).into_owned();
                            }
                        }
                        _ => {}
                    }
                    previous = Some(name);
                }
                // Reading goes on after a malformed section, as in pdf.js.
                Token::Word(word) => _ = match word.as_slice() {
                    b"endcmap" => break,
                    b"usecmap" => {
                        base = previous.clone();
                        Some(())
                    }
                    b"begincodespacerange" => map.codespace(&mut lexer),
                    b"beginbfchar" | b"begincidchar" => map.chars(&mut lexer, word == b"beginbfchar"),
                    b"beginbfrange" => map.bf_ranges(&mut lexer),
                    b"begincidrange" => map.cid_ranges(&mut lexer),
                    _ => Some(()),
                },
                _ => {}
            }
        }
        if let Some(name) = base {
            map.base = Some(Box::new(CodeMap::predefined(&name)?));
        }
        Some(map)
    }

    /// The next string of a section; `None` at its end or if it is malformed.
    fn bytes(lexer: &mut Lexer) -> Option<Vec<u8>> {
        match lexer.next()? {
            Token::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }

    fn integer(lexer: &mut Lexer) -> Option<u32> {
        match lexer.next()? {
            Token::Number(n) if n.fract() == 0.0 => Some(n as i64 as u32),
            _ => None,
        }
    }

    fn codespace(&mut self, lexer: &mut Lexer) -> Option<()> {
        loop {
            let low = Self::bytes(lexer)?;
            let high = Self::bytes(lexer)?;
            let range = (code_of(&low), code_of(&high));
            self.ranges.get_mut(high.len().wrapping_sub(1))?.push(range);
        }
    }

    fn chars(&mut self, lexer: &mut Lexer, unicode: bool) -> Option<()> {
        loop {
            let code = code_of(&Self::bytes(lexer)?);
            let to = if unicode {
                Target::Bytes(Self::bytes(lexer)?.into())
            } else {
                Target::Code(Self::integer(lexer)?)
            };
            self.map.insert(code, to);
        }
    }

    fn cid_ranges(&mut self, lexer: &mut Lexer) -> Option<()> {
        loop {
            let low = code_of(&Self::bytes(lexer)?);
            let high = code_of(&Self::bytes(lexer)?);
            let first = Self::integer(lexer)?;
            if high.checked_sub(low).is_some_and(|size| size > MAX_RANGE) {
                return None;
            }
            for code in low..=high {
                self.map
                    .insert(code, Target::Code(first.wrapping_add(code - low)));
            }
        }
    }

    fn bf_ranges(&mut self, lexer: &mut Lexer) -> Option<()> {
        loop {
            let low = code_of(&Self::bytes(lexer)?);
            let high = code_of(&Self::bytes(lexer)?);
            let mut to = match lexer.next()? {
                Token::Bytes(bytes) => bytes,
                Token::Number(n) => vec![n as u8],
                Token::Word(word) if word == b"[" => {
                    let mut items = Vec::new();
                    loop {
                        match lexer.next()? {
                            Token::Word(word) if word == b"]" => break,
                            Token::Bytes(bytes) => items.push(Target::Bytes(bytes.into())),
                            Token::Number(n) => items.push(Target::Code(n as u32)),
                            _ => {}
                        }
                    }
                    self.map.extend((low..=high).zip(items));
                    continue;
                }
                _ => return None,
            };
            if high.checked_sub(low).is_some_and(|size| size > MAX_RANGE) {
                return None;
            }
            for code in low..=high {
                self.map.insert(code, Target::Bytes(to.as_slice().into()));
                let last = to.len().wrapping_sub(1);
                let Some(byte) = to.get_mut(last) else { break };
                let (next, carry) = byte.overflowing_add(1);
                *byte = next;
                if carry && let Some(byte) = last.checked_sub(1).and_then(|i| to.get_mut(i)) {
                    *byte = byte.wrapping_add(1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(map: &CodeMap, code: u32) -> Option<String> {
        map.unicode(code)
            .map(|units| String::from_utf16_lossy(&units))
    }

    #[test]
    fn reads_embedded_maps() {
        let map = CodeMap::parse(
            b"/CMapName /X def 1 begincodespacerange <00> <FF> endcodespacerange
              2 beginbfchar <01> <00660066> <02> <D835DC00> endbfchar
              2 beginbfrange <10> <12> <00FE> <20> <21> [<0041> <00420043>] endbfrange endcmap",
        )
        .unwrap();
        assert_eq!(map.read(b"\x10\x11", 1), (0x11, 1));
        assert_eq!(text(&map, 1).unwrap(), "ff");
        assert_eq!(text(&map, 2).unwrap(), "\u{1d400}");
        assert_eq!(text(&map, 0x12).unwrap(), "\u{100}");
        assert_eq!(text(&map, 0x21).unwrap(), "BC");
        assert_eq!(text(&map, 0x22), None);
        assert_eq!(map.to_unicode().len(), 7);
    }

    #[test]
    fn splits_text_with_predefined_maps() {
        let identity = CodeMap::predefined(b"Identity-V").unwrap();
        assert!(identity.vertical());
        assert_eq!(identity.read(b"\x01\x02\x03", 0), (0x102, 2));
        assert_eq!(identity.read(b"\x01\x02\x03", 2), (0x300, 2));
        let japanese = CodeMap::predefined(b"90ms-RKSJ-H").unwrap();
        assert_eq!(japanese.read(b"A\x82\xa0", 0), (0x41, 1));
        let (code, bytes) = japanese.read(b"A\x82\xa0", 1);
        assert_eq!((code, bytes), (0x82a0, 2));
        let Some(Target::Code(cid)) = japanese.lookup(code, bytes) else {
            panic!("no glyph");
        };
        let unicode = CodeMap::predefined(b"Adobe-Japan1-UCS2").unwrap();
        assert_eq!(text(&unicode, cid).unwrap(), "あ");
    }
}
