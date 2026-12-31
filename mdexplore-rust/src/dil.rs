//! Recovery of the declarative "DIL"/ATLAS cards found in exported ChatGPT
//! Markdown. Nothing here executes JavaScript: only bounded literal data,
//! arithmetic, loops and the small expression vocabulary below are expanded to
//! plain HTML/SVG. An unsupported card is left intact for the ordinary
//! fallback, and source line counts are always preserved.
//!
//! This is a behavioural port of `mdexplore_app/atlas.py`, `dil_svg.py`,
//! `dil_widgets.py` and `dil_markdown.py`. The Python version hands card
//! expressions to `ast.parse`, so the expression grammar, number formatting and
//! character classes below are Python's, not JavaScript's or Rust's.
//!
//! Known differences, all of which concern input no export contains:
//! - f-strings, lambdas, `\N{name}` escapes, lone surrogate escapes and integers
//!   wider than 128 bits are rejected even where Python tolerates them.
//! - Identifiers are not NFKC-normalized, so a loop variable such as `µ` works.
//! - Where an exception would escape `render_atlas_cards` or
//!   `normalize_dil_markdown`, the card or value is kept as it was.
//! - Character classes follow the `regex` crate's newer Unicode version.

use regex::{Captures, Regex};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

type Outcome<T> = Result<T, String>;

fn fail<T>(message: &str) -> Outcome<T> {
    Err(message.to_owned())
}

// ---------------------------------------------------------------------------
// Python text semantics
// ---------------------------------------------------------------------------

/// Compiles a constant pattern with Python's meaning of `\w` and `\s`. Python's
/// `\b` has no direct equivalent here; patterns spell it out or use
/// [`word_before`] and [`word_after`].
fn python_regex(pattern: &str) -> Regex {
    let pattern = pattern
        .replace(r"\w", r"[\p{L}\p{N}_]")
        .replace(r"\s", r"[\s\x1c-\x1f]");
    Regex::new(&pattern).expect("constant pattern")
}

macro_rules! rx {
    ($pattern:expr) => {{
        static PATTERN: LazyLock<Regex> = LazyLock::new(|| python_regex($pattern));
        &*PATTERN
    }};
}

fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    rx!(r"^\w$").is_match(c.encode_utf8(&mut [0; 4]))
}

fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

fn word_before(text: &str, position: usize) -> bool {
    text[..position].chars().next_back().is_some_and(is_word)
}

fn word_after(text: &str, position: usize) -> bool {
    text[position..].chars().next().is_some_and(is_word)
}

fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// `str.splitlines(keepends=True)`.
fn split_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        let mut end = index + c.len_utf8();
        match c {
            '\r' => {
                if chars.next_if(|(_, next)| *next == '\n').is_some() {
                    end += 1;
                }
            }
            '\n' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}' => {}
            _ => continue,
        }
        lines.push(&text[start..end]);
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// The `\r\n` characters that end a line.
fn line_ending(line: &str) -> &str {
    &line[line.trim_end_matches(['\r', '\n']).len()..]
}

/// `re.sub` with a fallible callback.
fn substitute(
    pattern: &Regex,
    text: &str,
    mut replacement: impl FnMut(&Captures) -> Outcome<String>,
) -> Outcome<String> {
    let mut output = String::with_capacity(text.len());
    let mut position = 0;
    for found in pattern.captures_iter(text) {
        let whole = found.get_match();
        output.push_str(&text[position..whole.start()]);
        output.push_str(&replacement(&found)?);
        position = whole.end();
    }
    output.push_str(&text[position..]);
    Ok(output)
}

/// `re.sub(r"\b" + pattern, ...)` for a pattern that starts with an ASCII letter.
fn substitute_words(pattern: &Regex, text: &str, replacement: impl Fn(&str) -> String) -> String {
    let mut output = String::with_capacity(text.len());
    let (mut position, mut search) = (0, 0);
    while let Some(found) = pattern.find_at(text, search) {
        if word_before(text, found.start()) {
            search = found.start() + 1;
            continue;
        }
        output.push_str(&text[position..found.start()]);
        output.push_str(&replacement(found.as_str()));
        position = found.end();
        search = position;
    }
    output.push_str(&text[position..]);
    output
}

/// Counts matches of a tag-name pattern that end at a word boundary.
fn count_tags(pattern: &Regex, text: &str) -> usize {
    pattern
        .find_iter(text)
        .filter(|found| !word_after(text, found.end()))
        .count()
}

/// The first `name="value"` whose value is accepted by `valid`.
fn attribute<'a>(text: &'a str, name: &str, valid: impl Fn(&str) -> bool) -> Option<&'a str> {
    let opening = format!("{name}=\"");
    text.match_indices(&opening).find_map(|(start, _)| {
        if word_before(text, start) {
            return None;
        }
        let rest = &text[start + opening.len()..];
        rest.find('"')
            .map(|end| &rest[..end])
            .filter(|value| valid(value))
    })
}

/// `html.escape(text, quote=True)`.
fn escape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#x27;"),
            _ => output.push(c),
        }
    }
    output
}

fn named_entity(name: &str) -> Option<&'static str> {
    static TABLE: LazyLock<HashMap<&'static str, (String, bool)>> = LazyLock::new(|| {
        let mut table = HashMap::new();
        for entry in ENTITIES.split_ascii_whitespace() {
            let Some((name, codes)) = entry.split_once('=') else {
                continue;
            };
            let value = codes
                .split(',')
                .filter_map(|code| u32::from_str_radix(code, 16).ok().and_then(char::from_u32))
                .collect();
            let bare = name.strip_prefix('!');
            table.insert(bare.unwrap_or(name), (value, bare.is_some()));
        }
        table
    });
    match name.strip_suffix(';') {
        Some(name) => TABLE.get(name).map(|(value, _)| value.as_str()),
        None => TABLE
            .get(name)
            .filter(|(_, bare)| *bare)
            .map(|(value, _)| value.as_str()),
    }
}

/// The replacement Python uses for a numeric character reference.
fn numeric_entity(number: u32) -> Option<char> {
    const WINDOWS_1252: [u32; 32] = [
        0x20ac, 0x81, 0x201a, 0x192, 0x201e, 0x2026, 0x2020, 0x2021, 0x2c6, 0x2030, 0x160, 0x2039,
        0x152, 0x8d, 0x17d, 0x8f, 0x90, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
        0x2dc, 0x2122, 0x161, 0x203a, 0x153, 0x9d, 0x17e, 0x178,
    ];
    match number {
        0 => Some('\u{fffd}'),
        0x0d => Some('\r'),
        0x80..=0x9f => char::from_u32(WINDOWS_1252[(number - 0x80) as usize]),
        0x01..=0x08 | 0x0b | 0x0e..=0x1f | 0x7f | 0xfdd0..=0xfdef => None,
        _ if number <= 0x10ffff && number & 0xfffe == 0xfffe => None,
        _ => Some(char::from_u32(number).unwrap_or('\u{fffd}')),
    }
}

/// `html.unescape`. Fails only where Python refuses an oversized decimal.
fn unescape(text: &str) -> Outcome<String> {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        output.push_str(&rest[..start]);
        rest = &rest[start + 1..];
        if let Some(number) = rest.strip_prefix('#') {
            let (digits, radix) = match number.strip_prefix(['x', 'X']) {
                Some(digits) => (digits, 16),
                None => (number, 10),
            };
            let length = digits
                .find(|c: char| !c.is_digit(radix))
                .unwrap_or(digits.len());
            if length == 0 {
                output.push('&');
                continue;
            }
            if radix == 10 && length > MAX_INTEGER_DIGITS {
                return fail("Oversized character reference");
            }
            let value = digits[..length].bytes().fold(0u32, |value, digit| {
                let digit = char::from(digit).to_digit(radix).unwrap_or(0);
                value.saturating_mul(radix).saturating_add(digit)
            });
            output.extend(numeric_entity(value));
            rest = &digits[length..];
            rest = rest.strip_prefix(';').unwrap_or(rest);
            continue;
        }
        let mut end = rest
            .char_indices()
            .take(32)
            .find(|(_, c)| matches!(c, '\t' | '\n' | '\x0c' | ' ' | '<' | '&' | '#' | ';'))
            .map(|(index, _)| index)
            .or_else(|| rest.char_indices().nth(32).map(|(index, _)| index))
            .unwrap_or(rest.len());
        if end > 0 && rest[end..].starts_with(';') {
            end += 1;
        }
        let name = &rest[..end];
        if let Some(value) = named_entity(name) {
            output.push_str(value);
            rest = &rest[end..];
            continue;
        }
        // The longest known prefix of at least two characters wins.
        let prefix = name
            .char_indices()
            .skip(2)
            .map(|(index, _)| index)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .find_map(|index| named_entity(&name[..index]).map(|value| (value, index)));
        match prefix {
            Some((value, index)) => {
                output.push_str(value);
                output.push_str(&name[index..]);
            }
            None => {
                output.push('&');
                output.push_str(name);
            }
        }
        rest = &rest[end..];
    }
    output.push_str(rest);
    Ok(output)
}

// ---------------------------------------------------------------------------
// Python values
// ---------------------------------------------------------------------------

/// Python refuses to convert longer decimal strings to or from integers.
const MAX_INTEGER_DIGITS: usize = 4300;
/// Python's recursion limit stops the printing of deeper structures.
const MAX_VALUE_DEPTH: usize = 950;

#[derive(Clone, Debug)]
enum Value {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(Rc<str>),
    /// Shared like a Python reference, so nested reuse stays cheap.
    List(Rc<Nested<Value>>),
    Tuple(Rc<Nested<Value>>),
    Dict(Rc<Nested<(Value, Value)>>),
    /// An integer wider than 128 bits. Valid, but beyond every accepted limit.
    Huge,
    Complex,
    Set,
    /// Bytes and `...`: valid literals that no card can use.
    Other,
}

#[derive(Debug)]
struct Nested<T> {
    items: Vec<T>,
    depth: usize,
}

impl<T> Nested<T> {
    fn new(items: Vec<T>, depth: impl Fn(&T) -> usize) -> Outcome<Rc<Self>> {
        let depth = 1 + items.iter().map(depth).max().unwrap_or(0);
        if depth > MAX_VALUE_DEPTH {
            return fail("Value nesting limit");
        }
        Ok(Rc::new(Self { items, depth }))
    }
}

impl Value {
    fn string(text: impl Into<Rc<str>>) -> Self {
        Value::Str(text.into())
    }

    fn list(items: Vec<Value>) -> Outcome<Self> {
        Nested::new(items, Value::depth).map(Value::List)
    }

    fn tuple(items: Vec<Value>) -> Outcome<Self> {
        Nested::new(items, Value::depth).map(Value::Tuple)
    }

    /// Later duplicates replace the value but keep the first key, as in Python.
    fn dict(pairs: Vec<(Value, Value)>) -> Outcome<Self> {
        let mut positions = HashMap::new();
        let mut items: Vec<(Value, Value)> = Vec::with_capacity(pairs.len());
        for (key, value) in pairs {
            match positions.get(&key.hash_key()?) {
                Some(&position) => {
                    let item: &mut (Value, Value) = &mut items[position];
                    item.1 = value;
                }
                None => {
                    positions.insert(key.hash_key()?, items.len());
                    items.push((key, value));
                }
            }
        }
        Nested::new(items, |(key, value)| key.depth().max(value.depth())).map(Value::Dict)
    }

    fn depth(&self) -> usize {
        match self {
            Value::List(nested) | Value::Tuple(nested) => nested.depth,
            Value::Dict(nested) => nested.depth,
            _ => 0,
        }
    }

    /// Text that is equal exactly when two hashable values are equal.
    fn hash_key(&self) -> Outcome<String> {
        Ok(match self {
            Value::List(_) | Value::Dict(_) | Value::Set => return fail("Unhashable key"),
            Value::Bool(value) => format!("i{}", i128::from(*value)),
            Value::Float(value) => match exact_integer(*value) {
                Some(integer) => format!("i{integer}"),
                None => format!("f{value:e}"),
            },
            Value::Int(value) => format!("i{value}"),
            Value::Str(text) => format!("s{}:{text}", text.len()),
            Value::Tuple(nested) => {
                let mut key = String::from("(");
                for item in &nested.items {
                    key.push_str(&item.hash_key()?);
                    key.push(',');
                }
                key + ")"
            }
            Value::None => "none".to_owned(),
            Value::Huge => "huge".to_owned(),
            Value::Complex => "complex".to_owned(),
            Value::Other => "other".to_owned(),
        })
    }

    fn get(&self, name: &str) -> Option<&Value> {
        let Value::Dict(nested) = self else {
            return None;
        };
        nested
            .items
            .iter()
            .find(|(key, _)| matches!(key, Value::Str(text) if **text == *name))
            .map(|(_, value)| value)
    }

    fn truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(value) => *value,
            Value::Int(value) => *value != 0,
            Value::Float(value) => *value != 0.0,
            Value::Str(text) => !text.is_empty(),
            Value::List(nested) | Value::Tuple(nested) => !nested.items.is_empty(),
            Value::Dict(nested) => !nested.items.is_empty(),
            Value::Huge | Value::Complex | Value::Set | Value::Other => true,
        }
    }

    /// The operand of an arithmetic operator; booleans are not numbers here.
    fn number(&self) -> Outcome<Number> {
        match self {
            Value::Int(value) => Ok(Number::Int(*value)),
            Value::Float(value) => Ok(Number::Float(*value)),
            _ => fail("Not a number"),
        }
    }

    /// The operand of a comparison, where booleans do count as integers.
    fn comparable_number(&self) -> Option<f64> {
        match self {
            Value::Bool(value) => Some(f64::from(u8::from(*value))),
            Value::Int(value) => Some(*value as f64),
            Value::Float(value) => Some(*value),
            _ => None,
        }
    }

    fn equals(&self, other: &Value) -> bool {
        if let (Some(left), Some(right)) = (self.comparable_number(), other.comparable_number()) {
            return left == right;
        }
        match (self, other) {
            (Value::None, Value::None) => true,
            (Value::Str(left), Value::Str(right)) => left == right,
            (Value::List(left), Value::List(right)) => {
                Rc::ptr_eq(left, right)
                    || left.items.len() == right.items.len()
                        && left
                            .items
                            .iter()
                            .zip(&right.items)
                            .all(|(a, b)| a.equals(b))
            }
            (Value::Dict(left), Value::Dict(right)) => {
                Rc::ptr_eq(left, right)
                    || left.items.len() == right.items.len()
                        && left.items.iter().all(|(key, value)| {
                            right.items.iter().any(|(other_key, other_value)| {
                                key.equals(other_key) && value.equals(other_value)
                            })
                        })
            }
            _ => false,
        }
    }

    /// Python's `<`, `<=`, `>` and `>=`, or an error for unordered types.
    fn ordered(&self, operator: &str, other: &Value) -> Outcome<bool> {
        fn holds<T: PartialOrd + ?Sized>(operator: &str, left: &T, right: &T) -> bool {
            match operator {
                "<" => left < right,
                "<=" => left <= right,
                ">" => left > right,
                _ => left >= right,
            }
        }
        if let (Some(left), Some(right)) = (self.comparable_number(), other.comparable_number()) {
            return Ok(holds(operator, &left, &right));
        }
        match (self, other) {
            (Value::Str(left), Value::Str(right)) => Ok(holds(operator, &**left, &**right)),
            (Value::List(left), Value::List(right)) => {
                match left
                    .items
                    .iter()
                    .zip(&right.items)
                    .find(|(a, b)| !a.equals(b))
                {
                    Some((a, b)) => a.ordered(operator, b),
                    None => Ok(holds(operator, &left.items.len(), &right.items.len())),
                }
            }
            _ => fail("Unordered types"),
        }
    }

    /// `str(value)`, abandoned once it must exceed `limit` characters.
    fn text(&self, limit: usize) -> Outcome<Rc<str>> {
        if let Value::Str(text) = self {
            return Ok(text.clone());
        }
        let mut output = String::new();
        self.write_repr(&mut output, limit.saturating_mul(4))?;
        Ok(output.into())
    }

    fn write_repr(&self, output: &mut String, byte_limit: usize) -> Outcome<()> {
        if output.len() > byte_limit {
            return fail("Output limit");
        }
        match self {
            Value::None => output.push_str("None"),
            Value::Bool(true) => output.push_str("True"),
            Value::Bool(false) => output.push_str("False"),
            Value::Int(value) => output.push_str(&value.to_string()),
            Value::Float(value) => output.push_str(&float_text(*value)),
            Value::Str(text) => write_string_repr(text, output),
            Value::List(nested) => {
                output.push('[');
                write_items(&nested.items, output, byte_limit)?;
                output.push(']');
            }
            Value::Tuple(nested) => {
                output.push('(');
                write_items(&nested.items, output, byte_limit)?;
                output.push_str(if nested.items.len() == 1 { ",)" } else { ")" });
            }
            Value::Dict(nested) => {
                output.push('{');
                for (index, (key, value)) in nested.items.iter().enumerate() {
                    output.push_str(if index > 0 { ", " } else { "" });
                    key.write_repr(output, byte_limit)?;
                    output.push_str(": ");
                    value.write_repr(output, byte_limit)?;
                }
                output.push('}');
            }
            Value::Huge | Value::Complex | Value::Set | Value::Other => {
                return fail("Unsupported value");
            }
        }
        Ok(())
    }
}

fn write_items(items: &[Value], output: &mut String, byte_limit: usize) -> Outcome<()> {
    for (index, item) in items.iter().enumerate() {
        output.push_str(if index > 0 { ", " } else { "" });
        item.write_repr(output, byte_limit)?;
    }
    Ok(())
}

/// `repr` of a string.
fn write_string_repr(text: &str, output: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    output.push(quote);
    for c in text.chars() {
        match c {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            _ if c == quote => output.extend(['\\', c]),
            ' '..='~' => output.push(c),
            _ if !rx!(r"[\p{C}\p{Z}]").is_match(c.encode_utf8(&mut [0; 4])) => output.push(c),
            _ => {
                let code = u32::from(c);
                output.push_str(&match code {
                    0..=0xff => format!("\\x{code:02x}"),
                    0x100..=0xffff => format!("\\u{code:04x}"),
                    _ => format!("\\U{code:08x}"),
                });
            }
        }
    }
    output.push(quote);
}

/// `repr` of a float: shortest digits, exponent form outside 1e-4..1e16.
fn float_text(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let scientific = format!("{value:e}");
    let (digits, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let plain = value.to_string();
        let suffix = if plain.contains('.') { "" } else { ".0" };
        return plain + suffix;
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exponent.unsigned_abs())
}

/// `format(value, f".{places}f")`.
fn fixed_text(value: f64, places: usize) -> String {
    if value.is_finite() {
        format!("{value:.places$}")
    } else {
        float_text(value)
    }
}

fn exact_integer(value: f64) -> Option<i128> {
    (value.fract() == 0.0 && value.abs() < 1e38).then_some(value as i128)
}

/// The value of any Unicode decimal digit.
fn digit_value(c: char) -> Option<u32> {
    if c.is_ascii() {
        return c.to_digit(10);
    }
    let code = u32::from(c);
    let zero = DIGIT_ZEROS[..DIGIT_ZEROS.partition_point(|zero| *zero <= code)].last()?;
    (code - zero < 10).then_some(code - zero)
}

/// `int(text)` for text already matched by `\d+`; `None` beyond 128 bits.
fn decimal_integer(text: &str) -> Outcome<Option<i128>> {
    if char_count(text) > MAX_INTEGER_DIGITS {
        return fail("Integer limit");
    }
    Ok(text.chars().try_fold(0i128, |value, c| {
        value
            .checked_mul(10)?
            .checked_add(i128::from(digit_value(c)?))
    }))
}

/// `float(text)`.
fn parse_float(text: &str) -> Outcome<f64> {
    let mut plain = String::with_capacity(text.len());
    let mut previous = '\0';
    for c in text.trim().chars() {
        let c = match digit_value(c) {
            Some(digit) => char::from_digit(digit, 10).unwrap_or(c),
            None => c,
        };
        let grouping =
            (c == '_' && !previous.is_ascii_digit()) || (previous == '_' && !c.is_ascii_digit());
        if grouping {
            return fail("Invalid number");
        }
        if c != '_' {
            plain.push(c);
        }
        previous = c;
    }
    if previous == '_' {
        return fail("Invalid number");
    }
    plain.parse().map_err(|_| "Invalid number".to_owned())
}

#[derive(Clone, Copy)]
enum Number {
    Int(i128),
    Float(f64),
}

impl Number {
    fn float(self) -> f64 {
        match self {
            Number::Int(value) => value as f64,
            Number::Float(value) => value,
        }
    }

    fn negated(self) -> Value {
        match self {
            Number::Int(value) => Value::Int(-value),
            Number::Float(value) => Value::Float(-value),
        }
    }

    fn arithmetic(operator: &str, left: Number, right: Number) -> Outcome<Value> {
        use Number::{Float, Int};
        let (a, b) = (left.float(), right.float());
        if matches!(operator, "/" | "%") && b == 0.0 {
            return fail("Division by zero");
        }
        bounded_number(match (operator, left, right) {
            ("+", Int(a), Int(b)) => Int(a + b),
            ("-", Int(a), Int(b)) => Int(a - b),
            ("*", Int(a), Int(b)) => Int(a * b),
            ("+", ..) => Float(a + b),
            ("-", ..) => Float(a - b),
            ("*", ..) => Float(a * b),
            ("/", ..) => Float(a / b),
            // JS remainder has the dividend's sign (unlike Python modulo).
            ("%", ..) => {
                let quotient = (a / b).trunc();
                if !quotient.is_finite() {
                    return fail("Numeric limit");
                }
                match (left, right) {
                    (Int(a), Int(b)) => Int(a - quotient as i128 * b),
                    // An integer times an integer stays exact until subtracted.
                    (_, Int(b)) => Float(a - (quotient as i128 * b) as f64),
                    // Adding zero drops the sign an integer zero cannot have.
                    _ => Float(a - (quotient + 0.0) * b),
                }
            }
            _ => return fail("Unsupported expression"),
        })
    }
}

/// Every operand is bounded to 1e9 already, so products never overflow.
fn bounded_number(number: Number) -> Outcome<Value> {
    let magnitude = number.float().abs();
    if !magnitude.is_finite() || magnitude > 1e9 {
        return fail("Numeric limit");
    }
    Ok(match number {
        Number::Int(value) => Value::Int(value),
        Number::Float(value) => Value::Float(value),
    })
}

fn bounded_text(text: String) -> Outcome<Value> {
    if text.len() > 20_000 && char_count(&text) > 20_000 {
        return fail("Value limit");
    }
    Ok(Value::string(text))
}

// ---------------------------------------------------------------------------
// Python expression syntax
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Token {
    Name(String),
    Number(Value),
    /// A decoded string, or `None` for bytes.
    Text(Option<String>),
    Operator(&'static str),
    Newline,
    End,
}

/// Longest first, so that the first prefix match is the right one.
const OPERATORS: &[&str] = &[
    "**=", "//=", ">>=", "<<=", "...", "**", "//", ">>", "<<", "<=", ">=", "==", "!=", "->", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "@=", ":=", "<>", "(", ")", "[", "]", "{", "}", ":",
    ",", ";", "+", "-", "*", "/", "|", "&", "<", ">", "=", ".", "%", "~", "^", "@",
];

const KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
    "with", "yield",
];

struct Lexer<'a> {
    source: &'a str,
    position: usize,
}

impl Lexer<'_> {
    fn peek(&self) -> Option<char> {
        self.source[self.position..].chars().next()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.position += c.len_utf8();
        Some(c)
    }

    fn rest(&self) -> &str {
        &self.source[self.position..]
    }

    fn take_while(&mut self, accept: impl Fn(char) -> bool) -> &str {
        let start = self.position;
        while self.peek().is_some_and(&accept) {
            self.next();
        }
        &self.source[start..self.position]
    }

    /// Consumes a backslash-newline pair, which must not end the source.
    fn continuation(&mut self) -> Outcome<()> {
        self.next();
        if self.next() != Some('\n') || self.peek().is_none() {
            return fail("Invalid line continuation");
        }
        Ok(())
    }

    /// Skips the indentation of a new line and returns its width.
    fn indentation(&mut self) -> Outcome<usize> {
        let (mut column, mut continued) = (0, 0);
        loop {
            match self.peek() {
                Some(' ' | '\t') => column += 1,
                Some('\x0c') => column = 0,
                Some('\\') => {
                    continued = if continued > 0 { continued } else { column };
                    self.continuation()?;
                    continue;
                }
                _ => break,
            }
            self.next();
        }
        Ok(if continued > 0 { continued } else { column })
    }

    fn tokens(mut self) -> Outcome<Vec<Token>> {
        let mut tokens = Vec::new();
        let (mut brackets, mut line_start, mut blank) = (0usize, true, true);
        loop {
            if line_start {
                let indentation = self.indentation()?;
                let empty = matches!(self.peek(), Some('#' | '\n'));
                if indentation > 0 && brackets == 0 && !empty {
                    return fail("Unexpected indentation");
                }
                (line_start, blank) = (false, true);
            }
            let Some(c) = self.peek() else {
                tokens.push(Token::End);
                return Ok(tokens);
            };
            match c {
                ' ' | '\t' | '\x0c' => {
                    self.next();
                    continue;
                }
                '#' => {
                    self.take_while(|c| c != '\n');
                    continue;
                }
                '\\' => {
                    self.continuation()?;
                    continue;
                }
                '\n' => {
                    self.next();
                    line_start = true;
                    if !blank && brackets == 0 {
                        tokens.push(Token::Newline);
                    }
                    continue;
                }
                _ => blank = false,
            }
            let after = self.rest()[c.len_utf8()..].chars().next();
            if c.is_ascii_digit() || c == '.' && after.is_some_and(|c| c.is_ascii_digit()) {
                let number = self.number()?;
                tokens.push(Token::Number(number));
            } else if c == '"' || c == '\'' {
                tokens.push(Token::Text(self.string(false, false)?));
            } else if c == '_' || c.is_ascii_alphabetic() || !c.is_ascii() {
                tokens.push(self.name()?);
            } else {
                let Some(operator) = OPERATORS.iter().find(|op| self.rest().starts_with(**op))
                else {
                    return fail("Invalid character");
                };
                self.position += operator.len();
                match *operator {
                    "(" | "[" | "{" => brackets += 1,
                    ")" | "]" | "}" if brackets == 0 => return fail("Unmatched bracket"),
                    ")" | "]" | "}" => brackets -= 1,
                    _ => {}
                }
                if brackets > 200 {
                    return fail("Too many nested brackets");
                }
                tokens.push(Token::Operator(operator));
            }
        }
    }

    /// An identifier, or the string literal it turns out to prefix.
    fn name(&mut self) -> Outcome<Token> {
        let name = self
            .take_while(|c| c == '_' || c.is_ascii_alphanumeric() || !c.is_ascii())
            .to_owned();
        if matches!(self.peek(), Some('"' | '\'')) {
            match name.to_ascii_lowercase().as_str() {
                "u" => return self.string(false, false).map(Token::Text),
                "r" => return self.string(true, false).map(Token::Text),
                "b" => return self.string(false, true).map(Token::Text),
                "br" | "rb" => return self.string(true, true).map(Token::Text),
                // Python accepts these, though no card expression can use one.
                "f" | "fr" | "rf" => return fail("Unsupported f-string"),
                _ => {}
            }
        }
        if !name.is_ascii() && !rx!(r"^[\p{XID_Start}_]\p{XID_Continue}*$").is_match(&name) {
            return fail("Invalid identifier");
        }
        Ok(Token::Name(name))
    }

    /// Digits in groups separated by single underscores.
    fn digits(&mut self, digits: &mut String, accept: impl Fn(char) -> bool) -> Outcome<()> {
        loop {
            let group = self.take_while(&accept);
            if group.is_empty() {
                return fail("Invalid number");
            }
            digits.push_str(group);
            if self.peek() != Some('_') {
                return Ok(());
            }
            self.next();
        }
    }

    /// Only the start of an infix keyword may directly follow a number.
    fn number_end(&self) -> Outcome<()> {
        let rest = self.rest();
        let keyword = ["and", "else", "for", "if", "in", "is", "or", "not"]
            .iter()
            .any(|keyword| rest.starts_with(keyword));
        let identifier = |c: char| c == '_' || c.is_ascii_alphanumeric() || !c.is_ascii();
        if !keyword && rest.starts_with(identifier) {
            return fail("Invalid number");
        }
        Ok(())
    }

    fn number(&mut self) -> Outcome<Value> {
        let mut digits = String::new();
        if self.peek() == Some('0') {
            let radix = match self.rest().as_bytes().get(1).map(u8::to_ascii_lowercase) {
                Some(b'x') => 16,
                Some(b'o') => 8,
                Some(b'b') => 2,
                _ => 10,
            };
            if radix != 10 {
                self.position += 2;
                if self.peek() == Some('_') {
                    self.next();
                }
                self.digits(&mut digits, |c| c.is_digit(radix))?;
                if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    return fail("Invalid number");
                }
                self.number_end()?;
                return Ok(i128::from_str_radix(&digits, radix).map_or(Value::Huge, Value::Int));
            }
        }
        if self.peek() != Some('.') {
            self.digits(&mut digits, |c| c.is_ascii_digit())?;
        }
        let whole = digits.len();
        if self.peek() == Some('.') {
            self.next();
            digits.push('.');
            if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.digits(&mut digits, |c| c.is_ascii_digit())?;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            let mut following = self.rest()[1..].chars();
            let next = following.next();
            let signed = matches!(next, Some('+' | '-'));
            let digit = if signed { following.next() } else { next };
            if digit.is_some_and(|c| c.is_ascii_digit()) {
                self.next();
                digits.push('e');
                if signed {
                    digits.extend(self.next());
                }
                self.digits(&mut digits, |c| c.is_ascii_digit())?;
            } else if signed {
                return fail("Invalid number");
            }
        }
        if matches!(self.peek(), Some('j' | 'J')) {
            self.next();
            self.number_end()?;
            return Ok(Value::Complex);
        }
        self.number_end()?;
        if digits.len() > whole {
            return digits
                .parse()
                .map(Value::Float)
                .map_err(|_| "Invalid number".to_owned());
        }
        if digits.bytes().all(|digit| digit == b'0') {
            return Ok(Value::Int(0));
        }
        if digits.starts_with('0') {
            return fail("Leading zeros in a number");
        }
        Ok(decimal_integer(&digits)?.map_or(Value::Huge, Value::Int))
    }

    /// Decodes a literal from its opening quote. Bytes yield `None`.
    fn string(&mut self, raw: bool, bytes: bool) -> Outcome<Option<String>> {
        let start = self.position;
        let Some(quote) = self.next() else {
            return fail("Unterminated string");
        };
        let mut output = String::new();
        let mut closing = 1;
        if self.peek() == Some(quote) {
            self.next();
            if self.peek() != Some(quote) {
                return Ok((!bytes).then_some(output));
            }
            self.next();
            closing = 3;
        }
        let mut quotes = 0;
        while quotes < closing {
            let Some(c) = self.next() else {
                return fail("Unterminated string");
            };
            quotes = if c == quote { quotes + 1 } else { 0 };
            match c {
                '\n' if closing == 1 => return fail("Unterminated string"),
                '\\' if raw => {
                    output.push(c);
                    output.extend(self.next());
                }
                '\\' => self.escape_sequence(bytes, &mut output)?,
                _ => output.push(c),
            }
        }
        if bytes {
            return if self.source[start..self.position].is_ascii() {
                Ok(None)
            } else {
                fail("Invalid bytes")
            };
        }
        output.truncate(output.len() - closing);
        Ok(Some(output))
    }

    fn escape_sequence(&mut self, bytes: bool, output: &mut String) -> Outcome<()> {
        let Some(c) = self.next() else {
            return fail("Unterminated string");
        };
        let code = match c {
            '\n' => return Ok(()),
            '\\' | '\'' | '"' => {
                output.push(c);
                return Ok(());
            }
            'a' => 0x07,
            'b' => 0x08,
            'f' => 0x0c,
            'n' => 0x0a,
            'r' => 0x0d,
            't' => 0x09,
            'v' => 0x0b,
            '0'..='7' => {
                let mut code = u32::from(c) - u32::from('0');
                for _ in 0..2 {
                    if let Some(digit) = self.peek().and_then(|c| c.to_digit(8)) {
                        code = code * 8 + digit;
                        self.next();
                    }
                }
                code
            }
            'x' => self.hexadecimal(2)?,
            'u' if !bytes => self.hexadecimal(4)?,
            'U' if !bytes => self.hexadecimal(8)?,
            'N' if !bytes => return fail("Unsupported character name"),
            _ => {
                output.extend(['\\', c]);
                return Ok(());
            }
        };
        match char::from_u32(code) {
            Some(c) => output.push(c),
            // Rust text cannot hold the lone surrogates that Python allows.
            None => return fail("Invalid character escape"),
        }
        Ok(())
    }

    fn hexadecimal(&mut self, width: usize) -> Outcome<u32> {
        let mut code = 0u32;
        for _ in 0..width {
            let Some(digit) = self.next().and_then(|c| c.to_digit(16)) else {
                return fail("Invalid character escape");
            };
            code = code << 4 | digit;
        }
        Ok(code)
    }
}

#[derive(Debug)]
enum Node {
    Constant(Value),
    Name(String),
    List(Vec<usize>),
    Tuple(Vec<usize>),
    Set(Vec<usize>),
    /// A `**mapping` entry has no key.
    Dict(Vec<(Option<usize>, usize)>),
    Attribute(usize, String),
    Unary(&'static str, usize),
    Binary(&'static str, usize, usize),
    Compare(usize, Vec<(&'static str, usize)>),
    /// `or` when `any`, otherwise `and`.
    Logic {
        any: bool,
        operands: Vec<usize>,
    },
    Call {
        function: usize,
        arguments: Vec<usize>,
        keywords: bool,
    },
    Starred(usize),
    Subscript,
    /// Valid syntax that is rejected if it is ever evaluated.
    Unsupported,
}

/// Binding strengths, weakest first.
const OR: u8 = 0;
const AND: u8 = 1;
const NOT: u8 = 2;
const COMPARISON: u8 = 3;
const BIT_OR: u8 = 4;

/// Python's expression grammar. Everything Python can parse must parse here
/// too, because `||` and `&&` may skip an operand that could not be evaluated.
/// Lambdas and f-strings are the exceptions; no card expression needs them.
struct Parser {
    tokens: Vec<Token>,
    position: usize,
    nodes: Vec<Node>,
    /// The size of the equivalent Python syntax tree.
    size: usize,
    size_limit: usize,
    depth: usize,
}

impl Parser {
    fn parse(source: &str, size_limit: usize) -> Outcome<(Vec<Node>, usize)> {
        if source.contains('\0') {
            return fail("Invalid character");
        }
        let source = source.replace("\r\n", "\n").replace('\r', "\n");
        let lexer = Lexer {
            source: &source,
            position: 0,
        };
        let mut parser = Parser {
            tokens: lexer.tokens()?,
            position: 0,
            nodes: Vec::new(),
            size: 1,
            size_limit,
            depth: 0,
        };
        let first = parser.expression()?;
        let root = parser.tuple_after(first, Self::expression, |token| {
            matches!(token, Token::Newline | Token::End)
        })?;
        while matches!(parser.peek(), Token::Newline) {
            parser.position += 1;
        }
        match parser.peek() {
            Token::End => Ok((parser.nodes, root)),
            _ => fail("Invalid expression"),
        }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.position).unwrap_or(&Token::End)
    }

    fn peek_next(&self) -> &Token {
        self.tokens.get(self.position + 1).unwrap_or(&Token::End)
    }

    fn at(&self, operator: &str) -> bool {
        matches!(self.peek(), Token::Operator(found) if *found == operator)
    }

    fn at_word(&self, word: &str) -> bool {
        matches!(self.peek(), Token::Name(found) if found == word)
    }

    fn eat(&mut self, operator: &str) -> bool {
        let found = self.at(operator);
        self.position += usize::from(found);
        found
    }

    fn eat_word(&mut self, word: &str) -> bool {
        let found = self.at_word(word);
        self.position += usize::from(found);
        found
    }

    fn expect(&mut self, operator: &str) -> Outcome<()> {
        if self.eat(operator) {
            Ok(())
        } else {
            fail("Invalid expression")
        }
    }

    /// Records a node that stands for `size` nodes of the Python tree.
    fn add(&mut self, node: Node, size: usize) -> Outcome<usize> {
        self.count(size)?;
        self.nodes.push(node);
        Ok(self.nodes.len() - 1)
    }

    fn count(&mut self, size: usize) -> Outcome<()> {
        self.size += size;
        if self.size > self.size_limit {
            return fail("Expression node limit");
        }
        Ok(())
    }

    /// Bounds recursion. Brackets nest at most 200 deep and every other nested
    /// construct adds a node, so valid card expressions stay well below this.
    fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> Outcome<T>) -> Outcome<T> {
        if self.depth >= 480 {
            return fail("Expression depth limit");
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    /// Continues a comma-separated tuple, or returns `first` if there is none.
    fn tuple_after(
        &mut self,
        first: usize,
        mut item: impl FnMut(&mut Self) -> Outcome<usize>,
        ends: impl Fn(&Token) -> bool,
    ) -> Outcome<usize> {
        if !self.at(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat(",") && !ends(self.peek()) {
            items.push(item(self)?);
        }
        self.add(Node::Tuple(items), 2)
    }

    fn expression(&mut self) -> Outcome<usize> {
        let value = self.operators(OR)?;
        if !self.eat_word("if") {
            return Ok(value);
        }
        self.operators(OR)?;
        if !self.eat_word("else") {
            return fail("Invalid expression");
        }
        self.nested(Self::expression)?;
        self.add(Node::Unsupported, 1)
    }

    fn at_assignment(&self) -> bool {
        matches!(self.peek(), Token::Name(name) if !KEYWORDS.contains(&name.as_str()))
            && matches!(self.peek_next(), Token::Operator(":="))
    }

    fn named_expression(&mut self) -> Outcome<usize> {
        if !self.at_assignment() {
            return self.expression();
        }
        self.position += 2;
        self.expression()?;
        self.add(Node::Unsupported, 3)
    }

    /// An element of a bracketed display, which may be starred.
    fn element(&mut self) -> Outcome<usize> {
        if !self.eat("*") {
            return self.named_expression();
        }
        let value = self.operators(BIT_OR)?;
        self.add(Node::Starred(value), 2)
    }

    /// The infix operator at the current token: name, strength, token count.
    fn infix(&self) -> Option<(&'static str, u8, usize)> {
        let (operator, strength) = match self.peek() {
            Token::Name(name) => match name.as_str() {
                "or" => ("or", OR),
                "and" => ("and", AND),
                "in" => ("in", COMPARISON),
                "is" => {
                    let negated = matches!(self.peek_next(), Token::Name(name) if name == "not");
                    return Some(("is", COMPARISON, 1 + usize::from(negated)));
                }
                "not" => {
                    let member = matches!(self.peek_next(), Token::Name(name) if name == "in");
                    return member.then_some(("not in", COMPARISON, 2));
                }
                _ => return None,
            },
            Token::Operator(operator) => match *operator {
                "==" | "!=" | "<" | "<=" | ">" | ">=" => (*operator, COMPARISON),
                "|" => ("|", BIT_OR),
                "^" => ("^", 5),
                "&" => ("&", 6),
                "<<" | ">>" => (*operator, 7),
                "+" | "-" => (*operator, 8),
                "*" | "/" | "//" | "%" | "@" => (*operator, 9),
                _ => return None,
            },
            _ => return None,
        };
        Some((operator, strength, 1))
    }

    /// Precedence climbing over every operator of at least `weakest` strength.
    fn operators(&mut self, weakest: u8) -> Outcome<usize> {
        self.nested(|parser| parser.operator_chain(weakest))
    }

    fn operator_chain(&mut self, weakest: u8) -> Outcome<usize> {
        let mut left = if weakest <= NOT && self.eat_word("not") {
            let operand = self.operators(NOT)?;
            self.add(Node::Unary("not", operand), 2)?
        } else {
            self.factor()?
        };
        while let Some((operator, strength, length)) = self.infix() {
            if strength < weakest {
                break;
            }
            self.position += length;
            let right = self.operators(strength + 1)?;
            left = match strength {
                OR | AND => {
                    let mut operands = vec![left, right];
                    while self.eat_word(operator) {
                        operands.push(self.operators(strength + 1)?);
                    }
                    let any = strength == OR;
                    self.add(Node::Logic { any, operands }, 2)?
                }
                COMPARISON => {
                    let mut links = vec![(operator, right)];
                    while let Some((operator, COMPARISON, length)) = self.infix() {
                        self.position += length;
                        links.push((operator, self.operators(BIT_OR)?));
                    }
                    let size = 1 + links.len();
                    self.add(Node::Compare(left, links), size)?
                }
                _ => self.add(Node::Binary(operator, left, right), 2)?,
            };
        }
        Ok(left)
    }

    fn factor(&mut self) -> Outcome<usize> {
        for operator in ["+", "-", "~"] {
            if self.eat(operator) {
                let operand = self.nested(Self::factor)?;
                return self.add(Node::Unary(operator, operand), 2);
            }
        }
        let awaited = self.eat_word("await");
        let mut base = self.primary()?;
        if awaited {
            base = self.add(Node::Unsupported, 1)?;
        }
        if !self.eat("**") {
            return Ok(base);
        }
        let exponent = self.nested(Self::factor)?;
        self.add(Node::Binary("**", base, exponent), 2)
    }

    fn primary(&mut self) -> Outcome<usize> {
        let mut value = self.atom()?;
        loop {
            if self.eat(".") {
                let name = match self.peek() {
                    Token::Name(name) if !KEYWORDS.contains(&name.as_str()) => name.clone(),
                    _ => return fail("Invalid attribute"),
                };
                self.position += 1;
                value = self.add(Node::Attribute(value, name), 2)?;
            } else if self.eat("(") {
                value = self.call(value)?;
            } else if self.eat("[") {
                let first = self.slice()?;
                self.tuple_after(first, Self::slice, |token| {
                    matches!(token, Token::Operator("]"))
                })?;
                self.expect("]")?;
                value = self.add(Node::Subscript, 2)?;
            } else {
                return Ok(value);
            }
        }
    }

    fn slice(&mut self) -> Outcome<usize> {
        if !self.at(":") {
            let assignment = self.at_assignment();
            let index = self.named_expression()?;
            if assignment || !self.at(":") {
                return Ok(index);
            }
        }
        self.expect(":")?;
        self.slice_bound()?;
        if self.eat(":") {
            self.slice_bound()?;
        }
        self.add(Node::Unsupported, 1)
    }

    fn slice_bound(&mut self) -> Outcome<()> {
        if ![":", ",", "]"].iter().any(|operator| self.at(operator)) {
            self.expression()?;
        }
        Ok(())
    }

    fn call(&mut self, function: usize) -> Outcome<usize> {
        let mut arguments = Vec::new();
        let (mut keywords, mut unpacked) = (0, false);
        while !self.eat(")") {
            let named = matches!(self.peek(), Token::Name(name) if !KEYWORDS.contains(&name.as_str()))
                && matches!(self.peek_next(), Token::Operator("="));
            if self.eat("**") {
                self.expression()?;
                self.count(1)?;
                (keywords, unpacked) = (keywords + 1, true);
            } else if named {
                self.position += 2;
                self.expression()?;
                self.count(1)?;
                keywords += 1;
            } else if unpacked || keywords > 0 && !self.at("*") {
                return fail("Invalid argument order");
            } else if self.eat("*") {
                let value = self.expression()?;
                arguments.push(self.add(Node::Starred(value), 2)?);
            } else {
                let value = self.named_expression()?;
                if arguments.is_empty() && self.at_comprehension() {
                    arguments.push(self.comprehension(1)?);
                    self.expect(")")?;
                    break;
                }
                arguments.push(value);
            }
            if !self.at(")") {
                self.expect(",")?;
            }
        }
        let keywords = keywords > 0;
        self.add(
            Node::Call {
                function,
                arguments,
                keywords,
            },
            1,
        )
    }

    fn at_comprehension(&self) -> bool {
        self.at_word("for")
            || self.at_word("async")
                && matches!(self.peek_next(), Token::Name(name) if name == "for")
    }

    /// The `for` clauses that follow the element of a comprehension.
    fn comprehension(&mut self, size: usize) -> Outcome<usize> {
        while self.at_comprehension() {
            self.eat_word("async");
            self.eat_word("for");
            let first = self.target()?;
            let target = self.tuple_after(
                first,
                Self::target,
                |token| matches!(token, Token::Name(name) if name == "in"),
            )?;
            if !self.assignable(target) || !self.eat_word("in") {
                return fail("Invalid comprehension");
            }
            self.operators(OR)?;
            while self.eat_word("if") {
                self.operators(OR)?;
            }
            self.count(1)?;
        }
        self.add(Node::Unsupported, size)
    }

    fn target(&mut self) -> Outcome<usize> {
        if !self.eat("*") {
            return self.primary();
        }
        let value = self.primary()?;
        self.add(Node::Starred(value), 2)
    }

    fn assignable(&self, node: usize) -> bool {
        match &self.nodes[node] {
            Node::Name(_) | Node::Attribute(..) | Node::Subscript => true,
            Node::Starred(value) => self.assignable(*value),
            Node::List(items) | Node::Tuple(items) => {
                items.iter().all(|item| self.assignable(*item))
            }
            _ => false,
        }
    }

    fn atom(&mut self) -> Outcome<usize> {
        if self.eat("(") {
            return self.parenthesized();
        }
        if self.eat("{") {
            return self.braces();
        }
        if !self.eat("[") {
            return self.leaf();
        }
        if self.eat("]") {
            return self.add(Node::List(Vec::new()), 2);
        }
        let starred = self.at("*");
        let first = self.element()?;
        self.display(first, starred, "]", Node::List, 2)
    }

    /// A name or a literal.
    fn leaf(&mut self) -> Outcome<usize> {
        let token = self.peek().clone();
        self.position += 1;
        match token {
            Token::Name(name) => match name.as_str() {
                "None" => self.add(Node::Constant(Value::None), 1),
                "True" => self.add(Node::Constant(Value::Bool(true)), 1),
                "False" => self.add(Node::Constant(Value::Bool(false)), 1),
                name if KEYWORDS.contains(&name) => fail("Invalid expression"),
                _ => self.add(Node::Name(name), 2),
            },
            Token::Number(value) => self.add(Node::Constant(value), 1),
            Token::Text(mut text) => {
                while let Token::Text(next) = self.peek().clone() {
                    text = match (text, next) {
                        (Some(text), Some(next)) => Some(text + &next),
                        (None, None) => None,
                        _ => return fail("Mixed bytes and text"),
                    };
                    self.position += 1;
                }
                let value = text.map_or(Value::Other, Value::string);
                self.add(Node::Constant(value), 1)
            }
            Token::Operator("...") => self.add(Node::Constant(Value::Other), 1),
            _ => fail("Invalid expression"),
        }
    }

    /// The rest of a list or set display after its first element, or of a
    /// comprehension if that is what follows.
    fn display(
        &mut self,
        first: usize,
        starred: bool,
        closing: &str,
        node: fn(Vec<usize>) -> Node,
        size: usize,
    ) -> Outcome<usize> {
        if !starred && self.at_comprehension() {
            let comprehension = self.comprehension(1)?;
            self.expect(closing)?;
            return Ok(comprehension);
        }
        let mut items = vec![first];
        while !self.eat(closing) {
            self.expect(",")?;
            if !self.at(closing) {
                items.push(self.element()?);
            }
        }
        self.add(node(items), size)
    }

    fn parenthesized(&mut self) -> Outcome<usize> {
        if self.eat(")") {
            return self.add(Node::Tuple(Vec::new()), 2);
        }
        if self.eat_word("yield") {
            if self.eat_word("from") {
                self.expression()?;
            } else if !self.at(")") {
                let first = self.yielded()?;
                self.tuple_after(first, Self::yielded, |token| {
                    matches!(token, Token::Operator(")"))
                })?;
            }
            self.expect(")")?;
            return self.add(Node::Unsupported, 1);
        }
        let starred = self.at("*");
        let first = self.element()?;
        if !starred && self.at_comprehension() {
            let generator = self.comprehension(1)?;
            self.expect(")")?;
            return Ok(generator);
        }
        if starred && !self.at(",") {
            return fail("Invalid starred expression");
        }
        let value = self.tuple_after(first, Self::element, |token| {
            matches!(token, Token::Operator(")"))
        })?;
        self.expect(")")?;
        Ok(value)
    }

    fn yielded(&mut self) -> Outcome<usize> {
        if self.at("*") {
            self.element()
        } else {
            self.expression()
        }
    }

    fn braces(&mut self) -> Outcome<usize> {
        if self.at("}") || self.at("**") {
            return self.dict(Vec::new());
        }
        let starred = self.at("*");
        let mapping = !starred && !self.at_assignment();
        let first = self.element()?;
        if !mapping || !self.eat(":") {
            return self.display(first, starred, "}", Node::Set, 1);
        }
        let value = self.expression()?;
        if self.at_comprehension() {
            let comprehension = self.comprehension(1)?;
            self.expect("}")?;
            return Ok(comprehension);
        }
        self.dict(vec![(Some(first), value)])
    }

    fn dict(&mut self, mut items: Vec<(Option<usize>, usize)>) -> Outcome<usize> {
        while !self.eat("}") {
            if !items.is_empty() {
                self.expect(",")?;
                if self.eat("}") {
                    break;
                }
            }
            if self.eat("**") {
                items.push((None, self.operators(BIT_OR)?));
            } else {
                let key = self.expression()?;
                self.expect(":")?;
                items.push((Some(key), self.expression()?));
            }
        }
        self.add(Node::Dict(items), 1)
    }
}

// ---------------------------------------------------------------------------
// Expression evaluation
// ---------------------------------------------------------------------------

type Scope = HashMap<String, Value>;

struct Evaluator<'a> {
    nodes: &'a [Node],
    values: &'a Scope,
}

impl Evaluator<'_> {
    fn read(&self, node: usize, level: usize) -> Outcome<Value> {
        if level > 32 {
            return fail("Expression depth limit");
        }
        let sub = |node: &usize| self.read(*node, level + 1);
        match &self.nodes[node] {
            Node::Constant(value) => match value {
                Value::None | Value::Bool(_) => Ok(value.clone()),
                Value::Int(_) | Value::Float(_) => bounded_number(value.number()?),
                Value::Str(text) if char_count(text) <= 20_000 => Ok(value.clone()),
                _ => fail("Value limit"),
            },
            Node::Name(name) => match self.values.get(name) {
                Some(value) => Ok(value.clone()),
                None => fail("Unsupported expression"),
            },
            Node::List(items) if items.len() <= 256 => {
                Value::list(items.iter().map(sub).collect::<Outcome<_>>()?)
            }
            Node::Dict(items) if items.len() <= 32 => {
                let mut pairs = Vec::with_capacity(items.len());
                for (key, value) in items {
                    let Some(key) = key else {
                        return fail("Unsupported expression");
                    };
                    pairs.push((sub(key)?, sub(value)?));
                }
                Value::dict(pairs)
            }
            Node::Attribute(parent, name) => match sub(parent)?.get(name) {
                Some(value) => Ok(value.clone()),
                None => fail("Unsupported expression"),
            },
            Node::Unary(operator @ ("-" | "+"), operand) => {
                let value = sub(operand)?;
                let number = value.number()?;
                Ok(if *operator == "-" {
                    number.negated()
                } else {
                    value
                })
            }
            Node::Binary(operator, left, right) => {
                let (left, right) = (sub(left)?, sub(right)?);
                Number::arithmetic(operator, left.number()?, right.number()?)
            }
            Node::Compare(left, links) => {
                let [(operator @ ("==" | "<" | "<=" | ">" | ">="), right)] = links.as_slice()
                else {
                    return fail("Unsupported expression");
                };
                let (left, right) = (sub(left)?, sub(right)?);
                Ok(Value::Bool(if *operator == "==" {
                    left.equals(&right)
                } else {
                    left.ordered(operator, &right)?
                }))
            }
            Node::Logic { any, operands } => {
                for operand in operands {
                    if sub(operand)?.truthy() == *any {
                        return Ok(Value::Bool(*any));
                    }
                }
                Ok(Value::Bool(!any))
            }
            Node::Call {
                function,
                arguments,
                keywords: false,
            } => match (self.math_function(*function), arguments.as_slice()) {
                (Some("pow"), [base, exponent]) => {
                    let (base, exponent) = (sub(base)?.number()?, sub(exponent)?.number()?);
                    if exponent.float().abs() > 1024.0 {
                        return fail("Unsupported expression");
                    }
                    bounded_number(Number::Float(base.float().powf(exponent.float())))
                }
                (Some("floor"), [value]) => bounded_number(match sub(value)?.number()? {
                    Number::Float(value) => Number::Int(value.floor() as i128),
                    integer => integer,
                }),
                _ => fail("Unsupported expression"),
            },
            _ => fail("Unsupported expression"),
        }
    }

    fn math_function(&self, function: usize) -> Option<&str> {
        match &self.nodes[function] {
            Node::Attribute(parent, name) => match &self.nodes[*parent] {
                Node::Name(module) if module == "Math" => Some(name),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The end of the quoted string that starts at `start`, escapes included.
fn quoted_end(source: &str, start: usize) -> Option<usize> {
    let mut chars = source[start..].char_indices();
    let (_, quote) = chars.next()?;
    while let Some((index, c)) = chars.next() {
        if c == quote {
            return Some(start + index + 1);
        }
        if c == '\\' && chars.next()?.1 == '\n' {
            return None;
        }
    }
    None
}

/// Rewrites the JavaScript spellings to Python's and quotes bare object keys.
/// Quoted labels remain byte-for-byte data.
fn translate(source: &str) -> String {
    let mut output = String::with_capacity(source.len() + 16);
    let mut position = 0;
    while let Some(c) = source[position..].chars().next() {
        let rest = &source[position..];
        if (c == '"' || c == '\'')
            && let Some(end) = quoted_end(source, position)
        {
            output.push_str(&source[position..end]);
            position = end;
            continue;
        }
        let word = if (c == '_' || c.is_ascii_alphabetic()) && !word_before(source, position) {
            let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
            &rest[..end]
        } else if let Some(operator) = ["===", "||", "&&"]
            .iter()
            .find(|operator| rest.starts_with(**operator))
        {
            operator
        } else {
            output.push(c);
            position += c.len_utf8();
            continue;
        };
        position += word.len();
        let key = source[position..]
            .trim_start_matches(is_space)
            .starts_with(':');
        if key && !matches!(word, "True" | "False") {
            output.extend(["'", word, "'"]);
            continue;
        }
        output.push_str(match word {
            "===" => "==",
            "||" => " or ",
            "&&" => " and ",
            "true" => "True",
            "false" => "False",
            "null" => "None",
            _ => word,
        });
    }
    output
}

fn expression(source: &str, values: &Scope, depth: usize) -> Outcome<Value> {
    if depth > 24 || source.len() > 10_000 && char_count(source) > 10_000 {
        return fail("Expression limit");
    }
    let source = strip(source);
    // Counted, callback-free repetition used by bar/dot and similar diagrams.
    let repeat = rx!(r"^Array\.from\(\{\s*length\s*:\s*(.+)\s*\}\)$");
    if let Some(found) = repeat.captures(source) {
        let count = match expression(&found[1], values, depth + 1)?.number()? {
            Number::Int(count) => Some(count),
            Number::Float(count) => exact_integer(count),
        };
        return match count.and_then(|count| usize::try_from(count).ok()) {
            Some(count) if count <= 256 => Value::list(vec![Value::None; count]),
            _ => fail("Repeat limit"),
        };
    }
    // A single, explicit vector path generator; no general callbacks or calls.
    let array = rx!(r#"^Array\.from\(\{length:(\d+)\},\((\w+),(\w+)\)=>\s*(`.*`)\)\.join\(" "\)$"#);
    if let Some(found) = array.captures(source) {
        let count = match decimal_integer(&found[1])? {
            Some(count @ 0..=256) => count,
            _ => return fail("Path limit"),
        };
        let mut scope = values.clone();
        let mut parts = Vec::new();
        for index in 0..count {
            scope.insert(found[3].to_owned(), Value::Int(index));
            parts.push(expression(&found[4], &scope, depth + 1)?.text(OUTPUT_LIMIT)?);
        }
        return Ok(Value::string(parts.join(" ")));
    }
    if let Some(found) = rx!(r"^\((.+)\)\.toFixed\(([0-6])\)$").captures(source) {
        let value = match expression(&found[1], values, depth + 1)? {
            Value::Str(text) => parse_float(&text)?,
            Value::Bool(value) => f64::from(u8::from(value)),
            value => value.number()?.float(),
        };
        let places = found[2].parse().unwrap_or(0);
        return Ok(Value::string(fixed_text(value, places)));
    }
    if source.starts_with('`') && source.ends_with('`') {
        return template(source, values, depth);
    }
    if let Some(found) = rx!(r"^(.+?)\?([^?:]+):([^?:]+)$").captures(source) {
        let condition = expression(&found[1], values, depth + 1)?.truthy();
        return expression(&found[if condition { 2 } else { 3 }], values, depth + 1);
    }
    let (nodes, root) = Parser::parse(&translate(source), 512)?;
    let nodes = &nodes;
    Evaluator { nodes, values }.read(root, 0)
}

fn template(source: &str, values: &Scope, depth: usize) -> Outcome<Value> {
    let source = source.get(1..source.len() - 1).unwrap_or("");
    let mut result = String::new();
    let mut position = 0;
    while let Some(offset) = source[position..].find("${") {
        let start = position + offset;
        let (inner, end) = braced(source, start + 1)?;
        result.push_str(&source[position..start]);
        result.push_str(&expression(inner, values, depth + 1)?.text(OUTPUT_LIMIT)?);
        position = end;
    }
    result.push_str(&source[position..]);
    bounded_text(result)
}

/// The text inside the braces that open at `start`, and the position after.
fn braced(source: &str, start: usize) -> Outcome<(&str, usize)> {
    let (mut depth, mut quote, mut escaped) = (1usize, None, false);
    for (index, byte) in source.bytes().enumerate().skip(start + 1) {
        if quote.is_some() {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if quote == Some(byte) {
                quote = None;
            }
            continue;
        }
        match byte {
            b'\'' | b'"' | b'`' => quote = Some(byte),
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return Ok((&source[start + 1..index], index + 1));
        }
    }
    fail("Unclosed expression")
}

// ---------------------------------------------------------------------------
// ATLAS cards
// ---------------------------------------------------------------------------

const OUTPUT_LIMIT: usize = 200_000;

/// Output text with its length in characters.
#[derive(Default)]
struct Output {
    text: String,
    length: usize,
}

impl Output {
    fn push(&mut self, text: &str) {
        self.text.push_str(text);
        self.length += char_count(text);
    }

    fn check(&self) -> Outcome<()> {
        if self.length > OUTPUT_LIMIT {
            return fail("Output limit");
        }
        Ok(())
    }

    /// Drops a trailing ` onClick=` so that its callback is never emitted.
    fn drop_event_attribute(&mut self) -> bool {
        let Some(before) = self.text.trim_end_matches(is_space).strip_suffix('=') else {
            return false;
        };
        let head = before.trim_end_matches(is_word);
        let name = before[head.len()..].strip_prefix("on");
        let start = head.trim_end_matches(is_space).len();
        if start == head.len()
            || !name.is_some_and(|name| name.starts_with(|c: char| c.is_ascii_uppercase()))
        {
            return false;
        }
        self.length -= char_count(&self.text[start..]);
        self.text.truncate(start);
        true
    }
}

/// Expands bounded data templates to static XML, escaping interpolated values.
pub fn expand_atlas(source: &str) -> Result<String, String> {
    expand(source, Scope::new(), 0)
}

fn expand(source: &str, mut values: Scope, depth: usize) -> Outcome<String> {
    if depth > 8 || source.len() > 100_000 && char_count(source) > 100_000 {
        return fail("Template limit");
    }
    let mut output = Output::default();
    let mut position = 0;
    while let Some(offset) = source[position..].find('{') {
        let start = position + offset;
        output.push(&source[position..start]);
        let (inner, end) = braced(source, start)?;
        let each = rx!(r"(?s)^#each\s+(.+)\s+as\s+(\w+)(?:\s*,\s*(\w+))?$");
        if let Some(found) = each.captures(inner) {
            let (close, after) = loop_end(source, end)?;
            let Value::List(items) = expression(&found[1], &values, 0)? else {
                return fail("Loop limit");
            };
            if items.items.len() > 256 {
                return fail("Loop limit");
            }
            for (index, item) in items.items.iter().enumerate() {
                let mut scope = values.clone();
                scope.insert(found[2].to_owned(), item.clone());
                if let Some(name) = found.get(3) {
                    scope.insert(name.as_str().to_owned(), Value::Int(index as i128));
                }
                output.push(&expand(&source[end..close], scope, depth + 1)?);
                output.check()?;
            }
            position = after;
            continue;
        }
        let state = rx!(r"^@body\s+const\s+\[(\w+),\s*\w+\]\s*=\s*DIL\.useState\((.+)\)\s*;?$");
        if let Some(found) = state.captures(inner) {
            let value = expression(&found[2], &values, 0)?;
            values.insert(found[1].to_owned(), value);
        } else if !output.drop_event_attribute() {
            // Event callbacks are deliberately discarded, never evaluated.
            let value = escape(&expression(inner, &values, 0)?.text(OUTPUT_LIMIT)?);
            if output.text.ends_with('=') {
                output.push(&format!("\"{value}\""));
            } else {
                output.push(&value);
            }
        }
        output.check()?;
        position = end;
    }
    output.push(&source[position..]);
    Ok(output.text)
}

/// Where the loop body starting at `start` ends, and where its `{/each}` does.
fn loop_end(source: &str, start: usize) -> Outcome<(usize, usize)> {
    let mut nesting = 1;
    for marker in rx!(r"\{#each|\{/each\}").find_iter(&source[start..]) {
        let (close, end) = (start + marker.start(), start + marker.end());
        if marker.as_str() == "{/each}" {
            nesting -= 1;
        } else if !word_after(source, end) {
            nesting += 1;
        }
        if nesting == 0 {
            return Ok((close, end));
        }
    }
    fail("Unclosed loop")
}

/// Renames the JSX spellings of SVG attributes to their SVG names.
pub fn normalize_svg_attributes(source: &str) -> String {
    let names = rx!(
        r"(?:fillOpacity|strokeOpacity|strokeWidth|strokeDasharray|strokeLinecap|strokeLinejoin|textAnchor|fontSize|fontWeight|dominantBaseline|clipPath)\s*="
    );
    substitute_words(names, source, hyphenate)
}

/// `strokeWidth =` to `stroke-width =`.
fn hyphenate(assignment: &str) -> String {
    let mut output = String::with_capacity(assignment.len() + 1);
    for c in assignment.chars() {
        if c.is_ascii_uppercase() {
            output.push('-');
        }
        output.push(c.to_ascii_lowercase());
    }
    output
}

fn component_element(name: &str) -> Option<&'static str> {
    match name {
        "card" => Some("section"),
        "row" | "box" | "grid" | "grid-item" | "caption" => Some("div"),
        "text" => Some("span"),
        "title" => Some("strong"),
        _ => None,
    }
}

fn card(
    source: &str,
    svg: &dyn Fn(&str) -> String,
    inline: &dyn Fn(&str) -> String,
) -> Outcome<String> {
    let expanded = expand_atlas(source)?;
    let mut graphics = Vec::new();
    let expanded = substitute(
        rx!(r"(?s)<svg(?:[^\w].*?)??</svg\s*>"),
        &expanded,
        |found| {
            graphics.push(svg(&normalize_svg_attributes(&found[0])));
            Ok(format!("ATLASGRAPHIC{}END", graphics.len() - 1))
        },
    )?;
    let mut open = Vec::new();
    let mut output = String::new();
    let text = |piece: &str, output: &mut String| {
        if piece.starts_with('<') {
            return fail("Invalid tag");
        }
        match strip(piece) {
            "" => output.push(' '),
            piece => output.push_str(&inline(piece)),
        }
        Ok(())
    };
    let mut position = 0;
    for tag in rx!(r"</?[A-Za-z][^>]*>").find_iter(&expanded) {
        text(&expanded[position..tag.start()], &mut output)?;
        output.push_str(&component(tag.as_str(), &mut open)?);
        position = tag.end();
    }
    text(&expanded[position..], &mut output)?;
    if !open.is_empty() {
        return fail("Unclosed component");
    }
    for (index, graphic) in graphics.iter().enumerate() {
        output = output.replace(&format!("ATLASGRAPHIC{index}END"), graphic);
    }
    Ok(output.replace('\n', " "))
}

/// Renders one tag. `open` holds the names of the components still open.
fn component(tag: &str, open: &mut Vec<String>) -> Outcome<String> {
    let body = tag.trim_start_matches('<').trim_end_matches('>');
    let (closing, body) = match body.strip_prefix('/') {
        Some(body) => (true, body),
        None => (false, body),
    };
    let end = body.find(|c| c != '-' && !is_word(c)).unwrap_or(body.len());
    // The name ends at a word boundary, so trailing hyphens are not part of it.
    let name = body[..end].trim_end_matches('-');
    let rest = &body[name.len()..];
    let (raw, empty) = match rest.strip_suffix('/') {
        Some(raw) => (raw, true),
        None => (rest, false),
    };
    let element = component_element(name);
    if closing {
        return match element {
            Some(element) if open.pop().as_deref() == Some(name) => Ok(format!("</{element}>")),
            _ => fail("Unbalanced component"),
        };
    }
    let attributes: HashMap<&str, &str> = rx!(r#"([\w-]+)="([^"]*)""#)
        .captures_iter(raw)
        .map(|found| found.extract())
        .map(|(_, [key, value])| (key, value))
        .collect();
    let get = |key: &str| attributes.get(key).copied().unwrap_or("");
    let element = match (element, name) {
        (Some(element), _) => element,
        (None, "divider") => return Ok("<hr>".to_owned()),
        (None, "spacer") => return Ok("<span style=\"flex:1\"></span>".to_owned()),
        (None, "slider") => return slider(&attributes),
        _ => return fail("Unsupported component"),
    };
    let mut styles: Vec<String> = Vec::new();
    if matches!(name, "card" | "box" | "row" | "grid") {
        if name == "grid" {
            let columns = attributes.get("columns").copied().unwrap_or("1");
            if !matches!(columns, "1" | "2" | "3" | "4" | "5" | "6") {
                return fail("Grid column limit");
            }
            styles.push("display:grid".to_owned());
            styles.push(format!(
                "grid-template-columns:repeat({columns},minmax(0,1fr))"
            ));
        } else {
            let direction = if name == "row" { "row" } else { "column" };
            styles.push("display:flex".to_owned());
            styles.push(format!("flex-direction:{direction}"));
        }
        if rx!(r"^\d{1,2}$").is_match(get("gap"))
            && let Some(gap) = decimal_integer(get("gap"))?
        {
            styles.push(format!("gap:{}px", gap * 4));
        }
    }
    for (key, property) in [("width", "width"), ("height", "height"), ("size", "width")] {
        let value = get(key);
        if rx!(r"^\d+(?:\.\d+)?(?:px|%)?$").is_match(value) {
            let unit = if value.ends_with("px") || value.ends_with('%') {
                ""
            } else {
                "px"
            };
            styles.push(format!("{property}:{value}{unit}"));
            if key == "size" {
                styles.push(format!("height:{value}"));
            }
        }
    }
    let background = get("background");
    if rx!(r"^#[\da-fA-F]{3,8}$").is_match(background) {
        styles.push(format!("background:{background}"));
    } else if background == "surface-tertiary" {
        styles.push("background:#e3e5e8".to_owned());
    }
    for (key, value, style) in [
        ("radius", "full", "border-radius:999px"),
        ("align", "center", "align-items:center"),
        ("justify", "center", "justify-content:center"),
        ("wrap", "wrap", "flex-wrap:wrap"),
    ] {
        if get(key) == value {
            styles.push(style.to_owned());
        }
    }
    let mut markup = format!(
        "<{element} class=\"atlas-{name}\" style=\"{}\">",
        styles.join(";")
    );
    if empty {
        markup.push_str(&format!("</{element}>"));
    } else {
        open.push(name.to_owned());
    }
    Ok(markup)
}

fn slider(attributes: &HashMap<&str, &str>) -> Outcome<String> {
    let number =
        |key: &str, default: &str| parse_float(attributes.get(key).copied().unwrap_or(default));
    let (minimum, maximum) = (number("min", "0")?, number("max", "100")?);
    let current = number("value", "0")?;
    let finite = [minimum, maximum, current]
        .iter()
        .all(|value| value.is_finite());
    if !finite || maximum <= minimum {
        return fail("Invalid slider bounds");
    }
    // The limits are integers in the original, so they print without ".0".
    let position = match 100.0 * (current - minimum) / (maximum - minimum) {
        position if position <= 0.0 => "0".to_owned(),
        position if position < 100.0 => float_text(position),
        _ => "100".to_owned(),
    };
    let marks = unescape(attributes.get("marks").copied().unwrap_or("[]"))?;
    let Value::List(marks) = literal(&marks)? else {
        return fail("Invalid slider marks");
    };
    if marks.items.len() > 32 {
        return fail("Invalid slider marks");
    }
    let mut labels = String::new();
    for label in marks.items.iter().filter_map(|mark| mark.get("label")) {
        labels.push_str(&format!(
            "<span>{}</span>",
            escape(&label.text(usize::MAX)?)
        ));
    }
    let value = escape(attributes.get("value").copied().unwrap_or(""));
    Ok(format!(
        "<div class=\"atlas-slider\" role=\"img\" aria-label=\"Saved slider value: {value}\">\
         <div class=\"atlas-slider-track\"><span style=\"left:{position}%\"></span></div>\
         <div class=\"atlas-slider-marks\">{labels}</div></div>\
         <div class=\"atlas-static-state\">Initial state: {value} (static export)</div>"
    ))
}

/// `ast.literal_eval`: Python literals and containers of them.
fn literal(source: &str) -> Outcome<Value> {
    let (nodes, root) = Parser::parse(source.trim_start_matches([' ', '\t']), usize::MAX)?;
    literal_value(&nodes, root)
}

fn literal_value(nodes: &[Node], node: usize) -> Outcome<Value> {
    let sub = |node: &usize| literal_value(nodes, *node);
    match &nodes[node] {
        Node::Constant(value) => Ok(value.clone()),
        Node::Tuple(items) => Value::tuple(items.iter().map(sub).collect::<Outcome<_>>()?),
        Node::List(items) => Value::list(items.iter().map(sub).collect::<Outcome<_>>()?),
        Node::Set(items) => {
            for item in items {
                sub(item)?.hash_key()?;
            }
            Ok(Value::Set)
        }
        Node::Call {
            function,
            arguments,
            keywords: false,
        } if arguments.is_empty() => match &nodes[*function] {
            Node::Name(name) if name == "set" => Ok(Value::Set),
            _ => fail("Malformed literal"),
        },
        Node::Dict(items) => {
            let mut pairs = Vec::with_capacity(items.len());
            for (key, value) in items {
                let Some(key) = key else {
                    return fail("Malformed literal");
                };
                pairs.push((sub(key)?, sub(value)?));
            }
            Value::dict(pairs)
        }
        Node::Binary("+" | "-", left, right) => {
            let left = signed_literal(nodes, *left)?;
            match (left, &nodes[*right]) {
                (Value::Int(_) | Value::Float(_) | Value::Huge, Node::Constant(Value::Complex)) => {
                    Ok(Value::Complex)
                }
                _ => fail("Malformed literal"),
            }
        }
        _ => signed_literal(nodes, node),
    }
}

fn signed_literal(nodes: &[Node], node: usize) -> Outcome<Value> {
    let (negative, operand) = match &nodes[node] {
        Node::Unary("-", operand) => (true, *operand),
        Node::Unary("+", operand) => (false, *operand),
        _ => (false, node),
    };
    match &nodes[operand] {
        Node::Constant(value @ (Value::Int(_) | Value::Float(_))) if negative => {
            Ok(value.number()?.negated())
        }
        Node::Constant(
            value @ (Value::Int(_) | Value::Float(_) | Value::Huge | Value::Complex),
        ) => Ok(value.clone()),
        _ => fail("Malformed literal"),
    }
}

/// Renders complete standalone cards outside code fences and leaves any card it
/// does not fully support as it was. `svg` renders an embedded graphic and
/// `inline` a run of Markdown text. The number of source lines never changes.
pub fn render_atlas_cards(
    source: &str,
    svg: &dyn Fn(&str) -> String,
    inline: &dyn Fn(&str) -> String,
) -> String {
    let lines = split_lines(source);
    let mut output = String::with_capacity(source.len());
    let mut fence: Option<&str> = None;
    let mut index = 0;
    while let Some(&line) = lines.get(index) {
        index += 1;
        if let Some(found) = rx!(r"^ {0,3}(`{3,}|~{3,})(.*)").captures(line) {
            let (_, [mark, info]) = found.extract();
            match fence {
                None => fence = Some(mark),
                Some(open) => {
                    if mark.starts_with(open) && strip(info).is_empty() {
                        fence = None;
                    }
                }
            }
        }
        if fence.is_none() && opens_card(line) {
            let start = index - 1;
            let closing = lines[start..]
                .iter()
                .take(501)
                .position(|line| line.contains("</card>"));
            if let Some(length) = closing {
                let end = start + length + 1;
                push_card(&lines[start..end], start, svg, inline, &mut output);
                index = end;
                continue;
            }
        }
        output.push_str(line);
    }
    output
}

fn opens_card(line: &str) -> bool {
    let text = line.trim_start_matches(' ');
    line.len() - text.len() <= 3 && text.starts_with("<card") && !word_after(text, "<card".len())
}

fn push_card(
    lines: &[&str],
    start: usize,
    svg: &dyn Fn(&str) -> String,
    inline: &dyn Fn(&str) -> String,
    output: &mut String,
) {
    let original = lines.concat();
    let Ok(rendered) = card(&original, svg, inline) else {
        output.push_str(&original);
        return;
    };
    let end = start + lines.len();
    let mapped = format!("<section data-md-line-start=\"{start}\" data-md-line-end=\"{end}\" ");
    output.push_str(&rendered.replacen("<section ", &mapped, 1));
    let endings = lines.iter().filter(|line| line.ends_with('\n')).count();
    output.push_str(&"\n".repeat(endings));
}

// ---------------------------------------------------------------------------
// SVG templates
// ---------------------------------------------------------------------------

/// Python's recursion limit stops deeper directives.
const MAX_DIRECTIVE_DEPTH: usize = 950;

/// `i`, `i * 4`, `i + 2` or `i * 4 - 2`.
fn index_number(expression: &str, index: usize) -> Outcome<i128> {
    let pattern = rx!(r"^i(?:\s*\*\s*(\d+))?(?:\s*([+-])\s*(\d+))?$");
    let Some(found) = pattern.captures(strip(expression)) else {
        return fail("Unsupported DIL SVG arithmetic expression");
    };
    let operand = |group: usize, default: i128| match found.get(group) {
        Some(digits) => decimal_integer(digits.as_str()),
        None => Ok(Some(default)),
    };
    let (factor, offset) = (operand(1, 1)?, operand(3, 0)?);
    let number = factor.and_then(|factor| (index as i128).checked_mul(factor));
    let number = number.zip(offset).and_then(|(number, offset)| {
        if found.get(2).is_some_and(|sign| sign.as_str() == "-") {
            number.checked_sub(offset)
        } else {
            number.checked_add(offset)
        }
    });
    number.ok_or_else(|| "Integer limit".to_owned())
}

fn predicate(expression: &str, index: usize) -> Outcome<bool> {
    let clauses: Vec<&str> = strip(expression).split("||").collect();
    if clauses.len() > 4 {
        return fail("Unsupported DIL SVG condition");
    }
    for clause in clauses {
        let pattern = rx!(r"^\s*i\s*(===|==|<=|<|>=|>)\s*(\d+)\s*$");
        let Some(found) = pattern.captures(clause) else {
            return fail("Unsupported DIL SVG condition");
        };
        let number = decimal_integer(&found[2])?.unwrap_or(i128::MAX);
        let index = index as i128;
        let holds = match &found[1] {
            "<" => index < number,
            "<=" => index <= number,
            ">" => index > number,
            ">=" => index >= number,
            _ => index == number,
        };
        if holds {
            return Ok(true);
        }
    }
    Ok(false)
}

fn svg_expression(expression: &str, index: usize, label: &str) -> Outcome<String> {
    let expression = strip(expression);
    if expression == "label" {
        return Ok(escape(label));
    }
    if expression.starts_with('`') && expression.ends_with('`') {
        let inner = expression.get(1..expression.len() - 1).unwrap_or("");
        if inner.contains('`') {
            return fail("Unsupported SVG template literal");
        }
        return substitute(rx!(r"\$\{([^{}]+)\}"), inner, |found| {
            index_number(&found[1], index).map(|number| number.to_string())
        });
    }
    let choice = rx!(r#"^(.+?)\s*\?\s*("[^"\n]*"|'[^'\n]*')\s*:\s*("[^"\n]*"|'[^'\n]*')$"#);
    if let Some(found) = choice.captures(expression) {
        let selected = &found[if predicate(&found[1], index)? { 2 } else { 3 }];
        return Ok(escape(selected.get(1..selected.len() - 1).unwrap_or("")));
    }
    index_number(expression, index).map(|number| number.to_string())
}

/// Quotes interpolated attributes, then replaces the remaining expressions.
fn interpolate(line: &str, index: usize, label: &str) -> Outcome<String> {
    let attributes = rx!(r"(\s+[A-Za-z][\w:.-]*)=\{(`[^`\n]*`|[^{}\n]*)\}");
    let line = substitute(attributes, line, |found| {
        let value = svg_expression(&found[2], index, label)?;
        Ok(format!("{}=\"{value}\"", &found[1]))
    })?;
    substitute(rx!(r"\{([^{}\n]+)\}"), &line, |found| {
        svg_expression(&found[1], index, label)
    })
}

/// A string-only JSON list within the accepted label limits.
fn literal_labels(source: &str) -> Option<Vec<String>> {
    let labels: Vec<String> = serde_json::from_str(source).ok()?;
    let accepted = labels.len() <= 32 && labels.iter().all(|label| char_count(label) < 256);
    accepted.then_some(labels)
}

enum Directive {
    Each(Vec<String>),
    If(String),
}

fn directive(line: &str) -> Outcome<Option<Directive>> {
    let line = strip(line);
    let each = rx!(r"^\{#each\s+(\[[^\n]*\])\s+as\s+label\s*,\s*i\s*\}$");
    if let Some(found) = each.captures(line) {
        return match literal_labels(&found[1]) {
            Some(labels) => Ok(Some(Directive::Each(labels))),
            None => fail("Unsupported SVG label list"),
        };
    }
    if let Some(found) = rx!(r"^\{#if\s+([^{}\n]+)\}$").captures(line) {
        return Ok(Some(Directive::If(found[1].to_owned())));
    }
    if ["{#", "{/", "{:"]
        .iter()
        .any(|marker| line.starts_with(marker))
    {
        return fail("Unsupported DIL SVG directive");
    }
    Ok(None)
}

/// The length of a directive's body: the lines before its closing marker.
fn body_length(lines: &[&str], directive: &Directive) -> Outcome<usize> {
    let (opening, closing) = match directive {
        Directive::Each(_) => ("{#each", "{/each}"),
        Directive::If(_) => ("{#if", "{/if}"),
    };
    let mut depth = 1;
    for (index, line) in lines.iter().enumerate() {
        let marker = strip(line);
        if marker.starts_with(opening) {
            depth += 1;
        } else if marker == closing {
            depth -= 1;
            if depth == 0 {
                return Ok(index);
            }
        }
    }
    fail("Unclosed DIL SVG directive")
}

/// Expands `lines` into `output` and returns the characters added.
fn svg_block(
    lines: &[&str],
    index: usize,
    label: &str,
    depth: usize,
    output: &mut String,
) -> Outcome<usize> {
    if depth > MAX_DIRECTIVE_DEPTH {
        return fail("DIL SVG nesting limit");
    }
    let (mut position, mut length) = (0, 0);
    while let Some(line) = lines.get(position) {
        position += 1;
        let Some(directive) = directive(line)? else {
            let line = interpolate(line, index, label)?;
            length += char_count(&line);
            output.push_str(&line);
            if length > OUTPUT_LIMIT {
                return fail("Expanded DIL SVG is too large");
            }
            continue;
        };
        let rest = &lines[position..];
        let body = &rest[..body_length(rest, &directive)?];
        position += body.len() + 1;
        match directive {
            Directive::Each(labels) => {
                for (index, label) in labels.iter().enumerate() {
                    length += svg_block(body, index, label, depth + 1, output)?;
                }
            }
            Directive::If(condition) => {
                if predicate(&condition, index)? {
                    length += svg_block(body, index, label, depth + 1, output)?;
                }
            }
        }
    }
    Ok(length)
}

/// Expands the loops and conditions of a legacy SVG template to static markup.
/// Only literal string lists, integer index arithmetic, simple index predicates
/// and literal choices are accepted; anything else is an error.
pub fn expand_dil_svg(source: &str) -> Result<String, String> {
    if !source.contains("{#each") && !source.contains("{#if") {
        return Ok(source.to_owned());
    }
    if source.len() > 100_000 && char_count(source) > 100_000 {
        return fail("DIL SVG template is too large");
    }
    let mut rendered = String::new();
    svg_block(&split_lines(source), 0, "", 0, &mut rendered)?;
    // Legacy exports sometimes autolinked the XML namespace value.
    let rendered = substitute_words(rx!(r#"xmlns\s*=\s*"[^"\n]*""#), &rendered, |found| {
        if found.contains("w3.org/2000/svg") {
            "xmlns=\"http://www.w3.org/2000/svg\"".to_owned()
        } else {
            found.to_owned()
        }
    });
    let names =
        rx!(r"(?:fillOpacity|strokeOpacity|strokeWidth|strokeDasharray|textAnchor|fontSize)\s*=");
    let rendered = substitute_words(names, &rendered, hyphenate);
    let markers = ["{#each", "{#if", "{/each}", "{/if}", "${"];
    if markers.iter().any(|marker| rendered.contains(marker)) {
        return fail("Unexpanded SVG template expression");
    }
    Ok(rendered)
}

// ---------------------------------------------------------------------------
// Known widgets
// ---------------------------------------------------------------------------

/// Replaces a range, keeping its newlines for source scroll synchronization.
fn replace_with_same_lines(source: &str, start: usize, end: usize, replacement: &str) -> String {
    let newlines = source[start..end].matches('\n').count();
    [
        &source[..start],
        replacement,
        &"\n".repeat(newlines),
        &source[end..],
    ]
    .concat()
}

/// The first group of every match.
fn groups<'a>(pattern: &Regex, text: &'a str) -> Vec<&'a str> {
    let found = pattern.captures_iter(text);
    found
        .filter_map(|found| found.get(1))
        .map(|group| group.as_str())
        .collect()
}

fn roadmap(source: &str) -> Option<String> {
    let marker = "<box border radius=\"lg\" padding={3} gap={3}>";
    let heading = "<title size=\"lg\">90-day roadmap</title>";
    let start = source
        .match_indices(marker)
        .map(|(start, _)| start)
        .find(|start| {
            let nearby = &source[*start..];
            let end = nearby
                .char_indices()
                .nth(190)
                .map_or(nearby.len(), |(end, _)| end);
            nearby[..end].contains(heading)
        })?;
    let close = start + source[start..].find("\n</box>")?;
    if char_count(&source[start..close]) > 8500 {
        return None;
    }
    let end = close + "\n</box>".len();
    let part = &source[start..end];
    let days = groups(
        rx!(r#"<text weight="medium" size="xs">(Days \d+-\d+)</text>"#),
        part,
    );
    let details = groups(
        rx!(r#"<text color="secondary" size="3xs">([^<>]+)</text>"#),
        part,
    );
    let titles: Vec<(&str, usize)> = rx!(r#"<text weight="medium">(Phase [123] - [^<>]+)</text>"#)
        .captures_iter(part)
        .filter_map(|found| Some((found.get(1)?.as_str(), found.get_match().start())))
        .collect();
    if days.len() != 3 || details.len() != 3 || titles.len() != 3 {
        return None;
    }
    let mut cards = String::new();
    for (day, detail) in days.iter().zip(&details) {
        cards.push_str(&format!(
            "<div class=\"aigile-roadmap-day\"><strong>{}</strong><span>{}</span></div>",
            escape(day),
            escape(detail)
        ));
    }
    let mut phases = String::new();
    for (index, (title, from)) in titles.iter().enumerate() {
        let to = titles.get(index + 1).map_or(part.len(), |(_, next)| *next);
        let descriptions = groups(rx!(r#"<text size="sm">([^<>]+)</text>"#), &part[*from..to]);
        let [first, second] = descriptions.as_slice() else {
            return None;
        };
        phases.push_str(&format!(
            "<div class=\"aigile-roadmap-phase\"><h4>{}</h4><p>{}</p><p>{}</p></div>",
            escape(title),
            escape(first),
            escape(second)
        ));
    }
    let markup = format!(
        "<section class=\"aigile-roadmap\" data-aigile-roadmap=\"1\"><header>\
         <h3>90-day roadmap</h3><span class=\"aigile-proposed\">Proposed</span></header>\
         <div class=\"aigile-roadmap-days\">{cards}</div>{phases}</section>"
    );
    Some(replace_with_same_lines(source, start, end, &markup))
}

fn readiness(source: &str) -> Option<String> {
    let start = source.find("{@body const dimensions = ")?;
    let end = start + source[start..].find("\n---")?;
    let part = &source[start..end];
    let required = [
        "Readiness self-assessment",
        "DIL.useState(Array(7).fill(0))",
        "{#each dimensions as d,i}",
        "{#if answered===7}",
        "Lowest-scoring priorities",
        "Analyze my readiness results",
    ];
    if char_count(part) > 10_000 || !required.iter().all(|marker| part.contains(marker)) {
        return None;
    }
    let dimensions: Vec<(&str, &str)> = rx!(r#"\{name:"([^"\\\n]+)",detail:"([^"\\\n]+)"\}"#)
        .captures_iter(part)
        .map(|found| found.extract())
        .map(|(_, [name, detail])| (name, detail))
        .filter(|(name, detail)| char_count(name) <= 160 && char_count(detail) <= 700)
        .collect();
    let repeated = dimensions.iter().enumerate().any(|(index, (name, _))| {
        dimensions[..index]
            .iter()
            .any(|(earlier, _)| earlier == name)
    });
    if dimensions.len() != 7 || repeated {
        return None;
    }
    let mut areas = String::new();
    for (index, (name, detail)) in dimensions.iter().enumerate() {
        let (name, detail) = (escape(name), escape(detail));
        areas.push_str(&format!(
            "<div class=\"aigile-readiness-area\" data-aigile-area=\"{index}\">\
             <div class=\"aigile-readiness-label\"><strong>{name}</strong>\
             <span data-aigile-area-score>Not rated</span></div><p>{detail}</p>\
             <div class=\"aigile-rating-row\" role=\"group\" \
             aria-label=\"{name} readiness rating\">"
        ));
        for score in 1..=5 {
            areas.push_str(&format!(
                "<button type=\"button\" class=\"aigile-rating\" data-aigile-rate=\"{score}\" \
                 data-aigile-index=\"{index}\" aria-pressed=\"false\">{score}</button>"
            ));
        }
        areas.push_str("</div></div>");
    }
    let markup = format!(
        "<section class=\"aigile-readiness\" data-aigile-readiness=\"1\" \
         data-aigile-complete=\"false\"><header><div><h3>Readiness self-assessment</h3>\
         <p>Rate each area from 1 (weak) to 5 (strong).</p></div>\
         <div class=\"aigile-readiness-total\"><strong data-aigile-total>0/7</strong>\
         <span data-aigile-total-label>Areas rated</span></div></header>{areas}\
         <p class=\"aigile-readiness-hint\">The results will identify the three lowest-scoring \
         areas and suggest how to prioritize the implementation effort. These are indicative \
         management scores, not empirically validated maturity thresholds.</p>\
         <div class=\"aigile-readiness-results\"><h4>Interpretation</h4>\
         <p data-aigile-interpretation></p><h4>Lowest-scoring priorities</h4>\
         <div data-aigile-priorities></div><button type=\"button\" class=\"aigile-prepare\" \
         data-aigile-prepare>Prepare analysis request</button>\
         <div class=\"aigile-request-output\" data-aigile-request role=\"textbox\" \
         aria-label=\"Readiness analysis request\" tabindex=\"0\"></div>\
         <p class=\"aigile-readiness-help\">Copy this request into your AI assistant for a \
         tailored 90-day implementation plan.</p></div></section>"
    );
    Some(replace_with_same_lines(source, start, end, &markup))
}

/// Renders the two known AIgile widgets from their exact exported shape,
/// without executing any of their code.
pub fn render_known_dil_widgets(source: &str) -> String {
    let source = roadmap(source).unwrap_or_else(|| source.to_owned());
    readiness(&source).unwrap_or(source)
}

// ---------------------------------------------------------------------------
// DIL layout in Markdown
// ---------------------------------------------------------------------------

/// Makes exported DIL layout markup readable in an ordinary Markdown preview.
///
/// Line counts stay stable for source navigation. Only bare triple backticks
/// within a layout are treated as export artifacts; ordinary fenced code
/// blocks, including SVG, remain verbatim.
pub fn normalize_dil_markdown(markdown: &str) -> String {
    let structure = rx!(r"<(?:box|col|row|grid|CodeBlock|AsyncImage|Cite)");
    if count_tags(structure, markdown) == 0 {
        return markdown.to_owned();
    }
    let blocks = rx!(r"(?s)<CodeBlock((?:[^\w>][^>]*)?)>(.*?)</CodeBlock>");
    let source = blocks.replace_all(markdown, |found: &Captures| {
        let language = attribute(&found[1], "language", |value| {
            (1..=32).contains(&value.len())
                && value
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        });
        format!(
            "<pre><code class=\"language-{}\">{}</code></pre>",
            language.unwrap_or("text"),
            escape(&found[2])
        )
    });
    let lines = split_lines(&source);
    let mut output = String::with_capacity(source.len());
    let mut fence: Option<&str> = None;
    let (mut depth, mut in_code_block, mut index) = (0usize, false, 0);
    while let Some(&raw) = lines.get(index) {
        index += 1;
        let ending = line_ending(raw);
        let content = &raw[..raw.len() - ending.len()];
        in_code_block |= content.contains("<pre><code class=\"language-");
        if in_code_block {
            output.push_str(raw);
            in_code_block = !content.contains("</code></pre>");
            continue;
        }
        let mark = rx!(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")
            .captures(content)
            .map(|found| found.extract())
            .map(|(_, [mark, info])| (mark, strip(info).is_empty()));
        if let Some(open) = fence {
            output.push_str(raw);
            if mark.is_some_and(|(mark, bare)| bare && mark.starts_with(open)) {
                fence = None;
            }
            continue;
        }
        if let Some((mark, bare)) = mark {
            if depth > 0 && mark == "```" && bare {
                output.push_str(ending);
            } else {
                fence = Some(mark);
                output.push_str(raw);
            }
            continue;
        }
        if depth > 0
            && let Some((labels, length)) = label_loop(content, &lines[index..])
        {
            output.push_str(&labels);
            output.push_str(ending);
            for line in &lines[index..index + length] {
                output.push_str(line_ending(line));
            }
            index += length;
            continue;
        }
        let components = rx!(r"<(?:box|col|row|grid)");
        let opened = count_tags(components, content);
        let closed = rx!(r"</(?:box|col|row|grid|grid-item)\s*>")
            .find_iter(content)
            .count();
        let inside_layout = depth > 0 || opened > 0;
        depth = (depth + opened).saturating_sub(closed);
        let normalized = plain_components(content);
        // Source indentation positions DIL components, not Markdown code.
        // Leaving four spaces turns ordinary prose and links into code blocks.
        if inside_layout {
            output.push_str(normalized.trim_start_matches([' ', '\t']));
            if count_tags(rx!(r"<(?:Entity|caption)"), content) > 0 {
                output.push_str("  ");
            }
        } else {
            output.push_str(&normalized);
        }
        output.push_str(ending);
    }
    output
}

/// A literal numbered label loop: its text, and the lines up to `{/each}`.
fn label_loop(content: &str, following: &[&str]) -> Option<(String, usize)> {
    let pattern = rx!(r"^\s*\{#each\s+(\[[^\n]*\])\s+as\s+(\w+)\s*,\s*i\s*\}\s*$");
    let found = pattern.captures(content)?;
    let end = following
        .iter()
        .take(199)
        .position(|line| strip(line) == "{/each}")?;
    let labels = literal_labels(&found[1])?;
    let numbered = labels.iter().zip(1..);
    let numbered =
        numbered.map(|(label, number): (_, usize)| format!("{number}. {}", escape(label)));
    Some((numbered.collect::<Vec<_>>().join(" · "), end + 1))
}

/// Replaces the inline components of one line with their Markdown equivalent.
fn plain_components(content: &str) -> String {
    let links = rx!(r"<Link((?:[^\w>][^>]*?)?)/>");
    let text = links.replace_all(content, |found: &Captures| markdown_link(&found[1]));
    let entities = rx!(r#"<Entity[^\w>](?:[^>]*[^\w>])?value="([^"]*)"[^>]*/>"#);
    let text = entities.replace_all(&text, |found: &Captures| {
        escape(&unescape(&found[1]).unwrap_or_else(|_| found[1].to_owned()))
    });
    let text = rx!(r"<(?:AsyncImage|icon)(?:[^\w>][^>]*?)?/>").replace_all(&text, "");
    let text = rx!(r"<divider(?:[^\w>][^>]*?)?/>").replace_all(&text, "---");
    let text = rx!(r"\\*<Cite(?:[^\w>][^>]*?)?/>").replace_all(&text, "");
    // Python also matches the dotted and dotless i when it ignores case.
    let tags = rx!(r"</?(?i:box|col|row|gr[iİı]d|text|capt[iİı]on)(?:[^\w>][^>]*)?>");
    tags.replace_all(&text, "").into_owned()
}

fn markdown_link(attributes: &str) -> String {
    let limited = |name: &str, limit: usize| {
        attribute(attributes, name, |value| char_count(value) <= limit).unwrap_or("")
    };
    let (title, value) = (limited("title", 500), limited("url", 2048));
    // Exports may wrap a URL in Markdown link syntax inside the component
    // attribute. Use the final URL without its surrounding brackets.
    match rx!(r#"https?://[^\s<>"()\]]+"#).find_iter(value).last() {
        Some(url) => format!("[{}]({})", title.replace(['[', ']'], ""), url.as_str()),
        None => title.to_owned(),
    }
}

// ---------------------------------------------------------------------------
// Data tables
// ---------------------------------------------------------------------------

/// The zero of every run of ten Unicode decimal digits.
const DIGIT_ZEROS: &[u32] = &[
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x16a60, 0x16b50, 0x1d7ce,
    0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e950, 0x1fbf0,
];

/// The HTML5 named character references as `name=code[,code]`. A leading `!` marks
/// the legacy names that are also recognized without their semicolon.
const ENTITIES: &str = "
!AElig=C6 !AMP=26 !Aacute=C1 Abreve=102 !Acirc=C2 Acy=410 Afr=1D504 !Agrave=C0 Alpha=391 Amacr=100
And=2A53 Aogon=104 Aopf=1D538 ApplyFunction=2061 !Aring=C5 Ascr=1D49C Assign=2254 !Atilde=C3
!Auml=C4 Backslash=2216 Barv=2AE7 Barwed=2306 Bcy=411 Because=2235 Bernoullis=212C Beta=392
Bfr=1D505 Bopf=1D539 Breve=2D8 Bscr=212C Bumpeq=224E CHcy=427 !COPY=A9 Cacute=106 Cap=22D2
CapitalDifferentialD=2145 Cayleys=212D Ccaron=10C !Ccedil=C7 Ccirc=108 Cconint=2230 Cdot=10A
Cedilla=B8 CenterDot=B7 Cfr=212D Chi=3A7 CircleDot=2299 CircleMinus=2296 CirclePlus=2295
CircleTimes=2297 ClockwiseContourIntegral=2232 CloseCurlyDoubleQuote=201D CloseCurlyQuote=2019
Colon=2237 Colone=2A74 Congruent=2261 Conint=222F ContourIntegral=222E Copf=2102 Coproduct=2210
CounterClockwiseContourIntegral=2233 Cross=2A2F Cscr=1D49E Cup=22D3 CupCap=224D DD=2145
DDotrahd=2911 DJcy=402 DScy=405 DZcy=40F Dagger=2021 Darr=21A1 Dashv=2AE4 Dcaron=10E Dcy=414
Del=2207 Delta=394 Dfr=1D507 DiacriticalAcute=B4 DiacriticalDot=2D9 DiacriticalDoubleAcute=2DD
DiacriticalGrave=60 DiacriticalTilde=2DC Diamond=22C4 DifferentialD=2146 Dopf=1D53B Dot=A8
DotDot=20DC DotEqual=2250 DoubleContourIntegral=222F DoubleDot=A8 DoubleDownArrow=21D3
DoubleLeftArrow=21D0 DoubleLeftRightArrow=21D4 DoubleLeftTee=2AE4 DoubleLongLeftArrow=27F8
DoubleLongLeftRightArrow=27FA DoubleLongRightArrow=27F9 DoubleRightArrow=21D2 DoubleRightTee=22A8
DoubleUpArrow=21D1 DoubleUpDownArrow=21D5 DoubleVerticalBar=2225 DownArrow=2193 DownArrowBar=2913
DownArrowUpArrow=21F5 DownBreve=311 DownLeftRightVector=2950 DownLeftTeeVector=295E
DownLeftVector=21BD DownLeftVectorBar=2956 DownRightTeeVector=295F DownRightVector=21C1
DownRightVectorBar=2957 DownTee=22A4 DownTeeArrow=21A7 Downarrow=21D3 Dscr=1D49F Dstrok=110
ENG=14A !ETH=D0 !Eacute=C9 Ecaron=11A !Ecirc=CA Ecy=42D Edot=116 Efr=1D508 !Egrave=C8 Element=2208
Emacr=112 EmptySmallSquare=25FB EmptyVerySmallSquare=25AB Eogon=118 Eopf=1D53C Epsilon=395
Equal=2A75 EqualTilde=2242 Equilibrium=21CC Escr=2130 Esim=2A73 Eta=397 !Euml=CB Exists=2203
ExponentialE=2147 Fcy=424 Ffr=1D509 FilledSmallSquare=25FC FilledVerySmallSquare=25AA Fopf=1D53D
ForAll=2200 Fouriertrf=2131 Fscr=2131 GJcy=403 !GT=3E Gamma=393 Gammad=3DC Gbreve=11E Gcedil=122
Gcirc=11C Gcy=413 Gdot=120 Gfr=1D50A Gg=22D9 Gopf=1D53E GreaterEqual=2265 GreaterEqualLess=22DB
GreaterFullEqual=2267 GreaterGreater=2AA2 GreaterLess=2277 GreaterSlantEqual=2A7E
GreaterTilde=2273 Gscr=1D4A2 Gt=226B HARDcy=42A Hacek=2C7 Hat=5E Hcirc=124 Hfr=210C
HilbertSpace=210B Hopf=210D HorizontalLine=2500 Hscr=210B Hstrok=126 HumpDownHump=224E
HumpEqual=224F IEcy=415 IJlig=132 IOcy=401 !Iacute=CD !Icirc=CE Icy=418 Idot=130 Ifr=2111
!Igrave=CC Im=2111 Imacr=12A ImaginaryI=2148 Implies=21D2 Int=222C Integral=222B Intersection=22C2
InvisibleComma=2063 InvisibleTimes=2062 Iogon=12E Iopf=1D540 Iota=399 Iscr=2110 Itilde=128
Iukcy=406 !Iuml=CF Jcirc=134 Jcy=419 Jfr=1D50D Jopf=1D541 Jscr=1D4A5 Jsercy=408 Jukcy=404 KHcy=425
KJcy=40C Kappa=39A Kcedil=136 Kcy=41A Kfr=1D50E Kopf=1D542 Kscr=1D4A6 LJcy=409 !LT=3C Lacute=139
Lambda=39B Lang=27EA Laplacetrf=2112 Larr=219E Lcaron=13D Lcedil=13B Lcy=41B LeftAngleBracket=27E8
LeftArrow=2190 LeftArrowBar=21E4 LeftArrowRightArrow=21C6 LeftCeiling=2308 LeftDoubleBracket=27E6
LeftDownTeeVector=2961 LeftDownVector=21C3 LeftDownVectorBar=2959 LeftFloor=230A
LeftRightArrow=2194 LeftRightVector=294E LeftTee=22A3 LeftTeeArrow=21A4 LeftTeeVector=295A
LeftTriangle=22B2 LeftTriangleBar=29CF LeftTriangleEqual=22B4 LeftUpDownVector=2951
LeftUpTeeVector=2960 LeftUpVector=21BF LeftUpVectorBar=2958 LeftVector=21BC LeftVectorBar=2952
Leftarrow=21D0 Leftrightarrow=21D4 LessEqualGreater=22DA LessFullEqual=2266 LessGreater=2276
LessLess=2AA1 LessSlantEqual=2A7D LessTilde=2272 Lfr=1D50F Ll=22D8 Lleftarrow=21DA Lmidot=13F
LongLeftArrow=27F5 LongLeftRightArrow=27F7 LongRightArrow=27F6 Longleftarrow=27F8
Longleftrightarrow=27FA Longrightarrow=27F9 Lopf=1D543 LowerLeftArrow=2199 LowerRightArrow=2198
Lscr=2112 Lsh=21B0 Lstrok=141 Lt=226A Map=2905 Mcy=41C MediumSpace=205F Mellintrf=2133 Mfr=1D510
MinusPlus=2213 Mopf=1D544 Mscr=2133 Mu=39C NJcy=40A Nacute=143 Ncaron=147 Ncedil=145 Ncy=41D
NegativeMediumSpace=200B NegativeThickSpace=200B NegativeThinSpace=200B NegativeVeryThinSpace=200B
NestedGreaterGreater=226B NestedLessLess=226A NewLine=A Nfr=1D511 NoBreak=2060 NonBreakingSpace=A0
Nopf=2115 Not=2AEC NotCongruent=2262 NotCupCap=226D NotDoubleVerticalBar=2226 NotElement=2209
NotEqual=2260 NotEqualTilde=2242,338 NotExists=2204 NotGreater=226F NotGreaterEqual=2271
NotGreaterFullEqual=2267,338 NotGreaterGreater=226B,338 NotGreaterLess=2279
NotGreaterSlantEqual=2A7E,338 NotGreaterTilde=2275 NotHumpDownHump=224E,338 NotHumpEqual=224F,338
NotLeftTriangle=22EA NotLeftTriangleBar=29CF,338 NotLeftTriangleEqual=22EC NotLess=226E
NotLessEqual=2270 NotLessGreater=2278 NotLessLess=226A,338 NotLessSlantEqual=2A7D,338
NotLessTilde=2274 NotNestedGreaterGreater=2AA2,338 NotNestedLessLess=2AA1,338 NotPrecedes=2280
NotPrecedesEqual=2AAF,338 NotPrecedesSlantEqual=22E0 NotReverseElement=220C NotRightTriangle=22EB
NotRightTriangleBar=29D0,338 NotRightTriangleEqual=22ED NotSquareSubset=228F,338
NotSquareSubsetEqual=22E2 NotSquareSuperset=2290,338 NotSquareSupersetEqual=22E3
NotSubset=2282,20D2 NotSubsetEqual=2288 NotSucceeds=2281 NotSucceedsEqual=2AB0,338
NotSucceedsSlantEqual=22E1 NotSucceedsTilde=227F,338 NotSuperset=2283,20D2 NotSupersetEqual=2289
NotTilde=2241 NotTildeEqual=2244 NotTildeFullEqual=2247 NotTildeTilde=2249 NotVerticalBar=2224
Nscr=1D4A9 !Ntilde=D1 Nu=39D OElig=152 !Oacute=D3 !Ocirc=D4 Ocy=41E Odblac=150 Ofr=1D512
!Ograve=D2 Omacr=14C Omega=3A9 Omicron=39F Oopf=1D546 OpenCurlyDoubleQuote=201C
OpenCurlyQuote=2018 Or=2A54 Oscr=1D4AA !Oslash=D8 !Otilde=D5 Otimes=2A37 !Ouml=D6 OverBar=203E
OverBrace=23DE OverBracket=23B4 OverParenthesis=23DC PartialD=2202 Pcy=41F Pfr=1D513 Phi=3A6
Pi=3A0 PlusMinus=B1 Poincareplane=210C Popf=2119 Pr=2ABB Precedes=227A PrecedesEqual=2AAF
PrecedesSlantEqual=227C PrecedesTilde=227E Prime=2033 Product=220F Proportion=2237
Proportional=221D Pscr=1D4AB Psi=3A8 !QUOT=22 Qfr=1D514 Qopf=211A Qscr=1D4AC RBarr=2910 !REG=AE
Racute=154 Rang=27EB Rarr=21A0 Rarrtl=2916 Rcaron=158 Rcedil=156 Rcy=420 Re=211C
ReverseElement=220B ReverseEquilibrium=21CB ReverseUpEquilibrium=296F Rfr=211C Rho=3A1
RightAngleBracket=27E9 RightArrow=2192 RightArrowBar=21E5 RightArrowLeftArrow=21C4
RightCeiling=2309 RightDoubleBracket=27E7 RightDownTeeVector=295D RightDownVector=21C2
RightDownVectorBar=2955 RightFloor=230B RightTee=22A2 RightTeeArrow=21A6 RightTeeVector=295B
RightTriangle=22B3 RightTriangleBar=29D0 RightTriangleEqual=22B5 RightUpDownVector=294F
RightUpTeeVector=295C RightUpVector=21BE RightUpVectorBar=2954 RightVector=21C0
RightVectorBar=2953 Rightarrow=21D2 Ropf=211D RoundImplies=2970 Rrightarrow=21DB Rscr=211B
Rsh=21B1 RuleDelayed=29F4 SHCHcy=429 SHcy=428 SOFTcy=42C Sacute=15A Sc=2ABC Scaron=160 Scedil=15E
Scirc=15C Scy=421 Sfr=1D516 ShortDownArrow=2193 ShortLeftArrow=2190 ShortRightArrow=2192
ShortUpArrow=2191 Sigma=3A3 SmallCircle=2218 Sopf=1D54A Sqrt=221A Square=25A1
SquareIntersection=2293 SquareSubset=228F SquareSubsetEqual=2291 SquareSuperset=2290
SquareSupersetEqual=2292 SquareUnion=2294 Sscr=1D4AE Star=22C6 Sub=22D0 Subset=22D0
SubsetEqual=2286 Succeeds=227B SucceedsEqual=2AB0 SucceedsSlantEqual=227D SucceedsTilde=227F
SuchThat=220B Sum=2211 Sup=22D1 Superset=2283 SupersetEqual=2287 Supset=22D1 !THORN=DE TRADE=2122
TSHcy=40B TScy=426 Tab=9 Tau=3A4 Tcaron=164 Tcedil=162 Tcy=422 Tfr=1D517 Therefore=2234 Theta=398
ThickSpace=205F,200A ThinSpace=2009 Tilde=223C TildeEqual=2243 TildeFullEqual=2245 TildeTilde=2248
Topf=1D54B TripleDot=20DB Tscr=1D4AF Tstrok=166 !Uacute=DA Uarr=219F Uarrocir=2949 Ubrcy=40E
Ubreve=16C !Ucirc=DB Ucy=423 Udblac=170 Ufr=1D518 !Ugrave=D9 Umacr=16A UnderBar=5F UnderBrace=23DF
UnderBracket=23B5 UnderParenthesis=23DD Union=22C3 UnionPlus=228E Uogon=172 Uopf=1D54C
UpArrow=2191 UpArrowBar=2912 UpArrowDownArrow=21C5 UpDownArrow=2195 UpEquilibrium=296E UpTee=22A5
UpTeeArrow=21A5 Uparrow=21D1 Updownarrow=21D5 UpperLeftArrow=2196 UpperRightArrow=2197 Upsi=3D2
Upsilon=3A5 Uring=16E Uscr=1D4B0 Utilde=168 !Uuml=DC VDash=22AB Vbar=2AEB Vcy=412 Vdash=22A9
Vdashl=2AE6 Vee=22C1 Verbar=2016 Vert=2016 VerticalBar=2223 VerticalLine=7C VerticalSeparator=2758
VerticalTilde=2240 VeryThinSpace=200A Vfr=1D519 Vopf=1D54D Vscr=1D4B1 Vvdash=22AA Wcirc=174
Wedge=22C0 Wfr=1D51A Wopf=1D54E Wscr=1D4B2 Xfr=1D51B Xi=39E Xopf=1D54F Xscr=1D4B3 YAcy=42F
YIcy=407 YUcy=42E !Yacute=DD Ycirc=176 Ycy=42B Yfr=1D51C Yopf=1D550 Yscr=1D4B4 Yuml=178 ZHcy=416
Zacute=179 Zcaron=17D Zcy=417 Zdot=17B ZeroWidthSpace=200B Zeta=396 Zfr=2128 Zopf=2124 Zscr=1D4B5
!aacute=E1 abreve=103 ac=223E acE=223E,333 acd=223F !acirc=E2 !acute=B4 acy=430 !aelig=E6 af=2061
afr=1D51E !agrave=E0 alefsym=2135 aleph=2135 alpha=3B1 amacr=101 amalg=2A3F !amp=26 and=2227
andand=2A55 andd=2A5C andslope=2A58 andv=2A5A ang=2220 ange=29A4 angle=2220 angmsd=2221
angmsdaa=29A8 angmsdab=29A9 angmsdac=29AA angmsdad=29AB angmsdae=29AC angmsdaf=29AD angmsdag=29AE
angmsdah=29AF angrt=221F angrtvb=22BE angrtvbd=299D angsph=2222 angst=C5 angzarr=237C aogon=105
aopf=1D552 ap=2248 apE=2A70 apacir=2A6F ape=224A apid=224B apos=27 approx=2248 approxeq=224A
!aring=E5 ascr=1D4B6 ast=2A asymp=2248 asympeq=224D !atilde=E3 !auml=E4 awconint=2233 awint=2A11
bNot=2AED backcong=224C backepsilon=3F6 backprime=2035 backsim=223D backsimeq=22CD barvee=22BD
barwed=2305 barwedge=2305 bbrk=23B5 bbrktbrk=23B6 bcong=224C bcy=431 bdquo=201E becaus=2235
because=2235 bemptyv=29B0 bepsi=3F6 bernou=212C beta=3B2 beth=2136 between=226C bfr=1D51F
bigcap=22C2 bigcirc=25EF bigcup=22C3 bigodot=2A00 bigoplus=2A01 bigotimes=2A02 bigsqcup=2A06
bigstar=2605 bigtriangledown=25BD bigtriangleup=25B3 biguplus=2A04 bigvee=22C1 bigwedge=22C0
bkarow=290D blacklozenge=29EB blacksquare=25AA blacktriangle=25B4 blacktriangledown=25BE
blacktriangleleft=25C2 blacktriangleright=25B8 blank=2423 blk12=2592 blk14=2591 blk34=2593
block=2588 bne=3D,20E5 bnequiv=2261,20E5 bnot=2310 bopf=1D553 bot=22A5 bottom=22A5 bowtie=22C8
boxDL=2557 boxDR=2554 boxDl=2556 boxDr=2553 boxH=2550 boxHD=2566 boxHU=2569 boxHd=2564 boxHu=2567
boxUL=255D boxUR=255A boxUl=255C boxUr=2559 boxV=2551 boxVH=256C boxVL=2563 boxVR=2560 boxVh=256B
boxVl=2562 boxVr=255F boxbox=29C9 boxdL=2555 boxdR=2552 boxdl=2510 boxdr=250C boxh=2500 boxhD=2565
boxhU=2568 boxhd=252C boxhu=2534 boxminus=229F boxplus=229E boxtimes=22A0 boxuL=255B boxuR=2558
boxul=2518 boxur=2514 boxv=2502 boxvH=256A boxvL=2561 boxvR=255E boxvh=253C boxvl=2524 boxvr=251C
bprime=2035 breve=2D8 !brvbar=A6 bscr=1D4B7 bsemi=204F bsim=223D bsime=22CD bsol=5C bsolb=29C5
bsolhsub=27C8 bull=2022 bullet=2022 bump=224E bumpE=2AAE bumpe=224F bumpeq=224F cacute=107
cap=2229 capand=2A44 capbrcup=2A49 capcap=2A4B capcup=2A47 capdot=2A40 caps=2229,FE00 caret=2041
caron=2C7 ccaps=2A4D ccaron=10D !ccedil=E7 ccirc=109 ccups=2A4C ccupssm=2A50 cdot=10B !cedil=B8
cemptyv=29B2 !cent=A2 centerdot=B7 cfr=1D520 chcy=447 check=2713 checkmark=2713 chi=3C7 cir=25CB
cirE=29C3 circ=2C6 circeq=2257 circlearrowleft=21BA circlearrowright=21BB circledR=AE
circledS=24C8 circledast=229B circledcirc=229A circleddash=229D cire=2257 cirfnint=2A10
cirmid=2AEF cirscir=29C2 clubs=2663 clubsuit=2663 colon=3A colone=2254 coloneq=2254 comma=2C
commat=40 comp=2201 compfn=2218 complement=2201 complexes=2102 cong=2245 congdot=2A6D conint=222E
copf=1D554 coprod=2210 !copy=A9 copysr=2117 crarr=21B5 cross=2717 cscr=1D4B8 csub=2ACF csube=2AD1
csup=2AD0 csupe=2AD2 ctdot=22EF cudarrl=2938 cudarrr=2935 cuepr=22DE cuesc=22DF cularr=21B6
cularrp=293D cup=222A cupbrcap=2A48 cupcap=2A46 cupcup=2A4A cupdot=228D cupor=2A45 cups=222A,FE00
curarr=21B7 curarrm=293C curlyeqprec=22DE curlyeqsucc=22DF curlyvee=22CE curlywedge=22CF
!curren=A4 curvearrowleft=21B6 curvearrowright=21B7 cuvee=22CE cuwed=22CF cwconint=2232 cwint=2231
cylcty=232D dArr=21D3 dHar=2965 dagger=2020 daleth=2138 darr=2193 dash=2010 dashv=22A3
dbkarow=290F dblac=2DD dcaron=10F dcy=434 dd=2146 ddagger=2021 ddarr=21CA ddotseq=2A77 !deg=B0
delta=3B4 demptyv=29B1 dfisht=297F dfr=1D521 dharl=21C3 dharr=21C2 diam=22C4 diamond=22C4
diamondsuit=2666 diams=2666 die=A8 digamma=3DD disin=22F2 div=F7 !divide=F7 divideontimes=22C7
divonx=22C7 djcy=452 dlcorn=231E dlcrop=230D dollar=24 dopf=1D555 dot=2D9 doteq=2250 doteqdot=2251
dotminus=2238 dotplus=2214 dotsquare=22A1 doublebarwedge=2306 downarrow=2193 downdownarrows=21CA
downharpoonleft=21C3 downharpoonright=21C2 drbkarow=2910 drcorn=231F drcrop=230C dscr=1D4B9
dscy=455 dsol=29F6 dstrok=111 dtdot=22F1 dtri=25BF dtrif=25BE duarr=21F5 duhar=296F dwangle=29A6
dzcy=45F dzigrarr=27FF eDDot=2A77 eDot=2251 !eacute=E9 easter=2A6E ecaron=11B ecir=2256 !ecirc=EA
ecolon=2255 ecy=44D edot=117 ee=2147 efDot=2252 efr=1D522 eg=2A9A !egrave=E8 egs=2A96 egsdot=2A98
el=2A99 elinters=23E7 ell=2113 els=2A95 elsdot=2A97 emacr=113 empty=2205 emptyset=2205 emptyv=2205
emsp13=2004 emsp14=2005 emsp=2003 eng=14B ensp=2002 eogon=119 eopf=1D556 epar=22D5 eparsl=29E3
eplus=2A71 epsi=3B5 epsilon=3B5 epsiv=3F5 eqcirc=2256 eqcolon=2255 eqsim=2242 eqslantgtr=2A96
eqslantless=2A95 equals=3D equest=225F equiv=2261 equivDD=2A78 eqvparsl=29E5 erDot=2253 erarr=2971
escr=212F esdot=2250 esim=2242 eta=3B7 !eth=F0 !euml=EB euro=20AC excl=21 exist=2203
expectation=2130 exponentiale=2147 fallingdotseq=2252 fcy=444 female=2640 ffilig=FB03 fflig=FB00
ffllig=FB04 ffr=1D523 filig=FB01 fjlig=66,6A flat=266D fllig=FB02 fltns=25B1 fnof=192 fopf=1D557
forall=2200 fork=22D4 forkv=2AD9 fpartint=2A0D !frac12=BD frac13=2153 !frac14=BC frac15=2155
frac16=2159 frac18=215B frac23=2154 frac25=2156 !frac34=BE frac35=2157 frac38=215C frac45=2158
frac56=215A frac58=215D frac78=215E frasl=2044 frown=2322 fscr=1D4BB gE=2267 gEl=2A8C gacute=1F5
gamma=3B3 gammad=3DD gap=2A86 gbreve=11F gcirc=11D gcy=433 gdot=121 ge=2265 gel=22DB geq=2265
geqq=2267 geqslant=2A7E ges=2A7E gescc=2AA9 gesdot=2A80 gesdoto=2A82 gesdotol=2A84 gesl=22DB,FE00
gesles=2A94 gfr=1D524 gg=226B ggg=22D9 gimel=2137 gjcy=453 gl=2277 glE=2A92 gla=2AA5 glj=2AA4
gnE=2269 gnap=2A8A gnapprox=2A8A gne=2A88 gneq=2A88 gneqq=2269 gnsim=22E7 gopf=1D558 grave=60
gscr=210A gsim=2273 gsime=2A8E gsiml=2A90 !gt=3E gtcc=2AA7 gtcir=2A7A gtdot=22D7 gtlPar=2995
gtquest=2A7C gtrapprox=2A86 gtrarr=2978 gtrdot=22D7 gtreqless=22DB gtreqqless=2A8C gtrless=2277
gtrsim=2273 gvertneqq=2269,FE00 gvnE=2269,FE00 hArr=21D4 hairsp=200A half=BD hamilt=210B
hardcy=44A harr=2194 harrcir=2948 harrw=21AD hbar=210F hcirc=125 hearts=2665 heartsuit=2665
hellip=2026 hercon=22B9 hfr=1D525 hksearow=2925 hkswarow=2926 hoarr=21FF homtht=223B
hookleftarrow=21A9 hookrightarrow=21AA hopf=1D559 horbar=2015 hscr=1D4BD hslash=210F hstrok=127
hybull=2043 hyphen=2010 !iacute=ED ic=2063 !icirc=EE icy=438 iecy=435 !iexcl=A1 iff=21D4 ifr=1D526
!igrave=EC ii=2148 iiiint=2A0C iiint=222D iinfin=29DC iiota=2129 ijlig=133 imacr=12B image=2111
imagline=2110 imagpart=2111 imath=131 imof=22B7 imped=1B5 in=2208 incare=2105 infin=221E
infintie=29DD inodot=131 int=222B intcal=22BA integers=2124 intercal=22BA intlarhk=2A17
intprod=2A3C iocy=451 iogon=12F iopf=1D55A iota=3B9 iprod=2A3C !iquest=BF iscr=1D4BE isin=2208
isinE=22F9 isindot=22F5 isins=22F4 isinsv=22F3 isinv=2208 it=2062 itilde=129 iukcy=456 !iuml=EF
jcirc=135 jcy=439 jfr=1D527 jmath=237 jopf=1D55B jscr=1D4BF jsercy=458 jukcy=454 kappa=3BA
kappav=3F0 kcedil=137 kcy=43A kfr=1D528 kgreen=138 khcy=445 kjcy=45C kopf=1D55C kscr=1D4C0
lAarr=21DA lArr=21D0 lAtail=291B lBarr=290E lE=2266 lEg=2A8B lHar=2962 lacute=13A laemptyv=29B4
lagran=2112 lambda=3BB lang=27E8 langd=2991 langle=27E8 lap=2A85 !laquo=AB larr=2190 larrb=21E4
larrbfs=291F larrfs=291D larrhk=21A9 larrlp=21AB larrpl=2939 larrsim=2973 larrtl=21A2 lat=2AAB
latail=2919 late=2AAD lates=2AAD,FE00 lbarr=290C lbbrk=2772 lbrace=7B lbrack=5B lbrke=298B
lbrksld=298F lbrkslu=298D lcaron=13E lcedil=13C lceil=2308 lcub=7B lcy=43B ldca=2936 ldquo=201C
ldquor=201E ldrdhar=2967 ldrushar=294B ldsh=21B2 le=2264 leftarrow=2190 leftarrowtail=21A2
leftharpoondown=21BD leftharpoonup=21BC leftleftarrows=21C7 leftrightarrow=2194
leftrightarrows=21C6 leftrightharpoons=21CB leftrightsquigarrow=21AD leftthreetimes=22CB leg=22DA
leq=2264 leqq=2266 leqslant=2A7D les=2A7D lescc=2AA8 lesdot=2A7F lesdoto=2A81 lesdotor=2A83
lesg=22DA,FE00 lesges=2A93 lessapprox=2A85 lessdot=22D6 lesseqgtr=22DA lesseqqgtr=2A8B
lessgtr=2276 lesssim=2272 lfisht=297C lfloor=230A lfr=1D529 lg=2276 lgE=2A91 lhard=21BD lharu=21BC
lharul=296A lhblk=2584 ljcy=459 ll=226A llarr=21C7 llcorner=231E llhard=296B lltri=25FA lmidot=140
lmoust=23B0 lmoustache=23B0 lnE=2268 lnap=2A89 lnapprox=2A89 lne=2A87 lneq=2A87 lneqq=2268
lnsim=22E6 loang=27EC loarr=21FD lobrk=27E6 longleftarrow=27F5 longleftrightarrow=27F7
longmapsto=27FC longrightarrow=27F6 looparrowleft=21AB looparrowright=21AC lopar=2985 lopf=1D55D
loplus=2A2D lotimes=2A34 lowast=2217 lowbar=5F loz=25CA lozenge=25CA lozf=29EB lpar=28 lparlt=2993
lrarr=21C6 lrcorner=231F lrhar=21CB lrhard=296D lrm=200E lrtri=22BF lsaquo=2039 lscr=1D4C1
lsh=21B0 lsim=2272 lsime=2A8D lsimg=2A8F lsqb=5B lsquo=2018 lsquor=201A lstrok=142 !lt=3C
ltcc=2AA6 ltcir=2A79 ltdot=22D6 lthree=22CB ltimes=22C9 ltlarr=2976 ltquest=2A7B ltrPar=2996
ltri=25C3 ltrie=22B4 ltrif=25C2 lurdshar=294A luruhar=2966 lvertneqq=2268,FE00 lvnE=2268,FE00
mDDot=223A !macr=AF male=2642 malt=2720 maltese=2720 map=21A6 mapsto=21A6 mapstodown=21A7
mapstoleft=21A4 mapstoup=21A5 marker=25AE mcomma=2A29 mcy=43C mdash=2014 measuredangle=2221
mfr=1D52A mho=2127 !micro=B5 mid=2223 midast=2A midcir=2AF0 !middot=B7 minus=2212 minusb=229F
minusd=2238 minusdu=2A2A mlcp=2ADB mldr=2026 mnplus=2213 models=22A7 mopf=1D55E mp=2213 mscr=1D4C2
mstpos=223E mu=3BC multimap=22B8 mumap=22B8 nGg=22D9,338 nGt=226B,20D2 nGtv=226B,338
nLeftarrow=21CD nLeftrightarrow=21CE nLl=22D8,338 nLt=226A,20D2 nLtv=226A,338 nRightarrow=21CF
nVDash=22AF nVdash=22AE nabla=2207 nacute=144 nang=2220,20D2 nap=2249 napE=2A70,338 napid=224B,338
napos=149 napprox=2249 natur=266E natural=266E naturals=2115 !nbsp=A0 nbump=224E,338
nbumpe=224F,338 ncap=2A43 ncaron=148 ncedil=146 ncong=2247 ncongdot=2A6D,338 ncup=2A42 ncy=43D
ndash=2013 ne=2260 neArr=21D7 nearhk=2924 nearr=2197 nearrow=2197 nedot=2250,338 nequiv=2262
nesear=2928 nesim=2242,338 nexist=2204 nexists=2204 nfr=1D52B ngE=2267,338 nge=2271 ngeq=2271
ngeqq=2267,338 ngeqslant=2A7E,338 nges=2A7E,338 ngsim=2275 ngt=226F ngtr=226F nhArr=21CE
nharr=21AE nhpar=2AF2 ni=220B nis=22FC nisd=22FA niv=220B njcy=45A nlArr=21CD nlE=2266,338
nlarr=219A nldr=2025 nle=2270 nleftarrow=219A nleftrightarrow=21AE nleq=2270 nleqq=2266,338
nleqslant=2A7D,338 nles=2A7D,338 nless=226E nlsim=2274 nlt=226E nltri=22EA nltrie=22EC nmid=2224
nopf=1D55F !not=AC notin=2209 notinE=22F9,338 notindot=22F5,338 notinva=2209 notinvb=22F7
notinvc=22F6 notni=220C notniva=220C notnivb=22FE notnivc=22FD npar=2226 nparallel=2226
nparsl=2AFD,20E5 npart=2202,338 npolint=2A14 npr=2280 nprcue=22E0 npre=2AAF,338 nprec=2280
npreceq=2AAF,338 nrArr=21CF nrarr=219B nrarrc=2933,338 nrarrw=219D,338 nrightarrow=219B nrtri=22EB
nrtrie=22ED nsc=2281 nsccue=22E1 nsce=2AB0,338 nscr=1D4C3 nshortmid=2224 nshortparallel=2226
nsim=2241 nsime=2244 nsimeq=2244 nsmid=2224 nspar=2226 nsqsube=22E2 nsqsupe=22E3 nsub=2284
nsubE=2AC5,338 nsube=2288 nsubset=2282,20D2 nsubseteq=2288 nsubseteqq=2AC5,338 nsucc=2281
nsucceq=2AB0,338 nsup=2285 nsupE=2AC6,338 nsupe=2289 nsupset=2283,20D2 nsupseteq=2289
nsupseteqq=2AC6,338 ntgl=2279 !ntilde=F1 ntlg=2278 ntriangleleft=22EA ntrianglelefteq=22EC
ntriangleright=22EB ntrianglerighteq=22ED nu=3BD num=23 numero=2116 numsp=2007 nvDash=22AD
nvHarr=2904 nvap=224D,20D2 nvdash=22AC nvge=2265,20D2 nvgt=3E,20D2 nvinfin=29DE nvlArr=2902
nvle=2264,20D2 nvlt=3C,20D2 nvltrie=22B4,20D2 nvrArr=2903 nvrtrie=22B5,20D2 nvsim=223C,20D2
nwArr=21D6 nwarhk=2923 nwarr=2196 nwarrow=2196 nwnear=2927 oS=24C8 !oacute=F3 oast=229B ocir=229A
!ocirc=F4 ocy=43E odash=229D odblac=151 odiv=2A38 odot=2299 odsold=29BC oelig=153 ofcir=29BF
ofr=1D52C ogon=2DB !ograve=F2 ogt=29C1 ohbar=29B5 ohm=3A9 oint=222E olarr=21BA olcir=29BE
olcross=29BB oline=203E olt=29C0 omacr=14D omega=3C9 omicron=3BF omid=29B6 ominus=2296 oopf=1D560
opar=29B7 operp=29B9 oplus=2295 or=2228 orarr=21BB ord=2A5D order=2134 orderof=2134 !ordf=AA
!ordm=BA origof=22B6 oror=2A56 orslope=2A57 orv=2A5B oscr=2134 !oslash=F8 osol=2298 !otilde=F5
otimes=2297 otimesas=2A36 !ouml=F6 ovbar=233D par=2225 !para=B6 parallel=2225 parsim=2AF3
parsl=2AFD part=2202 pcy=43F percnt=25 period=2E permil=2030 perp=22A5 pertenk=2031 pfr=1D52D
phi=3C6 phiv=3D5 phmmat=2133 phone=260E pi=3C0 pitchfork=22D4 piv=3D6 planck=210F planckh=210E
plankv=210F plus=2B plusacir=2A23 plusb=229E pluscir=2A22 plusdo=2214 plusdu=2A25 pluse=2A72
!plusmn=B1 plussim=2A26 plustwo=2A27 pm=B1 pointint=2A15 popf=1D561 !pound=A3 pr=227A prE=2AB3
prap=2AB7 prcue=227C pre=2AAF prec=227A precapprox=2AB7 preccurlyeq=227C preceq=2AAF
precnapprox=2AB9 precneqq=2AB5 precnsim=22E8 precsim=227E prime=2032 primes=2119 prnE=2AB5
prnap=2AB9 prnsim=22E8 prod=220F profalar=232E profline=2312 profsurf=2313 prop=221D propto=221D
prsim=227E prurel=22B0 pscr=1D4C5 psi=3C8 puncsp=2008 qfr=1D52E qint=2A0C qopf=1D562 qprime=2057
qscr=1D4C6 quaternions=210D quatint=2A16 quest=3F questeq=225F !quot=22 rAarr=21DB rArr=21D2
rAtail=291C rBarr=290F rHar=2964 race=223D,331 racute=155 radic=221A raemptyv=29B3 rang=27E9
rangd=2992 range=29A5 rangle=27E9 !raquo=BB rarr=2192 rarrap=2975 rarrb=21E5 rarrbfs=2920
rarrc=2933 rarrfs=291E rarrhk=21AA rarrlp=21AC rarrpl=2945 rarrsim=2974 rarrtl=21A3 rarrw=219D
ratail=291A ratio=2236 rationals=211A rbarr=290D rbbrk=2773 rbrace=7D rbrack=5D rbrke=298C
rbrksld=298E rbrkslu=2990 rcaron=159 rcedil=157 rceil=2309 rcub=7D rcy=440 rdca=2937 rdldhar=2969
rdquo=201D rdquor=201D rdsh=21B3 real=211C realine=211B realpart=211C reals=211D rect=25AD !reg=AE
rfisht=297D rfloor=230B rfr=1D52F rhard=21C1 rharu=21C0 rharul=296C rho=3C1 rhov=3F1
rightarrow=2192 rightarrowtail=21A3 rightharpoondown=21C1 rightharpoonup=21C0 rightleftarrows=21C4
rightleftharpoons=21CC rightrightarrows=21C9 rightsquigarrow=219D rightthreetimes=22CC ring=2DA
risingdotseq=2253 rlarr=21C4 rlhar=21CC rlm=200F rmoust=23B1 rmoustache=23B1 rnmid=2AEE roang=27ED
roarr=21FE robrk=27E7 ropar=2986 ropf=1D563 roplus=2A2E rotimes=2A35 rpar=29 rpargt=2994
rppolint=2A12 rrarr=21C9 rsaquo=203A rscr=1D4C7 rsh=21B1 rsqb=5D rsquo=2019 rsquor=2019
rthree=22CC rtimes=22CA rtri=25B9 rtrie=22B5 rtrif=25B8 rtriltri=29CE ruluhar=2968 rx=211E
sacute=15B sbquo=201A sc=227B scE=2AB4 scap=2AB8 scaron=161 sccue=227D sce=2AB0 scedil=15F
scirc=15D scnE=2AB6 scnap=2ABA scnsim=22E9 scpolint=2A13 scsim=227F scy=441 sdot=22C5 sdotb=22A1
sdote=2A66 seArr=21D8 searhk=2925 searr=2198 searrow=2198 !sect=A7 semi=3B seswar=2929
setminus=2216 setmn=2216 sext=2736 sfr=1D530 sfrown=2322 sharp=266F shchcy=449 shcy=448
shortmid=2223 shortparallel=2225 !shy=AD sigma=3C3 sigmaf=3C2 sigmav=3C2 sim=223C simdot=2A6A
sime=2243 simeq=2243 simg=2A9E simgE=2AA0 siml=2A9D simlE=2A9F simne=2246 simplus=2A24
simrarr=2972 slarr=2190 smallsetminus=2216 smashp=2A33 smeparsl=29E4 smid=2223 smile=2323 smt=2AAA
smte=2AAC smtes=2AAC,FE00 softcy=44C sol=2F solb=29C4 solbar=233F sopf=1D564 spades=2660
spadesuit=2660 spar=2225 sqcap=2293 sqcaps=2293,FE00 sqcup=2294 sqcups=2294,FE00 sqsub=228F
sqsube=2291 sqsubset=228F sqsubseteq=2291 sqsup=2290 sqsupe=2292 sqsupset=2290 sqsupseteq=2292
squ=25A1 square=25A1 squarf=25AA squf=25AA srarr=2192 sscr=1D4C8 ssetmn=2216 ssmile=2323
sstarf=22C6 star=2606 starf=2605 straightepsilon=3F5 straightphi=3D5 strns=AF sub=2282 subE=2AC5
subdot=2ABD sube=2286 subedot=2AC3 submult=2AC1 subnE=2ACB subne=228A subplus=2ABF subrarr=2979
subset=2282 subseteq=2286 subseteqq=2AC5 subsetneq=228A subsetneqq=2ACB subsim=2AC7 subsub=2AD5
subsup=2AD3 succ=227B succapprox=2AB8 succcurlyeq=227D succeq=2AB0 succnapprox=2ABA succneqq=2AB6
succnsim=22E9 succsim=227F sum=2211 sung=266A !sup1=B9 !sup2=B2 !sup3=B3 sup=2283 supE=2AC6
supdot=2ABE supdsub=2AD8 supe=2287 supedot=2AC4 suphsol=27C9 suphsub=2AD7 suplarr=297B
supmult=2AC2 supnE=2ACC supne=228B supplus=2AC0 supset=2283 supseteq=2287 supseteqq=2AC6
supsetneq=228B supsetneqq=2ACC supsim=2AC8 supsub=2AD4 supsup=2AD6 swArr=21D9 swarhk=2926
swarr=2199 swarrow=2199 swnwar=292A !szlig=DF target=2316 tau=3C4 tbrk=23B4 tcaron=165 tcedil=163
tcy=442 tdot=20DB telrec=2315 tfr=1D531 there4=2234 therefore=2234 theta=3B8 thetasym=3D1
thetav=3D1 thickapprox=2248 thicksim=223C thinsp=2009 thkap=2248 thksim=223C !thorn=FE tilde=2DC
!times=D7 timesb=22A0 timesbar=2A31 timesd=2A30 tint=222D toea=2928 top=22A4 topbot=2336
topcir=2AF1 topf=1D565 topfork=2ADA tosa=2929 tprime=2034 trade=2122 triangle=25B5
triangledown=25BF triangleleft=25C3 trianglelefteq=22B4 triangleq=225C triangleright=25B9
trianglerighteq=22B5 tridot=25EC trie=225C triminus=2A3A triplus=2A39 trisb=29CD tritime=2A3B
trpezium=23E2 tscr=1D4C9 tscy=446 tshcy=45B tstrok=167 twixt=226C twoheadleftarrow=219E
twoheadrightarrow=21A0 uArr=21D1 uHar=2963 !uacute=FA uarr=2191 ubrcy=45E ubreve=16D !ucirc=FB
ucy=443 udarr=21C5 udblac=171 udhar=296E ufisht=297E ufr=1D532 !ugrave=F9 uharl=21BF uharr=21BE
uhblk=2580 ulcorn=231C ulcorner=231C ulcrop=230F ultri=25F8 umacr=16B !uml=A8 uogon=173 uopf=1D566
uparrow=2191 updownarrow=2195 upharpoonleft=21BF upharpoonright=21BE uplus=228E upsi=3C5 upsih=3D2
upsilon=3C5 upuparrows=21C8 urcorn=231D urcorner=231D urcrop=230E uring=16F urtri=25F9 uscr=1D4CA
utdot=22F0 utilde=169 utri=25B5 utrif=25B4 uuarr=21C8 !uuml=FC uwangle=29A7 vArr=21D5 vBar=2AE8
vBarv=2AE9 vDash=22A8 vangrt=299C varepsilon=3F5 varkappa=3F0 varnothing=2205 varphi=3D5 varpi=3D6
varpropto=221D varr=2195 varrho=3F1 varsigma=3C2 varsubsetneq=228A,FE00 varsubsetneqq=2ACB,FE00
varsupsetneq=228B,FE00 varsupsetneqq=2ACC,FE00 vartheta=3D1 vartriangleleft=22B2
vartriangleright=22B3 vcy=432 vdash=22A2 vee=2228 veebar=22BB veeeq=225A vellip=22EE verbar=7C
vert=7C vfr=1D533 vltri=22B2 vnsub=2282,20D2 vnsup=2283,20D2 vopf=1D567 vprop=221D vrtri=22B3
vscr=1D4CB vsubnE=2ACB,FE00 vsubne=228A,FE00 vsupnE=2ACC,FE00 vsupne=228B,FE00 vzigzag=299A
wcirc=175 wedbar=2A5F wedge=2227 wedgeq=2259 weierp=2118 wfr=1D534 wopf=1D568 wp=2118 wr=2240
wreath=2240 wscr=1D4CC xcap=22C2 xcirc=25EF xcup=22C3 xdtri=25BD xfr=1D535 xhArr=27FA xharr=27F7
xi=3BE xlArr=27F8 xlarr=27F5 xmap=27FC xnis=22FB xodot=2A00 xopf=1D569 xoplus=2A01 xotime=2A02
xrArr=27F9 xrarr=27F6 xscr=1D4CD xsqcup=2A06 xuplus=2A04 xutri=25B3 xvee=22C1 xwedge=22C0
!yacute=FD yacy=44F ycirc=177 ycy=44B !yen=A5 yfr=1D536 yicy=457 yopf=1D56A yscr=1D4CE yucy=44E
!yuml=FF zacute=17A zcaron=17E zcy=437 zdot=17C zeetrf=2128 zeta=3B6 zfr=1D537 zhcy=436
zigrarr=21DD zopf=1D56B zscr=1D4CF zwj=200D zwnj=200C
";

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs;
    use std::path::PathBuf;

    const CARD: &str = "<card gap={2}>\n<caption>Hello **world**</caption>\n</card>\n";

    /// The exported documents kept in the repository's `issues` folder, or in
    /// the folder named by `MDEXPLORE_ISSUES`.
    fn exports(folder: &str) -> Vec<(String, String)> {
        let issues = std::env::var_os("MDEXPLORE_ISSUES").map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../issues"),
            PathBuf::from,
        );
        let entries = fs::read_dir(issues.join(folder)).into_iter().flatten();
        let mut documents: Vec<_> = entries
            .filter_map(|entry| Some(entry.ok()?.path()))
            .filter(|path| path.extension().is_some_and(|extension| extension == "md"))
            .map(|path| {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (name, fs::read_to_string(path).unwrap())
            })
            .collect();
        documents.sort();
        if documents.is_empty() {
            eprintln!("skipped: no exported documents in {folder}");
        }
        documents
    }

    fn report() -> Option<String> {
        let documents = exports("SVG-rendering");
        let found = documents
            .into_iter()
            .find(|(name, _)| name.contains("AIgile"));
        found.map(|(_, text)| text)
    }

    fn evaluate(source: &str, values: &[(&str, Value)]) -> Outcome<String> {
        let values = values
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone()));
        let value = expression(source, &values.collect(), 0)?;
        value.text(OUTPUT_LIMIT).map(|text| text.to_string())
    }

    fn cards(source: &str) -> String {
        render_atlas_cards(source, &|svg| svg.to_owned(), &|text| {
            text.replacen("**", "<strong>", 1)
                .replacen("**", "</strong>", 1)
        })
    }

    fn between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
        text.split_once(start).unwrap().1.split_once(end).unwrap().0
    }

    fn lines(text: &str) -> usize {
        text.matches('\n').count()
    }

    #[test]
    fn supplied_exports_keep_charts_and_text() {
        for (name, source) in exports("Rendering-incl-ATLAS") {
            if name.contains("Ottawa") {
                continue;
            }
            let svgs = RefCell::new(Vec::new());
            let body = render_atlas_cards(
                &source,
                &|svg| {
                    svgs.borrow_mut().push(svg.to_owned());
                    "<img class=\"mdexplore-embedded-svg\"/>".to_owned()
                },
                &|text| text.to_owned(),
            );
            assert_eq!(lines(&body), lines(&source), "{name}");
            let body = normalize_dil_markdown(&render_known_dil_widgets(&body));
            assert_eq!(lines(&body), lines(&source), "{name}");
            assert_eq!(body.matches("class=\"atlas-card\"").count(), 1, "{name}");
            for leftover in ["{#each", "DIL.useState", "Cite refs"] {
                assert!(!body.contains(leftover), "{name}: {leftover}");
            }
            let svgs = svgs.into_inner();
            if name.contains("Maya") {
                assert!(body.contains("grid-template-columns:repeat(3,minmax(0,1fr))"));
                assert_eq!(svgs.len(), 6);
                for (n, svg) in [12, 17, 11, 10, 13, 16].into_iter().zip(&svgs) {
                    assert_eq!(svg.matches("<rect").count(), n / 5);
                    assert_eq!(svg.matches("<circle").count(), n % 5);
                    assert!(body.contains(&format!("{} bars, {} dots", n / 5, n % 5)));
                }
            } else if name.contains("Drug") {
                assert_eq!(svgs.len(), 1);
                let paths = groups(rx!(r#"<path[^>]*? d="([^"]*)""#), &svgs[0]);
                assert_eq!(paths.len(), 3);
                assert_eq!(paths[0].matches('L').count(), 96);
                assert!(paths[0].contains("M39.0,20.0"));
                let endpoint: f64 = paths[0].rsplit(',').next().unwrap().parse().unwrap();
                assert!((endpoint - (185.0 - 165.0 * 0.5f64.powf(48.0 / 6.3))).abs() < 1e-7);
                for text in ["41.5%", "47.7%", "54.0%", "Initial state: 8"] {
                    assert!(body.contains(text), "{text}");
                }
            } else {
                assert_eq!(svgs.len(), 1);
                assert_eq!(svgs[0].matches("<line").count(), 6);
                assert!(svgs[0].contains("stroke-width=\"1.2\""));
                assert!(body.contains("Healthy reclamation"));
                assert!(body.contains("Incomplete reclamation"));
            }
        }
    }

    #[test]
    fn card_recovery_preserves_source_line_mapping_and_fences() {
        let normalized = cards(CARD);
        assert_eq!(lines(CARD), lines(&normalized));
        assert!(normalized.contains("data-md-line-start=\"0\" data-md-line-end=\"3\""));
        assert!(normalized.contains("<strong>world</strong>"));
        for (open, close) in [("```html", "```"), ("~~~~text", "~~~~")] {
            let fenced = format!("{open}\n{CARD}{close}\n");
            assert_eq!(cards(&fenced), fenced);
        }
    }

    #[test]
    fn unknown_and_executable_expressions_fail_closed() {
        for source in [
            "window.location",
            "__import__(\"os\")",
            "Math.pow(2, 10000000)",
            "\"x\" * 10000000",
            "[x for x in [1]]",
            "({}).__class__",
            "fetch(\"https://example.com\")",
            "1/0",
            "1%0",
            "Array.from({length:257})",
            "Array.from({length:-1})",
            "Array.from({length:2.5})",
            "Array.from({length:true})",
            "Math.floor(\"2\")",
            "Math.floor(1,2)",
        ] {
            assert!(evaluate(source, &[]).is_err(), "{source}");
        }
        let source = "<card>\n<text>{alert(1)}</text>\n</card>\n";
        assert_eq!(cards(source), source);
        let source = "{#each Array.from({length:999999},(_,i)=>`x`).join(\" \") as n}{n}{/each}";
        assert!(expand_atlas(source).is_err());
    }

    #[test]
    fn counted_repetition_and_javascript_remainder() {
        assert_eq!(evaluate("Math.floor(-13/5)", &[]).unwrap(), "-3");
        assert_eq!(evaluate("-13%5", &[]).unwrap(), "-3");
        assert_eq!(evaluate("13%-5", &[]).unwrap(), "3");
        let count = [("n", Value::Int(12))];
        let repeated = evaluate("Array.from({length:n%5})", &count).unwrap();
        assert_eq!(repeated, "[None, None]");
        let empty = "{#each Array.from({length:0}) as _,i}{i}{/each}";
        assert_eq!(expand_atlas(empty).unwrap(), "");
    }

    #[test]
    fn labels_are_data_and_svg_camel_case_is_normalized() {
        let labels = evaluate("[{name:\"true: x || y\"}]", &[]).unwrap();
        assert_eq!(labels, "[{'name': 'true: x || y'}]");
        let values = Scope::from([("label".to_owned(), Value::string("<script>&"))]);
        let expanded = expand("<text>{label}</text>", values, 0).unwrap();
        assert_eq!(expanded, "<text>&lt;script&gt;&amp;</text>");
        let cleaned = normalize_svg_attributes(
            "<path strokeWidth=\"2\" strokeLinejoin=\"round\" strokeLinecap=\"round\"/>",
        );
        let expected =
            "<path stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\"/>";
        assert_eq!(cleaned, expected);
    }

    #[test]
    fn numbers_print_as_in_python() {
        for (source, expected) in [
            ("6/2", "3.0"),
            ("1e5", "100000.0"),
            ("1/3", "0.3333333333333333"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            ("-0.0", "-0.0"),
            ("(0.5).toFixed(0)", "0"),
            ("(-0.001).toFixed(2)", "-0.00"),
            ("Math.pow(2,3)", "8.0"),
        ] {
            assert_eq!(evaluate(source, &[]).unwrap(), expected, "{source}");
        }
        assert_eq!(float_text(1e16), "1e+16");
        assert_eq!(float_text(1e15), "1000000000000000.0");
        assert_eq!(float_text(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn deep_nesting_is_an_error_rather_than_an_overflow() {
        for (open, close) in [
            ("(", ")"),
            ("[", "]"),
            ("{1:", "}"),
            ("f(", ")"),
            ("x[", "]"),
        ] {
            for depth in [200, 201, 3000] {
                let nested = format!("{}1{}", open.repeat(depth), close.repeat(depth));
                let result = evaluate(&format!("1||{nested}"), &[]);
                // Calls and subscripts exceed the node limit before the depth limit.
                let accepted = depth == 200 && "([{1:".contains(open);
                assert_eq!(result.is_ok(), accepted, "{open} {depth}");
                assert_eq!(literal(&nested).is_ok(), accepted, "{open} {depth}");
            }
        }
        for operator in ["-", "not ", "1**", "1 if 1 else "] {
            assert!(literal(&format!("{}1", operator.repeat(20_000))).is_err());
        }
        let grow = "{@body const [a,b]=DIL.useState([a])}";
        let start = "{@body const [a,b]=DIL.useState([1])}";
        assert!(expand_atlas(&format!("{start}{}{{a}}", grow.repeat(900))).is_ok());
        assert!(expand_atlas(&format!("{start}{}", grow.repeat(2000))).is_err());
        let directives = |depth: usize| {
            let (open, close) = ("{#if i==0}\n".repeat(depth), "{/if}\n".repeat(depth));
            expand_dil_svg(&format!("{open}x\n{close}"))
        };
        assert_eq!(directives(900).as_deref(), Ok("x\n"));
        assert!(directives(3000).is_err());
    }

    #[test]
    fn svg_templates_expand_or_fail_closed() {
        let template =
            |body: &str| format!("{{#each [\"A\",\"<b>\"] as label, i}}\n{body}\n{{/each}}\n");
        assert_eq!(
            expand_dil_svg(&template(
                "<text x={i * 40 + 20} fontSize=\"9\">{label}</text>"
            )),
            Ok("<text x=\"20\" font-size=\"9\">A</text>\n\
                <text x=\"60\" font-size=\"9\">&lt;b&gt;</text>\n"
                .to_owned())
        );
        assert_eq!(
            expand_dil_svg(&template(
                "<path d={`M${i*2} 0`} fill={i===0 ? \"red\" : 'blue'}/>"
            )),
            Ok("<path d=\"M0 0\" fill=\"red\"/>\n<path d=\"M2 0\" fill=\"blue\"/>\n".to_owned())
        );
        for body in [
            "{alert(1)}",
            "{#if j}",
            "{:else}",
            "{#key}",
            "<a x={`${label}`}/>",
        ] {
            assert!(expand_dil_svg(&template(body)).is_err(), "{body}");
        }
        assert_eq!(
            expand_dil_svg("<svg>{x}</svg>"),
            Ok("<svg>{x}</svg>".to_owned())
        );
    }

    #[test]
    fn business_column_preserves_labels_links_and_dividers() {
        let source = "<row>\n<col>\n**<Entity ref=\"turn1business0\" value=\"Clinic\"/>**\n\
                      <text>[Practice website](https://example.com/)</text>\n</col>\n</row>\n\
                      <divider/>\n";
        let result = normalize_dil_markdown(source);
        assert!(result.contains("**Clinic**"));
        assert!(result.contains("[Practice website](https://example.com/)"));
        assert!(!result.contains("<col>"));
        assert!(result.contains("---"));
        assert_eq!(lines(&result), lines(source));
    }

    #[test]
    fn reported_document_preserves_prose_and_links() {
        let Some(original) = report() else { return };
        let normalized = normalize_dil_markdown(&original);
        assert_eq!(split_lines(&original).len(), split_lines(&normalized).len());
        let section = between(&normalized, "### 10.2 Comparing", "### 10.3 Representative");
        assert_eq!(section.matches("Best suited to teams").count(), 3);
        assert!(section.contains("The adapter installs an extension"));
        assert!(section.contains("The main advantage is process enforcement"));
        assert!(
            section.contains(
                "[AIgile with SpecKit](https://www.goaigile.net/docs/tutorials/speckit/)"
            )
        );
        for leftover in ["<Link", "```", "****"] {
            assert!(!section.contains(leftover), "{leftover}");
        }
        assert!(!rx!(r"(?m)^ {4,}\S").is_match(section));
    }

    #[test]
    fn reported_repository_tree_retains_nested_structure() {
        let Some(original) = report() else { return };
        let normalized = normalize_dil_markdown(&original);
        let section = between(&normalized, "### 10.1 Recommended", "### 10.2 Comparing");
        assert!(section.contains("<pre><code class=\"language-text\">"));
        assert!(section.contains(".aigile/\n├── constitution.md\n├── standards/\n│   ├── api.md"));
        assert!(section.contains("</code></pre>"));
        assert!(!section.contains("<CodeBlock"));
    }

    #[test]
    fn actual_code_fence_inside_layout_is_preserved() {
        let source = "<box gap={2}>\n\n```python\nprint(42)\n```\n\n  Normal prose.\n</box>\n";
        let normalized = normalize_dil_markdown(source);
        assert!(normalized.contains("```python\nprint(42)\n```"));
        assert!(normalized.contains("\nNormal prose.\n"));
        assert_eq!(lines(source), lines(&normalized));
    }

    #[test]
    fn aigile_widgets_render_without_evaluating_dil() {
        let Some(original) = report() else { return };
        let widgets = render_known_dil_widgets(&original);
        assert_eq!(lines(&original), lines(&widgets));
        for (class, count) in [
            ("aigile-roadmap-day", 3),
            ("aigile-roadmap-phase", 3),
            ("aigile-readiness-area", 7),
            ("aigile-rating", 35),
        ] {
            assert_eq!(
                widgets.matches(&format!("class=\"{class}\"")).count(),
                count,
                "{class}"
            );
        }
        for text in [
            "data-aigile-readiness=\"1\"",
            "data-aigile-prepare",
            "Agile and product delivery",
            "Phase 3 - Evaluate and institutionalize",
        ] {
            assert!(widgets.contains(text), "{text}");
        }
        assert!(!widgets.contains("{@body const dimensions"));
        assert!(!widgets.contains("{#if answered===7}"));
        let normalized = normalize_dil_markdown(&widgets);
        assert!(normalized.contains("<section class=\"aigile-readiness\""));
        assert!(normalized.contains("<section class=\"aigile-roadmap\""));
        assert_eq!(lines(&original), lines(&normalized));
    }

    #[test]
    fn unsupported_widget_shape_remains_literal_and_inert() {
        for source in [
            "{@body const dimensions = [{name:\"<script>\",detail:\"evil\"}]}\n",
            "Simple paragraph\n",
        ] {
            assert_eq!(render_known_dil_widgets(source), source);
        }
    }

    #[test]
    fn aigile_dimension_labels_are_html_escaped() {
        let Some(source) = report() else { return };
        let altered = source.replacen("Agile and product delivery", "Agile & <test> delivery", 1);
        let rendered = render_known_dil_widgets(&altered);
        assert!(rendered.contains("Agile &amp; &lt;test&gt; delivery"));
        assert!(!rendered.contains(">Agile & <test> delivery<"));
    }

    #[test]
    fn document_without_dil_is_unchanged() {
        let source = "# Plain Markdown\n\n```svg\n<svg></svg>\n```\n";
        assert_eq!(normalize_dil_markdown(source), source);
    }
}
