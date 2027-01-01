//! Colours and text styles of the preview, for both screen themes and print.
use crate::syntax::Token;

/// sRGB with straight alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rgba(pub u8, pub u8, pub u8, pub u8);

impl Rgba {
    pub const fn hex(value: u32) -> Self {
        Self((value >> 16) as u8, (value >> 8) as u8, value as u8, 255)
    }

    pub const fn alpha(self, alpha: u8) -> Self {
        Self(self.0, self.1, self.2, alpha)
    }

    pub fn fade(self, factor: f32) -> Self {
        self.alpha((f32::from(self.3) * factor).round().clamp(0.0, 255.0) as u8)
    }

    /// Blend towards another colour, like CSS `color-mix`.
    pub fn mix(self, other: Self, amount: f32) -> Self {
        let part = |a: u8, b: u8| (f32::from(a) * (1.0 - amount) + f32::from(b) * amount).round() as u8;
        Self(part(self.0, other.0), part(self.1, other.1), part(self.2, other.2), part(self.3, other.3))
    }

    /// Contrast ratio as WCAG defines it, from 1 to 21.
    pub fn contrast(self, other: Self) -> f32 {
        let linear = |c: u8| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        let light = |c: Self| 0.2126 * linear(c.0) + 0.7152 * linear(c.1) + 0.0722 * linear(c.2) + 0.05;
        let (a, b) = (light(self), light(other));
        a.max(b) / a.min(b)
    }

    pub fn luminance(self) -> f32 {
        (0.299 * f32::from(self.0) + 0.587 * f32::from(self.1) + 0.114 * f32::from(self.2)) / 255.0
    }

    /// `#rgb`, `#rrggbb`, `#rrggbbaa`, `rgb()`, `rgba()` and common names.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim().to_ascii_lowercase();
        if let Some(hex) = text.strip_prefix('#') {
            if !hex.is_ascii() {
                return None;
            }
            let wide: String = match hex.len() {
                3 | 4 => hex.chars().flat_map(|c| [c, c]).collect(),
                6 | 8 => hex.to_owned(),
                _ => return None,
            };
            let byte = |i: usize| u8::from_str_radix(wide.get(i..i + 2)?, 16).ok();
            return Some(Self(byte(0)?, byte(2)?, byte(4)?, if wide.len() == 8 { byte(6)? } else { 255 }));
        }
        if let Some(inner) = text.strip_prefix("rgb").and_then(|t| t.trim_start_matches('a').strip_prefix('(')) {
            let values: Vec<f32> = inner
                .trim_end_matches(')')
                .split([',', '/', ' '])
                .filter(|s| !s.is_empty())
                .map(|s| match s.strip_suffix('%') {
                    Some(p) => p.parse::<f32>().map(|v| v * 2.55),
                    None => s.parse(),
                })
                .collect::<Result<_, _>>()
                .ok()?;
            let channel = |v: f32| v.round().clamp(0.0, 255.0) as u8;
            return match values[..] {
                [r, g, b] => Some(Self(channel(r), channel(g), channel(b), 255)),
                [r, g, b, a] => Some(Self(channel(r), channel(g), channel(b), channel(a * 255.0))),
                _ => None,
            };
        }
        Some(Self::hex(match text.as_str() {
            "black" => 0x00_00_00,
            "white" => 0xff_ff_ff,
            "red" => 0xff_00_00,
            "green" => 0x00_80_00,
            "blue" => 0x00_00_ff,
            "yellow" => 0xff_ff_00,
            "orange" => 0xff_a5_00,
            "purple" => 0x80_00_80,
            "pink" => 0xff_c0_cb,
            "brown" => 0xa5_2a_2a,
            "gray" | "grey" => 0x80_80_80,
            "lightgray" | "lightgrey" => 0xd3_d3_d3,
            "darkgray" | "darkgrey" => 0xa9_a9_a9,
            "silver" => 0xc0_c0_c0,
            "navy" => 0x00_00_80,
            "teal" => 0x00_80_80,
            "maroon" => 0x80_00_00,
            "olive" => 0x80_80_00,
            "lime" => 0x00_ff_00,
            "aqua" | "cyan" => 0x00_ff_ff,
            "magenta" | "fuchsia" => 0xff_00_ff,
            "gold" => 0xff_d7_00,
            "crimson" => 0xdc_14_3c,
            "tomato" => 0xff_63_47,
            "steelblue" => 0x46_82_b4,
            "darkgreen" => 0x00_64_00,
            "darkblue" => 0x00_00_8b,
            "darkred" => 0x8b_00_00,
            "transparent" => return Some(Self(0, 0, 0, 0)),
            _ => return None,
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Callout {
    Note,
    Tip,
    Important,
    Warning,
    Caution,
}

/// A colour that is resolved against the active theme when painting, so one
/// laid-out document can be shown dark, light or printed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Ink {
    #[default]
    Fg,
    /// Foreground at a percentage of its opacity.
    FgFaded(u8),
    Bg,
    CodeBg,
    /// Behind code in text of a fixed colour.
    CodeBgOn(Rgba),
    Border,
    Link,
    /// A link within text of a fixed colour.
    LinkOn(Rgba),
    Quote,
    Code(Token),
    CalloutBorder(Callout),
    CalloutBg(Callout),
    Error,
    ErrorBg,
    FieldBg,
    FieldBorder,
    Rgb(Rgba),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Theme {
    Dark,
    Light,
    /// Light colours with form chrome removed, for PDF export.
    Print,
}

impl Theme {
    pub fn name(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::Print => "print",
        }
    }

    pub fn is_dark(self) -> bool {
        self == Self::Dark
    }

    /// Text that is hard to read on the page stands on a box of its own, which
    /// needs the colours of the opposite theme.
    fn around(self, ink: Rgba) -> Self {
        match self {
            _ if ink.contrast(self.resolve(Ink::Bg)) >= 3.0 => self,
            Self::Dark => Self::Light,
            Self::Light | Self::Print => Self::Dark,
        }
    }

    pub fn resolve(self, ink: Ink) -> Rgba {
        let pick = |light: u32, dark: u32| Rgba::hex(if self.is_dark() { dark } else { light });
        match ink {
            Ink::Fg => pick(0x1f2937, 0xe5e7eb),
            Ink::FgFaded(percent) => self.resolve(Ink::Fg).fade(f32::from(percent) / 100.0),
            Ink::Bg if self == Self::Print => Rgba::hex(0xffffff),
            Ink::Bg => pick(0xf9fafb, 0x191919),
            Ink::CodeBg if self == Self::Print => Rgba::hex(0xeef0f3),
            Ink::CodeBg => pick(0xe5e7eb, 0x1f2937),
            Ink::CodeBgOn(ink) => self.around(ink).resolve(Ink::CodeBg),
            Ink::LinkOn(ink) => self.around(ink).resolve(Ink::Link),
            Ink::Border => pick(0xd1d5db, 0x374151),
            Ink::Link => pick(0x0b57d0, 0x8ab4f8),
            Ink::Quote => Rgba::hex(0x9ca3af),
            Ink::Error => pick(0xb91c1c, 0xf87171),
            Ink::ErrorBg => self.resolve(Ink::Bg).mix(Rgba::hex(0xef4444), 0.15),
            Ink::FieldBg if self == Self::Print => Rgba(0, 0, 0, 0),
            Ink::FieldBg => Rgba::hex(0x808080).alpha(33),
            Ink::FieldBorder if self == Self::Print => Rgba(0, 0, 0, 0),
            Ink::FieldBorder => Rgba::hex(0x888888),
            Ink::Rgb(color) => color,
            Ink::CalloutBorder(kind) => match kind {
                Callout::Note => pick(0x2563eb, 0x60a5fa),
                Callout::Tip => pick(0x16a34a, 0x4ade80),
                Callout::Important => pick(0x7c3aed, 0xa78bfa),
                Callout::Warning => pick(0xd97706, 0xfbbf24),
                Callout::Caution => pick(0xdc2626, 0xf87171),
            },
            Ink::CalloutBg(kind) => {
                let alpha = match (kind, self.is_dark()) {
                    (Callout::Warning, false) => 0.14,
                    (_, false) => 0.12,
                    (Callout::Warning, true) => 0.2,
                    (Callout::Important | Callout::Caution, true) => 0.18,
                    (_, true) => 0.16,
                };
                self.resolve(Ink::CalloutBorder(kind)).fade(alpha)
            }
            Ink::Code(token) => match token {
                Token::Comment => pick(0x64748b, 0x94a3b8),
                Token::Keyword => pick(0x6d28d9, 0xc4b5fd),
                Token::Name => pick(0x1d4ed8, 0xbfdbfe),
                Token::Text => pick(0x15803d, 0x86efac),
                Token::Escape => pick(0xb45309, 0xfbbf24),
                Token::Number => pick(0x0f766e, 0x5eead4),
                Token::Function => pick(0x0369a1, 0x60a5fa),
                Token::Class => pick(0xb45309, 0xfbbf24),
                Token::Builtin => pick(0x0e7490, 0x67e8f9),
                Token::Attribute => pick(0x9333ea, 0xd8b4fe),
                Token::Tag => pick(0xbe123c, 0xfda4af),
                Token::Decorator => pick(0xc2410c, 0xfdba74),
                Token::Constant => pick(0xa21caf, 0xf0abfc),
                Token::Operator => pick(0xbe123c, 0xfda4af),
                Token::Punctuation => pick(0x475569, 0xcbd5e1),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    Sans,
    Mono,
    Serif,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Start,
    Center,
    End,
    Justify,
}

/// Inherited text properties while walking the document tree.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    pub family: Family,
    pub size: f32,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub strike: bool,
    pub ink: Ink,
    /// Background behind inline text (code, `<mark>`, inline styles).
    pub back: Option<Ink>,
    pub chip: Chip,
    pub link: Option<u32>,
    pub field: Option<u32>,
    pub pre: bool,
    pub wrap: bool,
    pub line_height: f32,
    pub align: Align,
    /// Baseline shift in ems: positive raises (superscript).
    pub shift: f32,
}

/// Shape drawn behind inline text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Chip {
    #[default]
    None,
    Flat,
    Code,
    Key,
    Field,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            family: Family::Sans,
            size: 16.0,
            bold: false,
            italic: false,
            underline: false,
            strike: false,
            ink: Ink::Fg,
            back: None,
            chip: Chip::None,
            link: None,
            field: None,
            pre: false,
            wrap: true,
            line_height: 1.55,
            align: Align::Start,
            shift: 0.0,
        }
    }
}

/// `style="…"` declarations as lower-case names with trimmed values.
pub fn declarations(style: &str) -> impl Iterator<Item = (String, &str)> {
    style.split(';').filter_map(|part| {
        let (name, value) = part.split_once(':')?;
        Some((name.trim().to_ascii_lowercase(), value.trim().trim_end_matches("!important").trim()))
    })
}

/// A CSS length in pixels; percentages use `percent_of`.
pub fn length(value: &str, em: f32, percent_of: f32) -> Option<f32> {
    let value = value.trim().to_ascii_lowercase();
    let split = value.find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+'))).unwrap_or(value.len());
    let number: f32 = value[..split].parse().ok()?;
    let scale = match value[split..].trim() {
        "" | "px" => 1.0,
        "em" => em,
        "rem" => 16.0,
        "%" => percent_of / 100.0,
        "pt" => 96.0 / 72.0,
        "in" => 96.0,
        "cm" => 96.0 / 2.54,
        "mm" => 96.0 / 25.4,
        "ch" => em * 0.5,
        _ => return None,
    };
    Some(number * scale).filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_and_links_stay_readable_on_boxes() {
        let text = Rgba::hex(0x222222);
        for theme in [Theme::Dark, Theme::Light, Theme::Print] {
            assert!(text.contrast(theme.resolve(Ink::CodeBgOn(text))) > 7.0, "{theme:?}");
            assert!(theme.resolve(Ink::LinkOn(text)).contrast(Rgba::hex(0xf5f5f5)) > 4.5, "{theme:?}");
        }
        // Coloured text on the page itself keeps the colours of the page.
        let red = Rgba::hex(0xff0000);
        assert_eq!(Theme::Dark.resolve(Ink::CodeBgOn(red)), Theme::Dark.resolve(Ink::CodeBg));
    }

    #[test]
    fn colours_and_lengths() {
        assert_eq!(Rgba::parse("#abc"), Some(Rgba(0xaa, 0xbb, 0xcc, 255)));
        assert_eq!(Rgba::parse("rgba(102, 86, 178, 0.36)"), Some(Rgba(102, 86, 178, 92)));
        assert_eq!(Rgba::parse("rgb(100% 0% 50%)"), Some(Rgba(255, 0, 128, 255)));
        assert_eq!(Rgba::parse("#ééé"), None);
        assert_eq!(length("1.5em", 10.0, 0.0), Some(15.0));
        assert_eq!(length("50%", 10.0, 300.0), Some(150.0));
        assert_eq!(length("auto", 10.0, 0.0), None);
    }
}
