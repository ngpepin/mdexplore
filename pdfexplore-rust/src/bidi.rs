//! Puts right-to-left text in reading order the way pdf.js does.

use crate::fontdata;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Left,
    Right,
    ArabicLetter,
    ArabicNumber,
    Number,
    NumberSign,
    NumberEnd,
    NumberSeparator,
    Mark,
    Neutral,
    Space,
    Other,
}

fn kind(unit: u16) -> Kind {
    let name = match unit {
        0..=0xff => fontdata::list("bidi-latin")[unit as usize],
        0x0590..=0x05f4 => return Kind::Right,
        0x0600..=0x06ff => fontdata::list("bidi-arabic")[unit as usize & 0xff],
        0x0700..=0x08ac | 0xfb50..=0xfdff | 0xfe70..=0xfeff => return Kind::ArabicLetter,
        _ => return Kind::Left,
    };
    match name {
        "L" => Kind::Left,
        "AL" => Kind::ArabicLetter,
        "AN" => Kind::ArabicNumber,
        "EN" => Kind::Number,
        "ES" => Kind::NumberSign,
        "ET" => Kind::NumberEnd,
        "CS" => Kind::NumberSeparator,
        "NSM" => Kind::Mark,
        "ON" => Kind::Neutral,
        "WS" => Kind::Space,
        _ => Kind::Other,
    }
}

/// The order in which the units of `text` are to be read, or `None` if they
/// already are in order. Angle brackets are left out, as in pdf.js.
pub fn reading_order(text: &[u16]) -> Option<Vec<usize>> {
    use Kind::*;
    let mut kinds: Vec<Kind> = text.iter().map(|unit| kind(*unit)).collect();
    let count = kinds
        .iter()
        .filter(|k| matches!(k, Right | ArabicLetter | ArabicNumber))
        .count();
    if count == 0 {
        return None;
    }
    let len = kinds.len();
    let left_to_right = (count as f64 / len as f64) < 0.3 && len > 4;
    let (base, outer) = if left_to_right { (0u8, Left) } else { (1, Right) };

    let mut last = outer;
    for kind in &mut kinds {
        if *kind == Mark {
            *kind = last;
        } else {
            last = *kind;
        }
    }
    last = outer;
    for kind in &mut kinds {
        match *kind {
            Number if last == ArabicLetter => *kind = ArabicNumber,
            Right | Left | ArabicLetter => last = *kind,
            _ => {}
        }
    }
    for kind in &mut kinds {
        if *kind == ArabicLetter {
            *kind = Right;
        }
    }
    for i in 1..len.saturating_sub(1) {
        let (before, after) = (kinds[i - 1], kinds[i + 1]);
        if kinds[i] == NumberSign && before == Number && after == Number {
            kinds[i] = Number;
        }
        if kinds[i] == NumberSeparator && matches!(before, Number | ArabicNumber) && after == before {
            kinds[i] = before;
        }
    }
    for i in 0..len {
        if kinds[i] == Number {
            for j in (0..i).rev().take_while(|j| kinds[*j] == NumberEnd).collect::<Vec<_>>() {
                kinds[j] = Number;
            }
            for j in (i + 1..len).take_while(|j| kinds[*j] == NumberEnd).collect::<Vec<_>>() {
                kinds[j] = Number;
            }
        }
    }
    for kind in &mut kinds {
        if matches!(kind, Space | NumberSign | NumberEnd | NumberSeparator) {
            *kind = Neutral;
        }
    }
    last = outer;
    for kind in &mut kinds {
        match *kind {
            Number if last == Left => *kind = Left,
            Right | Left => last = *kind,
            _ => {}
        }
    }
    let mut i = 0;
    while i < len {
        if kinds[i] == Neutral {
            let end = (i + 1..len).find(|j| kinds[*j] != Neutral).unwrap_or(len);
            let before = if i > 0 { kinds[i - 1] } else { outer };
            // Looks one unit too far, as the original does.
            let after = if end + 1 < len { kinds[end + 1] } else { outer };
            if (before == Left) == (after == Left) {
                let side = if before == Left { Left } else { Right };
                kinds[i..end].fill(side);
            }
            i = end - 1;
        }
        i += 1;
    }

    let levels: Vec<u8> = kinds
        .iter()
        .map(|kind| match if *kind == Neutral { outer } else { *kind } {
            Right if base == 0 => 1,
            ArabicNumber | Number => 2,
            Left if base == 1 => 2,
            _ => base,
        })
        .collect();
    let highest = levels.iter().copied().max().unwrap_or(0);
    let lowest_odd = levels.iter().copied().filter(|l| l % 2 == 1).min().unwrap_or(99);
    let mut order: Vec<usize> = (0..len).collect();
    for level in (lowest_odd..=highest).rev() {
        let mut start = None;
        for i in 0..=len {
            match (start, i < len && levels[i] >= level) {
                (None, true) => start = Some(i),
                (Some(from), false) => {
                    order[from..i].reverse();
                    start = None;
                }
                _ => {}
            }
        }
    }
    order.retain(|i| !matches!(text[*i], 0x3c | 0x3e));
    Some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> String {
        let units: Vec<u16> = text.encode_utf16().collect();
        match reading_order(&units) {
            Some(order) => {
                String::from_utf16_lossy(&order.iter().map(|i| units[*i]).collect::<Vec<_>>())
            }
            None => text.to_owned(),
        }
    }

    #[test]
    fn reverses_right_to_left_text_only() {
        assert_eq!(read("plain <text> 12"), "plain <text> 12");
        assert_eq!(read("םולש"), "שלום");
        assert_eq!(read("12 םולש"), "שלום 12");
        assert_eq!(read("some words then םולש"), "some words then שלום");
    }
}
