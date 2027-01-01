//! The text behind a formula.
//!
//! The Python app's formulas carry their symbols as hidden text, which its
//! saved highlight and note offsets count. This spells out the same text, so
//! offsets after a formula mean the same place in both programs.
use ratex_parser::parse_node::{AtomFamily, Mode, ParseNode, ProofBranch};
use regex::{Captures, Regex};
use std::{ops::Range, sync::LazyLock};

/// Placed after a function name that is applied to what follows.
const APPLY: char = '\u{2061}';

/// Parse TeX. What exports often contain and strict TeX rejects, but the
/// Python app draws, is repaired: `\[` for a bracket and `_` inside `\text`.
/// Some exports double every backslash, which is undone if nothing else helps.
pub fn parse(tex: &str) -> Result<Vec<ParseNode>, String> {
    strict(tex).or_else(|error| {
        let doubled = tex.contains(r"\\") && !tex.replace(r"\\", "").contains('\\');
        if doubled { strict(&tex.replace(r"\\", r"\")) } else { Err(error) }
    })
}

fn strict(tex: &str) -> Result<Vec<ParseNode>, String> {
    static TEXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\text[a-z]*\{[^{}\\]*\}").expect("valid pattern"));
    ratex_parser::parse(tex).or_else(|error| {
        let repaired = tex.replace("\\[", "[").replace("\\]", "]");
        let repaired = TEXT.replace_all(&repaired, |c: &Captures| c[0].replace('_', "\\_"));
        ratex_parser::parse(&repaired).map_err(|_| error.to_string())
    })
}

/// Whether the text between two dollar signs is a piece of a script or of a
/// sentence with prices, not a formula.
pub fn mistaken(tex: &str, display: bool) -> bool {
    static COMMAND: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]").expect("valid pattern"));
    static CODE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            // Names, options, paths and assignments.
            r"[A-Za-z]{2,}_[A-Za-z]{2,}|[A-Za-z]{2}\]?<?=$|[A-Za-z]{2,}-$|\w/$|\s--?[a-z]+\s|(?:^|\s)/[a-z]{3,}|/\w+[/.]\w",
            r"|^\{[A-Za-z_]\w+\}|^[A-Za-z]{4,}[:,;.)\]]|[a-z]\.[A-Z][a-z]+",
            // Punctuation of scripts and of quotations.
            r"|//|::|;;|&&|\[\[\s|\s\]\]|\)\)[;\n]|[#@][A-Za-z]|'\s+(?:[a-z]{2,}\s|')|\n[^\n]*\n",
        ))
        .expect("valid pattern")
    });
    if parse(tex).is_err() {
        return true;
    }
    if display {
        return false;
    }
    if tex.contains(['"', '`', '“', '”']) {
        return true;
    }
    let count = |marks: [char; 2]| tex.matches(marks).count();
    !COMMAND.is_match(tex) && (CODE.is_match(tex) || count(['(', '[']) != count([')', ']']))
}

/// The characters of text that is no formula, each with the bytes it stands for
/// in `text`, the document text. That has fewer characters, so spaces and most
/// braces stand for none.
pub fn aligned(tex: &str, text: &str) -> Vec<(char, Range<usize>)> {
    if let Some(start) = text.find(tex) {
        return tex.char_indices().map(|(at, c)| (c, start + at..start + at + c.len_utf8())).collect();
    }
    let (plain, pieces) = pieces(tex);
    if plain == text {
        return pieces.into_iter().flat_map(|(from, to)| places(&tex[from], &plain, to)).collect();
    }
    let same = |a: char, b: char| {
        a == b
            || matches!(
                (a, b),
                ('-', '\u{2212}') | ('*', '\u{2217}') | ('`', '\u{2018}') | ('\'', '\u{2032}') | ('~' | ' ', '\u{a0}')
            )
    };
    let mut at = 0;
    let place = |c: char| {
        // A few characters of the text may have no counterpart.
        let near = if c.is_alphanumeric() { 4 } else { 1 };
        let found = text[at..].char_indices().take(near).find(|(_, t)| same(c, *t));
        let range = found.map_or(at..at, |(offset, t)| at + offset..at + offset + t.len_utf8());
        at = range.end;
        (c, range)
    };
    tex.chars().map(place).collect()
}

/// Match the characters of a piece of source with what became of them.
fn places(source: &str, plain: &str, to: Range<usize>) -> Vec<(char, Range<usize>)> {
    let shown = &plain[to.clone()];
    let count = source.chars().count();
    if shown.chars().count() == count {
        let ranges = shown.char_indices().map(|(at, c)| to.start + at..to.start + at + c.len_utf8());
        return source.chars().zip(ranges).collect();
    }
    let place = |(index, c)| (c, if index + 1 == count { to.clone() } else { to.start..to.start });
    source.chars().enumerate().map(place).collect()
}

/// Text one formula adds to the document. TeX between unmatched braces is not
/// recognised in the Python app's page and stays there with its delimiters.
pub fn text(tex: &str, display: bool) -> String {
    let mut open = 0usize;
    let mut escaped = false;
    for c in tex.chars() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '{' => open += 1,
            '}' => open = open.saturating_sub(1),
            _ => {}
        }
    }
    if open > 0 {
        return if display { format!("\\[\n{tex}\n\\]") } else { format!("\\({tex}\\)") };
    }
    let nodes = match strict(tex) {
        Ok(nodes) => nodes,
        Err(_) => return plain(tex),
    };
    let mut out = Text(String::new());
    out.list(&nodes);
    // Characters missing from the formula font are drawn as ordinary text,
    // which comes before the hidden text.
    let drawn: String = out.0.chars().filter(|c| foreign(*c)).collect();
    drawn + &out.0
}

fn foreign(c: char) -> bool {
    matches!(c, '\u{a1}'..='\u{a7}' | '\u{a9}'..='\u{ab}' | '\u{ae}' | '\u{b2}' | '\u{b3}' | '\u{b5}'..='\u{b6}' | '\u{b8}'..='\u{d6}' | '\u{d8}'..='\u{f6}' | '\u{f8}'..='\u{17f}')
        || matches!(c, '\u{2010}' | '\u{2011}' | '\u{202f}' | '\u{2070}'..='\u{209f}' | '\u{2460}'..='\u{24ff}' | '\u{2700}'..='\u{27bf}' | '\u{3000}'..='\u{9fff}')
        || c >= '\u{1f000}'
}

/// A formula that cannot be parsed is mostly shell code between two dollar
/// signs: keep its characters, less the ones TeX consumes.
fn plain(tex: &str) -> String {
    pieces(tex).0
}

/// The text of [`plain`], and which part of it each piece of the source became.
fn pieces(tex: &str) -> (String, Vec<(Range<usize>, Range<usize>)>) {
    let mut out = String::new();
    let mut pieces = Vec::new();
    let mut rest = tex;
    while !rest.is_empty() {
        let from = (tex.len() - rest.len(), out.len());
        let mut chars = rest.chars();
        let Some(c) = chars.next() else { break };
        match c {
            '\\' => match chars.clone().next() {
                Some('\\' | ',' | ';' | ':' | '!' | '>') => {
                    chars.next();
                }
                Some('%' | '$' | '#' | '&' | '_' | '{' | '}' | '|') => out.extend(chars.next()),
                Some(' ' | '\n') => {
                    chars.next();
                    out.push('\u{a0}');
                }
                Some(next) if next.is_ascii_alphabetic() => out.push('\\'),
                // Unknown commands are shown as they are written.
                Some(_) => {
                    out.push('\\');
                    out.extend(chars.next());
                }
                None => {}
            },
            '%' => {
                while chars.next().is_some_and(|c| c != '\n') {}
            }
            '{' | '}' | '_' | '^' => {}
            '~' => out.push('\u{a0}'),
            '-' => out.push('\u{2212}'),
            '*' => out.push('\u{2217}'),
            '`' => out.push('\u{2018}'),
            '\'' => {
                let more = chars.as_str().len() - chars.as_str().trim_start_matches('\'').len();
                chars = chars.as_str().trim_start_matches('\'').chars();
                out.push_str(&primes(more + 1));
            }
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
        rest = chars.as_str();
        pieces.push((from.0..tex.len() - rest.len(), from.1..out.len()));
    }
    (out, pieces)
}

fn primes(count: usize) -> String {
    match count {
        1 => "\u{2032}".into(),
        2 => "\u{2033}".into(),
        3 => "\u{2034}".into(),
        4 => "\u{2057}".into(),
        _ => "\u{2032}".repeat(count),
    }
}

/// How many primes a superscript consists of, if nothing else.
fn prime_count(node: &ParseNode) -> Option<usize> {
    let ParseNode::OrdGroup { body, .. } = node else { return None };
    let prime = |n: &ParseNode| matches!(n, ParseNode::TextOrd { text, .. } | ParseNode::MathOrd { text, .. } if text == "\\prime");
    (!body.is_empty() && body.iter().all(prime)).then_some(body.len())
}

fn symbol(name: &str, mode: Mode) -> String {
    let table = match mode {
        Mode::Math => ratex_font::Mode::Math,
        Mode::Text => ratex_font::Mode::Text,
    };
    if mode == Mode::Math {
        match name {
            "-" => return "\u{2212}".into(),
            "*" => return "\u{2217}".into(),
            "`" => return "\u{2018}".into(),
            _ => {}
        }
    }
    if name.starts_with('\\') {
        if let Some(c) = ratex_font::get_symbol(name, table).and_then(|s| s.codepoint) {
            return c.into();
        }
    }
    name.trim_start_matches('\\').to_owned()
}

fn delimiter(name: &str) -> String {
    match name {
        "." | "" => String::new(),
        "<" | "\\lt" => "\u{27e8}".into(),
        ">" | "\\gt" => "\u{27e9}".into(),
        "\\{" => "{".into(),
        "\\}" => "}".into(),
        "\\|" => "\u{2225}".into(),
        name => symbol(name, Mode::Math),
    }
}

fn accent(label: &str) -> &'static str {
    match label {
        "\\hat" | "\\widehat" | "\\^" => "^",
        "\\bar" | "\\=" => "\u{af}",
        "\\overline" => "\u{2015}",
        "\\tilde" | "\\widetilde" | "\\~" => "~",
        "\\vec" | "\\overrightarrow" => "\u{2192}",
        "\\overleftarrow" => "\u{2190}",
        "\\overleftrightarrow" => "\u{2194}",
        "\\dot" | "\\." => "\u{2d9}",
        "\\ddot" | "\\\"" => "\u{a8}",
        "\\check" | "\\v" => "\u{2c7}",
        "\\breve" | "\\u" => "\u{2d8}",
        "\\acute" | "\\'" => "\u{b4}",
        "\\grave" | "\\`" => "`",
        "\\mathring" | "\\r" => "\u{2da}",
        "\\overbrace" => "\u{23de}",
        "\\underbrace" => "\u{23df}",
        "\\underline" => "\u{2015}",
        "\\underrightarrow" => "\u{2192}",
        "\\underleftarrow" => "\u{2190}",
        _ => "",
    }
}

/// Whether a named function is applied to a following node of this kind.
fn takes_argument(node: &ParseNode) -> bool {
    use ParseNode as N;
    match node {
        N::SpacingNode { .. } | N::Kern { .. } => false,
        N::Atom { family, .. } => {
            !matches!(family, AtomFamily::Bin | AtomFamily::Rel | AtomFamily::Close | AtomFamily::Punct)
        }
        N::SupSub { base: Some(base), .. } => takes_argument(base),
        _ => true,
    }
}

fn is_function(node: &ParseNode) -> bool {
    match node {
        ParseNode::Op { symbol, limits, name, .. } => !symbol && !limits && name.is_some(),
        ParseNode::OperatorName { .. } => true,
        ParseNode::SupSub { base: Some(base), .. } => is_function(base),
        _ => false,
    }
}

struct Text(String);

impl Text {
    fn list(&mut self, nodes: &[ParseNode]) {
        for (index, node) in nodes.iter().enumerate() {
            self.node(node);
            if is_function(node) && nodes.get(index + 1).is_some_and(takes_argument) {
                self.0.push(APPLY);
            }
        }
    }

    fn optional(&mut self, node: &Option<Box<ParseNode>>) {
        if let Some(node) = node {
            self.node(node);
        }
    }

    fn proof(&mut self, tree: &ProofBranch) {
        tree.premises.iter().for_each(|branch| self.proof(branch));
        for label in [&tree.left_label, &tree.right_label].into_iter().flatten() {
            self.list(label);
        }
        self.list(&tree.conclusion);
    }

    fn node(&mut self, node: &ParseNode) {
        use ParseNode as N;
        match node {
            N::Atom { mode, text, .. }
            | N::MathOrd { mode, text, .. }
            | N::TextOrd { mode, text, .. }
            | N::OpToken { mode, text, .. }
            | N::AccentToken { mode, text, .. } => self.0.push_str(&symbol(text, *mode)),
            // Only written spaces have text; thin and wide ones are gaps.
            N::SpacingNode { text, .. } => {
                if matches!(text.as_str(), " " | "~" | "\\ " | "\\space" | "\\nobreakspace" | "\u{a0}") {
                    self.0.push('\u{a0}');
                }
            }
            N::OrdGroup { body, .. }
            | N::Color { body, .. }
            | N::Styling { body, .. }
            | N::Sizing { body, .. }
            | N::MClass { body, .. }
            | N::Href { body, .. }
            | N::HBox { body, .. }
            | N::Phantom { body, .. }
            | N::Pmb { body, .. }
            | N::Html { body, .. } => self.list(body),
            N::Text { body, .. } => {
                let mut inner = Text(String::new());
                inner.list(body);
                // Spaces inside a text are plain, those at its ends are not.
                let last = inner.0.trim_end_matches('\u{a0}').len();
                for (at, c) in inner.0.char_indices() {
                    let inside = c == '\u{a0}' && at < last && !inner.0[..at].trim_matches('\u{a0}').is_empty();
                    self.0.push(if inside { ' ' } else { c });
                }
            }
            N::HtmlMathMl { mathml, .. } => self.list(mathml),
            N::MathChoice { text, .. } => self.list(text),
            N::SupSub { base, sup, sub, .. } => {
                self.optional(base);
                self.optional(sub);
                match sup.as_deref().and_then(prime_count) {
                    Some(count) => self.0.push_str(&primes(count)),
                    None => self.optional(sup),
                }
            }
            N::GenFrac { numer, denom, left_delim, right_delim, .. } => {
                self.0.push_str(&delimiter(left_delim.as_deref().unwrap_or_default()));
                self.node(numer);
                self.node(denom);
                self.0.push_str(&delimiter(right_delim.as_deref().unwrap_or_default()));
            }
            N::Sqrt { body, index, .. } => {
                self.node(body);
                self.optional(index);
            }
            N::Accent { label, base, .. } | N::AccentUnder { label, base, .. } | N::HorizBrace { label, base, .. } => {
                self.node(base);
                self.0.push_str(accent(label));
            }
            N::Overline { body, .. } | N::Underline { body, .. } => {
                self.node(body);
                self.0.push_str(accent("\\overline"));
            }
            N::Op { name, body, symbol: single, .. } => {
                if let Some(name) = name {
                    let shown = if *single { symbol(name, Mode::Math) } else { name.trim_start_matches('\\').into() };
                    self.0.push_str(&shown);
                }
                self.list(body.as_deref().unwrap_or_default());
            }
            N::OperatorName { body, .. } => self.list(body),
            N::Font { body, .. }
            | N::VPhantom { body, .. }
            | N::Smash { body, .. }
            | N::Enclose { body, .. }
            | N::Lap { body, .. }
            | N::RaiseBox { body, .. }
            | N::VCenter { body, .. } => self.node(body),
            N::DelimSizing { delim, .. } | N::Middle { delim, .. } | N::LeftRightRight { delim, .. } => {
                self.0.push_str(&delimiter(delim));
            }
            N::LeftRight { body, left, right, .. } => {
                self.0.push_str(&delimiter(left));
                self.list(body);
                self.0.push_str(&delimiter(right));
            }
            N::Array { body, .. } => body.iter().flatten().for_each(|cell| self.node(cell)),
            N::Tag { body, tag, .. } => {
                self.0.push('(');
                self.list(tag);
                self.0.push(')');
                self.list(body);
            }
            N::Verb { body, .. } => self.0.push_str(body),
            N::Raw { string, .. } => self.0.push_str(string),
            N::XArrow { label, body, below, .. } => {
                let arrow = if label.contains("left") { '\u{2190}' } else { '\u{2192}' };
                self.0.push(arrow);
                self.optional(below);
                self.node(body);
            }
            N::CdLabel { label, .. } => self.node(label),
            N::CdLabelParent { fragment, .. } => self.node(fragment),
            N::CdArrow { label_above, label_below, .. } => {
                self.optional(label_above);
                self.optional(label_below);
            }
            N::ProofTree { tree, .. } => self.proof(tree),
            N::ColorToken { .. }
            | N::Size { .. }
            | N::Rule { .. }
            | N::Kern { .. }
            | N::Environment { .. }
            | N::Cr { .. }
            | N::Infix { .. }
            | N::Internal { .. }
            | N::Url { .. }
            | N::NoNumber { .. }
            | N::IncludeGraphics { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{aligned, mistaken, text};

    #[test]
    fn symbols_in_the_order_the_python_app_has_them() {
        for (tex, expected) in [
            (r"\text{2,6-d} \rightarrow x^2_i", "2,6-d→xi2"),
            (r"C(t) = \frac{\langle a | b \rangle}{-3}", "C(t)=⟨a|b⟩−3"),
            (r"\log_2(1+3)\approx2, \max x", "log2\u{2061}(1+3)≈2,maxx"),
            (r"\left(\frac{R}{\lambda_D}\right)^3 .", "(RλD)3."),
            (r"\begin{cases} a\\ b \end{cases}\, \hat{A}", "{abA^"),
            (r"0.60\text{ g}", "0.60\u{a0}g"),
            (r"\text{time_weight} = E\[x\]", "time_weight=E[x]"),
            (r"\text{ kWh per kg}, A''", "\u{a0}kWh per kg,A″"),
            ("HOME/.x\" -p \\foo \\.", "HOME/.x\"−p\\foo\\."),
            ("{FILE#", "\\({FILE#\\)"),
        ] {
            assert_eq!(text(tex, false), expected, "{tex}");
        }
    }

    #[test]
    fn scripts_and_prices_are_not_formulas() {
        for code in [
            r#"(date "+%F")\necho ""#, "WORKDIR/page-", "{name}.log", "DS DI=", r"track\t", "TMP && rm -f ", "PATH:",
            "540 billion** in foregone output (in 2024", "file_path' is corrupt with error '", "ID -like *x ",
        ] {
            assert!(mistaken(code, false), "{code}");
        }
        for formula in [
            "x", "P_{LLM}(x)", "C_L/C_D", "F_{aero}(s,t)", "E=mc^2", "dx/dt", "P(spam | email)", "[0,1)", "f' g'",
            r"\text{time_weight} = E\[x\]", r"\\frac{a}{b} \\cdot \\text{cost}", "SOC > SOC_{reserve}", "((a+b)c)^2",
        ] {
            assert!(!mistaken(formula, false), "{formula}");
        }
        assert!(mistaken(r"\nope{x}", true) && !mistaken("x_ab =", true));
    }

    #[test]
    fn code_keeps_its_place_in_the_document_text() {
        let code = "HOME/.x\" -p \\foo \\% {a_b}''\n% gone";
        let text = text(code, false);
        let places = aligned(code, &text);
        assert_eq!(places.iter().map(|(c, _)| *c).collect::<String>(), code);
        let parts: String = places.iter().map(|(_, r)| &text[r.clone()]).collect();
        assert_eq!(parts, text);
        let at = |c: char| &text[places.iter().find(|p| p.0 == c).unwrap().1.clone()];
        assert_eq!((at('-'), at('p'), at('%'), at('{'), at(' '), at('g')), ("\u{2212}", "p", "%", "", "", ""));
        // The text of what can be drawn as a formula has other characters.
        let places = aligned("a b - c", "ab\u{2212}c");
        assert_eq!(places.iter().map(|(_, r)| r.len()).collect::<Vec<_>>(), [1, 0, 1, 0, 3, 0, 1]);
        assert_eq!(aligned("{x#", "\\({x#\\)")[0], ('{', 2..3));
    }
}
