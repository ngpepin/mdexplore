//! Native query parser and proximity matcher.
use regex::{Regex, RegexBuilder};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Term(pub String, pub bool);
#[derive(Clone, Debug, PartialEq)]
enum Token {
    Term(Term),
    And,
    Or,
    Not,
    Near,
    Open,
    Close,
    Comma,
}
#[derive(Clone, Debug)]
enum Expr {
    Term(Term),
    And(Vec<Expr>),
    Or(Vec<Expr>),
    Not(Box<Expr>),
    Near(Vec<Term>),
}

fn tokenize(query: &str) -> Vec<Token> {
    let mut chars = query.chars().peekable();
    let mut out = Vec::new();
    while let Some(c) = chars.next() {
        if c.is_whitespace() {
            continue;
        }
        out.push(match c {
            '(' => Token::Open,
            ')' => Token::Close,
            ',' => Token::Comma,
            '\'' | '"' => {
                let mut value = String::new();
                while let Some(next) = chars.next() {
                    if next == c {
                        break;
                    }
                    if next == '\\' && chars.peek().is_some_and(|v| *v == c || *v == '\\') {
                        value.push(chars.next().unwrap());
                    } else {
                        value.push(next);
                    }
                }
                Token::Term(Term(value, c == '\''))
            }
            _ => {
                let mut word = String::from(c);
                while chars
                    .peek()
                    .is_some_and(|v| !v.is_whitespace() && !"(),".contains(*v))
                {
                    word.push(chars.next().unwrap());
                }
                match word.to_ascii_uppercase().as_str() {
                    "AND" => Token::And,
                    "OR" => Token::Or,
                    "NOT" => Token::Not,
                    "NEAR" | "CLOSE" => Token::Near,
                    _ => Token::Term(Term(word, false)),
                }
            }
        });
    }
    out
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}
impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }
    fn take(&mut self) -> Option<Token> {
        let t = self.peek()?.clone();
        self.pos += 1;
        Some(t)
    }
    fn eat(&mut self, t: &Token) -> bool {
        if self.peek() == Some(t) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn starts(&self) -> bool {
        matches!(
            self.peek(),
            Some(Token::Term(_) | Token::Open | Token::Near | Token::Not)
        ) || (matches!(self.peek(), Some(Token::And | Token::Or))
            && self.tokens.get(self.pos + 1) == Some(&Token::Open))
    }
    fn expression(&mut self, implicit: bool) -> Result<Expr, ()> {
        let mut parts = vec![self.and(implicit)?];
        while self.eat(&Token::Or) {
            parts.push(self.and(implicit)?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Expr::Or(parts)
        })
    }
    fn and(&mut self, implicit: bool) -> Result<Expr, ()> {
        let mut parts = vec![self.primary()?];
        while self.eat(&Token::And) || (implicit && self.starts()) {
            parts.push(self.primary()?);
        }
        Ok(if parts.len() == 1 {
            parts.remove(0)
        } else {
            Expr::And(parts)
        })
    }
    fn primary(&mut self) -> Result<Expr, ()> {
        match self.take().ok_or(())? {
            Token::Term(t) => Ok(Expr::Term(t)),
            Token::Not => Ok(Expr::Not(Box::new(self.primary()?))),
            Token::Open => {
                let e = self.expression(true)?;
                if !self.eat(&Token::Close) {
                    return Err(());
                }
                Ok(e)
            }
            op @ (Token::And | Token::Or | Token::Near) => {
                if !self.eat(&Token::Open) {
                    return Err(());
                }
                let mut expressions = Vec::new();
                let mut terms = Vec::new();
                loop {
                    if self.eat(&Token::Close) {
                        break;
                    }
                    if self.eat(&Token::Comma) {
                        continue;
                    }
                    if op == Token::Near {
                        match self.take() {
                            Some(Token::Term(t)) if !t.0.trim().is_empty() => terms.push(t),
                            _ => return Err(()),
                        }
                    } else {
                        expressions.push(self.expression(false)?);
                    }
                }
                if op == Token::Near {
                    if terms.len() < 2 {
                        return Err(());
                    }
                    Ok(Expr::Near(terms))
                } else if expressions.is_empty() {
                    Err(())
                } else if op == Token::And {
                    Ok(Expr::And(expressions))
                } else {
                    Ok(Expr::Or(expressions))
                }
            }
            _ => Err(()),
        }
    }
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
impl Term {
    pub fn ranges(&self, text: &str, near: bool) -> Vec<(usize, usize)> {
        if self.0.is_empty() {
            return Vec::new();
        }
        let left = self.0.starts_with(' ') && !self.0.starts_with("  ");
        let right = self.0.ends_with(' ') && !self.0.ends_with("  ");
        let core = if left { &self.0[1..] } else { &self.0 };
        let core = if right {
            core.strip_suffix(' ').unwrap_or(core)
        } else {
            core
        };
        if core.is_empty() {
            return Vec::new();
        }
        let whole = near && core.chars().all(word) && !left && !right;
        let re = RegexBuilder::new(&regex::escape(core))
            .case_insensitive(!self.1)
            .build()
            .unwrap();
        re.find_iter(text)
            .filter(|m| {
                (!(left || whole) || !text[..m.start()].chars().next_back().is_some_and(word))
                    && (!(right || whole) || !text[m.end()..].chars().next().is_some_and(word))
            })
            .map(|m| (m.start(), m.end()))
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Occ {
    start: usize,
    end: usize,
    first: usize,
    last: usize,
}

pub fn near_windows(text: &str, terms: &[Term], gap: usize) -> Vec<(usize, usize)> {
    if terms.len() < 2 {
        return Vec::new();
    }
    let words: Vec<_> = Regex::new(r"\S+")
        .unwrap()
        .find_iter(text)
        .map(|m| m.start())
        .collect();
    let lists: Vec<Vec<Occ>> = terms
        .iter()
        .map(|term| {
            term.ranges(text, true)
                .into_iter()
                .filter_map(|(start, end)| {
                    let first = words.partition_point(|p| *p <= start).checked_sub(1)?;
                    let last = words
                        .partition_point(|p| *p < end)
                        .saturating_sub(1)
                        .max(first);
                    Some(Occ {
                        start,
                        end,
                        first,
                        last,
                    })
                })
                .collect()
        })
        .collect();
    if lists.iter().any(Vec::is_empty) {
        return Vec::new();
    }
    let mut anchors: Vec<_> = lists.iter().flatten().map(|o| o.start).collect();
    anchors.sort_unstable();
    anchors.dedup();
    let mut windows = Vec::new();
    let mut cursor = 0;
    for anchor in anchors {
        if anchor < cursor {
            continue;
        }
        let first = words.partition_point(|p| *p <= anchor).saturating_sub(1);
        let mut candidates: Vec<Vec<Occ>> = lists
            .iter()
            .map(|list| {
                let index = list.partition_point(|o| o.start < anchor);
                list[index..]
                    .iter()
                    .copied()
                    .take_while(|o| o.first <= first.saturating_add(gap))
                    .filter(|o| o.last <= first.saturating_add(gap))
                    .collect()
            })
            .collect();
        candidates.sort_by_key(Vec::len);
        if candidates.iter().any(Vec::is_empty) {
            continue;
        }
        fn assign(
            lists: &[Vec<Occ>],
            idx: usize,
            anchor: usize,
            used: &mut HashSet<usize>,
            end: usize,
            last: usize,
            best: &mut Option<(usize, usize)>,
        ) {
            if idx == lists.len() {
                if used.contains(&anchor) && best.is_none_or(|b| (last, end) < b) {
                    *best = Some((last, end));
                }
                return;
            }
            for o in &lists[idx] {
                let next = (last.max(o.last), end.max(o.end));
                if best.is_some_and(|b| next >= b) || !used.insert(o.start) {
                    continue;
                }
                assign(lists, idx + 1, anchor, used, next.1, next.0, best);
                used.remove(&o.start);
            }
        }
        let mut best = None;
        assign(
            &candidates,
            0,
            anchor,
            &mut HashSet::new(),
            anchor,
            first,
            &mut best,
        );
        if let Some((_, end)) = best {
            windows.push((anchor, end));
            cursor = end;
        }
    }
    windows
}

pub struct Query {
    expression: Expr,
    pub terms: Vec<Term>,
    groups: Vec<Vec<Term>>,
    gap: usize,
}
impl Query {
    pub fn highlight_ranges(&self, text: &str) -> Vec<std::ops::Range<usize>> {
        let mut ranges: Vec<_> = self
            .terms
            .iter()
            .flat_map(|t| t.ranges(text, false))
            .collect();
        ranges.sort_unstable();
        let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
        for (start, end) in ranges {
            if let Some(last) = merged.last_mut().filter(|r| start <= r.end) {
                last.end = last.end.max(end);
            } else {
                merged.push(start..end);
            }
        }
        merged
    }
    pub fn new(source: &str, gap: usize) -> Self {
        let tokens = tokenize(source);
        let mut seen = HashSet::new();
        let terms: Vec<_> = tokens
            .iter()
            .filter_map(|t| match t {
                Token::Term(t) if !t.0.trim().is_empty() => Some(t.clone()),
                _ => None,
            })
            .filter(|t| seen.insert((if t.1 { t.0.clone() } else { t.0.to_lowercase() }, t.1)))
            .collect();
        let mut parser = Parser { tokens, pos: 0 };
        let expression = match parser.expression(true) {
            Ok(e) if parser.pos == parser.tokens.len() => e,
            _ => Expr::And(terms.iter().cloned().map(Expr::Term).collect()),
        };
        fn groups(e: &Expr, out: &mut Vec<Vec<Term>>) {
            match e {
                Expr::Near(t) => out.push(t.clone()),
                Expr::And(v) | Expr::Or(v) => v.iter().for_each(|e| groups(e, out)),
                Expr::Not(e) => groups(e, out),
                _ => {}
            }
        }
        let mut near = Vec::new();
        groups(&expression, &mut near);
        Self {
            expression,
            terms,
            groups: near,
            gap,
        }
    }
    pub fn evaluate(&self, name: &str, source: &str) -> Option<usize> {
        let mask = Regex::new(r"(?i)data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=_\r\n-]+").unwrap();
        let content = mask.replace_all(source, " ");
        let joined = format!("{name}\n{content}");
        fn eval(e: &Expr, name: &str, body: &str, joined: &str, gap: usize) -> bool {
            match e {
                Expr::Term(t) => {
                    !t.ranges(name, false).is_empty() || !t.ranges(body, false).is_empty()
                }
                Expr::And(v) => v.iter().all(|e| eval(e, name, body, joined, gap)),
                Expr::Or(v) => v.iter().any(|e| eval(e, name, body, joined, gap)),
                Expr::Not(e) => !eval(e, name, body, joined, gap),
                Expr::Near(t) => !near_windows(joined, t, gap).is_empty(),
            }
        }
        if !eval(&self.expression, name, &content, &joined, self.gap) {
            return None;
        }
        Some(if self.groups.is_empty() {
            self.terms
                .iter()
                .map(|t| t.ranges(&joined, false).len())
                .sum()
        } else {
            self.groups
                .iter()
                .map(|g| near_windows(&joined, g, self.gap).len())
                .sum()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boolean_and_quotes() {
        assert_eq!(
            Query::new("AND(OR(alpha beta), 'Gamma', NOT delta)", 50)
                .evaluate("a.md", "ALPHA Gamma"),
            Some(2)
        );
        assert_eq!(Query::new("'Gamma'", 50).evaluate("a.md", "gamma"), None);
    }
    #[test]
    fn variadic_near() {
        assert_eq!(
            Query::new("NEAR(a b c d e f)", 50).evaluate("", "a b c d e f a b c d e f"),
            Some(2)
        );
        assert_eq!(Query::new("NEAR(a a)", 50).evaluate("", "a"), None);
        assert_eq!(
            Query::new("CLOSE(cat dog)", 50).evaluate("", "catalog dog"),
            None
        );
    }
    #[test]
    fn boundary_and_data() {
        assert_eq!(Query::new("'Nico '", 50).evaluate("", "Nico."), Some(1));
        assert_eq!(
            Query::new("secret", 50).evaluate("", "data:image/png;base64,secret"),
            None
        );
    }
}
