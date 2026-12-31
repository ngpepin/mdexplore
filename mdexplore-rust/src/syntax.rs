//! Code colouring: maps Sublime-style scopes onto the small set of token
//! classes the preview themes define.
use regex::Regex;
use std::{ops::Range, str::FromStr, sync::LazyLock};
use syntect::{
    parsing::{ParseState, Scope, ScopeStack, SyntaxReference, SyntaxSet},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Token {
    Comment,
    Keyword,
    Name,
    Text,
    Escape,
    Number,
    Function,
    Class,
    Builtin,
    Attribute,
    Tag,
    Decorator,
    Constant,
    Operator,
    Punctuation,
}

static SYNTAXES: LazyLock<SyntaxSet> = LazyLock::new(two_face::syntax::extra_newlines);

/// Most specific rule first; the first match on the innermost scope wins.
static RULES: LazyLock<Vec<(Scope, Token)>> = LazyLock::new(|| {
    [
        ("comment.block.documentation.python", Token::Text),
        ("storage.type.string", Token::Text),
        ("punctuation.section.interpolation", Token::Escape),
        ("punctuation.separator.annotation.return", Token::Operator),
        ("comment", Token::Comment),
        ("punctuation.definition.comment", Token::Comment),
        ("constant.character.escape", Token::Escape),
        ("constant.other.placeholder", Token::Escape),
        ("punctuation.definition.string", Token::Text),
        ("string", Token::Text),
        ("constant.numeric", Token::Number),
        ("constant.language", Token::Keyword),
        ("constant", Token::Constant),
        ("variable.annotation", Token::Decorator),
        ("punctuation.definition.annotation", Token::Decorator),
        ("meta.annotation", Token::Decorator),
        ("entity.name.function.decorator", Token::Decorator),
        ("support.function", Token::Builtin),
        ("support.type", Token::Builtin),
        ("support.class", Token::Builtin),
        ("support.constant", Token::Builtin),
        ("entity.name.tag", Token::Tag),
        ("entity.other.attribute-name", Token::Attribute),
        ("entity.name.function", Token::Function),
        ("variable.function", Token::Function),
        ("entity.name", Token::Class),
        ("entity.other.inherited-class", Token::Class),
        ("keyword.operator.word", Token::Operator),
        ("keyword.operator", Token::Operator),
        ("keyword", Token::Keyword),
        ("storage", Token::Keyword),
        ("variable.language", Token::Builtin),
        ("variable", Token::Name),
        ("punctuation", Token::Punctuation),
        ("source", Token::Name),
    ]
    .into_iter()
    .filter_map(|(scope, token)| Some((Scope::new(scope).ok()?, token)))
    .collect()
});

static INHERITS: LazyLock<Vec<Scope>> = LazyLock::new(|| {
    ["punctuation.separator.decimal", "punctuation.definition.string", "punctuation.definition.comment"]
        .into_iter()
        .filter_map(|scope| Scope::new(scope).ok())
        .collect()
});

fn classify(stack: &ScopeStack) -> Option<Token> {
    stack.as_slice().iter().rev().find_map(|scope| {
        // Quotes, comment markers and decimal points take their parent's class.
        if INHERITS.iter().any(|rule| rule.is_prefix_of(*scope)) {
            return None;
        }
        RULES.iter().find(|(rule, _)| rule.is_prefix_of(*scope)).map(|(_, token)| *token)
    })
}

macro_rules! patterns {
    ($name:ident: $($pattern:expr),+ $(,)?) => {
        static $name: LazyLock<Vec<Regex>> =
            LazyLock::new(|| [$($pattern),+].iter().map(|p| Regex::new(p).expect("valid pattern")).collect());
    };
}

patterns!(STRONG:
    r"(?m)^\s*(?:def|class|async\s+def|from\s+\S+\s+import|import\s+\S+)",
    r"(?m)^\s*(?:const|let|var|function|export|interface|type)\b",
    r"(?m)^\s*(?:package\s+main|func\s+\w+|fn\s+\w+|use\s+std::)",
    r"(?m)^\s*(?:public|private|protected|static)\s+(?:class|void|int|string|bool)\b",
    r#"(?m)^\s*#\s*include\s*[<"]"#,
    r"(?mi)^\s*(?:select\b.+\bfrom\b|insert\s+into\b|update\b.+\bset\b|create\s+table\b)",
    r"(?m)^\s*#!\s*/.*(?:python|bash|sh|zsh|ruby|perl|node)\b",
);
patterns!(WEAK:
    r"=>|::|:=|===|!==|\b(?:None|True|False|null|true|false)\b",
    r"(?m)^\s*(?:if|for|while|switch|catch)\s*\([^\n]*\)",
    r"(?m)[;{}]\s*(?://.*)?$",
    r"(?m)^\s*</?[A-Za-z][^>]*>\s*$",
    r"(?m)^\s*[A-Za-z_$][\w$]*\s*=\s*[^=]",
);
patterns!(DETECT:
    r"(?m)^\s*(?:def|class|async\s+def|from\s+\S+\s+import|import\s+\S+)\b",
    r"(?m)^(?:\s*#!\s*/.*(?:bash|sh|zsh)\b|\s*(?:for|while)\b.*;\s*do\s*$|\s*(?:fi|done)\s*$)",
    r"(?m)^\s*(?:const|let|var|function|export)\b|=>|\bconsole\.log\s*\(",
    r"(?m)^\s*(?:interface|type)\s+[A-Za-z_$]|:\s*(?:string|number|boolean)\b",
    r"(?m)^\s*(?:fn\s+\w+|use\s+std::|let\s+mut\b)",
    r"(?m)^\s*(?:package\s+main|func\s+\w+\s*\()",
    r"(?m)^\s*(?:public\s+static\s+void\s+main|public\s+class\s+\w+)",
    r#"(?m)^\s*#\s*include\s*[<"]|\bstd::\w+"#,
    r"(?mi)^\s*(?:select\b.+\bfrom\b|insert\s+into\b|update\b.+\bset\b|create\s+table\b)",
    r"(?is)^\s*(?:<!doctype\s+html\b|<html\b|<div\b|<section\b|<article\b)",
);
const DETECTED: [&str; 10] =
    ["python", "bash", "javascript", "typescript", "rust", "go", "java", "cpp", "sql", "html"];

fn signal_score(code: &str) -> u32 {
    let text = code.trim();
    if text.chars().count() < 8 {
        return 0;
    }
    let strong = STRONG.iter().filter(|p| p.is_match(text)).count() as u32 * 4;
    let weak: u32 = WEAK.iter().zip([2, 2, 2, 2, 1]).filter(|(p, _)| p.is_match(text)).map(|(_, s)| s).sum();
    strong + weak
}

/// Language of an unlabelled block, only when it confidently looks like code.
pub fn detect(code: &str) -> Option<&'static str> {
    if signal_score(code) < 3 {
        return None;
    }
    let text = code.trim();
    if serde_json::from_str::<serde_json::Value>(text).is_ok_and(|v| v.is_object() || v.is_array()) {
        return Some("json");
    }
    DETECT.iter().position(|p| p.is_match(text)).map(|i| DETECTED[i])
}

fn find(language: &str) -> Option<&'static SyntaxReference> {
    let name = match language {
        "text" | "txt" | "plain" | "plaintext" | "none" => return None,
        "shell" | "sh" | "zsh" | "console" | "shell-session" => "bash",
        "golang" => "go",
        "c++" | "cxx" | "hpp" => "cpp",
        "c#" | "csharp" => "cs",
        "py" | "python3" => "python",
        "js" | "jsx" | "node" => "javascript",
        "ts" => "typescript",
        "yml" => "yaml",
        "ps1" | "pwsh" => "powershell",
        "docker" => "dockerfile",
        "make" => "makefile",
        "tf" | "hcl" => "terraform",
        "jsonc" | "json5" => "json",
        other => other,
    };
    SYNTAXES.find_syntax_by_token(name)
}

/// The bundled PowerShell grammar needs a regex engine written in C, so this
/// small scanner stands in for it.
fn powershell(code: &str) -> Vec<(Range<usize>, Token)> {
    static LEXER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?is)(?P<comment><#.*?#>|#[^\n]*)",
            r#"|(?P<text>@"\r?\n.*?\n"@|@'\r?\n.*?\n'@|"(?:[^"`]|`.|"")*"|'(?:[^']|'')*')"#,
            r"|(?P<name>\$(?:\{[^}]*\}|[\w:]+|[$?^_]))",
            r"|(?P<class>\[[a-z][\w.]*(?:\[\])?\])",
            r"|(?P<number>\b(?:0x[0-9a-f]+|\d+(?:\.\d+)?)(?:[kmgtp]b)?\b)",
            r"|(?P<function>\b[a-z]+-[a-z]\w*\b)",
            r"|(?P<keyword>\b(?:begin|break|catch|class|continue|data|do|dynamicparam|else|elseif|end|enum|exit|filter|finally|for|foreach|from|function|hidden|if|in|param|process|return|static|switch|throw|trap|try|until|using|while)\b)",
            r"|(?P<operator>-[a-z]+\b|[=+*/%|&!<>-]+)",
            r"|(?P<punctuation>[(){}\[\];,.]+)",
        ))
        .expect("valid pattern")
    });
    const GROUPS: [(&str, Token); 9] = [
        ("comment", Token::Comment),
        ("text", Token::Text),
        ("name", Token::Name),
        ("class", Token::Class),
        ("number", Token::Number),
        ("function", Token::Function),
        ("keyword", Token::Keyword),
        ("operator", Token::Operator),
        ("punctuation", Token::Punctuation),
    ];
    LEXER
        .captures_iter(code)
        .filter_map(|c| GROUPS.iter().find_map(|(name, token)| Some((c.name(name)?.range(), *token))))
        .collect()
}

/// Coloured spans of a code block, or `None` to leave it plain.
pub fn highlight(language: Option<&str>, code: &str) -> Option<Vec<(Range<usize>, Token)>> {
    /// Colouring cost grows with size; very large blocks stay readable without it.
    const LIMIT: usize = 400_000;
    if code.len() > LIMIT {
        return None;
    }
    if matches!(language, Some("powershell" | "ps1" | "pwsh")) {
        return Some(powershell(code));
    }
    let syntax = match language {
        Some(name) => find(name)?,
        None => find(detect(code)?)?,
    };
    let mut state = ParseState::new(syntax);
    let mut stack = ScopeStack::from_str("").ok()?;
    let mut spans: Vec<(Range<usize>, Token)> = Vec::new();
    let mut base = 0;
    for line in code.split_inclusive('\n') {
        // A pathological line would dominate the cost of the whole document.
        let ops = if line.len() > 20_000 { Vec::new() } else { state.parse_line(line, &SYNTAXES).ok()? };
        let mut at = 0;
        let mut push = |range: Range<usize>, stack: &ScopeStack| {
            if range.start >= range.end || line[range.clone()].trim().is_empty() {
                return;
            }
            if let Some(token) = classify(stack) {
                let range = base + range.start..base + range.end;
                match spans.last_mut() {
                    Some((last, kind)) if *kind == token && last.end == range.start => last.end = range.end,
                    _ => spans.push((range, token)),
                }
            }
        };
        for (offset, op) in ops {
            push(at..offset, &stack);
            at = offset;
            stack.apply(&op).ok()?;
        }
        push(at..line.len(), &stack);
        base += line.len();
    }
    Some(spans)
}

/// Names of languages whose line indentation the Python app's colouring keeps
/// apart from the line end before it.
const INDENT_APART: &str = "actionscript as as3 apacheconf apache arduino asm nasm gas bash sh zsh ksh shell openrc \
    console shell-session c h cfg ini dosini clojure clj cmake cobol coffeescript coffee cpp c++ cs csharp c# css \
    cypher d dart debcontrol debsources sources.list delphi pascal desktop diff udiff django jinja docker dockerfile \
    dot graphviz elixir ex elm email emacs-lisp elisp erb erlang erl fortran f90 fsharp f# gdscript gherkin cucumber \
    glsl go golang gradle graphql groovy handlebars haskell hs haxe hcl hlsl http java javascript js jinja2 json json5 \
    json-ld jsonld jsonnet jsx julia jl kotlin less lisp common-lisp lua make makefile mf bsdmake matlab meson mime \
    mysql nginx nim nsis objc obj-c objective-c objectivec perl pl php pkgconfig plpgsql postgres postgresql psql \
    properties proto protobuf puppet pug pycon pytb qbasic basic r racket react rego robotframework ruby rb rust rs \
    sass scala scheme scm scss sed smali solidity sparql sql sqlite3 squid stylus svelte swift systemd systemverilog \
    sv tcl terraform tf toml ts tsx tsql twig typescript typst vala vb.net vbnet vbscript verilog v vhdl wgsl xml \
    xslt yaml yang zig";
/// Languages that keep them together, except inside strings and comments.
const INDENT_JOINED: &str = "ada autohotkey ahk autoit awk gawk bazel starlark csh tcsh cython pyx fish latex tex \
    markdown md nix numpy ocaml octave powershell pwsh posh ps1 psm1 prolog py python py2 python2 py3 python3 pyi \
    raku restructuredtext rst rest sage scdoc vim webidl wikitext";

fn listed(names: &str, name: &str) -> bool {
    names.split_ascii_whitespace().any(|n| n == name)
}

/// Line ends in a code block that are text nodes of their own in the Python
/// app. White space next to one counts towards saved highlight offsets; white
/// space joined to a line end does not.
pub fn node_breaks(language: Option<&str>, code: &str, spans: Option<&[(Range<usize>, Token)]>) -> Vec<usize> {
    let Some(language) = language.or_else(|| detect(code)) else { return Vec::new() };
    let ends = code.match_indices('\n').map(|(at, _)| at);
    if listed(INDENT_APART, language) {
        return ends.collect();
    }
    let bytes = code.as_bytes();
    match language {
        "batch" | "bat" | "dosbatch" => ends.filter(|at| *at > 0 && bytes[at - 1] == b'^').collect(),
        "html" | "vue" => {
            // Text between tags is joined; tags, scripts and styles are not.
            static PARTS: LazyLock<Regex> = LazyLock::new(|| {
                Regex::new(r"(?is)<script\b.*?</script\s*>|<style\b.*?</style\s*>|<!--.*?-->|<[^>]*>").expect("valid pattern")
            });
            let parts: Vec<Range<usize>> = PARTS.find_iter(code).map(|m| m.range()).collect();
            within(ends, &parts)
        }
        _ if listed(INDENT_JOINED, language) => {
            let long = |token: &Token| matches!(token, Token::Text | Token::Comment);
            let spans = spans.unwrap_or_default().iter().filter(|(_, token)| long(token));
            within(ends, &spans.map(|(range, _)| range.clone()).collect::<Vec<_>>())
        }
        _ => Vec::new(),
    }
}

/// The positions strictly inside one of the ascending ranges.
fn within(positions: impl Iterator<Item = usize>, ranges: &[Range<usize>]) -> Vec<usize> {
    positions
        .filter(|at| {
            let next = ranges.partition_point(|range| range.start <= *at);
            next.checked_sub(1).is_some_and(|n| at + 1 < ranges[n].end)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(language: Option<&str>, code: &str) -> Vec<(String, Token)> {
        highlight(language, code)
            .unwrap()
            .into_iter()
            .map(|(range, token)| (code[range].trim().to_owned(), token))
            .collect()
    }

    #[test]
    fn labelled_code_is_classified() {
        let out = kinds(Some("python"), "# note\ndef area(r):\n    return 3.14 * r\n");
        assert!(out.contains(&("# note".into(), Token::Comment)));
        assert!(out.contains(&("area".into(), Token::Function)));
        assert!(out.contains(&("return".into(), Token::Keyword)));
        assert!(out.contains(&("3.14".into(), Token::Number)));
        assert!(out.contains(&("(".into(), Token::Punctuation)));
        let out = kinds(Some("sh"), "echo 'a b' # c\n");
        assert!(out.contains(&("'a b'".into(), Token::Text)));
        assert!(out.contains(&("# c".into(), Token::Comment)));
        let out = kinds(Some("powershell"), "Get-Item $x | Where-Object { $_.Name -eq 'a' } # c");
        assert!(out.contains(&("Get-Item".into(), Token::Function)));
        assert!(out.contains(&("$_".into(), Token::Name)));
        assert!(out.contains(&("-eq".into(), Token::Operator)));
        assert!(highlight(Some("text"), "def x(): pass").is_none());
        assert!(highlight(Some("no-such-language"), "x").is_none());
    }

    #[test]
    fn line_ends_that_stand_alone() {
        let breaks = |language, code: &str| node_breaks(language, code, highlight(language, code).as_deref());
        assert_eq!(breaks(Some("yaml"), "a:\n  b: 1\n"), [2, 9]);
        assert_eq!(breaks(Some("python"), "if x:\n    y = 1\n"), Vec::<usize>::new());
        assert_eq!(breaks(Some("python"), "s = \"\"\"a\n  b\n\"\"\"\nt = 1\n"), [8, 12]);
        assert_eq!(breaks(Some("html"), "<p>\n  a\n</p>\n<script>\n  b()\n</script>\n"), [21, 27]);
        assert_eq!(breaks(Some("no-such-language"), "a\n  b"), Vec::<usize>::new());
        assert_eq!(breaks(None, "just\n  some text"), Vec::<usize>::new());
    }

    #[test]
    fn prose_is_not_coloured() {
        assert_eq!(detect("Just a paragraph of plain prose, nothing else."), None);
        assert_eq!(detect("{\"a\": [1, 2], \"b\": true}"), Some("json"));
        assert_eq!(detect("import os\nprint(os.name)\nx = None"), Some("python"));
        assert_eq!(detect("fn main() {\n    let x = 1;\n}"), Some("javascript"));
    }

    #[test]
    fn common_labels_resolve() {
        for name in ["bash", "sh", "json", "yaml", "yml", "toml", "rust", "typescript", "sql", "html", "css", "dockerfile", "ini", "xml", "c", "cpp", "java", "diff", "makefile"] {
            assert!(find(name).is_some(), "{name}");
        }
    }
}
