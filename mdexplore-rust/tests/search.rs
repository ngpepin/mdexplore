//! Vectors of test_search_query_module.py and test_search_query_syntax.py.
use mdexplore_rust::search::{Query, strip_inline_image_data_uris};
use std::time::{Duration, Instant};

const GAP: usize = 50;

fn terms(query: &str) -> Vec<(String, bool)> {
    let terms = Query::new(query, GAP).terms();
    terms.into_iter().map(|t| (t.text, t.case_sensitive)).collect()
}

fn groups(query: &str) -> Vec<Vec<(String, bool)>> {
    let groups = Query::new(query, GAP).near_groups();
    let pairs = |group: Vec<mdexplore_rust::search::Term>| {
        group.into_iter().map(|t| (t.text, t.case_sensitive)).collect()
    };
    groups.into_iter().map(pairs).collect()
}

fn owned(pairs: &[(&str, bool)]) -> Vec<(String, bool)> {
    pairs.iter().map(|(text, case)| ((*text).to_owned(), *case)).collect()
}

fn matches(query: &str, name: &str, content: &str) -> bool {
    Query::new(query, GAP).matches(name, content)
}

fn count(query: &str, name: &str, content: &str) -> usize {
    Query::new(query, GAP).hit_count(name, content)
}

/// Check the documents that must match and those that must not.
fn check(query: &str, yes: &[&str], no: &[&str]) {
    for text in yes {
        assert!(matches(query, "example", text), "{query} should match {text:?}");
    }
    for text in no {
        assert!(!matches(query, "example", text), "{query} should not match {text:?}");
    }
}

#[test]
fn quotes_choose_case_and_keep_escapes() {
    // Terms come longest first.
    assert_eq!(
        terms(r#"alpha 'Beta Gamma' "Delta Epsilon" 'it\'s fine'"#),
        owned(&[
            ("Delta Epsilon", false),
            ("Beta Gamma", true),
            ("it's fine", true),
            ("alpha", false),
        ])
    );
    assert_eq!(terms(r#""Program Director's RAG""#), owned(&[("Program Director's RAG", false)]));
    assert_eq!(terms("'Program Director"), owned(&[("Program Director", true)]));
}

#[test]
fn near_and_its_old_name_close() {
    assert_eq!(
        groups("NEAR(alpha,beta) CLOSE(gamma,delta)"),
        [
            owned(&[("alpha", false), ("beta", false)]),
            owned(&[("gamma", false), ("delta", false)]),
        ]
    );
    check("CLOSE(alpha,beta)", &["alpha goes with beta"], &["alpha only"]);
}

#[test]
fn terms_are_unique_and_keep_trailing_space() {
    assert_eq!(
        terms(r#"'The ' "alpha beta" alpha ALPHA"#),
        owned(&[("alpha beta", false), ("alpha", false), ("The ", true)])
    );
    assert_eq!(terms("'The '"), owned(&[("The ", true)]));
    assert_eq!(
        groups(r#"NEAR('The ' "quick brown")"#),
        [owned(&[("The ", true), ("quick brown", false)])]
    );
}

#[test]
fn single_space_is_a_boundary_and_double_space_is_literal() {
    check(
        "'Nico '",
        &["Nico.", "Nico)", "Nico\n", "his name is Nico; which is a nickname", "his name is Nico\n"],
        &["Nicolai"],
    );
    check("' Nico '", &["\nNico\n", "His name is Nico."], &["Nicolas"]);
    check("'  Nico'", &["  Nico", "  Nico appears"], &["\nNico", "\nNico appears"]);
    check("'Nico  '", &["Nico  appears"], &["Nico. appears"]);
    check("'The '", &["The quick brown fox"], &["There is no trailing separator"]);
    check("\"The \"", &["the quick brown fox"], &["There is no trailing separator"]);
}

#[test]
fn quoted_phrases() {
    check("'Program Director RAG'", &["Program Director RAG"], &["program director rag"]);
    check(
        "\"Program Director RAG\"",
        &["PROGRAM DIRECTOR RAG", "program director rag"],
        &[],
    );
    check(
        "\"Program Director's RAG\"",
        &["program director's rag", "PROGRAM DIRECTOR'S RAG"],
        &[],
    );
}

#[test]
fn malformed_query_falls_back_to_its_terms() {
    check("alpha OR", &["alpha appears here"], &["beta appears here"]);
}

#[test]
fn near_window_covers_whole_terms() {
    let content = "Exact Case and other phrase appear here.\n\
                   Program Director's RAG pipeline.\nJoe met Anne Smith yesterday.\n";
    for (query, expected) in [
        (r#"NEAR("other phrase" "Exact Case")"#, "Exact Case and other phrase"),
        (r#"NEAR("Program Director's RAG" pipeline)"#, "Program Director's RAG pipeline"),
        (r#"NEAR(Joe "Anne Smith")"#, "Joe met Anne Smith"),
    ] {
        let query = Query::new(query, GAP);
        let windows = query.near_windows(content);
        assert_eq!(windows.len(), 1);
        assert_eq!(&content[windows[0].clone()], expected);
        assert_eq!(query.highlight_ranges(content).len(), 2);
    }
}

#[test]
fn near_conditions() {
    check(
        "NEAR(' Nico ', pepin)",
        &["Nico.\nThis is close to pepin"],
        &["Nicolas\nThis is close to pepin"],
    );
    check(
        r#"NEAR('Exact Case' "other phrase")"#,
        &["Exact Case and OTHER PHRASE"],
        &["exact case and OTHER PHRASE"],
    );
    // Each term needs an occurrence of its own.
    check("NEAR('The ', the)", &["The quick brown the fox"], &["The quick brown fox"]);
}

#[test]
fn near_accepts_six_terms() {
    let query = r#"NEAR(alpha,"beta phrase",gamma,delta,epsilon,zeta)"#;
    check(
        query,
        &["alpha then beta phrase then gamma then delta then epsilon then zeta"],
        &["alpha then beta phrase then gamma then delta then epsilon only"],
    );
    let content = "beta phrase appears near gamma, delta, epsilon, and zeta";
    assert!(matches(query, "alpha-notes", content));
}

#[test]
fn near_spans_file_name_and_content() {
    let query = "NEAR(hazmat,primitives)";
    assert!(matches(query, "hazmat-file", "contains primitives token"));
    assert!(matches(query, "contains-primitives", "hazmat appears nearby"));
    assert!(!matches(query, "hazmat-file", "no second term"));
    assert!(!matches(query, "hazmat-notes", "contains unrelated token"));
    assert_eq!(count(query, "hazmat-notes", "primitives are present"), 1);
}

#[test]
fn hit_counts() {
    let pairs = "Nicolas Pepin\nOther text\nNicolas Pepin\n";
    assert_eq!(count("NEAR('Nicolas','Pepin')", "example", pairs), 2);
    assert_eq!(count("hazmat", "hazmat-hazmat", ""), 2);
    assert_eq!(count("'Alpha' alpha", "example", "Alpha alpha ALPHA"), 4);
    let text = "The quick brown fox.\nThey said hello.\nA later the appears here.\n";
    assert_eq!(count("NEAR('The ',the)", "example", text), 1);
    assert_eq!(count("absent", "example", text), 0);
}

#[test]
fn image_data_is_not_searched() {
    let image = "![img](data:image/png;base64,AAAAAniCoBBBB)\n";
    assert!(!matches("Nico", "example", image));
    let content = format!("Visible Nico text\n{image}");
    assert_eq!(count("Nico", "example", &content), 1);
    assert!(!strip_inline_image_data_uris(image, false).contains("AAAA"));
    assert_eq!(strip_inline_image_data_uris(image, true).len(), image.len());
}

#[test]
fn file_name_and_empty_queries() {
    let query = Query::new("NEAR(alpha beta) gamma", GAP);
    assert!(query.filename_matches("Alpha notes"));
    assert!(!query.filename_matches("notes"));
    for text in ["", "  \t"] {
        assert!(Query::new(text, GAP).is_empty());
    }
    assert!(!query.is_empty());
}

#[test]
fn case_rules_outside_ascii() {
    check("straße", &["STRAẞE"], &["STRASSE"]);
    check("σοφος", &["ΣΟΦΟΣ", "σοφος", "σοφοσ"], &[]);
    check("'É'", &["É"], &["é"]);
}

#[test]
fn large_and_hostile_input_stays_fast() {
    let start = Instant::now();
    let dense = "=-".repeat(500_000);
    let words = "the a the b ".repeat(100_000);
    for query in ["NEAR('=' '-' '=-' '-=')", "NEAR(the 'the ' \" the\" the)", "NEAR(a b zzz)"] {
        Query::new(query, GAP).evaluate("name", &dense);
        Query::new(query, GAP).evaluate("name", &words);
    }
    let nested = "(".repeat(100_000);
    // Like "(" in Python: no terms are left, so every file matches.
    assert!(Query::new("(", GAP).matches("name", "text"));
    assert!(Query::new(&nested, GAP).matches("name", "text"));
    assert!(start.elapsed() < Duration::from_secs(60), "{:?}", start.elapsed());
}
