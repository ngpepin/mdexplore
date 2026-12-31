//! Exported PDFs, read back with the text reader of the PDF mode.
use mdexplore_rust::{media::Drawers, pdf};
use pdfexplore_rust::textcache::extract;
use std::path::Path;

fn text(source: &str) -> String {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("a.pdf");
    let bytes = pdf::export(source, Path::new("/"), "a", &Drawers::default(), pdf::Options::default()).unwrap();
    std::fs::write(&file, bytes).unwrap();
    extract(&file, &|| false).unwrap()
}

#[test]
fn every_line_is_on_one_page() {
    let mut source = String::new();
    for n in 0..160 {
        source += &format!("## Part{n}x\n\nBody{n}x with `code{n}x` and a [link{n}x](https://example.com/{n}).\n\n");
        if n % 20 == 0 {
            // Rows taller than a page and quotes that go on for pages.
            let cell: Vec<String> = (0..90).map(|i| format!("cell{n}q{i}x")).collect();
            source += &format!("| A | B |\n|---|---|\n| {} | b |\n\n", cell.join("<br>"));
            let quote: Vec<String> = (0..60).map(|i| format!("> quote{n}q{i}x\n>\n")).collect();
            source += &quote.concat();
            source += "\n";
        }
    }
    let text = text(&source);
    let count = |word: String| text.matches(&word).count();
    for n in 0..160 {
        let counts = ["Part", "Body", "code", "link"].map(|word| count(format!("{word}{n}x")));
        assert_eq!(counts, [1; 4], "part {n}");
    }
    for n in (0..160).step_by(20) {
        assert!((0..90).all(|i| count(format!("cell{n}q{i}x")) == 1), "cells {n}");
        assert!((0..60).all(|i| count(format!("quote{n}q{i}x")) == 1), "quote {n}");
    }
}

#[test]
fn text_beside_a_wide_diagram_is_kept() {
    let nodes: Vec<String> = (0..14).map(|i| format!("n{i}[Step number {i}]")).collect();
    let diagram = format!("```mermaid\nflowchart LR\n{}\n```", nodes.join(" --> "));
    let alone = text(&format!("# Before\n\n{diagram}\n\nAfterwards\n"));
    assert!(["Before", "Afterwards", "1 of 2"].iter().all(|word| alone.contains(word)), "{alone}");
    let quoted = format!("Question before\n\n{diagram}\n\nQuestion after\n").replace('\n', "\n> ");
    let quoted = text(&format!("# Title\n\n> {quoted}\n\nAfterwards\n"));
    assert!(["Question before", "Question after", "Afterwards"].iter().all(|word| quoted.contains(word)), "{quoted}");
}

#[test]
fn scripts_are_copied_as_written() {
    let text = text("Run cp $FILE_ONE/a-b* \"$DIR\"/office.txt && echo $HOME/fluff 'done' now.\n");
    let text: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(text.contains("cp $FILE_ONE/a-b* \"$DIR\"/office.txt && echo $HOME/fluff 'done' now."), "{text}");
}
