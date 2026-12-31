# Diagram renderers

These files are built into the executables (`src/renderers.rs`), so that the
programs draw diagrams without Node.js, Java, Graphviz or the internet. The build
of mdExt copies the whole folder into the extension for Visual Studio Code.

| Files | Version | From | Licence |
| --- | --- | --- | --- |
| `mermaid/mermaid.min.js` | Mermaid 13.0.0 | npm `mermaid`, `dist/` | MIT, `mermaid/LICENSE`; parts of others in `mermaid/THIRD_PARTY_NOTICES` |
| `plantuml/{plantuml,themes,emoji,openiconic}.js` | PlantUML 1.2026.10 | npm `@plantuml/core` | MIT, `plantuml/LICENSE` |
| `plantuml/c4.min.js` | C4-PlantUML 2.14.0 | PlantUML release v1.2026.10, `js-plantuml-1.2026.10.zip` | MIT, `plantuml/C4-LICENSE` |

They are unchanged copies. `host.js`, `mermaid/host.js` and `plantuml/host.js`
are part of mdexplore: they stand in for the browser that the scripts expect.
`mermaid/noto-sans.json` holds the letter widths of the fonts in `../fonts`,
made with the `font-table` tool of Mermaid.

mmdr is not here: it is the Rust library `mermaid-rs-renderer`, whose version is
in `Cargo.lock`.

## Credits

- [Mermaid](https://github.com/mermaid-js/mermaid), copyright Knut Sveidqvist
  and contributors.
- [PlantUML](https://plantuml.com), copyright Arnaud Roques and contributors. Its
  `LICENSE` names the works it contains, among them the themes of Brett Schwarz,
  the icons of Open Iconic and the emoji of
  [Twemoji](https://github.com/twitter/twemoji) (graphics copyright Twitter, Inc.
  and other contributors, licensed under CC-BY 4.0). Its layout engine Smetana is
  a translation of [Graphviz](https://graphviz.org).
- [C4-PlantUML](https://github.com/plantuml-stdlib/C4-PlantUML), copyright Ricardo
  Niepel, kirchsth and contributors.
- [mermaid-rs-renderer](https://github.com/1jehuang/mermaid-rs-renderer) (mmdr),
  copyright its contributors, MIT.
- [quickjs-oxide](https://crates.io/crates/quickjs-oxide), the script engine that
  runs Mermaid and PlantUML, copyright its contributors, MIT.

## Taking over a new version

1. Replace the files above by those of the new package, with their licences.
2. Change `Part::built_in` in `src/renderers.rs` and the table above.
3. Run `cargo test`, and look at some diagrams of each kind.
4. Change the versions in `mdext/README.md`, run `npm test` in `mdext/`, and look at
   the diagrams in mdExt, too.

For mmdr, run `cargo update -p mermaid-rs-renderer` and change `Part::built_in`.
