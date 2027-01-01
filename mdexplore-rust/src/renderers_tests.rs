use super::*;
use serde_json::json;

fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
    for (name, bytes) in files {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        tar.append_data(&mut header, name, *bytes).unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}

fn update(part: Part, to: &str, archive: &[u8]) -> Update {
    let checksum = Checksum::Sha512(sha2::Sha512::digest(archive).to_vec());
    Update { checksum, ..Update::sample(part, to) }
}

#[test]
fn versions_have_three_numbers() {
    assert_eq!(parse("1.2026.10"), Some([1, 2026, 10]));
    for bad in ["", "1.2", "1.2.3.4", "1.2.3-rc1", "v1.2.3", "1.2.99999999999", "..", "-1.2.3"] {
        assert_eq!(parse(bad), None, "{bad}");
    }
    for part in Part::ALL {
        assert!(parse(part.built_in()).is_some());
    }
}

#[test]
fn the_built_in_versions_are_those_of_the_scripts() {
    let mermaid = Package::built_in(Part::Mermaid).file("mermaid.min.js").unwrap();
    assert!(mermaid.contains(&format!("\"{}\"", Part::Mermaid.built_in())));
    let lock = include_str!("../Cargo.lock").replace("\r\n", "\n");
    let mmdr = format!("name = \"mermaid-rs-renderer\"\nversion = \"{}\"", Part::Mmdr.built_in());
    assert!(lock.contains(&mmdr));
}

#[test]
fn only_newer_versions_from_the_known_places_are_offered() {
    let sum = base64::engine::general_purpose::STANDARD.encode([7; 64]);
    let npm = |version: &str, url: &str| {
        json!({ "version": version, "dist": { "tarball": url, "integrity": format!("sha512-{sum}") } })
    };
    let good = "https://registry.npmjs.org/mermaid/-/mermaid-14.0.0.tgz";
    let found = read_latest(Part::Mermaid, "13.0.0", &npm("14.0.0", good)).unwrap();
    assert_eq!((found.from.as_str(), found.to.as_str()), ("13.0.0", "14.0.0"));
    assert_eq!(found.checksum, Checksum::Sha512(vec![7; 64]));
    for (version, url) in [("13.0.0", good), ("12.9.9", good), ("14.0.0-rc.1", good), ("14.0.0", "https://example.com/a.tgz")] {
        assert_eq!(read_latest(Part::Mermaid, "13.0.0", &npm(version, url)), None, "{version} {url}");
    }
    assert_eq!(read_latest(Part::PlantUml, "1.2026.9", &json!({ "message": "rate limit" })), None);

    let Some(target) = mmdr_target() else { return };
    let url = "https://github.com/1jehuang/mermaid-rs-renderer/releases/download/v0.4.0/mmdr.tar.gz";
    let release = |digest: String| {
        let asset = json!({ "name": format!("mmdr-{target}.tar.gz"), "digest": digest, "browser_download_url": url });
        json!({ "tag_name": "v0.4.0", "assets": [{ "name": "other" }, asset] })
    };
    let found = read_latest(Part::Mmdr, "0.3.1", &release(format!("sha256:{}", "ab".repeat(32)))).unwrap();
    assert_eq!((found.to.as_str(), found.checksum), ("0.4.0", Checksum::Sha256(vec![0xab; 32])));
    for bad in ["", "sha256:abc", "md5:00"] {
        assert_eq!(read_latest(Part::Mmdr, "0.3.1", &release(bad.into())), None);
    }
}

#[test]
fn a_download_is_checked_tried_out_and_then_used() {
    let folder = tempfile::tempdir().unwrap();
    let home = folder.path().join("mermaid");
    let script = Package::built_in(Part::Mermaid).file("mermaid.min.js").unwrap();
    let whole = archive(&[
        ("package/dist/mermaid.min.js", script.as_bytes()),
        ("package/LICENSE", b"MIT"),
        ("package/README.md", b"not kept"),
        ("package/dist/deeper/still/mermaid.min.js", b"another file"),
    ]);
    // Much older ones go, but not what the user put there.
    fs::create_dir_all(home.join("1.0.0")).unwrap();
    fs::write(home.join("1.0.0/mermaid.min.js"), "old").unwrap();
    fs::create_dir_all(home.join("notes")).unwrap();

    let mut damaged = whole.clone();
    damaged[100] ^= 1;
    let good = update(Part::Mermaid, "99.0.0", &whole);
    assert!(unpack(&good, &damaged, folder.path()).unwrap_err().contains("damaged"));

    let package = unpack(&good, &whole, folder.path()).unwrap();
    assert_eq!(package, newest(Part::Mermaid, Some(folder.path())));
    assert_eq!(package.version, "99.0.0");
    let mut kept: Vec<_> = fs::read_dir(home.join("99.0.0")).unwrap().flatten().map(|e| e.file_name()).collect();
    kept.sort();
    assert_eq!(kept, ["LICENSE", "mermaid.min.js"]);
    assert_eq!(package.file("mermaid.min.js").unwrap(), script);

    let broken = archive(&[("package/dist/mermaid.min.js", b"globalThis.mermaid = {}")]);
    let error = unpack(&update(Part::Mermaid, "99.1.0", &broken), &broken, folder.path()).unwrap_err();
    assert!(error.contains("99.1.0 does not work"), "{error}");
    let empty = archive(&[("package/index.js", b"")]);
    assert!(unpack(&update(Part::Mermaid, "99.2.0", &empty), &empty, folder.path()).is_err());
    assert_eq!(newest(Part::Mermaid, Some(folder.path())).version, "99.0.0");
    let mut left: Vec<_> = fs::read_dir(&home).unwrap().flatten().map(|e| e.file_name()).collect();
    left.sort();
    assert_eq!(left, ["99.0.0", "notes"]);
}

#[test]
fn old_or_incomplete_downloads_are_not_used() {
    let folder = tempfile::tempdir().unwrap();
    for (name, file) in [("0.0.1", "plantuml.js"), ("9.0.0", "LICENSE"), ("9.0.0-beta", "plantuml.js")] {
        let place = folder.path().join("plantuml").join(name);
        fs::create_dir_all(&place).unwrap();
        fs::write(place.join(file), "").unwrap();
    }
    assert_eq!(newest(Part::PlantUml, Some(folder.path())), Package::built_in(Part::PlantUml));
    assert_eq!(newest(Part::Mmdr, None), Package::built_in(Part::Mmdr));
}

#[test]
fn skipped_versions_are_remembered() {
    let folder = tempfile::tempdir().unwrap();
    write_skipped(folder.path(), &[Update::sample(Part::Mermaid, "14.0.0")]).unwrap();
    write_skipped(folder.path(), &[Update::sample(Part::PlantUml, "2.0.0")]).unwrap();
    assert_eq!(read_skipped(folder.path()), json!({ "mermaid": "14.0.0", "plantuml": "2.0.0" }));
}

/// Needs the internet: `cargo test --lib -- --ignored`.
#[test]
#[ignore = "downloads the newest versions"]
fn the_newest_versions_can_be_installed() {
    let folder = tempfile::tempdir().unwrap();
    std::thread::scope(|scope| {
        for part in Part::ALL {
            let folder = folder.path();
            scope.spawn(move || {
                let Some(address) = latest_address(part) else { return };
                let answer = serde_json::from_slice(&media::download(address).unwrap()).unwrap();
                let update = read_latest(part, "0.0.1", &answer).expect("a version");
                let package = unpack(&update, &media::download(&update.url).unwrap(), folder).unwrap();
                println!("{} {} works", part.name(), package.version);
                assert!(parse(&package.version) >= parse(part.built_in()));
            });
        }
    });
}
