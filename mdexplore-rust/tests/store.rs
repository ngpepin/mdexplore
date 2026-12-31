//! Vectors of test_file_coordination.py, test_highlight_labels.py and
//! test_recent_root_history.py, and the exact bytes Python writes.
use mdexplore_rust::store::*;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime},
};

fn temp() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().canonicalize().unwrap();
    (dir, path)
}

fn folder(parent: &Path, name: &str) -> PathBuf {
    let path = parent.join(name);
    fs::create_dir_all(&path).unwrap();
    path
}

fn no_wait() -> LockOptions<'static> {
    LockOptions { blocking: false, ..Default::default() }
}

#[test]
fn concurrent_updates_keep_every_entry() {
    let (_dir, dir) = temp();
    let path = dir.join(".pdfexplore-highlighting.json");
    thread::scope(|scope| {
        for writer in 0..8 {
            let path = &path;
            scope.spawn(move || {
                for entry in 0..20 {
                    let update = (format!("{writer}-{entry}.pdf"), Some(json!(entry)));
                    update_files_sidecar(path, [update], false).unwrap();
                }
            });
        }
    });
    assert_eq!(load_files_payload(&path).len(), 160);
    // Only the sidecar and its lock file are left.
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
}

#[test]
fn tombstone_removes_one_entry() {
    let (_dir, dir) = temp();
    let path = dir.join(".pdfexplore-views.json");
    let entry = |name: &str, value: Value| (name.to_owned(), Some(value));
    let both = [entry("a.pdf", json!({"value": 1})), entry("b.pdf", json!({"value": 2}))];
    update_files_sidecar(&path, both, false).unwrap();
    let left = update_files_sidecar(&path, [("a.pdf".to_owned(), None)], false).unwrap();
    assert_eq!(json!(left), json!({"b.pdf": {"value": 2}}));
    update_files_sidecar(&path, [("b.pdf".to_owned(), None)], false).unwrap();
    assert!(!path.exists());
}

#[test]
fn transform_sees_the_stored_entry() {
    let (_dir, dir) = temp();
    let path = dir.join("sidecar.json");
    let add = |old: Option<Value>| Some(json!(old.and_then(|v| v.as_u64()).unwrap_or(0) + 1));
    transform_files_sidecar_entry(&path, "a", add).unwrap();
    let (value, files) = transform_files_sidecar_entry(&path, "a", add).unwrap();
    assert_eq!((value, json!(files)), (Some(json!(2)), json!({"a": 2})));
}

#[test]
fn lock_excludes_until_dropped() {
    let (_dir, dir) = temp();
    let path = dir.join("shared.lock");
    let held = advisory_file_lock(&path, &LockOptions::default()).unwrap();
    assert!(advisory_file_lock(&path, &no_wait()).is_none());

    let start = Instant::now();
    let abort = || start.elapsed() > Duration::from_millis(50);
    let options = LockOptions { should_abort: Some(&abort), ..Default::default() };
    assert!(advisory_file_lock(&path, &options).is_none());
    assert!(start.elapsed() < Duration::from_millis(500));

    drop(held);
    assert!(advisory_file_lock(&path, &no_wait()).is_some());
}

#[test]
fn sidecar_bytes_match_python() {
    let (_dir, dir) = temp();
    let path = dir.join("sidecar.json");
    // Large numbers, repeated keys and half a surrogate pair survive.
    let raw = r#"{"z": 1, "é": [760527214533502.2, 1e16, 5e-324, 10000000000000000000000000], "a": "\ud83d", "a": {"q": "\"\u007f\u2028", "b": []}}"#;
    fs::write(&path, raw).unwrap();
    update_files_sidecar(&path, [("n".to_owned(), Some(json!("😀\t")))], false).unwrap();
    let expected = r#"{
  "files": {
    "a": {
      "b": [],
      "q": "\"\u007f\u2028"
    },
    "n": "\ud83d\ude00\t",
    "z": 1,
    "\u00e9": [
      760527214533502.2,
      1e+16,
      5e-324,
      10000000000000000000000000
    ]
  }
}
"#;
    assert_eq!(fs::read_to_string(&path).unwrap(), expected);
}

const LABELS: &str = ".mdexplore-labels.json";
const YELLOW: &str = "#ffff00";

#[test]
fn labels_are_inherited_and_overridden() {
    let (_dir, root) = temp();
    let child = folder(&root, "child");
    let deep = folder(&child, "grandchild");
    let label = |dir: &Path| effective_highlight_label(dir, LABELS, YELLOW);
    set_highlight_label(&root, LABELS, "#FFFF00", "Needs review").unwrap();
    assert_eq!(label(&deep).as_deref(), Some("Needs review"));
    set_highlight_label(&child, LABELS, YELLOW, "Approved").unwrap();
    assert_eq!(label(&deep).as_deref(), Some("Approved"));
    let local = local_highlight_label(&child, LABELS, YELLOW);
    assert_eq!(local.as_deref(), Some("Approved"));
}

#[test]
fn blank_label_removes_the_local_one() {
    let (_dir, root) = temp();
    let child = folder(&root, "child");
    let name = ".pdfexplore-labels.json";
    set_highlight_label(&root, name, "#7D12FF", "Archive").unwrap();
    set_highlight_label(&child, name, "#7d12ff", "Local").unwrap();
    set_highlight_label(&child, name, "#7d12ff", "").unwrap();
    assert!(!child.join(name).exists());
    let label = effective_highlight_label(&child, name, "#7D12FF");
    assert_eq!(label.as_deref(), Some("Archive"));
    let saved: Value = serde_json::from_str(&fs::read_to_string(root.join(name)).unwrap()).unwrap();
    assert_eq!(saved["labels"]["#7d12ff"], "Archive");
}

#[test]
fn label_directories_and_menu_text() {
    let (_dir, root) = temp();
    let child = folder(&root, "child");
    assert_eq!(label_assignment_directory(&child, false), child);
    assert_eq!(label_assignment_directory(&child, true), root);

    let menu = || highlight_label_menu_text(&child, LABELS, YELLOW, "Yellow", 25);
    assert_eq!(menu(), "Yellow");
    let long = "A very long inherited review label";
    set_highlight_label(&root, LABELS, YELLOW, long).unwrap();
    let text = menu();
    assert_eq!(text.chars().count(), 25);
    assert!(text.starts_with("A very long inherited") && text.ends_with('…'));
}

const LONG_VISIT: Duration = Duration::from_secs(31);

#[test]
fn recent_roots_are_newest_first_and_capped() {
    let (_dir, base) = temp();
    let mut config = Config::default();
    let roots: Vec<PathBuf> = (0..40).map(|i| folder(&base, &format!("root-{i}"))).collect();
    for root in &roots {
        assert!(config.record_departed_root(root, LONG_VISIT));
    }
    let newest: Vec<PathBuf> = roots.iter().rev().take(MAX_RECENT_ROOTS).cloned().collect();
    assert_eq!(config.recent_roots, newest);
    assert_eq!(config.recent_menu_roots(), newest);
    // Going back to a root moves it to the front.
    config.record_departed_root(&roots[20], LONG_VISIT);
    assert_eq!(config.recent_roots[0], roots[20]);
    assert_eq!(config.recent_roots.len(), MAX_RECENT_ROOTS);
}

#[test]
fn short_visits_are_not_recorded() {
    let (_dir, base) = temp();
    let mut config = Config::default();
    let quick = folder(&base, "quick-root");
    assert!(!config.record_departed_root(&quick, Duration::from_secs(29)));
    assert!(config.recent_roots.is_empty());
}

#[test]
fn recent_menu_reads_the_latest_config() {
    let (_dir, base) = temp();
    let path = base.join(".mdexplore.cfg");
    let external = folder(&base, "external-root");
    let mut config = Config::load(&path);
    fs::write(&path, json!({"default_root": external, "recent_roots": [external]}).to_string())
        .unwrap();
    config.reload_recent_roots(&path);
    assert!(config.recent_roots.contains(&external));
}

#[test]
fn config_round_trip_and_bytes() {
    let (_dir, base) = temp();
    let path = base.join(".mdexplore.cfg");
    let (target, end) = (folder(&base, "persisted-root"), folder(&base, "final-é"));
    fs::write(&path, r#"{"future": {"b": 1, "a": 2}, "recent_roots": []}"#).unwrap();
    let mut config = Config {
        default_root: Some(end.clone()),
        copy_base64_images_enabled: true,
        note_dialog_size: Some((640, 420)),
        ..Default::default()
    };
    config.record_departed_root(&target, LONG_VISIT);
    assert!(config.save(&path).unwrap());
    let expected = format!(
        "{{\n  \"default_root\": \"{}\",\n  \"recent_roots\": [\n    \"{}\"\n  ],\n  \
         \"copy_base64_images_enabled\": true,\n  \"note_dialog_size\": {{\n    \"width\": 640,\n    \
         \"height\": 420\n  }},\n  \"future\": {{\n    \"b\": 1,\n    \"a\": 2\n  }}\n}}\n",
        end.display(),
        target.display()
    );
    assert_eq!(fs::read_to_string(&path).unwrap(), expected);
    let loaded = Config::load(&path);
    assert_eq!(loaded.default_root, Some(end));
    assert_eq!(loaded.note_dialog_size, Some((640, 420)));
    assert!(loaded.copy_base64_images_enabled);
}

#[test]
fn legacy_config_is_one_path() {
    let (_dir, base) = temp();
    let path = base.join(".mdexplore.cfg");
    let root = folder(&base, "notes");
    fs::write(&path, format!("{}\n", root.display())).unwrap();
    assert_eq!(Config::load(&path).startup_root(), Some(root.clone()));
    fs::write(&path, json!({"default_root": root, "recent_roots": []}).to_string()).unwrap();
    assert_eq!(Config::load(&path).startup_root(), Some(root));
}

#[test]
fn config_lock_busy_and_stale() {
    let (_dir, base) = temp();
    let path = base.join(".mdexplore.cfg");
    let lock = base.join(".mdexplore.cfg.lock");
    let held = advisory_file_lock(&lock, &no_wait()).unwrap();
    assert!(!Config::default().save(&path).unwrap());
    assert!(!path.exists());
    let old = SystemTime::now() - Duration::from_secs(121);
    fs::File::options().write(true).open(&lock).unwrap().set_modified(old).unwrap();
    assert!(Config::default().save(&path).unwrap());
    drop(held);
}

#[test]
fn note_size_and_text_round_trip() {
    let (_dir, dir) = temp();
    let mut note = Note {
        id: "n-specific".into(),
        start: 0,
        end: 5,
        text: "original".into(),
        dialog_size: Some((610, 390)),
        anchor: Default::default(),
        offset_space: None,
    };
    save_notes(&dir, "note.md", std::slice::from_ref(&note)).unwrap();
    assert_eq!(load_notes(&dir)["note.md"], [note.clone()]);
    note.text = "edited".into();
    note.dialog_size = Some((720, 510));
    save_notes(&dir, "note.md", std::slice::from_ref(&note)).unwrap();
    assert_eq!(load_notes(&dir)["note.md"], [note]);
    save_notes(&dir, "note.md", &[]).unwrap();
    assert!(!dir.join(NOTES_FILE_NAME).exists());
}

#[test]
fn folder_order_and_colours() {
    let (_dir, dir) = temp();
    assert!(!folder_sort_descending("mdexplore", &dir));
    assert!(toggle_folder_sort("mdexplore", &dir).unwrap());
    assert!(folder_sort_descending("mdexplore", &dir));
    assert!(!toggle_folder_sort("mdexplore", &dir).unwrap());
    set_color("mdexplore", &dir, "a.md", Some("#f5d34f")).unwrap();
    assert_eq!(load_colors("mdexplore", &dir)["a.md"], "#f5d34f");
    assert_eq!(clear_colors("mdexplore", &dir).unwrap(), 1);
    assert!(load_colors("mdexplore", &dir).is_empty());
}
