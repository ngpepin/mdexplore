//! Each mode has the folders of its own program. A test program of its own, as
//! it uses the home folder.
use docexplore::{
    app::{App, Start},
    state::ModeName,
};
use eframe::egui;
use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
use std::{fs, path::PathBuf};

#[test]
fn recent_folders_belong_to_the_mode() {
    let folder = tempfile::tempdir().unwrap();
    let home = folder.path().canonicalize().unwrap();
    // SAFETY: the only test of this program, and no thread exists yet.
    unsafe { std::env::set_var("HOME", &home) };
    unsafe { std::env::set_var("XDG_CACHE_HOME", home.join("cache")) };
    unsafe { std::env::set_var("GTK_THEME", "Adwaita") };
    let make = |name: &str| {
        fs::create_dir(home.join(name)).unwrap();
        home.join(name)
    };
    let [md, md_old, pdf, pdf_old] = ["md", "md-old", "pdf", "pdf-old"].map(make);
    for (program, now, old) in [("mdexplore", &md, &md_old), ("pdfexplore", &pdf, &pdf_old)] {
        let text = format!(r#"{{"default_root":{now:?},"recent_roots":[{now:?},{old:?}],"other":7}}"#);
        fs::write(home.join(format!(".{program}.cfg")), text).unwrap();
    }
    let file = Some(home.join(".docexplore.cfg"));
    let mut window = Harness::builder()
        .with_size([1400.0, 900.0])
        .build_eframe(move |cc| App::new(&cc.egui_ctx, file, Start::default()));
    window.step();
    let ctx = window.ctx.clone();
    let recent = |window: &mut Harness<'static, App>| -> (PathBuf, Vec<PathBuf>) {
        let shell = window.state_mut().shown().shell();
        (shell.root().to_path_buf(), shell.config.recent_roots.clone())
    };
    // The first start goes where the two programs were last.
    assert_eq!(recent(&mut window), (md.clone(), vec![md.clone(), md_old.clone()]));
    window.state_mut().switch(&ctx, ModeName::Pdf);
    window.step();
    assert_eq!(recent(&mut window), (pdf.clone(), vec![pdf.clone(), pdf_old.clone()]));
    // Favourites of a mode come first in its menu, also without a visit.
    let new = make("new");
    let tree = &mut window.state_mut().shown().shell().tree;
    for folder in [&pdf_old, &new] {
        tree.set_favorite(folder, true).unwrap();
    }
    let menu = |window: &mut Harness<'static, App>| -> Vec<PathBuf> {
        window.get_by_label_contains("Recent").click();
        window.step();
        window.step();
        let mut rows: Vec<_> = window
            .query_all_by_label_contains(home.to_str().unwrap())
            .map(|row| (row.rect().top(), row.accesskit_node().label().unwrap_or_default()))
            .filter(|(_, text)| text.starts_with('/'))
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        window.key_press(egui::Key::Escape);
        window.step();
        window.step();
        rows.into_iter().map(|(_, text)| PathBuf::from(text.trim_end_matches(" (current)"))).collect()
    };
    assert_eq!(menu(&mut window), [pdf_old.clone(), new.clone(), pdf.clone()]);
    window.state_mut().switch(&ctx, ModeName::Markdown);
    window.step();
    assert_eq!(menu(&mut window), [md.clone(), md_old.clone()]);
    assert!(home.join(".pdfexplore-favorites.json").is_file() && !home.join(".mdexplore-favorites.json").exists());
    eframe::App::on_exit(window.state_mut(), None);
    for (program, own, other) in [("mdexplore", &md, &pdf), ("pdfexplore", &pdf, &md)] {
        let text = fs::read_to_string(home.join(format!(".{program}.cfg"))).unwrap();
        assert!(text.contains(own.to_str().unwrap()) && !text.contains(&format!("{:?}", other)), "{text}");
        assert!(text.contains("\"other\""), "unknown settings are kept");
    }
}
