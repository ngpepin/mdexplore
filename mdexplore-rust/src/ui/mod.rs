//! Window parts shared by mdexplore and pdfexplore.
#[cfg(all(unix, not(target_os = "macos")))]
mod desktop;
pub mod dialogs;
pub mod finder;
pub mod icons;
pub mod shell;
pub mod style;
pub mod tabs;
pub mod tree;
pub mod upgrades;

use eframe::egui::{Context, Event, Key, Modifiers};

/// Take presses of a key with exactly these modifiers, so that nothing else
/// sees them, and count them.
pub fn take_key(ctx: &Context, key: Key, wanted: Modifiers) -> usize {
    ctx.input_mut(|i| {
        let before = i.events.len();
        i.events.retain(|event| {
            !matches!(event, Event::Key { key: own, pressed: true, modifiers, .. }
                if *own == key && modifiers.matches_exact(wanted))
        });
        before - i.events.len()
    })
}
