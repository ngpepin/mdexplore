//! Whether the desktop wants dark windows, as told by its settings portal.
use zbus::{
    blocking::{Connection, Proxy},
    zvariant::{OwnedValue, Value},
};

const PORTAL: &str = "org.freedesktop.portal.Desktop";
const PATH: &str = "/org/freedesktop/portal/desktop";
const SETTINGS: &str = "org.freedesktop.portal.Settings";
const SCHEME: (&str, &str) = ("org.freedesktop.appearance", "color-scheme");
/// Older desktops have dark themes without a colour scheme.
const THEME: (&str, &str) = ("org.gnome.desktop.interface", "gtk-theme");

pub fn is_dark(scheme: Option<u32>, theme: Option<&str>) -> bool {
    match scheme {
        Some(1) => true,
        Some(2) => false,
        _ => theme.is_some_and(|name| name.to_ascii_lowercase().contains("dark")),
    }
}

/// The value inside any number of wrappers.
fn plain<'a>(value: &'a Value<'a>) -> &'a Value<'a> {
    if let Value::Value(inner) = value { plain(inner) } else { value }
}

fn asks_for_dark(portal: &Proxy) -> bool {
    // `Read` is an old name, but the only one older portals know. Pop!_OS 22.04
    // has such a portal. Newer ones still answer to it.
    let read = |setting: (&str, &str)| portal.call::<_, _, OwnedValue>("Read", &setting).ok();
    let scheme = read(SCHEME).and_then(|value| if let Value::U32(n) = plain(&value) { Some(*n) } else { None });
    let theme = read(THEME).and_then(|value| if let Value::Str(s) = plain(&value) { Some(s.to_string()) } else { None });
    is_dark(scheme, theme.as_deref())
}

/// Tell what the desktop wants now, and again after each change. Does not return
/// as long as the desktop runs.
pub fn follow(mut tell: impl FnMut(bool)) {
    let portal = Connection::session().and_then(|bus| Proxy::new(&bus, PORTAL, PATH, SETTINGS));
    let Ok(portal) = portal else { return tell(false) };
    // Listen first, so that no change is missed.
    let changes = portal.receive_signal("SettingChanged");
    tell(asks_for_dark(&portal));
    for change in changes.into_iter().flatten() {
        let body = change.body();
        let changed = body.deserialize::<(&str, &str, Value)>();
        if changed.is_ok_and(|(space, key, _)| [SCHEME, THEME].contains(&(space, key))) {
            tell(asks_for_dark(&portal));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_desktops() {
        assert!(is_dark(Some(1), Some("Adwaita")));
        assert!(!is_dark(Some(2), Some("Pop-dark")));
        assert!(is_dark(Some(0), Some("Pop-dark")) && is_dark(None, Some("Adwaita:dark")));
        assert!(!is_dark(Some(0), Some("Pop")) && !is_dark(None, None));
        let wrapped = Value::Value(Box::new(Value::Value(Box::new(Value::U32(1)))));
        assert_eq!(plain(&wrapped), &Value::U32(1));
    }
}
