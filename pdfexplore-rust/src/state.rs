//! Where a view of a document is, as `.pdfexplore-views.json` holds it.
use mdexplore_rust::session::{Anchor, Session, View, integer, number};
use serde_json::{Map, Value, json};

/// How pages are arranged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pages {
    #[default]
    Single,
    /// Facing pages, the first one alone.
    Two,
    Three,
    Six,
}

impl Pages {
    fn read(value: &Value) -> Self {
        match value.as_str().unwrap_or_default() {
            "two-up" => Self::Two,
            "three-up" => Self::Three,
            "six-up" => Self::Six,
            _ => Self::Single,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Two => "two-up",
            Self::Three => "three-up",
            Self::Six => "six-up",
        }
    }
}

/// The size of one page; in a layout with several it is what it would be alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Scale {
    #[default]
    PageWidth,
    PageHeight,
    PageFit,
    /// 1 is 96 pixels to the inch.
    Number(f64),
}

pub const MIN_SCALE: f64 = 0.1;
pub const MAX_SCALE: f64 = 10.0;

impl Scale {
    fn read(value: &Value) -> Self {
        match value.as_str().map(str::trim) {
            Some("page-height") => Self::PageHeight,
            Some("page-fit") => Self::PageFit,
            Some("page-actual") => Self::Number(1.0),
            _ => match number(value) {
                n if n > 0.0 => Self::Number(n.clamp(MIN_SCALE, MAX_SCALE)),
                _ => Self::PageWidth,
            },
        }
    }

    fn text(self) -> String {
        match self {
            Self::PageWidth => "page-width".into(),
            Self::PageHeight => "page-height".into(),
            Self::PageFit => "page-fit".into(),
            Self::Number(n) => ((n * 1e6).round() / 1e6).to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewState {
    pub pages: Pages,
    pub scale: Scale,
    /// Counts from 1.
    pub page: u32,
    pub page_count: u32,
    /// Pixels from the start, and parts of the way that can be scrolled.
    pub scroll: [f64; 2],
    pub ratio: [f64; 2],
    /// How far the top of the page is above the view, as a part of the page's
    /// height. The Python program does not write this. It is right for every
    /// size of the window.
    pub offset: Option<f64>,
}

impl Default for ViewState {
    fn default() -> Self {
        Self { pages: Pages::Single, scale: Scale::PageWidth, page: 1, page_count: 0, scroll: [0.0; 2], ratio: [0.0; 2], offset: None }
    }
}

impl ViewState {
    fn read(value: &Value) -> Self {
        let count = |key: &str, least: i64| integer(&value[key]).unwrap_or(least).clamp(least, i64::from(u32::MAX)) as u32;
        let offset = |key: &str| number(&value[key]).max(0.0);
        Self {
            pages: Pages::read(&value["layout"]),
            scale: Scale::read(&value["scale"]),
            page: count("page", 1),
            page_count: count("pagesCount", 0),
            scroll: [offset("scrollLeft"), offset("scrollTop")],
            ratio: [offset("scrollLeftRatio").min(1.0), offset("scrollRatio").min(1.0)],
            offset: value["pageOffset"].as_f64().filter(|o| o.is_finite() && o.abs() < 1000.0),
        }
    }

    fn write(&self) -> Value {
        let mut state = json!({
            "layout": self.pages.name(), "scale": self.scale.text(),
            "page": self.page, "pagesCount": self.page_count,
            "scrollLeft": self.scroll[0], "scrollTop": self.scroll[1],
            "scrollLeftRatio": self.ratio[0], "scrollRatio": self.ratio[1],
        });
        if let Some(offset) = self.offset {
            state["pageOffset"] = json!(offset);
        }
        state
    }

    /// Whether this is not just the beginning of the document.
    fn is_moved(&self) -> bool {
        self.pages != Pages::Single
            || self.scale != Scale::PageWidth
            || self.page > 1
            || self.scroll.iter().any(|s| *s > 1.0)
            || self.ratio.iter().any(|r| *r > 0.001)
    }

    pub fn anchor(&self) -> Anchor {
        Anchor { scroll_y: self.scroll[1], top: self.page }
    }
}

pub fn write(session: &Session<ViewState>) -> Value {
    let tab = |view: &View<ViewState>, tab: &mut Map<String, Value>| {
        // The Python program expects these in every tab.
        for (key, value) in [
            ("custom_label", Value::Null),
            ("custom_label_anchor_scroll_y", json!(0.0)),
            ("custom_label_anchor_top_line", json!(1)),
        ] {
            tab.entry(key).or_insert(value);
        }
        tab.insert("state".into(), view.state.write());
    };
    Value::Object(session.to_json(tab))
}

pub fn read(session: &Value) -> Option<Session<ViewState>> {
    if session.get("tabs").is_some_and(Value::is_array) {
        return Session::from_json(session, |_, tab| ViewState::read(&tab["state"]));
    }
    // Older files hold the state of a single view.
    let known = ["page", "scale", "scrollTop", "scrollRatio", "layout"];
    known.iter().any(|key| session.get(key).is_some()).then(|| {
        let mut found = Session::default();
        found.current_mut().state = ViewState::read(session);
        found
    })
}

/// Whether a session holds more than an untouched document has.
pub fn worth_keeping(session: &Session<ViewState>) -> bool {
    session.views.len() > 1 || session.views.iter().any(|v| v.label.is_some() || v.state.is_moved())
}

/// Whether a saved session gets the views badge in the tree.
pub fn has_badge(session: &Value) -> bool {
    let tabs = session["tabs"].as_array().map(Vec::as_slice).unwrap_or_default();
    let named = |tab: &Value| tab["custom_label"].as_str().is_some_and(|label| !label.trim().is_empty());
    tabs.len() > 1 || tabs.iter().any(named)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_survive_saving() {
        let mut session = Session::<ViewState>::default();
        assert!(!worth_keeping(&session));
        let state = ViewState {
            pages: Pages::Three,
            scale: Scale::Number(1.25),
            page: 12,
            page_count: 80,
            scroll: [0.0, 5210.5],
            ratio: [0.0, 0.1432],
            offset: Some(-0.25),
        };
        session.current_mut().state = state;
        assert!(worth_keeping(&session) && !has_badge(&write(&session)));
        session.add(ViewState::default());
        session.set_label(2, "Start", state.anchor());
        let saved = write(&session);
        assert_eq!(saved["tabs"][0]["custom_label"], Value::Null);
        assert_eq!(saved["tabs"][0]["state"]["layout"], "three-up");
        assert_eq!(saved["tabs"][0]["state"]["scale"], "1.25");
        assert_eq!(saved["tabs"][1]["custom_label_anchor_top_line"], 12);
        assert_eq!(read(&saved), Some(session));
        assert!(has_badge(&saved));
    }

    #[test]
    fn older_and_damaged_sessions() {
        let old = read(&json!({ "page": 4, "scale": "page-width", "scrollTop": 900 })).unwrap();
        assert_eq!((old.views.len(), old.current().state.page, old.current().state.scroll[1]), (1, 4, 900.0));
        assert!(worth_keeping(&old));
        assert_eq!(read(&json!({ "tabs": [] })), None);
        assert_eq!(read(&json!("x")), None);
        let odd = read(&json!({ "tabs": [{ "view_id": 1, "state": { "scale": "auto", "page": -3, "scrollRatio": 7 } }] }));
        let state = odd.unwrap().current().state;
        assert_eq!((state.scale, state.page, state.ratio[1]), (Scale::PageWidth, 1, 1.0));
        assert_eq!(Scale::read(&json!(99)), Scale::Number(10.0));
    }
}
