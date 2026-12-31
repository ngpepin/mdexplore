//! The views (tabs) of one document and where each of them is.
use crate::ui::tabs::{MAX_VIEWS, clean_label, next_slot};
use serde_json::{Map, Value, json};

const SLOTS: u64 = 8;

/// The place a named view returns to: a scroll offset and a line or page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchor {
    pub scroll_y: f64,
    pub top: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct View<S> {
    pub id: u64,
    pub sequence: u64,
    pub color_slot: usize,
    pub label: Option<String>,
    /// Set for named views only.
    pub anchor: Option<Anchor>,
    pub state: S,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Session<S> {
    pub views: Vec<View<S>>,
    pub active: u64,
    next_id: u64,
    next_sequence: u64,
    next_color: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Closed {
    /// The only view is kept.
    Refused,
    /// The only view is kept, without its name.
    LabelCleared,
    Removed,
}

/// A position in a Markdown document.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub scroll_y: f64,
    pub top_line: u32,
}

impl Default for Place {
    fn default() -> Self {
        Self { scroll_y: 0.0, top_line: 1 }
    }
}

impl<S: Clone + Default> Default for Session<S> {
    fn default() -> Self {
        let first = View { id: 1, sequence: 1, color_slot: 0, label: None, anchor: None, state: S::default() };
        Self { views: vec![first], active: 1, next_id: 2, next_sequence: 2, next_color: 1 }
    }
}

impl<S: Clone + Default> Session<S> {
    fn index(&self, id: u64) -> usize {
        self.views.iter().position(|v| v.id == id).unwrap_or(0)
    }

    pub fn view(&self, id: u64) -> &View<S> {
        &self.views[self.index(id)]
    }

    pub fn view_mut(&mut self, id: u64) -> &mut View<S> {
        let index = self.index(id);
        &mut self.views[index]
    }

    pub fn current(&self) -> &View<S> {
        self.view(self.active)
    }

    pub fn current_mut(&mut self) -> &mut View<S> {
        self.view_mut(self.active)
    }

    /// Whether the tab bar is worth showing.
    pub fn has_tabs(&self) -> bool {
        self.views.len() > 1 || self.views[0].label.is_some()
    }

    /// Add a view that starts at `state` and make it current; `None` when full.
    pub fn add(&mut self, state: S) -> Option<u64> {
        if self.views.len() >= MAX_VIEWS {
            return None;
        }
        let used: Vec<usize> = self.views.iter().map(|v| v.color_slot).collect();
        let (color_slot, next) = next_slot(&used, self.next_color);
        let (id, sequence) = (self.next_id, self.next_sequence);
        self.next_id += 1;
        self.next_sequence += 1;
        self.next_color = next;
        self.views.push(View { id, sequence, color_slot, label: None, anchor: None, state });
        self.active = id;
        Some(id)
    }

    pub fn close(&mut self, id: u64) -> Closed {
        let index = self.index(id);
        if self.views.len() == 1 {
            let view = &mut self.views[0];
            view.anchor = None;
            return if view.label.take().is_some() { Closed::LabelCleared } else { Closed::Refused };
        }
        self.views.remove(index);
        if self.active == id {
            self.active = self.views[index.min(self.views.len() - 1)].id;
        }
        Closed::Removed
    }

    pub fn move_to(&mut self, id: u64, to: usize) {
        let view = self.views.remove(self.index(id));
        self.views.insert(to.min(self.views.len()), view);
    }

    /// Name a view, or remove its name. A new name takes `here` as its beginning.
    /// Returns the name used and whether it was shortened.
    pub fn set_label(&mut self, id: u64, text: &str, here: Anchor) -> (Option<String>, bool) {
        let (label, shortened) = clean_label(text);
        let view = self.view_mut(id);
        if label.is_none() {
            view.anchor = None;
        } else if view.label != label || view.anchor.is_none() {
            view.anchor = Some(here);
        }
        view.label = label.clone();
        (label, shortened)
    }

    /// Write the parts both programs share; `state` adds what a view shows.
    pub fn to_json(&self, state: impl Fn(&View<S>, &mut Map<String, Value>)) -> Map<String, Value> {
        let mut tabs = Vec::new();
        for view in &self.views {
            let mut tab = Map::new();
            tab.insert("view_id".into(), json!(view.id));
            tab.insert("sequence".into(), json!(view.sequence));
            tab.insert("color_slot".into(), json!(view.color_slot));
            if let Some(label) = &view.label {
                let anchor = view.anchor.unwrap_or(Anchor { scroll_y: 0.0, top: 1 });
                tab.insert("custom_label".into(), json!(label));
                tab.insert("custom_label_anchor_scroll_y".into(), json!(anchor.scroll_y));
                tab.insert("custom_label_anchor_top_line".into(), json!(anchor.top));
            }
            state(view, &mut tab);
            tabs.push(Value::Object(tab));
        }
        let mut session = Map::new();
        session.insert("active_view_id".into(), json!(self.active));
        session.insert("next_view_id".into(), json!(self.next_id));
        session.insert("next_view_sequence".into(), json!(self.next_sequence));
        session.insert("next_tab_color_index".into(), json!(self.next_color));
        session.insert("tabs".into(), Value::Array(tabs));
        session
    }

    /// Read a saved session; unusable tabs are skipped, `None` if none is left.
    pub fn from_json(session: &Value, state: impl Fn(u64, &Value) -> S) -> Option<Self> {
        let mut views: Vec<View<S>> = Vec::new();
        for tab in session.get("tabs")?.as_array()?.iter().filter(|t| t.is_object()) {
            let Some(id) = integer(&tab["view_id"]).and_then(|id| u64::try_from(id).ok()) else { continue };
            if views.iter().any(|v| v.id == id) {
                continue;
            }
            let sequence = integer(&tab["sequence"]).map_or(views.len() as u64 + 1, |s| s.max(1) as u64);
            let slot = integer(&tab["color_slot"]).and_then(|s| u64::try_from(s).ok()).filter(|s| *s < SLOTS);
            let color_slot = slot.unwrap_or((sequence - 1) % SLOTS) as usize;
            let label = tab["custom_label"].as_str().and_then(|l| clean_label(l).0);
            let anchor = label.as_ref().map(|_| Anchor {
                scroll_y: number(&tab["custom_label_anchor_scroll_y"]),
                top: line(&tab["custom_label_anchor_top_line"]),
            });
            views.push(View { id, sequence, color_slot, label, anchor, state: state(id, tab) });
        }
        let first = views.first()?.id;
        let wanted = integer(&session["active_view_id"]).and_then(|id| u64::try_from(id).ok());
        let active = wanted.filter(|id| views.iter().any(|v| v.id == *id)).unwrap_or(first);
        let next = |key: &str, least: u64| integer(&session[key]).map_or(least, |v| (v.max(0) as u64).max(least));
        let last_id = views.iter().map(|v| v.id).max().unwrap_or(0);
        let last_sequence = views.iter().map(|v| v.sequence).max().unwrap_or(0);
        Some(Self {
            active,
            next_id: next("next_view_id", last_id + 1),
            next_sequence: next("next_view_sequence", last_sequence + 1),
            next_color: (next("next_tab_color_index", 0) % SLOTS) as usize,
            views,
        })
    }
}

/// Numbers are also accepted as text, as older versions wrote them.
pub fn integer(value: &Value) -> Option<i64> {
    match value {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f as i64)),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

pub fn number(value: &Value) -> f64 {
    let number = match value {
        Value::String(text) => text.trim().parse().ok(),
        value => value.as_f64(),
    };
    number.filter(|n| n.is_finite()).unwrap_or(0.0)
}

fn line(value: &Value) -> u32 {
    integer(value).map_or(1, |v| v.clamp(1, u32::MAX.into()) as u32)
}

/// A Markdown document's session as `.mdexplore-views.json` holds it.
pub fn markdown_to_json(session: &Session<Place>, layout: usize, zoom: f64) -> Value {
    let mut out = session.to_json(|_, _| {});
    let states = session.views.iter().map(|view| {
        let place = json!({ "scroll_y": view.state.scroll_y, "top_line": view.state.top_line });
        (view.id.to_string(), place)
    });
    out.insert("view_states".into(), Value::Object(states.collect()));
    out.insert("preview".into(), json!({ "layout": layout, "zoom_factor": zoom }));
    Value::Object(out)
}

pub fn markdown_from_json(session: &Value) -> Option<Session<Place>> {
    let states = session.get("view_states")?.as_object()?;
    Session::from_json(session, |id, _| {
        let place = states.get(&id.to_string());
        place.map_or_else(Place::default, |place| Place {
            scroll_y: number(&place["scroll_y"]).max(0.0),
            top_line: line(&place["top_line"]),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_are_added_named_and_closed() {
        let mut session = Session::<Place>::default();
        assert!(!session.has_tabs());
        assert_eq!(session.close(1), Closed::Refused);
        let second = session.add(Place { scroll_y: 40.0, top_line: 7 }).unwrap();
        assert_eq!((second, session.active, session.current().color_slot), (2, 2, 1));
        let here = Anchor { scroll_y: 40.0, top: 7 };
        assert_eq!(session.set_label(2, "Intro\n", here), (Some("Intro ".into()), false));
        session.set_label(2, "Intro ", Anchor { scroll_y: 90.0, top: 9 });
        assert_eq!(session.current().anchor, Some(here));
        session.move_to(2, 0);
        assert_eq!(session.views[0].id, 2);
        assert_eq!(session.close(1), Closed::Removed);
        assert_eq!(session.close(2), Closed::LabelCleared);
        assert!(!session.has_tabs());
        for _ in 0..7 {
            assert!(session.add(Place::default()).is_some());
        }
        assert_eq!(session.add(Place::default()), None);
    }

    #[test]
    fn closing_the_current_view_selects_its_right_neighbour() {
        let mut session = Session::<Place>::default();
        session.add(Place::default());
        session.add(Place::default());
        session.active = 2;
        session.close(2);
        assert_eq!(session.active, 3);
        session.close(3);
        assert_eq!(session.active, 1);
    }

    #[test]
    fn json_round_trip_and_repair() {
        let mut session = Session::<Place>::default();
        session.add(Place { scroll_y: 12.5, top_line: 3 });
        session.set_label(2, "Here", Anchor { scroll_y: 1.0, top: 2 });
        let saved = markdown_to_json(&session, 3, 1.2);
        assert_eq!(markdown_from_json(&saved), Some(session));
        assert_eq!(crate::store::view_display_state(Some(&saved)), (3, 1.2));

        let damaged = json!({
            "active_view_id": 99,
            "tabs": [{"view_id": "x"}, {"view_id": 4, "color_slot": 77, "sequence": 3}, {"view_id": 4}, 5],
            "view_states": {"4": {"scroll_y": "nan", "top_line": -3}},
        });
        let session = markdown_from_json(&damaged).unwrap();
        assert_eq!((session.active, session.views.len(), session.views[0].color_slot), (4, 1, 2));
        assert_eq!(session.views[0].state, Place::default());
        assert_eq!((session.next_id, session.next_sequence), (5, 4));
        assert_eq!(markdown_from_json(&json!({"tabs": [], "view_states": {}})), None);
    }
}
