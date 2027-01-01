//! A document together with its loaded pictures: what both the preview and
//! the PDF writer lay out and draw.
use crate::{
    flow::{self, Bx, Flow, Kind},
    layout::{Laid, Natural, Sizes, layout},
    markdown::{Document, MediaSource},
    media::{self, Drawers, Loaded},
    style::{Family, Ink, TextStyle, Theme},
    text::{Gap, NO_RAW, Shaper, TextBuilder},
};
use std::{path::Path, sync::Arc};

/// Text shown in place of a picture that is loading or could not be shown.
pub fn label(shaper: &mut Shaper, text: &str, ink: Ink, mono: bool, width: f32) -> Laid {
    let style = TextStyle {
        family: if mono { Family::Mono } else { Family::Sans },
        size: 13.0,
        line_height: 1.4,
        ink,
        pre: true,
        ..Default::default()
    };
    let mut builder = TextBuilder::new(style.clone());
    builder.push(text, NO_RAW, &style);
    let block = builder.finish(shaper, Gap::Paragraph);
    struct Fixed;
    impl Sizes for Fixed {
        fn media(&self, _: usize) -> Natural {
            Natural { w: 0.0, h: 0.0, baseline: None, em: false, capped: false, label: false }
        }
        fn diagram(&self, _: usize, _: f32) -> f32 {
            0.0
        }
    }
    let mut flow = Flow { boxes: vec![Bx::new(Kind::Text(Box::new(block)))], links: Vec::new() };
    layout(&mut flow, width, &Fixed)
}

pub fn extent(laid: &Laid) -> f32 {
    laid.lines.iter().map(|l| l.rect.right()).fold(0.0, f32::max)
}

#[derive(Clone)]
pub struct Slot {
    pub loaded: Loaded,
    pub label: Option<Arc<Laid>>,
    /// Two renderers can draw this.
    pub has_choice: bool,
}

impl Slot {
    pub fn new(shaper: &mut Shaper, media: &crate::markdown::Media, loaded: Loaded) -> Self {
        let label = match &loaded {
            Loaded::Failed(message) => {
                let message = message.trim();
                Some(match &media.source {
                    MediaSource::Math { tex, .. } => label(shaper, tex, Ink::Error, true, 700.0),
                    MediaSource::Mermaid(_) => {
                        label(shaper, &format!("Mermaid render failed: {message}"), Ink::Error, false, 760.0)
                    }
                    MediaSource::PlantUml(_) => {
                        label(shaper, &format!("PlantUML render failed: {message}"), Ink::Error, false, 760.0)
                    }
                    MediaSource::Svg(_) => {
                        label(shaper, &format!("SVG render failed: {message}"), Ink::Error, false, 760.0)
                    }
                    MediaSource::Image(link) => {
                        let name = if media.alt.is_empty() {
                            link.chars().take(80).collect()
                        } else {
                            media.alt.clone()
                        };
                        label(shaper, &name, Ink::FgFaded(70), false, 400.0)
                    }
                })
            }
            Loaded::Pending if media.source.is_diagram() => {
                Some(label(shaper, "Rendering diagram…", Ink::FgFaded(70), false, 400.0))
            }
            _ => None,
        };
        let has_choice = matches!(media.source, MediaSource::Mermaid(_)) && !matches!(loaded, Loaded::Pending);
        Self { loaded, label: label.map(Arc::new), has_choice }
    }

    /// Size including the frame drawn around a label.
    pub fn natural(&self) -> Natural {
        match &self.label {
            Some(label) => Natural {
                w: extent(label) + 12.0,
                h: label.height + 6.0,
                baseline: Some(3.0 + 13.5),
                em: false,
                capped: false,
                label: true,
            },
            None => self.loaded.natural(),
        }
    }
}

/// Load every picture of a document using several threads.
pub fn load_all(doc: &Document, base: &Path, theme: Theme, drawers: &Drawers, threads: usize) -> Vec<Loaded> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::OnceLock<Loaded>> = doc.media.iter().map(|_| Default::default()).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, 16).min(doc.media.len()) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let (Some(media), Some(slot)) = (doc.media.get(index), results.get(index)) else { break };
                    let _ = slot.set(media::load(&media.source, base, theme, drawers.of(&media.source)));
                }
            });
        }
    });
    results.into_iter().map(|r| r.into_inner().unwrap_or(Loaded::Pending)).collect()
}

pub fn build_flow(doc: &Document, shaper: &mut Shaper, print: bool) -> Flow {
    flow::build(doc, shaper, print)
}
