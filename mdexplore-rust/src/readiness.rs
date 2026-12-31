//! The readiness questionnaire: showing the answers given so far.
use crate::dom::{Dom, Id, ROOT};

pub const AREAS: usize = 7;
/// Scores 1 to 5 for each area (0 is not rated); the last entry is 1 once the
/// analysis request was asked for.
pub type Answers = [u8; AREAS + 1];
/// The area number that stands for the request button.
pub const REQUEST: u32 = AREAS as u32;

const INTERPRETATIONS: [&str; 3] = [
    "Foundational readiness is limited. Focus the initial effort on reliable engineering practices, governance, and a small controlled pilot rather than broad agent autonomy.",
    "There is a workable foundation for a structured pilot. Address the weaker areas before scaling across teams.",
    "The organization appears reasonably positioned for structured pilots and selective expansion, subject to evidence from actual delivery outcomes.",
];

/// Apply a click; choosing the same score again removes it.
pub fn answer(answers: &mut Answers, area: u32, score: u32) {
    if area == REQUEST {
        answers[AREAS] = u8::from(answers[..AREAS].iter().all(|r| *r > 0));
    } else if let (Some(own), 1..=5) = (answers[..AREAS].get_mut(area as usize), score) {
        *own = if u32::from(*own) == score { 0 } else { score as u8 };
        answers[AREAS] = 0;
    }
}

pub fn fill(dom: &mut Dom, answers: &Answers) {
    let widgets: Vec<Id> =
        dom.elements(ROOT).into_iter().filter(|id| dom.attr(*id, "data-aigile-readiness") == Some("1")).collect();
    for widget in widgets {
        fill_one(dom, widget, answers);
    }
}

fn fill_one(dom: &mut Dom, widget: Id, answers: &Answers) {
    let parts = dom.elements(widget);
    let find = |dom: &Dom, name: &str| parts.iter().copied().find(|id| dom.attr(*id, name).is_some());
    let areas: Vec<Id> = parts.iter().copied().filter(|id| dom.attr(*id, "data-aigile-area").is_some()).collect();
    let (ratings, rated) = (&answers[..AREAS], answers[..AREAS].iter().filter(|r| **r > 0).count());
    if areas.len() != AREAS {
        return;
    }
    let mut names = Vec::new();
    for (area, rating) in areas.iter().zip(ratings) {
        let inside = dom.elements(*area);
        let name = inside.iter().find(|id| dom.tag(**id) == "strong").map(|id| dom.text_content(*id));
        names.push(name.unwrap_or_default());
        let score = inside.into_iter().find(|id| dom.attr(*id, "data-aigile-area-score").is_some());
        if let (Some(score), true) = (score, *rating > 0) {
            set_text(dom, score, format!("{rating} / 5"));
        }
    }
    let total: u32 = ratings.iter().map(|r| u32::from(*r)).sum();
    let complete = rated == AREAS;
    let set = |dom: &mut Dom, name: &str, text: String| {
        if let Some(id) = find(dom, name) {
            set_text(dom, id, text);
        }
    };
    set(dom, "data-aigile-total", if complete { format!("{total}/35") } else { format!("{rated}/7") });
    set(dom, "data-aigile-total-label", if complete { "Overall score" } else { "Areas rated" }.into());
    if !complete {
        return;
    }
    dom.set_attr(widget, "data-aigile-complete", "true");
    let level = if total < 18 { 0 } else { usize::from(total >= 28) + 1 };
    set(dom, "data-aigile-interpretation", INTERPRETATIONS[level].into());
    if let Some(list) = find(dom, "data-aigile-priorities") {
        let mut order: Vec<usize> = (0..AREAS).collect();
        order.sort_by_key(|n| ratings[*n]);
        for area in order.into_iter().take(3) {
            let entry = dom.append_element(list, "div", vec![("class".into(), "aigile-priority".into())]);
            let name = dom.append_element(entry, "span", Vec::new());
            dom.append_text(name, names[area].clone());
            let value = dom.append_element(entry, "strong", Vec::new());
            dom.append_text(value, format!(" {}/5", ratings[area]));
        }
    }
    if answers[AREAS] == 1 {
        let report: Vec<String> = names.iter().zip(ratings).map(|(name, rating)| format!("{name}: {rating}/5")).collect();
        let request = format!(
            "Using my AIgile organizational readiness self-assessment ratings - {} - recommend my top strategic \
             investments, organizational risks, and a tailored 90-day implementation plan.",
            report.join("; ")
        );
        set(dom, "data-aigile-request", request);
    }
}

fn set_text(dom: &mut Dom, id: Id, text: String) {
    for child in dom.nodes[id].children.clone() {
        dom.detach(child);
    }
    dom.append_text(id, text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_change_and_complete_the_widget() {
        let mut answers = Answers::default();
        answer(&mut answers, REQUEST, 0);
        answer(&mut answers, 0, 4);
        answer(&mut answers, 1, 2);
        answer(&mut answers, 1, 2);
        answer(&mut answers, 9, 2);
        answer(&mut answers, 2, 6);
        assert_eq!(answers, [4, 0, 0, 0, 0, 0, 0, 0]);
        let area = |n: usize| {
            format!("<div data-aigile-area=\"{n}\"><strong>A{n}</strong><span data-aigile-area-score>Not rated</span></div>")
        };
        let html = format!(
            "<section data-aigile-readiness=\"1\"><strong data-aigile-total>0/7</strong><span data-aigile-total-label>Areas rated</span>{}<p data-aigile-interpretation></p><div data-aigile-priorities></div><div data-aigile-request></div></section>",
            (0..7).map(area).collect::<String>()
        );
        let shown = |answers: &Answers| {
            let mut dom = Dom::parse(&html);
            fill(&mut dom, answers);
            dom.text_content(ROOT)
        };
        assert!(shown(&answers).starts_with("1/7Areas ratedA04 / 5A1Not rated"));
        for (area, score) in [(1, 3), (2, 1), (3, 5), (4, 5), (5, 1), (6, 2)] {
            answer(&mut answers, area, score);
        }
        answer(&mut answers, REQUEST, 0);
        let text = shown(&answers);
        assert!(text.starts_with("21/35Overall score"), "{text}");
        assert!(text.contains("There is a workable foundation"));
        assert!(text.contains("A2 1/5A5 1/5A6 2/5"));
        assert!(text.contains("ratings - A0: 4/5; A1: 3/5; A2: 1/5;"));
        answer(&mut answers, 0, 1);
        assert!(!shown(&answers).contains("Using my AIgile"));
    }
}
