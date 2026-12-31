//! Offers newer versions of the programs that draw diagrams.
use super::dialogs::{Answer, buttons, modal};
use crate::{
    jobs::Inbox,
    renderers::{self, Update},
};
use eframe::egui::{Context, Grid};

enum News {
    Found(Vec<Update>),
    Installed(Update, Result<(), String>),
}

/// What became of an upgrade, to be told to the user.
pub enum Report {
    Started(String),
    Done(String),
    Failed(String),
}

pub struct Upgrades {
    inbox: Inbox<News>,
    offer: Vec<(Update, bool)>,
}

impl Upgrades {
    /// Looks for newer versions in the background if the program asked for it.
    pub fn new(ctx: &Context) -> Self {
        let inbox = Inbox::new(ctx);
        if renderers::wants_updates() {
            let reply = inbox.reply();
            std::thread::spawn(move || reply.send(News::Found(renderers::find_updates())));
        }
        Self { inbox, offer: Vec::new() }
    }

    pub fn offer(&mut self, updates: Vec<Update>) {
        self.offer = updates.into_iter().map(|update| (update, true)).collect();
    }

    /// Take in results, and ask the user unless something else is `busy`.
    pub fn show(&mut self, ctx: &Context, busy: bool) -> Vec<Report> {
        let mut reports = Vec::new();
        for news in self.inbox.take() {
            match news {
                News::Found(updates) => self.offer(updates),
                News::Installed(update, Ok(())) => {
                    reports.push(Report::Done(format!("{} {} is now used", update.part.name(), update.to)));
                }
                News::Installed(update, Err(error)) => {
                    let (name, from) = (update.part.name(), &update.from);
                    reports.push(Report::Failed(format!("{name} was not upgraded and stays at {from}.\n\n{error}")));
                }
            }
        }
        if busy || self.offer.is_empty() {
            return reports;
        }
        let answer = modal(ctx, "upgrades", "Newer Diagram Renderers", |ui| {
            ui.label("Newer versions of the programs that draw diagrams are available:");
            ui.add_space(6.0);
            Grid::new("upgrades").num_columns(2).spacing([24.0, 6.0]).show(ui, |ui| {
                for (update, wanted) in &mut self.offer {
                    ui.checkbox(wanted, update.part.name());
                    ui.label(format!("{} → {}", update.from, update.to));
                    ui.end_row();
                }
            });
            ui.add_space(6.0);
            ui.label("Each is downloaded and tried out first. If it does not work, the present one stays.");
            let choices = [("Skip These Versions", Answer::Other), ("Not Now", Answer::Cancel), ("Upgrade", Answer::Accept)];
            buttons(ui, &choices)
        });
        if answer == Answer::Open {
            return reports;
        }
        let offer = std::mem::take(&mut self.offer);
        ctx.request_repaint();
        match answer {
            Answer::Accept => {
                let wanted: Vec<Update> = offer.into_iter().filter(|(_, wanted)| *wanted).map(|(u, _)| u).collect();
                if !wanted.is_empty() {
                    let names: Vec<&str> = wanted.iter().map(|u| u.part.name()).collect();
                    reports.push(Report::Started(format!("Upgrading {}...", names.join(", "))));
                    self.install(wanted);
                }
            }
            Answer::Other => renderers::skip(&offer.into_iter().map(|(u, _)| u).collect::<Vec<_>>()),
            _ => {}
        }
        reports
    }

    fn install(&self, wanted: Vec<Update>) {
        let reply = self.inbox.reply();
        std::thread::spawn(move || {
            for update in wanted {
                let result = renderers::install(&update);
                reply.send(News::Installed(update, result));
            }
        });
    }
}
