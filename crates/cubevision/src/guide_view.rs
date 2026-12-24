//! The guide drawn: how to solve, which algorithms to use, the solution's moves, and the teacher. A panel for any screen: the
//! live mode shows it beside the camera's picture, the cube builder beside its cube. [Claude Opus 5.6, 2026-12-24]

use cube_solve::algos::Allowed;
use cube_solve::follow::Place;
use cube_solve::plan::Does;
use cube_teach::{Set, sets};
use eframe::egui;

use crate::choices::{MOST_FREE, Method};
use crate::colours::COLOURS;
use crate::guide::Guide;
use crate::learn_window::picture;
use crate::theme::{self, Chip};

/// The teacher's colour: the learning screen's, lighter, as that one was hard to read on a banner
const TEACHER: egui::Color32 = egui::Color32::from_rgb(0xC2, 0x98, 0xF8);
/// The side of a case's picture among those to choose from
const CASE: f32 = 58.0;

impl Guide {
    /// The whole panel. What stands still comes first, the moves last, as they may be many. [Claude Opus 5.6, 2026-12-24]
    pub fn panel(&mut self, ui: &mut egui::Ui) {
        self.heed();
        let ctx = ui.ctx().clone();
        if self.methods(ui) {
            self.changed(&ctx);
        }
        if let Some(told) = self.told.clone() {
            ui.add(egui::Label::new(theme::wrong(told)).wrap());
        }
        self.standing_line(ui);
        if let Some(free) = self.needs_free() {
            // "Found": not every solution there is was tried
            let headline = match self.choices.allowed.free {
                0 => "No solution without free moves was found".to_owned(),
                1 => "No solution with 1 free move or none was found".to_owned(),
                most => format!("No solution with {most} free moves or fewer was found"),
            };
            let mut allow = false;
            theme::banner(ui, theme::WARNING, &headline, |ui| {
                ui.add(egui::Label::new(format!("The fewest found with these algorithms is {free}.")).wrap());
                allow = ui.button(format!("Allow {free}")).clicked();
            });
            if allow {
                self.choices.allowed.free = free;
                self.changed(&ctx);
            }
        }
        if self.anew {
            ui.add(egui::Label::new(theme::muted("Your cube was too far from the last solution, so this is a new one.")).wrap());
        }
        if self.choices.teach {
            self.teacher(ui);
        } else {
            self.wrong_turn(ui);
        }
        self.moves(ui);
    }

    /// What: how to solve, and with what. Whether a choice was changed that needs another solution. [Claude Opus 5.6, 2026-12-24]
    fn methods(&mut self, ui: &mut egui::Ui) -> bool {
        let before = (self.choices.method, self.choices.prove, self.choices.allowed.clone());
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.choices.method, Method::Fewest, "Fewest moves");
            ui.selectable_value(&mut self.choices.method, Method::Algorithms, "With algorithms");
            ui.add_space(8.0);
            let teacher = ui.toggle_value(&mut self.choices.teach, "Teacher");
            if teacher.on_hover_text("Shows the next turn on the cube, and says what to do and why").changed() {
                self.save();
            }
            let (word, about) = match self.choices.method {
                Method::Fewest => ("Options", "How long to search"),
                Method::Algorithms => ("Choose algorithms", "Which algorithms to use, how many free moves, and the colour of the cross"),
            };
            ui.toggle_value(&mut self.options, word).on_hover_text(about);
        });
        // Not always there: in a small window they pushed the next turn out of sight
        if !self.options {
            return before != (self.choices.method, self.choices.prove, self.choices.allowed.clone());
        }
        match self.choices.method {
            Method::Fewest => {
                ui.checkbox(&mut self.choices.prove, "Keep searching until no shorter solution is left")
                    .on_hover_text("Uses most of the processor. It can take minutes when a cube needs 18 moves or more.");
            }
            Method::Algorithms => {
                ui.horizontal_wrapped(|ui| {
                    ui.label(theme::muted("Cross"));
                    let name = |side: Option<u8>| side.map_or("Any colour", |side| COLOURS[self.colour(side) as usize]);
                    let mut cross = self.choices.allowed.cross;
                    egui::ComboBox::from_id_salt("cross").selected_text(name(cross)).width(110.0).show_ui(ui, |ui| {
                        for side in [None].into_iter().chain((0..6).map(Some)) {
                            ui.selectable_value(&mut cross, side, name(side));
                        }
                    });
                    self.choices.allowed.cross = cross;
                    ui.add_space(8.0);
                    ui.label(theme::muted("Free moves, at most"));
                    ui.add(egui::DragValue::new(&mut self.choices.allowed.free).range(0..=MOST_FREE).speed(0.1))
                        .on_hover_text("Moves that aren't part of an algorithm: the cross, and turning the top into place");
                });
                self.algorithms(ui);
            }
        }
        before != (self.choices.method, self.choices.prove, self.choices.allowed.clone())
    }

    /// The sets and their cases, each to be switched on or off. [Claude Opus 5.6, 2026-12-24]
    fn algorithms(&mut self, ui: &mut egui::Ui) {
        for (i, set) in sets().iter().enumerate().filter(|(_, set)| Allowed::known().any(|known| known.id == set.id)) {
            self.set(ui, i, set);
        }
        ui.separator();
    }

    /// A set: its switch, how many of its cases are on, and these when it is open. [Claude Opus 5.6, 2026-12-24]
    fn set(&mut self, ui: &mut egui::Ui, i: usize, set: &'static Set) {
        let allowed = &mut self.choices.allowed;
        let mut on = allowed.sets.contains(&set.id);
        let used = set.cases.iter().filter(|case| !allowed.without.contains(&Allowed::key(set, case))).count();
        ui.horizontal(|ui| {
            // A ring round the box and a larger tick: on and off looked alike
            (ui.spacing_mut().icon_width, ui.spacing_mut().icon_width_inner, ui.spacing_mut().icon_spacing) = (22.0, 14.0, 10.0);
            ui.visuals_mut().widgets.inactive.bg_stroke = egui::Stroke::new(1.5_f32, if on { theme::GOOD } else { theme::FAINT });
            let name = egui::RichText::new(&set.name).color(if on { theme::TEXT } else { theme::MUTED });
            if ui.checkbox(&mut on, name).on_hover_text(&set.about).changed() {
                if on {
                    allowed.sets.insert(set.id.clone())
                } else {
                    allowed.sets.remove(&set.id)
                };
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let open = self.open == Some(i);
                if ui.selectable_label(open, format!("{used} of {} cases", set.cases.len())).clicked() {
                    self.open = (!open).then_some(i);
                }
            });
        });
        if self.open != Some(i) {
            return;
        }
        ui.horizontal(|ui| {
            if ui.button("All").clicked() {
                allowed.without.retain(|key| !key.starts_with(&format!("{}/", set.id)));
            }
            if ui.button("None").clicked() {
                allowed.without.extend(set.cases.iter().map(|case| Allowed::key(set, case)));
            }
            ui.label(theme::faint("Click a case to switch it on or off"));
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
            for case in &set.cases {
                let key = Allowed::key(set, case);
                let uses = !allowed.without.contains(&key);
                let (rect, response) = ui.allocate_exact_size(egui::Vec2::splat(CASE + 8.0), egui::Sense::click());
                if ui.is_rect_visible(rect) {
                    let edge = if uses { theme::GOOD } else { theme::LINE };
                    ui.painter().rect(rect, 6.0, theme::PANEL, egui::Stroke::new(1.5_f32, edge), egui::StrokeKind::Inside);
                    let mut inside = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(4.0)));
                    picture(&mut inside, set, case, CASE, egui::Sense::hover());
                    if !uses {
                        ui.painter().rect_filled(rect.shrink(2.0), 5.0, theme::PANEL.gamma_multiply(0.72));
                    }
                }
                let word = if uses { "on" } else { "off" };
                if response.on_hover_text(format!("{}: {word}", case.name)).clicked() {
                    if uses {
                        allowed.without.insert(key)
                    } else {
                        allowed.without.remove(&key)
                    };
                }
            }
        });
    }

    /// How the solution stands, with a sign of work while it is searched. [Claude Opus 5.6, 2026-12-24]
    fn standing_line(&mut self, ui: &mut egui::Ui) {
        let standing = self.standing();
        if standing.is_empty() {
            return;
        }
        ui.horizontal(|ui| {
            if self.searching() {
                ui.add(egui::Spinner::new().size(16.0));
            }
            ui.add(egui::Label::new(egui::RichText::new(standing).font(egui::FontId::new(15.0, theme::medium()))).wrap());
        });
    }

    /// What: a wrong turn told, and the way back. Said with the teacher switched off too: the moves on the screen are then not
    /// those to make. [Claude Opus 5.6, 2026-12-24]
    fn wrong_turn(&self, ui: &mut egui::Ui) {
        match self.place() {
            Place::Off(..) => {
                theme::banner(ui, theme::WARNING, "That turn wasn't the next one", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label("To get back:");
                        for (written, side) in self.mend() {
                            theme::chip_in(ui, &written, theme::sticker_colour(self.colour(side)), Chip::Now);
                        }
                    });
                });
            }
            Place::Lost if !self.finished() => {
                ui.add(egui::Label::new(theme::muted("Hold still for a moment and you'll get a new solution.")).wrap());
            }
            _ => {}
        }
    }

    /// What: the teacher: which step this is, what it does, how to hold the cube, and the next turn in words.
    /// [Claude Opus 5.6, 2026-12-24]
    fn teacher(&self, ui: &mut egui::Ui) {
        let Some(plan) = self.plan() else { return };
        if self.finished() {
            if !self.is_empty() {
                theme::banner(ui, theme::GOOD, "Your cube is solved", |ui| ui.label("Every turn is made."));
            }
            return;
        }
        if matches!(self.place(), Place::Off(..) | Place::Lost) {
            self.wrong_turn(ui);
            return;
        }
        let Some((number, _)) = self.step_of(self.made()) else { return };
        let step = &plan.steps[number];
        let (name, does) = self.purpose(step);
        let headline = if step.does == Does::Fewest { name } else { format!("Step {} of {}: {name}", number + 1, plan.steps.len()) };
        theme::banner(ui, TEACHER, &headline, |ui| {
            ui.horizontal_wrapped(|ui| {
                let half: Vec<(String, u8)> = self.mend();
                if half.is_empty() {
                    let turns = step_turns(self);
                    turns.into_iter().for_each(|(written, colour)| drop(theme::chip_in(ui, &written, colour, Chip::Now)));
                    ui.label(self.saying().unwrap_or_default());
                } else {
                    for (written, side) in half {
                        theme::chip_in(ui, &written, theme::sticker_colour(self.colour(side)), Chip::Now);
                    }
                    ui.label("The turn isn't finished yet.");
                }
            });
            if let Some(holding) = self.holding() {
                ui.add(egui::Label::new(holding).wrap());
            }
            // Said once: there is nothing to it after the first turn
            if step.does != Does::Fewest || self.made() == 0 {
                ui.add(egui::Label::new(theme::noted(does)).wrap());
            }
        });
    }

    /// What: the solution's moves, step by step, those made in light and the next one filled. By hand a click on one goes
    /// there. [Claude Opus 5.6, 2026-12-24]
    fn moves(&mut self, ui: &mut egui::Ui) {
        let Some(plan) = self.plan() else { return };
        let (mut now, camera) = (self.now_turns(), self.with_camera());
        if matches!(self.place(), Place::Off(..) | Place::Lost) {
            // The way back comes first: no move of the plan is the next one
            now.end = now.start;
        }
        let (mut first, mut go) = (0, None);
        for step in &plan.steps {
            let turns = first..first + step.turns.len();
            if step.does != Does::Fewest {
                let free = if step.free > 0 { format!(", {} free", step.free) } else { String::new() };
                let (name, colour) = (self.purpose(step).0, if turns.contains(&now.start) { theme::TEXT } else { theme::MUTED });
                ui.add_space(2.0);
                ui.label(egui::RichText::new(format!("{name}{free}")).size(13.0).color(colour));
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                for (i, turn) in turns.clone().zip(&step.turns) {
                    let kind = match i {
                        i if i < now.start => Chip::Done,
                        i if now.contains(&i) => Chip::Now,
                        _ => Chip::Ahead,
                    };
                    let colour = Guide::turned_side(turn).map_or(theme::FAINT, |side| theme::sticker_colour(self.colour(side)));
                    if theme::chip_in(ui, &turn.written, colour, kind).clicked() && !camera {
                        go = Some(i);
                    }
                }
            });
            first = turns.end;
        }
        if let Some(turn) = go {
            self.go(turn);
        }
    }
}

/// The next turns with their colours. [Claude Opus 5.6, 2026-12-24]
fn step_turns(guide: &Guide) -> Vec<(String, egui::Color32)> {
    let Some(plan) = guide.plan() else { return Vec::new() };
    let all: Vec<_> = plan.steps.iter().flat_map(|step| &step.turns).collect();
    let colour = |side: Option<u8>| side.map_or(theme::FAINT, |side| theme::sticker_colour(guide.colour(side)));
    guide.now_turns().filter_map(|turn| all.get(turn)).map(|turn| (turn.written.clone(), colour(Guide::turned_side(turn)))).collect()
}
