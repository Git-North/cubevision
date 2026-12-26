//! A cube with a few moves to play on it: a lesson's example, a case, a turn on the circles. Why a file of its own: the
//! learning screen and the map both show them. [Claude Opus 5.6, 2026-12-23]

use cube_core::{Cube, tokenize};
use cube_view::CubeView;
use eframe::egui;

use crate::learn_window::yellow_up;
use crate::theme::{self, Chip};

/// A cube that shows some moves, again and again as asked
pub struct Demo {
    pub view: CubeView,
    start: Cube,
    moves: Vec<String>,
    /// Moves handed to the view
    pub made: usize,
    /// Also as points on nine circles, with the faces named or not
    pub circles: Option<bool>,
}

impl Demo {
    pub fn new(start: Cube, moves: &str) -> Self {
        let mut view = CubeView::new(start.clone());
        view.quarter_seconds = 0.35;
        // A lesson shows a few at once: the painter needs no place on the graphics card for each
        Demo { view, start, moves: tokenize(moves).into_iter().map(str::to_owned).collect(), made: 0, circles: None }
    }

    /// From an example of a lesson: yellow on top
    pub fn of(setup: &str, moves: &str) -> Self {
        Demo::new(yellow_up(&Cube::solved().apply(setup)), moves)
    }

    pub fn restart(&mut self) {
        self.view.set(self.start.clone());
        self.made = 0;
    }

    pub fn play(&mut self) {
        if self.made == self.moves.len() {
            self.restart();
        }
        self.moves[self.made..].iter().for_each(|token| self.view.play(token));
        self.made = self.moves.len();
    }

    pub fn step(&mut self) {
        if self.made < self.moves.len() {
            self.view.play(&self.moves[self.made]);
            self.made += 1;
        }
    }

    /// The cube, and its circles when they are asked for: beside it where there is room, else under it
    fn pictures(&mut self, ui: &mut egui::Ui, side: f32) {
        let gap = ui.spacing().item_spacing.x;
        match self.circles {
            Some(letters) if ui.available_width() >= side * 2.0 + gap => {
                ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), side), egui::Layout::left_to_right(egui::Align::Min), |ui| {
                    ui.add_space((ui.available_width() - side * 2.0 - gap) / 2.0);
                    self.view.show(ui, side);
                    self.view.show_circles(ui, side, letters);
                });
            }
            Some(letters) => {
                ui.vertical_centered(|ui| {
                    self.view.show(ui, side);
                    self.view.show_circles(ui, side, letters);
                });
            }
            None => drop(ui.vertical_centered(|ui| self.view.show(ui, side))),
        }
    }

    /// The cube, its moves, and the buttons that play them
    pub fn show(&mut self, ui: &mut egui::Ui, side: f32) {
        self.pictures(ui, side);
        if self.moves.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
            for (i, token) in self.moves.iter().enumerate() {
                let kind = match i + 1 {
                    n if n == self.made => Chip::Now,
                    n if n < self.made => Chip::Done,
                    _ => Chip::Ahead,
                };
                theme::chip(ui, token, kind);
            }
        });
        ui.horizontal(|ui| {
            if ui.button(if self.made == self.moves.len() { "Again" } else { "Play" }).clicked() {
                self.play();
            }
            if ui.add_enabled(self.made < self.moves.len(), egui::Button::new("One turn")).clicked() {
                self.step();
            }
            if ui.add_enabled(self.made > 0, egui::Button::new("Start")).on_hover_text("Back to the start").clicked() {
                self.restart();
            }
        });
    }
}
