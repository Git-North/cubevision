//! The cube builder: what a cube looks like solved and how it is now, painted on an unfolded cube, then its solution gone
//! through by hand. No camera, no models, and any stickers. [Claude Opus 5.6, 2026-12-24]

use std::path::PathBuf;

use cube_core::Cube;
use cube_decode::reading::State;
use cube_decode::scan::UNSEEN;
use cube_view::CubeView;
use eframe::egui::{self, Color32, CornerRadius, Key, Sense, Stroke, StrokeKind, pos2, vec2};

use crate::colours::COLOURS;
use crate::guide::Guide;
use crate::painting::Painting;
use crate::theme;
use crate::window::{Next, Screen};

/// The colour of this screen: the one side of the cube no other mode has
pub const BUILD: Color32 = theme::WHITE;
/// A sticker not painted
const BARE: Color32 = Color32::from_rgb(0x36, 0x3A, 0x42);
/// Where each side lies on the unfolded cube, in sides, and its name
const PLACES: [([f32; 2], &str); 6] =
    [([1.0, 0.0], "Top"), ([2.0, 1.0], "Right"), ([1.0, 1.0], "Front"), ([1.0, 2.0], "Bottom"), ([0.0, 1.0], "Left"), ([3.0, 1.0], "Back")];

/// The screen's three pages, one after the other
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Look,
    Now,
    Solve,
}

impl Page {
    const ALL: [(Page, &'static str); 3] =
        [(Page::Look, "1. Your cube solved"), (Page::Now, "2. Your cube now"), (Page::Solve, "3. Solve it")];
}

pub struct BuildScreen {
    pub painting: Painting,
    page: Page,
    /// The colour painted with
    colour: u8,
    /// The moves typed in place of painting
    typed: String,
    cube: CubeView,
    guide: Guide,
}

impl BuildScreen {
    /// `choices`: where it is kept how to solve and which cube (None: nowhere). [Claude Opus 5.6, 2026-12-24]
    pub fn new(choices: Option<PathBuf>) -> Self {
        let guide = Guide::new(choices, false);
        let look = guide.choices.look;
        let mut cube = CubeView::new(Cube::solved());
        cube.quarter_seconds = 0.35;
        BuildScreen {
            painting: Painting::new(look.unwrap_or_else(Painting::usual)),
            // The usual cube needs no painting of what it looks like
            page: if look.is_some() { Page::Look } else { Page::Now },
            colour: 0,
            typed: String::new(),
            cube,
            guide,
        }
    }

    /// The screen with a cube that these turns mixed: to look at it. [Claude Opus 5.6, 2026-12-24]
    pub fn mixed(turns: &str, choices: Option<PathBuf>) -> Self {
        let mut screen = BuildScreen::new(choices);
        screen.painting.mix(turns);
        screen.page = Page::Now;
        screen
    }

    /// Whether a page can be opened: how the cube is needs what it looks like, and the solution needs both.
    /// [Claude Opus 5.6, 2026-12-24]
    fn ready(&self, page: Page) -> bool {
        match page {
            Page::Look => true,
            Page::Now => self.painting.look_done(),
            Page::Solve => self.painting.whole().is_some(),
        }
    }

    /// Another page. The cube painted is kept on leaving its page: the live mode follows it too. [Claude Opus 5.6, 2026-12-24]
    fn open(&mut self, page: Page, ctx: &egui::Context) {
        if !self.ready(page) || page == self.page {
            return;
        }
        if self.page == Page::Look {
            self.keep_look();
        }
        self.page = page;
        if let (Page::Solve, Some(state)) = (page, self.painting.whole()) {
            self.guide.set_kind(self.painting.kind().clone());
            self.guide.solve(&state, ctx);
        }
    }

    /// Keeps what the cube looks like, if it is all painted. [Claude Opus 5.6, 2026-12-24]
    fn keep_look(&mut self) {
        let look = self.painting.look_done().then_some(self.painting.look);
        if look.is_some() {
            self.guide.choices.look = look.filter(|_| !self.painting.kind().is_usual());
            self.guide.save();
        }
    }

    /// What: the colours to paint with, each with how many stickers it has, and one that takes paint away.
    /// [Claude Opus 5.6, 2026-12-24]
    fn palette(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(8.0, 8.0);
            for (colour, name) in COLOURS.iter().enumerate().map(|(i, name)| (i as u8, *name)).chain([(UNSEEN, "none")]) {
                let has = Painting::count(&self.painting.look, colour);
                let told = match (self.page, colour) {
                    (_, UNSEEN) => "Erase".to_owned(),
                    (Page::Look, _) => format!("{has} {name}"),
                    _ => format!("{} of {has} {name}", Painting::count(self.painting.filled(), colour)),
                };
                let over = self.page == Page::Now && colour != UNSEEN && Painting::count(self.painting.filled(), colour) > has;
                let words = if over { theme::ERROR_TEXT } else { theme::TEXT };
                let galley = ui.painter().layout_no_wrap(told, egui::FontId::new(13.5, theme::medium()), words);
                let (rect, response) = ui.allocate_exact_size(vec2(galley.size().x + 44.0, 34.0), Sense::click());
                let chosen = self.colour == colour;
                let edge = if chosen {
                    theme::TEXT
                } else if response.hovered() {
                    theme::FAINT
                } else {
                    theme::LINE
                };
                let fill = if chosen { theme::RAISED } else { theme::PANEL };
                ui.painter().rect(rect, CornerRadius::same(7), fill, Stroke::new(1.5_f32, edge), StrokeKind::Inside);
                let swatch = egui::Rect::from_center_size(pos2(rect.left() + 18.0, rect.center().y), vec2(18.0, 18.0));
                ui.painter().rect_filled(swatch, CornerRadius::same(4), sticker(colour));
                ui.painter().galley(pos2(rect.left() + 34.0, rect.center().y - galley.size().y / 2.0), galley, words);
                if response.on_hover_text(if colour == UNSEEN { "Key 0".to_owned() } else { format!("Key {}", colour + 1) }).clicked() {
                    self.colour = colour;
                }
            }
        });
        let keys = [Key::Num0, Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6];
        if !typing(ui.ctx())
            && let Some(pressed) = ui.input(|i| keys.iter().position(|key| i.key_pressed(*key)))
        {
            self.colour = if pressed == 0 { UNSEEN } else { pressed as u8 - 1 };
        }
    }

    /// The page on what the cube looks like solved. [Claude Opus 5.6, 2026-12-24]
    fn look(&mut self, ui: &mut egui::Ui) {
        let intro = "Is yours a usual cube? Then go on to step 2. If some of its stickers are different, paint it here the way it looks when it's solved.";
        ui.add(egui::Label::new(theme::muted(intro)).wrap());
        ui.horizontal_wrapped(|ui| {
            for (name, look) in [("Usual cube", Painting::usual()), ("Blue opposite white", Painting::blue_opposite_white())] {
                if ui.selectable_label(self.painting.look == look, name).clicked() {
                    self.painting.set_look(look);
                }
            }
        });
        self.palette(ui);
        if let Some(sticker) = net(ui, &self.painting.look, &self.painting.look) {
            self.painting.paint_look(sticker, self.colour);
        }
    }

    /// The page on how the cube is now. [Claude Opus 5.6, 2026-12-24]
    fn now(&mut self, ui: &mut egui::Ui) {
        let middle = |side: usize| COLOURS.get(self.painting.look[side * 9 + 4] as usize).copied().unwrap_or("grey");
        let intro = format!(
            "Hold your cube with {} on top and {} in front, and paint what you see. Stickers that can only have one colour fill in by themselves, with a dot.",
            middle(0),
            middle(2)
        );
        ui.add(egui::Label::new(theme::muted(intro)).wrap());
        ui.horizontal(|ui| {
            if ui.button("Clear").on_hover_text("Take all the paint away").clicked() {
                self.painting.clear();
            }
            let valid = crate::colours::scramble(&self.typed).is_ok();
            let width = (ui.available_width() - 90.0).clamp(120.0, 360.0);
            let field = ui.add(theme::field(&mut self.typed, "Or type the moves that mixed it: R U2 F' …").desired_width(width));
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            if (ui.add_enabled(valid, egui::Button::new("Use")).clicked() || enter) && valid {
                self.painting.mix(&self.typed);
            }
        });
        self.palette(ui);
        if let Some(sticker) = net(ui, &self.painting.now, self.painting.filled()) {
            self.painting.paint_now(sticker, self.colour);
        }
    }

    /// The solution: the cube on the left with the buttons that go through it, the guide on the right.
    /// [Claude Opus 5.6, 2026-12-24]
    fn solution(&mut self, ui: &mut egui::Ui) {
        // Fresh news first: the cube and the panel then show the same solution
        self.guide.heed();
        self.guide.dress(&mut self.cube);
        self.cube.read = None;
        let (width, height) = (ui.available_width(), ui.available_height());
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(vec2(width * 0.5, height), egui::Layout::top_down(egui::Align::Center), |ui| {
                ui.set_width(width * 0.5);
                self.cube.show(ui, (width * 0.5).min(height - 60.0));
                self.buttons(ui);
            });
            ui.vertical(|ui| {
                egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.guide.panel(ui));
            });
        });
    }

    /// The buttons that go through the solution, and their keys. [Claude Opus 5.6, 2026-12-24]
    fn buttons(&mut self, ui: &mut egui::Ui) {
        let (made, all) = (self.guide.made(), self.guide.len());
        let (free, focused) = (!typing(ui.ctx()), ui.ctx().memory(|memory| memory.focused().is_some()));
        // The space bar presses the button clicked last, so it is only heeded where there is none
        let (ahead, back, first) = ui.input(|i| {
            let ahead = i.key_pressed(Key::ArrowRight) || (!focused && i.key_pressed(Key::Space));
            (ahead, i.key_pressed(Key::ArrowLeft), i.key_pressed(Key::Home))
        });
        ui.horizontal(|ui| {
            ui.add_space((ui.available_width() - 330.0).max(0.0) / 2.0);
            if ui.add_enabled(made > 0, egui::Button::new("Start")).on_hover_text("Back to the first move (Home)").clicked()
                || (free && first)
            {
                self.guide.go(0);
            }
            if ui.add_enabled(made > 0, egui::Button::new("Back")).on_hover_text("Left arrow").clicked() || (free && back) {
                self.guide.back();
            }
            if theme::primary(ui, made < all, "Next", BUILD).on_hover_text("Right arrow or space").clicked() || (free && ahead) {
                self.guide.next();
            }
            if all > 0 {
                ui.label(theme::muted(format!("{made} of {all}")));
            }
        });
    }

    /// What: the painted cube in space beside the page it is painted on, how far the painting is, and the button that goes on;
    /// the page it leads to. Why here and not under the unfolded cube: in a small window that is out of sight.
    /// [Claude Opus 5.6, 2026-12-24]
    fn beside(&mut self, ui: &mut egui::Ui) -> Option<Page> {
        let colours = if self.page == Page::Look { self.painting.look } else { *self.painting.filled() };
        (self.cube.read, self.cube.hint) = (Some(colours), None);
        let side = ui.available_width().min(ui.available_height() - 210.0).max(80.0);
        self.cube.show(ui, side);
        ui.label(theme::faint("Drag the cube to look at its other sides"));
        ui.add_space(6.0);
        if self.page == Page::Look {
            self.look_stands(ui);
        } else {
            self.now_stands(ui);
        }
        let (next, name) = if self.page == Page::Look { (Page::Now, "Next: your cube now") } else { (Page::Solve, "Solve it") };
        theme::primary(ui, self.ready(next), name, BUILD).clicked().then_some(next)
    }

    /// What is to be said of the solved cube as painted. [Claude Opus 5.6, 2026-12-24]
    fn look_stands(&self, ui: &mut egui::Ui) {
        let words = if !self.painting.look_done() {
            Some("Paint every sticker to go on.")
        } else if !self.painting.kind().told_by_middles {
            Some("Two middles have the same colour, so the camera can't follow this cube. You can still solve it here.")
        } else if !self.painting.kind().is_usual() {
            Some("Live mode will follow this cube too, until you choose the usual one again.")
        } else {
            None
        };
        if let Some(words) = words {
            ui.add(egui::Label::new(theme::muted(words)).wrap());
        }
    }

    /// How far the cube is painted as it is now, or why it cannot be. [Claude Opus 5.6, 2026-12-24]
    fn now_stands(&self, ui: &mut egui::Ui) {
        match (self.painting.problem(), self.painting.missing()) {
            (Some(problem), _) => {
                theme::banner(ui, theme::ERROR, "No turns lead to this cube", |ui| {
                    ui.add(egui::Label::new(problem).wrap());
                });
            }
            (None, 0) => drop(ui.label(egui::RichText::new("This cube can be solved.").color(theme::GOOD))),
            (None, 1) => drop(ui.label(theme::muted("1 sticker to go."))),
            (None, left) => drop(ui.label(theme::muted(format!("{left} stickers to go.")))),
        }
    }
}

impl Screen for BuildScreen {
    /// The page open, with the ways to the others on top. [Claude Opus 5.6, 2026-12-24]
    fn show(&mut self, ctx: &egui::Context) -> Next {
        let escape = ctx.input(|i| i.key_pressed(Key::Escape));
        let mut open = None;
        let home = theme::top_bar(ctx, "Cube builder", BUILD, |ui| {
            for (page, name) in Page::ALL.into_iter().rev() {
                if ui.add_enabled(self.ready(page), egui::Button::selectable(self.page == page, name)).clicked() {
                    open = Some(page);
                }
            }
        });
        let frame = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin::symmetric(18, 8));
        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            if self.page == Page::Solve {
                self.solution(ui);
                return;
            }
            let (width, height) = (ui.available_width(), ui.available_height());
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(vec2(width * 0.62, height), egui::Layout::top_down(egui::Align::LEFT), |ui| {
                    ui.set_width(width * 0.62);
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| if self.page == Page::Look { self.look(ui) } else { self.now(ui) });
                });
                ui.vertical_centered(|ui| open = self.beside(ui).or(open));
            });
        });
        if let Some(page) = open {
            self.open(page, ctx);
        }
        if home || escape { Next::Home } else { Next::Stay }
    }

    /// The cube painted is kept, and a search under way ends. [Claude Opus 5.6, 2026-12-24]
    fn leave(&mut self) {
        if self.page == Page::Look {
            self.keep_look();
        }
        self.guide.forget();
    }
}

/// Whether a text is being typed. Why not whether anything has the focus: a button clicked keeps it, and the keys were dead
/// from then on. [Claude Opus 5.6, 2026-12-24]
fn typing(ctx: &egui::Context) -> bool {
    ctx.memory(|memory| memory.focused()).is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some())
}

/// A sticker's colour on the unfolded cube. [Claude Opus 5.6, 2026-12-24]
fn sticker(colour: u8) -> Color32 {
    if colour == UNSEEN { BARE } else { theme::sticker_colour(colour) }
}

/// What: an unfolded cube to paint on. `painted`: what was painted; `shown`: that and what follows from it, told apart by a dot.
/// The sticker painted now: under the mouse while its button is down, so that several can be painted in one go.
/// [Claude Opus 5.6, 2026-12-24]
fn net(ui: &mut egui::Ui, painted: &State, shown: &State) -> Option<usize> {
    // As high as is left of the page too: in the smallest window the bottom side was cut off
    let high = ui.clip_rect().bottom() - ui.cursor().top() - 6.0;
    let cell = ((ui.available_width() - 12.0) / 12.6).min(high / 9.4).clamp(24.0, 46.0);
    let (rect, response) = ui.allocate_exact_size(vec2(cell * 12.6, cell * 9.4), Sense::click_and_drag());
    let pointer = response.interact_pointer_pos().filter(|_| response.is_pointer_button_down_on() || response.clicked());
    let mut under = None;
    for i in 0..54 {
        let ([x, y], name) = PLACES[i / 9];
        let corner = rect.min + vec2(x, y) * (cell * 3.2) + vec2((i % 3) as f32, (i % 9 / 3) as f32) * cell;
        let place = egui::Rect::from_min_size(corner, vec2(cell, cell));
        if pointer.is_some_and(|at| place.contains(at)) {
            under = Some(i);
        }
        let hovered = response.hover_pos().is_some_and(|at| place.contains(at));
        let edge = if hovered { theme::TEXT } else { theme::PLASTIC };
        let colour = sticker(shown[i]);
        ui.painter().rect(place.shrink(1.0), CornerRadius::same(4), colour, Stroke::new(1.5_f32, edge), StrokeKind::Inside);
        if painted[i] != shown[i] {
            ui.painter().circle_filled(place.center(), cell * 0.12, theme::PLASTIC);
        }
        if i % 9 == 4 {
            let ink = if shown[i] == UNSEEN { theme::TEXT } else { Color32::BLACK };
            let font = egui::FontId::new((cell * 0.25).max(8.0), theme::medium());
            ui.painter().text(place.center(), egui::Align2::CENTER_CENTER, name, font, ink);
        }
    }
    under
}
