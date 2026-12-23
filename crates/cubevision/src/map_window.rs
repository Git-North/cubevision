//! The map screen: the cube as a graph, chapter by chapter, with maps drawn from any steps to click through, and the last
//! solve's cross next to the shortest one. [Claude Opus 5.6, 2026-12-23]

use cube_core::Cube;
use cube_teach::map::order;
use cube_teach::{Cross, Lesson, Map, Part, chapters};
use cube_view::CubeView;
use eframe::egui;

use crate::demo::Demo;
use crate::theme;
use crate::window::{Next, Screen};

/// The colour of this screen
pub const MAP: egui::Color32 = egui::Color32::from_rgb(0x2B, 0xC4, 0xC4);
/// The most points drawn: more than this is a cloud
const MOST: usize = 420;

/// The ring of a point: near the solved cube light, far from it deep
fn ring_colour(steps: usize, far: usize) -> egui::Color32 {
    let share = steps as f32 / far.max(1) as f32;
    let mix = |from: u8, to: u8| (from as f32 + (to as f32 - from as f32) * share) as u8;
    egui::Color32::from_rgb(mix(0xE8, 0x2A), mix(0xF6, 0x7B), mix(0xF2, 0xC8))
}

/// A map on the screen, a point of it chosen
struct Drawn {
    map: Map,
    places: Vec<[f32; 2]>,
    chosen: usize,
    cube: CubeView,
}

impl Drawn {
    fn new(steps: &[&str]) -> Self {
        let map = Map::of(steps, MOST);
        let places = map.places();
        Drawn { map, places, chosen: 0, cube: CubeView::new(Cube::solved()) }
    }

    /// To another point: along a line when there is one, so that the turn is seen
    fn choose(&mut self, to: usize) {
        let from = self.chosen;
        let line = self.map.lines.iter().find(|&&(a, b, _)| (a, b) == (from, to));
        match line {
            Some(&(_, _, by)) => self.map.by[by].split_whitespace().for_each(|token| self.cube.play(token)),
            None => self.cube.set(self.map.points[to].cube.clone()),
        }
        self.chosen = to;
    }

    /// The map in a square, its lines and points; the point under the mouse when it is clicked
    fn draw(&mut self, ui: &mut egui::Ui, side: f32) {
        let (rect, response) = ui.allocate_exact_size(egui::Vec2::splat(side), egui::Sense::click());
        if !ui.is_rect_visible(rect) {
            return;
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 10.0, theme::PANEL);
        let at = |i: usize| rect.center() + egui::vec2(self.places[i][0], self.places[i][1]) * (side / 2.0 - 16.0);
        let many = self.map.points.len();
        let faint = theme::FAINT.gamma_multiply(if many > 150 { 0.25 } else { 0.55 });
        for &(a, b, _) in &self.map.lines {
            painter.line_segment([at(a), at(b)], egui::Stroke::new(1.0_f32, faint));
        }
        // The shortest way from the solved cube to the point chosen
        let mut to = self.chosen;
        while let Some((from, _)) = self.map.points[to].from {
            painter.line_segment([at(from), at(to)], egui::Stroke::new(3.0_f32, theme::WARNING));
            to = from;
        }
        let far = self.map.points.last().map_or(0, |point| point.steps);
        let size = (side / (many as f32).sqrt() * 0.16).clamp(2.0, 7.0);
        let near = |mouse: egui::Pos2| {
            let nearest = (0..many).min_by(|&a, &b| at(a).distance(mouse).total_cmp(&at(b).distance(mouse)));
            nearest.filter(|&i| at(i).distance(mouse) < size + 8.0)
        };
        for (i, point) in self.map.points.iter().enumerate() {
            painter.circle_filled(at(i), size, ring_colour(point.steps, far));
        }
        painter.circle_stroke(at(0), size + 3.0, egui::Stroke::new(2.0_f32, theme::GOOD));
        painter.circle_stroke(at(self.chosen), size + 3.0, egui::Stroke::new(2.5_f32, theme::WARNING));
        let under = response.hover_pos().and_then(near);
        if let Some(i) = under {
            painter.circle_stroke(at(i), size + 2.0, egui::Stroke::new(2.0_f32, theme::TEXT));
            let way = self.map.way(i);
            let words = if way.is_empty() { "The solved cube".to_owned() } else { way.join(" ") };
            response.clone().on_hover_text_at_pointer(words);
        }
        if response.clicked()
            && let Some(i) = under
        {
            self.choose(i);
        }
    }

    /// The map, and beside it the cube of the point chosen with the ways that lead on
    fn show(&mut self, ui: &mut egui::Ui) {
        let rings = self.map.rings();
        let counted = format!("{} positions{}", self.map.points.len(), if self.map.whole { "" } else { ", closest to solved" });
        let rings: Vec<String> = rings.iter().map(usize::to_string).collect();
        ui.add(egui::Label::new(theme::faint(format!("{counted}. By number of steps from solved: {}", rings.join(", ")))).wrap());
        let side = (ui.available_width() * 0.6).clamp(200.0, 430.0);
        ui.horizontal_top(|ui| {
            self.draw(ui, side);
            ui.vertical(|ui| {
                let cube = ui.available_width().min(side * 0.6);
                self.cube.show(ui, cube);
                let way = self.map.way(self.chosen).join(" ");
                let steps = self.map.points[self.chosen].steps;
                let words = if steps == 0 { "This is the solved cube.".to_owned() } else { format!("{steps} from solved: {way}") };
                ui.add(egui::Label::new(theme::muted(words)).wrap());
                let mut to = None;
                // Every step from here, as a button; few enough that they fit
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                    for (by, step) in self.map.by.iter().enumerate() {
                        let line = self
                            .map
                            .lines
                            .iter()
                            .find(|&&(a, b, step)| step == by && (a == self.chosen || b == self.chosen && self.goes_back(a, b, by)));
                        let there = line.map(|&(a, b, _)| if a == self.chosen { b } else { a });
                        if ui.add_enabled(there.is_some(), egui::Button::new(step).small()).clicked() {
                            to = there;
                        }
                    }
                });
                if let Some(to) = to {
                    self.choose(to);
                }
            });
        });
    }

    /// Whether a line drawn from `a` to `b` is walked back by the same step (a half turn is)
    fn goes_back(&self, a: usize, b: usize, by: usize) -> bool {
        self.map.points[b].cube.apply(&self.map.by[by]) == self.map.points[a].cube
    }
}

/// What: the cross of a solve next to the shortest one. Why kept as words and numbers: the replay hands them over, and the
/// screen only shows them.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossFound {
    /// The colour of the cross made (faces U R F D L B)
    pub colour: usize,
    /// The turns it took, and how far the cross was before each of them and after the last
    pub made: Vec<String>,
    pub left: Vec<usize>,
    /// A shortest one, as turns of the faces named as in `made`
    pub best: Vec<String>,
    /// The same as it is told: named by how the solve was held
    pub written: String,
    /// The nearest cross of any colour: its colour and its turns
    pub nearest: (usize, usize),
}

pub const COLOURS: [&str; 6] = ["white", "red", "green", "yellow", "orange", "blue"];

/// What: how a solve's cross went, from the cube it started on and its turns (faces named by their centres). None when no
/// cross was made.
pub fn cross_of(start: &Cube, turns: &[String]) -> Option<CrossFound> {
    let cross = Cross::get();
    let mut cube = start.clone();
    let first = cross.each_colour(&cube);
    let mut far = vec![first];
    let mut done = None;
    for (i, turn) in turns.iter().enumerate() {
        cube = cube.apply(turn);
        let each = cross.each_colour(&cube);
        far.push(each);
        if let Some(colour) = (0..6).find(|&colour| each[colour].is_some_and(|(left, _)| left == 0)) {
            done = Some((colour, i + 1));
            break;
        }
    }
    let (colour, made) = done?;
    let hold = first[colour]?.1;
    let best = cross.best(&cube_teach::held(start, hold)?)?;
    // From the hold the cross was looked at in, back to faces named by their centres
    let named = |turn: &str| {
        let face = "URFDLB".find(&turn[..1]).unwrap_or(0);
        let centre = Cube::solved().apply(hold).color(face, 1, 1) as usize;
        format!("{}{}", &"URFDLB"[centre..=centre], &turn[1..])
    };
    let best: Vec<String> = best.into_iter().map(named).collect();
    let nearest = (0..6).filter_map(|colour| Some((colour, first[colour]?.0))).min_by_key(|&(_, turns)| turns)?;
    Some(CrossFound {
        colour,
        made: turns[..made].to_vec(),
        left: far.iter().filter_map(|each| Some(each[colour]?.0)).collect(),
        written: best.join(" "),
        best,
        nearest,
    })
}

/// The cross of a solve as a way down: how far it was from done after each turn, next to the shortest one
pub fn cross_chart(ui: &mut egui::Ui, found: &CrossFound, height: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 8.0, theme::PANEL);
    let most = found.left.iter().copied().max().unwrap_or(1).max(1);
    let turns = found.made.len().max(found.best.len()).max(1);
    let inside = rect.shrink2(egui::vec2(18.0, 16.0));
    let at = |turn: usize, left: usize| {
        egui::pos2(
            inside.left() + turn as f32 / turns as f32 * inside.width(),
            inside.bottom() - left as f32 / most as f32 * inside.height(),
        )
    };
    for left in 0..=most {
        painter.line_segment([at(0, left), at(turns, left)], egui::Stroke::new(1.0_f32, theme::LINE.gamma_multiply(0.7)));
    }
    let line = |points: Vec<egui::Pos2>, colour: egui::Color32| {
        for two in points.windows(2) {
            painter.line_segment([two[0], two[1]], egui::Stroke::new(2.5_f32, colour));
        }
        for &point in &points {
            painter.circle_filled(point, 4.0, colour);
        }
    };
    line((0..=found.best.len()).map(|i| at(i, found.best.len() - i)).collect(), theme::GOOD);
    line(found.left.iter().enumerate().map(|(i, &left)| at(i, left)).collect(), MAP);
}

/// A button for each turn of a face, one that mixes the cube, and one that has it solved again
fn turn_it(ui: &mut egui::Ui, view: &mut CubeView) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
        for turn in ["U", "U'", "R", "R'", "F", "F'", "D", "D'", "L", "L'", "B", "B'"] {
            if theme::chip(ui, turn, theme::Chip::Done).clicked() {
                view.play(turn);
            }
        }
    });
    ui.horizontal(|ui| {
        if ui.button("Mix it up").clicked() {
            "R2 D L' F2 U B' R D2 F' L".split_whitespace().for_each(|turn| view.play(turn));
        }
        if ui.button("Solved cube").clicked() {
            view.set(Cube::solved());
        }
    });
}

pub struct MapScreen {
    chapter: usize,
    drawn: Vec<Drawn>,
    /// The cubes shown with their circles, in the chapter's order
    circles: Vec<Demo>,
    /// Steps typed in, to draw one's own map of
    typed: String,
    own: Option<Drawn>,
    wrong: Option<String>,
}

impl Default for MapScreen {
    fn default() -> Self {
        let mut screen =
            MapScreen { chapter: 0, drawn: Vec::new(), circles: Vec::new(), typed: "R U R' U'".to_owned(), own: None, wrong: None };
        screen.go(0);
        screen
    }
}

impl MapScreen {
    /// The chapter after the last is the one where any map can be drawn
    fn go(&mut self, chapter: usize) {
        self.chapter = chapter;
        let parts = chapters().get(chapter).map_or(&[][..], |chapter| &chapter.parts);
        self.drawn = parts
            .iter()
            .filter_map(
                |part| if let Part::Map { steps, .. } = part { Some(steps.iter().map(String::as_str).collect::<Vec<_>>()) } else { None },
            )
            .map(|steps| Drawn::new(&steps))
            .collect();
        self.circles = parts
            .iter()
            .filter_map(|part| if let Part::Circles { moves, .. } = part { Some(Demo::new(Cube::solved(), moves)) } else { None })
            .map(|mut demo| {
                demo.circles = Some(true);
                demo
            })
            .collect();
        if chapter == chapters().len() && self.own.is_none() {
            self.draw_own();
        }
    }

    /// Draws the map of these steps, commas between them, as if they were typed in
    pub fn draw(&mut self, steps: &str) {
        self.typed = steps.to_owned();
        self.draw_own();
    }

    fn draw_own(&mut self) {
        let steps: Vec<&str> = self.typed.split(',').map(str::trim).filter(|step| !step.is_empty()).collect();
        self.wrong = None;
        for step in &steps {
            if let Err(e) = crate::colours::scramble(step) {
                self.wrong = Some(format!("{e:#}").replace("the scramble", "a step"));
            }
        }
        if steps.is_empty() || steps.len() > 18 {
            self.wrong = Some("Enter 1 to 18 steps with commas between them.".to_owned());
        }
        if self.wrong.is_none() {
            self.own = Some(Drawn::new(&steps));
        }
    }

    fn read(&mut self, ui: &mut egui::Ui, chapter: &'static Lesson) {
        ui.label(theme::strong(&chapter.title, 24.0));
        let (mut drawn, mut circles) = (self.drawn.iter_mut(), self.circles.iter_mut());
        for part in &chapter.parts {
            match part {
                Part::Text(text) => {
                    ui.add(egui::Label::new(egui::RichText::new(text).size(15.5)).wrap());
                }
                Part::Map { words, .. } => {
                    let Some(drawn) = drawn.next() else { continue };
                    ui.label(theme::muted(words));
                    drawn.show(ui);
                }
                Part::Circles { moves, words } => {
                    let Some(demo) = circles.next() else { continue };
                    theme::card(ui, None, |ui| {
                        ui.label(theme::muted(words));
                        let side = ((ui.available_width() - 10.0) / 2.0).clamp(180.0, 340.0);
                        demo.show(ui, side);
                        if moves.is_empty() {
                            turn_it(ui, &mut demo.view);
                        }
                    });
                }
                Part::Show { .. } | Part::Set(_) => {}
            }
        }
    }

    fn own(&mut self, ui: &mut egui::Ui) {
        ui.label(theme::strong("Draw your own map", 24.0));
        ui.add(egui::Label::new(egui::RichText::new("Type the moves you want to allow, with commas between them. You can use single turns or whole algorithms. The map shows every position you can reach.").size(15.5)).wrap());
        ui.horizontal(|ui| {
            let typed = ui.add(theme::field(&mut self.typed, "R2, U2").desired_width((ui.available_width() - 110.0).max(120.0)));
            let enter = typed.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if theme::primary(ui, true, "Draw it", MAP).clicked() || enter {
                self.draw_own();
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(theme::faint("Try:"));
            for steps in ["R, U2", "R2, F2", "M2, E2, S2", "F R U R' U' F'", "R U R' U' R' F R2 U' R' U' R U R' F'", "M U"] {
                if ui.small_button(steps).clicked() {
                    self.typed = steps.to_owned();
                    self.draw_own();
                }
            }
        });
        if let Some(wrong) = &self.wrong {
            ui.label(theme::wrong(wrong));
        }
        if let Some(own) = &mut self.own {
            if let [one] = &own.map.by[..] {
                ui.label(theme::muted(format!("It comes back after {} times.", order(one))));
            }
            own.show(ui);
        }
    }
}

impl Screen for MapScreen {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        let escape = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        let home = theme::top_bar(ctx, "The cube's map", MAP, |_| ());
        let frame = |left, right| egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left, right, top: 4, bottom: 10 });
        let list = egui::SidePanel::left("chapters").frame(frame(14, 6)).show_separator_line(false).resizable(false);
        list.exact_width((ctx.screen_rect().width() * 0.24).clamp(215.0, 300.0)).show(ctx, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let mut go = None;
            for (i, name) in chapters().iter().map(|chapter| chapter.title.as_str()).chain(["Draw your own map"]).enumerate() {
                if theme::entry(ui, self.chapter == i, name, "") {
                    go = Some(i);
                }
            }
            if let Some(chapter) = go {
                self.go(chapter);
            }
        });
        egui::CentralPanel::default().frame(frame(12, 18)).show(ctx, |ui| {
            egui::ScrollArea::vertical().id_salt(self.chapter).auto_shrink([false, false]).show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(780.0));
                ui.spacing_mut().item_spacing.y = 10.0;
                match chapters().get(self.chapter) {
                    Some(chapter) => self.read(ui, chapter),
                    None => self.own(ui),
                }
            });
        });
        if home || escape { Next::Home } else { Next::Stay }
    }

    fn leave(&mut self) {}
}
