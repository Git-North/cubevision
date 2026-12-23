//! The learning screen: lessons with cubes to watch, the sets of algorithms as sheets of cases, each case with its ways, and
//! practice against the clock. Everything is shown with yellow on top and green in front, as most cubers hold the last
//! layer. [Claude Opus 5.6, 2026-12-23]

use std::path::PathBuf;

use cube_core::{Cube, tokenize};
use cube_teach::{Case, Goal, Lesson, Level, Part, Set, TOP_TURNS, before, length, lessons, set, sets};
use cube_view::{ANY, CubeView, still, top};
use eframe::egui;

use crate::progress::{Known, Progress};
use crate::theme::{self, Chip};
use crate::window::{Next, Screen};

/// The colour of this screen
pub const LEARN: egui::Color32 = egui::Color32::from_rgb(0xB0, 0x7C, 0xF5);

/// What: the same cube with yellow on top and green in front, as if it had been solved from there. Why: the sets hold the
/// cube white on top; the pieces are the same, only their colours are the other way up.
pub fn yellow_up(cube: &Cube) -> Cube {
    let solved = Cube::solved().apply("z2");
    Cube::from_stickers(cube.stickers().map(|sticker| solved.stickers()[sticker as usize]))
}

/// What: the colour numbers a case is drawn with: what its set looks at in colour, all else grey. Why: a case is recognised
/// by what matters to it, and a sheet in full colours hides that.
pub fn drawn(set: &Set, cube: &Cube) -> [u8; 54] {
    let colours = yellow_up(cube).colors();
    let on_top = |sticker: u8| sticker < 9;
    // The last layer's: the top, and the upper row of each side
    let layer = |sticker: u8| on_top(sticker) || (sticker / 9 != 3 && sticker % 9 < 3);
    let corner = |sticker: u8| [0, 2, 6, 8].contains(&(sticker % 9));
    // What the middle slice carries below the top: Roux does not look at it
    let slice = |sticker: u8| matches!((sticker / 9, sticker % 9), (2 | 5, 4 | 7) | (3, 1 | 4 | 7));
    let mut out = colours;
    for (place, colour) in out.iter_mut().enumerate() {
        let sticker = cube.stickers()[place];
        let matters = if !layer(sticker) {
            set.goal != Goal::BlockCorners || !slice(sticker)
        } else {
            match set.goal {
                Goal::Solved => true,
                Goal::TwoLayers => false,
                Goal::TopUp => on_top(sticker),
                Goal::EdgesUp => on_top(sticker) && !corner(sticker),
                Goal::Corners => corner(sticker) || on_top(sticker),
                Goal::BlockCorners => corner(sticker),
            }
        };
        if !matters {
            *colour = ANY;
        }
    }
    out
}

/// What: the turns that set up, on a solved cube, the case `alg` solves, the top then turned by `turn`. Why turns of the
/// faces only: undone as it is, an algorithm that turns the whole cube left it in the hand another way than in the picture,
/// and opened another slot. [Claude Opus 5.6, 2026-12-23]
pub fn set_up(alg: &str, turn: &str) -> String {
    format!("{} {turn}", cube_teach::set_up(alg)).trim().to_owned()
}

/// What: the ways of a case that practice may set it up by, the one learnt only where there is no other. Why not all the others:
/// undone, some of them are the very turns of the one learnt, so the set-up on the screen was the answer. All of them where
/// each would tell. [Claude Opus 5.6, 2026-12-23]
pub fn ways_to_set_up(case: &Case) -> Vec<usize> {
    // The turns of the top at either end only bring the case round
    let turns = |alg: &str| {
        let moves: Vec<_> = alg.split_whitespace().map(str::to_owned).collect();
        let top = |turn: &String| turn.starts_with('U');
        let first = moves.iter().position(|turn| !top(turn)).unwrap_or(0);
        let last = moves.iter().rposition(|turn| !top(turn)).map_or(0, |last| last + 1);
        moves[first.min(last)..last].to_vec()
    };
    let answer = turns(&cube_teach::plain(&case.algs[0]));
    let quiet: Vec<usize> = (0..case.algs.len()).filter(|&way| turns(&set_up(&case.algs[way], "")) != answer).collect();
    match quiet[..] {
        [] => (0..case.algs.len()).collect(),
        [0, _, ..] => quiet[1..].to_vec(),
        _ => quiet,
    }
}

/// The cube in the hand after these turns, begun yellow on top and green in front: what practice shows
pub fn in_hand(setup: &str) -> Cube {
    yellow_up(&Cube::solved().apply(setup))
}

/// A case, small: the top from above for the last layer's sets, the whole cube where a slot is open
fn picture(ui: &mut egui::Ui, set: &Set, case: &Case, side: f32, sense: egui::Sense) -> egui::Response {
    let colours = drawn(set, &case.cube());
    if set.open.is_none() { top(ui, side, &colours, sense) } else { still(ui, side, &colours, sense) }
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Beginner => "Beginner",
        Level::Intermediate => "Intermediate",
        Level::Advanced => "Advanced",
        Level::Expert => "Expert",
    }
}

fn known_colour(known: Known) -> egui::Color32 {
    match known {
        Known::No => theme::LINE,
        Known::Learning => theme::WARNING,
        Known::Yes => theme::GOOD,
    }
}

/// How often a case comes up, in words
fn chance(set: &Set, case: &Case) -> Option<String> {
    let (times, all) = set.chance(case)?;
    Some(match set.goal {
        Goal::TwoLayers => format!("{times} of the {all} ways a pair can lie"),
        _ => {
            let once = all as f32 / times as f32;
            if once.fract() < 0.05 { format!("Comes up once in {once:.0}") } else { format!("Comes up once in {once:.1}") }
        }
    })
}

/// A cube that shows some moves, again and again as asked
struct Demo {
    view: CubeView,
    start: Cube,
    moves: Vec<String>,
    /// Moves handed to the view
    made: usize,
}

impl Demo {
    fn new(start: Cube, moves: &str) -> Self {
        let mut view = CubeView::new(start.clone());
        view.quarter_seconds = 0.35;
        // A lesson shows a few at once: the painter needs no place on the graphics card for each
        Demo { view, start, moves: tokenize(moves).into_iter().map(str::to_owned).collect(), made: 0 }
    }

    /// From an example of a lesson: yellow on top
    fn of(setup: &str, moves: &str) -> Self {
        Demo::new(yellow_up(&Cube::solved().apply(setup)), moves)
    }

    fn restart(&mut self) {
        self.view.set(self.start.clone());
        self.made = 0;
    }

    fn play(&mut self) {
        if self.made == self.moves.len() {
            self.restart();
        }
        self.moves[self.made..].iter().for_each(|token| self.view.play(token));
        self.made = self.moves.len();
    }

    fn step(&mut self) {
        if self.made < self.moves.len() {
            self.view.play(&self.moves[self.made]);
            self.made += 1;
        }
    }

    /// The cube, its moves, and the buttons that play them
    fn show(&mut self, ui: &mut egui::Ui, side: f32) {
        ui.vertical_centered(|ui| self.view.show(ui, side));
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

/// Where the screen is
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    Lesson(usize),
    Set(usize),
}

/// A round of practice
struct Practice {
    case: usize,
    /// What sets the case up on a solved cube
    setup: String,
    /// When the clock was started, in the window's time
    started: Option<f64>,
    done: Option<f32>,
}

pub struct LearnScreen {
    progress: Progress,
    file: Option<PathBuf>,
    /// What went wrong with that file, until it is read
    told: Option<String>,
    place: Place,
    /// The cubes of the lesson open, one for each example
    demos: Vec<Demo>,
    /// The case open in a set, which of its ways, and its cube
    case: Option<(usize, usize, Demo)>,
    /// Only the cases being learnt, or not known yet
    only: Option<Known>,
    practice: Option<Practice>,
    random: u64,
}

impl LearnScreen {
    /// `file`: where what was learnt is kept (None: nowhere)
    pub fn new(file: Option<PathBuf>) -> Self {
        let loaded = file.as_deref().map(Progress::load);
        // Not saved over a file that could not be read. [Claude Opus 5.6, 2026-12-23]
        let file = file.filter(|_| loaded.as_ref().is_some_and(|loaded| loaded.save));
        let (progress, told) = loaded.map_or_else(Default::default, |loaded| (loaded.progress, loaded.told));
        let since = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |t| t.as_nanos() as u64);
        let mut screen = LearnScreen {
            progress,
            file,
            told,
            place: Place::Lesson(0),
            demos: Vec::new(),
            case: None,
            only: None,
            practice: None,
            random: since | 1,
        };
        screen.go(Place::Lesson(0));
        screen
    }

    /// The screen open at a set, by its id; at the first lesson when there is no such set
    pub fn at(set: &str, file: Option<PathBuf>) -> Self {
        let mut screen = LearnScreen::new(file);
        if let Some(i) = sets().iter().position(|there| there.id == set) {
            screen.go(Place::Set(i));
        }
        screen
    }

    /// Opens a case of the set shown, by its number
    pub fn open_case(&mut self, case: usize) {
        if let Place::Set(i) = self.place
            && case < sets()[i].cases.len()
        {
            self.open(&sets()[i], case, 0);
        }
    }

    fn go(&mut self, place: Place) {
        (self.place, self.case, self.practice, self.only) = (place, None, None, None);
        self.demos = match place {
            Place::Lesson(i) => {
                let parts = lessons()[i].parts.iter();
                parts
                    .filter_map(|part| if let Part::Show { setup, moves, .. } = part { Some(Demo::of(setup, moves)) } else { None })
                    .collect()
            }
            Place::Set(_) => Vec::new(),
        };
    }

    fn save(&mut self) {
        if let Some(file) = &self.file
            && let Err(e) = self.progress.save(file)
        {
            self.told = Some(format!("What you learnt just now was not saved: {e:#}"));
        }
    }

    fn open(&mut self, set: &Set, case: usize, way: usize) {
        let alg = &set.cases[case].algs[way];
        self.case = Some((case, way, Demo::new(yellow_up(&before(alg)), alg)));
    }

    fn next_random(&mut self) -> f32 {
        // xorshift: enough to choose a case with
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random % 100_000) as f32 / 100_000.0
    }

    /// Another case to practise, those being learnt more often than the others, set up by another way than the one learnt
    fn draw_case(&mut self, set: &Set) {
        let before = self.practice.as_ref().map(|practice| practice.case);
        let learning = set.cases.iter().any(|case| self.progress.of(set, case).known == Known::Learning);
        let weight = |i: usize, case: &Case| {
            let known = self.progress.of(set, case).known;
            let out = (Some(i) == before && set.cases.len() > 1) || (learning && known == Known::No);
            if out { 0.0 } else { self.progress.weight(set, case) }
        };
        let weights: Vec<f32> = set.cases.iter().enumerate().map(|(i, case)| weight(i, case)).collect();
        let whole: f32 = weights.iter().sum();
        // Only one is being learnt, and it was the last: once more
        let case = if whole <= 0.0 {
            before.unwrap_or(0)
        } else {
            let mut left = self.next_random() * whole;
            let found = weights.iter().position(|weight| {
                left -= weight;
                left < 0.0
            });
            found.unwrap_or_else(|| weights.iter().rposition(|&weight| weight > 0.0).unwrap_or(0))
        };
        let ways = ways_to_set_up(&set.cases[case]);
        let way = ways[((self.next_random() * ways.len() as f32) as usize).min(ways.len() - 1)];
        let turn = TOP_TURNS[(self.next_random() * 4.0) as usize % 4];
        let setup = set_up(&set.cases[case].algs[way], turn);
        self.practice = Some(Practice { case, setup, started: None, done: None });
        self.case = None;
    }

    /// The list of lessons and sets on the left
    fn contents(&mut self, ui: &mut egui::Ui) {
        let mut go = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(theme::strong("Lessons", 15.0));
            for (i, lesson) in lessons().iter().enumerate() {
                if theme::entry(ui, self.place == Place::Lesson(i), &lesson.title, "") {
                    go = Some(Place::Lesson(i));
                }
            }
            let mut level = None;
            for (i, set) in sets().iter().enumerate() {
                if level != Some(set.level) {
                    level = Some(set.level);
                    ui.add_space(8.0);
                    ui.label(theme::strong(format!("Algorithms: {}", level_name(set.level).to_lowercase()), 15.0));
                }
                let known = self.progress.known(set);
                if theme::entry(ui, self.place == Place::Set(i), &set.name, &format!("{known}/{}", set.cases.len())) {
                    go = Some(Place::Set(i));
                }
            }
            // The licence of the algorithms asks to go wherever they do. A short heading: this kind is not cut to the list's
            // width, and one too wide pushed the page aside and left a bare strip. [Claude Opus 5.6, 2026-12-23]
            ui.add_space(12.0);
            egui::CollapsingHeader::new(theme::faint("About the algorithms")).show(ui, |ui| {
                ui.add(egui::Label::new(theme::faint(cube_teach::NOTICE)).wrap());
            });
        });
        if let Some(place) = go {
            self.go(place);
        }
    }

    fn lesson(&mut self, ui: &mut egui::Ui, lesson: &'static Lesson) {
        let mut go = None;
        egui::ScrollArea::vertical().id_salt(&lesson.id).auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(720.0));
            ui.spacing_mut().item_spacing.y = 10.0;
            ui.label(theme::strong(&lesson.title, 24.0));
            ui.label(theme::faint(level_name(lesson.level)));
            let mut demos = self.demos.iter_mut();
            for part in &lesson.parts {
                match part {
                    Part::Text(text) => {
                        ui.add(egui::Label::new(egui::RichText::new(text).size(15.5)).wrap());
                    }
                    Part::Show { words, .. } => {
                        let Some(demo) = demos.next() else { continue };
                        theme::card(ui, None, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(theme::muted(words));
                            demo.show(ui, 170.0);
                        });
                    }
                    Part::Map { .. } => {}
                    Part::Set(id) => {
                        if let (Some(there), Some(i)) = (set(id), sets().iter().position(|set| set.id == *id))
                            && ui.button(format!("See the {} cases of {}", there.cases.len(), there.name)).clicked()
                        {
                            go = Some(Place::Set(i));
                        }
                    }
                }
            }
        });
        if let Some(place) = go {
            self.go(place);
        }
    }

    /// A set: what it is for, then its cases by group
    fn set(&mut self, ui: &mut egui::Ui, set: &'static Set) {
        ui.horizontal(|ui| {
            ui.label(theme::strong(&set.name, 24.0));
            ui.label(theme::faint(format!("{} cases, {} known", set.cases.len(), self.progress.known(set))));
        });
        ui.add(egui::Label::new(theme::muted(&set.about)).wrap());
        ui.horizontal_wrapped(|ui| {
            if theme::primary(ui, true, "Practise", LEARN).on_hover_text("Cases one after the other, against the clock").clicked() {
                self.draw_case(set);
            }
            for (only, name) in [(None, "All"), (Some(Known::Learning), "Learning"), (Some(Known::No), "Not yet")] {
                if ui.selectable_label(self.only == only, name).clicked() {
                    self.only = only;
                }
            }
        });
        ui.add_space(4.0);
        let mut open = None;
        egui::ScrollArea::vertical().id_salt(&set.id).auto_shrink([false, false]).show(ui, |ui| {
            // Each group once, where its first case stands: the source has some in two places
            let mut groups: Vec<&str> = Vec::new();
            for case in &set.cases {
                if !groups.contains(&case.group.as_str()) {
                    groups.push(&case.group);
                }
            }
            for group in groups {
                let of_group = |i: &usize| set.cases[*i].group == group;
                let wanted = |i: &usize| self.only.is_none_or(|only| self.progress.of(set, &set.cases[*i]).known == only);
                let shown: Vec<usize> = (0..set.cases.len()).filter(of_group).filter(wanted).collect();
                if shown.is_empty() {
                    continue;
                }
                if !group.is_empty() {
                    ui.label(theme::muted(group));
                }
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                    for i in shown {
                        if self.tile(ui, set, i) {
                            open = Some(i);
                        }
                    }
                });
            }
        });
        if let Some(case) = open {
            self.open(set, case, 0);
        }
    }

    /// One case of a sheet: its picture, its name, a dot for how well it is known. Whether it was clicked
    fn tile(&self, ui: &mut egui::Ui, set: &Set, i: usize) -> bool {
        const SIDE: f32 = 88.0;
        let case = &set.cases[i];
        let (rect, response) = ui.allocate_exact_size(egui::vec2(SIDE + 12.0, SIDE + 32.0), egui::Sense::click());
        if ui.is_rect_visible(rect) {
            let open = self.case.as_ref().is_some_and(|(open, _, _)| *open == i);
            let edge = if open {
                LEARN
            } else if response.hovered() {
                theme::FAINT
            } else {
                egui::Color32::TRANSPARENT
            };
            ui.painter().rect(rect, 8.0, theme::PANEL, egui::Stroke::new(1.5_f32, edge), egui::StrokeKind::Inside);
            let mut inside =
                ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink(6.0)).layout(egui::Layout::top_down(egui::Align::Center)));
            picture(&mut inside, set, case, SIDE, egui::Sense::hover());
            let foot = egui::Rect::from_min_max(egui::pos2(rect.left() + 8.0, rect.bottom() - 24.0), rect.max - egui::vec2(6.0, 4.0));
            let mut words = ui.new_child(egui::UiBuilder::new().max_rect(foot).layout(egui::Layout::left_to_right(egui::Align::Center)));
            words.spacing_mut().item_spacing.x = 5.0;
            let (dot, _) = words.allocate_exact_size(egui::Vec2::splat(8.0), egui::Sense::hover());
            words.painter().circle_filled(dot.center(), 4.0, known_colour(self.progress.of(set, case).known));
            words.add(egui::Label::new(theme::faint(short(set, case))).truncate().selectable(false));
        }
        response.on_hover_text(&case.name).clicked()
    }

    /// The case open: its cube, its ways, how well it is known
    fn detail(&mut self, ui: &mut egui::Ui, set: &'static Set) {
        let Some((i, way, _)) = self.case.as_ref().map(|(i, way, demo)| (*i, *way, demo.made)) else {
            ui.add_space(ui.available_height() * 0.35);
            ui.vertical_centered(|ui| ui.label(theme::muted("Choose a case to see how it is solved.")));
            return;
        };
        let case = &set.cases[i];
        let (mut other, mut save) = (None, false);
        egui::ScrollArea::vertical().id_salt("case").auto_shrink([false, false]).show(ui, |ui| {
            ui.label(theme::title(&case.name));
            if let Some(chance) = chance(set, case) {
                ui.label(theme::faint(chance));
            }
            if let Some((_, _, demo)) = &mut self.case {
                let side = ui.available_width().min(230.0);
                demo.show(ui, side);
            }
            let record = self.progress.of(set, case);
            ui.horizontal(|ui| {
                for known in Known::ALL {
                    if ui.selectable_label(record.known == known, known.label()).clicked() && record.known != known {
                        self.progress.mark(set, case, known);
                        save = true;
                    }
                }
            });
            if let (Some(mean), Some(best)) = (record.mean(), record.best()) {
                ui.label(theme::faint(format!("In practice: {mean:.2} s on average, {best:.2} s at best")));
            }
            ui.add_space(4.0);
            ui.label(theme::muted(if case.algs.len() > 1 { "Ways to solve it" } else { "The way to solve it" }));
            for (n, alg) in case.algs.iter().enumerate() {
                ui.horizontal(|ui| {
                    let text = egui::RichText::new(alg).monospace().size(13.5);
                    let button = egui::Button::selectable(n == way, text).wrap().min_size(egui::vec2(ui.available_width() - 78.0, 30.0));
                    let hover = if n == 0 { "The one most solvers use. Click to see it" } else { "Click to see it, from where it starts" };
                    if ui.add_sized([ui.available_width() - 78.0, 30.0], button).on_hover_text(hover).clicked() {
                        other = Some(n);
                    }
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(theme::faint(format!("{} turns", length(alg))));
                        if ui.add(egui::Button::new(egui::RichText::new("Copy").size(12.0)).small()).clicked() {
                            ui.ctx().copy_text(alg.clone());
                        }
                    });
                });
            }
        });
        if save {
            self.save();
        }
        if let Some(way) = other {
            self.open(set, i, way);
        }
    }

    /// Practice: the case to set up, the clock, then how it is solved
    fn practise(&mut self, ui: &mut egui::Ui, set: &'static Set, now: f64) {
        // The same words as beside a case, for the same marks: "Not yet" here meant "Learning" there. [Claude Opus 5.6, 2026-12-23]
        let (space, known, learning) =
            ui.input(|i| (i.key_pressed(egui::Key::Space), i.key_pressed(egui::Key::K), i.key_pressed(egui::Key::L)));
        let back = ui.horizontal(|ui| {
            ui.label(theme::strong(format!("Practice: {}", set.name), 22.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| ui.button("Back to the cases").clicked()).inner
        });
        if back.inner {
            self.practice = None;
        }
        let Some(practice) = &mut self.practice else { return };
        let case = &set.cases[practice.case];
        ui.add(
            egui::Label::new(theme::muted("From a solved cube, yellow on top and green in front, do these turns. Then solve the case."))
                .wrap(),
        );
        ui.add(egui::Label::new(egui::RichText::new(&practice.setup).monospace().size(20.0)).wrap());
        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            let side = (ui.available_height() - 210.0).clamp(120.0, 260.0);
            still(ui, side, &in_hand(&practice.setup).colors(), egui::Sense::hover());
            let time = practice.done.or(practice.started.map(|started| (now - started) as f32));
            ui.label(theme::strong(format!("{:.2}", time.unwrap_or(0.0)), 44.0));
        });
        let mut finished = None;
        let mut next = false;
        match (practice.started, practice.done) {
            (None, None) => {
                ui.vertical_centered(|ui| {
                    if theme::primary(ui, true, "Start the clock (Space)", LEARN).clicked() || space {
                        practice.started = Some(now);
                    }
                });
            }
            (Some(started), None) => {
                ui.ctx().request_repaint();
                ui.vertical_centered(|ui| {
                    if theme::primary(ui, true, "Solved: stop (Space)", LEARN).clicked() || space {
                        finished = Some((now - started) as f32);
                    }
                });
            }
            (_, Some(_)) => {
                ui.vertical_centered(|ui| {
                    ui.label(theme::title(&case.name));
                    ui.label(egui::RichText::new(&case.algs[0]).monospace().size(16.0));
                });
                ui.horizontal(|ui| {
                    ui.add_space(((ui.available_width() - 330.0) / 2.0).max(0.0));
                    if ui.button(format!("{} (K)", Known::Yes.label())).clicked() || known {
                        self.progress.mark(set, case, Known::Yes);
                        next = true;
                    } else if ui.button(format!("{} (L)", Known::Learning.label())).clicked() || learning {
                        self.progress.mark(set, case, Known::Learning);
                        next = true;
                    } else if theme::primary(ui, true, "Next (Space)", LEARN).clicked() || space {
                        next = true;
                    }
                });
            }
        }
        if let Some(time) = finished {
            practice.done = Some(time);
            self.progress.timed(set, case, time);
            self.save();
        }
        if next {
            self.save();
            self.draw_case(set);
        }
    }
}

/// A case's name where there is little room: without its set's, and without the word all of them have
fn short(set: &Set, case: &Case) -> String {
    let name = case.name.replace(" Permutation", "").replace(&format!("{} ", set.name), "");
    name.split(" (").next().unwrap_or(&name).to_owned()
}

impl Screen for LearnScreen {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        let now = ctx.input(|i| i.time);
        let escape = ctx.input(|i| i.key_pressed(egui::Key::Escape));
        let home = theme::top_bar(ctx, "Learn", LEARN, |_| ());
        let frame = |left, right| egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left, right, top: 4, bottom: 10 });
        let width = ctx.screen_rect().width();
        if let Some(told) = self.told.clone() {
            egui::TopBottomPanel::top("told").frame(frame(14, 16)).show_separator_line(false).show(ctx, |ui| {
                theme::banner(ui, theme::WARNING, "What you learnt", |ui| {
                    ui.add(egui::Label::new(told).wrap());
                    if ui.button("Understood").clicked() {
                        self.told = None;
                    }
                });
            });
        }
        let list = egui::SidePanel::left("contents").frame(frame(14, 6)).show_separator_line(false).resizable(false);
        list.exact_width((width * 0.24).clamp(215.0, 300.0)).show(ctx, |ui| self.contents(ui));
        if let (Place::Set(i), None) = (self.place, &self.practice) {
            let detail = egui::SidePanel::right("detail").frame(frame(8, 16)).show_separator_line(false).resizable(false);
            detail.exact_width((width * 0.32).clamp(300.0, 420.0)).show(ctx, |ui| self.detail(ui, &sets()[i]));
        }
        egui::CentralPanel::default().frame(frame(12, 12)).show(ctx, |ui| match self.place {
            Place::Lesson(i) => self.lesson(ui, &lessons()[i]),
            Place::Set(i) if self.practice.is_some() => self.practise(ui, &sets()[i], now),
            Place::Set(i) => self.set(ui, &sets()[i]),
        });
        // Out of practice first, then home
        if escape && self.practice.is_some() {
            self.practice = None;
            return Next::Stay;
        }
        if home || escape { Next::Home } else { Next::Stay }
    }

    /// Nothing to save: each change was, as it was made. [Claude Opus 5.6, 2026-12-23]
    fn leave(&mut self) {}
}
