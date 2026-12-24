//! From a cube to its solution and through it: the search run aside, the plan it gives, how far the cube is on it, and what to
//! say of the next turn. The same with a camera, which tells how the cube is now (`follow`), and without one, where the turns
//! are gone through by hand (`next`, `back`). `guide_view` draws it. [Claude Opus 5.6, 2026-12-24]

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cube_core::Cube;
use cube_decode::kind::Kind;
use cube_decode::reading::State;
use cube_solve::algos::written;
use cube_solve::fewest::{Ask, Report, fewest};
use cube_solve::follow::{Place, Route};
use cube_solve::pieces::Pieces;
use cube_solve::plan::{Does, Plan, Planned, Step, Turn, plan};
use cube_teach::{Goal, Slot, sets};
use cube_view::widget::sliding;
use cube_view::{CubeView, Hint};
use eframe::egui;

use crate::choices::{Choices, Method};
use crate::colours::COLOURS;

/// How long a cube must stay as it is, seconds, before another solution is looked for: while it is being mixed, each turn
/// would start a search
const SETTLED: f64 = 1.2;
/// Cubes looked at where pieces look alike
const ALIKE: usize = 64;
/// How long a short solution is looked for before every length is searched
const FIRST: Duration = Duration::from_millis(500);
/// The sides as a cuber names them, in the order of cube-core's faces, alone and in a sentence
const SIDES: [&str; 6] = ["top", "right", "front", "bottom", "left", "back"];
const THE_SIDES: [&str; 6] = ["the top", "the right side", "the front side", "the bottom", "the left side", "the back side"];

/// What the search has given so far
#[derive(Clone, Debug, Default)]
struct News {
    report: Report,
    planned: Option<Planned>,
    over: bool,
}

/// A window drawn this lately has something moving in it, or will be drawn again at once
const DRAWN: Duration = Duration::from_millis(250);

/// A search under way; dropped, it stops
struct Hunt {
    stop: Arc<AtomicBool>,
    news: Arc<Mutex<News>>,
    /// When the window was last drawn
    drawn: Arc<Mutex<Instant>>,
}

impl Drop for Hunt {
    /// The thread is not waited for: it looks at this every few milliseconds. [Claude Opus 5.6, 2026-12-24]
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// What was asked for: the cube as it looks, all it can be, and whether that is all
struct Asked {
    state: State,
    cubes: Vec<Pieces>,
    all: bool,
}

/// The solution shown
struct Current {
    plan: Plan,
    route: Route,
}

pub struct Guide {
    pub choices: Choices,
    /// Where the choices are kept; None: nowhere
    file: Option<PathBuf>,
    /// What went wrong, until the next search
    pub told: Option<String>,
    kind: Arc<Kind>,
    /// Whether the turns are told by a camera
    camera: bool,
    asked: Option<Asked>,
    hunt: Option<Hunt>,
    news: News,
    current: Option<Current>,
    made: usize,
    place: Place,
    /// The cube as it was last told, and when it changed
    seen: Option<(State, f64)>,
    /// Whether this solution took the place of one the cube had left
    pub anew: bool,
    /// What the cube of `dress` was last set to: which solution, and how many turns made
    drawn: Option<(usize, usize)>,
    /// How many solutions there have been
    count: usize,
    /// Whether what to solve with is shown, and the set whose cases are open to choose from
    pub options: bool,
    pub open: Option<usize>,
}

impl Guide {
    /// `file`: where the choices are kept; `camera`: whether one tells how the cube is. [Claude Opus 5.6, 2026-12-24]
    pub fn new(file: Option<PathBuf>, camera: bool) -> Guide {
        let choices = file.as_deref().map_or_else(Choices::default, Choices::load);
        Guide {
            kind: Arc::new(choices.kind()),
            choices,
            file,
            told: None,
            camera,
            asked: None,
            hunt: None,
            news: News::default(),
            current: None,
            made: 0,
            place: Place::At(0),
            seen: None,
            anew: false,
            drawn: None,
            count: 0,
            options: false,
            open: None,
        }
    }

    /// The cube solved is made of these pieces. [Claude Opus 5.6, 2026-12-24]
    pub fn set_kind(&mut self, kind: Arc<Kind>) {
        self.forget();
        self.kind = kind;
    }

    /// Keeps the choices as they are now. [Claude Opus 5.6, 2026-12-24]
    pub fn save(&mut self) {
        if let Some(file) = &self.file
            && let Err(e) = self.choices.save(file)
        {
            self.told = Some(format!("Your choices couldn't be saved: {e:#}"));
        }
    }

    /// No cube and no solution. [Claude Opus 5.6, 2026-12-24]
    pub fn forget(&mut self) {
        (self.asked, self.hunt, self.current, self.seen, self.drawn) = (None, None, None, None, None);
        (self.news, self.made, self.place, self.anew, self.told) = (News::default(), 0, Place::At(0), false, None);
    }

    /// What: a solution of the cube that looks like this, in the kind's colour numbers, looked for from now on. Why not on all
    /// processors: the window has to draw meanwhile, and with a camera the models have to read. [Claude Opus 5.6, 2026-12-24]
    pub fn solve(&mut self, state: &State, ctx: &egui::Context) {
        let (anew, seen) = (self.anew, self.seen);
        self.forget();
        (self.anew, self.seen) = (anew, seen);
        let (cubes, all) = self.kind.every(state, ALIKE);
        let cubes: Vec<Pieces> = cubes.iter().filter_map(|cube| Pieces::of(cube.stickers())).collect();
        self.asked = Some(Asked { state: *state, cubes: cubes.clone(), all });
        if cubes.is_empty() {
            self.told = self.kind.problem(state);
            return;
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let ask = Ask {
            cubes,
            all,
            first: FIRST,
            every: self.choices.prove,
            threads: threads.saturating_sub(if self.camera { 2 } else { 1 }).max(1),
            gpu: true,
        };
        let hunt = Hunt { stop: Arc::default(), news: Arc::default(), drawn: Arc::new(Mutex::new(Instant::now())) };
        let (stop, news, ctx) = (hunt.stop.clone(), hunt.news.clone(), ctx.clone());
        // The graphics card in short jobs while the models read with it or the window moves
        let (camera, drawn) = (self.camera, hunt.drawn.clone());
        let gentle = move || camera || drawn.lock().unwrap().elapsed() < DRAWN;
        let (method, allowed) = (self.choices.method, self.choices.allowed.clone());
        std::thread::spawn(move || {
            let tell = |change: &dyn Fn(&mut News)| {
                change(&mut news.lock().unwrap());
                ctx.request_repaint();
            };
            match method {
                Method::Fewest => {
                    fewest(&ask, &stop, &gentle, &|report| tell(&|news| news.report = report.clone()));
                }
                Method::Algorithms => {
                    let planned = plan(&ask.cubes, &allowed, &stop);
                    tell(&|news| news.planned = Some(planned.clone()));
                }
            }
            tell(&|news| news.over = true);
        });
        self.hunt = Some(hunt);
    }

    /// A choice was changed: it is kept, and the cube solved again from where it is. [Claude Opus 5.6, 2026-12-24]
    pub fn changed(&mut self, ctx: &egui::Context) {
        self.save();
        self.anew = false;
        if let Some(state) = self.now() {
            self.solve(&state, ctx);
        }
    }

    /// The cube as it is now, as far as is known. [Claude Opus 5.6, 2026-12-24]
    fn now(&self) -> Option<State> {
        if self.camera {
            return self.seen.map(|(state, _)| state);
        }
        self.current.as_ref().map(|current| *current.route.shown(self.made)).or(self.asked.as_ref().map(|asked| asked.state))
    }

    /// What: what the search has found since it was last asked, at each drawing of the window, which it is told of. A better solution takes the place of the one shown only while no
    /// turn of that one is made: after that the cube is another. [Claude Opus 5.6, 2026-12-24]
    pub fn heed(&mut self) {
        let Some(hunt) = &self.hunt else { return };
        self.news = hunt.news.lock().unwrap().clone();
        *hunt.drawn.lock().unwrap() = Instant::now();
        let started = self.current.is_some() && (self.made > 0 || self.place != Place::At(0));
        let found = match self.choices.method {
            Method::Fewest => self.news.report.best.as_ref().map(|way| Plan::of_turns(way.cube, &way.turns)),
            Method::Algorithms => self.news.planned.as_ref().and_then(|planned| planned.plan.clone()),
        };
        if let (Some(plan), Some(asked), false) = (found, &self.asked, started)
            && self.current.as_ref().is_none_or(|current| current.plan != plan)
        {
            let route = Route::new(asked.cubes[plan.cube], &plan, self.kind.look);
            // The cube may have been turned while the search was under way
            if let Some((seen, _)) = self.seen.filter(|(seen, _)| self.camera && *seen != asked.state) {
                self.place = route.place(&seen, 0);
                if let Place::At(made) | Place::Within(made, _) = self.place {
                    self.made = made;
                }
            }
            self.current = Some(Current { plan, route });
            self.count += 1;
        }
        if started || self.news.over {
            self.hunt = None;
        }
    }

    /// Whether a camera tells the turns. [Claude Opus 5.6, 2026-12-24]
    pub fn with_camera(&self) -> bool {
        self.camera
    }

    /// Whether a search is under way. [Claude Opus 5.6, 2026-12-24]
    pub fn searching(&self) -> bool {
        self.hunt.is_some()
    }

    /// What: the camera's word on how the cube is at `time` seconds. A cube off its plan by a turn or three is told the way back;
    /// one that is farther, or was solved and is mixed again, gets a new plan once it lies still. [Claude Opus 5.6, 2026-12-24]
    pub fn follow(&mut self, state: &State, time: f64, ctx: &egui::Context) {
        self.heed();
        if self.seen.is_none_or(|(seen, _)| seen != *state) {
            self.seen = Some((*state, time));
            if let Some(current) = &self.current {
                let finished = self.finished();
                self.place = current.route.place(state, self.made);
                match self.place {
                    Place::At(made) | Place::Within(made, _) => self.made = made,
                    // After the last turn every other one begins another cube
                    _ if finished => self.place = Place::Lost,
                    _ => {}
                }
            }
        }
        let since = self.seen.map_or(time, |(_, since)| since);
        let elsewhere = match &self.current {
            Some(_) => self.place == Place::Lost,
            None => self.asked.as_ref().is_some_and(|asked| asked.state != *state),
        };
        if self.asked.is_none() || (elsewhere && time - since >= SETTLED) {
            self.anew = self.current.is_some() && !self.finished_before(state);
            self.solve(state, ctx);
        } else if elsewhere {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }

    /// Whether the solution was gone through to its end before the cube looked like this. [Claude Opus 5.6, 2026-12-24]
    fn finished_before(&self, state: &State) -> bool {
        self.made == self.len() && self.current.as_ref().is_some_and(|current| current.route.shown(self.made) != state)
    }

    /// Whether every turn is made. [Claude Opus 5.6, 2026-12-24]
    pub fn finished(&self) -> bool {
        self.current.is_some() && self.made == self.len() && self.place == Place::At(self.made)
    }

    /// How many turns the solution shown has. [Claude Opus 5.6, 2026-12-24]
    pub fn len(&self) -> usize {
        self.current.as_ref().map_or(0, |current| current.route.len())
    }

    /// Whether there is nothing to turn. [Claude Opus 5.6, 2026-12-24]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// How many are made. [Claude Opus 5.6, 2026-12-24]
    pub fn made(&self) -> usize {
        self.made
    }

    /// Where the cube is on its way. [Claude Opus 5.6, 2026-12-24]
    pub fn place(&self) -> &Place {
        &self.place
    }

    /// The solution shown. [Claude Opus 5.6, 2026-12-24]
    pub fn plan(&self) -> Option<&Plan> {
        self.current.as_ref().map(|current| &current.plan)
    }

    /// By hand: so many turns are made now. [Claude Opus 5.6, 2026-12-24]
    pub fn go(&mut self, made: usize) {
        self.made = made.min(self.len());
        self.place = Place::At(self.made);
    }

    /// By hand: the next turn is made. [Claude Opus 5.6, 2026-12-24]
    pub fn next(&mut self) {
        self.go(self.made + 1);
    }

    /// By hand: the last turn is taken back. [Claude Opus 5.6, 2026-12-24]
    pub fn back(&mut self) {
        self.go(self.made.saturating_sub(1));
    }

    /// What the cube of the solution looks like solved, in the reader's colour numbers. [Claude Opus 5.6, 2026-12-24]
    pub fn look(&self) -> State {
        self.kind.shown(&self.kind.look)
    }

    /// The colour of a side's middle, as a number of the reader's. [Claude Opus 5.6, 2026-12-24]
    pub fn colour(&self, side: u8) -> u8 {
        self.kind.names[self.kind.look[side as usize * 9 + 4] as usize]
    }

    /// The same in words. [Claude Opus 5.6, 2026-12-24]
    fn named(&self, side: u8) -> &'static str {
        COLOURS[self.colour(side) as usize]
    }

    /// The step a turn belongs to, and its number in it; past the last turn, the last step with all made.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn step_of(&self, turn: usize) -> Option<(usize, usize)> {
        let plan = self.plan()?;
        let mut left = turn;
        for (i, step) in plan.steps.iter().enumerate() {
            if left < step.turns.len() {
                return Some((i, left));
            }
            left -= step.turns.len();
        }
        plan.steps.last().map(|step| (plan.steps.len() - 1, step.turns.len()))
    }

    /// What: the cube as it lies in the hands before a turn: held as its step says, and turned whole by the step's own turns so
    /// far. Its middles tell which side is where. [Claude Opus 5.6, 2026-12-24]
    fn in_hand(&self, turn: usize) -> Option<Cube> {
        let current = self.current.as_ref()?;
        let Some((step, made)) = self.step_of(turn) else { return Some(current.route.cube(0)) };
        let step = &current.plan.steps[step];
        let turns: Vec<&str> = step.turns[..made].iter().map(|turn| turn.written.as_str()).collect();
        Some(current.route.cube(turn.min(self.len()) - made).apply(step.hold).apply(&turns.join(" ")))
    }

    /// A turn of the solution. [Claude Opus 5.6, 2026-12-24]
    fn turn(&self, turn: usize) -> Option<&Turn> {
        let (step, at) = self.step_of(turn)?;
        self.plan()?.steps[step].turns.get(at)
    }

    /// The turns to make now, as numbers: a turn of the whole cube goes with the one after it, as no camera sees it alone.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn now_turns(&self) -> std::ops::Range<usize> {
        if self.made >= self.len() {
            return self.made..self.made;
        }
        let shown = |turn: usize| !self.camera || self.turn(turn).is_some_and(|turn| !turn.faces.is_empty());
        let end = (self.made..self.len()).find(|&turn| shown(turn)).map_or(self.len(), |turn| turn + 1);
        self.made..end
    }

    /// The turns that set a wrong or half made one right, written for how the cube is held. [Claude Opus 5.6, 2026-12-24]
    pub fn mend(&self) -> Vec<(String, u8)> {
        let (Place::Off(_, faces) | Place::Within(_, faces)) = &self.place else { return Vec::new() };
        let Some(held) = self.in_hand(self.made) else { return Vec::new() };
        let same = |hold: &&&str| (0..6).all(|side| Cube::solved().apply(hold).color(side, 1, 1) == held.color(side, 1, 1));
        let hold = cube_core::ORIENTATIONS.iter().find(same).copied().unwrap_or("");
        written(faces, hold).into_iter().zip(faces.iter().map(|m| m / 3)).collect()
    }

    /// What: the next turn as arrows. With a camera the cube on screen has its middles at home and lies as the camera sees it;
    /// by hand it lies as the step says. [Claude Opus 5.6, 2026-12-24]
    pub fn hint(&self) -> Option<Hint> {
        if !self.choices.teach || self.place == Place::Lost {
            return None;
        }
        if let Place::Off(_, faces) | Place::Within(_, faces) = &self.place {
            let m = *faces.first()?;
            return Some((m as usize / 3, [true, false, false], [1.0, 2.0, -1.0][m as usize % 3]));
        }
        let next = self.now_turns().last()?;
        let (side, layers, quarters) = sliding(&self.turn(next)?.written)?;
        let side = if self.camera { self.in_hand(next)?.color(side, 1, 1) as usize } else { side };
        Some((side, layers, quarters))
    }

    /// What: the cube on screen brought to where the solution is, without a camera: a turn made or taken back is played, any
    /// other change is there at once. [Claude Opus 5.6, 2026-12-24]
    pub fn dress(&mut self, view: &mut CubeView) {
        view.look = self.look();
        let Some(there) = self.in_hand(self.made) else {
            // No solution yet, or none at all: the cube asked about, as it is
            if let Some(cube) = self.asked.as_ref().and_then(|asked| asked.cubes.first()).map(|cube| Cube::from_stickers(cube.stickers())) {
                view.set(cube);
            }
            view.hint = None;
            return;
        };
        let now = (self.count, self.made);
        if let Some((_, before)) = self.drawn.filter(|(count, before)| *count == self.count && before.abs_diff(self.made) == 1) {
            let turn = before.min(self.made);
            if let (Some(from), Some(made)) = (self.in_hand(turn), self.turn(turn).map(|turn| turn.written.clone())) {
                if self.made > before {
                    view.set(from);
                    view.play(&made);
                } else {
                    view.set(from.apply(&made));
                    view.play(&cube_core::invert_alg(&made));
                }
            }
        } else if self.drawn != Some(now) {
            view.set(there.clone());
        }
        self.drawn = Some(now);
        // The next step may be held another way
        if !view.busy() && view.cube() != there {
            view.set(there);
        }
        view.hint = self.hint();
    }

    /// How the solution stands, in a line. [Claude Opus 5.6, 2026-12-24]
    pub fn standing(&self) -> String {
        let moves = |n: usize| if n == 1 { "1 move".to_owned() } else { format!("{n} moves") };
        let Some(plan) = self.plan() else {
            return if self.searching() { "Looking for a solution".to_owned() } else { String::new() };
        };
        if plan.turns() == 0 {
            return "Your cube is solved".to_owned();
        }
        if self.choices.method == Method::Algorithms {
            return format!("{}, {} of them free", moves(plan.turns()), plan.free());
        }
        let (all, report) = (moves(plan.turns()), &self.news.report);
        if report.proven {
            return format!("{all}. There is no shorter solution");
        }
        if self.searching() {
            return match report.none_under {
                0 => format!("{all} so far. Looking for a shorter solution"),
                under => format!("{all} so far. There is none with fewer than {under}, and the rest are being searched"),
            };
        }
        if self.asked.as_ref().is_some_and(|asked| !asked.all) {
            return format!("{all}. Too many pieces look alike to rule out a shorter solution");
        }
        format!("{all}. There may be a shorter solution")
    }

    /// The fewest free moves there would have to be, when the limit lets no solution through. [Claude Opus 5.6, 2026-12-24]
    pub fn needs_free(&self) -> Option<usize> {
        let planned = self.news.planned.as_ref().filter(|planned| self.choices.method == Method::Algorithms && planned.plan.is_none())?;
        planned.fewest_free.as_ref().map(Plan::free)
    }

    /// What a step is called and what it does, in words. [Claude Opus 5.6, 2026-12-24]
    pub fn purpose(&self, step: &Step) -> (String, String) {
        let held = Cube::solved().apply(step.hold);
        let side = |place: usize| self.named(held.color(place, 1, 1));
        let (top, bottom) = (side(0), side(3));
        let pair = |open: Slot| {
            let (front, right) = match open {
                Slot::FrontRight => (2, 1),
                Slot::FrontLeft => (2, 4),
                Slot::BackLeft => (5, 4),
                Slot::BackRight => (5, 1),
            };
            (side(front), side(right), format!("{} {}", SIDES[front], SIDES[right]))
        };
        match step.does {
            Does::Fewest => ("Fewest moves".into(), "The turns don't follow steps you can recognise. Make them in order.".into()),
            Does::Cross => ("Cross".into(), format!("Puts the four {bottom} edges on the bottom, each next to its side's middle.")),
            Does::Pair => {
                let (one, other, slot) = pair(Slot::FrontRight);
                (
                    "Pair".into(),
                    format!("Puts the {one} and {other} pair into the {slot} slot. No algorithm you use fits, so these are free moves."),
                )
            }
            Does::LastLayer => ("Last layer".into(), "Solves what is left. No algorithm you use fits, so these are free moves.".into()),
            Does::LineUp => ("Line up the top".into(), "Turns the top until it matches the sides.".into()),
            Does::Algorithm(set, case, _) | Does::Towards(set, case, _) => {
                let set = &sets()[set];
                let name = set.cases[case].name.clone();
                // Some sets have a colon of their own
                let between = if set.name.contains(':') { "," } else { ":" };
                let name = if name.starts_with(&set.name) { name } else { format!("{}{between} {name}", set.name) };
                let does = match (&step.does, set.open, set.goal) {
                    (Does::Towards(..), Some(_), _) => "Takes a piece out of the slot it is stuck in.".to_owned(),
                    (Does::Towards(..), None, _) => "Changes the top into a case you have an algorithm for.".to_owned(),
                    (_, Some(open), goal) => {
                        let (one, other, slot) = pair(open);
                        let also = match goal {
                            Goal::EdgesUp => format!(" and turns the top edges {top}"),
                            Goal::TopUp => format!(" and turns the top {top}"),
                            _ => String::new(),
                        };
                        format!("Puts the {one} and {other} pair into the {slot} slot{also}.")
                    }
                    (_, None, Goal::EdgesUp) => format!("Turns the four top edges {top}."),
                    (_, None, Goal::TopUp) => format!("Turns the whole top {top}."),
                    (_, None, Goal::Corners) => "Moves the top corners to where they belong.".to_owned(),
                    _ => "Moves the last pieces to where they belong.".to_owned(),
                };
                (name, does)
            }
        }
    }

    /// How to hold the cube for the next turn. [Claude Opus 5.6, 2026-12-24]
    pub fn holding(&self) -> Option<String> {
        let held = self.in_hand(self.made)?;
        Some(format!("Hold the cube with {} on top and {} in front.", self.named(held.color(0, 1, 1)), self.named(held.color(2, 1, 1))))
    }

    /// The next turn in words. [Claude Opus 5.6, 2026-12-24]
    pub fn saying(&self) -> Option<String> {
        let words: Vec<String> = self.now_turns().filter_map(|turn| self.turn(turn)).map(|turn| in_words(&turn.written)).collect();
        (!words.is_empty()).then(|| words.join(" Then "))
    }

    /// The side a turn's colour is taken from; None for a turn of the whole cube. [Claude Opus 5.6, 2026-12-24]
    pub fn turned_side(turn: &Turn) -> Option<u8> {
        turn.faces.first().map(|m| m / 3)
    }
}

/// What: a turn as written, told to someone who does not know the letters. [Claude Opus 5.6, 2026-12-24]
pub fn in_words(written: &str) -> String {
    let Some(turn) = cube_core::parse_move(written) else { return String::new() };
    let way = match turn.turns {
        1 => "clockwise",
        2 => "twice",
        _ => "anticlockwise",
    };
    let whole = |side: &str| {
        if turn.turns == 2 {
            format!("Turn the whole cube twice, the way {side} turns.")
        } else {
            format!("Turn the whole cube the way {side} turns {way}.")
        }
    };
    match (written.chars().next(), sliding(written)) {
        (Some('x'), _) => whole(THE_SIDES[1]),
        (Some('y'), _) => whole(THE_SIDES[0]),
        (Some('z'), _) => whole(THE_SIDES[2]),
        (_, Some((face, [true, true, _], _))) => format!("Turn {} and the layer next to it {way}.", THE_SIDES[face]),
        (_, Some((face, [true, false, _], _))) => format!("Turn {} {way}.", THE_SIDES[face]),
        (_, Some((face, _, _))) if turn.turns == 2 => format!("Turn the middle layer twice, the way {} turns.", THE_SIDES[face]),
        (_, Some((face, _, _))) => format!("Turn the middle layer the way {} turns {way}.", THE_SIDES[face]),
        _ => String::new(),
    }
}
