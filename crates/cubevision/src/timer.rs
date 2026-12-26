//! The timer of the live mode: a scramble, ticked off as the camera sees it turned, then the clock, which runs from the first turn
//! to the last. No key is pressed: both hands stay on the cube. [Claude Opus 5.6, 2026-12-26]

use std::time::{Duration, Instant};

use cube_core::Cube;
use cube_decode::reading::State;
use cube_decode::state::{MOVES, apply_move, state_of};
use cube_solve::pieces::Pieces;
use cube_solves::Solve;
use cube_view::CubeView;
use eframe::egui;

use crate::app::Job;
use crate::replay::Replay;
use crate::saving::time;
use crate::stats::averages;
use crate::theme::{self, Chip};

/// How long a short scramble is looked for: it has about 20 turns after that, and nobody waits
const SEARCH: Duration = Duration::from_millis(250);
/// Turns shown to undo; more of them, and a new way to the scramble is shorter
const BACK: usize = 4;

/// A scramble to turn: from the cube there is to the one drawn. [Claude Opus 5.6, 2026-12-26]
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// The scramble as it is kept, from a solved cube
    pub scramble: Vec<usize>,
    /// The turns to make now, and the cube after so many of them
    pub turns: Vec<usize>,
    states: Vec<State>,
}

impl Path {
    /// A scramble by chance, for the cube as it is. Takes up to a quarter second. [Claude Opus 5.6, 2026-12-26]
    pub fn drawn(from: &Cube, dice: impl FnMut(usize) -> usize) -> Option<Path> {
        Path::towards(from, &cube_solve::scramble::drawn(dice))
    }

    /// These turns from a solved cube. [Claude Opus 5.6, 2026-12-26]
    #[cfg(test)]
    pub fn along(turns: &[usize]) -> Path {
        let solved = state_of(&Cube::solved());
        let states = (0..=turns.len()).map(|n| turns[..n].iter().fold(solved, |state, &turn| apply_move(&state, turn))).collect();
        Path { scramble: turns.to_vec(), turns: turns.to_vec(), states }
    }

    /// The same scramble again, from another cube
    pub fn from(&self, cube: &Cube) -> Option<Path> {
        Path::towards(cube, &Pieces::of(self.end()?.stickers())?)
    }

    fn end(&self) -> Option<Cube> {
        let turns: Vec<&str> = self.scramble.iter().map(|&turn| MOVES[turn]).collect();
        Some(Cube::solved().apply(&turns.join(" ")))
    }

    fn towards(from: &Cube, to: &Pieces) -> Option<Path> {
        let until = Instant::now() + SEARCH;
        // Both name the 18 turns by the same numbers
        let named = |turns: Vec<u8>| -> Vec<usize> { turns.into_iter().map(usize::from).collect() };
        let scramble = named(cube_solve::scramble::to(to, until)?);
        let now = Pieces::of(from.stickers())?;
        let turns = if now == Pieces::solved() { scramble.clone() } else { named(cube_solve::scramble::between(&now, to, until)?) };
        let states = std::iter::once(state_of(from))
            .chain(turns.iter().scan(state_of(from), |state, &turn| {
                *state = apply_move(state, turn);
                Some(*state)
            }))
            .collect();
        // A cube that can't be solved, one with a twisted corner, is given turns too, but they lead elsewhere.
        // [Claude Opus 5.6, 2026-12-26]
        let path = Path { scramble, turns, states };
        (*path.target() == state_of(&Cube::from_stickers(to.stickers()))).then_some(path)
    }

    /// The cube once it is scrambled
    pub fn target(&self) -> &State {
        self.states.last().expect("the cube it starts from is there")
    }
}

/// Where a timed solve is
#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    /// So many turns of the scramble are made. `half`: a half turn is on its way
    Scrambling {
        done: usize,
        half: bool,
    },
    /// Off the scramble after so many turns: those that lead back, none where they are not known
    Astray {
        done: usize,
        back: Vec<usize>,
    },
    /// Scrambled: the clock starts with the first turn
    Ready,
    Solving {
        since: Instant,
    },
    /// Solved, in seconds
    Solved(f64),
    /// The camera missed turns: there is no time
    Missed,
}

/// The timer as the reading thread keeps it. [Claude Opus 5.6, 2026-12-26]
pub struct Timer {
    pub path: Path,
    pub phase: Phase,
    /// Turns seen when the cube was last on the scramble
    on: usize,
}

impl Timer {
    pub fn new(path: Path) -> Timer {
        Timer { path, phase: Phase::Scrambling { done: 0, half: false }, on: 0 }
    }

    /// What: one frame's news. `turns`: all turns seen since the cube was found, with the seconds of each; `begun`: how many of them were
    /// the scramble's, once it was reached; `now`: the frame's second. [Claude Opus 5.6, 2026-12-26]
    pub fn update(&mut self, cube: &State, turns: &[(usize, f64)], begun: Option<usize>, now: f64) {
        if let Some(begun) = begun {
            self.phase = match turns.get(begun) {
                Some((_, at)) => Phase::Solving { since: Instant::now() - Duration::from_secs_f64((now - at).max(0.0)) },
                None => Phase::Ready,
            };
            return;
        }
        let done = match self.phase {
            Phase::Scrambling { done, .. } | Phase::Astray { done, .. } => done,
            // A turn taken back, or the cube worked out anew
            Phase::Ready | Phase::Solving { .. } => self.path.turns.len(),
            Phase::Solved(_) | Phase::Missed => return,
        };
        // The nearest place on the way: a scramble can pass the same cube twice only where it is silly
        let on = (0..self.path.states.len()).filter(|&i| self.path.states[i] == *cube).min_by_key(|i| i.abs_diff(done));
        if let Some(done) = on {
            (self.phase, self.on) = (Phase::Scrambling { done, half: false }, turns.len());
            return;
        }
        // The first quarter of a half turn, either way round. Looked for all along the way: two turns can come at once
        let half = |i: &usize| {
            let turn = self.path.turns[*i];
            let quarters = [turn / 3 * 3, turn / 3 * 3 + 2];
            turn % 3 == 1 && quarters.iter().any(|&quarter| apply_move(&self.path.states[*i], quarter) == *cube)
        };
        let half = (0..self.path.turns.len()).filter(half).min_by_key(|i| i.abs_diff(done));
        self.phase = if let Some(done) = half {
            Phase::Scrambling { done, half: true }
        } else {
            let made = turns.get(self.on..).unwrap_or_default();
            let known = made.iter().fold(self.path.states[done], |state, (turn, _)| apply_move(&state, *turn)) == *cube;
            let back = if known { undone(made.iter().map(|(turn, _)| *turn)) } else { Vec::new() };
            Phase::Astray { done, back }
        };
    }
}

/// The turns that undo these
fn undone(turns: impl DoubleEndedIterator<Item = usize>) -> Vec<usize> {
    let back = |turn: usize| {
        let name = MOVES[turn];
        let other = match name.as_bytes().get(1) {
            Some(b'\'') => name[..1].to_owned(),
            Some(_) => name.to_owned(),
            None => format!("{name}'"),
        };
        MOVES.iter().position(|name| **name == *other)
    };
    turns.rev().filter_map(back).collect()
}

/// Numbers below `n` nobody can foresee: the standard library's hasher is started by the system's own chance.
/// [Claude Opus 5.6, 2026-12-26]
pub fn dice() -> impl FnMut(usize) -> usize {
    use std::hash::{BuildHasher, RandomState};
    let (state, mut count) = (RandomState::new(), 0u64);
    move |n| {
        count += 1;
        // Multiplied and shifted, no remainder: with 64 bits every number is as likely
        ((u128::from(state.hash_one(count)) * n as u128) >> 64) as usize
    }
}

/// The timer as the window shows it. [Claude Opus 5.6, 2026-12-26]
#[derive(Default)]
pub struct Panel {
    pub on: bool,
    /// The cube is not known yet, or looked at anew: the scramble is drawn once it is known. [Claude Opus 5.6, 2026-12-26]
    pub stale: bool,
    path: Option<Path>,
    next: Option<Job<Path>>,
    /// The saved times, the newest first, and the fastest solve to race
    times: Vec<f64>,
    best: Option<Best>,
    kept: Option<Job<(Vec<f64>, Option<Solve>)>>,
    folder: Option<std::path::PathBuf>,
    /// The saved times are in `times`; the best saved solve is no longer the best; the best time before the solve just made.
    /// [Claude Opus 5.6, 2026-12-26]
    loaded: bool,
    beaten: bool,
    before: Option<f64>,
    race: bool,
    /// The last phase whose end was written down
    over: bool,
}

/// The fastest solve, played beside the cube
struct Best {
    seconds: f64,
    replay: Replay,
    cube: CubeView,
    made: usize,
}

impl Best {
    fn of(solve: &Solve) -> Best {
        let shown = crate::stats::shown(solve);
        let replay = Replay::new(&shown.scramble, &shown.result);
        Best { seconds: solve.seconds(), cube: CubeView::new(replay.cube_at(0)), replay, made: 0 }
    }

    /// The cube after so many seconds
    fn at(&mut self, seconds: f64) {
        let first = self.replay.times.first().copied().unwrap_or(0.0);
        let made = self.replay.moves_at(first + seconds * 1000.0);
        if made < self.made || made > self.made + 3 {
            self.cube.set(self.replay.cube_at(made));
        } else {
            self.replay.turns[self.made..made].iter().for_each(|turn| self.cube.play(turn));
        }
        self.made = made;
    }
}

impl Panel {
    /// What: the timer switched on for this cube, or off. `folder`: the saved solves, None: none are kept. Why the cube can be None:
    /// one not known yet would get the scramble of a solved one, and be told it is wrong. [Claude Opus 5.6, 2026-12-26]
    pub fn switch(&mut self, on: bool, cube: Option<&Cube>, folder: Option<std::path::PathBuf>, ctx: &egui::Context) {
        self.wait();
        (self.on, self.stale) = (on, on && cube.is_none());
        if on {
            self.folder = folder;
            if let Some(cube) = cube {
                self.scramble(cube, ctx);
            }
            if self.kept.is_none() {
                self.look(ctx);
            }
        }
    }

    /// No scramble until the cube is known again. [Claude Opus 5.6, 2026-12-26]
    pub fn wait(&mut self) {
        (self.path, self.next, self.over, self.stale) = (None, None, false, self.on);
    }

    /// The saved solves looked up, aside. [Claude Opus 5.6, 2026-12-26]
    fn look(&mut self, ctx: &egui::Context) {
        let Some(folder) = self.folder.clone() else { return };
        self.kept = Some(Job::start(ctx, move || {
            let solves = cube_solves::Shelf::new(folder, 0.0).look().map_err(|e| format!("{e:#}"))?;
            let best = solves.iter().min_by_key(|solve| solve.ms).cloned();
            Ok((solves.iter().rev().map(Solve::seconds).collect(), best))
        }));
    }

    /// What: another scramble, from the cube as it is. Why the best solve is looked up here: right after a solve it may not be
    /// saved yet. [Claude Opus 5.6, 2026-12-26]
    pub fn scramble(&mut self, cube: &Cube, ctx: &egui::Context) {
        if self.loaded && std::mem::take(&mut self.beaten) {
            self.look(ctx);
        }
        let cube = cube.clone();
        self.next = Some(Job::start(ctx, move || Path::drawn(&cube, dice()).ok_or_else(|| "no scramble was found".to_owned())));
    }

    fn again(&mut self, cube: &Cube, ctx: &egui::Context) {
        let Some(path) = self.path.clone() else { return };
        let cube = cube.clone();
        self.next = Some(Job::start(ctx, move || path.from(&cube).ok_or_else(|| "no way there was found".to_owned())));
    }

    /// What: a scramble that is ready, for the reading thread. One that failed leaves none, and the panel says so.
    /// [Claude Opus 5.6, 2026-12-26]
    pub fn ready(&mut self) -> Option<Path> {
        if let Some(kept) = self.kept.as_mut().and_then(Job::take) {
            if let Ok((times, best)) = kept {
                // Solves made since the job began are in front already; looked up again, all of them are
                if !self.loaded {
                    self.times.extend(times);
                }
                self.best = best.as_ref().map(Best::of);
            }
            self.loaded = true;
        }
        let drawn = self.next.as_mut()?.take()?;
        (self.path, self.over, self.next) = (drawn.ok(), false, None);
        self.path.clone()
    }

    /// What: the panel, `phase` as the camera sees it; `cube`: the cube now. [Claude Opus 5.6, 2026-12-26]
    pub fn show(&mut self, ui: &mut egui::Ui, phase: Option<&Phase>, cube: &Cube, known: bool) {
        let ctx = ui.ctx().clone();
        if known && !self.stale && self.path.is_none() && self.next.is_none() {
            ui.label(theme::muted("No scramble was found for this cube."));
            if ui.button("Try again").clicked() {
                self.scramble(cube, &ctx);
            }
            return;
        }
        let (Some(path), Some(phase), None) = (self.path.clone(), phase, &self.next) else {
            ui.label(theme::muted(if known { "Drawing a scramble…" } else { "Show the camera your cube first." }));
            return;
        };
        match phase {
            Phase::Scrambling { done, half } => {
                ui.label(theme::strong("Scramble your cube", 18.0));
                chips(ui, &path, *done);
                let words = if *half {
                    "Once more the same way."
                } else {
                    "White on top and green in front. Each turn is ticked off when the camera has seen it."
                };
                ui.add(egui::Label::new(theme::muted(words)).wrap());
            }
            Phase::Astray { done, back } => {
                chips(ui, &path, *done);
                // Without turns that led here the cube was worked out anew
                let headline = if back.is_empty() { "Your cube isn't on the scramble" } else { "That turn isn't in the scramble" };
                theme::banner(ui, theme::WARNING, headline, |ui| {
                    let turns: Vec<&str> = back.iter().map(|&turn| MOVES[turn]).collect();
                    if (1..=BACK).contains(&back.len()) {
                        ui.add(egui::Label::new(theme::noted(format!("Turn {} to get back.", turns.join(" ")))).wrap());
                    } else {
                        ui.add(egui::Label::new(theme::noted("It's quicker to go on from here with other turns to the same cube.")).wrap());
                    }
                    if ui.button("Go on from here").clicked() {
                        self.again(cube, &ctx);
                    }
                });
            }
            Phase::Ready => {
                ui.label(theme::strong("0.00", 52.0));
                ui.add(
                    egui::Label::new(theme::muted(
                        "Scrambled. Look at the cube as long as you like: the clock starts with your first turn.",
                    ))
                    .wrap(),
                );
            }
            Phase::Solving { since } => {
                let seconds = since.elapsed().as_secs_f64();
                ui.label(theme::strong(format!("{seconds:.1}"), 52.0));
                self.beside(ui, Some(seconds));
                ctx.request_repaint_after(Duration::from_millis(33));
            }
            Phase::Solved(seconds) => {
                if !std::mem::replace(&mut self.over, true) {
                    self.before = self.times.iter().copied().min_by(f64::total_cmp);
                    self.beaten |= self.before.is_none_or(|before| *seconds < before);
                    self.times.insert(0, *seconds);
                }
                ui.label(theme::strong(time(*seconds), 52.0));
                // Against all times before it, those of today too: the best saved solve is looked up only with the next scramble.
                // [Claude Opus 5.6, 2026-12-26]
                if let Some(before) = self.before {
                    let gap = seconds - before;
                    let words =
                        if gap < 0.0 { format!("Your new best, by {}", time(-gap)) } else { format!("{} behind your best", time(gap)) };
                    ui.label(theme::muted(words));
                }
            }
            Phase::Missed => {
                let words = "The camera lost sight of some turns, so this solve has no time.";
                theme::banner(ui, theme::WARNING, "No time for this one", |ui| ui.add(egui::Label::new(theme::noted(words)).wrap()));
            }
        }
        if !matches!(phase, Phase::Solving { .. }) {
            self.numbers(ui);
            ui.horizontal(|ui| {
                // Space only once the solve is over: hands used to other timers press it on a scrambled cube, and it was lost.
                // [Claude Opus 5.6, 2026-12-26]
                let over = matches!(phase, Phase::Solved(_) | Phase::Missed);
                let hover = if over { "A new one from where your cube is now (Space)" } else { "A new one from where your cube is now" };
                if ui.button("New scramble").on_hover_text(hover).clicked() || over && ui.input(|i| i.key_pressed(egui::Key::Space)) {
                    self.scramble(cube, &ctx);
                }
                if self.best.is_some() {
                    ui.checkbox(&mut self.race, "Race my best");
                }
            });
            self.beside(ui, None);
        }
    }

    /// The best solve, played along; still at its start before the clock runs. [Claude Opus 5.6, 2026-12-26]
    fn beside(&mut self, ui: &mut egui::Ui, seconds: Option<f64>) {
        let Some(best) = self.best.as_mut().filter(|_| self.race) else { return };
        best.at(seconds.unwrap_or(-1.0));
        let done = seconds.is_some_and(|seconds| seconds >= best.seconds);
        let words =
            if done { format!("Your best was done after {}", time(best.seconds)) } else { format!("Your best: {}", time(best.seconds)) };
        ui.label(theme::muted(words));
        let side = ui.available_width().min(200.0);
        best.cube.show(ui, side);
    }

    /// One with a scramble, some times and a best solve, for a picture. [Claude Opus 5.6, 2026-12-26]
    #[cfg(test)]
    pub fn staged(ctx: &egui::Context) -> Panel {
        let mut panel = Panel::default();
        panel.switch(true, Some(&Cube::solved()), None, ctx);
        while panel.ready().is_none() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let best = Best::of(&crate::stats::tests::example(0, 1.0, ""));
        (panel.times, panel.best, panel.race) = (vec![12.31, 13.8, 11.9, 15.02, 12.77], Some(best), true);
        panel
    }

    fn numbers(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for n in [5, 12] {
                if let Some((now, _)) = averages(&self.times, n) {
                    ui.label(theme::muted(format!("Average of {n}")));
                    ui.label(theme::strong(time(now), 15.0));
                    ui.add_space(8.0);
                }
            }
        });
        let newest: Vec<String> = self.times.iter().take(5).map(|&seconds| time(seconds)).collect();
        if !newest.is_empty() {
            ui.add(egui::Label::new(theme::faint(format!("Newest: {}", newest.join(", ")))).wrap());
        }
    }
}

fn chips(ui: &mut egui::Ui, path: &Path, done: usize) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
        for (i, &turn) in path.turns.iter().enumerate() {
            let kind = match i.cmp(&done) {
                std::cmp::Ordering::Less => Chip::Done,
                std::cmp::Ordering::Equal => Chip::Now,
                std::cmp::Ordering::Greater => Chip::Ahead,
            };
            theme::chip(ui, MOVES[turn], kind);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_decode::state::solved_state;

    /// Turns with a quarter second each
    fn at(turns: &[usize]) -> Vec<(usize, f64)> {
        turns.iter().enumerate().map(|(i, &turn)| (turn, i as f64 * 0.25)).collect()
    }

    fn cube_after(state: State, turns: &[usize]) -> State {
        turns.iter().fold(state, |state, &turn| apply_move(&state, turn))
    }

    /// A scramble with a half turn in it, so that both ways round can be tried
    fn path() -> (Path, usize) {
        loop {
            let path = Path::drawn(&Cube::solved(), dice()).unwrap();
            let half = path.turns.iter().position(|&turn| MOVES[turn].ends_with('2'));
            if let Some(half) = half.filter(|half| *half > 0) {
                return (path, half);
            }
        }
    }

    /// Breaks if a scramble does not lead to its cube, two are the same, or the way from another cube leads elsewhere.
    #[test]
    fn a_scramble_leads_to_its_cube_from_anywhere() {
        let (one, two) = (path().0, path().0);
        assert_ne!(one.scramble, two.scramble);
        assert_eq!((&one.scramble, cube_after(solved_state(), &one.scramble)), (&one.turns, *one.target()));
        let from = Cube::solved().apply("R U2 F'");
        let on = one.from(&from).unwrap();
        assert_eq!((on.target(), &on.scramble), (one.target(), &on.scramble));
        assert_eq!(cube_after(state_of(&from), &on.turns), *one.target());
        assert_eq!(cube_after(solved_state(), &on.scramble), *one.target(), "it is kept from a solved cube");
    }

    /// Breaks if a turn of the scramble is not ticked off, a half turn made in two quarters counts as wrong, or a wrong turn is not
    /// told with the way back.
    #[test]
    fn the_scramble_is_followed() {
        let (path, half) = path();
        let turns = path.turns.clone();
        let mut timer = Timer::new(path);
        for done in 0..half {
            timer.update(&cube_after(solved_state(), &turns[..done]), &at(&turns[..done]), None, 9.0);
            assert_eq!(timer.phase, Phase::Scrambling { done, half: false });
        }
        for quarter in [turns[half] - 1, turns[half] + 1] {
            let made = [&turns[..half], &[quarter]].concat();
            timer.update(&cube_after(solved_state(), &made), &at(&made), None, 9.0);
            assert_eq!(timer.phase, Phase::Scrambling { done: half, half: true }, "{quarter}");
        }
        // Another side: wrong
        let on = [&turns[..half], &turns[half..=half]].concat();
        timer.update(&cube_after(solved_state(), &on), &at(&on), None, 9.0);
        assert_eq!(timer.phase, Phase::Scrambling { done: half + 1, half: false });
        let wrong = (0..18)
            .step_by(3)
            .find(|wrong| turns.get(half + 1).is_none_or(|next| next / 3 != wrong / 3) && turns[half] / 3 != wrong / 3)
            .unwrap();
        let made = [on.clone(), vec![wrong, wrong + 1]].concat();
        timer.update(&cube_after(solved_state(), &made), &at(&made), None, 9.0);
        assert_eq!(timer.phase, Phase::Astray { done: half + 1, back: vec![wrong + 1, wrong + 2] });
        // Worked out anew: how it came there is not known
        timer.update(&cube_after(solved_state(), &made), &[], None, 9.0);
        assert_eq!(timer.phase, Phase::Astray { done: half + 1, back: vec![] });
        timer.update(&cube_after(solved_state(), &on), &at(&on), None, 9.0);
        assert_eq!(timer.phase, Phase::Scrambling { done: half + 1, half: false });
    }

    /// Breaks if the clock runs before the first turn, or not from it.
    #[test]
    fn the_clock_starts_with_the_first_turn() {
        let (path, _) = path();
        let (turns, target) = (path.turns.clone(), *path.target());
        let mut timer = Timer::new(path);
        timer.update(&target, &at(&turns), Some(turns.len()), 60.0);
        assert_eq!(timer.phase, Phase::Ready);
        let more = [at(&turns), vec![(0, 60.0), (3, 60.4)]].concat();
        timer.update(&target, &more, Some(turns.len()), 61.5);
        let Phase::Solving { since } = timer.phase else { panic!("{:?}", timer.phase) };
        assert!((since.elapsed().as_secs_f64() - 1.5).abs() < 0.2);
    }

    /// The panel drawn for a phase, and its words
    fn drawn(panel: &mut Panel, ctx: &egui::Context, phase: Option<&Phase>, events: Vec<egui::Event>) -> String {
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 700.0));
        let input = egui::RawInput { screen_rect: Some(size), events, ..Default::default() };
        let shapes =
            ctx.run(input, |ctx| drop(egui::CentralPanel::default().show(ctx, |ui| panel.show(ui, phase, &Cube::solved(), true)))).shapes;
        assert_eq!(crate::legible::hard_to_read(&shapes), [""; 0]);
        fn text(shape: &egui::Shape, out: &mut String) {
            match shape {
                egui::Shape::Text(text) => out.push_str(&format!("{}\n", text.galley.text())),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| text(shape, out)),
                _ => {}
            }
        }
        let mut out = String::new();
        shapes.iter().for_each(|clipped| text(&clipped.shape, &mut out));
        out
    }

    fn waited(panel: &mut Panel) -> Path {
        let since = Instant::now();
        loop {
            if let Some(path) = panel.ready() {
                return path;
            }
            assert!(since.elapsed().as_secs() < 20, "no scramble came");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Breaks if a phase has no words, a time counts twice or not at all, the best solve can't be raced, or Space brings no new
    /// scramble. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn the_panel_goes_through_a_solve() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut panel = Panel::default();
        assert_eq!(panel.ready(), None);
        panel.switch(true, Some(&Cube::solved()), None, &ctx);
        assert!(drawn(&mut panel, &ctx, None, vec![]).contains("Drawing a scramble"));
        let path = waited(&mut panel);
        let saved = |slower: f64| crate::stats::tests::example(0, slower, "");
        (panel.times, panel.best) = (vec![13.0, 12.0, 11.0, 14.0], Some(Best::of(&saved(1.0))));
        let said = drawn(&mut panel, &ctx, Some(&Phase::Scrambling { done: 2, half: false }), vec![]);
        assert!(said.contains("Scramble your cube") && said.contains(MOVES[path.turns[0]]) && said.contains("Race my best"), "{said}");
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Scrambling { done: 2, half: true }), vec![]).contains("Once more"));
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Astray { done: 2, back: vec![5, 0] }), vec![]).contains("Turn R' U to get back"));
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Astray { done: 2, back: vec![] }), vec![]).contains("go on from here"));
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Ready), vec![]).contains("starts with your first turn"));
        panel.race = true;
        let since = Instant::now() - Duration::from_millis(3000);
        let said = drawn(&mut panel, &ctx, Some(&Phase::Solving { since }), vec![]);
        assert!(said.starts_with("3.0") && said.contains("Your best: 10.6"), "{said}");
        assert!(panel.best.as_ref().unwrap().made > 5, "the best one is under way");
        let said = drawn(&mut panel, &ctx, Some(&Phase::Solving { since: since - Duration::from_secs(20) }), vec![]);
        assert!(said.contains("was done after 10.6"), "{said}");
        for _ in 0..3 {
            let said = drawn(&mut panel, &ctx, Some(&Phase::Solved(12.5)), vec![]);
            assert!(said.contains("12.50 s") && said.contains("behind your best") && said.contains("Average of 5"), "{said}");
        }
        assert_eq!(panel.times, [12.5, 13.0, 12.0, 11.0, 14.0], "written down once");
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Missed), vec![]).contains("no time"));
        let space =
            egui::Event::Key { key: egui::Key::Space, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
        drawn(&mut panel, &ctx, Some(&Phase::Ready), vec![space.clone()]);
        assert!(panel.next.is_none(), "a scrambled cube is not thrown away by a habit");
        drawn(&mut panel, &ctx, Some(&Phase::Solved(12.5)), vec![space]);
        assert_ne!(waited(&mut panel).scramble, path.scramble);
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Solved(9.0)), vec![]).contains("Your new best"));
        // The next is held against that one, not against the saved one it beat
        panel.over = false;
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Solved(9.5)), vec![]).contains("0.50 s behind your best"));
    }

    /// Breaks if a new best is not the one raced from the next scramble on, or the saved times are counted twice then.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_new_best_is_the_one_raced() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let folder = std::env::temp_dir().join(format!("cubevision-timer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let shelf = cube_solves::Shelf::new(folder.clone(), 0.0);
        let saved = |at: i64, slower: f64| crate::stats::tests::example(at, slower, "");
        shelf.import(&[saved(0, 1.0)], 0).unwrap();
        let mut panel = Panel::default();
        panel.switch(true, Some(&Cube::solved()), Some(folder.clone()), &ctx);
        let until = |panel: &mut Panel, done: &dyn Fn(&Panel) -> bool| {
            let since = Instant::now();
            while !done(panel) {
                panel.ready();
                assert!(since.elapsed().as_secs() < 20, "it never came");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        until(&mut panel, &|panel| panel.loaded && panel.path.is_some());
        let first = panel.best.as_ref().unwrap().seconds;
        let faster = saved(600, 0.5);
        shelf.import(std::slice::from_ref(&faster), 0).unwrap();
        assert!(drawn(&mut panel, &ctx, Some(&Phase::Solved(faster.seconds())), vec![]).contains("Your new best"));
        panel.scramble(&Cube::solved(), &ctx);
        until(&mut panel, &|panel| panel.best.as_ref().unwrap().seconds < first);
        assert_eq!(panel.best.as_ref().unwrap().seconds, faster.seconds());
        assert_eq!(panel.times, [faster.seconds(), first]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if a cube no scramble starts from leaves the panel waiting for ever, or one not known yet gets a scramble.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_scramble_that_fails_is_told() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut panel = Panel::default();
        panel.switch(true, None, None, &ctx);
        assert!(panel.stale && panel.next.is_none());
        assert!(!drawn(&mut panel, &ctx, None, vec![]).contains("No scramble was found"), "it is only not known yet");
        // One corner twisted: no turns solve it
        let mut stickers = *Cube::solved().stickers();
        (stickers[8], stickers[9], stickers[20]) = (stickers[9], stickers[20], stickers[8]);
        panel.switch(true, Some(&Cube::from_stickers(stickers)), None, &ctx);
        let since = Instant::now();
        while panel.next.is_some() {
            assert_eq!(panel.ready(), None);
            assert!(since.elapsed().as_secs() < 20, "it never ended");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(drawn(&mut panel, &ctx, None, vec![]).contains("No scramble was found"));
        panel.switch(false, None, None, &ctx);
        assert!(!panel.on && !panel.stale);
    }

    /// Breaks if the numbers of chance are not below their limit, or leave some out.
    #[test]
    fn chance_gives_every_number() {
        let mut dice = dice();
        let mut seen = [0; 12];
        (0..12_000).for_each(|_| seen[dice(12)] += 1);
        assert!(seen.iter().all(|n| (800..1200).contains(n)), "{seen:?}");
    }
}
