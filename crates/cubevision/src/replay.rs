//! A solve found in a video, played back: the cube at any moment of it

use cube_core::Cube;
use cube_decode::orientation::{OrientationTrack, Quat, decode_track, orientation_at, quat_conj, quat_mul, quat_of, rotation_of};
use cube_decode::pipeline::VisionResult;
use cube_decode::present::leading_rotation;
use cube_decode::reconstruct::{PAUSE, Phase, Reconstruction};

/// Time shown before the first turn and after the last, ms
const MARGIN: f64 = 600.0;

pub struct Replay {
    /// The scrambled cube, held as it was scrambled
    start: Cube,
    /// The face turns, as made in the hands that scrambled: what the 3D cube plays
    pub turns: Vec<String>,
    /// What is written for each turn: the turn itself, or a rotation and it, a wide move, a slice
    pub written: Vec<Vec<String>>,
    /// When each turn ends, ms from the start of the video
    pub times: Vec<f64>,
    /// How the cube is held as the solve is written: its cross down from the first turn
    held: Quat,
    /// The cube's orientation through the solve, when the video gave it, and the turn that sets it on `held`
    /// just before the first move
    track: Option<(OrientationTrack, Vec<Quat>, Quat)>,
}

/// A quaternion (w x y z) as the rotation matrix it stands for
pub fn matrix(&[w, x, y, z]: &Quat) -> [[f32; 3]; 3] {
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
    .map(|row| row.map(|v| v as f32))
}

impl Replay {
    pub fn new(scramble: &str, result: &VisionResult) -> Self {
        let times: Vec<f64> = result.timed.iter().map(|m| m.t).collect();
        // Shown as the solve is written: the cross down from the first turn (the solution's first rotations)
        let held = quat_of(&rotation_of(&leading_rotation(&result.reconstruction.solution).0));
        // The hold read in the video may be off by a whole turn of the cube: it is set at the first turn to the
        // hold written, and only the cube's turns since then are followed
        let track = result.orientation.as_ref().and_then(|o| o.track.clone()).zip(times.first()).map(|(track, first)| {
            let samples = decode_track(&track);
            let fix = quat_mul(&held, &quat_conj(&orientation_at(&track, &samples, first - 50.0)));
            (track, samples, fix)
        });
        Replay {
            start: Cube::solved().apply(&result.hold).apply(scramble),
            turns: result.timed.iter().map(|m| m.token.clone()).collect(),
            written: result.notation.clone(),
            times,
            held,
            track,
        }
    }

    /// Whether the cube follows the orientation read in the video
    pub fn follows(&self) -> bool {
        self.track.is_some()
    }

    /// How the whole cube is turned at this time of the video: as it was in the cuber's hands when the video
    /// gave its orientation, else as the solve is written
    pub fn orientation(&self, clock: f64) -> [[f32; 3]; 3] {
        match &self.track {
            Some((track, samples, fix)) => matrix(&quat_mul(fix, &orientation_at(track, samples, clock))),
            None => matrix(&self.held),
        }
    }

    /// How the cube is held as the solve is written, its cross down: how it stays when it is not to turn. [Claude Opus 5.6, 2026-12-23]
    pub fn still(&self) -> [[f32; 3]; 3] {
        matrix(&self.held)
    }

    /// A replay of plain turns, without an orientation: the cube they start from, each turn and when it ends
    pub fn of(start: Cube, turns: Vec<String>, times: Vec<f64>) -> Self {
        let written = turns.iter().map(|t| vec![t.clone()]).collect();
        Replay { start, turns, written, times, held: [1.0, 0.0, 0.0, 0.0], track: None }
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// The cube once the first `moves` turns are made
    pub fn cube_at(&self, moves: usize) -> Cube {
        self.turns.iter().take(moves).fold(self.start.clone(), |cube, token| cube.apply(token))
    }

    /// The turns made by this time of the video
    pub fn moves_at(&self, clock: f64) -> usize {
        self.times.iter().take_while(|&&t| t <= clock).count()
    }

    /// The times the replay runs between: a little before the first turn, a little after the last
    pub fn span(&self) -> (f64, f64) {
        match (self.times.first(), self.times.last()) {
            (Some(first), Some(last)) => (first - MARGIN, last + MARGIN),
            _ => (0.0, 0.0),
        }
    }

    /// The time just after turn `moves` (0: the start)
    pub fn time_of(&self, moves: usize) -> f64 {
        if moves == 0 { self.span().0 } else { self.times[moves.min(self.len()) - 1] }
    }
}

/// What the cube on screen must do after the playback moved
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    Nothing,
    /// Play these turns (indices into `Replay::turns`), one after the other
    Play(std::ops::Range<usize>),
    /// Show the cube as it is after this many turns, at once
    Set(usize),
}

/// Where the replay stands: the video's time, the turns made, whether it runs and how fast
#[derive(Clone, Debug, PartialEq)]
pub struct Playback {
    /// The video's time now, ms
    pub clock: f64,
    /// The turns the cube has been handed
    pub made: usize,
    pub playing: bool,
    /// 1: as filmed
    pub speed: f64,
}

/// The longest time one frame of the window moves the clock by, seconds: a window hidden for a while does not
/// throw every turn missed at the cube when it comes back
const LONGEST_FRAME: f64 = 0.1;

impl Playback {
    pub fn new(replay: &Replay) -> Self {
        Playback { clock: replay.span().0, made: 0, playing: true, speed: 1.0 }
    }

    /// To a time of the video, at once
    pub fn seek(&mut self, replay: &Replay, clock: f64) -> Change {
        let (from, to) = replay.span();
        self.clock = clock.clamp(from, to);
        self.made = replay.moves_at(self.clock);
        Change::Set(self.made)
    }

    /// One turn forward (played) or back (at once), by its rank: two turns ending at the same time are still
    /// two steps
    pub fn step(&mut self, replay: &Replay, forward: bool) -> Change {
        self.playing = false;
        if forward && self.made < replay.len() {
            self.made += 1;
            self.clock = replay.time_of(self.made);
            Change::Play(self.made - 1..self.made)
        } else if !forward && self.made > 0 {
            self.made -= 1;
            self.clock = replay.time_of(self.made);
            Change::Set(self.made)
        } else {
            Change::Nothing
        }
    }

    /// The clock moved on by a frame of the window (`elapsed` seconds since the last): the turns now due
    pub fn tick(&mut self, replay: &Replay, elapsed: f64) -> Change {
        if !self.playing {
            return Change::Nothing;
        }
        let end = replay.span().1;
        self.clock = (self.clock + elapsed.clamp(0.0, LONGEST_FRAME) * 1000.0 * self.speed).min(end);
        let due = replay.moves_at(self.clock);
        let from = self.made.min(due);
        self.made = self.made.max(due);
        if self.clock >= end {
            self.playing = false;
        }
        if from < due { Change::Play(from..due) } else { Change::Nothing }
    }
}

/// A stage of the solve (the cross, a pair, the last layer's two steps) on the video's clock
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub phase: Phase,
    /// ms of the video it runs between
    pub from: f64,
    pub to: f64,
    pub moves: u32,
    /// The pause before its first turn, ms (looking for its pieces)
    pub still: f64,
}

impl Stage {
    /// Its name as cubers write it
    pub fn name(&self) -> &'static str {
        match self.phase {
            Phase::Cross => "Cross",
            Phase::F2l1 => "Pair 1",
            Phase::F2l2 => "Pair 2",
            Phase::F2l3 => "Pair 3",
            Phase::F2l4 => "Pair 4",
            Phase::Oll => "OLL",
            Phase::Pll => "PLL",
        }
    }
}

/// The stages of a solve, one after the other from its first turn
pub fn stages(solve: &Reconstruction) -> Vec<Stage> {
    let mut from = solve.start;
    solve
        .splits
        .iter()
        .map(|split| {
            let stage = Stage { phase: split.phase, from, to: solve.start + split.end, moves: split.moves, still: split.recognition };
            from = stage.to;
            stage
        })
        .collect()
}

/// What: the stage that `stages[i]` was finished along with: a pair already made when the cross was done has no turn and no
/// time of its own. Why: it was shown as a stage of 0 moves in 0.00 s, which looks like a fault. [Claude Opus 5.6, 2026-12-23]
pub fn finished_with(stages: &[Stage], i: usize) -> Option<&Stage> {
    if stages[i].moves > 0 || stages[i].to > stages[i].from {
        return None;
    }
    stages[..i].iter().rev().find(|before| before.moves > 0)
}

/// What: the pauses of a solve, from the end of a turn to the end of the next, for those that take `PAUSE` or more: the
/// ones `Reconstruction::pause` adds up. Why: to show on the bar where the time went. [Claude Opus 5.6, 2026-12-23]
pub fn pauses(times: &[f64]) -> Vec<(f64, f64)> {
    times.windows(2).filter(|two| two[1] - two[0] >= PAUSE).map(|two| (two[0], two[1])).collect()
}

/// What: how long a solve stood still, in words. Why the share too: it says at once whether looking or turning is what to
/// work on. [Claude Opus 5.6, 2026-12-23]
pub fn stillness(solve: &Reconstruction) -> String {
    if solve.pause <= 0.0 || solve.time <= 0.0 {
        return format!("No pause of {:.1} s or more", PAUSE / 1000.0);
    }
    format!("Still for {:.2} s of it ({:.0} %)", solve.pause / 1000.0, 100.0 * solve.pause / solve.time)
}

/// What: each stage as a line: its moves, its name, its time in ms. A stage finished along with an earlier one is named
/// there, as cubers write it ("Cross + Pair 1"), not on an empty line. [Claude Opus 5.6, 2026-12-23]
fn lines(solve: &Reconstruction) -> Vec<(&str, String, f64)> {
    let stages = stages(solve);
    let mut lines: Vec<(&str, String, f64)> = Vec::new();
    for (i, split) in solve.splits.iter().enumerate() {
        match lines.last_mut() {
            Some((_, name, _)) if finished_with(&stages, i).is_some() => {
                name.push_str(" + ");
                name.push_str(stages[i].name());
            }
            _ => lines.push((split.alg.trim(), stages[i].name().to_owned(), split.duration)),
        }
    }
    lines
}

/// What: a link that plays the solve on the web, in Twizzle, the cubers' player of moves: the scramble as its set-up, a
/// line per stage. `hold`: the rotation the cube was held in to scramble. Why Twizzle: alg.cubing.net, which it follows, is
/// no longer worked on. Nothing is sent from here: the solve is in the link itself, and only who opens it asks the site.
/// [Claude Opus 5.6, 2026-12-23]
pub fn link(hold: &str, scramble: &str, solve: &Reconstruction) -> String {
    let setup = format!("{} {}", hold.trim(), scramble.trim());
    let alg: Vec<String> = lines(solve).iter().map(|(alg, name, _)| format!("{alg} // {name}")).collect();
    format!("https://alpha.twizzle.net/edit/?setup-alg={}&alg={}", in_a_link(setup.trim()), in_a_link(&alg.join("\n")))
}

/// A text as a part of a link: what is not a plain letter or digit as its bytes, a space as "+". [Claude Opus 5.6, 2026-12-23]
fn in_a_link(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' => out.push(char::from(byte)),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// A solve as text, to paste elsewhere: its scramble, then each stage's moves with its name and time
pub fn written(scramble: &str, solve: &Reconstruction) -> String {
    let mut out = format!("Scramble: {}\n\n", scramble.trim());
    for (alg, name, duration) in lines(solve) {
        out.push_str(&format!("{alg} // {name} ({:.2} s)\n", duration / 1000.0));
    }
    out.push_str(&format!(
        "\n{} moves in {:.2} s, {:.2} turns a second\n{} (read by cubevision)\n",
        solve.moves,
        solve.time / 1000.0,
        solve.tps,
        stillness(solve)
    ));
    out
}
