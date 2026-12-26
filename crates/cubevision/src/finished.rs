//! When a solve is finished, and what is kept of it. A video and a timer say where a solve begins and ends; in front of the live
//! camera it has to be told from scrambling and from practising a few turns. [Claude Opus 5.6, 2026-12-25]

use anyhow::Result;
use cube_decode::pipeline::VisionResult;
use cube_decode::reading::State;
use cube_decode::state::{MOVES, apply_move};
use cube_solves::{How, Parts, Solve};

/// Stickers, the middles too, that may be where they belong for the cube to count as scrambled. Mixed by chance it has about
/// 14, in the middle of a few practised turns about 40. [Claude Opus 5.6, 2026-12-25]
const MIXED: usize = 27;
/// The pause between scrambling and solving, seconds, at the least: the cuber looks at the cube
const LOOK: f64 = 2.0;
/// A cube worked out anew this soon after a turn, in a solve of more turns than this: turns of that solve were lost
const LOST_WITHIN: f64 = 20.0;
const LOST_AFTER: usize = 3;

/// The solve a result holds. `start`: when it began and `ms`: how long it took, milliseconds, in the clock of the result's moves.
/// None for one that did not end solved. [Claude Opus 5.6, 2026-12-25]
pub fn of_result(r: &VisionResult, scramble: &str, (how, at, fps): (How, i64, f64), start: f64, ms: f64) -> Option<Result<Solve>> {
    let turns: Vec<(&str, f64)> = r.timed.iter().map(|turn| (turn.token.as_str(), turn.t - start)).collect();
    (r.solved && !turns.is_empty()).then(|| Solve::new(&Parts { at, ms, fps, how, scramble, turns: &turns }))
}

/// What: the solve found in a video, if it is one. Its day is the file's: a video is often read long after it was filmed.
/// [Claude Opus 5.6, 2026-12-25]
pub fn of_video(request: &crate::solve::Request, found: &crate::solve::Solve) -> Option<Result<Solve>> {
    if found.mismatch {
        return None;
    }
    let filmed = std::fs::metadata(&request.video).and_then(|file| file.modified()).ok();
    let filmed = filmed.and_then(|at| at.duration_since(std::time::UNIX_EPOCH).ok()).map(|since| since.as_secs() as i64);
    let from = (How::Video, filmed.unwrap_or_else(cube_solves::solve::now), found.info.fps);
    let rec = &found.result.reconstruction;
    of_result(&found.result, &request.scramble, from, rec.start, rec.time)
}

/// The turns of a live cube with their times, and the solves in them
#[derive(Debug, Default)]
pub struct Finished {
    start: Option<State>,
    /// Each turn and when it was first seen, seconds
    turns: Vec<(usize, f64)>,
    /// Turns up to the last time the cube was solved
    from: usize,
    /// Turns of the solve under way were lost: it is not kept
    lost: bool,
    /// The scramble the timer asked for, and the cube it leads to: the solve begins there, however short the look at it.
    /// [Claude Opus 5.6, 2026-12-26]
    expected: Option<(Vec<usize>, State)>,
    /// Turns up to that cube, once it was reached
    begun: Option<usize>,
}

/// A solve seen live: the turns that mixed the cube, if they were seen too, and those that solved it
#[derive(Debug, PartialEq)]
pub struct Seen {
    pub scramble: Vec<usize>,
    pub turns: Vec<(usize, f64)>,
}

impl Seen {
    /// From the first turn to the last. [Claude Opus 5.6, 2026-12-26]
    pub fn seconds(&self) -> f64 {
        self.turns.first().zip(self.turns.last()).map_or(0.0, |((_, first), (_, last))| last - first)
    }

    /// [Claude Opus 5.6, 2026-12-25]
    pub fn solve(&self, at: i64, fps: f64) -> Result<Solve> {
        let start = self.turns.first().map_or(0.0, |(_, t)| *t);
        let turns: Vec<(&str, f64)> = self.turns.iter().map(|(turn, t)| (MOVES[*turn], (t - start) * 1000.0)).collect();
        let scramble: Vec<&str> = self.scramble.iter().map(|turn| MOVES[*turn]).collect();
        let ms = turns.last().map_or(0.0, |(_, t)| *t);
        Solve::new(&Parts { at, ms, fps, how: How::Live, scramble: &scramble.join(" "), turns: &turns })
    }
}

fn is_mixed(state: &State, solved: &State) -> bool {
    state.iter().zip(solved).filter(|(one, other)| one == other).count() <= MIXED
}

impl Finished {
    /// A solve of this scramble comes next; None: any solve again. [Claude Opus 5.6, 2026-12-26]
    pub fn expect(&mut self, scramble: Option<(Vec<usize>, State)>) {
        (self.expected, self.begun, self.lost) = (scramble, None, false);
    }

    /// Turns seen before the solve expected; None: its scramble is not done
    pub fn begun(&self) -> Option<usize> {
        self.begun
    }

    /// Every turn and when it was first seen, seconds
    pub fn turns(&self) -> &[(usize, f64)] {
        &self.turns
    }

    /// Whether turns of the solve expected were lost
    pub fn missed(&self) -> bool {
        self.expected.is_some() && self.lost
    }

    /// What: one frame's news: the cube the turns are counted from, those written and those that may still change; the solve
    /// they just ended, if they did. `anew`: that cube was just worked out from its sides. Why a turn has the time it was first
    /// seen: it is written only some frames later, once it is sure. [Claude Opus 5.6, 2026-12-25]
    pub fn update(&mut self, (start, anew): (&State, bool), written: &[usize], pending: &[usize], solved: &State, t: f64) -> Option<Seen> {
        if anew || self.start.as_ref() != Some(start) {
            let going = self.turns.len() - self.from > LOST_AFTER && self.turns.last().is_some_and(|(_, last)| t - last < LOST_WITHIN);
            // Under the timer any turn since the scramble counts: its time would be too short without it
            let timed = self.begun.is_some_and(|begun| self.turns.len() > begun);
            let lost = if self.expected.is_some() { self.lost || timed } else { (self.lost || going) && start != solved };
            *self = Finished { start: Some(*start), lost, expected: self.expected.take(), ..Finished::default() };
        }
        let now = written.iter().chain(pending);
        let same = self.turns.iter().zip(now.clone()).take_while(|((had, _), turn)| had == *turn).count();
        self.turns.truncate(same);
        self.turns.extend(now.skip(same).map(|&turn| (turn, t)));
        // One taken back by hand may be from before
        self.from = self.from.min(written.len());
        let states: Vec<State> = std::iter::once(*start)
            .chain(written.iter().scan(*start, |state, &turn| {
                *state = apply_move(state, turn);
                Some(*state)
            }))
            .collect();
        if let Some((_, target)) = self.expected.as_ref().filter(|_| !self.lost) {
            // The last time the cube was so: a turn too many at the end of a scramble is taken back
            self.begun = states.iter().rposition(|state| state == target);
            self.from = self.begun.unwrap_or(self.from);
        }
        if written.len() == self.from || states[written.len()] != *solved {
            return None;
        }
        let from = std::mem::replace(&mut self.from, written.len());
        if std::mem::take(&mut self.lost) {
            return None;
        }
        let turns = &self.turns[from..written.len()];
        if let Some((scramble, _)) = self.begun.take().and_then(|_| self.expected.take()) {
            return Some(Seen { scramble, turns: turns.to_vec() });
        }
        if is_mixed(&states[from], solved) {
            return Some(Seen { scramble: Vec::new(), turns: turns.to_vec() });
        }
        // Scrambled in front of the camera: the longest pause with a mixed cube is where the solve begins
        let pause = |i: &usize| turns[*i].1 - turns[*i - 1].1;
        let begins = (1..turns.len()).filter(|i| is_mixed(&states[from + i], solved)).max_by(|a, b| pause(a).total_cmp(&pause(b)))?;
        let scramble = turns[..begins].iter().map(|(turn, _)| *turn).collect();
        (pause(&begins) >= LOOK).then(|| Seen { scramble, turns: turns[begins..].to_vec() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_decode::state::solved_state;

    const SCRAMBLE: [usize; 12] = [3, 1, 8, 12, 10, 15, 5, 0, 7, 14, 9, 4];

    fn undone(turns: &[usize]) -> Vec<usize> {
        turns.iter().rev().map(|turn| turn / 3 * 3 + 2 - turn % 3).collect()
    }

    fn mixed_by(turns: &[usize]) -> State {
        turns.iter().fold(solved_state(), |state, &turn| apply_move(&state, turn))
    }

    /// Turns made one after the other, each `gap(i)` seconds after the one before, written two turns late as the tracker does;
    /// the solves seen. [Claude Opus 5.6, 2026-12-25]
    fn made(finished: &mut Finished, start: &State, turns: &[usize], gap: impl Fn(usize) -> f64) -> Vec<Seen> {
        let (mut t, mut out) = (100.0, Vec::new());
        for i in 0..turns.len() + 2 {
            t += gap(i);
            let (written, seen) = (i.saturating_sub(1), (i + 1).min(turns.len()));
            out.extend(finished.update((start, false), &turns[..written], &turns[written..seen], &solved_state(), t));
        }
        out
    }

    /// Breaks if a mixed cube solved in front of the camera is not one solve, or its times are those the turns were written at.
    #[test]
    fn a_mixed_cube_that_is_solved_is_a_solve() {
        let (start, turns) = (mixed_by(&SCRAMBLE), undone(&SCRAMBLE));
        let seen = made(&mut Finished::default(), &start, &turns, |_| 0.5);
        assert_eq!(seen.len(), 1);
        assert_eq!((seen[0].scramble.len(), seen[0].turns.iter().map(|(turn, _)| *turn).collect::<Vec<_>>()), (0, turns));
        let solve = seen[0].solve(1000, 30.0).unwrap();
        assert_eq!((solve.ms, solve.count(), solve.gaps()), (5500, 12, [vec![0], vec![15; 11]].concat()));
    }

    /// Breaks if scrambling in front of the camera counts as part of the solve, or a second solve does not follow the first.
    #[test]
    fn scrambling_is_told_from_solving() {
        let round = [SCRAMBLE.to_vec(), undone(&SCRAMBLE)].concat();
        let twice = [round.clone(), round].concat();
        let seen = made(&mut Finished::default(), &solved_state(), &twice, |i| if i % 24 == 12 { 5.0 } else { 0.4 });
        assert_eq!(seen.len(), 2);
        for seen in seen {
            assert_eq!((seen.scramble.as_slice(), seen.turns.len()), (&SCRAMBLE[..], 12));
            assert_eq!(seen.solve(0, 30.0).unwrap().ms, 4400);
        }
    }

    /// Breaks if a solve under the timer needs a pause to be one, begins anywhere but at the scrambled cube, or has a time although
    /// turns of it were lost. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_solve_expected_begins_at_its_scramble() {
        let target = mixed_by(&SCRAMBLE);
        let expected = || Some((SCRAMBLE.to_vec(), target));
        // At once, and after a turn too many that is taken back
        for extra in [vec![], vec![0, 2]] {
            let mut finished = Finished::default();
            finished.expect(expected());
            let all = [SCRAMBLE.to_vec(), extra.clone(), undone(&SCRAMBLE)].concat();
            let seen = made(&mut finished, &solved_state(), &all, |_| 0.4);
            assert_eq!(seen.len(), 1);
            assert_eq!((seen[0].scramble.as_slice(), seen[0].turns.len()), (&SCRAMBLE[..], 12));
            assert_eq!(seen[0].solve(0, 30.0).unwrap().ms, 4400);
            assert_eq!((finished.begun(), finished.missed()), (None, false));
        }
        // The cube is worked out anew while it is looked at, then in the solve
        let (mut finished, turns) = (Finished::default(), undone(&SCRAMBLE));
        finished.expect(expected());
        assert_eq!(made(&mut finished, &solved_state(), &SCRAMBLE, |_| 0.4), []);
        assert_eq!(finished.begun(), Some(12));
        finished.update((&target, true), &[], &[], &solved_state(), 300.0);
        assert_eq!((finished.begun(), finished.missed()), (Some(0), false));
        finished.update((&target, false), &turns[..2], &[], &solved_state(), 301.0);
        let later = turns[..3].iter().fold(target, |state, &turn| apply_move(&state, turn));
        finished.update((&later, true), &[], &[], &solved_state(), 302.0);
        assert!(finished.missed());
        assert_eq!(made(&mut finished, &later, &turns[3..], |_| 0.4), [], "it has no time");
    }

    /// Breaks if turns that are no solve are kept as one: an algorithm practised, a scramble undone without a look at it, a solve
    /// of which turns were lost. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn what_is_no_solve_is_not_kept() {
        // R U R' U' six times, with a pause in it
        let practised = [3, 0, 5, 2].repeat(6);
        assert_eq!(made(&mut Finished::default(), &solved_state(), &practised, |i| if i == 9 { 9.0 } else { 0.2 }), []);
        let at_once = [SCRAMBLE.to_vec(), undone(&SCRAMBLE)].concat();
        assert_eq!(made(&mut Finished::default(), &solved_state(), &at_once, |_| 0.4), []);
        // A cube that starts nearly solved
        assert_eq!(made(&mut Finished::default(), &mixed_by(&[3]), &[5], |_| 1.0), []);

        let (start, turns) = (mixed_by(&SCRAMBLE), undone(&SCRAMBLE));
        let later = turns[..6].iter().fold(start, |state, &turn| apply_move(&state, turn));
        let mut finished = Finished::default();
        assert_eq!(made(&mut finished, &start, &turns[..6], |_| 0.5), []);
        assert_eq!(finished.update((&later, true), &[], &[], &solved_state(), 105.0), None);
        assert_eq!(made(&mut finished, &later, &turns[6..], |_| 0.5), [], "only half of it was seen");
        // The next one is whole again, and so is one begun long after another was left
        assert_eq!(finished.update((&start, true), &[], &[], &solved_state(), 130.0), None);
        assert_eq!(made(&mut finished, &start, &turns, |_| 0.5).len(), 1);
        assert_eq!(made(&mut finished, &later, &turns[6..10], |_| 0.5), []);
        assert_eq!(finished.update((&start, true), &[], &[], &solved_state(), 500.0), None);
        assert_eq!(made(&mut finished, &start, &turns, |_| 0.5).len(), 1);
    }

    /// Breaks if a video's solve is not kept with its turns, times and day, or one with another scramble is. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_video_gives_its_solve() {
        let shown = crate::example::shown();
        let (turns, time) = (shown.result.timed.len(), shown.result.reconstruction.time);
        let video = std::env::temp_dir().join(format!("cubevision-finished-{}.mp4", std::process::id()));
        std::fs::write(&video, "x").unwrap();
        let request = crate::solve::Request::new(video.clone(), shown.scramble.clone());
        let codec = String::new();
        let info = cube_capture::VideoInfo { width: 1, height: 1, fps: 60.0, codec, rotation: 0, duration: None, frames: None };
        let mut found = crate::solve::Solve {
            info,
            device: String::new(),
            note: None,
            found: 1,
            mirrored: false,
            result: shown.result,
            mismatch: false,
            warning: None,
            read_seconds: 1.0,
            decode_seconds: 1.0,
            frames_read: 1,
        };
        let solve = of_video(&request, &found).unwrap().unwrap();
        assert_eq!((solve.count(), f64::from(solve.ms), solve.rate, solve.gaps()[0]), (turns, time.round(), 60_000, 0));
        assert!((cube_solves::solve::now() - solve.at).abs() < 60 && solve.scramble() == shown.scramble);
        found.mismatch = true;
        assert!(of_video(&request, &found).is_none());
        std::fs::remove_file(video).unwrap();
    }

    /// What a reader tells of three sides, a sticker in twelve wrong. As in `cube-decode`'s tests of the same follower
    fn faces(state: &State, sides: [usize; 3], frame: usize) -> Vec<cube_decode::FaceReading> {
        let face = |f: usize| cube_decode::FaceReading {
            center: f as u8,
            stickers: std::array::from_fn(|i| {
                let real = state[f * 9 + cube_decode::state::ROT[0][i]];
                let told = if (frame * 7 + f * 9 + i).is_multiple_of(12) { (real + 1) % 6 } else { real };
                Some(std::array::from_fn(|c| if c as u8 == told { 0.88 } else { 0.024 }))
            }),
            rotation: Some([0.97, 0.01, 0.01, 0.01]),
        };
        sides.map(face).into()
    }

    /// Breaks if a cube scrambled, looked at and solved in front of the camera, read with mistakes and followed as the live mode
    /// follows it, does not become one solve with the turns made and their times. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_solve_is_seen_through_the_follower() {
        let solved = solved_state();
        let (mut watch, mut finished) = (cube_decode::watch::Watch::new(solved), Finished::default());
        let (mut frame, mut state, mut out) = (0usize, solved, Vec::new());
        let mut show = |state: &State, sides, frames: usize| {
            for _ in 0..frames {
                let t = frame as f64 / 30.0;
                let found = watch.update(&faces(state, sides, frame), t);
                if watch.known() {
                    out.extend(finished.update((watch.start(), found), &watch.written(), watch.pending(), &solved, t));
                }
                frame += 1;
            }
        };
        show(&state, [0, 1, 2], 30);
        for turn in SCRAMBLE {
            state = apply_move(&state, turn);
            show(&state, [0, 1, 2], 16);
        }
        for sides in [[0, 2, 4], [3, 4, 5], [3, 5, 1], [0, 1, 2]] {
            show(&state, sides, 30);
        }
        let back = undone(&SCRAMBLE);
        for &turn in &back {
            state = apply_move(&state, turn);
            show(&state, [0, 1, 2], 12);
        }
        show(&state, [0, 1, 2], 40);
        assert_eq!(out.len(), 1, "{out:?}");
        let solve = out[0].solve(0, 30.0).unwrap();
        assert_eq!(out[0].turns.iter().map(|(turn, _)| *turn).collect::<Vec<_>>(), back);
        assert_eq!(out[0].scramble, SCRAMBLE);
        assert!((i64::from(solve.ms) - 4400).abs() <= 200, "11 times 12 pictures: {} ms", solve.ms);
    }

    /// Breaks if a turn taken back by hand leaves its time, or stops the solve from being seen. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_turn_taken_back_is_forgotten() {
        let (start, turns) = (mixed_by(&SCRAMBLE), undone(&SCRAMBLE));
        let (mut finished, solved) = (Finished::default(), solved_state());
        let wrong = [&turns[..3], &[turns[3] / 3 * 3 + (turns[3] + 1) % 3]].concat();
        assert_eq!(finished.update((&start, false), &wrong, &[], &solved, 1.0), None);
        assert_eq!(finished.update((&start, false), &turns[..3], &[], &solved, 2.0), None);
        let seen = finished.update((&start, false), &turns, &[], &solved, 3.0).unwrap();
        assert_eq!(seen.turns.iter().map(|(_, t)| *t).collect::<Vec<_>>(), [vec![1.0; 3], vec![3.0; 9]].concat());
    }
}
