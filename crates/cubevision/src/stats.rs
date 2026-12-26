//! Numbers over many solves: averages as cubers count them, how the time is spread over the steps, and which cases of the last
//! layer take long. [Claude Opus 5.6, 2026-12-26]

use std::collections::BTreeMap;

use cube_core::Cube;
use cube_decode::pipeline::VisionResult;
use cube_decode::present::present_solve;
use cube_decode::reading::TimedMove;
use cube_decode::reconstruct::{Phase, reconstruct};
use cube_solves::Solve;
use cube_teach::{Case, Set};

use crate::coach;
use crate::replay::Replay;
use crate::replay_window::Shown;
use crate::window::Snapshot;

/// Solves looked into for the steps and cases: the newest, as one gets faster
const NEWEST: usize = 100;

/// What: the average of these times as competitions count it: without the best and the worst, or one in twenty of each. None for
/// less than three. [Claude Opus 5.6, 2026-12-26]
pub fn average(times: &[f64]) -> Option<f64> {
    if times.len() < 3 {
        return None;
    }
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let out = times.len().div_ceil(20);
    let kept = &sorted[out..times.len() - out];
    Some(kept.iter().sum::<f64>() / kept.len() as f64)
}

/// The average of the newest `n` times, and the best that any `n` in a row had; `times`: the newest first. [Claude Opus 5.6, 2026-12-26]
pub fn averages(times: &[f64], n: usize) -> Option<(f64, f64)> {
    let mut each = times.windows(n).filter_map(average);
    let now = each.next()?;
    Some((now, each.fold(now, f64::min)))
}

/// The result of a solve of which only the turns are known: what a video alone gives (its frames, how the cube was held) is left
/// empty. [Claude Opus 5.6, 2026-12-26]
pub fn result(start: &Cube, timed: Vec<TimedMove>) -> VisionResult {
    let tokens: Vec<String> = timed.iter().map(|turn| turn.token.clone()).collect();
    let notation = present_solve(start, &tokens, None);
    VisionResult {
        reconstruction: reconstruct(start, &timed, Some(&notation)),
        timed,
        agreement: 1.0,
        solved: true,
        read_frames: 0,
        frames: 0,
        hold: String::new(),
        orientation: None,
        notation,
        gaps: Vec::new(),
        frame_agreement: Vec::new(),
    }
}

/// What: a saved solve as its replay shows it. Why the cube is worked out from the solution: a cube that came mixed before the
/// camera has no scramble, and the turns that undo its solution are one. [Claude Opus 5.6, 2026-12-26]
pub fn shown(solve: &Solve) -> Shown {
    let solution = solve.solution();
    let ms = |frames: u64| frames as f64 * 1_000_000.0 / f64::from(solve.rate.max(1));
    let times = solve.gaps().into_iter().scan(0, |sum, gap| {
        *sum += gap;
        Some(ms(*sum))
    });
    let timed: Vec<TimedMove> = solution.split_whitespace().zip(times).map(|(token, t)| TimedMove { token: token.to_owned(), t }).collect();
    let tokens: Vec<String> = timed.iter().map(|turn| turn.token.clone()).collect();
    let undone = undone(&tokens);
    let start = Cube::solved().apply(&undone);
    let told = solve.scramble();
    let known = !told.is_empty() && Cube::solved().apply(&told).stickers() == start.stickers();
    let result = result(&start, timed);
    let about = if known { "" } else { "The camera didn't see the scramble. This one gives the same cube" };
    Shown {
        video: None,
        title: crate::saving::time(solve.seconds()),
        scramble: if known { told } else { undone },
        device: String::new(),
        ms_per_frame: None,
        mirrored: false,
        warning: None,
        result,
        about: about.to_owned(),
        snapshot: Snapshot::default(),
    }
}

/// The turns that undo these
fn undone(turns: &[String]) -> String {
    let back = |turn: &String| match turn.as_bytes().last() {
        Some(b'\'') => turn[..turn.len() - 1].to_owned(),
        Some(b'2') => turn.clone(),
        _ => format!("{turn}'"),
    };
    turns.iter().rev().map(back).collect::<Vec<_>>().join(" ")
}

/// A step's mean over the solves, seconds
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub whole: f64,
    /// Standing still before its first turn
    pub still: f64,
}

/// The steps told apart, in their order
pub const STEPS: [&str; 4] = ["Cross", "Pairs", "OLL", "PLL"];

/// A case met in the solves
#[derive(Clone, Debug)]
pub struct Met {
    pub set: &'static Set,
    pub case: &'static Case,
    pub times: Vec<f32>,
}

impl Met {
    pub fn mean(&self) -> f32 {
        self.times.iter().sum::<f32>() / self.times.len().max(1) as f32
    }
}

#[derive(Clone, Debug, Default)]
pub struct Insight {
    /// Solves made in these steps, of those looked into
    pub solves: usize,
    pub steps: [Step; 4],
    /// The slowest first
    pub cases: Vec<Met>,
}

/// What: what the newest solves have in common. A solve by another method has no such steps, and is left out. `solves`: the newest
/// first. Takes a while for a hundred: not for the window's thread. [Claude Opus 5.6, 2026-12-26]
pub fn insight(solves: &[Solve]) -> Insight {
    use rayon::prelude::*;
    let each: Vec<_> = solves.par_iter().take(NEWEST).filter_map(looked_into).collect();
    let mut out = Insight { solves: each.len(), ..Insight::default() };
    let mut cases: BTreeMap<(&str, &str), Met> = BTreeMap::new();
    for (steps, met) in each {
        for (sum, step) in out.steps.iter_mut().zip(steps) {
            sum.whole += step.whole / out.solves as f64;
            sum.still += step.still / out.solves as f64;
        }
        for (set, case, seconds) in met {
            let of = cases.entry((&set.id, &case.id)).or_insert_with(|| Met { set, case, times: Vec::new() });
            of.times.push(seconds);
        }
    }
    out.cases = cases.into_values().collect();
    out.cases.sort_by(|a, b| b.mean().total_cmp(&a.mean()));
    out
}

type Looked = ([Step; 4], Vec<(&'static Set, &'static Case, f32)>);

fn looked_into(solve: &Solve) -> Option<Looked> {
    let shown = shown(solve);
    let splits = &shown.result.reconstruction.splits;
    let of = |phase: Phase| match phase {
        Phase::Cross => 0,
        Phase::Oll => 2,
        Phase::Pll => 3,
        _ => 1,
    };
    let mut steps = [Step::default(); 4];
    for split in splits {
        let step = &mut steps[of(split.phase)];
        step.whole += split.duration / 1000.0;
        step.still += split.recognition / 1000.0;
    }
    // A cross that comes only with everything else is no cross: solved another way, or not at all
    let crossed = splits.iter().take_while(|split| split.phase != Phase::F2l1).any(|split| split.phase == Phase::Cross);
    if !crossed || steps[1].whole == 0.0 {
        return None;
    }
    let met = coach::lesson(&Replay::new(&shown.scramble, &shown.result), &shown.result).met;
    let seconds = |name: &str| if name == "OLL" { Some(steps[2].whole) } else { (name == "PLL").then_some(steps[3].whole) };
    Some((steps, met.iter().filter_map(|met| Some((met.set, met.case, seconds(met.step)? as f32))).collect()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cube_solves::{How, Parts};

    /// The example's solve as a saved one, `slower` times as slow
    pub fn example(at: i64, slower: f64, scramble: &str) -> Solve {
        let example = crate::example::shown().result;
        let start = example.reconstruction.start;
        let turns: Vec<(&str, f64)> = example.timed.iter().map(|turn| (turn.token.as_str(), (turn.t - start) * slower)).collect();
        let ms = turns.last().unwrap().1;
        Solve::new(&Parts { at, ms, fps: 30.0, how: How::Live, scramble, turns: &turns }).unwrap()
    }

    /// Breaks if an average counts the best or worst time, or one in a row is missed.
    #[test]
    fn averages_are_those_of_competitions() {
        assert_eq!(average(&[1.0, 2.0]), None);
        assert_eq!(average(&[10.0, 12.0, 11.0, 99.0, 1.0]), Some(11.0));
        assert_eq!(averages(&[10.0, 12.0, 11.0, 99.0], 5), None);
        // Newest first: the five before the last one were faster
        assert_eq!(averages(&[30.0, 10.0, 12.0, 11.0, 99.0, 1.0], 5), Some((17.666666666666668, 11.0)));
        let many: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(average(&many), Some(50.5), "five of each end left out");
    }

    /// Breaks if a saved solve is not replayed as it was: its cube, turns, times and steps, with the scramble known or not.
    #[test]
    fn a_saved_solve_is_replayed() {
        let example = crate::example::shown();
        for scramble in [crate::example::SCRAMBLE, ""] {
            let shown = shown(&super::tests::example(0, 1.0, scramble));
            let replay = Replay::new(&shown.scramble, &shown.result);
            let other = Replay::new(&example.scramble, &example.result);
            assert_eq!(replay.cube_at(0).stickers(), other.cube_at(0).stickers());
            assert_eq!(replay.turns, other.turns);
            assert!(replay.cube_at(replay.len()).stickers() == Cube::solved().stickers());
            let (one, two) = (&shown.result.reconstruction, &example.result.reconstruction);
            assert_eq!(one.splits.len(), two.splits.len());
            for (one, two) in one.splits.iter().zip(&two.splits) {
                assert!(one.phase == two.phase && (one.duration - two.duration).abs() < 70.0, "{one:?} {two:?}");
            }
            assert_eq!(shown.scramble == crate::example::SCRAMBLE, !scramble.is_empty());
        }
    }

    /// Breaks if the steps' times don't add up to the solve's, cases are not told or not sorted by time, or turns that are no such
    /// solve are counted.
    #[test]
    fn the_steps_and_cases_of_solves_are_summed_up() {
        let solves = [example(3, 1.0, ""), example(2, 2.0, "")];
        let found = insight(&solves);
        assert_eq!(found.solves, 2);
        let whole: f64 = found.steps.iter().map(|step| step.whole).sum();
        assert!((whole - (solves[0].seconds() + solves[1].seconds()) / 2.0).abs() < 0.1, "{whole} {:?}", found.steps);
        assert!(found.steps.iter().all(|step| step.still <= step.whole));
        assert!(!found.cases.is_empty() && found.cases.iter().all(|met| met.times.len() == 2), "{:?}", found.cases.len());
        assert!(found.cases.windows(2).all(|pair| pair[0].mean() >= pair[1].mean()));
        let turns: Vec<(&str, f64)> = ["R", "U", "R'", "U'"].iter().map(|turn| (*turn, 100.0)).collect();
        let other = Solve::new(&Parts { at: 0, ms: 400.0, fps: 30.0, how: How::Live, scramble: "", turns: &turns }).unwrap();
        assert_eq!(insight(&[other]).solves, 0);
        assert_eq!(insight(&[]).solves, 0);
    }
}
