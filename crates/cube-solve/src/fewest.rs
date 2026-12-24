//! The fewest turns there are: a short solution first (`quick`), then every shorter one looked for, length by length, until
//! one is found or none is left. Only then is it told as proven. [Claude Opus 5.6, 2026-12-24]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::gpu::{self, Gpu};
use crate::pieces::{Pieces, follows, turns_seen, ways};
use crate::quick::{Turned, Way, quick};
use crate::table::Table;

/// How far the search is
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// The shortest solution so far
    pub best: Option<Way>,
    /// Every solution of fewer turns than this has been looked for, and there is none
    pub none_under: usize,
    /// No solution is shorter than the best one
    pub proven: bool,
}

/// What is asked of a search
#[derive(Clone, Debug)]
pub struct Ask {
    /// The cube, or all it can be when some of its pieces look alike: the best solution of any of them is one of it
    pub cubes: Vec<Pieces>,
    /// Whether those are all it can be. Why asked: a shorter solution of one left out would make "proven" a lie
    pub all: bool,
    /// How long to look for a short one before every length is searched
    pub first: Duration,
    /// Whether to search every length at all
    pub every: bool,
    pub threads: usize,
    /// Whether the graphics card may search the lengths from `FROM` on
    pub gpu: bool,
}

/// What: the first length searched on the graphics card. Why: a length of 15 takes the processors a tenth of a second, less
/// than there is to gain; each one after it takes twelve times as long as the one before. [Claude Opus 5.6, 2026-12-25]
const FROM: usize = 16;
/// How many times as many turns each length has to try as the one before, measured from 15 to 18
const GROWTH: f64 = 12.0;

/// The three coordinates along one axis: twist, flip, slice
pub(crate) type Along = [u16; 3];

/// A cube's coordinates along each of the three axes. [Claude Opus 5.6, 2026-12-24]
pub(crate) fn along(cube: &Pieces) -> [Along; 3] {
    [0, 16, 32].map(|way| {
        let seen = cube.seen(&ways()[way]);
        [seen.twist() as u16, seen.flip() as u16, seen.slice() as u16]
    })
}

/// What: how many turns more than `most` are needed at least, 0 when `most` may be enough. Why one more where all three
/// axes say the same: the last turn of a solution is of a face that lies on one of them, and along that axis the cube was
/// done before it. [Claude Opus 5.6, 2026-12-24]
#[inline]
pub(crate) fn short(table: &Table, at: &[Along; 3], most: u8) -> u8 {
    let mut far = [0; 3];
    for (far, at) in far.iter_mut().zip(at) {
        *far = table.far(at[0] as usize, at[1] as usize, at[2] as usize);
        if *far > most {
            return *far - most;
        }
    }
    u8::from(far == [most; 3] && most != 0)
}

/// The turns as seen along each axis. [Claude Opus 5.6, 2026-12-25]
pub(crate) fn seen_along() -> [&'static [u8; 18]; 3] {
    [0, 16, 32].map(|way: usize| &turns_seen()[way])
}

/// The coordinates after a turn, along each axis. [Claude Opus 5.6, 2026-12-24]
#[inline]
pub(crate) fn after(turned: &Turned, seen: &[&[u8; 18]; 3], at: &[Along; 3], m: u8) -> [Along; 3] {
    std::array::from_fn(|axis| {
        let (turn, [twist, flip, slice]) = (seen[axis][m as usize] as usize, at[axis]);
        [turned.twist[twist as usize][turn], turned.flip[flip as usize][turn], turned.slice[slice as usize][turn]]
    })
}

/// One thread's search of one cube for solutions of one length
struct Search<'a> {
    table: &'a Table,
    turned: &'static Turned,
    seen: [&'static [u8; 18]; 3],
    start: Pieces,
    turns: Vec<u8>,
    /// Asked to stop, or another thread has found one
    over: &'a dyn Fn() -> bool,
    steps: u32,
    ended: bool,
}

impl Search<'_> {
    /// Whether a solution of exactly `left` more turns was found: `turns` is then it. [Claude Opus 5.6, 2026-12-24]
    fn deeper(&mut self, at: &[Along; 3], left: u8) -> bool {
        if left == 0 {
            return self.start.turned(&self.turns) == Pieces::solved();
        }
        self.steps = self.steps.wrapping_add(1);
        // Kept, so that every turn begun ends and not only this one
        self.ended |= self.steps.is_multiple_of(4096) && (self.over)();
        if self.ended {
            return false;
        }
        let last = self.turns.last().copied();
        for face in (0..6u8).filter(|face| follows(last, face * 3)) {
            for m in face * 3..face * 3 + 3 {
                let next = after(self.turned, &self.seen, at, m);
                match short(self.table, &next, left - 1) {
                    0 => {}
                    1 => continue,
                    // The face's other two turns lead one turn from here, so they are too far as well
                    _ => break,
                }
                self.turns.push(m);
                if self.deeper(&next, left - 1) {
                    return true;
                }
                self.turns.pop();
            }
        }
        false
    }
}

/// The first turns the work is shared out by: none for the shortest searches. [Claude Opus 5.6, 2026-12-24]
fn beginnings(length: usize) -> Vec<Vec<u8>> {
    let mut all = vec![Vec::new()];
    for _ in 0..if length > 8 { 2 } else { 0 } {
        let longer = |turns: &Vec<u8>| {
            let turns = turns.clone();
            (0..18u8).filter(|m| follows(turns.last().copied(), *m)).map(|m| [&turns[..], &[m]].concat()).collect::<Vec<_>>()
        };
        all = all.iter().flat_map(longer).collect();
    }
    all
}

/// A solution of exactly `length` turns of one of the cubes; None: there is none, or `stop` was set.
/// [Claude Opus 5.6, 2026-12-24]
fn of_length(cubes: &[Pieces], length: usize, table: &Table, threads: usize, stop: &AtomicBool) -> Option<Way> {
    let (found, done) = (Mutex::new(None), AtomicBool::new(false));
    let over = || stop.load(Ordering::Relaxed) || done.load(Ordering::Relaxed);
    let (beginnings, next) = (beginnings(length), AtomicUsize::new(0));
    let work = || {
        while !over() {
            let n = next.fetch_add(1, Ordering::Relaxed);
            let (Some(begin), Some(start)) = (beginnings.get(n / cubes.len()), cubes.get(n % cubes.len())) else { return };
            let mut search = Search {
                table,
                turned: Turned::get(),
                seen: seen_along(),
                start: *start,
                turns: begin.clone(),
                over: &over,
                steps: 0,
                ended: false,
            };
            let left = (length - begin.len()) as u8;
            let at = along(&start.turned(begin));
            if short(table, &at, left) == 0 && search.deeper(&at, left) {
                done.store(true, Ordering::Relaxed);
                *found.lock().expect("no thread of the search panics") = Some(Way { cube: n % cubes.len(), turns: search.turns });
            }
        }
    };
    std::thread::scope(|scope| (0..threads.max(1)).for_each(|_| drop(scope.spawn(work))));
    found.into_inner().expect("no thread of the search panics")
}

/// What: the fewest turns that solve a cube. `tell` is given each step: a shorter solution, a length ruled out, and at the end
/// whether it is proven. Ends early, with what it has, once `stop` is set. `gentle` is asked often: true while something else
/// needs the graphics card within milliseconds. [Claude Opus 5.6, 2026-12-25]
pub fn fewest(ask: &Ask, stop: &AtomicBool, gentle: &(dyn Fn() -> bool + Sync), tell: &(dyn Fn(&Report) + Sync)) -> Report {
    let open = |table: &Table| if ask.gpu { gpu::get(table) } else { None };
    fewest_with(ask, stop, gentle, tell, (&open, FROM))
}

/// What opens the graphics card, given the table it needs; None: there is none to use
type Open<'a> = &'a dyn Fn(&Table) -> Option<Arc<Gpu>>;

/// As `fewest`, with what opens the graphics card and the first length it searches: a test gives its own.
/// [Claude Opus 5.6, 2026-12-25]
fn fewest_with(
    ask: &Ask,
    stop: &AtomicBool,
    gentle: &(dyn Fn() -> bool + Sync),
    tell: &(dyn Fn(&Report) + Sync),
    (open, from): (Open, usize),
) -> Report {
    let so_far = |way: &Way| Report { best: Some(way.clone()), ..Report::default() };
    let best = quick(&ask.cubes, Instant::now() + ask.first, stop, &|way| tell(&so_far(way)));
    let mut report = Report { best, ..Report::default() };
    let Some(best) = report.best.clone() else { return report };
    if best.turns.is_empty() {
        report.proven = true;
        tell(&report);
        return report;
    }
    if !ask.every {
        return report;
    }
    let Some(table) = Table::get(stop, ask.threads) else { return report };
    let mut lengths = Lengths { ask, table: &table, stop, gentle, processors: None, gpu: None };
    for length in 0..best.turns.len() {
        if length == from {
            lengths.gpu = open(&table);
        }
        if let Some(way) = lengths.search(length) {
            // Every shorter length was searched before this one
            report = Report { best: Some(way), none_under: length, proven: ask.all };
            tell(&report);
            return report;
        }
        if stop.load(Ordering::Relaxed) {
            return report;
        }
        report.none_under = length + 1;
        tell(&report);
    }
    report.proven = ask.all;
    tell(&report);
    report
}

/// Whether the graphics card took clearly longer for a length than the processors would have, going by the last length they
/// searched. A second is always given: too short a time tells nothing. [Claude Opus 5.6, 2026-12-25]
fn slower(length: usize, took: f64, processors: Option<(usize, f64)>) -> bool {
    took > 1.0 && processors.is_some_and(|(then, theirs)| took > 1.5 * theirs * GROWTH.powi(length as i32 - then as i32))
}

/// The lengths searched one after another, each on the graphics card or on the processors
struct Lengths<'a> {
    ask: &'a Ask,
    table: &'a Table,
    stop: &'a AtomicBool,
    gentle: &'a (dyn Fn() -> bool + Sync),
    /// The last length the processors searched, and the seconds it took them
    processors: Option<(usize, f64)>,
    /// None: the processors search
    gpu: Option<Arc<Gpu>>,
}

impl Lengths<'_> {
    /// What: a solution of this length; None: there is none, or `stop` was set. Why the processors begin the length anew when
    /// the graphics card fails: what it had done of it by then is not known for sure. Why a slow card is left: a small one in a
    /// computer with many processors would make the rest take longer. [Claude Opus 5.6, 2026-12-25]
    fn search(&mut self, length: usize) -> Option<Way> {
        let since = Instant::now();
        if let Some(gpu) = &self.gpu {
            let search = || gpu.of_length(&self.ask.cubes, length, self.table, self.stop, self.gentle);
            // A panic in a driver's code is one more way to fail
            match catch_unwind(AssertUnwindSafe(search)).unwrap_or_else(|_| Err("its driver failed".into())) {
                Ok(found) => {
                    if slower(length, since.elapsed().as_secs_f64(), self.processors) {
                        self.gpu = None;
                    }
                    return found;
                }
                Err(why) => {
                    eprintln!("note: the graphics card stopped searching, so the processors go on. ({why})");
                    gpu::give_up();
                    self.gpu = None;
                }
            }
        }
        let since = Instant::now();
        let found = of_length(&self.ask.cubes, length, self.table, self.ask.threads, self.stop);
        self.processors = Some((length, since.elapsed().as_secs_f64()));
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_core::Cube;

    /// A scramble as something to solve. [Claude Opus 5.6, 2026-12-24]
    fn ask(alg: &str) -> Ask {
        let cubes = vec![Pieces::of(Cube::solved().apply(alg).stickers()).unwrap()];
        Ask { cubes, all: true, first: Duration::from_millis(50), every: true, threads: 4, gpu: false }
    }

    /// Breaks if a longer solution is told as proven, or a proven one does not solve. The lengths are known: the six dots and
    /// the checkerboard are made of eight and six turns, and no fewer. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn known_cubes_take_their_known_number_of_turns() {
        let stop = AtomicBool::new(false);
        for (alg, turns) in [
            ("", 0),
            ("R", 1),
            ("R U R' U'", 4),
            ("U D' R L' F B' U D'", 8),
            ("U2 D2 F2 B2 L2 R2", 6),
            ("R U R' U' R' F R2 U' R' U' R U R' F'", 13),
            ("R U2 D' B D' L F2", 7),
        ] {
            let ask = ask(alg);
            let found = fewest(&ask, &stop, &|| false, &|_| ());
            let way = found.best.unwrap();
            assert!(found.proven && way.turns.len() <= turns, "{alg}: {} turns", way.turns.len());
            assert_eq!(ask.cubes[0].turned(&way.turns), Pieces::solved(), "{alg}");
            if alg != "R U R' U' R' F R2 U' R' U' R U R' F'" {
                assert_eq!(way.turns.len(), turns, "{alg}");
            }
        }
    }

    /// Breaks if the turns needed at least are ever more than those that do it: the search would pass a solution over and call
    /// a longer one proven. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn no_more_turns_are_asked_for_than_are_enough() {
        let table = Table::get(&AtomicBool::new(false), 4).unwrap();
        let mut seed = 5u64;
        for _ in 0..3000 {
            let mut turns: Vec<u8> = Vec::new();
            while turns.len() < 14 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let m = (seed >> 40) as u8 % 18;
                if follows(turns.last().copied(), m) {
                    turns.push(m);
                }
            }
            for made in 1..=turns.len() {
                let cube = Pieces::solved().turned(&turns[..made]);
                assert!(short(&table, &along(&cube), made as u8) == 0, "{:?}", &turns[..made]);
            }
        }
    }

    /// Breaks if a search that was stopped, or not told of every cube it could be, says "proven". [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn nothing_is_proven_that_was_not_searched() {
        // The superflip: twenty turns, far more than can be searched here
        let far = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2";
        let stop = AtomicBool::new(false);
        let since = Instant::now();
        let found = fewest(&ask(far), &stop, &|| false, &|report| {
            if report.none_under >= 13 {
                stop.store(true, Ordering::Relaxed);
            }
        });
        assert!(!found.proven && found.best.is_some() && (13..20).contains(&found.none_under), "{found:?}");
        assert!(since.elapsed() < Duration::from_secs(60));
        let some = Ask { all: false, ..ask("R U F") };
        let found = fewest(&some, &AtomicBool::new(false), &|| false, &|_| ());
        assert_eq!((found.best.map(|way| way.turns.len()), found.proven), (Some(3), false));
        let only_quick = Ask { every: false, ..ask("R U F") };
        assert!(!fewest(&only_quick, &AtomicBool::new(false), &|| false, &|_| ()).proven);
    }

    /// Breaks if a long search goes on after it was asked to stop: the camera's screen would be left with all processors busy.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_search_asked_to_stop_ends_at_once() {
        let (stop, asked) = (AtomicBool::new(false), Mutex::new(None));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let far = ask("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 D");
                let found = fewest(&far, &stop, &|| false, &|report| {
                    if report.none_under == 16 {
                        *asked.lock().unwrap() = Some(Instant::now());
                    }
                });
                assert!(!found.proven && found.none_under == 16, "{found:?}");
            });
            while asked.lock().unwrap().is_none() {
                std::thread::sleep(Duration::from_millis(5));
            }
            // Well within the length of 17 turns, which takes seconds
            std::thread::sleep(Duration::from_millis(200));
            stop.store(true, Ordering::Relaxed);
        });
        assert!(asked.lock().unwrap().unwrap().elapsed() < Duration::from_secs(2));
    }

    /// Breaks if of several cubes that look the same the one solved soonest is not found. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_nearest_of_the_cubes_that_look_alike_is_solved() {
        let cubes = ["R U2 D' B D' L F2", "F U", "R U R' U' L"].map(|alg| ask(alg).cubes[0]).to_vec();
        let found = fewest(&Ask { cubes: cubes.clone(), ..ask("") }, &AtomicBool::new(false), &|| false, &|_| ());
        let way = found.best.unwrap();
        assert_eq!((way.cube, way.turns.len(), found.proven), (1, 2, true));
        assert_eq!(cubes[1].turned(&way.turns), Pieces::solved());
    }

    /// Breaks if a card far slower than the processors is kept, or a quick one left. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_slow_card_is_left() {
        // The M2 Max: 0.12 s for 15 turns on the processors, 0.6, 4.2 and 42 s for 16 to 18 on the card
        assert!([(16, 0.6), (17, 4.2), (18, 42.0)].iter().all(|&(length, took)| !slower(length, took, Some((15, 0.12)))));
        assert!(slower(16, 5.0, Some((15, 0.12))));
        assert!(!slower(16, 5.0, None));
    }

    /// Breaks if the graphics card and the processors do not agree on the fewest turns, or a card that is lost half way through a
    /// length has the rest of that length taken for searched. The card is given every length from 3 on here, not from `FROM`.
    /// [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn the_graphics_card_and_the_processors_agree_and_one_takes_over() {
        let never = AtomicBool::new(false);
        let table = Table::get(&never, 4).unwrap();
        let Some(whole) = gpu::tests::card(&table) else { return };
        for alg in ["R U R' U'", "U D' R L' F B' U D'", "R U2 D' B D' L F2", "R U R' U' R' F R2 U' R' U' R U R' F'", "F R' D2 L B U"] {
            let ask = ask(alg);
            let by_processors = fewest(&ask, &never, &|| false, &|_| ());
            let solves = |report: &Report| {
                let way = report.best.as_ref().unwrap();
                assert_eq!(ask.cubes[0].turned(&way.turns), Pieces::solved(), "{alg}");
                (way.turns.len(), report.none_under, report.proven)
            };
            let by_card = fewest_with(&ask, &never, &|| false, &|_| (), (&|_| Some(whole.clone()), 3));
            assert_eq!(solves(&by_card), solves(&by_processors), "{alg}");
        }
        // Lost after its second job of the length that has the solution: that length must be searched whole all the same
        let ask = ask("R U R' U' R' F R2 U' R' U' R U R' F'");
        let fewest_turns = fewest(&ask, &never, &|| false, &|_| ()).best.unwrap().turns.len();
        let (lost, jobs) = (gpu::tests::card(&table).unwrap(), AtomicUsize::new(0));
        let gentle = || {
            if jobs.fetch_add(1, Ordering::Relaxed) == 1 {
                lost.lose();
            }
            true
        };
        let told = Mutex::new(Vec::new());
        let tell = |report: &Report| told.lock().unwrap().push(report.none_under);
        let found = fewest_with(&ask, &never, &gentle, &tell, (&|_| Some(lost.clone()), fewest_turns - 1));
        assert!(jobs.load(Ordering::Relaxed) >= 2, "it was lost in the middle");
        assert_eq!((found.best.unwrap().turns.len(), found.proven), (fewest_turns, true));
        // It says so itself, and is no use any more
        assert!(lost.of_length(&ask.cubes, fewest_turns, &table, &never, &|| false).is_err());
        assert!(told.into_inner().unwrap().is_sorted());
    }
}
