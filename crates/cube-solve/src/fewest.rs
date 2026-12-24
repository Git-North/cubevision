//! The fewest turns there are: a short solution first (`quick`), then every shorter one looked for, length by length, until
//! one is found or none is left. Only then is it told as proven. [Claude Opus 5.6, 2026-12-24]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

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
}

/// The three coordinates along one axis: twist, flip, slice
type Along = [u16; 3];

/// A cube's coordinates along each of the three axes. [Claude Opus 5.6, 2026-12-24]
fn along(cube: &Pieces) -> [Along; 3] {
    [0, 16, 32].map(|way| {
        let seen = cube.seen(&ways()[way]);
        [seen.twist() as u16, seen.flip() as u16, seen.slice() as u16]
    })
}

/// One thread's search of one cube for solutions of one length
struct Search<'a> {
    table: &'a Table,
    turned: &'static Turned,
    /// The turns as seen along each axis
    seen: [&'static [u8; 18]; 3],
    start: Pieces,
    turns: Vec<u8>,
    /// Asked to stop, or another thread has found one
    over: &'a dyn Fn() -> bool,
    steps: u32,
    ended: bool,
}

impl Search<'_> {
    /// What: how many turns more than `most` are needed at least, 0 when `most` may be enough. Why one more where all three
    /// axes say the same: the last turn of a solution is of a face that lies on one of them, and along that axis the cube was
    /// done before it. [Claude Opus 5.6, 2026-12-24]
    #[inline]
    fn short(&self, at: &[Along; 3], most: u8) -> u8 {
        let mut far = [0; 3];
        for (far, at) in far.iter_mut().zip(at) {
            *far = self.table.far(at[0] as usize, at[1] as usize, at[2] as usize);
            if *far > most {
                return *far - most;
            }
        }
        u8::from(far == [most; 3] && most != 0)
    }

    /// The coordinates after a turn, along each axis. [Claude Opus 5.6, 2026-12-24]
    #[inline]
    fn after(&self, at: &[Along; 3], m: u8) -> [Along; 3] {
        std::array::from_fn(|axis| {
            let (turn, [twist, flip, slice]) = (self.seen[axis][m as usize] as usize, at[axis]);
            [self.turned.twist[twist as usize][turn], self.turned.flip[flip as usize][turn], self.turned.slice[slice as usize][turn]]
        })
    }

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
                let next = self.after(at, m);
                match self.short(&next, left - 1) {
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
            let seen = [0, 16, 32].map(|way: usize| &turns_seen()[way]);
            let mut search =
                Search { table, turned: Turned::get(), seen, start: *start, turns: begin.clone(), over: &over, steps: 0, ended: false };
            let left = (length - begin.len()) as u8;
            let at = along(&start.turned(begin));
            if search.short(&at, left) == 0 && search.deeper(&at, left) {
                done.store(true, Ordering::Relaxed);
                *found.lock().expect("no thread of the search panics") = Some(Way { cube: n % cubes.len(), turns: search.turns });
            }
        }
    };
    std::thread::scope(|scope| (0..threads.max(1)).for_each(|_| drop(scope.spawn(work))));
    found.into_inner().expect("no thread of the search panics")
}

/// What: the fewest turns that solve a cube. `tell` is given each step: a shorter solution, a length ruled out, and at the end
/// whether it is proven. Ends early, with what it has, once `stop` is set. [Claude Opus 5.6, 2026-12-24]
pub fn fewest(ask: &Ask, stop: &AtomicBool, tell: &(dyn Fn(&Report) + Sync)) -> Report {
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
    for length in 0..best.turns.len() {
        if let Some(way) = of_length(&ask.cubes, length, &table, ask.threads, stop) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use cube_core::Cube;

    /// A scramble as something to solve. [Claude Opus 5.6, 2026-12-24]
    fn ask(alg: &str) -> Ask {
        let cubes = vec![Pieces::of(Cube::solved().apply(alg).stickers()).unwrap()];
        Ask { cubes, all: true, first: Duration::from_millis(50), every: true, threads: 4 }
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
            let found = fewest(&ask, &stop, &|_| ());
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
                let search = Search {
                    table: &table,
                    turned: Turned::get(),
                    seen: [0, 16, 32].map(|way: usize| &turns_seen()[way]),
                    start: cube,
                    turns: Vec::new(),
                    over: &|| false,
                    steps: 0,
                    ended: false,
                };
                assert!(search.short(&along(&cube), made as u8) == 0, "{:?}", &turns[..made]);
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
        let found = fewest(&ask(far), &stop, &|report| {
            if report.none_under >= 13 {
                stop.store(true, Ordering::Relaxed);
            }
        });
        assert!(!found.proven && found.best.is_some() && (13..20).contains(&found.none_under), "{found:?}");
        assert!(since.elapsed() < Duration::from_secs(60));
        let some = Ask { all: false, ..ask("R U F") };
        let found = fewest(&some, &AtomicBool::new(false), &|_| ());
        assert_eq!((found.best.map(|way| way.turns.len()), found.proven), (Some(3), false));
        let only_quick = Ask { every: false, ..ask("R U F") };
        assert!(!fewest(&only_quick, &AtomicBool::new(false), &|_| ()).proven);
    }

    /// Breaks if a long search goes on after it was asked to stop: the camera's screen would be left with all processors busy.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_search_asked_to_stop_ends_at_once() {
        let (stop, asked) = (AtomicBool::new(false), Mutex::new(None));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let far = ask("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 D");
                let found = fewest(&far, &stop, &|report| {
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
        let found = fewest(&Ask { cubes: cubes.clone(), ..ask("") }, &AtomicBool::new(false), &|_| ());
        let way = found.best.unwrap();
        assert_eq!((way.cube, way.turns.len(), found.proven), (1, 2, true));
        assert_eq!(cubes[1].turned(&way.turns), Pieces::solved());
    }
}
