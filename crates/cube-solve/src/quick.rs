//! A short solution at once: the two-phase search. First the cube is brought to where half turns of the four sides and any
//! turns of top and bottom are enough, then solved with those. Done along each of the three axes, for the cube and for the one
//! that undoes it, the best of the six is mostly within a turn or two of the fewest. [Claude Opus 5.6, 2026-12-24]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::pieces::{FLIPS, ORDERS, Pieces, SLICES, TWISTS, follows, rank, turns, turns_seen, unrank, ways};

/// The turns of the second phase: any of top and bottom, half turns of the sides
const SECOND: [u8; 10] = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
/// The most turns looked for in the second phase. Why a limit: past it, another first phase is found sooner
const SECOND_MOST: usize = 10;

/// What a turn makes of each coordinate, 18 turns for each value
pub struct Turned {
    pub twist: Vec<[u16; 18]>,
    pub flip: Vec<[u16; 18]>,
    pub slice: Vec<[u16; 18]>,
}

impl Turned {
    /// The tables, made once, in a few milliseconds. [Claude Opus 5.6, 2026-12-24]
    pub fn get() -> &'static Turned {
        static ALL: OnceLock<Turned> = OnceLock::new();
        ALL.get_or_init(|| {
            let after = |cube: Pieces, number: fn(&Pieces) -> usize| turns().map(|turn| number(&cube.then(&turn)) as u16);
            Turned {
                twist: (0..TWISTS).map(|t| after(Pieces::with_twist(t), Pieces::twist)).collect(),
                flip: (0..FLIPS).map(|f| after(Pieces::with_flip_and_slice(f, 0), Pieces::flip)).collect(),
                slice: (0..SLICES).map(|s| after(Pieces::with_flip_and_slice(0, s), Pieces::slice)).collect(),
            }
        })
    }
}

/// The fewest turns from each pair of coordinates to the solved ones, walked from there ring after ring.
/// [Claude Opus 5.6, 2026-12-24]
fn distances(size: [usize; 2], turns: usize, next: impl Fn(usize, usize, usize) -> (usize, usize)) -> Vec<u8> {
    let mut far = vec![u8::MAX; size[0] * size[1]];
    far[0] = 0;
    let (mut ring, mut steps) = (vec![0u32], 0);
    while !ring.is_empty() {
        steps += 1;
        let mut outer = Vec::new();
        for at in ring {
            for turn in 0..turns {
                let (a, b) = next(at as usize / size[1], at as usize % size[1], turn);
                let to = a * size[1] + b;
                if far[to] == u8::MAX {
                    far[to] = steps;
                    outer.push(to as u32);
                }
            }
        }
        ring = outer;
    }
    far
}

/// How far each part of a phase is from its end
struct Far {
    flip_slice: Vec<u8>,
    twist_slice: Vec<u8>,
    /// The second phase: the corners' order and that of top and bottom edges, each with the order of the middle layer's
    corners: Vec<u8>,
    edges: Vec<u8>,
    corners_turned: Vec<[u16; 10]>,
    edges_turned: Vec<[u16; 10]>,
    middle_turned: Vec<[u8; 10]>,
}

/// The tables of distances, made once. [Claude Opus 5.6, 2026-12-24]
fn far() -> &'static Far {
    static ALL: OnceLock<Far> = OnceLock::new();
    ALL.get_or_init(|| {
        let turned = Turned::get();
        let with = |make: &dyn Fn(&mut Pieces), number: fn(&Pieces) -> usize| {
            let mut cube = Pieces::solved();
            make(&mut cube);
            SECOND.map(|m| number(&cube.then(&turns()[m as usize])) as u16)
        };
        let corners_turned: Vec<[u16; 10]> = (0..ORDERS).map(|n| with(&|cube| cube.corners = unrank(n), corner_order)).collect();
        let outer = |n: usize| move |cube: &mut Pieces| cube.edges[..8].copy_from_slice(&unrank::<8>(n));
        let edges_turned: Vec<[u16; 10]> = (0..ORDERS).map(|n| with(&outer(n), edge_order)).collect();
        let inner = |n: usize| move |cube: &mut Pieces| cube.edges[8..].copy_from_slice(&unrank::<4>(n).map(|e| e + 8));
        let middle_turned: Vec<[u8; 10]> = (0..24).map(|n| with(&inner(n), middle_order).map(|to| to as u8)).collect();
        // The four at the same time: together they are what a first answer waits for
        let flips = || distances([FLIPS, SLICES], 18, |f, s, m| (turned.flip[f][m] as usize, turned.slice[s][m] as usize));
        let twists = || distances([TWISTS, SLICES], 18, |t, s, m| (turned.twist[t][m] as usize, turned.slice[s][m] as usize));
        let second =
            |table: &[[u16; 10]]| distances([ORDERS, 24], 10, |n, middle, m| (table[n][m] as usize, middle_turned[middle][m] as usize));
        let [flip_slice, twist_slice, corners, edges] = std::thread::scope(|scope| {
            let made =
                [scope.spawn(flips), scope.spawn(twists), scope.spawn(|| second(&corners_turned)), scope.spawn(|| second(&edges_turned))];
            made.map(|thread| thread.join().expect("a table is made"))
        });
        Far { flip_slice, twist_slice, corners, edges, corners_turned, edges_turned, middle_turned }
    })
}

/// The number of the corners' order. [Claude Opus 5.6, 2026-12-24]
fn corner_order(cube: &Pieces) -> usize {
    rank(&cube.corners)
}

/// The order of the edges of top and bottom, once they are there. [Claude Opus 5.6, 2026-12-24]
fn edge_order(cube: &Pieces) -> usize {
    rank(&<[u8; 8]>::try_from(&cube.edges[..8]).expect("eight of twelve"))
}

/// The order of the middle layer's edges, once they are there. [Claude Opus 5.6, 2026-12-24]
fn middle_order(cube: &Pieces) -> usize {
    rank(&<[u8; 4]>::try_from(&cube.edges[8..]).expect("four of twelve"))
}

/// A solution: which of the cubes asked about it solves, and its turns (numbers of `cube_teach::map::TURNS`)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Way {
    pub cube: usize,
    pub turns: Vec<u8>,
}

/// What the threads of one search share
struct Shared<'a> {
    /// Turns of the shortest one found
    best: AtomicUsize,
    found: Mutex<Option<Way>>,
    stop: &'a AtomicBool,
    until: Instant,
    tell: &'a (dyn Fn(&Way) + Sync),
}

impl Shared<'_> {
    /// Whether to end: asked to, or out of time with something found. [Claude Opus 5.6, 2026-12-24]
    fn over(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || (self.best.load(Ordering::Relaxed) != usize::MAX && Instant::now() >= self.until)
    }
}

/// One of the ways to look for a solution of one cube
struct Hunt<'a> {
    shared: &'a Shared<'a>,
    cube: usize,
    /// Which of `ways`, and whether the cube that undoes it is solved
    way: usize,
    undone: bool,
    start: Pieces,
    turns: Vec<u8>,
    steps: u32,
    over: bool,
}

impl Hunt<'_> {
    /// One more step made; whether to end. [Claude Opus 5.6, 2026-12-24]
    fn tired(&mut self) -> bool {
        self.steps += 1;
        if self.steps.is_multiple_of(1024) {
            self.over = self.shared.over();
        }
        self.over
    }

    /// The first phase, `left` turns from here. [Claude Opus 5.6, 2026-12-24]
    fn first(&mut self, at: [usize; 3], left: usize) {
        if self.tired() {
            return;
        }
        if left == 0 {
            if at == [0; 3] {
                self.second();
            }
            return;
        }
        let (turned, far, before) = (Turned::get(), far(), self.turns.last().copied());
        for m in (0..18u8).filter(|m| follows(before, *m)) {
            // One that belongs to the second phase ends no first one: that solution was met a turn earlier
            if left == 1 && SECOND.contains(&m) {
                continue;
            }
            let [twist, flip, slice] = at;
            let next = [turned.twist[twist][m as usize], turned.flip[flip][m as usize], turned.slice[slice][m as usize]].map(usize::from);
            let away = far.flip_slice[next[1] * SLICES + next[2]].max(far.twist_slice[next[0] * SLICES + next[2]]);
            if away as usize > left - 1 {
                continue;
            }
            self.turns.push(m);
            self.first(next, left - 1);
            self.turns.pop();
        }
    }

    /// The second phase, as long as it makes a shorter solution than the best one. [Claude Opus 5.6, 2026-12-24]
    fn second(&mut self) {
        let made = self.turns.len();
        let cube = self.start.turned(&self.turns);
        let at = [corner_order(&cube), edge_order(&cube), middle_order(&cube)];
        let room = self.shared.best.load(Ordering::Relaxed).saturating_sub(made + 1).min(SECOND_MOST);
        for left in second_away(at)..=room {
            if self.last(at, left) {
                self.report();
                self.turns.truncate(made);
                return;
            }
        }
    }

    /// The second phase, `left` turns from here: whether they solve it. `turns` then holds them. [Claude Opus 5.6, 2026-12-24]
    fn last(&mut self, at: [usize; 3], left: usize) -> bool {
        if left == 0 {
            return at == [0; 3];
        }
        let (far, before) = (far(), self.turns.last().copied());
        for (i, &m) in SECOND.iter().enumerate().filter(|(_, m)| follows(before, **m)) {
            let next = [far.corners_turned[at[0]][i] as usize, far.edges_turned[at[1]][i] as usize, far.middle_turned[at[2]][i] as usize];
            if second_away(next) > left - 1 {
                continue;
            }
            self.turns.push(m);
            if self.last(next, left - 1) {
                return true;
            }
            self.turns.pop();
        }
        false
    }

    /// The solution found, in the turns of the cube asked about. [Claude Opus 5.6, 2026-12-24]
    fn report(&self) {
        let seen = &turns_seen()[self.way];
        let own = |m: &u8| seen.iter().position(|s| s == m).expect("each turn is one of them") as u8;
        let mut turns: Vec<u8> = self.turns.iter().map(own).collect();
        if self.undone {
            turns = undo(&turns);
        }
        let mut found = self.shared.found.lock().expect("no thread of the search panics");
        if turns.len() < self.shared.best.load(Ordering::Relaxed) {
            self.shared.best.store(turns.len(), Ordering::Relaxed);
            let way = Way { cube: self.cube, turns };
            (self.shared.tell)(&way);
            *found = Some(way);
        }
    }
}

/// The fewest turns the second phase can take from here. [Claude Opus 5.6, 2026-12-24]
fn second_away(at: [usize; 3]) -> usize {
    let far = far();
    far.corners[at[0] * 24 + at[2]].max(far.edges[at[1] * 24 + at[2]]) as usize
}

/// The turns that undo these. [Claude Opus 5.6, 2026-12-24]
pub fn undo(turns: &[u8]) -> Vec<u8> {
    turns.iter().rev().map(|m| m / 3 * 3 + 2 - m % 3).collect()
}

/// What: a short solution of any of these cubes, the best one found by `until` (one is found in any case, unless `stop` is set).
/// `tell`: each one shorter than those before, as it is found. Why the shortest first phases of all cubes and axes first: the
/// next length costs thirteen times as much, whoever it is for. [Claude Opus 5.6, 2026-12-24]
pub fn quick(cubes: &[Pieces], until: Instant, stop: &AtomicBool, tell: &(dyn Fn(&Way) + Sync)) -> Option<Way> {
    let shared = Shared { best: AtomicUsize::new(usize::MAX), found: Mutex::new(None), stop, until, tell };
    let starts: Vec<(usize, usize, bool, Pieces)> = cubes
        .iter()
        .enumerate()
        .flat_map(|(i, cube)| [(i, false, *cube), (i, true, cube.inverse())])
        .flat_map(|(i, undone, cube)| [0, 16, 32].map(|way| (i, way, undone, cube.seen(&ways()[way]))))
        .collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let n = next.fetch_add(1, Ordering::Relaxed);
            let length = n / starts.len();
            if length >= shared.best.load(Ordering::Relaxed) || shared.over() {
                return;
            }
            let (cube, way, undone, start) = starts[n % starts.len()];
            let mut hunt = Hunt { shared: &shared, cube, way, undone, start, turns: Vec::with_capacity(32), steps: 0, over: false };
            hunt.first([start.twist(), start.flip(), start.slice()], length);
        }
    };
    if starts.is_empty() {
        return None;
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(starts.len());
    std::thread::scope(|scope| (0..threads).for_each(|_| drop(scope.spawn(work))));
    shared.found.into_inner().expect("no thread of the search panics")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_core::Cube;
    use std::time::Duration;

    /// Breaks if a solution does not solve, or is much longer than it need be: a random cube takes 17 or 18 turns.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_short_solution_is_found_at_once() {
        let stop = AtomicBool::new(false);
        let mut all = 0;
        let mut seed = 7u64;
        for _ in 0..10 {
            let mix: Vec<u8> = (0..30)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                    (seed >> 40) as u8 % 18
                })
                .collect();
            let cube = Pieces::solved().turned(&mix);
            let found = quick(&[cube], Instant::now() + Duration::from_millis(400), &stop, &|_| ()).unwrap();
            assert_eq!(cube.turned(&found.turns), Pieces::solved());
            all += found.turns.len();
        }
        assert!(all <= 210, "{all} turns for ten cubes");
    }

    /// Breaks if a cube solved already is turned, one a few turns away takes more than those, or a search asked to stop goes
    /// on. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn an_easy_cube_takes_its_few_turns() {
        let stop = AtomicBool::new(false);
        let solve = |alg: &str| {
            let cube = Pieces::of(Cube::solved().apply(alg).stickers()).unwrap();
            quick(&[cube], Instant::now() + Duration::from_secs(5), &stop, &|_| ()).map(|way| way.turns)
        };
        assert_eq!(solve(""), Some(vec![]));
        assert_eq!(solve("R"), Some(vec![5]));
        assert_eq!(solve("R U F2").map(|turns| turns.len()), Some(3));
        assert_eq!(quick(&[], Instant::now(), &stop, &|_| ()), None);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(solve("R U F2 L D B"), None);
    }
}
