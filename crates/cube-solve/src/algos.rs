//! The algorithms of `cube-teach` made ready to solve with: which are switched on, and each as what it does to the pieces, in
//! the four holds that keep the cross at the bottom. Why worked out first: trying one is then a few look-ups, and a plan tries
//! hundreds of thousands. [Claude Opus 5.6, 2026-12-24]

use std::collections::{BTreeSet, HashMap};

use cube_core::Cube;
use cube_teach::map::TURNS;
use cube_teach::{Case, Goal, Set, before, plain, sets};

use crate::pieces::{Pieces, turns};

/// The turns of the whole cube that keep its top on top
pub const SPINS: [&str; 4] = ["", "y", "y2", "y'"];

/// What its cuber lets a solution use
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allowed {
    /// The sets switched on, by their id
    pub sets: BTreeSet<String>,
    /// Cases of those switched off, as "set/case"
    pub without: BTreeSet<String>,
    /// The most turns that belong to no algorithm: the cross, lining up the top, and what no algorithm is there for
    pub free: usize,
    /// The colour of the cross, as the number of its middle's side; None: whichever is shortest
    pub cross: Option<u8>,
}

impl Default for Allowed {
    /// What: what a beginner learns, and the first set after that. Why 12: of 300 mixed cubes none needed more, and with more a
    /// pair is at times put in by hand though algorithms would do. [Claude Opus 5.6, 2026-12-24]
    fn default() -> Self {
        let sets = ["eoll", "ocll", "pll-corners", "epll", "f2l"].map(str::to_owned).into();
        Allowed { sets, without: BTreeSet::new(), free: 12, cross: Some(0) }
    }
}

impl Allowed {
    /// A case's name in `without`. [Claude Opus 5.6, 2026-12-24]
    pub fn key(set: &Set, case: &Case) -> String {
        format!("{}/{}", set.id, case.id)
    }

    /// Whether a case may be used. [Claude Opus 5.6, 2026-12-24]
    pub fn uses(&self, set: &Set, case: &Case) -> bool {
        self.sets.contains(&set.id) && !self.without.contains(&Allowed::key(set, case))
    }

    /// What: the sets that can be switched on. Why not all: CMLL is for a solve by blocks, which this is not, and leaves the
    /// two layers undone. [Claude Opus 5.6, 2026-12-24]
    pub fn known() -> impl Iterator<Item = &'static Set> {
        sets().iter().filter(|set| set.goal != Goal::BlockCorners)
    }
}

/// How far the last layer is: 0 nothing, 1 its edges up, 2 its top of one colour, 3 its corners placed too, 4 solved, a last
/// turn of the top left out. Each holds all before it. [Claude Opus 5.6, 2026-12-24]
pub fn stage(cube: &Pieces) -> u8 {
    if cube.flips[..4] != [0; 4] {
        return 0;
    }
    if cube.twists[..4] != [0; 4] {
        return 1;
    }
    let shift = (0..4).find(|&shift| (0..4).all(|i| usize::from(cube.corners[i]) == (i + shift) % 4));
    let Some(shift) = shift else { return 2 };
    if (0..4).all(|i| usize::from(cube.edges[i]) == (i + shift) % 4) { 4 } else { 3 }
}

/// The stage a set's algorithms lead to; 0 for the first two layers alone. [Claude Opus 5.6, 2026-12-24]
fn stage_of(goal: Goal) -> u8 {
    match goal {
        Goal::TwoLayers | Goal::BlockCorners => 0,
        Goal::EdgesUp => 1,
        Goal::TopUp => 2,
        Goal::Corners => 3,
        Goal::Solved => 4,
    }
}

/// The slots of the first two layers whose corner and edge are both home, a bit each (front right, front left, back left, back
/// right), and whether the cross is there. [Claude Opus 5.6, 2026-12-24]
pub fn two_layers(cube: &Pieces) -> (u8, bool) {
    let corner = |i: usize| usize::from(cube.corners[i]) == i && cube.twists[i] == 0;
    let edge = |i: usize| usize::from(cube.edges[i]) == i && cube.flips[i] == 0;
    ((0..4).filter(|slot| corner(4 + slot) && edge(8 + slot)).fold(0, |all, slot| all | 1 << slot), (4..8).all(edge))
}

/// Where a slot's corner and edge are and how they lie: a number of 0 to 575. [Claude Opus 5.6, 2026-12-24]
pub fn pair(cube: &Pieces, slot: usize) -> usize {
    let corner = cube.corners.iter().position(|&c| usize::from(c) == 4 + slot).unwrap_or(0);
    let edge = cube.edges.iter().position(|&e| usize::from(e) == 8 + slot).unwrap_or(0);
    (corner * 3 + usize::from(cube.twists[corner])) * 24 + edge * 2 + usize::from(cube.flips[edge])
}

/// One algorithm in one hold
#[derive(Clone, Debug)]
pub struct Algo {
    /// Its set and case (numbers in `cube_teach::sets`), and which of the case's ways it is
    pub set: usize,
    pub case: usize,
    pub way: usize,
    /// The turn of the whole cube before it, one of `SPINS`
    pub spin: u8,
    /// Its turns, of the faces only, and what they do
    pub turns: Vec<u8>,
    pub does: Pieces,
    /// The slot it fills, if it is for one
    pub slot: Option<usize>,
    /// The stage it leads to
    pub leads: u8,
}

/// The number of a turn written in letters. [Claude Opus 5.6, 2026-12-24]
pub fn number(turn: &str) -> Option<u8> {
    TURNS.iter().position(|t| *t == turn).map(|i| i as u8)
}

/// Turns of the faces, written, as their numbers. [Claude Opus 5.6, 2026-12-24]
pub fn numbers(turns: &str) -> Vec<u8> {
    turns.split(' ').filter_map(number).collect()
}

impl Algo {
    /// A case's way in a hold; None for what does not keep the two layers but for one slot. [Claude Opus 5.6, 2026-12-24]
    fn of(set: usize, case: usize, way: usize, spin: u8) -> Option<Algo> {
        let there = &sets()[set];
        let alg = &there.cases[case].algs[way];
        let turned = numbers(&plain(&format!("{} {alg}", SPINS[spin as usize])));
        let does = Pieces::solved().turned(&turned);
        let slot = if there.open.is_some() {
            // The slot is the one its case has open, turned with the cube
            let open = Pieces::solved().turned(&numbers(&plain(&format!("{} {}", SPINS[spin as usize], cube_teach::set_up(alg)))));
            (0..4).find(|slot| two_layers(&open).0 >> slot & 1 == 0)
        } else {
            None
        };
        let (kept, cross) = two_layers(&does);
        let all = slot.map_or(15, |slot| 15 & !(1 << slot));
        (cross && kept & all == all).then(|| Algo { set, case, way, spin, turns: turned, does, slot, leads: stage_of(there.goal) })
    }
}

/// An algorithm (its number in `Algos::all`) and the turn of the top before it (0 none, else its number and one)
pub type Use = (u32, u8);

/// The algorithms switched on
pub struct Algos {
    pub all: Vec<Algo>,
    /// By slot and `pair`: what fills the slot
    fills: Vec<Vec<Use>>,
    /// Those for the last layer
    pub last: Vec<u32>,
    /// Short ones that open a slot, by slot: they bring out a piece that is in the way
    pub opens: [Vec<Use>; 4],
}

/// The turns of an algorithm that is short enough to bring a piece out with
const SHORT: usize = 4;

/// The top turned `turn` times a quarter. [Claude Opus 5.6, 2026-12-24]
pub fn top(turn: u8) -> Pieces {
    if turn == 0 { Pieces::solved() } else { turns()[turn as usize - 1] }
}

impl Algos {
    /// Those that may be used, made ready. [Claude Opus 5.6, 2026-12-24]
    pub fn of(allowed: &Allowed) -> Algos {
        let mut out = Algos { all: Vec::new(), fills: vec![Vec::new(); 4 * 576], last: Vec::new(), opens: Default::default() };
        // Written otherwise, the same turns come up in several holds and sets: each is tried once
        let mut known: HashMap<(Vec<u8>, u8), ()> = HashMap::new();
        for (s, set) in sets().iter().enumerate().filter(|(_, set)| set.goal != Goal::BlockCorners) {
            for (c, case) in set.cases.iter().enumerate().filter(|(_, case)| allowed.uses(set, case)) {
                for (way, spin) in (0..case.algs.len()).flat_map(|way| (0..4u8).map(move |spin| (way, spin))) {
                    let Some(algo) = Algo::of(s, c, way, spin) else { continue };
                    if known.insert((algo.turns.clone(), algo.leads), ()).is_none() {
                        out.add(algo);
                    }
                }
            }
        }
        out
    }

    /// One more, listed under all it is good for. [Claude Opus 5.6, 2026-12-24]
    fn add(&mut self, algo: Algo) {
        let number = self.all.len() as u32;
        match algo.slot {
            None => self.last.push(number),
            Some(slot) => {
                let solves = algo.does.inverse();
                for turn in 0..4u8 {
                    let place = pair(&solves.then(&top(turn).inverse()), slot);
                    self.fills[slot * 576 + place].push((number, turn));
                }
                if algo.turns.len() <= SHORT && algo.leads == 0 {
                    self.opens[slot].extend((0..4).map(|turn| (number, turn)));
                }
            }
        }
        self.all.push(algo);
    }

    /// Those that fill a slot of this cube. [Claude Opus 5.6, 2026-12-24]
    pub fn fill(&self, cube: &Pieces, slot: usize) -> &[Use] {
        &self.fills[slot * 576 + pair(cube, slot)]
    }
}

/// The cube a case is met on, its first way solving it. [Claude Opus 5.6, 2026-12-24]
pub fn met(case: &Case) -> Option<Pieces> {
    Pieces::of(before(&case.algs[0]).stickers())
}

/// What: turns of the faces as someone who holds the cube otherwise writes them. `hold`: the turn of the whole cube that
/// brought it there from white on top and green in front. [Claude Opus 5.6, 2026-12-24]
pub fn written(turns: &[u8], hold: &str) -> Vec<String> {
    let held = Cube::solved().apply(hold);
    let place = |face: u8| (0..6).find(|&side| held.color(side, 1, 1) == face).unwrap_or(face as usize);
    turns.iter().map(|&m| TURNS[place(m / 3) * 3 + m as usize % 3].to_owned()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every set switched on. [Claude Opus 5.6, 2026-12-24]
    fn all() -> Allowed {
        Allowed { sets: Allowed::known().map(|set| set.id.clone()).collect(), ..Allowed::default() }
    }

    /// Breaks if a way of a case is left out, or does not do what its set says in some hold: a plan would lead somewhere else
    /// than it tells. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn every_algorithm_does_what_its_set_says_in_every_hold() {
        for (s, set) in sets().iter().enumerate().filter(|(_, set)| set.goal != Goal::BlockCorners) {
            for (c, case) in set.cases.iter().enumerate() {
                for (way, spin) in (0..case.algs.len()).flat_map(|way| (0..4).map(move |spin| (way, spin))) {
                    let algo = Algo::of(s, c, way, spin).unwrap_or_else(|| panic!("{}/{} way {way}, spin {spin}", set.id, case.id));
                    assert_eq!(algo.slot.is_some(), set.open.is_some());
                    // The case as the first way has it, held so, after some turn of the top
                    let met = Pieces::solved().turned(&numbers(&plain(&format!(
                        "{} {}",
                        SPINS[spin as usize],
                        cube_teach::set_up(&case.algs[0])
                    ))));
                    let there = (0..4).any(|turn| {
                        let end = met.then(&top(turn)).then(&algo.does);
                        two_layers(&end) == (15, true) && stage(&end) >= algo.leads
                    });
                    assert!(there, "{}/{} way {way}, spin {spin}", set.id, case.id);
                }
            }
        }
    }

    /// Breaks if a pair in reach has no algorithm though F2L is on, or one told for it does not fill the slot.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn f2l_fills_every_slot_from_every_place_in_reach() {
        let algos = Algos::of(&Allowed::default());
        for slot in 0..4 {
            let mut places = 0;
            for case in &sets().iter().find(|set| set.id == "f2l").unwrap().cases {
                for (spin, turn) in (0..4).flat_map(|spin| (0..4).map(move |turn| (spin, turn))) {
                    let set_up = format!("{} {}", SPINS[spin], cube_teach::set_up(&case.algs[0]));
                    let cube = Pieces::solved().turned(&numbers(&plain(&set_up))).then(&top(turn));
                    if two_layers(&cube).0 >> slot & 1 == 1 {
                        continue;
                    }
                    places += 1;
                    let fill = algos.fill(&cube, slot);
                    assert!(!fill.is_empty(), "{}", case.id);
                    for &(number, turn) in fill {
                        let end = cube.then(&top(turn)).then(&algos.all[number as usize].does);
                        assert_eq!(two_layers(&end), (15, true), "{}", case.id);
                    }
                }
            }
            assert_eq!(places, 41 * 4, "slot {slot}");
        }
    }

    /// Breaks if a set or a case switched off is used all the same. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn what_is_switched_off_is_not_there() {
        let name = |algo: &Algo| (sets()[algo.set].id.as_str(), sets()[algo.set].cases[algo.case].id.as_str());
        let mut allowed = Allowed::default();
        allowed.sets.remove("f2l");
        allowed.without.insert("pll-corners/t".into());
        let algos = Algos::of(&allowed);
        assert!(algos.all.iter().all(|algo| name(algo).0 != "f2l" && name(algo) != ("pll-corners", "t")));
        assert!(algos.all.iter().any(|algo| name(algo) == ("pll-corners", "y")));
        assert!(Algos::of(&all()).all.len() > 5000);
    }

    /// Breaks if a turn is written with the letter of another side than the one that turns in the hand.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn turns_are_written_as_the_cube_is_held() {
        // Yellow on top, green in front: red is on the left
        assert_eq!(written(&numbers("R U2 F' D"), "z2"), ["L", "D2", "F'", "U"]);
        assert_eq!(written(&numbers("F R"), "y"), ["L", "F"]);
    }
}
