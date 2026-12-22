//! That the sets are right and whole: every algorithm solves its case, no two cases are the same, and every cube a set is
//! for shows one of its cases. The cubes are made here by turning, not taken from the sets' file. [Claude Opus 5.6, 2026-12-23]

use std::collections::{HashMap, HashSet};

use cube_core::{Cube, parse_alg};
use cube_teach::{Goal, Set, Slot, TOP_TURNS, set, sets, two_layers_but, upright};

/// Every cube reached from the solved one by these algorithms, one for each different `mark`
fn all(algs: &[&str], mark: impl Fn(&Cube) -> Vec<u8>) -> Vec<Cube> {
    let mut seen = HashSet::from([mark(&Cube::solved())]);
    let mut cubes = vec![Cube::solved()];
    let mut next = 0;
    while next < cubes.len() {
        for alg in algs {
            let cube = upright(&cubes[next].apply(alg)).unwrap();
            if seen.insert(mark(&cube)) {
                cubes.push(cube);
            }
        }
        next += 1;
    }
    cubes
}

/// How many of these cubes show each case; a cube that shows none, and is not done, is a gap in the set
fn counted(set: &Set, cubes: &[Cube]) -> HashMap<String, usize> {
    let mut shown = HashMap::new();
    for cube in cubes {
        let case = set.recognise(cube).map(|(case, _)| case.id.clone());
        // With the corners up already it is a PLL, not a COLL
        let elsewhere = set.id == "coll" && [0, 2, 6, 8].iter().all(|&i| cube.stickers()[i] < 9);
        assert!(case.is_some() || set.goal.reached(cube) || elsewhere, "{}: a cube shows no case: {:?}", set.id, cube.colors());
        *shown.entry(case.unwrap_or_else(|| "done".into())).or_insert(0) += 1;
    }
    shown
}

fn set_of(id: &str) -> &'static Set {
    set(id).unwrap_or_else(|| panic!("no set {id}"))
}

const SUNE: &str = "R U R' U R U2 R'";
const T: &str = "R U R' U' R' F R2 U' R' U' R U R' F'";
const FRUR: &str = "F R U R' U' F'";
const UA: &str = "R U' R U R U R U' R' U' R2";

/// Breaks if any algorithm, first or not, does not do what its set says, or is written with what is no move.
#[test]
fn every_algorithm_solves_its_case() {
    let mut algorithms = 0;
    for set in sets() {
        let mut ids = HashSet::new();
        for case in &set.cases {
            assert!(ids.insert(&case.id), "{}: two cases {}", set.id, case.id);
            let cube = case.cube();
            assert!(set.goal == Goal::BlockCorners || two_layers_but(&cube, set.open), "{} {}: it starts elsewhere", set.id, case.id);
            assert!(!set.goal.reached(&cube), "{} {}: nothing to solve", set.id, case.id);
            for alg in &case.algs {
                assert!(parse_alg(alg).invalid.is_empty(), "{} {}: {alg}", set.id, case.id);
                assert!(set.goal.solved_by(&cube, alg).is_some(), "{} {}: {alg} does not solve it", set.id, case.id);
                algorithms += 1;
            }
        }
    }
    assert!(algorithms > 3500, "{algorithms}");
}

/// Breaks if a set of the last layer lacks a case, has one twice, or tells wrongly how often one comes up. All the last
/// layers there are: 216 ways for the pieces to be turned, 288 to be placed.
#[test]
fn the_last_layer_sets_are_whole() {
    let count = |id: &str, algs: &[&str], cubes: usize| {
        let set = set_of(id);
        let algs: Vec<&str> = algs.iter().copied().chain(["U"]).collect();
        let cubes_there = all(&algs, |cube| set.goal.mark(cube, None));
        assert_eq!(cubes_there.len(), cubes, "{id}: the cubes there are");
        let shown = counted(set, &cubes_there);
        for case in &set.cases {
            let times = shown.get(&case.id).copied().unwrap_or(0);
            assert!(times > 0, "{id} {}: no cube shows it, it is another one twice", case.id);
            assert_eq!(set.chance(case), Some((times, cubes)), "{id} {}: its chance", case.id);
        }
        shown.len()
    };
    // The cases of each set and the cube that is done
    assert_eq!(count("oll", &[SUNE, FRUR], 216), 58);
    assert_eq!(count("ocll", &[SUNE], 27), 8);
    assert_eq!(count("eoll", &[SUNE, FRUR], 8), 4);
    assert_eq!(count("pll", &[T, UA], 288), 22);
    assert_eq!(count("coll", &[SUNE, T], 648), 41);
    assert_eq!(count("cmll", &[SUNE, T, FRUR], 648), 43);
}

/// Breaks if ZBLL lacks a case: all 7776 last layers whose edges are up are one of its cases, a PLL, or done. Each is
/// looked for by the marks its cases can show: trying every algorithm on every cube would take minutes.
#[test]
fn zbll_and_pll_together_solve_any_last_layer_with_its_edges_up() {
    let (zbll, pll) = (set_of("zbll"), set_of("pll"));
    let cubes = all(&[SUNE, T, "U"], |cube| Goal::Solved.mark(cube, None));
    assert_eq!(cubes.len(), 7776);
    let (mut covered, mut chances) = (0, 0);
    for set in [zbll, pll] {
        for case in &set.cases {
            chances += set.chance(case).unwrap().0;
            covered += 1;
        }
    }
    // Done, but for a turn of the top: four more cubes
    assert_eq!((covered, chances + 4), (472 + 21, 7776));
    // One cube in fifty is really looked up
    for cube in cubes.iter().step_by(53) {
        assert!(zbll.recognise(cube).is_some() || pll.recognise(cube).is_some() || Goal::Solved.reached(cube));
    }
}

/// Breaks if an F2L set lacks one of the 41 ways a pair can lie, for any of the four slots.
#[test]
fn the_pairs_are_whole_for_every_slot() {
    for (id, slot, ways) in [
        ("f2l", Slot::FrontRight, ["R U R'", "R U' R'", "F' U F"]),
        ("f2l-left", Slot::FrontLeft, ["L' U L", "L' U' L", "F U F'"]),
        ("f2l-back-left", Slot::BackLeft, ["L U L'", "L U' L'", "B' U B"]),
        ("f2l-back-right", Slot::BackRight, ["R' U R", "R' U' R", "B U B'"]),
    ] {
        let set = set_of(id);
        assert_eq!((set.open, set.cases.len()), (Some(slot), 41));
        let algs: Vec<&str> = ways.into_iter().chain(["U"]).collect();
        let cubes = all(&algs, |cube| set.goal.mark(cube, set.open));
        assert_eq!(cubes.len(), 150, "{id}: a corner in one of 15 ways, an edge in one of 10");
        let shown = counted(set, &cubes);
        assert_eq!(shown.len(), 42, "{id}");
        for case in &set.cases {
            assert_eq!(set.chance(case), Some((shown[&case.id], 150)), "{id} {}", case.id);
        }
    }
}

/// Breaks if a case is not recognised however the top is turned, or the turn told is not the one its algorithm needs.
#[test]
fn a_case_is_recognised_however_the_top_is_turned() {
    let pll = set_of("pll");
    for turn in TOP_TURNS {
        let cube = pll.case("t").unwrap().cube().apply(turn);
        let (case, needed) = pll.recognise(&cube).unwrap();
        assert_eq!(case.id, "t");
        assert!(Goal::Solved.reached(&upright(&cube.apply(needed).apply(&case.algs[0])).unwrap()));
    }
    assert!(pll.recognise(&Cube::solved().apply("R")).is_none());
}

/// Breaks if the winter and summer sets, or the smaller steps, lose cases when the file is brought up to date.
#[test]
fn the_other_sets_have_their_cases() {
    for (id, cases) in [("wv", 27), ("sv", 27), ("zbls", 302), ("pll-corners", 2), ("epll", 4), ("cmll", 42), ("coll", 40)] {
        let set = set_of(id);
        assert_eq!(set.cases.len(), cases, "{id}");
        assert!(!set.about.is_empty() && set.cases.iter().all(|case| !case.group.is_empty() || id == "wv" || id == "sv"), "{id}");
        // No two the same
        for (i, case) in set.cases.iter().enumerate() {
            assert_eq!(set.recognise(&case.cube()).map(|(found, _)| &found.id), Some(&set.cases[i].id), "{id}");
        }
    }
}
