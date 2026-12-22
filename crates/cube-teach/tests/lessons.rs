//! That the lessons are true: every example does what its words say, and every "always" and "at most" is tried on all the
//! cubes it speaks of. [Claude Opus 5.6, 2026-12-23]

use std::collections::HashSet;

use cube_core::{Cube, parse_alg};
use cube_teach::{Goal, Part, Slot, TOP_TURNS, lessons, lessons::parse, set, two_layers_but, upright};

fn solved(cube: &Cube) -> bool {
    cube.colors().chunks(9).all(|face| face.iter().all(|colour| *colour == face[0]))
}

fn shows() -> Vec<(&'static str, &'static str, &'static str)> {
    let parts = lessons().iter().flat_map(|lesson| &lesson.parts);
    parts
        .filter_map(|part| if let Part::Show { setup, moves, words } = part { Some((&**setup, &**moves, &**words)) } else { None })
        .collect()
}

/// The moves of the example whose words are these
fn moves(words: &str) -> &'static str {
    shows().into_iter().find(|show| show.2 == words).unwrap_or_else(|| panic!("no example {words}")).1
}

/// Every last layer these algorithms and turns of the top lead to, one for each `mark`
fn all(algs: &[&str], goal: Goal) -> Vec<Cube> {
    let mut seen = HashSet::from([goal.mark(&Cube::solved(), None)]);
    let mut cubes = vec![Cube::solved()];
    let mut next = 0;
    while next < cubes.len() {
        for alg in algs.iter().chain(&["U"]) {
            let cube = upright(&cubes[next].apply(alg)).unwrap();
            if seen.insert(goal.mark(&cube, None)) {
                cubes.push(cube);
            }
        }
        next += 1;
    }
    cubes
}

/// Breaks if an example holds what is no move, does not end solved where it starts unsolved, or leads to a set that is not.
#[test]
fn the_examples_can_be_played() {
    assert!(lessons().len() >= 10 && shows().len() >= 20);
    for (setup, moves, words) in shows() {
        assert!(parse_alg(setup).invalid.is_empty() && parse_alg(moves).invalid.is_empty(), "{words}");
        assert!(!words.is_empty() && !moves.is_empty());
        if !setup.is_empty() {
            assert!(solved(&Cube::solved().apply(setup).apply(moves)), "{words}: {setup} | {moves} does not end solved");
        }
    }
    for lesson in lessons() {
        assert!(matches!(lesson.parts.first(), Some(Part::Text(_))), "{}", lesson.id);
        for part in &lesson.parts {
            if let Part::Set(id) = part {
                assert!(set(id).is_some(), "{}: no set {id}", lesson.id);
            }
        }
    }
    for wrong in ["text before any lesson", "= a | A", "= a | A | easy", "= a | A | expert\n@ R | U"] {
        assert!(parse(wrong).unwrap_err().contains("line"), "{wrong}");
    }
}

/// Step 2: "it takes one, three or five times", white down in the end.
#[test]
fn a_corner_goes_in_after_one_three_or_five_times() {
    let four = "R U R' U'";
    let mut times = Vec::new();
    for turned in 0..3 {
        // The corner over its slot, turned a third more each time: two rounds of the four turns turn it so
        let mut cube = Cube::solved().apply("U R U' R'").apply(&format!("{four} {four} ").repeat(turned));
        let mut n = 0;
        while !(cube.stickers()[29] == 29 && cube.stickers()[26] == 26 && cube.stickers()[15] == 15) {
            cube = cube.apply(four);
            n += 1;
            assert!(n <= 6, "it never goes in");
        }
        times.push(n);
    }
    times.sort_unstable();
    assert_eq!(times, [1, 3, 5]);
}

/// Step 3: the two ways into the middle layer keep all that is done below it.
#[test]
fn a_middle_edge_goes_in_and_nothing_else_comes_out() {
    for (words, slot) in [("From the top to the right", Slot::FrontRight), ("From the top to the left", Slot::FrontLeft)] {
        let cube = Cube::solved().apply(&cube_core::invert_alg(moves(words)));
        assert!(two_layers_but(&cube, Some(slot)) && !two_layers_but(&cube, None), "{words}");
        // The slot's corner was in already
        let corner: &[usize] = if slot == Slot::FrontRight { &[29, 26, 15] } else { &[27, 24, 44] };
        assert!(corner.iter().all(|&i| cube.stickers()[i] as usize == i), "{words}");
    }
}

/// Steps 4 to 7, done as the words say from every last layer there is.
#[test]
fn the_four_algorithms_solve_any_last_layer_as_the_lesson_tells() {
    let cross = moves("Makes the cross on top");
    let sune = moves("The Sune");
    let corners = moves("Swaps the two corners on the right");
    let edges = moves("Moves three edges round");
    let up = |cube: &Cube, i: usize| cube.stickers()[i] < 9;
    let repeat = |start: &Cube, goal: Goal, alg: &str, hold: &dyn Fn(&Cube) -> bool| {
        let (mut cube, mut n) = (start.clone(), 0);
        while !goal.reached(&cube) {
            // Held as told, or anyhow when no hold is as told
            cube = TOP_TURNS.iter().map(|turn| cube.apply(turn)).find(|cube| hold(cube)).unwrap_or(cube);
            cube = upright(&cube.apply(alg)).unwrap();
            n += 1;
            assert!(n < 9, "it never ends");
        }
        n
    };
    // An L at the back left, or a line across
    let most =
        |goal, alg, cubes: Vec<Cube>, hold: &dyn Fn(&Cube) -> bool| cubes.iter().map(|cube| repeat(cube, goal, alg, hold)).max().unwrap();
    let l_or_line = |cube: &Cube| up(cube, 3) && (up(cube, 1) != up(cube, 5));
    assert_eq!(most(Goal::EdgesUp, cross, all(&[cross, sune], Goal::TopUp), &l_or_line), 3);
    let as_told = |cube: &Cube| match [0, 2, 6, 8].iter().filter(|&&i| up(cube, i)).count() {
        1 => up(cube, 6),
        // The left side's sticker near you; the front's on the left
        0 => up(cube, 38),
        _ => up(cube, 18),
    };
    assert_eq!(most(Goal::TopUp, sune, all(&[sune], Goal::TopUp), &as_told), 3);
    // A side whose two corners have one colour, at the left
    let pair_left = |cube: &Cube| cube.colors()[36] == cube.colors()[38];
    assert_eq!(most(Goal::Corners, corners, all(&[corners, edges], Goal::Solved), &pair_left), 2);
    let done: Vec<Cube> = all(&[corners, edges], Goal::Solved).into_iter().filter(|cube| Goal::Corners.reached(cube)).collect();
    // A side all of one colour, at the back
    let side_back = |cube: &Cube| (45..48).all(|i| cube.colors()[i] == cube.colors()[45]);
    assert!(most(Goal::Solved, edges, done, &side_back) <= 3);
}

/// Breaks if the pairs shown are not as told: white on the side for two of them, on top for the third.
#[test]
fn the_three_pairs_lie_as_told() {
    // Where the slot's corner shows the bottom's colour
    let white = |words: &str| {
        let show = shows().into_iter().find(|show| show.2 == words).unwrap();
        let cube = Cube::solved().apply(show.0);
        assert!(two_layers_but(&cube, Some(Slot::FrontRight)), "{words}");
        cube.stickers().iter().position(|&s| s == 29).unwrap()
    };
    assert!(white("Joined, straight in") > 8 && white("Apart, hidden and joined in one go") > 8);
    assert!(white("White on top") < 9);
}

/// Breaks if the commutator moves anything but three corners, the slice moves more than edges, or a pattern is not one.
#[test]
fn the_other_examples_do_what_their_words_say() {
    let moved = |alg: &str| -> Vec<usize> {
        let cube = Cube::solved().apply(alg);
        (0..54).filter(|&i| cube.stickers()[i] as usize != i).collect()
    };
    let is_corner = |i: &usize| [0, 2, 6, 8].contains(&(i % 9));
    let commutator = moved(moves("Three corners go round, all else stays"));
    assert!(commutator.len() == 9 && commutator.iter().all(is_corner), "{commutator:?}");
    let slices = moved(moves("Two pairs of edges change places"));
    assert!(slices.len() == 8 && !slices.iter().any(is_corner), "{slices:?}");
    let faces = |alg: &str| -> Vec<Vec<u8>> { Cube::solved().apply(alg).colors().chunks(9).map(<[u8]>::to_vec).collect() };
    for face in faces(moves("Chequered on all six sides")) {
        assert!((0..9).all(|i| face[i] == face[if i % 2 == 0 { 0 } else { 1 }]) && face[0] != face[1], "{face:?}");
    }
    for face in faces(moves("Six dots")) {
        assert!((0..9).filter(|&i| i != 4).all(|i| face[i] == face[0]) && face[4] != face[0], "{face:?}");
    }
    // A small cube of one colour in the corner of each face, a larger one of another round it
    for face in faces(moves("A cube in a cube")) {
        let mut counts = [0; 6];
        face.iter().for_each(|&colour| counts[colour as usize] += 1);
        counts.sort_unstable();
        assert_eq!(counts[4..], [4, 5], "{face:?}");
    }
    let flipped = moved(moves("The superflip: each edge turned over in its place"));
    assert_eq!(flipped.len(), 24);
    let superflip = Cube::solved().apply(moves("The superflip: each edge turned over in its place"));
    assert!(flipped.iter().all(|&i| superflip.stickers()[superflip.stickers()[i] as usize] as usize == i));
}
