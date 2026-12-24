//! Mixed cubes worked out from simulated readings. [Claude Opus 5.6, 2026-12-24]
use cube_core::Cube;
use cube_decode::scan::{SURE, Scan, UNSEEN, cube_of};
use cube_decode::state::{MOVES, ROT, apply_move, solved_state, state_of};
use cube_decode::{FaceReading, State};

/// Numbers that look random and are the same on every run (xorshift)
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n - 1)
    }
}

fn mixed(dice: &mut Dice) -> State {
    (0..25).fold(solved_state(), |state, _| apply_move(&state, dice.below(18)))
}

/// How badly a side is read
#[derive(Clone, Copy)]
struct Noise {
    /// Stickers taken for another colour in one frame, and for as long as the side is in sight
    flicker: f64,
    wrong: f64,
    /// Stickers under a finger
    hidden: f64,
    /// Sides said to lie another way round than they do, for as long as they are in sight
    slip: f64,
    /// Sides in such a light that one colour is read as the one like it on the whole side, most of the time, for as long as
    /// they are in sight: red and orange, white and yellow, blue and green
    light: f64,
}

/// The colour most like each: white-yellow, red-orange, green-blue (U R F D L B)
const LIKE: [u8; 6] = [3, 4, 5, 0, 1, 2];

/// The sides that look at the camera while the cube is turned about: a corner's three, ten frames each
const VIEWS: [[usize; 3]; 4] = [[0, 1, 2], [3, 4, 5], [0, 4, 2], [3, 1, 5]];

fn show(scan: &mut Scan, state: &State, views: &[[usize; 3]], noise: Noise, dice: &mut Dice) {
    for view in views {
        let turned = if dice.next() < noise.slip { 1 + dice.below(3) } else { 0 };
        // The mistakes that last while the view does
        let lasting: Vec<Option<u8>> = (0..27).map(|_| (dice.next() < noise.wrong).then(|| dice.below(6) as u8)).collect();
        let tinted: Vec<Option<u8>> = (0..3).map(|_| (dice.next() < noise.light).then(|| dice.below(6) as u8)).collect();
        for _ in 0..10 {
            let faces: Vec<FaceReading> = view
                .iter()
                .enumerate()
                .map(|(n, &f)| FaceReading {
                    center: f as u8,
                    stickers: std::array::from_fn(|i| {
                        if dice.next() < noise.hidden {
                            return None;
                        }
                        let true_one = lasting[n * 9 + i].unwrap_or(state[f * 9 + ROT[turned][i]]);
                        let true_one = if tinted[n] == Some(true_one) && dice.next() < 0.8 { LIKE[true_one as usize] } else { true_one };
                        let told = if dice.next() < noise.flicker { dice.below(6) as u8 } else { true_one };
                        Some(std::array::from_fn(|c| if c as u8 == told { 0.88 } else { 0.024 }))
                    }),
                    rotation: Some([0.97, 0.01, 0.01, 0.01]),
                })
                .collect();
            scan.update(&faces);
        }
    }
}

/// Cubes found right, found wrong though sure, and left open, of `n`; and the views the right ones took on average. Each is
/// turned about until it is found, `rounds` times round at most, and asked for after every view, as the live mode does
fn tally(n: usize, rounds: usize, noise: Noise) -> ([usize; 3], f64) {
    let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
    let (mut counts, mut views) = ([0; 3], 0);
    for _ in 0..n {
        let state = mixed(&mut dice);
        let mut scan = Scan::default();
        let found = (0..rounds * VIEWS.len()).find_map(|k| {
            show(&mut scan, &state, &VIEWS[k % VIEWS.len()..][..1], noise, &mut dice);
            scan.solve().filter(|found| found.margin >= SURE).map(|found| (k + 1, found.state))
        });
        match found {
            Some((took, one)) if one == state => (counts[0], views) = (counts[0] + 1, views + took),
            Some(_) => counts[1] += 1,
            None => counts[2] += 1,
        }
    }
    (counts, views as f64 / counts[0].max(1) as f64)
}

/// Breaks if the tables of corners and edges are not the cube's, or a possible cube is taken for another.
#[test]
fn a_cube_seen_clearly_is_worked_out() {
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0 };
    assert_eq!(tally(60, 1, clear).0, [60, 0, 0]);
}

/// Breaks if a solved cube, or one a few turns away, is never worked out: its sides of one colour look alike in every
/// rotation, and all those ways were counted as doubt. A cube lost near the end of a solve was then never found again.
#[test]
fn a_cube_nearly_solved_is_worked_out_too() {
    let hand = Noise { flicker: 0.05, wrong: 0.0, hidden: 0.1, slip: 0.0, light: 0.0 };
    let mut dice = Dice(5);
    let mut slowest = 0.0f64;
    for turns in (0..40).map(|k| k % 5) {
        let state = (0..turns).fold(solved_state(), |state, _| apply_move(&state, dice.below(18)));
        let mut scan = Scan::default();
        show(&mut scan, &state, &VIEWS, hand, &mut dice);
        let began = std::time::Instant::now();
        let found = scan.solve();
        slowest = slowest.max(began.elapsed().as_secs_f64() * 1000.0);
        assert!(found.as_ref().is_some_and(|found| found.state == state && found.margin >= SURE), "{turns} turns: {found:?}");
    }
    println!("nearly solved: {slowest:.1} ms at most");
}

/// Breaks if stickers misread, fingers, and sides told the wrong way round are no longer put right by the rest, or if a
/// wrong cube is given as sure: that one matters most, as the moves are then counted from a wrong start.
#[test]
fn mistakes_of_a_cube_in_a_hand_are_put_right() {
    let hand = Noise { flicker: 0.05, wrong: 0.02, hidden: 0.1, slip: 0.1, light: 0.0 };
    let ([right, wrong, open], views) = tally(300, 6, hand);
    println!("in a hand: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 290 && wrong == 0, "{right} right, {wrong} wrong, {open} left open");
}

/// As above, with far more mistakes: it may take longer or stay open, never be wrong. A test of its own to run beside it.
#[test]
fn a_cube_in_poor_light_is_put_right_or_left_open() {
    let bad = Noise { flicker: 0.12, wrong: 0.06, hidden: 0.2, slip: 0.25, light: 0.0 };
    let ([right, wrong, open], views) = tally(300, 6, bad);
    println!("poor light: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 270 && wrong == 0, "{right} right, {wrong} wrong, {open} left open");
}

/// Breaks if a side lit differently, where a colour reads as the one like it, gives a wrong cube or none at all. Why one wrong
/// is let through: 1 in 1500 is, whatever the certainty asked for (tried from 24 to 32), when stickers misread alike make
/// another possible cube, 3 or 4 stickers off. `tests/watch.rs` checks that such a cube is found out.
#[test]
fn a_side_in_another_light_is_put_right() {
    let light = Noise { flicker: 0.05, wrong: 0.02, hidden: 0.1, slip: 0.1, light: 0.3 };
    let ([right, wrong, open], views) = tally(300, 6, light);
    println!("uneven light: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 295 && wrong <= 1, "{right} right, {wrong} wrong, {open} left open");
}

/// Breaks if a cube is given before enough of it was seen, or the stickers shown meanwhile are not those read.
#[test]
fn a_cube_half_seen_is_not_guessed() {
    let mut dice = Dice(7);
    let state = mixed(&mut dice);
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0 };
    let mut scan = Scan::default();
    assert_eq!((scan.seen(), scan.colours(), scan.fit(&state)), (0, [UNSEEN; 54], None));
    show(&mut scan, &state, &VIEWS[..1], clear, &mut dice);
    assert_eq!((scan.seen(), scan.solve(), scan.fit(&state)), (3, None, Some(1.0)));
    let shown = scan.colours();
    assert!((0..27).all(|i| shown[i] == state[i]) && shown[27..].iter().all(|&c| c == UNSEEN));
    assert!(scan.fit(&solved_state()).unwrap() < 0.75);
}

/// Breaks if a layer turned between two views is not noticed: sides of two different cubes would be put together.
#[test]
fn a_turn_on_the_way_starts_the_scan_again() {
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0 };
    let mut dice = Dice(11);
    for (turn, name) in MOVES.iter().enumerate() {
        let state = mixed(&mut dice);
        let after = apply_move(&state, turn);
        let mut scan = Scan::default();
        show(&mut scan, &state, &VIEWS[..2], clear, &mut dice);
        show(&mut scan, &after, &VIEWS, clear, &mut dice);
        let found = scan.solve().filter(|found| found.margin >= SURE);
        assert!(found.is_none_or(|found| found.state == after), "{name}");
    }
}

/// Breaks if the cube drawn from a state is not that state, before and after a turn.
#[test]
fn a_state_becomes_a_cube_that_can_be_turned() {
    let mut dice = Dice(3);
    for _ in 0..20 {
        let state = mixed(&mut dice);
        let cube = cube_of(&state).unwrap();
        assert_eq!(state_of(&cube), state);
        assert_eq!(state_of(&cube.apply("R U'")), apply_move(&apply_move(&state, 3), 2));
    }
    assert_eq!(cube_of(&solved_state()), Some(Cube::solved()));
    let mut broken = solved_state();
    broken[8] = 3;
    assert_eq!(cube_of(&broken), None);
}
