//! Mixed cubes worked out from simulated readings. [Claude Opus 5.6, 2026-12-24]
use cube_core::Cube;
use cube_decode::kind::Kind;
use cube_decode::naming::names;
use cube_decode::scan::{SURE, Scan, UNSEEN, deduced};
use cube_decode::state::{MOVES, ROT, apply_move, solved_state, state_of};
use cube_decode::watch::Watch;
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
    /// Views in which the whole cube is taken for one held another way, mostly half a turn round: every side has another's name
    held: f64,
}

/// The colour most like each: white-yellow, red-orange, green-blue (U R F D L B)
const LIKE: [u8; 6] = [3, 4, 5, 0, 1, 2];

/// The sides that look at the camera while the cube is turned about: a corner's three, ten frames each
const VIEWS: [[usize; 3]; 4] = [[0, 1, 2], [3, 4, 5], [0, 4, 2], [3, 1, 5]];

fn show(scan: &mut Scan, state: &State, views: &[[usize; 3]], noise: Noise, dice: &mut Dice) {
    views.iter().for_each(|view| film(state, view, 10, noise, dice, &mut |faces| scan.update(faces)));
}

/// A view of so many frames, each handed to `see`
fn film(state: &State, view: &[usize; 3], frames: usize, noise: Noise, dice: &mut Dice, see: &mut impl FnMut(&[FaceReading])) {
    let turned = if dice.next() < noise.slip { 1 + dice.below(3) } else { 0 };
    // The mistakes that last while the view does
    let lasting: Vec<Option<u8>> = (0..27).map(|_| (dice.next() < noise.wrong).then(|| dice.below(6) as u8)).collect();
    let tinted: Vec<Option<u8>> = (0..3).map(|_| (dice.next() < noise.light).then(|| dice.below(6) as u8)).collect();
    // Half a turn about an axis of the cube mostly, the mistake that can pass for turns of its layers; else any other way
    let half =
        |way: &usize| (0..54).all(|i| names()[*way].1[names()[*way].1[i]] == i) && (0..6).any(|f| names()[*way].1[f * 9 + 4] == f * 9 + 4);
    let halves: Vec<usize> = (1..24).filter(half).collect();
    let way = match dice.next() {
        x if x >= noise.held => 0,
        x if x < 0.8 * noise.held => halves[dice.below(halves.len())],
        _ => 1 + dice.below(23),
    };
    let state: State = std::array::from_fn(|i| state[names()[way].1[i]]);
    for _ in 0..frames {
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
        see(&faces);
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

/// What: cubes tumbled before `Watch`, a view lasting two to seven frames, and asked for after every frame, as live mode does:
/// worked out right, wrong, and left open after 200 frames. [Claude Opus 5.6, 2026-12-26]
fn tumbled(n: usize, noise: Noise, dice: &mut Dice) -> [usize; 3] {
    let mut counts = [0; 3];
    for _ in 0..n {
        let state = mixed(dice);
        let (mut watch, mut found, mut frame) = (Watch::new(solved_state()), None, 0);
        while found.is_none() && frame < 200 {
            // One of the eight corners towards the camera
            let view = [[0, 3], [1, 4], [2, 5]].map(|sides| sides[dice.below(2)]);
            film(&state, &view, 2 + dice.below(6), noise, dice, &mut |faces| {
                if watch.update(faces, f64::from(frame) / 30.0) && found.is_none() {
                    found = Some(*watch.start());
                }
                frame += 1;
            });
        }
        counts[found.map_or(2, |found| usize::from(found != state))] += 1;
    }
    counts
}

/// Breaks if a cube tumbled fast is worked out wrongly: nobody would notice but by a solution that solves nothing. The mistakes
/// last as long as a side is in sight, the worst case. Of 7500 such cubes 1 is wrong. CUBE_MANY: how many cubes to try of each
/// sort. [Claude Opus 5.6, 2026-12-26]
#[test]
fn a_cube_tumbled_fast_is_worked_out_right_or_left_open() {
    let n = std::env::var("CUBE_MANY").map_or(100, |n| n.parse().unwrap());
    let mut dice = Dice(0xD1B5_4A32_D192_ED03);
    let good = Noise { flicker: 0.03, wrong: 0.02, hidden: 0.1, slip: 0.0, light: 0.0, held: 0.0 };
    let poor = Noise { flicker: 0.1, wrong: 0.08, hidden: 0.15, slip: 0.05, light: 0.15, held: 0.0 };
    let uneven = Noise { flicker: 0.05, wrong: 0.02, hidden: 0.1, slip: 0.1, light: 0.3, held: 0.0 };
    // One picture in ten, as under a warm lamp, and one in four, as in a very yellow light
    let (mixed_up, often) = (Noise { held: 0.1, ..good }, Noise { held: 0.25, ..uneven });
    let [good, poor, uneven, mixed_up, often] = [good, poor, uneven, mixed_up, often].map(|noise| tumbled(n, noise, &mut dice));
    println!("right, wrong, open: {good:?} {poor:?} {uneven:?} {mixed_up:?} {often:?}");
    assert_eq!((good[1], poor[1], uneven[1], mixed_up[1], often[1]), (0, 0, 0, 0, 0));
    assert!(good[0] * 100 >= n * 98, "{good:?}");
}

/// Breaks if the tables of corners and edges are not the cube's, or a possible cube is taken for another.
#[test]
fn a_cube_seen_clearly_is_worked_out() {
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0, held: 0.0 };
    assert_eq!(tally(60, 1, clear).0, [60, 0, 0]);
}

/// Breaks if a solved cube, or one a few turns away, is never worked out: its sides of one colour look alike in every
/// rotation, and all those ways were counted as doubt. A cube lost near the end of a solve was then never found again.
#[test]
fn a_cube_nearly_solved_is_worked_out_too() {
    let hand = Noise { flicker: 0.05, wrong: 0.0, hidden: 0.1, slip: 0.0, light: 0.0, held: 0.0 };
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
    let hand = Noise { flicker: 0.05, wrong: 0.02, hidden: 0.1, slip: 0.1, light: 0.0, held: 0.0 };
    let ([right, wrong, open], views) = tally(300, 6, hand);
    println!("in a hand: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 290 && wrong == 0, "{right} right, {wrong} wrong, {open} left open");
}

/// As above, with far more mistakes: it may take longer or stay open, never be wrong. A test of its own to run beside it.
#[test]
fn a_cube_in_poor_light_is_put_right_or_left_open() {
    let bad = Noise { flicker: 0.12, wrong: 0.06, hidden: 0.2, slip: 0.25, light: 0.0, held: 0.0 };
    let ([right, wrong, open], views) = tally(300, 6, bad);
    println!("poor light: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 270 && wrong == 0, "{right} right, {wrong} wrong, {open} left open");
}

/// Breaks if a side lit differently, where a colour reads as the one like it, gives a wrong cube or none at all. Why one wrong
/// is let through: 1 in 1500 is, whatever the certainty asked for (tried from 24 to 32), when stickers misread alike make
/// another possible cube, 3 or 4 stickers off. `tests/watch.rs` checks that such a cube is found out.
#[test]
fn a_side_in_another_light_is_put_right() {
    let light = Noise { flicker: 0.05, wrong: 0.02, hidden: 0.1, slip: 0.1, light: 0.3, held: 0.0 };
    let ([right, wrong, open], views) = tally(300, 6, light);
    println!("uneven light: {right} right after {views:.1} views, {wrong} wrong, {open} left open");
    assert!(right >= 295 && wrong <= 1, "{right} right, {wrong} wrong, {open} left open");
}

/// Breaks if a cube is given before enough of it was seen, or the stickers shown meanwhile are not those read.
#[test]
fn a_cube_half_seen_is_not_guessed() {
    let mut dice = Dice(7);
    let state = mixed(&mut dice);
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0, held: 0.0 };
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
    let clear = Noise { flicker: 0.0, wrong: 0.0, hidden: 0.0, slip: 0.0, light: 0.0, held: 0.0 };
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
    let (mut dice, kind) = (Dice(3), Kind::default());
    for _ in 0..20 {
        let state = mixed(&mut dice);
        let cube = kind.cubes(&state, 1).remove(0);
        assert_eq!(state_of(&cube), state);
        assert_eq!(state_of(&cube.apply("R U'")), apply_move(&apply_move(&state, 3), 2));
    }
    assert_eq!(kind.cubes(&solved_state(), 9), [Cube::solved()]);
    let mut broken = solved_state();
    broken[8] = 3;
    assert_eq!(kind.cubes(&broken, 1), []);
    assert_eq!(kind.problem(&broken).unwrap(), "There are 8 white stickers, and your cube has 9.");
}

/// Breaks if a sticker is filled in wrongly, is not though it follows, or a misread cube is filled in at all.
#[test]
fn what_follows_from_the_sides_seen_is_filled_in() {
    let mut dice = Dice(21);
    let began = std::time::Instant::now();
    // Sides seen, how many cubes were whole then, and the stickers known on average
    for (sides, whole_at_least) in [(&[0usize, 1, 2][..], 0), (&[0, 1, 2, 5], 0), (&[1, 2, 4, 5], 0), (&[0, 1, 2, 4, 5], 0)] {
        let (mut whole, mut known) = (0, 0);
        for _ in 0..100 {
            let state = mixed(&mut dice);
            let seen: State = std::array::from_fn(|i| if sides.contains(&(i / 9)) { state[i] } else { UNSEEN });
            let filled = deduced(&seen, &Kind::default());
            assert!((0..54).all(|i| filled[i] == UNSEEN || filled[i] == state[i]), "a sticker filled in wrongly");
            whole += usize::from(filled == state);
            known += filled.iter().filter(|&&c| c != UNSEEN).count();
        }
        println!("sides {sides:?}: {whole} of 100 cubes whole, {:.1} stickers known of {} seen", known as f64 / 100.0, sides.len() * 9);
        assert!(whole >= whole_at_least, "{whole}");
    }
    println!("{:.2} ms each", began.elapsed().as_secs_f64() * 1000.0 / 400.0);
    // One sticker hidden by a finger follows from the others
    let state = mixed(&mut dice);
    for hidden in 0..54 {
        let mut seen = state;
        seen[hidden] = UNSEEN;
        assert_eq!(deduced(&seen, &Kind::default()), state, "sticker {hidden}");
    }
    let mut broken = solved_state();
    (broken[8], broken[40]) = (3, UNSEEN);
    assert_eq!(deduced(&broken, &Kind::default()), broken);
}

fn count(state: &State, colour: u8) -> usize {
    state.iter().filter(|&&c| c == colour).count()
}

/// Breaks if a cube is shown that cannot exist while it is being read: eleven red stickers were seen on a cube with nine.
#[test]
fn no_colour_is_shown_more_often_than_the_cube_has_it() {
    let poor = Noise { flicker: 0.15, wrong: 0.1, hidden: 0.2, slip: 0.2, light: 0.5, held: 0.0 };
    let (mut dice, mut raw) = (Dice(77), 0);
    for _ in 0..60 {
        let state = mixed(&mut dice);
        let last = apply_move(&state, dice.below(18));
        let mut scan = Scan::default();
        for view in 0..VIEWS.len() {
            show(&mut scan, &state, &VIEWS[view..][..1], poor, &mut dice);
            raw += usize::from((0..6).any(|colour| count(&scan.colours(), colour) > 9));
            for shown in [scan.completed(None), scan.completed(Some(&last))] {
                assert!((0..6).all(|colour| count(&shown, colour) <= 9), "{shown:?}");
            }
            assert!(!scan.completed(Some(&last)).contains(&UNSEEN));
        }
    }
    assert!(raw > 5, "as read, no colour was ever there too often: the test shows nothing");
}

/// A cube that looks like the usual one, but for these stickers when it is solved
fn special(changes: &[(usize, u8)]) -> Kind {
    let mut look = solved_state();
    changes.iter().for_each(|&(sticker, colour)| look[sticker] = colour);
    Kind::painted(&look)
}

/// Breaks if a cube with stickers of its own is taken for the usual one, is not worked out, or is counted wrongly.
#[test]
fn a_cube_with_eleven_reds_is_worked_out() {
    // A white corner sticker and a blue edge sticker are red; then two edges that look alike; then blue opposite white
    let kinds = [
        special(&[(8, 1), (46, 1)]),
        special(&[(7, 4), (30, 2), (43, 4)]),
        Kind::painted(&std::array::from_fn(|i| [0, 1, 2, 5, 4, 3][i / 9])),
    ];
    assert_eq!(kinds[0].counts(), [8, 11, 9, 9, 9, 8]);
    assert!(kinds.iter().all(|kind| !kind.is_usual() && kind.told_by_middles));
    let hand = Noise { flicker: 0.05, wrong: 0.0, hidden: 0.1, slip: 0.0, light: 0.0, held: 0.0 };
    let mut dice = Dice(8);
    for (n, kind) in kinds.iter().enumerate() {
        for _ in 0..20 {
            let state = (0..25).fold(kind.look, |state, _| apply_move(&state, dice.below(18)));
            let mut scan = Scan::new(std::sync::Arc::new(kind.clone()));
            for _ in 0..2 {
                show(&mut scan, &state, &VIEWS, hand, &mut dice);
            }
            let found = scan.solve();
            assert!(found.as_ref().is_some_and(|found| found.state == state && found.margin >= SURE), "kind {n}: {found:?}");
            let cubes = kind.cubes(&state, 8);
            assert!(!cubes.is_empty() && cubes.iter().all(|cube| cube.stickers().map(|s| kind.look[s as usize]) == state));
        }
    }
    assert_eq!((kinds[2].own(5), kinds[2].names), (3, [0, 1, 2, 5, 4, 3]));
}

/// Breaks if a cube no turns can solve is said to be fine, or the reason given is another.
#[test]
fn what_is_wrong_with_a_cube_is_told() {
    let kind = Kind::default();
    let wrong = |changes: &[(usize, u8)]| {
        let mut state = solved_state();
        changes.iter().for_each(|&(sticker, colour)| state[sticker] = colour);
        kind.problem(&state).unwrap_or_default()
    };
    assert_eq!(wrong(&[]), "");
    assert!(wrong(&[(8, 1), (9, 2), (20, 0)]).starts_with("A corner is twisted"));
    assert!(wrong(&[(5, 1), (10, 0)]).starts_with("An edge is flipped"));
    // Two edges changed places
    assert!(wrong(&[(10, 2), (19, 1)]).starts_with("Two pieces have changed places"));
    assert!(wrong(&[(10, 2), (25, 1)]).contains("no edge like this one"));
    assert_eq!(wrong(&[(0, 1), (2, 1)]), "There are 7 white stickers, and your cube has 9.");
}

/// Breaks if a cube half painted is called wrong though it can still be made right, or one that cannot is let through: its
/// cuber would paint the rest for nothing. [Claude Opus 5.6, 2026-12-24]
#[test]
fn what_is_wrong_is_told_before_every_sticker_is_known() {
    let kind = Kind::default();
    let some = |known: &[(usize, u8)]| {
        let mut state = [UNSEEN; 54];
        (0..6).for_each(|f| state[f * 9 + 4] = f as u8);
        known.iter().for_each(|&(sticker, colour)| state[sticker] = colour);
        kind.problem(&state)
    };
    assert_eq!(some(&[]), None);
    assert_eq!(some(&[(8, 1), (9, 2), (20, 0), (5, 3)]), None, "a corner and an edge that are there");
    assert!(some(&[(8, 0), (9, 3)]).unwrap().contains("can't all be"), "no piece is white and yellow");
    assert!(some(&[(8, 1), (9, 0), (20, 2)]).unwrap().contains("no corner like this one"), "a corner as in a mirror");
    let nine: Vec<(usize, u8)> = [0, 1, 2, 3, 5, 6, 7, 8, 11].map(|sticker| (sticker, 1)).to_vec();
    assert_eq!(some(&nine).unwrap(), "There are 10 red stickers, and your cube has 9.");
    // All but one corner's stickers, and that one can only be twisted
    let mut state = solved_state();
    (state[8], state[9], state[20]) = (1, 2, 0);
    (state[6], state[18], state[38]) = (UNSEEN, UNSEEN, UNSEEN);
    assert_eq!(kind.problem(&state), None);
    let filled = deduced(&state, &kind);
    assert_eq!([filled[6], filled[18], filled[38]], [4, 0, 2], "it follows how the other one is twisted");
}

/// Breaks if a side read by the camera is not put into the numbers of a cube with other middles: every sticker would be
/// another colour than it is. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_reading_is_told_in_the_cubes_own_numbers() {
    let look: State = std::array::from_fn(|i| [0, 1, 2, 5, 4, 3][i / 9]);
    let kind = Kind::painted(&look);
    // The blue side, a yellow sticker first
    let told = |c: u8| Some(std::array::from_fn(|i| if i as u8 == c { 1.0 } else { 0.0 }));
    let face = FaceReading { center: 5, stickers: std::array::from_fn(|i| told(if i == 0 { 3 } else { 5 })), rotation: Some([1.0; 4]) };
    let own = kind.reading(face.clone());
    assert_eq!((own.center, own.rotation), (3, None), "blue is this cube's bottom");
    assert_eq!((own.stickers[0], own.stickers[1]), (told(5), told(3)));
    assert_eq!(Kind::default().reading(face.clone()), face);
    assert_eq!(kind.shown(&kind.look), look);
}

/// Breaks if some of the cubes a state can be are left out without a word: the solver would call its shortest solution proven
/// though one of those left out has a shorter one. [Claude Opus 5.6, 2026-12-24]
#[test]
fn it_is_told_whether_every_cube_a_state_can_be_is_there() {
    let usual = Kind::default();
    assert_eq!(usual.every(&solved_state(), 9), (vec![Cube::solved()], true));
    // Two edges and two corners of the same colours: each pair either way round, both or none swapped
    let mut look = solved_state();
    for (sticker, colour) in [(7, 0), (19, 2), (1, 0), (46, 2), (6, 0), (18, 1), (38, 2), (8, 0), (9, 1), (20, 2)] {
        look[sticker] = colour;
    }
    let twins = Kind::painted(&look);
    let (cubes, all) = twins.every(&twins.look, 100);
    assert!(all && cubes.len() > 1 && cubes.contains(&Cube::solved()), "{} cubes, all: {all}", cubes.len());
    assert!(cubes.iter().all(|cube| cube.stickers().map(|s| twins.look[s as usize]) == twins.look));
    assert!(!twins.every(&twins.look, 1).1, "one asked for, more there");
    let mut white = [0; 54];
    (1..6).for_each(|f| white[f * 9 + 4] = f as u8);
    let blank = Kind::painted(&white);
    assert!(!blank.every(&blank.look, 1000).1);
}
