//! The cube in front of a camera: solved, mixed, and mixed further. [Claude Opus 5.6, 2026-12-24]
use cube_decode::kind::Kind;
use cube_decode::naming::names;
use cube_decode::orientation::{Mat3, mul};
use cube_decode::state::{ROT, apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_decode::{FaceReading, State};

/// The sides as a reader tells them; `noisy`: a sticker in twelve is read wrong, another one each frame
fn faces(state: &State, sides: &[usize], frame: usize, noisy: bool) -> Vec<FaceReading> {
    let face = |&f: &usize| FaceReading {
        center: f as u8,
        stickers: std::array::from_fn(|i| {
            let wrong = noisy && (frame * 7 + f * 9 + i).is_multiple_of(12);
            let told = if wrong { (state[f * 9 + ROT[0][i]] + 1) % 6 } else { state[f * 9 + ROT[0][i]] };
            Some(std::array::from_fn(|c| if c as u8 == told { 0.88 } else { 0.024 }))
        }),
        rotation: Some([0.97, 0.01, 0.01, 0.01]),
    };
    sides.iter().map(face).collect()
}

/// The cube shown to a camera: its three sides in sight for `frames` frames, 30 a second
struct Film {
    watch: Watch,
    frame: u32,
    found: usize,
}

impl Film {
    fn new() -> Self {
        Film { watch: Watch::new(solved_state()), frame: 0, found: 0 }
    }

    fn show(&mut self, state: &State, sides: [usize; 3], frames: u32) {
        for _ in 0..frames {
            let faces = faces(state, &sides, self.frame as usize, true);
            self.found += self.watch.update(&faces, f64::from(self.frame) / 30.0) as usize;
            self.frame += 1;
        }
    }

    fn all_round(&mut self, state: &State) {
        for sides in [[0, 1, 2], [0, 2, 4], [3, 4, 5], [3, 5, 1]] {
            self.show(state, sides, 15);
        }
    }
}

fn turned(state: &State, moves: &[usize]) -> State {
    moves.iter().fold(*state, |s, &m| apply_move(&s, m))
}

const MIX: [usize; 12] = [3, 0, 8, 10, 13, 16, 5, 1, 6, 12, 9, 17];

/// Breaks if a solved cube has to be shown from all sides, or its first turns are not written.
#[test]
fn a_solved_cube_is_followed_at_once() {
    let mut film = Film::new();
    film.show(&solved_state(), [0, 1, 2], 20);
    assert!(film.watch.known());
    let r = turned(&solved_state(), &[3]);
    film.show(&r, [0, 1, 2], 25);
    assert_eq!((film.watch.written(), film.found, film.watch.known()), (vec![3], 0, true));
}

/// Breaks if a mixed cube is taken for a solved one, is not worked out, or its turns are not counted from there.
#[test]
fn a_mixed_cube_is_worked_out_and_then_followed() {
    let mixed = turned(&solved_state(), &MIX);
    let mut film = Film::new();
    film.show(&mixed, [0, 1, 2], 45);
    assert!(!film.watch.known(), "two or three sides of a mixed cube were taken for a cube a few turns from solved");
    assert_eq!(film.watch.sides(), 3);
    film.all_round(&mixed);
    assert_eq!((film.watch.known(), film.found, *film.watch.start()), (true, 1, mixed));
    assert!(film.watch.written().is_empty());
    film.show(&mixed, [3, 5, 1], 10);
    film.show(&turned(&mixed, &[3]), [3, 5, 1], 25);
    assert_eq!((film.watch.written(), film.found), (vec![3], 1));
}

/// Breaks if a cube mixed out of sight goes on being shown as it was: it must be doubted, then worked out again.
#[test]
fn a_cube_mixed_out_of_sight_is_found_again() {
    let mut film = Film::new();
    film.show(&solved_state(), [0, 1, 2], 30);
    let mixed = turned(&solved_state(), &MIX);
    film.show(&mixed, [0, 1, 2], 90);
    assert!(!film.watch.known());
    film.all_round(&mixed);
    assert_eq!((film.watch.known(), *film.watch.state()), (true, mixed));
}

/// Breaks if a move taken back comes back, or the turns after it are not added.
#[test]
fn a_move_taken_back_stays_away() {
    let mut film = Film::new();
    film.show(&solved_state(), [0, 1, 2], 20);
    film.watch.rewrite(vec![3], turned(&solved_state(), &[3]));
    assert_eq!((film.watch.written(), film.watch.pending().len(), film.watch.known()), (vec![3], 0, true));
}

/// Breaks if a cube worked out wrongly by as little as can be (three stickers: three edges round) is believed for good.
/// [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_cube_three_stickers_off_is_found_out() {
    // R U' R U R U R U' R' U' R2: three edges of the top go round, nothing else
    let nearly = turned(&solved_state(), &[3, 2, 3, 0, 3, 0, 3, 2, 5, 2, 4]);
    assert_eq!((0..54).filter(|&i| nearly[i] != solved_state()[i]).count(), 3);
    let mut film = Film::new();
    film.watch.reset(nearly);
    for _ in 0..3 {
        film.all_round(&solved_state());
    }
    assert_eq!((film.watch.known(), *film.watch.state()), (true, solved_state()));
}

/// Breaks if a reader that takes the whole cube for one held another way, for a few pictures, makes the app write turns that nobody
/// made, or if a slice turned for real, which looks nearly the same, is then not written. [Claude Opus 5.6, 2026-12-26]
#[test]
fn a_cube_held_another_way_for_a_moment_is_no_turn() {
    let mixed = turned(&solved_state(), &MIX);
    let mut film = Film::new();
    film.all_round(&mixed);
    assert!(film.watch.known());
    for (way, (_, to)) in names().iter().enumerate().skip(1) {
        let mut seen: State = std::array::from_fn(|i| mixed[to[i]]);
        // The reader names the middles as it takes them
        (0..6).for_each(|f| seen[f * 9 + 4] = f as u8);
        film.show(&seen, [0, 1, 2], 6);
        film.show(&mixed, [3, 4, 2], 6);
        assert!(film.watch.written().is_empty() && *film.watch.state() == mixed, "way {way}: {:?}", film.watch.written());
    }
    let sliced = turned(&mixed, &[4, 13]);
    film.show(&sliced, [0, 1, 2], 25);
    let mut written = film.watch.written();
    written.sort_unstable();
    assert_eq!((written, *film.watch.state()), (vec![4, 13], sliced));
}

/// Turns made after the whole cube was seen, with two or three sides in sight: how many wiped the turns written, of how
/// many. `noisy`: a sticker in twelve is misread
fn wiped(sides: &[usize], per_second: f64, noisy: bool) -> (usize, usize) {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut die = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) as usize % 18
    };
    let (mut wiped, mut all) = (0, 0);
    for _ in 0..8 {
        let mixed = (0..25).fold(solved_state(), |state, _| apply_move(&state, die()));
        for turn in 0..18 {
            let (mut watch, mut frame) = (Watch::new(solved_state()), 0);
            let mut show = |state: &State, sides: &[usize], frames: usize| {
                let mut found = 0;
                for _ in 0..frames {
                    found += usize::from(watch.update(&faces(state, sides, frame, noisy), frame as f64 / per_second));
                    frame += 1;
                }
                (found, watch.known() && watch.state() == state)
            };
            for sides in [[0, 1, 2], [0, 2, 4], [3, 4, 5], [3, 5, 1]] {
                show(&mixed, &sides, 15);
            }
            if show(&mixed, sides, 15).1 {
                all += 1;
                wiped += usize::from(show(&apply_move(&mixed, turn), sides, 90).0 > 0);
            }
        }
    }
    (wiped, all)
}

/// Each kind of view on a thread of its own: one after the other they take half a minute
fn none_wiped(per_second: f64, views: &[(&[usize], bool)]) {
    std::thread::scope(|scope| {
        for &(sides, noisy) in views {
            scope.spawn(move || {
                let (wiped, all) = wiped(sides, per_second, noisy);
                assert!(wiped == 0 && all > 120, "sides {sides:?}, noisy {noisy}: {wiped} of {all} wiped");
            });
        }
    });
}

/// Breaks if a turn that changes little of the sides in sight brings the old cube back: the hidden sides still show it, and
/// the turns written were lost. Found by a review. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_turn_after_the_whole_cube_was_seen_keeps_the_turns_written() {
    none_wiped(30.0, &[(&[0, 2], false), (&[0, 2], true), (&[1, 2], true), (&[0, 1, 2], false)]);
}

/// Breaks if the same happens on a computer that reads 6 frames a second: there a turn is written later than the cube is
/// doubted. [Claude Opus 5.6, 2026-12-24]
#[test]
fn a_slow_computer_keeps_the_turns_written_too() {
    none_wiped(6.0, &[(&[0, 2], false), (&[0, 1, 2], false), (&[1, 2], true)]);
}

/// What: twelve cubes of a kind, mixed and shown all round, told by a reader that may not say how a side lies. How many were
/// worked out at once, how many after one turn and another look all round, and how many were ever believed to be another cube.
/// [Claude Opus 5.6, 2026-12-24]
fn followed(kind: &std::sync::Arc<Kind>, tells_rotation: bool) -> (usize, usize, usize) {
    let (mut at_once, mut later, mut wrong) = (0, 0, 0);
    for seed in 0..12usize {
        let mut state = (0..25).fold(kind.look, |state, i| apply_move(&state, (seed * 31 + i * 7 + i * i * (seed + 3)) % 18));
        let (mut watch, mut frame) = (Watch::of(kind.clone(), kind.look), 0);
        for turn in 0..4 {
            for sides in [[0, 1, 2], [0, 2, 4], [3, 4, 5], [3, 5, 1], [0, 1, 2]] {
                for _ in 0..15 {
                    let mut faces = faces(&state, &sides, frame, true);
                    faces.iter_mut().filter(|_| !tells_rotation).for_each(|face| face.rotation = None);
                    watch.update(&faces, frame as f64 / 30.0);
                    frame += 1;
                }
            }
            wrong += usize::from(watch.known() && *watch.state() != state);
            if watch.known() {
                *if turn == 0 { &mut at_once } else { &mut later } += 1;
                break;
            }
            state = apply_move(&state, [3, 0, 8][turn % 3]);
        }
    }
    (at_once, later, wrong)
}

/// Breaks if a cube with eleven red stickers, or one with blue opposite white, is not worked out or is taken for another. Of
/// the second kind the reader cannot say how a side lies, as it learnt that from usual cubes; two cubes in twelve then show the
/// same six sides as another one, until a layer is turned. [Claude Opus 5.6, 2026-12-24]
#[test]
fn cubes_with_other_stickers_are_followed() {
    let mut reds = solved_state();
    (reds[8], reds[46]) = (1, 1);
    let reds = std::sync::Arc::new(Kind::painted(&reds));
    let blue_down = std::sync::Arc::new(Kind::painted(&std::array::from_fn(|i| [0, 1, 2, 5, 4, 3][i / 9])));
    assert_eq!(followed(&reds, true), (12, 0, 0));
    assert_eq!(followed(&blue_down, false), (10, 2, 0));
}

/// How a cube is held that turns slowly, `degrees` about the camera's vertical, tilted towards it
fn hold(degrees: f64) -> Mat3 {
    let ((s, c), (sy, cy)) = (0.5f64.sin_cos(), degrees.to_radians().sin_cos());
    mul(&[cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy], &[1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c])
}

/// A `Watch` that knows this cube, and what a reader tells it then: the sides as they lie in one of the ways to take the cube for held
/// (`way`), the hold told accordingly, and some stickers misread the same each time
struct Held {
    watch: Watch,
    frame: u32,
}

impl Held {
    fn new(state: &State) -> Self {
        let mut film = Film::new();
        film.all_round(state);
        assert!(film.watch.known());
        Held { watch: film.watch, frame: film.frame }
    }

    fn show(&mut self, state: &State, sides: &[usize], way: usize, odd: &[(usize, u8)], frames: u32) {
        let (matrix, to) = &names()[way];
        let mut seen: State = std::array::from_fn(|i| odd.iter().find(|(at, _)| *at == to[i]).map_or(state[to[i]], |(_, read)| *read));
        (0..6).for_each(|f| seen[f * 9 + 4] = f as u8);
        // The sides in sight, under the names the reader gives them
        let told: Vec<usize> = (0..6).filter(|f| sides.contains(&(to[f * 9 + 4] / 9))).collect();
        for _ in 0..frames {
            let mut faces = faces(&seen, &told, 0, false);
            if let [face] = &mut faces[..] {
                face.rotation = None;
            }
            // The true hold is the one told times the way turned back
            let hold = mul(&hold(f64::from(self.frame) * 0.6), matrix);
            self.watch.update_held(&faces, Some(&hold), f64::from(self.frame) / 30.0);
            self.frame += 1;
        }
    }

    /// A layer on its way: nothing is read
    fn turning(&mut self) {
        for _ in 0..3 {
            self.watch.update_held(&[], None, f64::from(self.frame) / 30.0);
            self.frame += 1;
        }
    }
}

/// Breaks if one turn is written as several, or as another one, when the reader takes the whole cube for one held another way
/// meanwhile: "I did like one move and it recorded 7". One or two sides in sight, each of the 18 turns, in every way that leaves a
/// side in its place. [Claude Opus 5.6, 2026-12-26]
#[test]
fn one_turn_is_one_turn_however_the_cube_is_taken_to_be_held() {
    let mixed = turned(&solved_state(), &MIX);
    for way in 0..10 {
        for turn in 0..18 {
            // The side towards the camera is no part of a turn of the one behind it: that shows on the other side only
            let sides: &[usize] = if turn / 3 == 5 { &[2, 1] } else { &[2, 0] };
            let mut held = Held::new(&mixed);
            held.show(&mixed, sides, 0, &[], 5);
            held.show(&mixed, sides, way, &[], 20);
            held.turning();
            let after = turned(&mixed, &[turn]);
            held.show(&after, sides, way, &[], 25);
            held.show(&after, sides, 0, &[], 15);
            assert_eq!((held.watch.written(), held.watch.known()), (vec![turn], true), "way {way}, turn {turn}");
        }
    }
}

/// Breaks if stickers a lamp makes look like another colour, in every picture, are explained by turns nobody made, or make the app
/// doubt a cube it followed. White reads as yellow here. [Claude Opus 5.6, 2026-12-26]
#[test]
fn a_sticker_misread_all_the_time_is_no_turn() {
    let mixed = turned(&solved_state(), &MIX);
    let white: Vec<(usize, u8)> = (0..54).filter(|&i| i % 9 != 4 && mixed[i] == 0).map(|i| (i, 3)).collect();
    let mut held = Held::new(&mixed);
    for sides in [&[2, 0][..], &[2], &[2, 1], &[0, 1, 2]] {
        held.show(&mixed, sides, 0, &white, 45);
        assert_eq!((held.watch.written(), held.watch.known()), (vec![], true), "sides {sides:?}");
    }
    held.turning();
    let after = turned(&mixed, &[3]);
    let white: Vec<(usize, u8)> = (0..54).filter(|&i| i % 9 != 4 && after[i] == 0).map(|i| (i, 3)).collect();
    held.show(&after, &[0, 1, 2], 0, &white, 25);
    assert_eq!(held.watch.written(), [3], "a turn is written all the same");
}

/// Breaks if a turn of a solved cube is taken for the whole cube held another way: its sides look the same however they lie, so
/// they tell least of all cubes. [Claude Opus 5.6, 2026-12-26]
#[test]
fn a_turn_of_a_solved_cube_is_a_turn() {
    let solved = solved_state();
    for turn in 0..18 {
        let sides: &[usize] = if turn / 3 == 5 { &[2, 1] } else { &[2, 0] };
        let mut held = Held::new(&solved);
        held.show(&solved, sides, 0, &[], 15);
        held.turning();
        held.show(&turned(&solved, &[turn]), sides, 0, &[], 30);
        assert_eq!((held.watch.written(), held.watch.known()), (vec![turn], true), "turn {turn}");
    }
}
