//! The cube in front of a camera: solved, mixed, and mixed further. [Claude Opus 5.6, 2026-12-24]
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
