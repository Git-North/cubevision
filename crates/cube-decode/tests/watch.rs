//! The cube in front of a camera: solved, mixed, and mixed further. [Claude Opus 5.6, 2026-12-24]
use cube_decode::state::{ROT, apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_decode::{FaceReading, State};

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
            let faces: Vec<FaceReading> = sides
                .iter()
                .map(|&f| FaceReading {
                    center: f as u8,
                    stickers: std::array::from_fn(|i| {
                        // A sticker in twelve is read wrong, another one each frame
                        let wrong = (self.frame as usize * 7 + f * 9 + i).is_multiple_of(12);
                        let told = if wrong { (state[f * 9 + ROT[0][i]] + 1) % 6 } else { state[f * 9 + ROT[0][i]] };
                        Some(std::array::from_fn(|c| if c as u8 == told { 0.88 } else { 0.024 }))
                    }),
                    rotation: Some([0.97, 0.01, 0.01, 0.01]),
                })
                .collect();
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
