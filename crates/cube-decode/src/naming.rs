//! Which side is which, when the reader took the whole cube for one held another way.
//!
//! What: a cube still being worked out tells it by the sides seen so far (`Votes`), one that is known by its stickers (`LiveTracker`
//! in `live`).
//!
//! Why: in 3 to 5 of 100 pictures of a tumbled cube, and in 9 under a warm lamp, every sticker is read right and every side is given
//! the name of another, as if the cube were half a turn round. The tracker can only explain that by turns: a pair like F2 B2 was
//! written that nobody made, and written again when the reader was right. [Claude Opus 5.6, 2026-12-26]

use std::sync::OnceLock;

use crate::orientation::{Mat3, angle_between, holds, mul, transpose};
use crate::reading::FaceReading;
use crate::state::source;

/// How much better the cube must fit under other names than under those told (log-likelihood): about two stickers' worth
const CLEARLY: f64 = 8.0;
/// How much better two turns of opposite sides must fit than other names to be believed. Why at all: on a side they differ from half a
/// turn of the whole cube by two stickers at most, and nobody makes both between two pictures as often as the reader errs
const PAIR: f64 = 4.0;
/// Share of the stickers read that must then be as the cube has them
const FITS: f64 = 0.7;
/// Pictures that must have told the names before they are agreed on, and how many times as many as for any others. Why so strict: of
/// 10000 simulated cubes 3 are worked out wrongly so, 9 were when no side was ever named anew, and with 4 and 2 it was
/// 4 of 1500.
const AGREED: u32 = 12;
const MOSTLY: u32 = 5;

/// Where the middle of a sticker is, a cubie being 1 wide: each side row by row, as the reader gives them
pub fn place(face: usize, cell: usize) -> [f64; 3] {
    let (row, col) = ((cell / 3) as f64 - 1.0, (cell % 3) as f64 - 1.0);
    match face {
        0 => [col, 1.5, row],
        1 => [1.5, -row, -col],
        2 => [col, -row, 1.5],
        3 => [col, -1.5, -row],
        4 => [-1.5, -row, col],
        _ => [-col, -row, -1.5],
    }
}

/// A point after a rotation
pub fn turned(m: &Mat3, p: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| m[i * 3 + k] * p[k]).sum())
}

/// What: the 24 ways a cube can be taken for itself turned as a whole, and where each takes every sticker (side * 9 + cell).
/// The first is the one that changes nothing. [Claude Opus 5.6, 2026-12-26]
pub fn names() -> &'static [(Mat3, [usize; 54])] {
    static NAMES: OnceLock<Vec<(Mat3, [usize; 54])>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let places: [[f64; 3]; 54] = std::array::from_fn(|i| place(i / 9, i % 9));
        let near = |p: [f64; 3]| places.iter().position(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 0.1)).unwrap_or(0);
        let mut all: Vec<_> =
            holds().iter().map(|hold| (hold.matrix, std::array::from_fn(|i| near(turned(&hold.matrix, &places[i]))))).collect();
        all.sort_by_key(|(_, to): &(Mat3, [usize; 54])| (0..54).filter(|&i| to[i] != i).count());
        all
    })
}

/// How likely each sticker of a cube has each colour; None: nothing known of it
pub type Board = [Option<[f64; 6]>; 54];

/// What: the way the readings are named best on this board, 0 being the reader's own; None: nothing speaks for one, or a turn of a
/// layer explains the picture as well. Why turns are asked: after M2 four sides also look nearly as if the cube had been turned
/// round. [Claude Opus 5.6, 2026-12-26]
fn way(faces: &[FaceReading], board: &Board) -> Option<usize> {
    // One side alone lies any way round, and so do all of a reader that does not tell: nothing says then how the cube is held
    if faces.len() < 2 || faces.iter().any(|face| face.rotation.is_none()) {
        return None;
    }
    let seen: Vec<(usize, [f64; 6])> = faces
        .iter()
        .flat_map(|face| (0..9).filter(|&i| i != 4).filter_map(move |i| Some((face.center as usize * 9 + i, face.stickers[i]?))))
        .map(|(sticker, p)| (sticker, p.map(f64::from)))
        .collect();
    // How much likelier a sticker read is there than anywhere: nothing where the board tells nothing
    let gain = |read: &[f64; 6], known: &Option<[f64; 6]>| {
        known.as_ref().map_or(0.0, |known| (6.0 * read.iter().zip(known).map(|(a, b)| a * b).sum::<f64>()).max(1e-6).ln())
    };
    let ways = names();
    let fit = |way: usize| seen.iter().map(|(sticker, p)| gain(p, &board[ways[way].1[*sticker]])).sum::<f64>();
    let told = fit(0);
    let best = (1..ways.len()).map(|way| (fit(way), way)).max_by(|a, b| a.0.total_cmp(&b.0))?;
    if best.0 < told + CLEARLY {
        return (told >= CLEARLY && told >= best.0 + CLEARLY).then_some(0);
    }
    let most = |p: &[f64; 6]| (0..6).fold(0, |best, c| if p[c] > p[best] { c } else { best });
    let known: Vec<bool> =
        seen.iter().filter_map(|(sticker, p)| Some(most(p) == most(board[ways[best.1].1[*sticker]].as_ref()?))).collect();
    if (known.iter().filter(|alike| **alike).count() as f64) < FITS * known.len() as f64 {
        return None;
    }
    // One turn, or one of the opposite side with it: sticker i is then the one that was at from(i)
    let after = |from: &dyn Fn(usize) -> usize| seen.iter().map(|(sticker, p)| gain(p, &board[from(*sticker)])).sum::<f64>();
    let turned = (0..18).any(|a| {
        let one = source(a);
        let both = |quarter: usize| after(&|i| one[source(a / 3 * 3 + 9 + quarter)[i] as usize] as usize);
        best.0 < after(&|i| one[i] as usize) || (a < 9 && (0..3).any(|quarter| best.0 < both(quarter) - PAIR))
    });
    (!turned).then_some(best.1)
}

/// The readings with their sides named in one of the 24 ways
pub fn in_way(faces: &[FaceReading], way: usize) -> Vec<FaceReading> {
    let to = &names()[way].1;
    let other = |face: &FaceReading| {
        let f = face.center as usize;
        let mut stickers = [None; 9];
        (0..9).for_each(|i| stickers[to[f * 9 + i] % 9] = face.stickers[i]);
        FaceReading { center: (to[f * 9 + 4] / 9) as u8, stickers, rotation: face.rotation }
    };
    faces.iter().map(other).collect()
}

/// What: the names of the sides while the cube is worked out: each picture is named as the sides seen before it have it, and tells by
/// that how the reader's names lie to theirs. Why votes: the first pictures may be the ones named wrongly, and all after them would
/// then agree on a cube that is not there. The reader is right more often than wrong in any one way, so most votes win.
/// [Claude Opus 5.6, 2026-12-26]
#[derive(Clone, Debug, Default)]
pub struct Votes {
    of: [u32; 24],
}

/// What the votes say of the names so far
#[derive(Clone, Debug, PartialEq)]
pub enum Named {
    /// The readings, with other names or the reader's own
    So(Vec<FaceReading>),
    /// All the sides seen before must be named anew first, in this way; the readings are named already
    Anew(usize, Vec<FaceReading>),
}

impl Votes {
    pub fn name(&mut self, faces: &[FaceReading], board: &Board) -> Named {
        let Some(way) = way(faces, board) else { return Named::So(faces.to_vec()) };
        self.of[way] += 1;
        if way == 0 || self.of[way] <= self.of[0] {
            return Named::So(if way == 0 { faces.to_vec() } else { in_way(faces, way) });
        }
        // Most pictures are named as this one is: the reader's names are right, and those so far were not
        let back = inverse(way);
        let before = self.of;
        self.of = std::array::from_fn(|k| before[in_turn(k, way)]);
        Named::Anew(back, faces.to_vec())
    }

    /// Whether the names are agreed on: enough pictures told, and far more for these than for any others
    pub fn agreed(&self) -> bool {
        if self.of == [0; 24] {
            // A reader that does not tell how the sides lie: there is nothing to agree on
            return true;
        }
        let others = self.of[1..].iter().copied().max().unwrap_or(0);
        self.of[0] >= AGREED && self.of[0] >= MOSTLY * others
    }
}

/// Whether a way is half a turn about an axis of the cube, the reader's usual mistake. [Claude Opus 5.6, 2026-12-26]
pub fn is_half(way: usize) -> bool {
    static HALF: OnceLock<[bool; 24]> = OnceLock::new();
    HALF.get_or_init(|| {
        std::array::from_fn(|way| way != 0 && in_turn(way, way) == 0 && (0..6).any(|f| names()[way].1[f * 9 + 4] == f * 9 + 4))
    })[way]
}

/// The way whose matrix is that of `way` times the other's turned back. [Claude Opus 5.6, 2026-12-26]
pub fn before(way: usize, other: usize) -> usize {
    static ALL: OnceLock<[[usize; 24]; 24]> = OnceLock::new();
    ALL.get_or_init(|| {
        let near =
            |m: &Mat3| (0..24).min_by(|&a, &b| angle_between(&names()[a].0, m).total_cmp(&angle_between(&names()[b].0, m))).unwrap_or(0);
        std::array::from_fn(|a| std::array::from_fn(|b| near(&mul(&names()[a].0, &transpose(&names()[b].0)))))
    })[way][other]
}

/// The way that is first one, then another
fn in_turn(first: usize, then: usize) -> usize {
    let (a, b) = (&names()[first].1, &names()[then].1);
    names().iter().position(|(_, to)| (0..54).all(|i| to[i] == b[a[i]])).unwrap_or(0)
}

fn inverse(way: usize) -> usize {
    (0..names().len()).find(|&back| in_turn(way, back) == 0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading::State;
    use crate::state::{MOVES, apply_move, solved_state};

    /// The board of a cube that is known
    fn board_of(state: &State) -> Board {
        state.map(|colour| Some(std::array::from_fn(|c| if c == usize::from(colour) { 1.0 } else { 0.0 })))
    }

    /// The readings named anew by this cube; None: they are named rightly, or it can't be told
    fn renamed(faces: &[FaceReading], state: &State) -> Option<Vec<FaceReading>> {
        way(faces, &board_of(state)).filter(|&way| way != 0).map(|way| in_way(faces, way))
    }

    /// A cube mixed so, as moves by name
    fn after(state: &State, moves: &str) -> State {
        moves.split_whitespace().fold(*state, |state, name| apply_move(&state, MOVES.iter().position(|m| *m == name).unwrap()))
    }

    fn mixed() -> State {
        after(&solved_state(), "R U2 F' L D2 B R' U F2 L' D B' U R2 F")
    }

    /// These sides of the cube as a reader tells them that takes it for one turned as a whole in this way
    fn read(state: &State, way: usize, sides: &[usize]) -> Vec<FaceReading> {
        let to = &names()[way].1;
        let sticker = |i: usize| Some(std::array::from_fn(|c| if c as u8 == state[to[i]] { 0.9 } else { 0.02 }));
        let face = |&f: &usize| FaceReading {
            center: f as u8,
            stickers: std::array::from_fn(|i| sticker(f * 9 + i)),
            rotation: Some([0.97, 0.01, 0.01, 0.01]),
        };
        sides.iter().map(face).collect()
    }

    /// Breaks if a cube taken for one held another way is not put right, in any of the 23 ways. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_cube_taken_for_one_held_another_way_is_named_right() {
        let cube = mixed();
        for way in 1..24 {
            for sides in [&[0, 1, 2][..], &[3, 4], &[5, 1]] {
                let told = renamed(&read(&cube, way, sides), &cube).unwrap_or_else(|| panic!("way {way}, sides {sides:?}"));
                for face in told {
                    let f = face.center as usize * 9;
                    let right = |i: usize| face.stickers[i].is_some_and(|p| p[cube[f + i] as usize] > 0.5);
                    assert!((0..9).all(right), "way {way}, side {f}");
                }
            }
        }
    }

    /// Breaks if a turn somebody made is taken for a mistake in how the cube is held, or a side alone is given another name: the
    /// turn would never be written. The slices, two opposite sides at once, look most like the whole cube turned.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_turn_is_no_other_hold() {
        for cube in [mixed(), solved_state()] {
            for turns in MOVES.iter().copied().chain(["R2 L2", "R L'", "R' L", "U2 D2", "U' D", "F2 B2", "F B'"]) {
                let turned = after(&cube, turns);
                for sides in [[0, 1, 2], [3, 4, 5], [0, 2, 4]] {
                    assert_eq!(renamed(&read(&turned, 0, &sides), &cube), None, "{turns}, sides {sides:?}");
                }
            }
            assert_eq!(renamed(&read(&cube, 0, &[0, 1, 2]), &cube), None);
            assert_eq!(renamed(&read(&cube, 5, &[0]), &cube), None);
        }
        assert_eq!(renamed(&[], &mixed()), None);
    }

    /// How the votes stand after these pictures, each a way the reader takes the cube to be held, and the way all sides seen lie then
    fn voted(ways: &[usize]) -> (Votes, usize) {
        let cube = mixed();
        let (mut votes, mut board, mut lies) = (Votes::default(), board_of(&cube), 0);
        for &way in ways {
            if let Named::Anew(anew, faces) = votes.name(&read(&cube, way, &[0, 1, 2]), &board) {
                assert_eq!(faces, read(&cube, way, &[0, 1, 2]), "the readings keep the reader's names");
                let before = board;
                (0..54).for_each(|i| board[names()[anew].1[i]] = before[i]);
                lies = in_turn(lies, anew);
            }
        }
        (votes, lies)
    }

    /// Breaks if a few pictures named wrongly change the names of all sides, or, when they came first, the many right ones do not; or
    /// if a cube is given out before that is settled. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn most_pictures_name_the_sides() {
        let half = (1..10).find(|&way| in_turn(way, way) == 0).expect("half a turn");
        let (votes, lies) = voted(&[[0; 12].as_slice(), &[half; 2]].concat());
        assert_eq!((votes.agreed(), lies), (true, 0));
        assert!(!voted(&[0; 11]).0.agreed(), "too few");
        assert!(!voted(&[[0; 12].as_slice(), &[half; 3]].concat()).0.agreed(), "too many against it");
        // The sides lay as `half` has them, and the reader is right from then on
        let (votes, lies) = voted(&[[half; 13].as_slice(), &[0; 1]].concat());
        assert_eq!((votes.agreed(), lies), (true, half), "most say so, whatever this cube is");
        assert!(Votes::default().agreed(), "a reader that tells nothing");
    }

    #[test]
    fn a_way_and_back_changes_nothing() {
        assert!((0..24).all(|way| in_turn(way, inverse(way)) == 0 && in_turn(0, way) == way));
    }
}
