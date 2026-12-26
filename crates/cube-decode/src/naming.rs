//! Which side is which, when the reader took the whole cube for one held another way.
//!
//! Why: in 3 to 5 of 100 pictures of a tumbled cube, and in 9 under a warm lamp, every sticker is read right and every side is given
//! the name of another, as if the cube were half a turn round. The tracker can only explain that by turns: a pair like F2 B2 was
//! written that nobody made, and written again when the reader was right. A cube that is known tells how it is held.
//! [Claude Opus 5.6, 2026-12-26]

use std::sync::OnceLock;

use crate::orientation::{Mat3, holds};
use crate::reading::{FaceReading, State};
use crate::state::apply_move;

/// How much better the cube must fit under other names than under those told (log-likelihood): about two stickers' worth
const CLEARLY: f64 = 8.0;
/// How much better two turns of opposite sides must fit than other names to be believed. Why at all: on a side they differ from half a
/// turn of the whole cube by two stickers at most, and nobody makes both between two pictures as often as the reader errs
const PAIR: f64 = 4.0;
/// Share of the stickers read that must then be as the cube has them
const FITS: f64 = 0.7;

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

/// What: the readings with the names their sides have on this cube, if the reader took it for one held another way; None: it did not,
/// or a turn of a layer explains them as well. `state`: the cube as it is known. Why turns are asked first: after M2 four sides
/// also look nearly as if the cube had been turned round. [Claude Opus 5.6, 2026-12-26]
pub fn renamed(faces: &[FaceReading], state: &State) -> Option<Vec<FaceReading>> {
    // One side alone lies any way round, and so do all of a reader that does not tell: nothing says then how the cube is held
    if faces.len() < 2 || faces.iter().any(|face| face.rotation.is_none()) {
        return None;
    }
    let seen: Vec<(usize, [f64; 6])> = faces
        .iter()
        .flat_map(|face| (0..9).filter(|&i| i != 4).filter_map(move |i| Some((face.center as usize * 9 + i, face.stickers[i]?))))
        .map(|(sticker, p)| (sticker, p.map(|p| f64::from(p).max(1e-6).ln())))
        .collect();
    let fit = |state: &State, to: &[usize; 54]| seen.iter().map(|(sticker, p)| p[state[to[*sticker]] as usize]).sum::<f64>();
    let ways = names();
    let told = &ways[0].1;
    let best = (1..ways.len()).map(|way| (fit(state, &ways[way].1), way)).max_by(|a, b| a.0.total_cmp(&b.0))?;
    if best.0 < fit(state, told) + CLEARLY {
        return None;
    }
    let (to, right) = (&ways[best.1].1, |p: &[f64; 6], colour: u8| p.iter().all(|other| *other <= p[colour as usize]));
    let alike = seen.iter().filter(|(sticker, p)| right(p, state[to[*sticker]])).count();
    if (alike as f64) < FITS * seen.len() as f64 {
        return None;
    }
    // One turn, or one of the opposite side with it
    let turned = (0..18).any(|a| {
        let once = apply_move(state, a);
        let both: Vec<State> = (0..3).filter(|_| a < 9).map(|quarter| apply_move(&once, a / 3 * 3 + 9 + quarter)).collect();
        best.0 < fit(&once, told) || both.into_iter().any(|state| best.0 < fit(&state, told) - PAIR)
    });
    if turned {
        return None;
    }
    let other = |face: &FaceReading| {
        let f = face.center as usize;
        let mut stickers = [None; 9];
        (0..9).for_each(|i| stickers[to[f * 9 + i] % 9] = face.stickers[i]);
        FaceReading { center: (to[f * 9 + 4] / 9) as u8, stickers, rotation: face.rotation }
    };
    Some(faces.iter().map(other).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{MOVES, solved_state};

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
}
