//! What a set of algorithms brings the cube to, judged on its stickers. Everything is seen with the centres at home (white
//! on top, green in front), so an algorithm may turn the whole cube on its way. [Claude Opus 5.6, 2026-12-23]

use cube_core::{Cube, ORIENTATIONS};

/// The four slots of the first two layers, by where they are with the centres at home
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    FrontRight,
    FrontLeft,
    BackLeft,
    BackRight,
}

impl Slot {
    /// Its two side faces (U R F D L B are 0 to 5)
    fn faces(self) -> [usize; 2] {
        match self {
            Slot::FrontRight => [2, 1],
            Slot::FrontLeft => [2, 4],
            Slot::BackLeft => [5, 4],
            Slot::BackRight => [5, 1],
        }
    }
}

/// Where a set's algorithms lead
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Goal {
    /// The first two layers done, whatever is on top
    TwoLayers,
    /// Those, and the top's four edges showing the top's colour
    EdgesUp,
    /// Those, and the whole top of one colour
    TopUp,
    /// Those, the edges up and the four corners in their places
    Corners,
    /// Roux: the four corners in their places over two blocks, whatever the middle slice and the top's edges are
    BlockCorners,
    /// The whole cube, but for a last turn of the top
    Solved,
}

/// The stickers a turn of this face carries, its centre aside
fn carried(face: &str) -> Vec<usize> {
    let turned = Cube::solved().apply(face);
    (0..54).filter(|&i| turned.stickers()[i] as usize != i).collect()
}

/// A slot's corner and edge: what both its faces' turns carry, and the top's does not
fn slot_stickers(slot: Slot) -> Vec<usize> {
    let [front, side] = slot.faces().map(|face| carried(["U", "R", "F", "D", "L", "B"][face]));
    let top = carried("U");
    front.into_iter().filter(|i| side.contains(i) && !top.contains(i)).collect()
}

/// The stickers of the first two layers: all that a turn of the top leaves alone
fn two_layers() -> Vec<usize> {
    let top = carried("U");
    (0..54).filter(|i| !top.contains(i) && *i != 4).collect()
}

/// The stickers of the top layer's corners, and those of its edges
fn top(corners: bool) -> Vec<usize> {
    let face = |face: usize, col: usize| face * 9 + col;
    let on_top = [0, 2, 6, 8].iter().map(|&i| (i, true)).chain([1, 3, 5, 7].iter().map(|&i| (i, false)));
    let sides = [1, 2, 4, 5].into_iter().flat_map(|side| [(face(side, 0), true), (face(side, 1), false), (face(side, 2), true)]);
    on_top.chain(sides).filter(|&(_, corner)| corner == corners).map(|(i, _)| i).collect()
}

/// The parts of the cube the goals speak of, worked out once
struct Parts {
    two_layers: Vec<usize>,
    corners: Vec<usize>,
    /// Roux's two blocks: the two layers without what the middle slice carries
    blocks: Vec<usize>,
    slots: [Vec<usize>; 4],
}

fn parts() -> &'static Parts {
    static PARTS: std::sync::OnceLock<Parts> = std::sync::OnceLock::new();
    PARTS.get_or_init(|| Parts {
        two_layers: two_layers(),
        corners: top(true),
        blocks: two_layers().into_iter().filter(|i| !carried("M").contains(i) && i % 9 != 4).collect(),
        slots: [Slot::FrontRight, Slot::FrontLeft, Slot::BackLeft, Slot::BackRight].map(slot_stickers),
    })
}

/// The cube turned whole until its centres are home; None for stickers that are no cube's
pub fn upright(cube: &Cube) -> Option<Cube> {
    let home = |cube: &Cube| (0..6).all(|face| cube.stickers()[face * 9 + 4] as usize == face * 9 + 4);
    ORIENTATIONS.iter().map(|turn| cube.apply(turn)).find(home)
}

/// What: an upright cube turned whole by `hold`, its pieces then named as if it were held white on top and green in front.
/// Why: the goals and the cases know one hold only, and this shows them the cube from any other. None for stickers that are
/// no cube's.
pub fn held(cube: &Cube, hold: &str) -> Option<Cube> {
    let (turned, solved) = (cube.apply(hold), Cube::solved().apply(hold));
    let mut stickers = [0u8; 54];
    for (named, sticker) in stickers.iter_mut().zip(turned.stickers()) {
        *named = solved.stickers().iter().position(|s| s == sticker)? as u8;
    }
    Some(Cube::from_stickers(stickers))
}

/// The hold that puts the last layer on top, once the two others are done; None before
pub fn last_layer_up(cube: &Cube) -> Option<&'static str> {
    ORIENTATIONS.into_iter().find(|hold| held(cube, hold).is_some_and(|cube| two_layers_but(&cube, None)))
}

fn at_home(cube: &Cube, places: &[usize]) -> bool {
    places.iter().all(|&i| cube.stickers()[i] as usize == i)
}

fn shows_top(cube: &Cube, places: &[usize]) -> bool {
    places.iter().all(|&i| cube.stickers()[i] < 9)
}

/// Whether the first two layers are done, but for the slot left out
pub fn two_layers_but(cube: &Cube, open: Option<Slot>) -> bool {
    let left_out: &[usize] = open.map_or(&[], |slot| &parts().slots[slot as usize]);
    parts().two_layers.iter().filter(|i| !left_out.contains(i)).all(|&i| cube.stickers()[i] as usize == i)
}

/// The turns of the top that may be needed before or after an algorithm
pub const TOP_TURNS: [&str; 4] = ["", "U", "U2", "U'"];

impl Goal {
    /// Whether an upright cube is there
    pub fn reached(self, cube: &Cube) -> bool {
        if self == Goal::BlockCorners {
            let done =
                |cube: &Cube| at_home(cube, &parts().blocks) && TOP_TURNS.iter().any(|turn| at_home(&cube.apply(turn), &parts().corners));
            // The middle slice may be a turn away, its centres with it
            return ["", "x", "x2", "x'"].iter().any(|turn| done(&cube.apply(turn)));
        }
        if !two_layers_but(cube, None) {
            return false;
        }
        match self {
            Goal::TwoLayers => true,
            Goal::EdgesUp => shows_top(cube, &[1, 3, 5, 7]),
            Goal::TopUp => shows_top(cube, &[0, 1, 2, 3, 5, 6, 7, 8]),
            Goal::BlockCorners => unreachable!("answered above"),
            Goal::Corners => shows_top(cube, &[1, 3, 5, 7]) && TOP_TURNS.iter().any(|turn| at_home(&cube.apply(turn), &parts().corners)),
            Goal::Solved => TOP_TURNS.iter().any(|turn| cube.apply(turn) == Cube::solved()),
        }
    }

    /// What: what tells this goal's cases apart on an upright cube: two cubes with the same mark are the same to a set that
    /// leads here. `open`: the slot the set starts with.
    pub fn mark(self, cube: &Cube, open: Option<Slot>) -> Vec<u8> {
        let place = |sticker: usize| cube.stickers().iter().position(|&s| s as usize == sticker).unwrap_or(0) as u8;
        let pair: Vec<u8> = open.iter().flat_map(|slot| &parts().slots[*slot as usize]).map(|&s| place(s)).collect();
        let up = |places: &[usize]| places.iter().map(|&i| u8::from(cube.stickers()[i] < 9)).collect::<Vec<u8>>();
        let rest = match self {
            Goal::TwoLayers => Vec::new(),
            Goal::EdgesUp => up(&[1, 3, 5, 7]),
            Goal::TopUp => {
                up(&(0..9).collect::<Vec<_>>()).into_iter().chain(up(&[9, 10, 11, 18, 19, 20, 36, 37, 38, 45, 46, 47])).collect()
            }
            Goal::Corners | Goal::BlockCorners => parts().corners.iter().map(|&i| cube.stickers()[i]).collect(),
            Goal::Solved => cube.stickers().to_vec(),
        };
        pair.into_iter().chain(rest).collect()
    }

    /// Whether `alg`, after some turn of the top, brings `cube` there: that turn
    pub fn solved_by(self, cube: &Cube, alg: &str) -> Option<&'static str> {
        TOP_TURNS.into_iter().find(|turn| upright(&cube.apply(turn).apply(alg)).is_some_and(|end| self.reached(&end)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the parts of the cube are not the right ones: the counts are those of a real cube. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_parts_are_a_cubes() {
        // All but the top's face (9) and the row of 3 on each side
        assert_eq!(parts().two_layers.len(), 54 - 9 - 12);
        assert_eq!(parts().corners.len(), 12);
        // Each block, two corners and three edges, without its centre
        assert_eq!(parts().blocks.len(), 2 * (2 * 3 + 3 * 2));
        for slot in &parts().slots {
            assert_eq!(slot.len(), 5, "a corner's three stickers and an edge's two: {slot:?}");
        }
    }

    /// Breaks if a goal is taken for reached too soon, or not once it is. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn each_goal_is_told_from_the_next() {
        let all = [Goal::TwoLayers, Goal::EdgesUp, Goal::TopUp, Goal::Corners, Goal::Solved];
        let reached = |alg: &str| all.map(|goal| goal.reached(&upright(&Cube::solved().apply(alg)).unwrap()));
        assert_eq!(reached("U"), [true; 5]);
        assert_eq!(reached("y x2"), [true; 5]);
        // A T permutation: only what the last goal asks is missing, and two corners
        assert_eq!(reached("R U R' U' R' F R2 U' R' U' R U R' F'"), [true, true, true, false, false]);
        // An H permutation leaves the corners
        assert_eq!(reached("M2 U M2 U2 M2 U M2"), [true, true, true, true, false]);
        // A Sune: the edges stay up
        assert_eq!(reached("R U R' U R U2 R'"), [true, true, false, false, false]);
        assert_eq!(reached("F R U R' U' F'"), [true, false, false, false, false]);
        assert_eq!(reached("R U R'"), [false; 5]);
        // Roux: the middle slice may be anywhere
        for (alg, there) in [("M U2 M'", true), ("M", true), ("R U R'", false), ("R U R' U R U2 R'", false)] {
            assert_eq!(Goal::BlockCorners.reached(&Cube::solved().apply(alg)), there, "{alg}");
        }
        assert!(two_layers_but(&Cube::solved().apply("R U R'"), Some(Slot::FrontRight)));
        assert!(!two_layers_but(&Cube::solved().apply("R U R'"), Some(Slot::FrontLeft)));
        assert!(two_layers_but(&Cube::solved().apply("L' U L"), Some(Slot::FrontLeft)));
        assert!(two_layers_but(&Cube::solved().apply("R' U R"), Some(Slot::BackRight)));
        assert!(two_layers_but(&Cube::solved().apply("L U L'"), Some(Slot::BackLeft)));
    }
}
