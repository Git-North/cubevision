//! A cube as its pieces: which one is in each place and how it is turned, and the numbers (coordinates) the searches count
//! with. Why not stickers: a coordinate fits a table, and a table's look is what makes a search quick.
//! [Claude Opus 5.6, 2026-12-24]

use std::sync::OnceLock;

use cube_core::{CORNERS, Cube, EDGES};
use cube_teach::map::TURNS;

/// Which sticker sits at each place
pub type Stickers = [u8; 54];

/// The pieces of the middle layer between top and bottom come last among the edges
const SLICE: usize = 8;
/// How many values each coordinate has
pub const TWISTS: usize = 2187;
pub const FLIPS: usize = 2048;
pub const SLICES: usize = 495;
pub const ORDERS: usize = 40320;

/// What: a corner's place `i` shows at its sticker `k` the piece's sticker `k + turned[i]`; the same for edges. Why this way
/// round: turns of the cube are then added up by looking at places only. [Claude Opus 5.6, 2026-12-24]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pieces {
    pub corners: [u8; 8],
    pub twists: [u8; 8],
    pub edges: [u8; 12],
    pub flips: [u8; 12],
}

impl Pieces {
    /// Every piece at home. [Claude Opus 5.6, 2026-12-24]
    pub fn solved() -> Pieces {
        Pieces { corners: std::array::from_fn(|i| i as u8), twists: [0; 8], edges: std::array::from_fn(|i| i as u8), flips: [0; 12] }
    }

    /// The pieces of a cube whose middles are at home; None for stickers that are no cube's. [Claude Opus 5.6, 2026-12-24]
    pub fn of(stickers: &Stickers) -> Option<Pieces> {
        let mut out = Pieces::solved();
        for (i, place) in CORNERS.iter().enumerate() {
            let shown = place.map(|at| stickers[at] as usize);
            let found = CORNERS.iter().position(|piece| piece.contains(&shown[0]))?;
            let turned = CORNERS[found].iter().position(|&s| s == shown[0])?;
            if (0..3).any(|k| CORNERS[found][(k + turned) % 3] != shown[k]) {
                return None;
            }
            (out.corners[i], out.twists[i]) = (found as u8, turned as u8);
        }
        for (i, place) in EDGES.iter().enumerate() {
            let shown = place.map(|at| stickers[at] as usize);
            let found = EDGES.iter().position(|piece| piece.contains(&shown[0]))?;
            let turned = usize::from(EDGES[found][1] == shown[0]);
            if EDGES[found][1 - turned] != shown[1] {
                return None;
            }
            (out.edges[i], out.flips[i]) = (found as u8, turned as u8);
        }
        (0..6).all(|f| stickers[f * 9 + 4] as usize == f * 9 + 4).then_some(out)
    }

    /// The stickers these pieces show. [Claude Opus 5.6, 2026-12-24]
    pub fn stickers(&self) -> Stickers {
        let mut out: Stickers = std::array::from_fn(|i| i as u8);
        for (i, place) in CORNERS.iter().enumerate() {
            let (piece, turned) = (self.corners[i] as usize, self.twists[i] as usize);
            (0..3).for_each(|k| out[place[k]] = CORNERS[piece][(k + turned) % 3] as u8);
        }
        for (i, place) in EDGES.iter().enumerate() {
            let (piece, turned) = (self.edges[i] as usize, self.flips[i] as usize);
            (0..2).for_each(|k| out[place[k]] = EDGES[piece][(k + turned) % 2] as u8);
        }
        out
    }

    /// This cube after what brings a solved one to `next`. [Claude Opus 5.6, 2026-12-24]
    pub fn then(&self, next: &Pieces) -> Pieces {
        Pieces {
            corners: std::array::from_fn(|i| self.corners[next.corners[i] as usize]),
            twists: std::array::from_fn(|i| (self.twists[next.corners[i] as usize] + next.twists[i]) % 3),
            edges: std::array::from_fn(|i| self.edges[next.edges[i] as usize]),
            flips: std::array::from_fn(|i| (self.flips[next.edges[i] as usize] + next.flips[i]) % 2),
        }
    }

    /// The cube after these turns. [Claude Opus 5.6, 2026-12-24]
    pub fn turned(&self, moves: &[u8]) -> Pieces {
        moves.iter().fold(*self, |pieces, &m| pieces.then(&turns()[m as usize]))
    }

    /// The cube that undoes this one. [Claude Opus 5.6, 2026-12-24]
    pub fn inverse(&self) -> Pieces {
        let mut back = [0; 54];
        self.stickers().iter().enumerate().for_each(|(at, &sticker)| back[sticker as usize] = at as u8);
        Pieces::of(&back).expect("a cube undone is a cube")
    }

    /// The same cube looked at another way: `way` says where a sticker's place goes. [Claude Opus 5.6, 2026-12-24]
    pub fn seen(&self, way: &Stickers) -> Pieces {
        let (own, mut out) = (self.stickers(), [0; 54]);
        (0..54).for_each(|at| out[way[at] as usize] = way[own[at] as usize]);
        Pieces::of(&out).expect("a cube seen another way is a cube")
    }

    /// How the corners are twisted: seven of them, the eighth follows. [Claude Opus 5.6, 2026-12-24]
    pub fn twist(&self) -> usize {
        self.twists[..7].iter().fold(0, |all, &t| all * 3 + t as usize)
    }

    /// A cube with its corners twisted so, all else at home. [Claude Opus 5.6, 2026-12-24]
    pub fn with_twist(mut twist: usize) -> Pieces {
        let mut out = Pieces::solved();
        for i in (0..7).rev() {
            out.twists[i] = (twist % 3) as u8;
            twist /= 3;
        }
        out.twists[7] = (3 - out.twists[..7].iter().sum::<u8>() % 3) % 3;
        out
    }

    /// How the edges are flipped: eleven of them, the twelfth follows. [Claude Opus 5.6, 2026-12-24]
    pub fn flip(&self) -> usize {
        self.flips[..11].iter().fold(0, |all, &f| all * 2 + f as usize)
    }

    /// Which four places the edges of the middle layer are in. [Claude Opus 5.6, 2026-12-24]
    pub fn slice(&self) -> usize {
        let mask = (0..12).filter(|&i| self.edges[i] as usize >= SLICE).fold(0, |mask, i| mask | 1 << i);
        slices().1[mask] as usize
    }

    /// A cube with these flips and these places of the middle layer's edges. [Claude Opus 5.6, 2026-12-24]
    pub fn with_flip_and_slice(flip: usize, slice: usize) -> Pieces {
        let mut out = Pieces::solved();
        (0..11).for_each(|i| out.flips[i] = (flip >> (10 - i) & 1) as u8);
        out.flips[11] = out.flips[..11].iter().sum::<u8>() % 2;
        let mask = slices().0[slice];
        let (mut middle, mut other) = (SLICE as u8.., 0u8..);
        out.edges = std::array::from_fn(|i| if mask >> i & 1 == 1 { middle.next() } else { other.next() }.unwrap_or(0));
        out
    }
}

/// The places of the middle layer's edges for each number, as a bit each, and the number of each such mask. The solved ones,
/// the last four, are number 0. [Claude Opus 5.6, 2026-12-24]
fn slices() -> &'static (Vec<u16>, Vec<u16>) {
    static SLICES: OnceLock<(Vec<u16>, Vec<u16>)> = OnceLock::new();
    SLICES.get_or_init(|| {
        let masks: Vec<u16> = (0..1u16 << 12).rev().filter(|mask| mask.count_ones() == 4).collect();
        let mut number = vec![u16::MAX; 1 << 12];
        masks.iter().enumerate().for_each(|(i, &mask)| number[mask as usize] = i as u16);
        (masks, number)
    })
}

/// The number of an order of a few things, each of them 0 to N-1 once. [Claude Opus 5.6, 2026-12-24]
pub fn rank<const N: usize>(order: &[u8; N]) -> usize {
    (0..N).fold(0, |all, i| all * (N - i) + order[i + 1..].iter().filter(|&&later| later < order[i]).count())
}

/// The order with this number. [Claude Opus 5.6, 2026-12-24]
pub fn unrank<const N: usize>(mut number: usize) -> [u8; N] {
    let mut out = [0u8; N];
    for i in (0..N).rev() {
        out[i] = (number % (N - i)) as u8;
        number /= N - i;
        for later in i + 1..N {
            out[later] += u8::from(out[later] >= out[i]);
        }
    }
    out
}

/// What each of the 18 turns does to a solved cube. [Claude Opus 5.6, 2026-12-24]
pub fn turns() -> &'static [Pieces; 18] {
    static ALL: OnceLock<[Pieces; 18]> = OnceLock::new();
    ALL.get_or_init(|| TURNS.map(|turn| Pieces::of(Cube::solved().apply(turn).stickers()).expect("a turn makes a cube")))
}

/// What: the 48 ways to look at a cube that keep it a cube, as where each sticker's place goes: first the 16 that keep top and
/// bottom on the axis from top to bottom, then these after one and two turns about a corner. Half of them are mirrors.
/// Why made from turns of the whole cube and one mirror: there is no table to get wrong. [Claude Opus 5.6, 2026-12-24]
pub fn ways() -> &'static [Stickers; 48] {
    static ALL: OnceLock<[Stickers; 48]> = OnceLock::new();
    ALL.get_or_init(|| {
        // Left and right change places: the same row, the other end of it
        let mirror: Stickers = std::array::from_fn(|i| ([0, 4, 2, 3, 1, 5][i / 9] * 9 + i % 9 / 3 * 3 + 2 - i % 3) as u8);
        std::array::from_fn(|way| {
            let whole = format!("{} {} {}", ["", "y", "y2", "y'"][way % 4], ["", "x2"][way / 4 % 2], ["", "x y", "y' x'"][way / 16]);
            let after = Cube::solved().apply(&whole);
            // Where each place's sticker went
            let mut to = [0u8; 54];
            after.stickers().iter().enumerate().for_each(|(at, &from)| to[from as usize] = at as u8);
            if way / 8 % 2 == 1 { std::array::from_fn(|i| to[mirror[i] as usize]) } else { to }
        })
    })
}

/// For each of `ways`, the turn that each of the 18 turns then is. [Claude Opus 5.6, 2026-12-24]
pub fn turns_seen() -> &'static [[u8; 18]; 48] {
    static ALL: OnceLock<[[u8; 18]; 48]> = OnceLock::new();
    ALL.get_or_init(|| {
        ways().map(|way| {
            turns().map(|turn| {
                let seen = turn.seen(&way);
                turns().iter().position(|other| *other == seen).expect("a turn seen another way is a turn") as u8
            })
        })
    })
}

/// Whether a turn may follow another: not of the same face, and two opposite faces in one order only.
/// [Claude Opus 5.6, 2026-12-24]
pub fn follows(last: Option<u8>, next: u8) -> bool {
    last.is_none_or(|last| {
        let (last, next) = (last / 3, next / 3);
        last != next && last != next + 3
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIX: &str = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2";

    /// Breaks if a cube is not the same after going through its pieces, if turns added up are not those made on the stickers,
    /// or if undoing does not. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn pieces_and_stickers_tell_the_same_cube() {
        let cube = Cube::solved().apply(MIX);
        let pieces = Pieces::of(cube.stickers()).unwrap();
        assert_eq!(&pieces.stickers(), cube.stickers());
        let moves: Vec<u8> = MIX.split(' ').map(|turn| TURNS.iter().position(|t| *t == turn).unwrap() as u8).collect();
        assert_eq!(Pieces::solved().turned(&moves), pieces);
        assert_eq!(pieces.then(&pieces.inverse()), Pieces::solved());
        let mut wrong = *cube.stickers();
        wrong.swap(8, 9);
        assert_eq!(Pieces::of(&wrong), None);
    }

    /// Breaks if a number stands for two cubes or for none: every table is looked up by them. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn each_number_is_its_own_cube() {
        assert!((0..TWISTS).all(|t| Pieces::with_twist(t).twist() == t));
        for slice in 0..SLICES {
            for flip in (0..FLIPS).step_by(37) {
                let made = Pieces::with_flip_and_slice(flip, slice);
                assert_eq!((made.flip(), made.slice()), (flip, slice));
            }
        }
        assert!((0..ORDERS).all(|n| rank(&unrank::<8>(n)) == n));
        assert_eq!((rank(&[0, 1, 2, 3]), rank(&[3, 2, 1, 0]), Pieces::solved().slice()), (0, 23, 0));
    }

    /// Breaks if a way to look at the cube is there twice, the first sixteen move the top off its axis, or a turn seen so is
    /// another turn than the one named: a solution found that way would not solve. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_ways_to_look_are_all_different() {
        let all: std::collections::HashSet<_> = ways().iter().collect();
        assert_eq!(all.len(), 48);
        for (i, way) in ways().iter().enumerate() {
            assert_eq!(matches!(way[4] / 9, 0 | 3), i < 16, "{i}");
            let seen: Vec<u8> = [3u8, 0, 8, 10].iter().map(|&m| turns_seen()[i][m as usize]).collect();
            assert_eq!(Pieces::solved().turned(&[3, 0, 8, 10]).seen(way), Pieces::solved().turned(&seen), "{i}");
        }
    }
}
