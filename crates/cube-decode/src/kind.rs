//! What pieces a cube is made of: the usual one, or one with other stickers.
//!
//! Why: that a cube has nine red stickers, and one corner with white, red and green, is what lets a misread sticker be put
//! right and an unseen one be filled in. A cube with other stickers has other pieces, and the same rules hold with those.
//! [Claude Opus 5.6, 2026-12-24]

use cube_core::Cube;
pub use cube_core::{CORNERS, EDGES};

use crate::reading::{FaceReading, State};
use crate::scan::{UNSEEN, can_exist};

/// The pieces of one sort: the colours of each, in the order of its place's stickers
#[derive(Clone, Debug, PartialEq)]
pub struct Pieces<const K: usize> {
    pub colours: Vec<[u8; K]>,
    /// The piece before it that looks the same, if any: two that look alike are always used in this order, or one cube would
    /// count as several
    pub twin: Vec<Option<usize>>,
    /// Pieces of one colour all over: they look the same however they are twisted
    pub plain: Vec<bool>,
}

impl<const K: usize> Pieces<K> {
    fn of(look: &State, places: &[[usize; K]]) -> Self {
        let colours: Vec<[u8; K]> = places.iter().map(|place| place.map(|sticker| look[sticker])).collect();
        let alike = |a: &[u8; K], b: &[u8; K]| (0..K).any(|o| (0..K).all(|k| a[k] == b[(k + o) % K]));
        let twin = (0..colours.len()).map(|i| (0..i).rev().find(|&j| alike(&colours[i], &colours[j]))).collect();
        let plain = colours.iter().map(|piece| piece.iter().all(|&c| c == piece[0])).collect();
        Pieces { colours, twin, plain }
    }

    pub fn len(&self) -> usize {
        self.colours.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colours.is_empty()
    }

    pub fn any_plain(&self) -> bool {
        self.plain.contains(&true)
    }

    /// Whether a place that shows these colours can hold a piece in an orientation
    fn fits(&self, piece: usize, o: usize, shown: &[u8; K]) -> bool {
        (0..K).all(|k| self.colours[piece][(k + o) % K] == shown[k])
    }
}

/// A sort of cube
#[derive(Clone, Debug, PartialEq)]
pub struct Kind {
    /// What it looks like solved, in its own colour numbers: a side's number is that of its middle where the six middles
    /// differ, so that a reader's sides can be told by them
    pub look: State,
    /// The colour (`cube_view`'s and the reader's: white, red, green, yellow, orange, blue) of each of those numbers
    pub names: [u8; 6],
    /// Whether a camera can tell its sides: only when no two middles have the same colour
    pub told_by_middles: bool,
    pub corners: Pieces<3>,
    pub edges: Pieces<2>,
}

impl Default for Kind {
    fn default() -> Self {
        Kind::painted(&std::array::from_fn(|i| (i / 9) as u8))
    }
}

impl Kind {
    /// The cube that looks like this when solved, in the reader's colour numbers
    pub fn painted(colours: &State) -> Kind {
        let middles: [u8; 6] = std::array::from_fn(|f| colours[f * 9 + 4]);
        let told_by_middles = (0..6).all(|colour| middles.contains(&colour));
        let names = if told_by_middles { middles } else { std::array::from_fn(|c| c as u8) };
        let look = colours.map(|colour| names.iter().position(|&name| name == colour).unwrap_or(0) as u8);
        Kind { look, names, told_by_middles, corners: Pieces::of(&look, &CORNERS), edges: Pieces::of(&look, &EDGES) }
    }

    pub fn is_usual(&self) -> bool {
        *self == Kind::default()
    }

    /// How many stickers it has of each of its colour numbers
    pub fn counts(&self) -> [usize; 6] {
        std::array::from_fn(|colour| self.look.iter().filter(|&&c| c as usize == colour).count())
    }

    /// Its own number for a reader's colour
    pub fn own(&self, colour: u8) -> u8 {
        self.names.iter().position(|&name| name == colour).unwrap_or(colour as usize) as u8
    }

    /// A state of it in the reader's colour numbers, as it is drawn; a sticker not known stays one. [Claude Opus 5.6, 2026-12-24]
    pub fn shown(&self, state: &State) -> State {
        state.map(|colour| self.names.get(colour as usize).copied().unwrap_or(colour))
    }

    /// Whether its middles are where the usual cube has them. [Claude Opus 5.6, 2026-12-24]
    pub fn usual_middles(&self) -> bool {
        self.names == [0, 1, 2, 3, 4, 5]
    }

    /// What: a side as a reader tells it, in this cube's own numbers. Why its word on how the side lies is left out where the
    /// middles are not the usual ones: it learnt that from usual cubes, by which colour is beside which, and would tell it
    /// wrongly. [Claude Opus 5.6, 2026-12-24]
    pub fn reading(&self, face: FaceReading) -> FaceReading {
        if self.usual_middles() {
            return face;
        }
        FaceReading {
            center: self.own(face.center),
            stickers: face.stickers.map(|cell| cell.map(|told| std::array::from_fn(|own| told[self.names[own] as usize]))),
            rotation: None,
        }
    }

    /// What: the cubes that look like this state, as cube-core keeps them (which sticker sits where), `most` of them at most;
    /// none when no turns lead there. Why several: pieces that look alike can be told apart by nobody, and one way to sort
    /// them may be solved sooner than another. [Claude Opus 5.6, 2026-12-24]
    pub fn cubes(&self, state: &State, most: usize) -> Vec<Cube> {
        self.every(state, most).0
    }

    /// What: the same, and whether those are all there are. Why told: the shortest solution of some of them need not be the
    /// shortest of the cube. [Claude Opus 5.6, 2026-12-24]
    pub fn every(&self, state: &State, most: usize) -> (Vec<Cube>, bool) {
        if (0..6).any(|f| state[f * 9 + 4] != self.look[f * 9 + 4]) {
            return (Vec::new(), true);
        }
        let (corners, all_corners) = arrangements(&self.corners, &CORNERS, state);
        let (edges, all_edges) = arrangements(&self.edges, &EDGES, state);
        let mut out = Vec::new();
        for corner in &corners {
            for edge in edges.iter().filter(|edge| odd(edge) == odd(corner)) {
                let mut stickers: [u8; 54] = std::array::from_fn(|i| i as u8);
                for (slot, &(piece, o)) in CORNERS.iter().zip(corner) {
                    (0..3).for_each(|k| stickers[slot[k]] = CORNERS[piece][(k + o) % 3] as u8);
                }
                for (slot, &(piece, o)) in EDGES.iter().zip(edge) {
                    (0..2).for_each(|k| stickers[slot[k]] = EDGES[piece][(k + o) % 2] as u8);
                }
                if out.len() >= most {
                    return (out, false);
                }
                out.push(Cube::from_stickers(stickers));
            }
        }
        (out, all_corners && all_edges)
    }

    /// What: why no turns lead to this state, in words; None when some do. A state may have stickers not known yet (`UNSEEN`):
    /// then it is told only what cannot be right whatever they are. [Claude Opus 5.6, 2026-12-24]
    pub fn problem(&self, state: &State) -> Option<String> {
        let whole = !state.contains(&UNSEEN);
        if if whole { !self.cubes(state, 1).is_empty() } else { can_exist(state, self) } {
            return None;
        }
        let word = |colour: u8| ["white", "red", "green", "yellow", "orange", "blue"][self.names[colour as usize % 6] as usize % 6];
        for colour in 0..6u8 {
            let (has, needs) = (state.iter().filter(|&&c| c == colour).count(), self.counts()[colour as usize]);
            if has > needs || (whole && has != needs) {
                let stickers = if has == 1 { "is 1".to_owned() } else { format!("are {has}") };
                let word = word(colour);
                return Some(format!("There {stickers} {word} sticker{}, and your cube has {needs}.", if has == 1 { "" } else { "s" }));
            }
        }
        fn missing<const K: usize>(pieces: &Pieces<K>, places: &[[usize; K]], state: &State) -> Option<[u8; K]> {
            let mut left: Vec<usize> = (0..pieces.len()).collect();
            let known = places.iter().map(|place| place.map(|sticker| state[sticker])).filter(|shown| !shown.contains(&UNSEEN));
            known.into_iter().find(|shown| {
                let found = left.iter().position(|&piece| (0..K).any(|o| pieces.fits(piece, o, shown)));
                found.map(|at| left.swap_remove(at)).is_none()
            })
        }
        let said = |colours: &[u8]| colours.iter().map(|&c| word(c)).collect::<Vec<_>>().join(", ");
        if let Some(corner) = missing(&self.corners, &CORNERS, state) {
            return Some(format!("Your cube has no corner like this one, or not another: {}. Check those stickers.", said(&corner)));
        }
        if let Some(edge) = missing(&self.edges, &EDGES, state) {
            return Some(format!("Your cube has no edge like this one, or not another: {}. Check those stickers.", said(&edge)));
        }
        if !whole {
            return Some("These stickers can't all be on your cube at once. Check the ones you painted last.".to_owned());
        }
        let twisted = arrangements(&self.corners, &CORNERS, state).0.is_empty();
        let flipped = arrangements(&self.edges, &EDGES, state).0.is_empty();
        Some(
            match (twisted, flipped) {
                (true, true) => {
                    "A corner is twisted and an edge is flipped. No turns can fix that. Twist the corner and flip the edge by hand."
                }
                (true, false) => "A corner is twisted. No turns can fix that. Twist one corner by hand, or check the stickers.",
                (false, true) => "An edge is flipped. No turns can fix that. Flip one edge by hand, or check the stickers.",
                (false, false) => "Two pieces have changed places. No turns can fix that. Check the stickers, or take the cube apart.",
            }
            .to_owned(),
        )
    }
}

/// The piece in each place, and how it is turned
type Placed = Vec<(usize, usize)>;

/// Whether an arrangement is an odd number of swaps
fn odd(placed: &Placed) -> bool {
    let swaps = |i: usize| placed[..i].iter().filter(|before| before.0 > placed[i].0).count();
    (0..placed.len()).map(swaps).sum::<usize>() % 2 == 1
}

/// Ways to fill the places as the state shows them whose turns add up to none: enough of them to have an even and an odd one
/// where there is one. And whether those are all of them. [Claude Opus 5.6, 2026-12-24]
fn arrangements<const K: usize>(pieces: &Pieces<K>, places: &[[usize; K]], state: &State) -> (Vec<Placed>, bool) {
    const MOST: usize = 24;
    const STEPS: usize = 200_000;
    fn fill<const K: usize>(pieces: &Pieces<K>, shown: &[[u8; K]], placed: &mut Placed, out: &mut [Vec<Placed>; 2], steps: &mut usize) {
        *steps += 1;
        if *steps > STEPS || out.iter().all(|some| some.len() > MOST) {
            return;
        }
        let Some(here) = shown.get(placed.len()) else {
            if placed.iter().map(|p| p.1).sum::<usize>() % K == 0 {
                let some = &mut out[usize::from(odd(placed))];
                // One more than is given back: that there are more is then known
                if some.len() <= MOST {
                    some.push(placed.clone());
                }
            }
            return;
        };
        for piece in (0..pieces.len()).filter(|&piece| placed.iter().all(|p| p.0 != piece)).collect::<Vec<_>>() {
            for o in (0..K).filter(|&o| pieces.fits(piece, o, here)) {
                placed.push((piece, o));
                fill(pieces, shown, placed, out, steps);
                placed.pop();
            }
        }
    }
    let shown: Vec<[u8; K]> = places.iter().map(|place| place.map(|sticker| state[sticker])).collect();
    let mut out = [Vec::new(), Vec::new()];
    let mut steps = 0;
    fill(pieces, &shown, &mut Vec::new(), &mut out, &mut steps);
    let all = steps <= STEPS && out.iter().all(|some| some.len() <= MOST);
    out.iter_mut().for_each(|some| some.truncate(MOST));
    let [even, odd] = out;
    (even.into_iter().chain(odd).collect(), all)
}
