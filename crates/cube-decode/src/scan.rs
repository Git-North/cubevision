//! Working out a cube nobody knows the start of, from its sides as the camera shows them one after the other.
//!
//! What: `Scan` adds up what was read of each side, and `solve` finds the cube that explains it best among those that can
//! exist: every corner and edge once, twists, flips and swaps adding up. Why: the tracker (`live`) only follows turns from
//! a state it is told, so a cube that was mixed before it was shown was wrong from the first frame. Why among possible
//! cubes only: one sticker misread gives no possible cube, so the others put it right. [Claude Opus 5.6, 2026-12-24]

use cube_core::Cube;

use crate::reading::{FaceReading, State};
use crate::state::ROT;

/// The colour number of a sticker not seen yet (cube-view's `ANY`)
pub const UNSEEN: u8 = 6;
/// Readings of a side that count at most: frames in a row see the same picture and repeat its mistakes
const MOST: f64 = 8.0;
/// Readings the word on a side's rotation counts for at most. Why fewer: the reader slips by a quarter turn for many
/// frames on end, and the stickers must be able to outweigh that
const MOST_TURN: f64 = 2.0;
/// Readings a side needs before it counts as seen
const ENOUGH: f64 = 3.0;
/// The colour each is most easily taken for in a warm, dim or glaring light: white and yellow, red and orange, green and blue
/// (U R F D L B)
const LIKE: [usize; 6] = [3, 4, 5, 0, 1, 2];
/// Stickers of a side that differ from what was read before for it to be another picture, and readings in a row it takes:
/// a layer was turned, and every side read before may be out of date
const OTHER: f64 = 2.0;
const OTHER_FOR: u32 = 4;
/// Ways to turn the six sides that are tried at most. Why a limit: with poor readings many are as good, no answer would be
/// sure, and the frames wait
const TRIES: usize = 24;
/// How much better than any other cube the answer must be (log-likelihood). Why this much: at 12, two stickers misread the
/// same way for a whole view gave a wrong cube 5 times in 600 simulated ones (`tests/scan.rs`), at 20 and more never
pub const SURE: f64 = 24.0;

/// Stickers of each corner, clockwise from the one on the top or the bottom, and of each edge
const CORNERS: [[usize; 3]; 8] =
    [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EDGES: [[usize; 2]; 12] =
    [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];

/// What was read of one side, its cells as first read
#[derive(Clone, Debug, Default)]
struct Side {
    /// Log-probability of each colour, added up
    logs: [[f64; 6]; 9],
    /// Readings behind each cell, and behind the side
    cells: [f64; 9],
    readings: f64,
    /// Log-probability that the cells lie turned by each rotation (`ROT`)
    turn: [f64; 4],
    /// Readings in a row that show something else
    other: u32,
}

/// The likeliest of six colours
fn likeliest(p: &[f64; 6]) -> u8 {
    (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
}

impl Side {
    /// How the reading lies on what was read before: the rotation that fits best, and the stickers that differ then
    /// (half a one where the two colours are alike). Why half: one
    /// side of the cube is often lit unlike the others, and turned about, it reads otherwise though no layer was turned
    fn compare(&self, reading: &[Option<[f64; 6]>; 9]) -> (usize, f64) {
        let differ = |q: usize| {
            let pairs = (0..9).filter(|&i| i != 4 && self.cells[i] > 0.0).filter_map(|i| Some((i, reading[ROT[q][i]].as_ref()?)));
            pairs
                .map(|(i, p)| match (likeliest(p) as usize, likeliest(&self.logs[i]) as usize) {
                    (now, before) if now == before => 0.0,
                    (now, before) if LIKE[now] == before => 0.5,
                    _ => 1.0,
                })
                .sum::<f64>()
        };
        let fit = |q: usize| -> f64 {
            let pairs = (0..9).filter(|&i| i != 4 && self.cells[i] > 0.0).filter_map(|i| Some((i, reading[ROT[q][i]].as_ref()?)));
            pairs.map(|(i, p)| (0..6).map(|c| p[c].exp() * self.logs[i][c] / self.cells[i]).sum::<f64>()).sum()
        };
        // The first of equals: a side of one colour stays as it came
        let best = (1..4).fold(0, |best, q| if fit(q) > fit(best) + 1e-9 { q } else { best });
        (best, differ(best))
    }

    fn add(&mut self, reading: &[Option<[f64; 6]>; 9], turn: Option<[f64; 4]>, q: usize) {
        for i in 0..9 {
            let Some(p) = &reading[ROT[q][i]] else { continue };
            // Old readings fade, so that the sum never passes MOST readings
            self.logs[i].iter_mut().zip(p).for_each(|(sum, p)| *sum = *sum * (1.0 - 1.0 / MOST) + p);
            self.cells[i] = self.cells[i] * (1.0 - 1.0 / MOST) + 1.0;
        }
        self.readings = self.readings * (1.0 - 1.0 / MOST) + 1.0;
        if let Some(turn) = turn {
            // Cell i here is cell ROT[q][i] of the reading, and that is sticker ROT[r][..] of the side: r + q quarter turns
            for (r, p) in turn.iter().enumerate() {
                self.turn[(r + q) % 4] = self.turn[(r + q) % 4] * (1.0 - 1.0 / MOST_TURN) + p;
            }
        }
    }

    fn seen(&self) -> bool {
        self.readings >= ENOUGH
    }

    /// The rotation the reader's word speaks for
    fn turned(&self) -> usize {
        (1..4).fold(0, |best, r| if self.turn[r] > self.turn[best] { r } else { best })
    }
}

/// A cube worked out
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub state: State,
    /// How much better it explains what was read than any other possible cube (log-likelihood)
    pub margin: f64,
    /// Share of the stickers read that are as it has them
    pub agreement: f64,
}

/// What: the sides seen so far of a cube held still in itself: turned about as a whole, no layer turned
#[derive(Clone, Debug, Default)]
pub struct Scan {
    sides: [Side; 6],
}

impl Scan {
    pub fn clear(&mut self) {
        *self = Scan::default();
    }

    /// One frame's readings. False when they show that a layer was turned: the sides read before are forgotten
    pub fn update(&mut self, faces: &[FaceReading]) -> bool {
        let mut same = true;
        for face in faces.iter().cloned().map(FaceReading::sanitized) {
            let ln = |p: f32| f64::from(p).max(1e-6).ln();
            let cells = face.stickers.map(|cell| cell.map(|p| p.map(ln)));
            let turn = face.rotation.map(|r| r.map(ln));
            let Some(side) = self.sides.get_mut(face.center as usize) else { continue };
            let (mut q, differ) = side.compare(&cells);
            if side.readings > 0.0 && differ >= OTHER {
                side.other += 1;
                if side.other < OTHER_FOR {
                    continue;
                }
                same = false;
                self.clear();
                q = 0;
            }
            let side = &mut self.sides[face.center as usize];
            side.other = 0;
            side.add(&cells, turn, q);
        }
        same
    }

    /// Sides seen well enough
    pub fn seen(&self) -> usize {
        self.sides.iter().filter(|side| side.seen()).count()
    }

    /// The stickers as read so far, `UNSEEN` for the others: what to show before the cube is known
    pub fn colours(&self) -> State {
        let mut out = [UNSEEN; 54];
        for (f, side) in self.sides.iter().enumerate().filter(|(_, side)| side.seen()) {
            let r = side.turned();
            for i in (0..9).filter(|&i| side.cells[i] > 0.0) {
                out[f * 9 + ROT[r][i]] = likeliest(&side.logs[i]);
            }
            out[f * 9 + 4] = f as u8;
        }
        out
    }

    /// Share of the stickers seen that a state has as they were read, each side turned as it fits best; None: too little seen
    pub fn fit(&self, state: &State) -> Option<f64> {
        if self.seen() < 2 {
            return None;
        }
        let (mut right, mut all) = (0, 0);
        for (f, side) in self.sides.iter().enumerate().filter(|(_, side)| side.seen()) {
            let cells: Vec<usize> = (0..9).filter(|&i| i != 4 && side.cells[i] > 0.0).collect();
            let as_read = |r: usize| cells.iter().filter(|&&i| state[f * 9 + ROT[r][i]] == likeliest(&side.logs[i])).count();
            right += (0..4).map(as_read).max().unwrap_or(0);
            all += cells.len();
        }
        (all > 0).then(|| f64::from(right as u32) / f64::from(all as u32))
    }

    /// The possible cube that explains the sides best; None: too few sides seen, or too many cubes explain them
    pub fn solve(&self) -> Option<Found> {
        if self.seen() < 5 {
            return None;
        }
        // Each side's stickers in its four rotations: [side][rotation][sticker][colour]
        let logs: Vec<[[[f64; 6]; 9]; 4]> = self
            .sides
            .iter()
            .map(|side| {
                std::array::from_fn(|r| {
                    let mut placed = [[0.0; 6]; 9];
                    if side.seen() {
                        (0..9).for_each(|i| placed[ROT[r][i]] = side.logs[i]);
                    }
                    placed
                })
            })
            .collect();
        let corners: Vec<Vec<Gains<3>>> = CORNERS.iter().map(|slot| gains(slot, &CORNERS, &logs)).collect();
        let edges: Vec<Vec<Gains<2>>> = EDGES.iter().map(|slot| gains(slot, &EDGES, &logs)).collect();
        // The ways to turn the sides, the most promising first: none can do better than its best piece in every place
        let mut ways: Vec<(f64, [usize; 6])> = (0..4096usize)
            .map(|way| std::array::from_fn(|f| way >> (2 * f) & 3))
            .filter(|turns: &[usize; 6]| (0..6).all(|f| self.sides[f].seen() || turns[f] == 0))
            .map(|turns| {
                let own: f64 = (0..6).map(|f| self.sides[f].turn[turns[f]]).sum();
                let corner: f64 = CORNERS.iter().zip(&corners).map(|(slot, g)| g[way_of(slot, &turns)].most).sum();
                let edge: f64 = EDGES.iter().zip(&edges).map(|(slot, g)| g[way_of(slot, &turns)].most).sum();
                (own + corner + edge, turns)
            })
            .collect();
        ways.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut best: Option<(f64, State)> = None;
        let mut second = f64::NEG_INFINITY;
        for (n, (most, turns)) in ways.iter().enumerate() {
            // Nothing left can come nearer than the second, or near enough to matter
            if *most <= second.max(best.as_ref().map_or(f64::NEG_INFINITY, |b| b.0 - 2.0 * SURE)) {
                break;
            }
            if n >= TRIES {
                return None;
            }
            let own: f64 = (0..6).map(|f| self.sides[f].turn[turns[f]]).sum();
            let corner: Vec<&Gains<3>> = CORNERS.iter().zip(&corners).map(|(slot, g)| &g[way_of(slot, turns)]).collect();
            let edge: Vec<&Gains<2>> = EDGES.iter().zip(&edges).map(|(slot, g)| &g[way_of(slot, turns)]).collect();
            let (corner, edge) = (assign(&corner), assign(&edge));
            for (parity, some) in corner.iter().enumerate() {
                for (a, places) in some {
                    for (b, sides) in &edge[parity] {
                        let (total, state) = (own + a + b, state_from(places, sides));
                        match &mut best {
                            Some((score, known)) if *known == state => *score = score.max(total),
                            Some((score, known)) if total > *score => {
                                second = *score;
                                (*score, *known) = (total, state);
                            }
                            Some(_) => second = second.max(total),
                            None => best = Some((total, state)),
                        }
                    }
                }
            }
        }
        let (score, state) = best?;
        Some(Found { margin: (score - second).min(2.0 * SURE), agreement: self.fit(&state)?, state })
    }
}

/// How well each piece explains a place, in each of its orientations, for one way its sides are turned
struct Gains<const K: usize> {
    /// [piece][orientation]
    of: Vec<[f64; K]>,
    most: f64,
}

/// Which of the 4^K ways a place's own sides are turned in, given how all six are
fn way_of<const K: usize>(slot: &[usize; K], turns: &[usize; 6]) -> usize {
    slot.iter().fold(0, |way, &sticker| way * 4 + turns[sticker / 9])
}

fn gains<const K: usize>(slot: &[usize; K], pieces: &[[usize; K]], logs: &[[[[f64; 6]; 9]; 4]]) -> Vec<Gains<K>> {
    (0..4usize.pow(K as u32))
        .map(|way| {
            let turned = |k: usize| way >> (2 * (K - 1 - k)) & 3;
            let of: Vec<[f64; K]> = pieces
                .iter()
                .map(|piece| {
                    std::array::from_fn(|o| (0..K).map(|k| logs[slot[k] / 9][turned(k)][slot[k] % 9][piece[(k + o) % K] / 9]).sum())
                })
                .collect();
            let most = of.iter().flatten().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            Gains { of, most }
        })
        .collect()
}

/// A piece and its orientation for each place
type Places = Vec<(usize, usize)>;

/// What: the two best ways to give every place its own piece, for an even and an odd number of swaps, the orientations
/// adding up to none. How: place after place, over the sets of pieces already used. [Claude Opus 5.6, 2026-12-24]
fn assign<const K: usize>(gains: &[&Gains<K>]) -> [Vec<(f64, Places)>; 2] {
    #[derive(Clone, Copy)]
    struct Step {
        score: f64,
        /// The step before: its place in the table, and which of its two
        from: (u32, u8),
        piece: u8,
        orientation: u8,
    }
    const NONE: Step = Step { score: f64::NEG_INFINITY, from: (0, 0), piece: 0, orientation: 0 };
    let n = gains.len();
    let at = |used: usize, turned: usize, parity: usize| (used * K + turned) * 2 + parity;
    let mut table = vec![[NONE; 2]; (1 << n) * K * 2];
    table[0][0].score = 0.0;
    for used in 0..(1usize << n) - 1 {
        let gain = &gains[used.count_ones() as usize].of;
        for turned in 0..K {
            for parity in 0..2 {
                let here = at(used, turned, parity);
                for rank in 0..2 {
                    let score = table[here][rank].score;
                    if score == f64::NEG_INFINITY {
                        break;
                    }
                    for piece in (0..n).filter(|piece| used >> piece & 1 == 0) {
                        // Pieces used already that come after this one: each is a swap
                        let swaps = (used >> piece).count_ones() as usize;
                        for (orientation, more) in gain[piece].iter().enumerate() {
                            let there = at(used | 1 << piece, (turned + orientation) % K, (parity + swaps) % 2);
                            let total = score + more;
                            if total <= table[there][1].score {
                                continue;
                            }
                            let step =
                                Step { score: total, from: (here as u32, rank as u8), piece: piece as u8, orientation: orientation as u8 };
                            if total > table[there][0].score {
                                table[there][1] = table[there][0];
                                table[there][0] = step;
                            } else {
                                table[there][1] = step;
                            }
                        }
                    }
                }
            }
        }
    }
    std::array::from_fn(|parity| {
        let ends = table[at((1 << n) - 1, 0, parity)];
        ends.iter()
            .filter(|end| end.score > f64::NEG_INFINITY)
            .map(|end| {
                let (mut places, mut step) = (vec![(0, 0); n], *end);
                for place in places.iter_mut().rev() {
                    *place = (step.piece as usize, step.orientation as usize);
                    step = table[step.from.0 as usize][step.from.1 as usize];
                }
                (end.score, places)
            })
            .collect()
    })
}

fn state_from(corners: &Places, edges: &Places) -> State {
    let mut state: State = std::array::from_fn(|i| (i / 9) as u8);
    for (slot, &(piece, o)) in CORNERS.iter().zip(corners) {
        (0..3).for_each(|k| state[slot[k]] = (CORNERS[piece][(k + o) % 3] / 9) as u8);
    }
    for (slot, &(piece, o)) in EDGES.iter().zip(edges) {
        (0..2).for_each(|k| state[slot[k]] = (EDGES[piece][(k + o) % 2] / 9) as u8);
    }
    state
}

/// What: the cube with these colours, as cube-core keeps it (which sticker sits where); None when a piece is not a cube's.
/// Why: a drawn cube is turned by its stickers, a state only has colours. [Claude Opus 5.6, 2026-12-24]
pub fn cube_of(state: &State) -> Option<Cube> {
    let mut stickers: [u8; 54] = std::array::from_fn(|i| i as u8);
    fn place<const K: usize>(state: &State, pieces: &[[usize; K]], stickers: &mut [u8; 54]) -> Option<()> {
        for slot in pieces {
            let piece = |o: usize| pieces.iter().find(|p| (0..K).all(|k| p[(k + o) % K] / 9 == state[slot[k]] as usize)).map(|p| (p, o));
            let (piece, o) = (0..K).find_map(piece)?;
            (0..K).for_each(|k| stickers[slot[k]] = piece[(k + o) % K] as u8);
        }
        Some(())
    }
    place(state, &CORNERS, &mut stickers)?;
    place(state, &EDGES, &mut stickers)?;
    Some(Cube::from_stickers(stickers))
}
