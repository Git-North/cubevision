//! Working out a cube nobody knows the start of, from its sides as the camera shows them one after the other.
//!
//! What: `Scan` adds up what was read of each side, and `solve` finds the cube that explains it best among those that can
//! exist: every corner and edge once, twists, flips and swaps adding up. Why: the tracker (`live`) only follows turns from
//! a state it is told, so a cube that was mixed before it was shown was wrong from the first frame. Why among possible
//! cubes only: one sticker misread gives no possible cube, so the others put it right. [Claude Opus 5.6, 2026-12-24]

use std::sync::Arc;

use crate::kind::{CORNERS, EDGES, Kind, Pieces};
use crate::naming::{Board, Named, Votes, names};
use crate::reading::{FaceReading, State};
use crate::state::{ROT, source};

/// The colour number of a sticker not seen yet (cube-view's `ANY`)
pub const UNSEEN: u8 = 6;
/// Readings of a side that count at most: frames in a row see the same picture and repeat its mistakes
const MOST: f64 = 8.0;
/// Readings the word on a side's rotation counts for at most. Why nearly as many: two cubes can differ in nothing but how a
/// side lies, above all with stickers of their own, and with 2 to 5 those were never told apart
const MOST_TURN: f64 = 7.0;
/// Readings a side needs before it counts as seen. Why not 2: a cube tumbled at 720 degrees a second is then worked out in 0.9 s, not
/// 1.2, but of 2000 with a side misread for a moment one was wrong, and none with 3. [Claude Opus 5.6, 2026-12-26]
const ENOUGH: f64 = 3.0;
/// The colour each is most easily taken for in a warm, dim or glaring light: white and yellow, red and orange, green and blue
/// (U R F D L B)
const LIKE: [usize; 6] = [3, 4, 5, 0, 1, 2];
/// Stickers of a side that differ from what was read before for it to be another picture
const OTHER: f64 = 2.0;
/// Readings in a row of another picture before a turn is looked for that explains it
const OTHER_FOR: u32 = 4;
/// Stickers a turn may leave unexplained on all the sides in sight, and how many it must explain
const LEFT_OVER: f64 = 1.0;
const EXPLAINS: f64 = 3.0;
/// Readings in a row of another picture that no turn explains before it takes the place of the side's old one. Why so many: a
/// finger, a glare or a misreading is often over sooner
const REPLACE: u32 = 12;
/// What the sides out of sight are still worth each time that happens. Why not nothing, as before: one side misread at first
/// made all the others be forgotten, over and over. Why less: it may be another cube, and then they go in two steps
const FADE: f64 = 0.5;
/// How much better a reading must fit in another rotation than the one told to be laid that way (log-likelihood): about two
/// stickers' worth
const CLEARLY: f64 = 5.0;
/// How much likelier the reader's best word on a side's rotation must be than its next for the side's stickers to be carried
/// along by a turn (log-likelihood): which of them lie in the turned layer depends on it
const TOLD: f64 = 1.0;
/// Ways to turn the six sides that are searched in full at most. Why a limit: with poor readings many are as good, no answer
/// would be sure, and the frames wait
const TRIES: usize = 24;
/// As many for the cube shown while it is being read, which need not be sure
const SHOWN_TRIES: usize = 4;
/// How much better than any other cube the answer must be (log-likelihood). Why this much: at 12, two stickers misread the
/// same way for a whole view gave a wrong cube 5 times in 600 simulated ones (`tests/scan.rs`), at 20 and more never
pub const SURE: f64 = 24.0;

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
}

/// One side as a frame shows it, in logarithms
type Cells = [Option<[f64; 6]>; 9];

/// The likeliest of four rotations, the first of equals
fn highest(turn: &[f64; 4]) -> usize {
    (1..4).fold(0, |best, r| if turn[r] > turn[best] { r } else { best })
}

/// The cell that shows a sticker of a side turned by `r`
fn at(r: usize, sticker: usize) -> usize {
    (0..9).find(|&i| ROT[r][i] == sticker).unwrap_or(sticker)
}

/// The likeliest of six colours
fn likeliest(p: &[f64; 6]) -> u8 {
    (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
}

impl Side {
    /// How the reading lies on what was read before: the rotation that fits best, and the stickers that differ then
    /// (half a one where the two colours are alike). Why half: one
    /// side of the cube is often lit unlike the others, and turned about, it reads otherwise though no layer was turned
    fn compare(&self, reading: &Cells, turn: Option<&[f64; 4]>) -> (usize, f64) {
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
        // As the reader told both, unless another rotation is clearly better. Why: on a side of one colour every rotation fits,
        // and the best was the one that laid a sticker misread now over those misread before: they added up on one sticker
        let as_told = match turn {
            Some(turn) if self.told() => (4 + self.turned() - highest(turn)) % 4,
            _ => 0,
        };
        let best = (0..4).fold(as_told, |best, q| if fit(q) > fit(best) + if best == as_told { CLEARLY } else { 0.0 } { q } else { best });
        (best, differ(best))
    }

    fn add(&mut self, reading: &Cells, turn: Option<[f64; 4]>, q: usize) {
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

    /// Everything known of the side counts less
    fn fade(&mut self) {
        self.logs.iter_mut().flatten().chain(&mut self.cells).chain(&mut self.turn).for_each(|sum| *sum *= FADE);
        self.readings *= FADE;
    }

    /// The stickers as read on average, to compare with another side's
    fn mean(&self) -> Cells {
        std::array::from_fn(|i| (self.cells[i] > 0.0).then(|| self.logs[i].map(|sum| sum / self.cells[i])))
    }

    /// Whether the reader told which way round the side lies
    fn told(&self) -> bool {
        let best = self.turned();
        (0..4).all(|r| r == best || self.turn[best] - self.turn[r] >= TOLD)
    }

    /// The rotation the reader's word speaks for
    fn turned(&self) -> usize {
        highest(&self.turn)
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

/// What: the sides seen so far of a cube turned about as a whole. A layer turned meanwhile takes its stickers along, those out
/// of sight too. [Claude Opus 5.6, 2026-12-24]
#[derive(Clone, Debug, Default)]
pub struct Scan {
    /// The pieces the cube is made of
    kind: Arc<Kind>,
    sides: [Side; 6],
    /// Another picture of a side, read since, and how many times in a row: a turn, or something in the way
    others: [(Side, u32); 6],
    /// What the pictures say of the names of the sides. [Claude Opus 5.6, 2026-12-26]
    votes: Votes,
}

impl Scan {
    pub fn new(kind: Arc<Kind>) -> Self {
        Scan { kind, ..Scan::default() }
    }

    pub fn clear(&mut self) {
        *self = Scan::new(self.kind.clone());
    }

    /// What: a picture's readings with their sides named as the sides seen so far have it (see `naming`), to be given to `update`.
    /// [Claude Opus 5.6, 2026-12-26]
    pub fn named(&mut self, faces: &[FaceReading]) -> Vec<FaceReading> {
        let mut board: Board = [None; 54];
        for (f, side) in self.sides.iter().enumerate().filter(|(_, side)| side.readings > 0.0) {
            for (i, cell) in side.mean().iter().enumerate() {
                board[f * 9 + ROT[side.turned()][i]] = cell.map(|logs| {
                    let p = logs.map(f64::exp);
                    let sum: f64 = p.iter().sum();
                    p.map(|p| p / sum)
                });
            }
        }
        match self.votes.name(faces, &board) {
            Named::So(faces) => faces,
            Named::Anew(way, faces) => {
                self.name_anew(&names()[way].1);
                faces
            }
        }
    }

    /// Whether the pictures agree on which side is which
    pub fn agreed(&self) -> bool {
        self.votes.agreed()
    }

    /// The sides seen so far get other names: `to` tells where each sticker goes
    fn name_anew(&mut self, to: &[usize; 54]) {
        let before = (std::mem::take(&mut self.sides), std::mem::take(&mut self.others));
        for (f, (side, other)) in before.0.into_iter().zip(before.1).enumerate() {
            let name = to[f * 9 + 4] / 9;
            // The cells stay as they were read; only which way round they lie changes
            let lies = |mut side: Side| {
                let told = side.turn;
                for (r, p) in told.iter().enumerate() {
                    let now = (0..4).find(|&now| (0..9).all(|i| ROT[now][i] == to[f * 9 + ROT[r][i]] % 9)).unwrap_or(r);
                    side.turn[now] = *p;
                }
                side
            };
            self.sides[name] = lies(side);
            self.others[name] = (lies(other.0), other.1);
        }
    }

    /// One frame's readings
    pub fn update(&mut self, faces: &[FaceReading]) {
        let mut asked = false;
        for face in faces.iter().cloned().map(FaceReading::sanitized) {
            let ln = |p: f32| f64::from(p).max(1e-6).ln();
            let cells: Cells = face.stickers.map(|cell| cell.map(|p| p.map(ln)));
            let turn = face.rotation.map(|r| r.map(ln));
            let f = face.center as usize;
            let (Some(side), Some((other, times))) = (self.sides.get_mut(f), self.others.get_mut(f)) else { continue };
            let (q, differ) = side.compare(&cells, turn.as_ref());
            if side.readings == 0.0 || differ < OTHER {
                side.add(&cells, turn, q);
                (*other, *times) = Default::default();
                continue;
            }
            let (q, _) = other.compare(&cells, turn.as_ref());
            other.add(&cells, turn, q);
            *times += 1;
            if !side.seen() {
                // Two or three readings that differ among themselves are no picture yet: the latest go on
                *side = std::mem::take(other);
                *times = 0;
                continue;
            }
            asked |= *times >= OTHER_FOR;
        }
        if !asked {
            return;
        }
        if let Some(turned) = self.explained(faces) {
            *self = turned;
            return;
        }
        let late: Vec<usize> = (0..6).filter(|&f| self.others[f].1 >= REPLACE).collect();
        if late.is_empty() {
            return;
        }
        let in_sight = |f: usize| faces.iter().any(|face| face.center as usize == f);
        for f in 0..6 {
            if late.contains(&f) {
                self.sides[f] = std::mem::take(&mut self.others[f]).0;
            } else if !in_sight(f) {
                self.sides[f].fade();
            }
        }
    }

    /// What: the scan after the one turn that explains what the sides in sight show now; None: no turn does, or two do. Why
    /// every side in sight is asked: a turn changes a line of three on two of them or more, and a side misread by itself was
    /// at times taken for a turn nobody made. [Claude Opus 5.6, 2026-12-24]
    fn explained(&self, faces: &[FaceReading]) -> Option<Scan> {
        let now: Vec<(usize, Cells, [f64; 4])> = faces
            .iter()
            .map(|face| face.center as usize)
            .filter(|&f| self.sides[f].seen())
            .map(|f| (f, if self.others[f].1 > 0 { &self.others[f].0 } else { &self.sides[f] }))
            .map(|(f, side)| (f, side.mean(), side.turn))
            .collect();
        let differ = |scan: &Scan| now.iter().map(|(f, cells, turn)| scan.sides[*f].compare(cells, Some(turn)).1).sum::<f64>();
        let mut turns: Vec<(f64, Scan)> = (0..18).map(|mv| self.turned(mv)).map(|after| (differ(&after), after)).collect();
        turns.sort_by(|a, b| a.0.total_cmp(&b.0));
        let ((best, next), before) = ((turns[0].0, turns[1].0), differ(self));
        let sure = now.len() > 1 && best <= LEFT_OVER && next - best >= 1.0 && before - best >= EXPLAINS;
        sure.then(|| turns.swap_remove(0).1)
    }

    /// The scan after one of the 18 moves: every sticker read goes where the turn takes it. A side whose rotation was never
    /// told is forgotten, as nobody knows which of its stickers went along
    pub fn turned(&self, mv: usize) -> Scan {
        let mut out = Scan { votes: self.votes.clone(), ..Scan::new(self.kind.clone()) };
        // Each side's cells as the cube has them
        let placed: Vec<Option<(Side, [usize; 9])>> = self
            .sides
            .iter()
            .map(|side| (side.seen() && side.told()).then(|| (side.clone(), std::array::from_fn(|s| at(side.turned(), s)))))
            .collect();
        for (f, side) in out.sides.iter_mut().enumerate() {
            let Some((own, _)) = &placed[f] else { continue };
            side.readings = own.readings;
            // The cells lie as the cube has them now, as surely as the reader told
            let turned = own.turned();
            side.turn = std::array::from_fn(|k| own.turn[(k + turned) % 4]);
            for s in 0..9 {
                let from = source(mv)[f * 9 + s] as usize;
                if let Some((side_from, cell)) = &placed[from / 9] {
                    let cell = cell[from % 9];
                    (side.logs[s], side.cells[s]) = (side_from.logs[cell], side_from.cells[cell]);
                }
            }
        }
        out
    }

    /// Sides seen well enough
    pub fn seen(&self) -> usize {
        self.sides.iter().filter(|side| side.seen()).count()
    }

    /// The sides not seen well enough yet. [Claude Opus 5.6, 2026-12-26]
    pub fn unseen(&self) -> Vec<u8> {
        (0..6).filter(|&f| !self.sides[f as usize].seen()).collect()
    }

    /// What: what to show of a cube not known yet: the stickers seen, as the likeliest possible cube has them, and those that
    /// follow from them. `last`: how the cube was when it last was known, for the rest. Why not as read: eleven red stickers
    /// were shown, on a cube that has nine. [Claude Opus 5.6, 2026-12-24]
    pub fn completed(&self, last: Option<&State>) -> State {
        let read = self.colours();
        let Some((_, guess, _)) = self.search(last, SHOWN_TRIES) else { return read };
        if last.is_some() {
            return guess;
        }
        deduced(&std::array::from_fn(|i| if read[i] == UNSEEN { UNSEEN } else { guess[i] }), &self.kind)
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
        self.share(state, 0.0)
    }

    /// The same, one taken for the colour most like it counting half. Why: a lamp makes white look yellow on all sides, and that says
    /// little against a cube that was followed until now. [Claude Opus 5.6, 2026-12-26]
    pub fn fit_in_any_light(&self, state: &State) -> Option<f64> {
        self.share(state, 0.5)
    }

    fn share(&self, state: &State, alike: f64) -> Option<f64> {
        if self.seen() < 2 {
            return None;
        }
        let (mut right, mut all) = (0.0, 0);
        for (f, side) in self.sides.iter().enumerate().filter(|(_, side)| side.seen()) {
            let cells: Vec<usize> = (0..9).filter(|&i| i != 4 && side.cells[i] > 0.0).collect();
            let one = |has: u8, read: u8| match () {
                () if has == read => 1.0,
                () if LIKE.get(usize::from(has)) == Some(&usize::from(read)) => alike,
                () => 0.0,
            };
            let as_read = |r: usize| cells.iter().map(|&i| one(state[f * 9 + ROT[r][i]], likeliest(&side.logs[i]))).sum::<f64>();
            right += (0..4).map(as_read).fold(0.0, f64::max);
            all += cells.len();
        }
        (all > 0).then(|| right / f64::from(all as u32))
    }

    /// The possible cube that explains the sides best; None: too few sides seen, or too many cubes explain them
    pub fn solve(&self) -> Option<Found> {
        if self.seen() < 4 {
            return None;
        }
        let (score, state, second) = self.search(None, TRIES)?;
        Some(Found { margin: (score - second).min(2.0 * SURE), agreement: self.fit(&state)?, state })
    }

    /// The likeliest possible cube, how likely it is, and the next one (log-likelihood). `last`: what a sticker not seen is
    /// rather than another colour, by a little
    fn search(&self, last: Option<&State>, most_tries: usize) -> Option<(f64, State, f64)> {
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
        let hint = |sticker: usize, colour: u8| {
            let seen = self.sides[sticker / 9].seen();
            last.map_or(0.0, |last| if !seen && last[sticker] == colour { 0.5 } else { 0.0 })
        };
        let corners: Vec<Vec<Gains<3>>> = CORNERS.iter().map(|slot| gains(slot, &self.kind.corners, &logs, &hint)).collect();
        let edges: Vec<Vec<Gains<2>>> = EDGES.iter().map(|slot| gains(slot, &self.kind.edges, &logs, &hint)).collect();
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
        let mut tries = 0;
        for (most, turns) in &ways {
            // Nothing left can come nearer than the second, or near enough to matter
            if *most <= second.max(best.as_ref().map_or(f64::NEG_INFINITY, |b| b.0 - 2.0 * SURE)) {
                break;
            }
            let own: f64 = (0..6).map(|f| self.sides[f].turn[turns[f]]).sum();
            let corner: Vec<&Gains<3>> = CORNERS.iter().zip(&corners).map(|(slot, g)| &g[way_of(slot, turns)]).collect();
            let edge: Vec<&Gains<2>> = EDGES.iter().zip(&edges).map(|(slot, g)| &g[way_of(slot, turns)]).collect();
            // The same cube again: a side of one colour looks alike in all its rotations, and a cube nearly solved has hundreds
            // of such ways. Any other cube found this way has two places or more without their best piece
            let likely = state_from(&self.kind, &corner.iter().map(|g| g.top).collect(), &edge.iter().map(|g| g.top).collect());
            if best.as_ref().is_some_and(|(_, known)| *known == likely) {
                let mut gaps: Vec<f64> = corner.iter().map(|g| g.gap).chain(edge.iter().map(|g| g.gap)).collect();
                gaps.sort_by(f64::total_cmp);
                second = second.max(most - gaps[0] - gaps[1]);
                continue;
            }
            // The best piece in every place is mostly no possible cube: what it must lose at least to become one is often enough
            // to pass this way over
            let bound = most - short_of_possible(&corner, &self.kind.corners) - short_of_possible(&edge, &self.kind.edges);
            if bound <= second.max(best.as_ref().map_or(f64::NEG_INFINITY, |b| b.0 - 2.0 * SURE)) {
                continue;
            }
            tries += 1;
            if tries > most_tries {
                // Not all tried: those left may be as good as their bound, and the margin must allow for that
                second = second.max(*most);
                break;
            }
            let (corner, edge) = (assign(&corner, &self.kind.corners), assign(&edge, &self.kind.edges));
            for (parity, some) in corner.iter().enumerate() {
                // With two pieces that look alike, one swap more or less shows on nobody's cube
                let swapped = self.kind.corners.twin.iter().chain(&self.kind.edges.twin).any(Option::is_some);
                let edges = edge.iter().enumerate().filter(|(other, _)| swapped || *other == parity).flat_map(|(_, some)| some);
                for (a, places) in some {
                    for (b, sides) in edges.clone() {
                        let (total, state) = (own + a + b, state_from(&self.kind, places, sides));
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
        best.map(|(score, state)| (score, state, second))
    }
}

/// How well each piece explains a place, in each of its orientations, for one way its sides are turned
struct Gains<const K: usize> {
    /// [piece][orientation]
    of: Vec<[f64; K]>,
    most: f64,
    /// The piece and orientation that explain it best, and by how much
    top: (usize, usize),
    gap: f64,
}

/// Which of the 4^K ways a place's own sides are turned in, given how all six are
fn way_of<const K: usize>(slot: &[usize; K], turns: &[usize; 6]) -> usize {
    slot.iter().fold(0, |way, &sticker| way * 4 + turns[sticker / 9])
}

fn gains<const K: usize>(
    slot: &[usize; K],
    pieces: &Pieces<K>,
    logs: &[[[[f64; 6]; 9]; 4]],
    hint: &impl Fn(usize, u8) -> f64,
) -> Vec<Gains<K>> {
    (0..4usize.pow(K as u32))
        .map(|way| {
            let turned = |k: usize| way >> (2 * (K - 1 - k)) & 3;
            let of: Vec<[f64; K]> = pieces
                .colours
                .iter()
                .map(|piece| {
                    std::array::from_fn(|o| {
                        let one = |k: usize| {
                            let colour = piece[(k + o) % K];
                            logs[slot[k] / 9][turned(k)][slot[k] % 9][colour as usize] + hint(slot[k], colour)
                        };
                        (0..K).map(one).sum()
                    })
                })
                .collect();
            let (mut most, mut next, mut top) = (f64::NEG_INFINITY, f64::NEG_INFINITY, (0, 0));
            for (piece, gain) in of.iter().enumerate() {
                for (o, &gain) in gain.iter().enumerate() {
                    if gain > most {
                        (next, most, top) = (most, gain, (piece, o));
                    } else {
                        next = next.max(gain);
                    }
                }
            }
            Gains { of, most, top, gap: most - next }
        })
        .collect()
}

/// What: the least that the best piece in every place has to give up to be a possible set of corners, or of edges: a piece
/// chosen for several places can stay in one, and the orientations must add up to none. [Claude Opus 5.6, 2026-12-24]
fn short_of_possible<const K: usize>(gains: &[&Gains<K>], pieces: &Pieces<K>) -> f64 {
    // Of pieces that look alike the first is always the best one named: nothing is told by that
    if pieces.twin.iter().any(Option::is_some) || pieces.any_plain() {
        return 0.0;
    }
    let mut lost = 0.0;
    for piece in 0..gains.len() {
        let mut gaps: Vec<f64> = gains.iter().filter(|g| g.top.0 == piece).map(|g| g.gap).collect();
        gaps.sort_by(f64::total_cmp);
        gaps.pop();
        lost += gaps.iter().sum::<f64>();
    }
    if lost == 0.0 && gains.iter().map(|g| g.top.1).sum::<usize>() % K != 0 {
        lost = gains.iter().map(|g| g.gap).fold(f64::INFINITY, f64::min);
    }
    lost
}

/// A piece and its orientation for each place
type Places = Vec<(usize, usize)>;

/// What: the two best ways to give every place its own piece, for an even and an odd number of swaps, the orientations
/// adding up to none. How: place after place, over the sets of pieces already used. [Claude Opus 5.6, 2026-12-24]
fn assign<const K: usize>(gains: &[&Gains<K>], pieces: &Pieces<K>) -> [Vec<(f64, Places)>; 2] {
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
                    for piece in
                        (0..n).filter(|&piece| used >> piece & 1 == 0 && pieces.twin[piece].is_none_or(|twin| used >> twin & 1 == 1))
                    {
                        // Pieces used already that come after this one: each is a swap
                        let swaps = (used >> piece).count_ones() as usize;
                        for (orientation, more) in gain[piece].iter().enumerate().take(if pieces.plain[piece] { 1 } else { K }) {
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
        // A piece of one colour may be twisted any way, so the others need not add up
        let twists = if pieces.any_plain() { K } else { 1 };
        let mut ends: Vec<Step> = (0..twists).flat_map(|twist| table[at((1 << n) - 1, twist, parity)]).collect();
        ends.sort_by(|a, b| b.score.total_cmp(&a.score));
        ends.iter()
            .take(2)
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

fn state_from(kind: &Kind, corners: &Places, edges: &Places) -> State {
    let mut state: State = kind.look;
    for (slot, &(piece, o)) in CORNERS.iter().zip(corners) {
        (0..3).for_each(|k| state[slot[k]] = kind.corners.colours[piece][(k + o) % 3]);
    }
    for (slot, &(piece, o)) in EDGES.iter().zip(edges) {
        (0..2).for_each(|k| state[slot[k]] = kind.edges.colours[piece][(k + o) % 2]);
    }
    state
}

/// What: `colours` with every sticker filled in that can only have one colour, by the pieces a cube has: each once, their
/// twists, flips and swaps adding up. Unchanged when no possible cube has them (a sticker was misread). Why: from four or five
/// sides the rest of a cube often follows, and it stayed grey until the camera had seen it. How: all ways to fill the places
/// are walked from both ends, over the sets of pieces used, so nothing is guessed. [Claude Opus 5.6, 2026-12-24]
pub fn deduced(colours: &State, kind: &Kind) -> State {
    let (corners, edges) = (possible(&CORNERS, &kind.corners, colours), possible(&EDGES, &kind.edges, colours));
    // Corners and edges are swapped an even number of times together
    let both: [bool; 2] = std::array::from_fn(|parity| corners.any[parity] && edges.any[parity]);
    let mut out = *colours;
    let mut fill = |sticker: usize, may: [u8; 2]| {
        let may = (0..2).filter(|&parity| both[parity]).fold(0, |all, parity| all | may[parity]);
        if out[sticker] == UNSEEN && may.count_ones() == 1 {
            out[sticker] = may.trailing_zeros() as u8;
        }
    };
    CORNERS.iter().flatten().zip(corners.stickers.iter().flatten()).for_each(|(&sticker, &may)| fill(sticker, may));
    EDGES.iter().flatten().zip(edges.stickers.iter().flatten()).for_each(|(&sticker, &may)| fill(sticker, may));
    if both != [false; 2] {
        // The middles never move
        (0..6).for_each(|f| out[f * 9 + 4] = kind.look[f * 9 + 4]);
    }
    out
}

/// Whether some cube of this kind that turns lead to has these colours, `UNSEEN` standing for any. [Claude Opus 5.6, 2026-12-24]
pub fn can_exist(colours: &State, kind: &Kind) -> bool {
    if (0..6).any(|f| colours[f * 9 + 4] != UNSEEN && colours[f * 9 + 4] != kind.look[f * 9 + 4]) {
        return false;
    }
    let (corners, edges) = (possible(&CORNERS, &kind.corners, colours), possible(&EDGES, &kind.edges, colours));
    (0..2).any(|parity| corners.any[parity] && edges.any[parity])
}

/// The colours each sticker can have, a bit each, for an even and an odd number of swaps
struct Possible<const K: usize> {
    stickers: Vec<[[u8; 2]; K]>,
    any: [bool; 2],
}

fn possible<const K: usize>(places: &[[usize; K]], pieces: &Pieces<K>, colours: &State) -> Possible<K> {
    let n = places.len();
    // The pieces and orientations that agree with what was seen of each place
    let fits: Vec<Vec<(usize, usize)>> = places
        .iter()
        .map(|slot| {
            let agrees = |&(piece, o): &(usize, usize)| {
                (0..K).all(|k| colours[slot[k]] == UNSEEN || colours[slot[k]] == pieces.colours[piece][(k + o) % K])
            };
            (0..n).flat_map(|piece| (0..K).map(move |o| (piece, o))).filter(agrees).collect()
        })
        .collect();
    // A set of pieces used, the twist so far and the parity so far, as a bit in `sets[used]`
    let bit = |twist: usize, parity: usize| 1u8 << (twist * 2 + parity);
    let steps = |used: usize, slot: usize| {
        fits[slot].iter().filter(move |(piece, _)| used >> piece & 1 == 0).map(move |&(piece, o)| {
            // Pieces used already that come after this one: each is a swap
            (piece, o, used | 1 << piece, (used >> piece).count_ones() as usize % 2)
        })
    };
    let moved = |bits: u8, o: usize, swap: usize| {
        let all = (0..K).flat_map(|twist| (0..2).map(move |parity| (twist, parity)));
        all.filter(|&(twist, parity)| bits & bit(twist, parity) != 0)
            .fold(0, |out, (twist, parity)| out | bit((twist + o) % K, (parity + swap) % 2))
    };
    let full = (1usize << n) - 1;
    let mut from_start = vec![0u8; full + 1];
    from_start[0] = bit(0, 0);
    for used in 0..full {
        if from_start[used] != 0 {
            for (_, o, next, swap) in steps(used, used.count_ones() as usize) {
                from_start[next] |= moved(from_start[used], o, swap);
            }
        }
    }
    // What must still be added to end with no twist, and with this parity
    let ends: [Vec<u8>; 2] = std::array::from_fn(|end| {
        let mut to_end = vec![0u8; full + 1];
        to_end[full] = bit(0, end);
        for used in (0..full).rev() {
            to_end[used] =
                steps(used, used.count_ones() as usize).fold(0, |bits, (_, o, next, swap)| bits | moved(to_end[next], (K - o) % K, swap));
        }
        to_end
    });
    let mut out = Possible { stickers: vec![[[0; 2]; K]; n], any: std::array::from_fn(|end| from_start[full] & bit(0, end) != 0) };
    for used in (0..full).filter(|&used| from_start[used] != 0) {
        let slot = used.count_ones() as usize;
        for (piece, o, next, swap) in steps(used, slot) {
            let here = moved(from_start[used], o, swap);
            for (end, to_end) in ends.iter().enumerate() {
                if here & to_end[next] != 0 {
                    (0..K).for_each(|k| out.stickers[slot][k][end] |= 1 << pieces.colours[piece][(k + o) % K]);
                }
            }
        }
    }
    out
}
