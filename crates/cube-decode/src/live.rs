//! Following the cube live from the camera, before a solve (ChronoCube's vision/live.ts): which turns are made
//! (LiveTracker) and how far into the scramble they are (ScrambleFollower).
//!
//! The tracker keeps several hypotheses about the cube's state (faces named by their centre colour, so the cube may be
//! held and rotated freely), like the offline search: each frame extends every hypothesis by staying put or by one turn
//! (two after frames where nothing could be read), scores them by how well they explain what the camera reads, and
//! keeps the best. One frame cannot tell some turns apart (a face is read up to a rotation); the next ones can. An
//! optional bonus favours the states that follow the scramble shown: the cuber is turning it.

use std::collections::HashMap;

use cube_core::{Cube, FACES, invert_alg, js_space, parse_move};

use crate::naming::{before, is_half, names};
use crate::orientation::{Mat3, angle_between, mul, nearest_rotation, transpose};
use crate::reading::{FaceReading, Reading, State};
use crate::state::{MOVES, apply_move, hash_of, score, score_turned, scorer, state_of};

/// The live tracker keeps the misreading rate it was tuned with (the video search's was raised to 0.5)
const LIVE_MISREAD: f64 = 0.15;

struct Hypothesis {
    state: State,
    score: f64,
    /// Turns from the start (indices into MOVES, faces named by centre colour)
    moves: Vec<usize>,
    /// How the reader took the cube to be held in the last picture, seen from this state: one of `naming::names`, 0 when rightly
    way: usize,
}

/// A turn added to a sequence, merged with a turn of the same face just before (U U' vanish, U U = U2)
pub fn append_move(moves: &[usize], mv: usize) -> Vec<usize> {
    let mut out = moves.to_vec();
    match moves.last() {
        Some(&last) if last / 3 == mv / 3 => {
            let turns = (last % 3 + 1 + mv % 3 + 1) % 4;
            out.pop();
            if turns != 0 {
                out.push(mv / 3 * 3 + turns - 1);
            }
        }
        _ => out.push(mv),
    }
    out
}

/// What: the same, merged also with a turn of the same face before one of the opposite face, which does not touch it (U D U' = D).
/// Why apart: ChronoCube's tracker does not. F2 B2 F2 B2 is nothing, and was written as four turns. [Claude Opus 5.6, 2026-12-26]
pub fn append_past_opposite(moves: &[usize], mv: usize) -> Vec<usize> {
    match moves {
        [before @ .., same, opposite] if same / 3 == mv / 3 && opposite / 3 % 3 == mv / 3 % 3 => {
            let mut out = append_move(&[before, &[*same]].concat(), mv);
            out.push(*opposite);
            out
        }
        _ => append_move(moves, mv),
    }
}

/// The turns that undo a sequence (in reverse order, each inverted)
pub fn undo_moves(moves: &[usize]) -> Vec<usize> {
    moves.iter().rev().map(|&m| m / 3 * 3 + [2, 1, 0][m % 3]).collect()
}

/// A state's log-likelihood bonus
pub type Bonus = Box<dyn Fn(&State) -> f64 + Send>;
/// States the cube may jump to, each with the turns from the start
pub type Anchors = Box<dyn Fn() -> Vec<(State, Vec<usize>)> + Send>;

pub struct TrackerOptions {
    /// Cost of a turn (log-likelihood)
    pub move_cost: f64,
    /// Hypotheses kept
    pub beam: usize,
    /// Cost of a jump to an anchor (log-likelihood): the frame must explain the state far better than the others
    pub jump_cost: f64,
    /// Log-likelihood bonus of a state, e.g. for following the scramble (once per state reached)
    pub bonus: Option<Bonus>,
    /// States the cube may jump to in one frame, whatever turns lead there, e.g. the next ones of a scramble turned
    /// faster than the camera could follow (the turns given lead from the start)
    pub anchors: Option<Anchors>,
    /// Heed what the reader tells of each face's rotation (`FaceReading::rotation`). ChronoCube's live tracker
    /// does not (false): it reads every face up to a rotation, and tells some turns apart only later.
    pub ordered: bool,
    /// Merge a turn past one of the opposite face (`append_past_opposite`); not in ChronoCube. [Claude Opus 5.6, 2026-12-26]
    pub past_opposite: bool,
    /// Allow for a reader that takes the whole cube for one held another way (`naming`); not in ChronoCube. Why here and not before
    /// the tracker: such a mistake lasts for seconds when one side faces the camera, and a turn made meanwhile fits neither the
    /// names told nor the state before it. Only both together explain the picture. [Claude Opus 5.6, 2026-12-26]
    pub other_holds: bool,
}

/// What it costs to take the cube for held another way than the reader tells (log-likelihood). With nothing told of the hold before:
/// half a turn round, or any other way, less than a turn of a layer, as the reader errs more often than two pictures miss a turn;
/// and for each picture it goes on
const HALF: f64 = 2.0;
const OTHER: f64 = 3.0;
const ON: f64 = 1.0;
/// With the hold followed: a way that does not follow from the one before, and each picture that is not held as told
const JUMP: f64 = 20.0;
const WRONG: f64 = 0.3;
/// How far behind the likeliest way to hold a state another one is still kept, and hypotheses kept then: until the next pictures tell
/// which way is right
const OPEN: f64 = 10.0;
const BEAM: usize = 48;

fn slip(from: usize, to: usize) -> f64 {
    match to {
        0 => 0.0,
        _ if to == from => ON,
        _ if is_half(to) => HALF,
        _ => OTHER,
    }
}

/// Which way follows which, when the hand moves the cube only a little between two pictures
type Carry = [usize; 24];
/// Farthest a hand turns the cube from one picture to the next, degrees, and over a gap, where it may have turned farther than half
/// the way to another hold and come near one again
const HAND: f64 = 32.0;
const HAND_LATER: f64 = 15.0;

/// What: how the reader tells the cube to be held, followed from picture to picture. Why: nobody turns a cube by 90 degrees in a
/// thirtieth of a second. A jump is the reader's mistake, and a side whose stickers turn without one was turned. Of a side alone in
/// sight its stickers can't tell the two apart. Why only pictures in which sides are read: while a layer turns, the reader's hold
/// slides along with it. [Claude Opus 5.6, 2026-12-26]
#[derive(Default)]
struct Hand {
    last: Option<Mat3>,
}

impl Hand {
    /// From the last picture read to this one, `gap` pictures without any between them; None: not known
    fn carry(&mut self, hold: Option<&Mat3>, gap: u32) -> Option<Carry> {
        let now = hold.map(nearest_rotation).filter(|hold| hold.iter().all(|v| v.is_finite()));
        let (last, now) = (std::mem::replace(&mut self.last, now)?, now?);
        // The way by which the two words on the hold differ
        let between = mul(&transpose(&now), &last);
        let off = |way: usize| angle_between(&names()[way].0, &between);
        let way = (0..24).min_by(|&a, &b| off(a).total_cmp(&off(b)))?;
        (off(way) <= if gap == 0 { HAND } else { HAND_LATER }).then(|| std::array::from_fn(|from| before(from, way)))
    }
}

/// Times a sticker must have been read as this colour before, lately, for it to be nothing new; each time counts less later
const BEFORE: f64 = 1.7;
const FADES: f64 = 0.92;
/// Stickers of a side that may stay misread without speaking for a turn. Why so many: with 2 a lamp that spoilt three of a side made
/// the tracker lose the cube. A turn is told by the pictures in which it is new
const ODD: usize = 4;
/// What each of them costs a picture (log-likelihood)
const ODD_COST: f64 = 0.3;

/// What: the colours each sticker was read as lately, by the names the reader gives now. Why: a sticker that a lamp makes look like
/// another colour is misread in every picture. Taken as news each time it outweighed any number of turns, and three were made up to
/// explain two such stickers. A turn is a change. [Claude Opus 5.6, 2026-12-26]
struct Lately([[f64; 6]; 54]);

impl Lately {
    /// The names of now, and which stickers read now are nothing new
    fn see(&mut self, faces: &[FaceReading], carry: Option<Carry>) -> [bool; 54] {
        let before = &self.0;
        self.0 = match carry {
            Some(carry) => std::array::from_fn(|i| before[names()[carry[0]].1[i]]),
            None => [[0.0; 6]; 54],
        };
        let mut known = [false; 54];
        for face in faces {
            for (i, p) in face.stickers.iter().enumerate().filter_map(|(i, p)| Some((i, p.as_ref()?))) {
                let (at, top) = (usize::from(face.center) * 9 + i, likeliest(p));
                known[at] = self.0[at][top] >= BEFORE;
                self.0[at].iter_mut().for_each(|times| *times *= FADES);
                self.0[at][top] += 1.0;
            }
        }
        known
    }
}

fn likeliest(p: &[f32; 6]) -> usize {
    (1..6).fold(0, |best, c| if p[c] > p[best] { c } else { best })
}

/// A sticker read, ready to be compared with many states
struct Cell {
    /// Its place by the names the reader gives (side * 9 + cell)
    at: usize,
    top: usize,
    /// What each colour in its place costs (log-likelihood), and what it costs where the sticker may stay misread
    plain: [f64; 6],
    lenient: [f64; 6],
}

/// What: the sides read, ready to be compared with many states: for each its stickers and what it is worth misread altogether. Why
/// ready: hundreds of states are looked at in 24 ways each picture, and the logarithms are the same for all. `known`: the stickers
/// that were read so before. [Claude Opus 5.6, 2026-12-26]
fn ready(faces: &[FaceReading], known: &[bool; 54]) -> Vec<(Vec<Cell>, f64)> {
    let side = |face: &FaceReading| {
        let seen = face.stickers.iter().enumerate().filter(|(i, _)| *i != 4).filter_map(|(i, p)| Some((i, p.as_ref()?)));
        let cell = |(i, p): (usize, &[f32; 6])| {
            let (at, top) = (usize::from(face.center) * 9 + i, likeliest(p));
            let plain = p.map(|p| f64::from(p).max(1e-6).ln());
            let lenient = plain.map(|one| if known[at] { one.max(plain[top] - ODD_COST) } else { one });
            Cell { at, top, plain, lenient }
        };
        let cells: Vec<Cell> = seen.map(cell).collect();
        let misread = LIVE_MISREAD.ln() + cells.len() as f64 * (1.0f64 / 6.0).ln();
        (cells, misread)
    };
    faces.iter().map(side).collect()
}

/// What: how well a state explains the sides read, each lying as told, the names being those of `to`. As `score`, but the stickers of
/// a side that stay misread cost little. [Claude Opus 5.6, 2026-12-26]
fn explains(state: &State, sides: &[(Vec<Cell>, f64)], to: &[usize; 54], keep: f64) -> f64 {
    let side = |(cells, misread): &(Vec<Cell>, f64)| {
        let (mut plain, mut lenient, mut odd) = (0.0, 0.0, 0);
        for cell in cells {
            let colour = usize::from(state[to[cell.at]]);
            plain += cell.plain[colour];
            lenient += cell.lenient[colour];
            odd += usize::from(cell.top != colour);
        }
        (if odd <= ODD { lenient } else { plain } + keep).max(*misread)
    };
    sides.iter().map(side).sum()
}

impl Default for TrackerOptions {
    fn default() -> Self {
        TrackerOptions {
            move_cost: 4.0,
            beam: 24,
            jump_cost: 12.0,
            bonus: None,
            anchors: None,
            ordered: false,
            past_opposite: false,
            other_holds: false,
        }
    }
}

pub struct LiveTracker {
    beam: Vec<Hypothesis>,
    blind: u32,
    hand: Hand,
    lately: Lately,
    o: TrackerOptions,
}

impl LiveTracker {
    pub fn new(start: State, o: TrackerOptions) -> Self {
        let mut tracker = LiveTracker { beam: Vec::new(), blind: 0, hand: Hand::default(), lately: Lately([[0.0; 6]; 54]), o };
        tracker.reset(start);
        tracker
    }

    /// The cube is in this state now (the cuber says it is solved, a new scramble starts…)
    pub fn reset(&mut self, state: State) {
        self.beam = vec![Hypothesis { state, score: 0.0, moves: Vec::new(), way: 0 }];
        (self.blind, self.hand, self.lately) = (0, Hand::default(), Lately([[0.0; 6]; 54]));
    }

    /// The most likely state
    pub fn state(&self) -> &State {
        &self.beam[0].state
    }

    /// How the reader took the cube to be held in the last picture, if that state is right (`naming::in_way`)
    pub fn way(&self) -> usize {
        self.beam[0].way
    }

    /// The turns that lead to it
    pub fn moves(&self) -> &[usize] {
        &self.beam[0].moves
    }

    /// Lead of the best state over the next one (log-likelihood): how sure the tracker is
    pub fn confidence(&self) -> f64 {
        if self.beam.len() > 1 { self.beam[0].score - self.beam[1].score } else { f64::INFINITY }
    }

    /// The first `k` turns of the likeliest state are settled: the states that do not begin with them are dropped,
    /// and the turns of those left are counted from there on (a later turn of the same face does not merge
    /// into a settled one)
    pub fn commit(&mut self, k: usize) {
        let settled: Vec<usize> = self.beam[0].moves.iter().take(k).copied().collect();
        self.beam.retain(|h| h.moves.starts_with(&settled));
        for h in &mut self.beam {
            h.moves.drain(..settled.len());
        }
    }

    /// How many of the likeliest state's first turns every state within `margin` of it (log-likelihood) begins
    /// with: the turns no serious rival disputes
    pub fn agreed(&self, margin: f64) -> usize {
        let head = &self.beam[0];
        self.beam[1..]
            .iter()
            .filter(|h| h.score >= head.score - margin)
            .map(|h| h.moves.iter().zip(&head.moves).take_while(|(a, b)| a == b).count())
            .fold(head.moves.len(), usize::min)
    }

    /// One frame's readings (empty: nothing could be read)
    pub fn update(&mut self, faces: &[FaceReading]) {
        self.update_held(faces, None);
    }

    /// The same with how the reader tells the cube to be held. [Claude Opus 5.6, 2026-12-26]
    pub fn update_held(&mut self, faces: &[FaceReading], hold: Option<&Mat3>) {
        if faces.is_empty() {
            self.blind += 1;
            return;
        }
        // Sanitized first, as the decoder's readings (a NaN: not seen): a NaN score would rank the hypotheses at random
        let mut faces: Vec<FaceReading> = faces.iter().cloned().map(FaceReading::sanitized).collect();
        let carry = self.hand.carry(hold, self.blind).filter(|_| self.o.other_holds);
        let known = self.lately.see(&faces, carry);
        if let ([face], Some(_), true) = (&mut faces[..], hold, self.o.other_holds) {
            // Where the reader tells the hold, a side alone lies as it is told too, or as that other hold has it
            face.rotation = face.rotation.or(Some([0.97, 0.01, 0.01, 0.01]));
        }
        let turns = |faces: &[FaceReading]| -> Option<Vec<Option<[f64; 4]>>> {
            self.o.ordered.then(|| faces.iter().map(|f| f.rotation.map(|rot| rot.map(|p| (p as f64).max(1e-6).ln()))).collect())
        };
        // Of a reader that does not tell how several sides lie, nothing can be said of the hold
        let told = faces.len() == 1 || faces.iter().all(|face| face.rotation.is_some());
        let ways = if self.o.other_holds && told { names().len() } else { 1 };
        let whole = scorer(&Reading { from: 0.0, to: 0.0, faces: faces.clone(), moved: None }, LIVE_MISREAD);
        let turns = turns(&faces);
        let (sides, keep) = (ready(&faces, &known), (1.0 - LIVE_MISREAD).ln());
        let lies = ways > 1 && faces.iter().all(|face| face.rotation.is_some());
        let cost = |from: usize, to: usize| match carry {
            Some(carry) => {
                let jump = if carry[from] == to { 0.0 } else { JUMP };
                jump + if to == 0 { 0.0 } else { WRONG }
            }
            None => slip(from, to),
        };
        // How well a state explains the picture, the cube taken to be held in each of the ways
        let mut fits: HashMap<u64, [f64; 24]> = HashMap::new();
        let mut explain = |key: u64, state: &State| -> [f64; 24] {
            *fits.entry(key).or_insert_with(|| {
                std::array::from_fn(|way| match &turns {
                    _ if way >= ways => f64::NEG_INFINITY,
                    _ if lies => explains(state, &sides, &names()[way].1, keep),
                    // A side alone, and nothing told of the hold
                    _ if way > 0 => f64::NEG_INFINITY,
                    Some(turns) => score_turned(state, &whole, turns),
                    None => score(state, &whole, None),
                })
            })
        };
        let move_cost = self.o.move_cost;
        // Hypotheses in the order first offered (a Map's), the best score for each state, and for each way to hold it that is not
        // out of the question: which one is right the next pictures tell
        let mut next: Vec<Hypothesis> = Vec::new();
        let mut index: HashMap<(u64, usize), usize> = HashMap::new();
        let bonus = &self.o.bonus;
        let mut offer = |from: f64, held: usize, state: State, moves: Vec<usize>, cost_of: f64| {
            let key = hash_of(&state);
            let gain = match bonus {
                Some(bonus) if cost_of > 0.0 => bonus(&state),
                _ => 0.0,
            };
            let fits = explain(key, &state);
            let fit: [f64; 24] = std::array::from_fn(|way| if way < ways { fits[way] - cost(held, way) } else { f64::NEG_INFINITY });
            let best = fit.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for way in (0..ways).filter(|&way| fit[way] >= best - OPEN) {
                let total = from - cost_of + gain + fit[way];
                match index.get(&(key, way)) {
                    Some(&i) => {
                        if next[i].score < total {
                            next[i] = Hypothesis { state, score: total, moves: moves.clone(), way };
                        }
                    }
                    None => {
                        index.insert((key, way), next.len());
                        next.push(Hypothesis { state, score: total, moves: moves.clone(), way });
                    }
                }
            }
        };
        let append = if self.o.past_opposite { append_past_opposite } else { append_move };
        // After frames where nothing was read, two turns may have been made
        let deep = self.blind >= 3;
        for (rank, h) in self.beam.iter().enumerate() {
            offer(h.score, h.way, h.state, h.moves.clone(), 0.0);
            for a in 0..18 {
                let sa = apply_move(&h.state, a);
                let with_a = append(&h.moves, a);
                offer(h.score, h.way, sa, with_a.clone(), move_cost);
                if !deep || rank >= 6 {
                    continue;
                }
                for b in 0..18 {
                    if a / 3 == b / 3 {
                        continue;
                    }
                    offer(h.score, h.way, apply_move(&sa, b), append(&with_a, b), 2.0 * move_cost);
                }
            }
        }
        // A jump ahead, from the likeliest state
        if let Some(anchors) = &self.o.anchors {
            let (from, held) = (self.beam[0].score, self.beam[0].way);
            for (state, moves) in anchors() {
                offer(from, held, state, moves, self.o.jump_cost);
            }
        }
        self.blind = 0;
        next.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal));
        next.truncate(if self.o.other_holds { BEAM } else { self.o.beam });
        // Keep the numbers small: only differences matter
        let top = next[0].score;
        for h in &mut next {
            h.score -= top;
        }
        self.beam = next;
    }
}

/// Where a tracked state stands in a scramble
#[derive(Clone, Debug, PartialEq)]
pub struct ScrambleProgress {
    /// Moves of the scramble done (a double turn half made counts half)
    pub done: f64,
    pub total: f64,
    /// How the cube may be held, given what was done so far (all 24 at the start)
    pub holds: Vec<String>,
}

/// How the cube is held to scramble: white on top, green in front (the WCA's), so the scramble's U turns the white face
pub const SCRAMBLE_HOLD: &str = "";

/// The state after a move of the scramble held white on top, green in front, and the turns to it
#[derive(Clone, Debug, PartialEq)]
pub struct ScrambleStep {
    pub state: State,
    pub done: f64,
    pub moves: Vec<usize>,
}

/// Where a tracked state stands in a scramble, for each way the scrambler may hold the cube (ORIENTATIONS for all 24)
pub struct ScrambleFollower {
    pub total: f64,
    pub tokens: Vec<String>,
    /// The state after each move of the scramble held white on top, green in front, and the turns to it
    pub steps: Vec<ScrambleStep>,
    index: HashMap<u64, Vec<(String, f64)>>,
    letter_of: Vec<(String, [char; 6])>,
}

impl ScrambleFollower {
    pub fn new(scramble: &str, holds: &[&str]) -> Self {
        let tokens: Vec<String> = scramble.split(js_space).filter(|t| !t.is_empty()).map(str::to_string).collect();
        let mut index: HashMap<u64, Vec<(String, f64)>> = HashMap::new();
        let mut letter_of = Vec::with_capacity(holds.len());
        for &hold in holds {
            let held = Cube::solved().apply(hold);
            let letters = std::array::from_fn(|colour| FACES[(0..6).find(|&f| held.color(f, 1, 1) as usize == colour).unwrap()]);
            if !letter_of.iter().any(|(h, _): &(String, [char; 6])| h == hold) {
                letter_of.push((hold.to_string(), letters));
            }
            let undo = invert_alg(hold);
            let mut add = |alg: &str, done: f64| {
                let key = hash_of(&state_of(&Cube::solved().apply(&format!("{hold} {alg} {undo}"))));
                index.entry(key).or_default().push((hold.to_string(), done));
            };
            add("", 0.0);
            let mut prefix = String::new();
            for (k, token) in tokens.iter().enumerate() {
                // Half way through a double turn
                if parse_move(token).is_some_and(|m| m.turns == 2) {
                    let first = token.chars().next().unwrap();
                    add(&format!("{prefix} {first}"), k as f64 + 0.5);
                    add(&format!("{prefix} {first}'"), k as f64 + 0.5);
                }
                prefix = format!("{prefix} {token}");
                add(&prefix, (k + 1) as f64);
            }
        }
        // Held as scrambled, the scramble's letters are the faces' centres
        let mut steps = vec![ScrambleStep { state: state_of(&Cube::solved()), done: 0.0, moves: Vec::new() }];
        let mut moves = Vec::new();
        for (k, token) in tokens.iter().enumerate() {
            let Some(m) = MOVES.iter().position(|&n| n == token) else { break };
            moves.push(m);
            steps.push(ScrambleStep {
                state: state_of(&Cube::solved().apply(&tokens[..=k].join(" "))),
                done: (k + 1) as f64,
                moves: moves.clone(),
            });
        }
        ScrambleFollower { total: tokens.len() as f64, tokens, steps, index, letter_of }
    }

    /// The fewest turns (two at most) from a state off the scramble back onto it, at the furthest point from `after`
    /// on, with how far that is; None when none
    pub fn way_back(&self, state: &State, after: f64) -> Option<(Vec<usize>, f64)> {
        let mut best: Option<(Vec<usize>, f64)> = None;
        for a in 0..18 {
            self.consider(&mut best, &apply_move(state, a), vec![a], after);
        }
        if best.is_some() {
            return best;
        }
        for a in 0..18 {
            let sa = apply_move(state, a);
            for b in 0..18 {
                if a / 3 != b / 3 {
                    self.consider(&mut best, &apply_move(&sa, b), vec![a, b], after);
                }
            }
        }
        best
    }

    /// A way back kept when it is shorter than the best so far, or as short and further into the scramble
    fn consider(&self, best: &mut Option<(Vec<usize>, f64)>, s: &State, moves: Vec<usize>, after: f64) {
        if let Some(found) = self.locate(s)
            && found.done >= after
            && best.as_ref().is_none_or(|(b, done)| moves.len() < b.len() || (moves.len() == b.len() && found.done > *done))
        {
            *best = Some((moves, found.done));
        }
    }

    /// Progress of a state, or None when it is off the scramble
    pub fn locate(&self, state: &State) -> Option<ScrambleProgress> {
        let found = self.index.get(&hash_of(state))?;
        let done = found.iter().map(|f| f.1).fold(f64::NEG_INFINITY, f64::max);
        let mut holds: Vec<String> = Vec::new();
        for (hold, d) in found {
            if *d == done && !holds.contains(hold) {
                holds.push(hold.clone());
            }
        }
        Some(ScrambleProgress { done, total: self.total, holds })
    }

    /// A turn (faces named by centre colour) as written by someone holding the cube this way (one of the holds given)
    pub fn written(&self, mv: usize, hold: &str) -> String {
        let name = MOVES[mv];
        let (_, letters) = self.letter_of.iter().find(|(h, _)| h == hold).expect("a hold the follower was given");
        let face = FACES.iter().position(|&f| name.starts_with(f)).unwrap();
        format!("{}{}", letters[face], &name[1..])
    }
}
