//! One beam through the readings, forwards from the scramble or backwards from the solved cube.
//!
//! What a reading asks (tens of thousands of candidates hashed, looked up and scored) is shared out among all processors, some
//! thousands of candidates at a time; which of them enter the beam is then settled by one, in their order. Why so: the result is
//! that of one processor going through them alone, to the last bit, however many there are. [Claude Opus 5.6, 2026-12-25]

use rayon::prelude::*;

use super::DecodeOptions;
use super::prepare::{Prepared, bound, likelihood_above, rest_bounds};
use super::sequences::{Sequences, Table, sequences, zobrist, zobrist_table};
use crate::reading::State;

/// The states kept at a reading, best first: the score so far, the reading's own part, how each came
pub struct Step {
    /// Only the last step's states are kept (the others are rebuilt from their turns when needed)
    pub states: Vec<u8>,
    pub hashes: Vec<i64>,
    pub scores: Vec<f64>,
    pub emitted: Vec<f64>,
    pub parent: Vec<u32>,
    pub length: Vec<u8>,
    pub sequence: Vec<u32>,
}

/// The most sequences of one piece of work
const PIECE: usize = 1024;
/// Candidates looked at before the beam is settled again: few at first, as nothing can be left out until the beam is full,
/// then more, so that the processors do not wait for each other often
const ROUNDS: [usize; 3] = [4096, 8192, 24576];
/// The most tables the hashes met are shared out among
const TABLES: usize = 8;

/// Some of the sequences of one state kept: a processor's piece of work
#[derive(Clone, Copy)]
struct Piece {
    /// The state kept they go on from, their number of turns, and the first of them
    from: usize,
    len: usize,
    first: usize,
    count: usize,
    /// The state's score less the cost of the turns
    so: f64,
}

/// A candidate that entered the beam
#[derive(Clone, Copy)]
struct Entered {
    hash: i64,
    total: f64,
    emitted: f64,
    parent: u32,
    length: u8,
    sequence: u32,
}

/// The beam as a min-heap on the total: its root is the last state kept. (total, which of `Entered`): the totals beside the
/// indexes, not looked up at each comparison
struct Beam {
    heap: Vec<(f64, u32)>,
    entered: Vec<Entered>,
    size: usize,
}

impl Beam {
    /// The total to be topped; None: there is room
    fn last(&self) -> Option<f64> {
        (self.heap.len() >= self.size).then(|| self.heap[0].0)
    }

    fn enter(&mut self, one: Entered) {
        if self.last().is_some_and(|last| one.total <= last) {
            return;
        }
        let place = (one.total, self.entered.len() as u32);
        self.entered.push(one);
        let heap = &mut self.heap;
        let less = |heap: &[(f64, u32)], x: usize, y: usize| heap[x].0 < heap[y].0;
        if heap.len() >= self.size {
            // Replace the root and sift it down
            heap[0] = place;
            let mut x = 0;
            loop {
                let (l, r) = (2 * x + 1, 2 * x + 2);
                let mut min = x;
                if l < heap.len() && less(heap, l, min) {
                    min = l;
                }
                if r < heap.len() && less(heap, r, min) {
                    min = r;
                }
                if min == x {
                    break;
                }
                heap.swap(x, min);
                x = min;
            }
        } else {
            heap.push(place);
            let mut x = heap.len() - 1;
            while x > 0 {
                let up = (x - 1) >> 1;
                if !less(heap, x, up) {
                    break;
                }
                heap.swap(x, up);
                x = up;
            }
        }
    }
}

/// What: the pieces of a reading, best first by their score so far: each state kept, sorted, with no turn, one, two…
/// `ends`: how many of the states go on by each number of turns. [Claude Opus 5.6, 2026-12-25]
fn pieces(scores: &[f64], ends: &[usize], move_cost: f64, seqs: &[&Sequences]) -> Vec<Piece> {
    let mut next = vec![0usize; ends.len()];
    let mut all = Vec::new();
    loop {
        let (mut len, mut so) = (usize::MAX, f64::NEG_INFINITY);
        for l in 0..ends.len() {
            if next[l] >= ends[l] {
                continue;
            }
            let v = scores[next[l]] - move_cost * l as f64;
            if v > so {
                (so, len) = (v, l);
            }
        }
        if len == usize::MAX {
            return all;
        }
        let (from, sequences) = (next[len], seqs[len].moves.len());
        next[len] += 1;
        all.extend((0..sequences).step_by(PIECE).map(|first| Piece { from, len, first, count: PIECE.min(sequences - first), so }));
    }
}

/// A slice cut into the pieces' parts
fn parts<'a, T>(mut all: &'a mut [T], round: &[Piece]) -> Vec<&'a mut [T]> {
    let cut = |piece: &Piece| {
        let (part, rest) = std::mem::take(&mut all).split_at_mut(piece.count);
        all = rest;
        part
    };
    round.iter().map(cut).collect()
}

/// A beam through `readings` from `start`: before each reading, `fits[k]` turns fit in the time, up to four (None:
/// up to three); `backwards`: the turns are undone (from the solved cube, readings reversed).
///
/// Candidates come best first by their score so far (`pieces`); a
/// candidate's hash is its parent's with the terms of the stickers turned changed, and a state met again came a
/// worse way. The reading scores them until none can enter the beam.
pub fn pass(
    start: &State,
    readings: &[&Prepared],
    fits: &[Option<usize>],
    weights: &[f64],
    o: &DecodeOptions,
    backwards: bool,
) -> Vec<Step> {
    let keep = (1.0 - o.misread).ln();
    let seqs: Vec<&Sequences> = (0..=4).map(|len| sequences(len, o.slices)).collect();
    let z = zobrist_table();
    // How many of the states kept go on by each number of turns
    let tries = |len: usize, n: usize| match len {
        4 => n.min(o.deeper),
        3 => n.min(o.deep),
        _ => n,
    };
    let mut states: Vec<u8> = start.to_vec();
    let mut hashes: Vec<i64> = vec![zobrist(start)];
    let mut scores: Vec<f64> = vec![0.0];
    let mut steps: Vec<Step> = Vec::with_capacity(readings.len());
    // Which table a hash belongs to is told by bits the table itself does not start from
    let mut tables: Vec<Table> = (0..rayon::current_num_threads().next_power_of_two().min(TABLES)).map(|_| Table::default()).collect();
    let owner = |hash: i64, all: usize| (hash >> 40) as usize & (all - 1);
    // Of each candidate of a round: its hash, the table that met it first (0: met before), and its total and the reading's part
    // of it (a total of -∞: it cannot enter the beam)
    let mut hash: Vec<i64> = Vec::new();
    let mut fresh: Vec<std::sync::atomic::AtomicBool> = Vec::new();
    let mut scored: Vec<(f64, f64)> = Vec::new();
    use std::sync::atomic::Ordering::Relaxed;
    for (k, reading) in readings.iter().enumerate() {
        let top = fits[k].map_or(3, |f| f.min(4));
        let n = scores.len();
        tables.iter_mut().for_each(|table| table.reset(0));
        let most = weights[k] * bound(reading, keep);
        // A reading that ends before the one before it weighs less than nothing: its best reading is no bound then,
        // and every state is scored as ChronoCube does
        let exact = weights[k] >= 0.0;
        let margin = 1e-3 + 1e-6 * most.abs();
        let rest = rest_bounds(reading, keep);
        let mut beam = Beam { heap: Vec::with_capacity(o.beam), entered: Vec::new(), size: o.beam };
        let ends: Vec<usize> = (0..=top).map(|len| tries(len, n)).collect();
        let all = pieces(&scores, &ends, o.move_cost, &seqs);
        let (mut at, mut rounds) = (0, ROUNDS.iter().chain(std::iter::repeat(&ROUNDS[2])));
        'reading: while at < all.len() {
            // Nothing from here on can enter the beam. A reading that weighs less than nothing has no such bound: there it only
            // ends the search between two states, as in ChronoCube
            if (exact || all[at].first == 0) && beam.last().is_some_and(|last| all[at].so + most <= last) {
                break;
            }
            let (from, size) = (at, *rounds.next().expect("endless"));
            let mut count = 0;
            while at < all.len() && count < size {
                count += all[at].count;
                at += 1;
            }
            let round = &all[from..at];
            if count > hash.len() {
                hash.resize(count, 0);
                fresh.resize_with(count, Default::default);
                scored.resize(count, (0.0, 0.0));
            }
            let state_of = |piece: &Piece| -> &[u8; 54] { states[piece.from * 54..piece.from * 54 + 54].try_into().unwrap() };
            round.par_iter().zip(parts(&mut hash[..count], round)).for_each(|(piece, hash)| {
                let q = seqs[piece.len];
                let pairs = if backwards { &q.back_pairs } else { &q.pairs };
                let state = state_of(piece);
                // Each sticker's term in the parent's hash, once for all its sequences
                let own: [i64; 54] = std::array::from_fn(|i| z[i * 6 + state[i] as usize]);
                for (s, hash) in (piece.first..).zip(hash) {
                    let mut h = hashes[piece.from];
                    for &(i, from) in &pairs[q.offsets[s]..q.offsets[s + 1]] {
                        let i = i as usize;
                        h += z[i * 6 + state[from as usize] as usize] - own[i];
                    }
                    *hash = h;
                }
            });
            // Each table goes through all the hashes in order for its own, so the first of two alike is the first found
            let (hash, fresh, shares) = (&hash[..count], &fresh[..count], tables.len());
            tables.par_iter_mut().enumerate().for_each(|(mine, table)| {
                for (c, &h) in hash.iter().enumerate() {
                    if let Some(&ahead) = hash.get(c + 32)
                        && owner(ahead, shares) == mine
                    {
                        table.prefetch(ahead);
                    }
                    if owner(h, shares) == mine {
                        let slot = table.slot(h);
                        let met = table.has(slot);
                        if !met {
                            table.set(slot, h, 0);
                        }
                        fresh[c].store(!met, Relaxed);
                    }
                }
            });
            // The beam's last total as the round begins: it only rises, so what cannot top it now never can
            let last = beam.last().filter(|_| exact);
            let starts = round.iter().scan(0, |sum, piece| Some(std::mem::replace(sum, *sum + piece.count))).collect::<Vec<_>>();
            round.par_iter().zip(&starts).zip(parts(&mut scored[..count], round)).for_each(|((piece, &start), scored)| {
                let q = seqs[piece.len];
                let gather = if backwards { &q.inverse } else { &q.perms };
                let state = state_of(piece);
                for (i, scored) in scored.iter_mut().enumerate() {
                    *scored = (f64::NEG_INFINITY, 0.0);
                    if !fresh[start + i].load(Relaxed) {
                        continue;
                    }
                    let s = piece.first + i;
                    let cost = piece.so - o.slice_cost * q.slices[s] as f64;
                    // A state that cannot enter the beam even read at best is not scored: it would be left out anyway
                    // (the margin covers the float rounding of the reading's logs, so as to leave out no state ChronoCube keeps)
                    if last.is_some_and(|last| cost + most + margin <= last) {
                        continue;
                    }
                    let gathered = &gather[s * 54..s * 54 + 54];
                    // Scored face by face, given up once it cannot enter the beam
                    let need = last.map_or(f64::NEG_INFINITY, |last| last - cost - margin);
                    if let Some(likely) = likelihood_above(|i| state[gathered[i] as usize], reading, keep, weights[k], need, &rest) {
                        let emitted = weights[k] * likely;
                        *scored = (cost + emitted, emitted);
                    }
                }
            });
            for (piece, &start) in round.iter().zip(&starts) {
                if piece.first == 0 && beam.last().is_some_and(|last| piece.so + most <= last) {
                    break 'reading;
                }
                for (i, &(total, emitted)) in scored[start..start + piece.count].iter().enumerate() {
                    if total > f64::NEG_INFINITY {
                        let (parent, length, sequence) = (piece.from as u32, piece.len as u8, (piece.first + i) as u32);
                        beam.enter(Entered { hash: hash[start + i], total, emitted, parent, length, sequence });
                    }
                }
            }
        }
        // Best first; equal totals keep the heap's order (a stable sort, as JavaScript's)
        let Beam { mut heap, entered, .. } = beam;
        heap.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
        let m = heap.len();
        let mut step = Step {
            states: vec![0; m * 54],
            hashes: Vec::with_capacity(m),
            scores: Vec::with_capacity(m),
            emitted: Vec::with_capacity(m),
            parent: Vec::with_capacity(m),
            length: Vec::with_capacity(m),
            sequence: Vec::with_capacity(m),
        };
        for (j, &(_, c)) in heap.iter().enumerate() {
            let one = entered[c as usize];
            let q = seqs[one.length as usize];
            let gather = if backwards { &q.inverse } else { &q.perms };
            let (from, seq) = (one.parent as usize * 54, one.sequence as usize * 54);
            for i in 0..54 {
                step.states[j * 54 + i] = states[from + gather[seq + i] as usize];
            }
            step.hashes.push(one.hash);
            step.scores.push(one.total);
            step.emitted.push(one.emitted);
            step.parent.push(one.parent);
            step.length.push(one.length);
            step.sequence.push(one.sequence);
        }
        states = std::mem::take(&mut step.states);
        hashes = step.hashes.clone();
        scores = step.scores.clone();
        step.states = states.clone();
        // Only the states of the last step are needed again (the bridge rebuilds its own)
        if let Some(previous) = steps.last_mut() {
            previous.states = Vec::new();
        }
        steps.push(step);
    }
    steps
}

/// (step, length, sequence) of the turns that led to state `index` at step `k`, from the first step
pub fn chain(steps: &[Step], k: usize, mut index: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::with_capacity(k + 1);
    for i in (0..=k).rev() {
        out.push((i, steps[i].length[index] as usize, steps[i].sequence[index] as usize));
        index = steps[i].parent[index] as usize;
    }
    out.reverse();
    out
}

/// The state `index` of step `k`, its turns replayed from the start
pub fn state_at(start: &State, steps: &[Step], k: usize, index: usize, backwards: bool, slices: bool) -> State {
    let mut s = *start;
    for (_, len, seq) in chain(steps, k, index) {
        if len == 0 {
            continue;
        }
        let q = sequences(len, slices);
        let gather = if backwards { &q.inverse } else { &q.perms };
        s = std::array::from_fn(|i| s[gather[seq * 54 + i] as usize]);
    }
    s
}
