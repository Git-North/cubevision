//! A solution made of algorithms, step by step as its cuber would do it: the cross, the four pairs, the last layer. Many are
//! grown side by side and the best kept (a beam): which cross, which pair next and which way to do it all change what comes
//! after. Turns that belong to no algorithm are counted apart, and only so many of them are let in.
//! [Claude Opus 5.6, 2026-12-24]

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cube_core::{Cube, ORIENTATIONS};
use cube_teach::{Cross, held, plain_each, sets};

use crate::algos::{Algos, Allowed, SPINS, numbers, pair, stage, top, two_layers, written};
use crate::pieces::Pieces;
use crate::quick::quick;

/// What a step does
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Does {
    /// The cube solved in the fewest turns, no step told apart
    Fewest,
    Cross,
    /// An algorithm of a set: its set, its case, which of the case's ways
    Algorithm(usize, usize, usize),
    /// The same, not for its own case: it brings a piece out of the wrong slot, or the last layer to a case that is allowed
    Towards(usize, usize, usize),
    /// A pair put into its slot without an algorithm
    Pair,
    /// The last layer, or what is left of it, without an algorithm
    LastLayer,
    /// The last turn of the top
    LineUp,
}

/// A turn as it is written for the hold of its step, and the turns of the faces it is made of (numbers of
/// `cube_teach::map::TURNS`, a face named by its middle): none for a turn of the whole cube, two for a middle layer
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub written: String,
    pub faces: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub does: Does,
    /// The turn of the whole cube to its hold, from white on top and green in front
    pub hold: &'static str,
    /// The turns that line the top up come first
    pub turns: Vec<Turn>,
    /// Turns of the faces in it that belong to no algorithm
    pub free: usize,
}

impl Step {
    /// The turns of the faces it is made of. [Claude Opus 5.6, 2026-12-24]
    pub fn faces(&self) -> impl Iterator<Item = u8> + '_ {
        self.turns.iter().flat_map(|turn| turn.faces.iter().copied())
    }

    /// The faces on top and in front in its hold. [Claude Opus 5.6, 2026-12-24]
    pub fn sides(&self) -> (u8, u8) {
        let held = Cube::solved().apply(self.hold);
        (held.color(0, 1, 1), held.color(2, 1, 1))
    }
}

/// A whole solution in steps
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Which of the cubes asked about it solves
    pub cube: usize,
    pub steps: Vec<Step>,
}

impl Plan {
    /// Turns of the faces, those of no algorithm included. [Claude Opus 5.6, 2026-12-24]
    pub fn turns(&self) -> usize {
        self.steps.iter().map(|step| step.faces().count()).sum()
    }

    /// Those that belong to no algorithm. [Claude Opus 5.6, 2026-12-24]
    pub fn free(&self) -> usize {
        self.steps.iter().map(|step| step.free).sum()
    }

    /// What: a solution of single turns as a plan of one step, held white on top and green in front. Why a plan too: the same
    /// screen then follows and teaches both. [Claude Opus 5.6, 2026-12-24]
    pub fn of_turns(cube: usize, faces: &[u8]) -> Plan {
        if faces.is_empty() {
            return Plan { cube, steps: Vec::new() };
        }
        Plan { cube, steps: vec![Step { does: Does::Fewest, hold: "", turns: free_turns(faces, ""), free: faces.len() }] }
    }
}

/// What came of looking for a plan
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Planned {
    /// The shortest one within the limit
    pub plan: Option<Plan>,
    /// The one with the fewest turns of no algorithm: what the limit would have to be when none is within it
    pub fewest_free: Option<Plan>,
}

/// How many are kept from one step to the next, and how many crosses are tried of each cube and colour
const KEPT: usize = 700;
const CROSSES: usize = 120;
/// Cubes tried where pieces look alike
const ALIKE: usize = 12;
/// Ends without an algorithm for the last layer that are finished by the quick search, and how long each may take
const FINISHED: usize = 6;
const FINISH: Duration = Duration::from_millis(60);
/// What a turn costs next to a turn of the whole cube in the hands: of two plans as long, the one that lets it lie is better
const TURN: u32 = 8;

/// What was done to come to a point, with the cube held cross down
#[derive(Clone, Debug)]
enum Did {
    Start(usize, &'static str),
    Cross(Vec<u8>),
    /// An algorithm after a turn of the top; whether it only brings a piece out
    Use(u32, u8, bool),
    Pair(Vec<u8>),
    LineUp(u8),
    LastLayer(Vec<u8>),
}

/// A point on the way
#[derive(Clone, Debug)]
struct Point {
    cube: Pieces,
    turns: u16,
    free: u16,
    /// The hold the last algorithm was done in, and how often it changed
    spin: u8,
    spins: u16,
    before: u32,
    did: Did,
}

impl Point {
    /// What it cost, a change of hold as the smallest part. [Claude Opus 5.6, 2026-12-24]
    fn cost(&self) -> u32 {
        u32::from(self.turns) * TURN + u32::from(self.spins)
    }
}

/// A search under way
struct Grown<'a> {
    algos: &'a Algos,
    points: Vec<Point>,
}

impl Grown<'_> {
    /// A new point, `free` of its turns of no algorithm. [Claude Opus 5.6, 2026-12-24]
    fn add(&mut self, before: u32, cube: Pieces, turns: usize, free: usize, spin: Option<u8>, did: Did) -> u32 {
        let from = &self.points[before as usize];
        let changed = spin.is_some_and(|spin| spin != from.spin);
        self.points.push(Point {
            cube,
            turns: from.turns + turns as u16,
            free: from.free + free as u16,
            spin: spin.unwrap_or(from.spin),
            spins: from.spins + u16::from(changed),
            before,
            did,
        });
        self.points.len() as u32 - 1
    }

    /// What: where to begin: each cube, held with the cross's colour at the bottom, after each of its shortest crosses and those
    /// a turn longer. [Claude Opus 5.6, 2026-12-24]
    fn crosses(&mut self, cubes: &[Pieces], colour: Option<u8>) -> Vec<u32> {
        let colours = colour.map_or(0..6, |colour| colour..colour + 1);
        let mut out = Vec::new();
        for (i, cube) in cubes.iter().enumerate().take(ALIKE) {
            for hold in colours.clone().map(cross_down) {
                let Some(held) = held(&Cube::from_stickers(cube.stickers()), hold) else { continue };
                let Some(cube) = Pieces::of(held.stickers()) else { continue };
                let start = self.points.len() as u32;
                self.points.push(Point { cube, turns: 0, free: 0, spin: 0, spins: 0, before: start, did: Did::Start(i, hold) });
                for way in Cross::get().ways(&held, 1, CROSSES) {
                    let after = cube.turned(&way);
                    out.push(if way.is_empty() { start } else { self.add(start, after, way.len(), way.len(), None, Did::Cross(way)) });
                }
            }
        }
        out
    }

    /// The point after an algorithm. [Claude Opus 5.6, 2026-12-24]
    fn use_algo(&mut self, at: u32, (number, turn): (u32, u8), out: bool) -> u32 {
        let algo = &self.algos.all[number as usize];
        let cube = self.points[at as usize].cube.then(&top(turn)).then(&algo.does);
        let line_up = usize::from(turn != 0);
        self.add(at, cube, algo.turns.len() + line_up, line_up, Some(algo.spin), Did::Use(number, turn, out))
    }

    /// What: the points a pair, or a piece brought out, leads to from one where the cross is done. Why a pair without an
    /// algorithm only where no pair has one: else what is switched on would not be used. [Claude Opus 5.6, 2026-12-24]
    fn pairs(&mut self, at: u32, out: &mut Vec<u32>) {
        let cube = self.points[at as usize].cube;
        let algos = self.algos;
        let (done, _) = two_layers(&cube);
        let open: Vec<usize> = (0..4).filter(|slot| done >> slot & 1 == 0).collect();
        let mut some = false;
        for &slot in &open {
            for &(number, turn) in algos.fill(&cube, slot) {
                let algo = &algos.all[number as usize];
                if algo.leads > 0 {
                    // One that also does a part of the last layer is that case only for the last pair, and only if it does
                    let end = cube.then(&top(turn)).then(&algo.does);
                    if open.len() > 1 || stage(&end) < algo.leads {
                        continue;
                    }
                }
                some = true;
                out.push(self.use_algo(at, (number, turn), false));
            }
        }
        if some {
            return;
        }
        for &slot in &open {
            for &(number, turn) in &algos.opens[slot] {
                // Only what brings an algorithm into reach
                let end = cube.then(&top(turn)).then(&algos.all[number as usize].does);
                if open.iter().any(|&slot| !algos.fill(&end, slot).is_empty()) {
                    out.push(self.use_algo(at, (number, turn), true));
                }
            }
            if let Some(turns) = by_hand(&cube, slot, 15 & !done) {
                out.push(self.add(at, cube.turned(&turns), turns.len(), turns.len(), Some((4 - slot as u8) % 4), Did::Pair(turns)));
            }
        }
    }

    /// What: the best of these points, by the turns so far and those still to come, and as many by the turns of no algorithm.
    /// Why both: with a low limit the shortest ones are of no use. [Claude Opus 5.6, 2026-12-24]
    fn best(&self, points: Vec<u32>, kept: usize) -> Vec<u32> {
        // Of those that lead to the same cube, the shortest with as few turns of no algorithm
        let mut same: HashMap<(Pieces, u16), u32> = HashMap::new();
        for point in points {
            let it = &self.points[point as usize];
            let known = same.entry((it.cube, it.free)).or_insert(point);
            if self.points[*known as usize].cost() > it.cost() {
                *known = point;
            }
        }
        let open = |point: &Point| 4 - two_layers(&point.cube).0.count_ones();
        let left = |point: &Point| point.cost() + open(point) * 7 * TURN;
        let mut all: Vec<(u32, u32, u32)> = same
            .into_values()
            .map(|at| (at, &self.points[at as usize]))
            .map(|(at, point)| (left(point), u32::from(point.free) * 4 * TURN + left(point), at))
            .collect();
        // The number last, so that the same cube gives the same plan each time
        all.sort_unstable_by_key(|&(by_turns, _, at)| (by_turns, at));
        let mut chosen: Vec<u32> = all.iter().take(kept).map(|one| one.2).collect();
        all.sort_unstable_by_key(|&(_, by_free, at)| (by_free, at));
        chosen.extend(all.iter().take(kept).map(|one| one.2));
        chosen.sort_unstable();
        chosen.dedup();
        chosen
    }

    /// What: the points the last layer's algorithms bring one at `stage` further to. When there are none, those from which a
    /// second algorithm does: a cuber who knows few does one of them to come to a case he knows. [Claude Opus 5.6, 2026-12-24]
    fn last_layer(&mut self, at: u32, stage_now: u8) -> Vec<u32> {
        let (algos, cube) = (self.algos, self.points[at as usize].cube);
        let further = |cube: &Pieces, number: u32| {
            let algo = &algos.all[number as usize];
            algo.leads > stage_now && stage(&cube.then(&algo.does)) >= algo.leads
        };
        let direct: Vec<u32> = algos.last.iter().copied().filter(|&number| further(&cube, number)).collect();
        if !direct.is_empty() {
            return direct.into_iter().map(|number| self.use_algo(at, (number, 0), false)).collect();
        }
        let first = |number: &u32| {
            let end = cube.then(&algos.all[*number as usize].does);
            stage(&end) >= stage_now && algos.last.iter().any(|&next| further(&end, next))
        };
        // With the large sets on, this many are enough to choose from
        let first: Vec<u32> = algos.last.iter().copied().take(400).filter(first).collect();
        first.into_iter().map(|number| self.use_algo(at, (number, 0), true)).collect()
    }

    /// What: the last layer from every point where the two others are done. Gives the points where the cube is solved.
    /// [Claude Opus 5.6, 2026-12-24]
    fn finish(&mut self, points: Vec<u32>, stop: &AtomicBool) -> Vec<u32> {
        let mut at_stage: [Vec<u32>; 5] = Default::default();
        let mut stuck: Vec<(u8, u32)> = Vec::new();
        points.into_iter().for_each(|at| at_stage[usize::from(stage(&self.points[at as usize].cube))].push(at));
        for now in 0..4u8 {
            // Twice: what a first algorithm only made ready is at the same stage still
            for again in [false, true] {
                for at in self.best(std::mem::take(&mut at_stage[usize::from(now)]), KEPT) {
                    if stop.load(Ordering::Relaxed) {
                        return Vec::new();
                    }
                    let next = self.last_layer(at, now);
                    let ready = matches!(self.points[at as usize].did, Did::Use(_, _, true));
                    if next.is_empty() || (again && !ready) {
                        stuck.push((now, at));
                    }
                    for at in next {
                        at_stage[usize::from(stage(&self.points[at as usize].cube))].push(at);
                    }
                }
            }
            stuck.extend(std::mem::take(&mut at_stage[usize::from(now)]).into_iter().map(|at| (now, at)));
        }
        let mut solved: Vec<u32> = std::mem::take(&mut at_stage[4]).into_iter().map(|at| self.line_up(at)).collect();
        if solved.is_empty() {
            stuck.sort_by_key(|&(stage, at)| (Reverse(stage), self.points[at as usize].cost(), at));
            solved.extend(stuck.into_iter().take(FINISHED).filter_map(|(_, at)| {
                let cube = self.points[at as usize].cube;
                let turns = quick(&[cube], Instant::now() + FINISH, stop, &|_| ())?.turns;
                Some(self.add(at, cube.turned(&turns), turns.len(), turns.len(), None, Did::LastLayer(turns)))
            }));
        }
        solved
    }

    /// The last turn of the top, if one is needed. [Claude Opus 5.6, 2026-12-24]
    fn line_up(&mut self, at: u32) -> u32 {
        let cube = self.points[at as usize].cube;
        match (0..4u8).find(|&turn| cube.then(&top(turn)) == Pieces::solved()) {
            Some(turn) if turn > 0 => self.add(at, Pieces::solved(), 1, 1, None, Did::LineUp(turn)),
            _ => at,
        }
    }

    /// The way to a point, in steps. [Claude Opus 5.6, 2026-12-24]
    fn steps(&self, at: u32) -> Plan {
        let mut way = vec![at];
        while let Some(&at) = way.last()
            && self.points[at as usize].before != at
        {
            way.push(self.points[at as usize].before);
        }
        way.reverse();
        let (mut plan, mut base) = (Plan::default(), "");
        for at in way {
            let point = &self.points[at as usize];
            let hold = hold_of(&format!("{base} {}", SPINS[usize::from(point.spin)]));
            // A turn as the cube held cross down has it, by the face's own middle
            let own = |turns: &[u8]| -> Vec<u8> {
                let held = Cube::solved().apply(base);
                turns.iter().map(|m| held.color(usize::from(m / 3), 1, 1) * 3 + m % 3).collect()
            };
            let by_hand = |does: Does, turns: &[u8]| Step { does, hold, turns: free_turns(&own(turns), hold), free: turns.len() };
            let step = match &point.did {
                Did::Start(cube, hold) => {
                    (plan.cube, base) = (*cube, hold);
                    continue;
                }
                Did::Cross(turns) => by_hand(Does::Cross, turns),
                Did::Pair(turns) => by_hand(Does::Pair, turns),
                Did::LastLayer(turns) => by_hand(Does::LastLayer, turns),
                Did::LineUp(turn) => by_hand(Does::LineUp, &[turn - 1]),
                Did::Use(number, turn, towards) => {
                    let algo = &self.algos.all[*number as usize];
                    let line_up: &[u8] = if *turn == 0 { &[] } else { &[turn - 1] };
                    let alg = &sets()[algo.set].cases[algo.case].algs[algo.way];
                    let mut step = by_hand(
                        if *towards {
                            Does::Towards(algo.set, algo.case, algo.way)
                        } else {
                            Does::Algorithm(algo.set, algo.case, algo.way)
                        },
                        line_up,
                    );
                    let held = hold.split_whitespace().count();
                    let turns = plain_each(&format!("{hold} {alg}")).into_iter().skip(held);
                    step.turns.extend(turns.map(|(written, faces)| Turn { written, faces: numbers(&faces) }));
                    step
                }
            };
            plan.steps.push(step);
        }
        plan
    }
}

/// The hold with a colour at the bottom and green in front, or white in front where green is the bottom or the top.
/// [Claude Opus 5.6, 2026-12-24]
fn cross_down(colour: u8) -> &'static str {
    let sides = |hold: &str| {
        let held = Cube::solved().apply(hold);
        (held.color(3, 1, 1), held.color(2, 1, 1))
    };
    let front = if colour % 3 == 2 { 0 } else { 2 };
    ORIENTATIONS.into_iter().find(|hold| sides(hold) == (colour, front)).unwrap_or("")
}

/// The one of the 24 names of a hold that a turn of the whole cube leads to. [Claude Opus 5.6, 2026-12-24]
fn hold_of(turned: &str) -> &'static str {
    let there = Cube::solved().apply(turned);
    ORIENTATIONS.into_iter().find(|hold| Cube::solved().apply(hold) == there).unwrap_or("")
}

/// Turns of the faces, each written for a hold. [Claude Opus 5.6, 2026-12-24]
fn free_turns(faces: &[u8], hold: &str) -> Vec<Turn> {
    written(faces, hold).into_iter().zip(faces).map(|(written, &face)| Turn { written, faces: vec![face] }).collect()
}

/// A few turns that leave the cross and every slot but one alone: a turn of the top, or a side turned, the top, and the side
/// back
struct Bit {
    turns: Vec<u8>,
    /// The slot it opens
    slot: Option<usize>,
    /// Where it takes a pair from each of its 576 places
    takes: Vec<u16>,
}

/// All of them: 3 and 24. [Claude Opus 5.6, 2026-12-24]
fn bits() -> &'static [Bit] {
    static ALL: OnceLock<Vec<Bit>> = OnceLock::new();
    ALL.get_or_init(|| {
        let sides = (3..18u8).filter(|m| m / 3 != 3 && m % 3 != 1);
        let there_and_back = sides.flat_map(|side| (0..3u8).map(move |up| vec![side, up, side / 3 * 3 + 2 - side % 3]));
        let bit = |turns: Vec<u8>| {
            let does = Pieces::solved().turned(&turns);
            let open = 15 & !two_layers(&does).0;
            Bit { slot: (open != 0).then(|| open.trailing_zeros() as usize), takes: takes(&does), turns }
        };
        (0..3u8).map(|up| vec![up]).chain(there_and_back).map(bit).collect()
    })
}

/// Where some turns take a pair from each of its places. [Claude Opus 5.6, 2026-12-24]
fn takes(does: &Pieces) -> Vec<u16> {
    (0..576usize)
        .map(|place| {
            let (corner, edge) = (place / 24, place % 24);
            let c = does.corners.iter().position(|&from| usize::from(from) == corner / 3).unwrap_or(0);
            let e = does.edges.iter().position(|&from| usize::from(from) == edge / 2).unwrap_or(0);
            let twist = (corner % 3 + usize::from(does.twists[c])) % 3;
            ((c * 3 + twist) * 24 + e * 2 + (edge + usize::from(does.flips[e])) % 2) as u16
        })
        .collect()
}

/// What: turns that put a slot's pair in without an algorithm, touching only the slots in `open`; the shortest made of `bits`.
/// Why not the shortest of all: these can be seen and understood, and are at most a turn or two longer. How: the distance of
/// each of the 576 places is worked out once for each slot and set of open ones. [Claude Opus 5.6, 2026-12-24]
fn by_hand(cube: &Pieces, slot: usize, open: u8) -> Option<Vec<u8>> {
    static FAR: [OnceLock<Vec<u8>>; 64] = [const { OnceLock::new() }; 64];
    let may = |bit: &&Bit| bit.slot.is_none_or(|slot| open >> slot & 1 == 1);
    let home = pair(&Pieces::solved(), slot);
    let far = FAR[slot * 16 + usize::from(open)].get_or_init(|| {
        let mut far = vec![100u8; 576];
        far[home] = 0;
        loop {
            let mut nearer = false;
            for place in 0..576 {
                let best = bits().iter().filter(may).map(|bit| far[usize::from(bit.takes[place])] + bit.turns.len() as u8).min();
                if let Some(best) = best.filter(|&best| best < far[place]) {
                    (far[place], nearer) = (best, true);
                }
            }
            if !nearer {
                return far;
            }
        }
    });
    let (mut place, mut way) = (pair(cube, slot), Vec::new());
    while place != home {
        let on = |bit: &&Bit| far[usize::from(bit.takes[place])] + bit.turns.len() as u8 == far[place];
        let bit = bits().iter().filter(may).find(on)?;
        way.extend(&bit.turns);
        place = usize::from(bit.takes[place]);
    }
    Some(way)
}

/// What: a solution with the algorithms allowed. `cubes`: the cube, or all it can be when pieces look alike. Nothing is given
/// once `stop` is set. [Claude Opus 5.6, 2026-12-24]
pub fn plan(cubes: &[Pieces], allowed: &Allowed, stop: &AtomicBool) -> Planned {
    if let Some(cube) = cubes.iter().position(|cube| *cube == Pieces::solved()) {
        let done = Some(Plan { cube, steps: Vec::new() });
        return Planned { plan: done.clone(), fewest_free: done };
    }
    let algos = Algos::of(allowed);
    let mut grown = Grown { algos: &algos, points: Vec::new() };
    let mut now = grown.crosses(cubes, allowed.cross);
    let mut done = Vec::new();
    while !now.is_empty() {
        let mut next = Vec::new();
        for at in now {
            if stop.load(Ordering::Relaxed) {
                return Planned::default();
            }
            if two_layers(&grown.points[at as usize].cube).0 == 15 { done.push(at) } else { grown.pairs(at, &mut next) }
        }
        now = grown.best(next, KEPT);
        // A piece brought out and put back could go on for ever
        now.retain(|&at| grown.points[at as usize].turns < 150);
    }
    let solved = grown.finish(done, stop);
    let of = |at: &u32| &grown.points[*at as usize];
    let within = solved.iter().filter(|at| usize::from(of(at).free) <= allowed.free).min_by_key(|at| (of(at).cost(), **at));
    let fewest = solved.iter().min_by_key(|at| (of(at).free, of(at).cost(), **at));
    Planned { plan: within.map(|&at| grown.steps(at)), fewest_free: fewest.map(|&at| grown.steps(at)) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Cubes mixed by many turns, the same each time. [Claude Opus 5.6, 2026-12-24]
    fn mixed(count: usize) -> Vec<Pieces> {
        let mut seed = 11u64;
        let mut die = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as u8 % 18
        };
        (0..count).map(|_| Pieces::solved().turned(&(0..30).map(|_| die()).collect::<Vec<_>>())).collect()
    }

    /// The plan for a cube, checked: its turns solve it, its free turns are those of no algorithm, and each turn as written, in
    /// the hold told, is the turns of the faces told. [Claude Opus 5.6, 2026-12-24]
    fn checked(cube: &Pieces, allowed: &Allowed, plan: &Plan) {
        let mut now = *cube;
        for step in &plan.steps {
            let before = Cube::from_stickers(now.stickers()).apply(step.hold);
            now = now.turned(&step.faces().collect::<Vec<_>>());
            let written: Vec<&str> = step.turns.iter().map(|turn| turn.written.as_str()).collect();
            let by_hand = cube_teach::upright(&before.apply(&written.join(" "))).unwrap();
            assert_eq!(by_hand.stickers(), &now.stickers(), "{step:?}");
            match step.does {
                Does::Algorithm(set, case, way) | Does::Towards(set, case, way) => {
                    let set = &sets()[set];
                    assert!(allowed.uses(set, &set.cases[case]), "{} is switched off", set.cases[case].name);
                    let alg = cube_teach::face_turns(&set.cases[case].algs[way]);
                    assert_eq!(step.faces().count(), alg + step.free);
                    assert!(step.free <= 1);
                }
                _ => assert_eq!(step.faces().count(), step.free),
            }
        }
        assert_eq!(now, Pieces::solved());
    }

    /// Breaks if a plan does not solve, uses what is switched off, or counts its turns wrongly; or if a beginner's algorithms
    /// need more turns than the 38 or so they do. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_plan_solves_with_what_is_allowed() {
        let allowed = Allowed::default();
        let (mut turns, mut most_free) = (0, 0);
        let cubes = mixed(12);
        for cube in &cubes {
            let planned = plan(&[*cube], &allowed, &AtomicBool::new(false));
            let plan = planned.plan.expect("the usual limit is enough");
            checked(cube, &allowed, &plan);
            let fewest = planned.fewest_free.unwrap();
            checked(cube, &allowed, &fewest);
            assert!(fewest.free() <= plan.free() && plan.turns() <= fewest.turns());
            turns += plan.turns();
            most_free = most_free.max(plan.free());
        }
        assert!(turns / cubes.len() <= 45, "{turns} turns for {} cubes", cubes.len());
        assert!(most_free <= allowed.free, "{most_free}");
    }

    /// Breaks if a cube can no longer be solved once sets or cases are switched off, or if the limit is not kept to and nothing
    /// says what it would have to be. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn what_no_algorithm_is_allowed_for_is_done_by_hand() {
        let cube = mixed(1)[0];
        let of = |sets: &[&str], without: &[&str], cross| Allowed {
            sets: sets.iter().map(|set| (*set).to_owned()).collect(),
            without: without.iter().map(|case| (*case).to_owned()).collect(),
            free: 99,
            cross,
        };
        for (sets, without, cross) in [
            (&[][..], &[][..], Some(0)),
            (&["f2l"], &[], Some(3)),
            (&["eoll", "ocll", "pll-corners", "epll"], &[], Some(1)),
            (&["f2l", "oll", "pll"], &["pll/t", "pll/y", "pll/ja"], None),
            (&["f2l", "eoll", "ocll", "pll-corners", "epll"], &["pll-corners/t", "eoll/dot", "ocll/oll-21"], Some(5)),
        ] {
            let mut allowed = of(sets, without, cross);
            let planned = plan(&[cube], &allowed, &AtomicBool::new(false));
            checked(&cube, &allowed, &planned.plan.unwrap());
            let free = planned.fewest_free.unwrap().free();
            // One less than was found. What is done by hand is looked for as long as `FINISH`, so another time a move less can be
            // found: within the limit then, or none and the number it would take. [Claude Opus 5.6, 2026-12-26]
            allowed.free = free - 1;
            let less = plan(&[cube], &allowed, &AtomicBool::new(false));
            let told = less.fewest_free.expect("what it would take is told").free();
            assert_eq!(less.plan.is_some(), told <= allowed.free, "{sets:?}: {told} of {}", allowed.free);
            assert!(less.plan.is_none_or(|plan| plan.free() <= allowed.free), "{sets:?}");
            // A mixed cube always takes a move of its own
            allowed.free = 0;
            let none = plan(&[cube], &allowed, &AtomicBool::new(false));
            assert!(none.plan.is_none() && none.fewest_free.is_some_and(|plan| plan.free() > 0), "{sets:?}");
        }
    }

    /// Breaks if a search asked to stop goes on, if a solved cube is turned, or if of two cubes that look alike the worse one is
    /// always taken. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn easy_cubes_and_a_stop() {
        let allowed = Allowed::default();
        let go = AtomicBool::new(false);
        assert_eq!(plan(&[Pieces::solved()], &allowed, &go).plan, Some(Plan::default()));
        let turned = |alg: &str| Pieces::solved().turned(&numbers(alg));
        let nearly = plan(&[mixed(1)[0], turned("U")], &allowed, &go).plan.unwrap();
        assert!(nearly.turns() < 12 && nearly.cube == 1, "{nearly:?}");
        assert_eq!(plan(&mixed(1), &allowed, &AtomicBool::new(true)), Planned::default());
        let fewest = Plan::of_turns(0, &[3, 0]);
        assert_eq!((fewest.turns(), fewest.steps[0].turns[0].written.as_str(), Plan::of_turns(0, &[]).steps.len()), (2, "R", 0));
    }

    /// Breaks if the cross is not at the bottom of its hold, or the usual one is not held green in front.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_cross_is_held_down() {
        for colour in 0..6 {
            assert_eq!(Cube::solved().apply(cross_down(colour)).color(3, 1, 1), colour);
        }
        assert_eq!(Cube::solved().apply(cross_down(0)).color(2, 1, 1), 2);
        let plan = plan(&mixed(1), &Allowed::default(), &AtomicBool::new(false)).plan.unwrap();
        assert_eq!((plan.steps[0].does.clone(), plan.steps[0].sides()), (Does::Cross, (3, 2)));
    }

    /// Breaks if a pair put in by hand is not in its slot after it, or something else was moved. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_pair_is_put_in_by_hand_from_anywhere() {
        let mut seen = BTreeSet::new();
        let mut cube = Pieces::solved();
        for n in 0..4000usize {
            cube = cube.turned(&bits()[(n * 7 + n / 27) % 27].turns);
            let (done, cross) = two_layers(&cube);
            assert!(cross);
            for slot in (0..4).filter(|slot| done >> slot & 1 == 0) {
                let turns = by_hand(&cube, slot, 15 & !done).unwrap();
                seen.insert((slot, pair(&cube, slot)));
                assert!(turns.len() <= 14, "{} turns", turns.len());
                let after = two_layers(&cube.turned(&turns));
                assert!(after.1 && after.0 & (done | 1 << slot) == done | 1 << slot);
            }
        }
        assert!(seen.len() > 500, "{}", seen.len());
    }
}
