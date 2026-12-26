//! The cube as a graph: each position a point, each turn a line between two of them. Small groups of turns are walked whole
//! (`Map`); for the cross, whose map has 190,080 points, the distance of each to the solved one is known (`Cross`).
//! [Claude Opus 5.6, 2026-12-23]

use std::collections::HashMap;
use std::sync::OnceLock;

use cube_core::{Cube, ORIENTATIONS};

use crate::goal::held;

/// The 18 turns of a face
pub const TURNS: [&str; 18] = ["U", "U2", "U'", "R", "R2", "R'", "F", "F2", "F'", "D", "D2", "D'", "L", "L2", "L'", "B", "B2", "B'"];

/// A point of a map
#[derive(Clone, Debug)]
pub struct Point {
    pub cube: Cube,
    /// How many steps it is from the solved cube
    pub steps: usize,
    /// The point before it on a shortest way, and the step between (an index of `Map::by`)
    pub from: Option<(usize, usize)>,
}

/// What: every position some steps lead to from the solved cube, and the lines between them. Why steps and not only turns:
/// a whole algorithm may be one step, and its map is then a ring as long as it takes to come back.
#[derive(Clone, Debug)]
pub struct Map {
    pub by: Vec<String>,
    pub points: Vec<Point>,
    /// From a point, to a point, by which step; a line that can be walked both ways by the same step is there once
    pub lines: Vec<(usize, usize, usize)>,
    /// Whether it is all there: false when it was cut at the most points asked for
    pub whole: bool,
}

impl Map {
    /// What: the map these steps draw, of `most` points at most, the nearest first. Why a ring that does not fit whole is
    /// left out: a part of it would look as if there were no more.
    pub fn of(steps: &[&str], most: usize) -> Map {
        let mut map = Map { by: steps.iter().map(|&step| step.to_owned()).collect(), points: Vec::new(), lines: Vec::new(), whole: true };
        let mut known: HashMap<Cube, usize> = HashMap::from([(Cube::solved(), 0)]);
        map.points.push(Point { cube: Cube::solved(), steps: 0, from: None });
        let mut next = 0;
        // The distance of the first point there was no room for
        let mut cut = usize::MAX;
        while next < map.points.len() {
            for (by, step) in steps.iter().enumerate() {
                let cube = map.points[next].cube.apply(step);
                let to = match known.get(&cube) {
                    Some(&to) => to,
                    None if map.points.len() < most => {
                        known.insert(cube.clone(), map.points.len());
                        map.points.push(Point { cube, steps: map.points[next].steps + 1, from: Some((next, by)) });
                        map.points.len() - 1
                    }
                    None => {
                        map.whole = false;
                        cut = cut.min(map.points[next].steps + 1);
                        continue;
                    }
                };
                if to != next && !map.lines.contains(&(to, next, by)) {
                    map.lines.push((next, to, by));
                }
            }
            next += 1;
        }
        map.points.retain(|point| point.steps < cut);
        let kept = map.points.len();
        map.lines.retain(|&(from, to, _)| from < kept && to < kept);
        map
    }

    /// The steps of a shortest way from the solved cube to a point
    pub fn way(&self, to: usize) -> Vec<&str> {
        let mut way = Vec::new();
        let mut at = to;
        while let Some((before, by)) = self.points[at].from {
            way.push(self.by[by].as_str());
            at = before;
        }
        way.reverse();
        way
    }

    /// How many points lie at each distance from the solved cube
    pub fn rings(&self) -> Vec<usize> {
        let mut rings = vec![0; self.points.last().map_or(0, |point| point.steps) + 1];
        self.points.iter().for_each(|point| rings[point.steps] += 1);
        rings
    }

    /// What: where each point is drawn, in a circle of radius 1: the solved cube in the middle, each distance a ring round it.
    /// Why each ring is sorted by the points inside it: a point then lies near those it is joined to, and fewer lines cross.
    /// A map that is a single ring is drawn as one, so that it is seen to come back.
    pub fn places(&self) -> Vec<[f32; 2]> {
        let around = |i: usize, n: usize| i as f32 / n as f32 * std::f32::consts::TAU;
        let mut joined = vec![Vec::new(); self.points.len()];
        for &(a, b, _) in &self.lines {
            joined[a].push(b);
            joined[b].push(a);
        }
        for near in &mut joined {
            near.sort_unstable();
            near.dedup();
        }
        if self.points.len() > 2 && joined.iter().all(|near| near.len() == 2) {
            let (mut order, mut at, mut before) = (vec![0], joined[0][0], 0);
            while at != 0 {
                order.push(at);
                let next = if joined[at][0] == before { joined[at][1] } else { joined[at][0] };
                (before, at) = (at, next);
            }
            let mut places = vec![[0.0; 2]; self.points.len()];
            for (i, &point) in order.iter().enumerate() {
                let (s, c) = around(i, order.len()).sin_cos();
                places[point] = [s, -c];
            }
            return places;
        }
        let rings = self.rings();
        let mut angle = vec![0.0f32; self.points.len()];
        let mut places = vec![[0.0; 2]; self.points.len()];
        for ring in 1..rings.len() {
            let mut here: Vec<(f32, usize)> = (0..self.points.len())
                .filter(|&i| self.points[i].steps == ring)
                .map(|i| {
                    let inside = joined[i].iter().filter(|&&j| self.points[j].steps + 1 == ring);
                    let (x, y) = inside.fold((0.0, 0.0), |(x, y), &j| (x + angle[j].cos(), y + angle[j].sin()));
                    (if ring == 1 { i as f32 } else { y.atan2(x).rem_euclid(std::f32::consts::TAU) }, i)
                })
                .collect();
            here.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            // Turned so that the ring lies over the one inside it as well as it can
            let shift = if ring == 1 {
                0.0
            } else {
                here.iter().enumerate().map(|(n, (wanted, _))| wanted - around(n, here.len())).sum::<f32>() / here.len() as f32
            };
            for (n, &(_, i)) in here.iter().enumerate() {
                angle[i] = around(n, here.len()) + shift;
                let far = ring as f32 / (rings.len() - 1) as f32;
                places[i] = [angle[i].cos() * far, angle[i].sin() * far];
            }
        }
        places
    }
}

/// How many times an algorithm is done before the cube is as it was
pub fn order(alg: &str) -> usize {
    let mut cube = Cube::solved().apply(alg);
    let mut times = 1;
    while cube != Cube::solved() && times < 2000 {
        cube = cube.apply(alg);
        times += 1;
    }
    times
}

/// Where the 24 stickers of the edges are on the cube, and each place's number among them
const EDGES: [usize; 4] = [1, 3, 5, 7];

fn edge_place(sticker: usize) -> usize {
    sticker / 9 * 4 + EDGES.iter().position(|&cell| cell == sticker % 9).expect("an edge's sticker")
}

/// What: how many turns the cross is from done, for each of the 190,080 ways its four edges can lie. Why all of them at
/// once: walked from the solved one, ring after ring, it takes a moment, and then every answer is a look.
pub struct Cross {
    /// By the places of the four edges' stickers on the bottom, each of 24; 255: no such cube
    turns: Vec<u8>,
    /// Where each turn takes the sticker of each place
    moved: [[u8; 24]; 18],
}

/// The bottom's four edges: their stickers on it
const CROSS: [usize; 4] = [28, 30, 32, 34];

impl Cross {
    pub fn get() -> &'static Cross {
        static CROSS: OnceLock<Cross> = OnceLock::new();
        CROSS.get_or_init(Cross::walk)
    }

    fn key(places: [u8; 4]) -> usize {
        places.iter().fold(0, |key, &place| key * 24 + place as usize)
    }

    fn walk() -> Cross {
        let mut moved = [[0u8; 24]; 18];
        for (turn, moved) in TURNS.iter().zip(&mut moved) {
            let cube = Cube::solved().apply(turn);
            for (place, &sticker) in cube.stickers().iter().enumerate().filter(|(place, _)| EDGES.contains(&(place % 9))) {
                moved[edge_place(sticker as usize)] = edge_place(place) as u8;
            }
        }
        let start = CROSS.map(|sticker| edge_place(sticker) as u8);
        let mut turns = vec![u8::MAX; 24 * 24 * 24 * 24];
        turns[Cross::key(start)] = 0;
        let (mut ring, mut far) = (vec![start], 0);
        while !ring.is_empty() {
            far += 1;
            let mut next = Vec::new();
            for places in ring {
                for turn in &moved {
                    let to = places.map(|place| turn[place as usize]);
                    if turns[Cross::key(to)] == u8::MAX {
                        turns[Cross::key(to)] = far;
                        next.push(to);
                    }
                }
            }
            ring = next;
        }
        Cross { turns, moved }
    }

    fn places(cube: &Cube) -> Option<[u8; 4]> {
        let mut places = [0; 4];
        for (place, sticker) in places.iter_mut().zip(CROSS) {
            *place = edge_place(cube.stickers().iter().position(|&s| s as usize == sticker)?) as u8;
        }
        Some(places)
    }

    /// The fewest turns that make the cross on the bottom of an upright cube
    pub fn distance(&self, cube: &Cube) -> Option<usize> {
        let turns = self.turns[Cross::key(Cross::places(cube)?)];
        (turns != u8::MAX).then_some(turns as usize)
    }

    /// One of the shortest ways to make it
    pub fn best(&self, cube: &Cube) -> Option<Vec<&'static str>> {
        let mut places = Cross::places(cube)?;
        let mut left = self.distance(cube)? as u8;
        let mut way = Vec::new();
        while left > 0 {
            let step = (0..18).find(|&turn| self.turns[Cross::key(places.map(|place| self.moved[turn][place as usize]))] == left - 1)?;
            places = places.map(|place| self.moved[step][place as usize]);
            way.push(TURNS[step]);
            left -= 1;
        }
        Some(way)
    }

    /// What: ways to make it, the shortest first, up to `extra` turns longer than need be and `most` of them; each turn as its
    /// number in `TURNS`. Why the longer ones: the pairs after them may be so much shorter. [Claude Opus 5.6, 2026-12-24]
    pub fn ways(&self, cube: &Cube, extra: usize, most: usize) -> Vec<Vec<u8>> {
        let (Some(places), Some(nearest)) = (Cross::places(cube), self.distance(cube)) else { return Vec::new() };
        let mut all = Vec::new();
        for length in nearest..=nearest + extra {
            self.walk_on(places, length, &mut Vec::new(), most, &mut all);
        }
        all
    }

    /// Every way of exactly `left` more turns, no face turned twice in a row. [Claude Opus 5.6, 2026-12-24]
    fn walk_on(&self, places: [u8; 4], left: usize, turns: &mut Vec<u8>, most: usize, all: &mut Vec<Vec<u8>>) {
        let away = self.turns[Cross::key(places)] as usize;
        if away > left || all.len() >= most {
            return;
        }
        if left == 0 {
            all.push(turns.clone());
            return;
        }
        for turn in 0..18u8 {
            // Two opposite faces turned one after the other are the same either way round
            if turns.last().is_some_and(|last| last / 3 == turn / 3 || last / 3 == turn / 3 + 3) {
                continue;
            }
            turns.push(turn);
            self.walk_on(places.map(|place| self.moved[turn as usize][place as usize]), left - 1, turns, most, all);
            turns.pop();
        }
    }

    /// The distance of the cross of each colour (faces U R F D L B), and the hold that puts that colour at the bottom
    pub fn each_colour(&self, cube: &Cube) -> [Option<(usize, &'static str)>; 6] {
        std::array::from_fn(|colour| {
            let hold = ORIENTATIONS.into_iter().find(|hold| Cube::solved().apply(hold).color(3, 1, 1) as usize == colour)?;
            Some((self.distance(&held(cube, hold)?)?, hold))
        })
    }

    /// How many ways the four edges can lie at each distance
    pub fn rings(&self) -> Vec<usize> {
        let mut rings = Vec::new();
        for &turns in self.turns.iter().filter(|&&turns| turns != u8::MAX) {
            if rings.len() <= turns as usize {
                rings.resize(turns as usize + 1, 0);
            }
            rings[turns as usize] += 1;
        }
        rings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a map lacks points, has lines that lead elsewhere, or a way that is not one. The sizes are known: U alone
    /// goes round in 4, R2 and U2 make 12 positions, one algorithm a ring of its order. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn small_maps_are_whole() {
        for (steps, points, rings) in [
            (vec!["U"], 4, vec![1, 1, 1, 1]),
            (vec!["U", "U'"], 4, vec![1, 2, 1]),
            (vec!["R2", "U2"], 12, vec![1, 2, 2, 2, 2, 2, 1]),
            (vec!["R U R' U'"], 6, vec![1; 6]),
            (vec!["R2", "L2", "U2", "D2"], 192, vec![]),
        ] {
            let map = Map::of(&steps, 5000);
            assert!(map.whole, "{steps:?}");
            if !rings.is_empty() {
                assert_eq!((map.points.len(), map.rings()), (points, rings), "{steps:?}");
            }
            for &(from, to, by) in &map.lines {
                assert_eq!(map.points[from].cube.apply(&map.by[by]), map.points[to].cube);
            }
            for (i, point) in map.points.iter().enumerate() {
                let way = map.way(i);
                assert_eq!((way.len(), &Cube::solved().apply(&way.join(" "))), (point.steps, &point.cube));
            }
            let places = map.places();
            assert!(places.iter().all(|[x, y]| x.hypot(*y) <= 1.001));
            for i in 0..places.len() {
                assert!(
                    (0..i).all(|j| (places[i][0] - places[j][0]).hypot(places[i][1] - places[j][1]) > 1e-3),
                    "{steps:?}: two at one place"
                );
            }
        }
        // Too large to be walked whole: the nearest points, and it says so
        let map = Map::of(&TURNS, 262);
        assert_eq!((map.whole, map.rings()), (false, vec![1, 18, 243]));
        assert_eq!(Map::of(&TURNS, 420).rings(), [1, 18, 243], "no part of a ring");
    }

    #[test]
    fn an_algorithm_comes_back_after_its_order() {
        assert_eq!(["R", "R2", "R U R' U'", "R U", "R U R' U R U2 R'", "R U2 D' B D'"].map(order), [4, 2, 6, 105, 6, 1260]);
    }

    /// Breaks if a distance is wrong: how many crosses lie at each is known, and a shortest way must be as long as told and
    /// lead to the cross. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_cross_is_never_more_than_eight_turns_away() {
        let cross = Cross::get();
        assert_eq!(cross.rings(), [1, 15, 158, 1394, 9809, 46381, 97254, 34966, 102]);
        for scramble in
            ["", "F2", "R U R' U'", "D2 F2 D F D F' D' F' D' F' D F' R F' R'", "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"]
        {
            let cube = Cube::solved().apply(scramble);
            let best = cross.best(&cube).unwrap();
            assert_eq!(Some(best.len()), cross.distance(&cube), "{scramble}");
            assert!(cube_core::cross(&cube.apply(&best.join(" ")), false), "{scramble}: {best:?}");
        }
        // Every way told is one, no two are the same, and the shortest come first
        let cube = Cube::solved().apply("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2");
        let ways = cross.ways(&cube, 1, 500);
        assert_eq!(ways[0].len(), cross.distance(&cube).unwrap());
        for (i, way) in ways.iter().enumerate() {
            let turns: Vec<&str> = way.iter().map(|&turn| TURNS[turn as usize]).collect();
            assert!(cube_core::cross(&cube.apply(&turns.join(" ")), false), "{turns:?}");
            assert!(ways[..i].iter().all(|other| other != way && other.len() <= way.len()));
        }
        // An F2 leaves the back's cross alone and is one turn away from every other; each is asked for from its own side
        let each = cross.each_colour(&Cube::solved().apply("F2"));
        assert_eq!(each.map(|found| found.unwrap().0), [1, 1, 1, 1, 1, 0]);
        for (colour, found) in cross.each_colour(&Cube::solved().apply("R U F")).iter().enumerate() {
            let (turns, hold) = found.unwrap();
            assert!(turns <= 3, "{colour}: {turns} with {hold:?}");
        }
    }
}
