//! Where a cube is on its way through a plan: which turns are made, whether one is half made, and after a wrong one the way
//! back. Why from the cube's look and not from the turns told: a camera may see two turns as one or in the other order, and
//! pieces that look alike may have changed places unseen. [Claude Opus 5.6, 2026-12-24]

use std::collections::HashMap;

use cube_core::Cube;

use crate::pieces::{Pieces, Stickers, follows, turns};
use crate::plan::Plan;

/// The most wrong turns a way back is looked for
const BACK: usize = 3;

/// What a cube shows: a colour number for each sticker
pub type Shown = [u8; 54];

/// Where a cube is on its way
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// So many of the plan's turns are made
    At(usize),
    /// These are made, and a part of the next one, which these turns finish
    Within(usize, Vec<u8>),
    /// Turned wrongly: these turns lead to where so many are made
    Off(usize, Vec<u8>),
    /// Too far off to lead back: another plan is shorter
    Lost,
}

/// A plan's turns one after the other, with what the cube shows after each
#[derive(Clone, Debug)]
pub struct Route {
    /// The faces each turn as written is made of
    turns: Vec<Vec<u8>>,
    /// The cube before the first turn and after each
    cubes: Vec<Pieces>,
    /// The colour of each sticker of the solved cube
    look: Shown,
    shown: Vec<Shown>,
    /// The numbers of turns made at which a look comes up
    at: HashMap<Shown, Vec<usize>>,
}

/// What a cube shows whose stickers have these colours. [Claude Opus 5.6, 2026-12-24]
fn shown(cube: &Pieces, look: &Shown) -> Shown {
    cube.stickers().map(|sticker| look[sticker as usize])
}

impl Route {
    /// `start`: the cube the plan solves; `look`: the colour of each sticker once it is solved. [Claude Opus 5.6, 2026-12-24]
    pub fn new(start: Pieces, plan: &Plan, look: Shown) -> Route {
        let written: Vec<Vec<u8>> = plan.steps.iter().flat_map(|step| &step.turns).map(|turn| turn.faces.clone()).collect();
        let mut cubes = vec![start];
        for faces in &written {
            cubes.push(cubes[cubes.len() - 1].turned(faces));
        }
        let shown: Vec<Shown> = cubes.iter().map(|cube| shown(cube, &look)).collect();
        let mut at: HashMap<Shown, Vec<usize>> = HashMap::new();
        shown.iter().enumerate().for_each(|(made, shown)| at.entry(*shown).or_default().push(made));
        Route { turns: written, cubes, look, shown, at }
    }

    /// The cube once so many turns are made. [Claude Opus 5.6, 2026-12-24]
    pub fn cube(&self, made: usize) -> Cube {
        Cube::from_stickers(self.cubes[made.min(self.turns.len())].stickers())
    }

    /// How many turns there are. [Claude Opus 5.6, 2026-12-24]
    pub fn len(&self) -> usize {
        self.turns.len()
    }

    /// Whether there is nothing to turn. [Claude Opus 5.6, 2026-12-24]
    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Of the times a look comes up, the next one from `made` on, else the last before it. [Claude Opus 5.6, 2026-12-24]
    fn nearest(&self, now: &Shown, made: usize) -> Option<usize> {
        let at = self.at.get(now)?;
        at.iter().copied().find(|&at| at >= made).or(at.last().copied())
    }

    /// What: where a cube that shows `now` is, `made` turns having been made when it was last looked at.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn place(&self, now: &Shown, made: usize) -> Place {
        if let Some(at) = self.nearest(now, made) {
            return Place::At(at);
        }
        if let Some(place) = self.within(now, made) {
            return place;
        }
        // The turns nearest to where the cube was, one wrong turn before two
        let mut ring: Vec<(Vec<u8>, Shown)> = vec![(Vec::new(), *now)];
        for _ in 0..BACK {
            let mut next = Vec::new();
            for (way, shown) in &ring {
                for turn in (0..18u8).filter(|turn| follows(way.last().copied(), *turn)) {
                    let from: Stickers = turned(turn);
                    next.push(([&way[..], &[turn]].concat(), from.map(|sticker| shown[sticker as usize])));
                }
            }
            let there = next.iter().filter_map(|(way, shown)| Some((self.nearest(shown, made)?, way)));
            if let Some((to, way)) = there.min_by_key(|(to, _)| (to.abs_diff(made), *to < made)) {
                return Place::Off(to, way.clone());
            }
            ring = next;
        }
        Place::Lost
    }

    /// What: whether the next turn was made in part, or the wrong way: a half turn is two quarter turns to a camera, and a
    /// middle layer's turn is two faces, one after the other. [Claude Opus 5.6, 2026-12-24]
    fn within(&self, now: &Shown, made: usize) -> Option<Place> {
        let next = (made..self.turns.len()).find(|&turn| !self.turns[turn].is_empty())?;
        let faces = &self.turns[next];
        // Each face a quarter, half and three quarters round, or not at all
        for some in 1..4usize.pow(faces.len() as u32) {
            let amounts: Vec<usize> = (0..faces.len()).map(|i| some >> (2 * i) & 3).collect();
            let begun: Vec<u8> = faces.iter().zip(&amounts).filter(|(_, a)| **a > 0).map(|(m, &a)| m / 3 * 3 + a as u8 - 1).collect();
            if shown(&self.cubes[made].turned(&begun), &self.look) != *now {
                continue;
            }
            // The way there: a half turn may go either way, a quarter turn only its own
            let on_the_way = faces.iter().zip(&amounts).all(|(m, &a)| a == 0 || m % 3 == 1 || a as u8 == m % 3 + 1);
            let left = |(m, &a): (&u8, &usize)| (4 + (m % 3) as usize + 1 - a) % 4;
            let left: Vec<u8> = faces
                .iter()
                .zip(&amounts)
                .map(|(m, a)| (m, left((m, a))))
                .filter(|(_, left)| *left > 0)
                .map(|(m, left)| m / 3 * 3 + left as u8 - 1)
                .collect();
            return Some(if on_the_way { Place::Within(next, left) } else { Place::Off(next + 1, left) });
        }
        None
    }

    /// What the cube shows once so many turns are made. [Claude Opus 5.6, 2026-12-24]
    pub fn shown(&self, made: usize) -> &Shown {
        &self.shown[made.min(self.turns.len())]
    }
}

/// Where each sticker comes from in a turn. [Claude Opus 5.6, 2026-12-24]
fn turned(turn: u8) -> Stickers {
    static FROM: std::sync::OnceLock<[Stickers; 18]> = std::sync::OnceLock::new();
    FROM.get_or_init(|| turns().map(|turn| turn.stickers()))[turn as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algos::numbers;
    use crate::plan::{Does, Step, Turn};

    /// The usual colours. [Claude Opus 5.6, 2026-12-24]
    fn usual() -> Shown {
        std::array::from_fn(|i| (i / 9) as u8)
    }

    /// A route of turns as written, each with its faces, and the cube it solves. [Claude Opus 5.6, 2026-12-24]
    fn route(turns: &[&str]) -> (Route, Pieces) {
        let turns: Vec<Turn> = turns.iter().map(|faces| Turn { written: String::new(), faces: numbers(faces) }).collect();
        let all: Vec<u8> = turns.iter().flat_map(|turn| turn.faces.clone()).collect();
        let start = Pieces::solved().turned(&all).inverse();
        let plan = Plan { cube: 0, steps: vec![Step { does: Does::Fewest, hold: "", turns, free: 0 }] };
        (Route::new(start, &plan, usual()), start)
    }

    /// Breaks if a turn made is not noticed, one half made is called wrong, or a middle layer's two faces have to come in one
    /// order: the teacher would then send its cuber back for nothing. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn turns_made_and_half_made_are_followed() {
        let (route, start) = route(&["R", "U2", "R2 L2", "", "F'"]);
        let place = |turns: &str, made| route.place(&shown(&start.turned(&numbers(turns)), &usual()), made);
        assert_eq!((place("", 0), place("R", 0), place("R U2", 1)), (Place::At(0), Place::At(1), Place::At(2)));
        for (half, left) in [("R U", "U"), ("R U'", "U'")] {
            assert_eq!(place(half, 1), Place::Within(1, numbers(left)), "{half}");
        }
        for (some, left) in [("L", "R2 L"), ("R2", "L2"), ("L2 R", "R"), ("R L'", "R L'")] {
            assert_eq!(place(&format!("R U2 {some}"), 2), Place::Within(2, numbers(left)), "{some}");
        }
        // A turn of the whole cube shows nothing: the next turn of a face tells that it was made
        assert_eq!((place("R U2 R2 L2", 2), place("R U2 R2 L2 F'", 3)), (Place::At(3), Place::At(5)));
        assert_eq!(place("R U2 R2 L2 F", 3), Place::Off(5, numbers("F2")));
        assert_eq!((route.len(), route.is_empty(), route.cube(5)), (5, false, Cube::solved()));
        assert_eq!(route.shown(9), &usual());
    }

    /// Breaks if a wrong turn is not noticed, its way back does not lead back, or a cube far off is still led on.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_wrong_turn_has_a_way_back() {
        let (route, start) = route(&["R", "U", "F2", "D'", "L"]);
        let after = |turns: &str| start.turned(&numbers(turns));
        let place = |turns: &str, made| route.place(&shown(&after(turns), &usual()), made);
        assert_eq!(place("R'", 0), Place::Off(1, numbers("R2")), "the wrong way: on, not back");
        assert_eq!(place("R2", 0), Place::Off(1, numbers("R'")), "too far");
        assert_eq!(place("R B", 1), Place::Off(1, numbers("B'")));
        assert_eq!(place("R U", 0), Place::At(2), "two turns at once");
        assert_eq!(place("", 2), Place::At(0), "undone");
        for wrong in ["R B L", "R U B D L"] {
            let Place::Off(to, back) = place(wrong, 1) else { panic!("{wrong}") };
            assert_eq!(&shown(&after(wrong).turned(&back), &usual()), route.shown(to), "{wrong}");
        }
        assert_eq!(place("B D2 B R2 F L2 U", 1), Place::Lost);
    }

    /// Breaks if a cube is called wrong because two pieces nobody can tell apart are the other way round.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn pieces_that_look_alike_do_not_matter() {
        let plan = Plan::of_turns(0, &numbers("R U"));
        let start = Pieces::solved().turned(&numbers("U' R'"));
        let white = [0; 54];
        assert_eq!(Route::new(start, &plan, white).place(&white, 1), Place::At(1));
    }
}
