//! What a filmed solve teaches: how its cross compares with the shortest one, which case each step of the last layer was,
//! and a way to do it next to the one taken. [Claude Opus 5.6, 2026-12-23]

use cube_core::Cube;
use cube_decode::pipeline::VisionResult;
use cube_decode::present::leading_rotation;
use cube_decode::reconstruct::Phase;
use cube_teach::{Case, Set, face_turns, set};

use crate::map_window::{COLOURS, CrossFound, cross_of};
use crate::replay::{Replay, stages};

/// A step of the solve that was one of the known cases
#[derive(Clone, Debug, PartialEq)]
pub struct Met {
    pub set: &'static Set,
    pub case: &'static Case,
    /// Face turns it took
    pub taken: u32,
    /// The step's name
    pub step: &'static str,
}

impl Met {
    /// The step in words: the case, and what it took next to the way most use. Its step's name only where the case's does not
    /// begin with it ("OLL: OLL 24"). [Claude Opus 5.6, 2026-12-23]
    pub fn words(&self) -> String {
        let usual = face_turns(&self.case.algs[0]);
        let turns = |n: usize| if n == 1 { "1 turn".to_owned() } else { format!("{n} turns") };
        let name = &self.case.name;
        let name = if name.starts_with(self.step) { name.clone() } else { format!("{}: {name}", self.step) };
        let taken = self.taken as usize;
        if taken == usual {
            return format!("{name}. You used {}, as many as the usual algorithm.", turns(taken));
        }
        format!("{name}. You used {} and the usual algorithm has {}.", turns(taken), turns(usual))
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lesson {
    pub cross: Option<CrossFound>,
    pub met: Vec<Met>,
}

/// The cross in words: its turns and the shortest one's, and a nearer one of another colour when it would have saved much
pub fn cross_words(found: &CrossFound) -> String {
    let (made, best) = (found.made.len(), found.best.len());
    let colour = COLOURS[found.colour];
    let mut words = if made <= best {
        format!("The {colour} cross took {made} turns: there is no shorter one.")
    } else {
        format!("The {colour} cross took {made} turns. The shortest takes {best}: {}", found.written)
    };
    let (other, turns) = found.nearest;
    if other != found.colour && turns + 2 <= best {
        words.push_str(&format!(". The {} one was only {turns} away", COLOURS[other]));
    }
    words
}

/// What: what a solve can teach. Why only the last pair is looked up: the sets know a pair with all else done, and before
/// that the other slots are still open.
pub fn lesson(replay: &Replay, result: &VisionResult) -> Lesson {
    let start: Cube = replay.cube_at(0);
    let mut met = Vec::new();
    for stage in stages(&result.reconstruction).iter().filter(|stage| stage.moves > 0) {
        let sets: &[&str] = match stage.phase {
            Phase::F2l4 => &["f2l", "f2l-left", "f2l-back-left", "f2l-back-right"],
            Phase::Oll => &["oll"],
            Phase::Pll => &["pll"],
            _ => continue,
        };
        // Half a millisecond on: the stage starts on the turn that ended the one before
        let cube = replay.cube_at(if stage.from <= result.reconstruction.start { 0 } else { replay.moves_at(stage.from + 0.5) });
        let found = sets.iter().filter_map(|id| set(id)).find_map(|set| set.recognise_any(&cube).map(|(case, _, _)| (set, case)));
        if let Some((set, case)) = found {
            met.push(Met { set, case, taken: stage.moves, step: if stage.phase == Phase::F2l4 { "Last pair" } else { stage.name() } });
        }
    }
    let mut cross = cross_of(&start, &replay.turns);
    if let Some(found) = &mut cross {
        found.written = written_from(&leading_rotation(&result.reconstruction.solution).0, &found.best);
    }
    Lesson { cross, met }
}

/// What: turns named by the centres' colours, written as a cuber holding the cube after `rotation` would: the rotation
/// first, then each face by where it is then. Why: the solve itself is written so, and the two are read side by side. [Claude Opus 5.6, 2026-12-23]
fn written_from(rotation: &str, turns: &[String]) -> String {
    let held = Cube::solved().apply(rotation);
    let letter = |turn: &String| {
        let centre = "URFDLB".find(&turn[..1]).unwrap_or(0);
        let face = (0..6).find(|&face| held.color(face, 1, 1) as usize == centre).unwrap_or(centre);
        format!("{}{}", &"URFDLB"[face..=face], &turn[1..])
    };
    let turns: Vec<String> = turns.iter().map(letter).collect();
    format!("{rotation} {}", turns.join(" ")).trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(scramble: &str, turns: &str) -> Option<CrossFound> {
        let turns: Vec<String> = turns.split_whitespace().map(str::to_owned).collect();
        cross_of(&Cube::solved().apply(scramble), &turns)
    }

    /// Breaks if a cross is not found, its shortest way does not make it, or it is named with the wrong faces.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_cross_is_compared_with_the_shortest_one() {
        // A detour of a white cross: two turns more than needed
        let found = of("F R U", "D D' U' R' F' L").unwrap();
        assert_eq!((found.best.len(), *found.left.last().unwrap()), (found.left[0], 0));
        let end = Cube::solved().apply("F R U").apply(&found.best.join(" "));
        assert_eq!(cube_teach::Cross::get().each_colour(&end)[found.colour].unwrap().0, 0, "{:?}", found.best);
        assert!(cross_words(&found).contains(COLOURS[found.colour]));
        assert_eq!(of("F R U B L D", "U"), None);
        assert_eq!(written_from("z2", &["U2".into(), "R'".into(), "F".into()]), "z2 D2 L' F");
        let shortest = written_from("x y", &found.best);
        let end = Cube::solved().apply("F R U").apply(&shortest);
        assert_eq!(cube_teach::Cross::get().each_colour(&cube_teach::upright(&end).unwrap())[found.colour].unwrap().0, 0, "{shortest}");
        let straight = of("R", "R'").unwrap();
        assert!(cross_words(&straight).contains("no shorter one"), "{}", cross_words(&straight));
    }

    /// Breaks if the example's last layer is not told as the cases it is. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_examples_steps_are_recognised() {
        let example = crate::example::shown().result;
        let lesson = lesson(&Replay::new(crate::example::SCRAMBLE, &example), &example);
        assert_eq!(lesson.cross.as_ref().map(|found| found.made.len()), Some(6));
        let steps: Vec<(&str, &str)> = lesson.met.iter().map(|met| (met.step, met.set.id.as_str())).collect();
        assert_eq!(steps.iter().map(|step| step.0).collect::<Vec<_>>(), ["Last pair", "OLL", "PLL"], "{steps:?}");
        for met in &lesson.met {
            assert!(met.words().contains(&met.case.name) && met.taken > 0, "{}", met.words());
        }
        let words: Vec<String> = lesson.met.iter().map(Met::words).collect();
        assert_eq!(words[1], "OLL 24 (T). You used 8 turns, as many as the usual algorithm.");
        assert!(words[2].starts_with("PLL: Ub Permutation. You used 12 turns and the usual"), "{}", words[2]);
    }
}
