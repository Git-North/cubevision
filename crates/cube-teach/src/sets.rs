//! The sets of algorithms, read from `data/algorithms.txt`. Why a text file: it is read by people, compared line by line
//! when it is brought up to date (see `examples/import.rs`), and compiled in. [Claude Opus 5.6, 2026-12-23]

use std::sync::OnceLock;

use cube_core::{Cube, Family, ORIENTATIONS, format_alg, invert_alg, parse_alg};

use crate::goal::{Goal, Slot, TOP_TURNS, held, two_layers_but};

/// Who a set is for
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Beginner,
    Intermediate,
    Advanced,
    Expert,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    /// Its short name in the set's file ("t-3")
    pub id: String,
    pub name: String,
    /// What cases it is learnt with ("Pi", "P shapes")
    pub group: String,
    /// The first one is the one to learn; each solves the case of the first, after a turn of the top at most
    pub algs: Vec<String>,
}

impl Case {
    /// The cube this case is seen on, white on top and green in front: what its first algorithm solves
    pub fn cube(&self) -> Cube {
        before(&self.algs[0])
    }
}

/// What: the cube `alg` solves, white on top and green in front as it starts. Why every hold is tried for its end: an
/// algorithm may turn the whole cube on its way, and undone from the wrong hold it opens another slot than its own.
/// [Claude Opus 5.6, 2026-12-23]
pub fn before(alg: &str) -> Cube {
    let undone = undone(alg);
    Cube::solved().apply(&undone)
}

/// An algorithm undone: first the turn of the whole cube to the hold it ends in, so that it is back upright at its start
fn undone(alg: &str) -> String {
    let back = invert_alg(alg);
    let home = |start: &Cube| (0..6).all(|face| start.stickers()[face * 9 + 4] as usize == face * 9 + 4);
    let end = ORIENTATIONS.iter().find(|end| home(&Cube::solved().apply(end).apply(&back))).unwrap_or(&"");
    format!("{end} {back}")
}

/// The turns that make, on a solved cube held white on top and green in front, the cube `alg` solves: turns of the faces
/// only, so that it is still held so after them. [Claude Opus 5.6, 2026-12-23]
pub fn set_up(alg: &str) -> String {
    format_alg(&once(&parse_alg(&plain(&undone(alg))).moves))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Set {
    pub id: String,
    pub name: String,
    pub level: Level,
    pub goal: Goal,
    /// The slot still open when its algorithms start; None: the first two layers are done
    pub open: Option<Slot>,
    /// What it is for, in a sentence or two
    pub about: String,
    pub cases: Vec<Case>,
}

impl Set {
    /// What: the case an upright cube shows, and the turn of the top that brings it to where its algorithms start. Why each
    /// first algorithm is tried and no table of patterns kept: what solves a cube is its case, by definition.
    pub fn recognise(&self, cube: &Cube) -> Option<(&Case, &'static str)> {
        if !two_layers_but(cube, self.open) {
            return None;
        }
        self.cases.iter().find_map(|case| self.goal.solved_by(cube, &case.algs[0]).map(|turn| (case, turn)))
    }

    /// What: the same for a cube held anyhow, its cross of any colour: the case, the hold it is recognised in (a turn of the
    /// whole cube) and the turn of the top. Why: a solve is followed with the centres where they started, and most cubers
    /// have white at the bottom.
    pub fn recognise_any(&self, cube: &Cube) -> Option<(&Case, &'static str, &'static str)> {
        ORIENTATIONS.iter().find_map(|hold| self.recognise(&held(cube, hold)?).map(|(case, turn)| (case, *hold, turn)))
    }

    /// What: every mark this case can show: each turn of the top before it, and each in which the layers under it may stand.
    fn marks(&self, case: &Case) -> Vec<Vec<u8>> {
        let cube = case.cube();
        let mut marks = Vec::new();
        for held in TOP_TURNS {
            // The whole cube turned about the vertical, then the bottom's own pieces named anew: a turn of the top that the
            // goal does not see. Only for a set that starts with both layers done
            let under = if self.open.is_none() { Cube::solved().apply(held) } else { Cube::solved() };
            let stickers = under.stickers();
            let turned = Cube::from_stickers(cube.stickers().map(|s| stickers.iter().position(|&t| t == s).unwrap_or(0) as u8));
            marks.extend(TOP_TURNS.iter().map(|turn| self.goal.mark(&turned.apply(turn), self.open)));
        }
        marks.sort_unstable();
        marks.dedup();
        marks
    }

    /// What: how often a case comes up, as so many cubes out of how many, all being as likely. None where the set's start is
    /// not one that comes by chance. Why counted, not written in the file: it is right by construction.
    pub fn chance(&self, case: &Case) -> Option<(usize, usize)> {
        let all = match (self.goal, self.id.as_str()) {
            (Goal::TwoLayers, _) => 150,
            (Goal::EdgesUp, _) if self.open.is_none() => 8,
            (Goal::TopUp, "ocll") => 27,
            (Goal::TopUp, _) if self.open.is_none() => 216,
            (Goal::Corners, "pll-corners") => 24,
            (Goal::Corners | Goal::BlockCorners, _) => 27 * 24,
            (Goal::Solved, "zbll") => 27 * 288,
            (Goal::Solved, "epll") => 12,
            (Goal::Solved, _) => 288,
            _ => return None,
        };
        let shown = self.marks(case).len();
        // The edges' set is met with the corners done: a turn of the top is not a case of its own there
        Some((if self.id == "epll" { shown / 4 } else { shown }, all))
    }

    pub fn case(&self, id: &str) -> Option<&Case> {
        self.cases.iter().find(|case| case.id == id)
    }
}

pub(crate) fn level(word: &str) -> Option<Level> {
    Some(match word {
        "beginner" => Level::Beginner,
        "intermediate" => Level::Intermediate,
        "advanced" => Level::Advanced,
        "expert" => Level::Expert,
        _ => return None,
    })
}

fn goal(word: &str) -> Option<Goal> {
    Some(match word {
        "two-layers" => Goal::TwoLayers,
        "edges-up" => Goal::EdgesUp,
        "top-up" => Goal::TopUp,
        "corners" => Goal::Corners,
        "block-corners" => Goal::BlockCorners,
        "solved" => Goal::Solved,
        _ => return None,
    })
}

/// A slot's word in the file; the outer None is a word that is none
fn slot(word: &str) -> Option<Option<Slot>> {
    Some(match word {
        "-" => None,
        "front-right" => Some(Slot::FrontRight),
        "front-left" => Some(Slot::FrontLeft),
        "back-left" => Some(Slot::BackLeft),
        "back-right" => Some(Slot::BackRight),
        _ => return None,
    })
}

/// What: the sets of a text. A set starts with `= id | name | level | goal | open slot | about`; each line after it is a
/// case, `id | name | group | algorithm ; algorithm`; `#` starts a remark. A line that is none of these is an error, told
/// with its number.
pub fn parse(text: &str) -> Result<Vec<Set>, String> {
    let mut sets: Vec<Set> = Vec::new();
    for (i, line) in text.lines().enumerate().filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#')) {
        let wrong = || format!("line {}: {line}", i + 1);
        let (head, line) = line.strip_prefix('=').map_or((false, line), |rest| (true, rest));
        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
        if head {
            let [id, name, how, to, open, about] = parts[..] else { return Err(wrong()) };
            let (level, goal, open) = (level(how).ok_or_else(wrong)?, goal(to).ok_or_else(wrong)?, slot(open).ok_or_else(wrong)?);
            sets.push(Set { id: id.into(), name: name.into(), level, goal, open, about: about.into(), cases: Vec::new() });
        } else {
            let ([id, name, group, algs], Some(set)) = (&parts[..], sets.last_mut()) else { return Err(wrong()) };
            let algs: Vec<String> = algs.split(';').map(|alg| alg.trim().to_owned()).collect();
            if algs.iter().any(String::is_empty) {
                return Err(wrong());
            }
            set.cases.push(Case { id: (*id).into(), name: (*name).into(), group: (*group).into(), algs });
        }
    }
    Ok(sets)
}

/// What the algorithms' source asks to be shown with them: its licence. Why in the program too: whoever packs it, the
/// notice goes with the algorithms it holds. [Claude Opus 5.6, 2026-12-23]
pub const NOTICE: &str = include_str!("../data/LICENSE-algsets.txt");

/// The sets that come with the program
pub fn sets() -> &'static [Set] {
    static SETS: OnceLock<Vec<Set>> = OnceLock::new();
    SETS.get_or_init(|| parse(include_str!("../data/algorithms.txt")).expect("the algorithms' file, tested"))
}

pub fn set(id: &str) -> Option<&'static Set> {
    sets().iter().find(|set| set.id == id)
}

/// What: an algorithm written one way: its moves as this program writes them, without the turns of the top at its two
/// ends, which depend on how the cube is held. None when a part of it is no move, or nothing is left.
pub fn tidy(alg: &str) -> Option<String> {
    let parsed = parse_alg(alg);
    if !parsed.invalid.is_empty() {
        return None;
    }
    let turns_top = |m: &cube_core::Move| m.family == Family::U && (m.from, m.to) == (1, 1);
    let mut moves = &parsed.moves[..];
    while let [first, rest @ ..] = moves
        && turns_top(first)
    {
        moves = rest;
    }
    while let [rest @ .., last] = moves
        && turns_top(last)
    {
        moves = rest;
    }
    let moves = once(moves);
    (!moves.is_empty()).then(|| format_alg(&moves))
}

/// The same layers turned twice in a row, turned once: "U' U'" is a U2
fn once(moves: &[cube_core::Move]) -> Vec<cube_core::Move> {
    let mut once: Vec<cube_core::Move> = Vec::new();
    for m in moves {
        match once.last_mut() {
            Some(last) if (last.family, last.from, last.to, last.style) == (m.family, m.from, m.to, m.style) => {
                last.turns = (last.turns + m.turns) % 4;
                if last.turns == 0 {
                    once.pop();
                }
            }
            _ => once.push(*m),
        }
    }
    once
}

/// What a turn is made of: the faces turned, each its way or against it, then the whole cube's turn
type MadeOf = (&'static [(char, bool)], Option<(&'static str, bool)>);

/// What: an algorithm in turns of the six faces only, the cube never turned whole: a wide turn is the turn of the face
/// opposite, a middle layer's that of the two faces beside it, and each face after that is named by where it really is.
/// Why: who sets a case up from a turned cube no longer holds it as the picture shows. [Claude Opus 5.6, 2026-12-23]
pub fn plain(alg: &str) -> String {
    let faces: Vec<String> = plain_each(alg).into_iter().map(|(_, faces)| faces).filter(|faces| !faces.is_empty()).collect();
    faces.join(" ")
}

/// What: the same turn by turn: each as written, and the turns of the faces it is made of (none for a turn of the whole cube,
/// two for a middle layer's). Why: a camera tells turns of the faces, and an algorithm is followed on its own turns.
/// [Claude Opus 5.6, 2026-12-24]
pub fn plain_each(alg: &str) -> Vec<(String, String)> {
    let made_of = |m: &cube_core::Move| -> MadeOf {
        let wide = m.to == 2 && m.from == 1;
        match (m.family, wide) {
            (Family::R, true) => (&[('L', true)], Some(("x", true))),
            (Family::L, true) => (&[('R', true)], Some(("x", false))),
            (Family::U, true) => (&[('D', true)], Some(("y", true))),
            (Family::D, true) => (&[('U', true)], Some(("y", false))),
            (Family::F, true) => (&[('B', true)], Some(("z", true))),
            (Family::B, true) => (&[('F', true)], Some(("z", false))),
            (Family::M, _) => (&[('R', true), ('L', false)], Some(("x", false))),
            (Family::E, _) => (&[('U', true), ('D', false)], Some(("y", false))),
            (Family::S, _) => (&[('F', false), ('B', true)], Some(("z", true))),
            (Family::X, _) => (&[], Some(("x", true))),
            (Family::Y, _) => (&[], Some(("y", true))),
            (Family::Z, _) => (&[], Some(("z", true))),
            (Family::R, _) => (&[('R', true)], None),
            (Family::L, _) => (&[('L', true)], None),
            (Family::U, _) => (&[('U', true)], None),
            (Family::D, _) => (&[('D', true)], None),
            (Family::F, _) => (&[('F', true)], None),
            (Family::B, _) => (&[('B', true)], None),
        }
    };
    let written = |name: &str, turns: u8, along: bool| {
        let turns = if along { turns } else { (4 - turns) % 4 };
        format!("{name}{}", ["", "", "2", "'"][turns as usize])
    };
    let (mut held, mut out) = (Cube::solved(), Vec::new());
    for m in parse_alg(alg).moves {
        let (faces, whole) = made_of(&m);
        let mut turned = Vec::new();
        for &(face, along) in faces {
            // The face at this side now, named by its centre
            let side = cube_core::FACES.iter().position(|&f| f == face).unwrap_or(0);
            turned.push(written(&cube_core::FACES[held.color(side, 1, 1) as usize].to_string(), m.turns, along));
        }
        out.push((cube_core::format_move(&m), turned.join(" ")));
        if let Some((turn, along)) = whole {
            held = held.apply(&written(turn, m.turns, along));
        }
    }
    out
}

/// How long an algorithm is: its turns, a turn of the whole cube not counted
pub fn length(alg: &str) -> usize {
    parse_alg(alg).moves.iter().filter(|m| !matches!(m.family, Family::X | Family::Y | Family::Z)).count()
}

/// What: how many turns of a face an algorithm is worth: a middle layer's turn is two, of the faces on its two sides. Why:
/// a filmed solve is counted this way, as the camera sees the faces turn against the centres.
pub fn face_turns(alg: &str) -> usize {
    length(alg) + parse_alg(alg).moves.iter().filter(|m| matches!(m.family, Family::M | Family::E | Family::S)).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goal::upright;

    /// Breaks if an algorithm that turns the whole cube is undone from the wrong hold: it then opens another slot.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn an_algorithm_is_undone_from_the_hold_it_ends_in() {
        for (alg, plain) in
            [("y U' L' U L", "U' F' U F"), ("R U R'", "R U R'"), ("x R2 D2 R U R' D2 R U' R x'", "x R2 D2 R U R' D2 R U' R x'")]
        {
            assert_eq!(before(alg), before(plain), "{alg}");
            assert_eq!(Cube::solved().apply(&set_up(alg)), before(alg), "{alg}: {}", set_up(alg));
            assert_eq!(upright(&before(alg).apply(alg)), Some(Cube::solved()), "{alg}");
        }
    }

    /// Breaks if a case is only recognised with the last layer white: the same T, on a cube solved from the white side up.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_case_is_recognised_whatever_the_cross() {
        let pll = set("pll").unwrap();
        for cross in ["", "x2", "x", "z'"] {
            // Turned over, the T made, turned back: the last layer is on another side
            let cube = Cube::solved().apply(cross).apply("R U R' U' R' F R2 U' R' U' R U R' F'").apply(&invert_alg(cross));
            let (case, hold, turn) = pll.recognise_any(&cube).unwrap_or_else(|| panic!("{cross}: no case"));
            assert_eq!(case.id, "t", "{cross}");
            let end = cube.apply(hold).apply(turn).apply(&case.algs[0]);
            assert!(TOP_TURNS.iter().any(|turn| end.apply(turn).colors().chunks(9).all(|face| face.iter().all(|c| *c == face[0]))));
            assert!(crate::goal::last_layer_up(&cube).is_some());
        }
        assert!(pll.recognise_any(&Cube::solved().apply("R U F")).is_none());
    }

    /// Breaks if the turns of the top at an algorithm's ends are kept, or one that is not only moves is taken.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn algorithms_are_written_one_way() {
        assert_eq!(tidy("U2 (R U R' U') R' F R2' U"), Some("R U R' U' R' F R2".into()));
        assert_eq!((tidy("U U'"), tidy("R banana")), (None, None));
        assert_eq!(tidy("y U R U'"), Some("y U R".into()));
        assert_eq!(tidy("R U' U' R2 R2 L"), Some("R U2 L".into()));
        assert_eq!((length("x R U2 R' x'"), length("M2 U M2")), (3, 3));
        assert_eq!((face_turns("x R U2 R' x'"), face_turns("M2 U M2"), face_turns("r U r'")), (3, 5, 3));
    }

    /// Breaks if a turn is not made of the faces told, for any turn there is, alone or after the cube was turned. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn an_algorithm_is_told_in_plain_turns() {
        let same = |alg: &str| upright(&Cube::solved().apply(alg)) == Some(Cube::solved().apply(&plain(alg)));
        for family in ["R", "L", "U", "D", "F", "B", "r", "l", "u", "d", "f", "b", "Rw", "M", "E", "S", "x", "y", "z"] {
            for amount in ["", "2", "'"] {
                assert!(same(&format!("{family}{amount}")), "{family}{amount}: {}", plain(&format!("{family}{amount}")));
                assert!(same(&format!("x y' R U {family}{amount} F z L")), "{family}{amount} on a turned cube");
            }
        }
        assert_eq!((plain("r U r'"), plain("x R")), ("L F L'".into(), "R".into()));
        let each = plain_each("x M2 U");
        let each: Vec<(&str, &str)> = each.iter().map(|(turn, faces)| (turn.as_str(), faces.as_str())).collect();
        assert_eq!(each, [("x", ""), ("M2", "R2 L2"), ("U", "B")], "after x and M2 the blue side is on top");
    }

    /// Breaks if a line of the file that says nothing known is passed over in silence. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_line_that_is_wrong_is_told() {
        let head = "= a | A | beginner | solved | - | About\n";
        assert_eq!(parse(&format!("# said\n\n{head}1 | One | g | R U ; U R")).unwrap()[0].cases[0].algs, ["R U", "U R"]);
        for wrong in
            ["= a | A | easy | solved | - | About", "1 | One | g | R", &format!("{head}1 | One | R U"), &format!("{head}1 | One | g | R ;")]
        {
            assert!(parse(wrong).unwrap_err().contains("line"), "{wrong}");
        }
    }
}
