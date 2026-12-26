//! What: brings `data/algorithms.txt` up to date from a folder that holds the sources of the MIT-licensed package
//! `@moishy/algsets` (`scripts/update-algorithms.sh` fetches and checks them):
//!   cargo run -p cube-teach --example import -- <folder> > crates/cube-teach/data/algorithms.txt
//! Why not trusted as they are: each algorithm is played on the cube here, and one that does not solve its case is left
//! out and told on stderr. The files are read as text, never run. [Claude Opus 5.6, 2026-12-23]

use cube_core::Cube;
use cube_teach::{Case, Goal, Set, sets::parse, tidy, two_layers_but};

/// The most algorithms kept for a case: the source gives its most used ones first
const MOST: usize = 5;

/// A set to make: its file in the source, the heading it gets here, and for the slots' sets the slot's key in the source
const WANTED: [(&str, &str, &str); 12] = [
    (
        "pll",
        "pll | PLL | intermediate | solved | - | The last step of CFOP. The top is already yellow, and one of these 21 algorithms moves the pieces to where they belong. For most cubers this is the first full set they learn.",
        "",
    ),
    (
        "oll",
        "oll | OLL | intermediate | top-up | - | Turns the whole top yellow with one algorithm. There are 57 cases, so learn the two-step version first and then add these a group at a time.",
        "",
    ),
    (
        "f2l",
        "f2l | F2L | intermediate | two-layers | front-right | Puts a corner and its edge into the front right slot together. You can work most of these out yourself, so look a case up when your own way feels long.",
        "fr",
    ),
    (
        "f2l",
        "f2l-left | F2L, front left | intermediate | two-layers | front-left | The same 41 cases for the front left slot, so you don't have to turn the cube.",
        "fl",
    ),
    (
        "f2l",
        "f2l-back-left | F2L, back left | advanced | two-layers | back-left | The same 41 cases for the back left slot. You can't see this slot while you solve it, but you save turning the cube.",
        "bl",
    ),
    ("f2l", "f2l-back-right | F2L, back right | advanced | two-layers | back-right | The same 41 cases for the back right slot.", "br"),
    (
        "coll-epll",
        "coll | COLL | advanced | corners | - | For when the top edges are already yellow. It solves the four corners completely, and then only the edges are left to place.",
        "",
    ),
    (
        "wv",
        "wv | Winter Variation | advanced | top-up | front-right | Puts in the last pair and turns the top corners yellow at the same time. The pair has to be joined and the top edges already yellow.",
        "",
    ),
    (
        "sv",
        "sv | Summer Variation | expert | top-up | front-right | Like Winter Variation, for a last pair that's joined the other way round.",
        "",
    ),
    (
        "zbls",
        "zbls | ZBLS | expert | edges-up | front-right | Puts in the last pair and turns the top edges yellow at the same time, so that you can finish with ZBLL.",
        "",
    ),
    (
        "zbll",
        "zbll | ZBLL | expert | solved | - | Solves the whole last layer in one go when the top edges are already yellow. It has 472 cases, and few cubers learn them all.",
        "",
    ),
    (
        "eoll",
        "eoll | 2-look OLL: edges | beginner | edges-up | - | The first half of two-look OLL. These three cases make the yellow cross.",
        "",
    ),
];

/// The text between the next `"` after `from` and its closing one, and where it ends
fn quoted(text: &str, from: usize) -> Option<(&str, usize)> {
    let start = from + text[from..].find('"')? + 1;
    let end = start + text[start..].find('"')?;
    Some((&text[start..end], end + 1))
}

/// The algorithms of a list `[ … ]` that starts at or after `from`: its strings, but for those that name a source
fn list(text: &str, from: usize) -> Vec<&str> {
    let Some(start) = text[from..].find('[').map(|i| from + i) else { return Vec::new() };
    let end = start + text[start..].find(']').unwrap_or(0);
    let (mut at, mut out) = (start, Vec::new());
    while let Some((alg, next)) = quoted(text, at).filter(|&(_, next)| next <= end) {
        if !text[at..next].contains("source:") {
            out.push(alg);
        }
        at = next;
    }
    out
}

/// The cases of a source: each starts at its `id:`
fn cases<'a>(text: &'a str, slot: &str) -> Vec<(&'a str, &'a str, &'a str, Vec<&'a str>)> {
    let body = &text[text.find("cases: [").or(text.find("const CASES")).expect("the cases")..];
    let starts: Vec<usize> = body.match_indices(" id: \"").map(|(i, _)| i).collect();
    let mut out = Vec::new();
    for (n, &start) in starts.iter().enumerate() {
        let one = &body[start..starts.get(n + 1).copied().unwrap_or(body.len())];
        let field = |name: &str| one.find(name).and_then(|i| quoted(one, i)).map_or("", |(text, _)| text);
        let from = one.find("algs:").expect("its algorithms");
        let from = if slot.is_empty() { from } else { from + one[from..].find(&format!("{slot}:")).expect("the slot's") };
        out.push((field("id:"), field("name:"), field("subset:"), list(one, from)));
    }
    out
}

/// Whether the first algorithm of a case starts from where its set starts
fn starts_right(set: &Set, cube: &Cube) -> bool {
    two_layers_but(cube, set.open)
        && match set.goal {
            Goal::Solved if set.id == "pll" => Goal::TopUp.reached(cube),
            Goal::Solved | Goal::Corners => Goal::EdgesUp.reached(cube),
            _ => true,
        }
        && !set.goal.reached(cube)
}

/// The set its cases are taken from, its heading, and which cases
type Smaller = (&'static str, &'static str, fn(&Case) -> bool);

/// Sets made of cases of the others, for who learns the last layer in smaller steps: which cases of which set
const SMALLER: [Smaller; 3] = [
    (
        "oll",
        "ocll | 2-look OLL: corners | beginner | top-up | - | The second half of two-look OLL. Once you have the cross, these seven cases turn the corners yellow.",
        |case| Goal::EdgesUp.reached(&case.cube()),
    ),
    (
        "pll",
        "pll-corners | 2-look PLL: corners | beginner | corners | - | The first half of two-look PLL. It puts the corners in place by swapping two of them, either next to each other or diagonally.",
        |case| ["t", "y"].contains(&case.id.as_str()),
    ),
    (
        "pll",
        "epll | 2-look PLL: edges | beginner | solved | - | The second half of two-look PLL. The corners are in place, and these four cases finish the edges and solve the cube.",
        |case| Goal::Corners.reached(&case.cube()),
    ),
];

/// The names cubers give the seven corner cases, by an algorithm of each
const SHAPES: [(&str, &str); 7] = [
    ("Sune", "R U R' U R U2 R'"),
    ("Anti-Sune", "R U2 R' U' R U' R'"),
    ("H", "R U R' U R U' R' U R U2 R'"),
    ("Pi", "R U2 R2 U' R2 U' R2 U2 R"),
    ("Headlights", "R2 D R' U2 R D' R' U2 R'"),
    ("T", "r U R' U' r' F R F'"),
    ("Bowtie", "F' r U R' U' r' F R"),
];

fn shape(cube: &Cube) -> Option<&'static str> {
    SHAPES.iter().find(|(_, alg)| Goal::TopUp.solved_by(cube, alg).is_some()).map(|(name, _)| *name)
}

const ROUX: &str = "cmll | CMLL | advanced | block-corners | - | Solves the four top corners in Roux, after the two blocks. The middle slice and the top edges can be anywhere. For each case the app starts with the shortest algorithm it has.";

/// The heading of a set, by its id
fn headings(id: &str) -> &'static str {
    let all = WANTED.iter().map(|(_, heading, _)| *heading).chain(SMALLER.iter().map(|(_, heading, _)| *heading)).chain([ROUX]);
    all.into_iter().find(|heading| heading.split(" |").next() == Some(id)).expect("every set has one")
}

/// What: Roux's corners, 42 cases: for each, the shortest algorithms of all the sets that put the corners in their places
/// over two blocks. Why made here: the source has no such set, and a Roux solver need not keep the middle slice, so an
/// algorithm of any last layer set may serve.
fn roux(sets: &[Set]) -> Set {
    let heading = format!("= {ROUX}");
    let mut set = parse(&heading).expect(ROUX).remove(0);
    let last_layer = ["oll", "coll", "zbll", "pll"];
    let mut pool: Vec<&String> =
        sets.iter().filter(|set| last_layer.contains(&set.id.as_str())).flat_map(|set| &set.cases).flat_map(|case| &case.algs).collect();
    pool.sort_by_key(|alg| (cube_teach::length(alg) + alg.matches(['x', 'y', 'z']).count(), alg.len()));
    pool.dedup();
    let coll = sets.iter().find(|set| set.id == "coll").expect("coll");
    let pll = sets.iter().find(|set| set.id == "pll").expect("pll");
    let of_pll = pll.cases.iter().filter(|case| ["t", "y"].contains(&case.id.as_str()));
    let mut counts = std::collections::HashMap::new();
    for case in coll.cases.iter().chain(of_pll) {
        let cube = case.cube();
        let algs: Vec<String> =
            pool.iter().filter(|alg| set.goal.solved_by(&cube, alg).is_some()).take(4).map(|alg| (*alg).clone()).collect();
        let group = shape(&cube).unwrap_or("Turned up already");
        let n = counts.entry(group).and_modify(|n| *n += 1).or_insert(1);
        set.cases.push(Case { id: case.id.clone(), name: format!("{group} {n}"), group: group.into(), algs });
    }
    set
}

fn main() {
    let folder = std::env::args().nth(1).expect("usage: import <folder of the package's sources>");
    println!("# Algorithms cubers use, each checked on the cube (examples/import.rs says how this file is made).");
    println!("# Most are from @moishy/algsets, MIT licence, © Moshe Rosenberg; most were collected on SpeedCubeDB.");
    println!("# Turns of the top before and after an algorithm are left out: how you hold the cube decides them.");
    let mut sets: Vec<Set> = Vec::new();
    for (file, heading, slot) in WANTED {
        let text = std::fs::read_to_string(format!("{folder}/src/{file}/index.ts")).expect(file);
        let mut set = parse(&format!("= {heading}")).expect(heading).remove(0);
        for (id, name, group, algs) in cases(&text, slot) {
            // The source calls the Y permutation "U", which is another two's name
            let (id, name) = if (file, id) == ("pll", "U") { ("y", "Y Permutation") } else { (id, name) };
            let mut case = Case { id: id.into(), name: name.into(), group: group.into(), algs: Vec::new() };
            for alg in algs {
                let Some(tidied) = tidy(alg) else {
                    eprintln!("{} {id}: not moves: {alg}", set.id);
                    continue;
                };
                if case.algs.contains(&tidied) || case.algs.len() == MOST {
                    continue;
                }
                case.algs.push(tidied);
                let cube = case.cube();
                let right = if case.algs.len() == 1 {
                    starts_right(&set, &cube)
                } else {
                    set.goal.solved_by(&cube, case.algs.last().unwrap()).is_some()
                };
                if !right {
                    eprintln!("{} {id}: does not solve it: {}", set.id, case.algs.pop().unwrap());
                }
            }
            if case.algs.is_empty() {
                eprintln!("{} {id}: no algorithm left", set.id);
            } else if let Some((same, _)) = set.recognise(&case.cube()) {
                eprintln!("{} {id}: the same case as {}", set.id, same.id);
            } else {
                set.cases.push(case);
            }
        }
        sets.push(set);
    }
    for (from, heading, wanted) in SMALLER {
        let mut set = parse(&format!("= {heading}")).expect(heading).remove(0);
        let source = sets.iter().find(|set| set.id == from).expect(from);
        set.cases = source.cases.iter().filter(|case| wanted(case)).cloned().collect();
        sets.push(set);
    }
    sets.push(roux(&sets));
    for set in &mut sets {
        for case in &mut set.cases {
            // The shapes' own names, where the source has a number or a letter
            if ["oll", "ocll", "coll"].contains(&set.id.as_str())
                && let Some(shape) = Some(case.cube()).filter(|cube| Goal::EdgesUp.reached(cube)).and_then(|cube| shape(&cube))
            {
                case.group = shape.into();
                if set.id != "coll" {
                    case.name = format!("{} ({shape})", case.name);
                }
            }
            case.group = match case.group.as_str() {
                "epll" => "Edges only".into(),
                "Anti Sune" | "as" => "Anti-Sune".into(),
                "s" => "Sune".into(),
                "u" | "U" => "Headlights".into(),
                "l" | "L" => "Bowtie".into(),
                // "adjacent-swap": words, not a name
                other if other.contains('-') && other != "Anti-Sune" => other.replace('-', " "),
                other => other.into(),
            };
            if let Some(first) = case.group.get(..1) {
                case.group = format!("{}{}", first.to_uppercase(), &case.group[1..]);
            }
        }
    }
    sets.sort_by_key(|set| set.level);
    for set in &sets {
        eprintln!("{}: {} cases, {} algorithms", set.id, set.cases.len(), set.cases.iter().map(|case| case.algs.len()).sum::<usize>());
        println!("\n= {}", headings(&set.id));
        for case in &set.cases {
            println!("{} | {} | {} | {}", case.id, case.name, case.group, case.algs.join(" ; "));
        }
    }
}
