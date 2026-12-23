//! That what the chapters on the graph say is true, where it can be counted here. [Claude Opus 5.6, 2026-12-23]

use cube_core::Cube;
use cube_teach::map::{TURNS, order};
use cube_teach::{Cross, Map, Part, chapters};

fn told(words: &str) -> bool {
    let texts = chapters().iter().flat_map(|chapter| &chapter.parts);
    texts.into_iter().any(|part| matches!(part, Part::Text(text) if text.contains(words)))
}

/// Breaks if a chapter's map cannot be drawn, or one that is told to be whole is not.
#[test]
fn every_map_of_the_chapters_can_be_drawn() {
    let mut maps = 0;
    for chapter in chapters() {
        for part in &chapter.parts {
            let Part::Map { steps, words } = part else { continue };
            assert!(steps.iter().all(|step| cube_core::parse_alg(step).invalid.is_empty()) && !words.is_empty(), "{}", chapter.id);
            let map = Map::of(&steps.iter().map(String::as_str).collect::<Vec<_>>(), 420);
            assert_eq!(map.whole, steps.len() < 18, "{words}");
            maps += 1;
        }
    }
    assert!(maps >= 8);
}

/// Breaks if a number the chapters tell is not the one counted here.
#[test]
fn the_numbers_told_are_right() {
    // Turns on one side at a time, and the rings of the whole map
    assert!(told("four positions") && Map::of(&["U"], 99).points.len() == 4);
    assert!(told("twelve positions") && Map::of(&["R2", "U2"], 99).points.len() == 12);
    let rings = Map::of(&TURNS, 1 + 18 + 243 + 3240).rings();
    assert!(told("18 positions one turn away, 243 two turns away, 3,240 three turns away") && rings == [1, 18, 243, 3240]);
    assert!(
        told("R U R' U' has order six") && told("Sune also has order six") && order("R U R' U'") == 6 && order("R U R' U R U2 R'") == 6
    );
    assert!(told("R U has order 105") && order("R U") == 105);
    assert!(told("above 1,260") && order("R U2 D' B D'") == 1260);
    let cross = Cross::get().rings();
    assert!(told("190,080 ways") && cross.iter().sum::<usize>() == 190_080);
    assert!(told("only 102 of them need all eight") && cross.len() == 9 && cross[8] == 102);
    assert!(told("there are 192") && Map::of(&["R2", "L2", "U2", "D2"], 999).points.len() == 192);
    // Places and turnings of the last layer's pieces, only half of the placings and a sixth of the turnings being a cube's
    let factorial = |n: u64| (1..=n).product::<u64>();
    assert!(told("62,208 positions") && factorial(4) * factorial(4) / 2 * 3u64.pow(3) * 2u64.pow(3) == 62_208);
    assert!(told("After OLL there are 288") && factorial(4) * factorial(4) / 2 == 288);
    // The whole cube: corners, edges, and the same halves and sixths
    let whole = u128::from(factorial(8)) * 3u128.pow(7) * u128::from(factorial(12)) / 2 * 2u128.pow(11);
    assert!(told("43,252,003,274,489,856,000") && whole == 43_252_003_274_489_856_000);
    // The order matters for faces that touch, not for opposite ones
    let after = |alg: &str| Cube::solved().apply(alg);
    assert!(after("R U") != after("U R") && after("L R") == after("R L"));
}

/// Breaks if the chapter on the circles tells a number that is not so, or shows moves the cube beside it cannot turn.
/// [Claude Opus 5.6, 2026-12-23]
#[test]
fn what_is_told_of_the_circles_is_so() {
    let away = |alg: &str| Cube::solved().apply(alg).stickers().iter().enumerate().filter(|&(i, &s)| s as usize != i).count();
    assert!(told("After R and U, 32 stickers are away from home") && away("R U") == 32);
    assert!(told("down to 18") && away("R U R' U'") == 18);
    let shown: Vec<&str> = chapters()
        .iter()
        .flat_map(|chapter| &chapter.parts)
        .filter_map(|part| if let Part::Circles { moves, .. } = part { Some(moves.as_str()) } else { None })
        .collect();
    assert_eq!(shown, ["U R2 F'", "R U R' U'", ""]);
    // A grid of 16, and at most two colours on a side after half turns
    assert!(told("grid of 16 positions") && Map::of(&["L", "R"], 99).points.len() == 16);
}
