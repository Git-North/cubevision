//! The fewest turns for a scramble, and how long each step of the search takes.
//!
//!   cargo run --release -p cube-solve --example fewest -- "R U2 F' L D B2" ["another scramble" …]
//!
//! Why: to try a cube without the window, and to measure the search on a computer. [Claude Opus 5.6, 2026-12-24]

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use cube_core::Cube;
use cube_solve::fewest::{Ask, fewest};
use cube_solve::pieces::Pieces;
use cube_teach::map::TURNS;

/// Solves each scramble and prints every step of the search. [Claude Opus 5.6, 2026-12-24]
fn main() {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    for scramble in std::env::args().skip(1) {
        let cube = Pieces::of(Cube::solved().apply(&scramble).stickers()).expect("a scramble in turns of the faces");
        let (since, stop) = (Instant::now(), AtomicBool::new(false));
        println!("{scramble}");
        fewest(&Ask { cubes: vec![cube], all: true, first: Duration::from_millis(300), every: true, threads }, &stop, &|report| {
            let Some(best) = &report.best else { return };
            let turns: Vec<&str> = best.turns.iter().map(|&m| TURNS[m as usize]).collect();
            let word = if report.proven { "proven" } else { "so far" };
            println!(
                "{:7.2} s  {} turns {word}, none under {}: {}",
                since.elapsed().as_secs_f32(),
                turns.len(),
                report.none_under,
                turns.join(" ")
            );
        });
    }
}
