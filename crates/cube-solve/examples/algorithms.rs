//! Solves mixed cubes with algorithms, and tells how many turns and how long that takes.
//!
//!   cargo run --release -p cube-solve --example algorithms -- [cubes] [set …]
//!
//! Without sets, those a beginner has. Why: to see what a change to the search does to its solutions, and how often the usual
//! limit is too low. [Claude Opus 5.6, 2026-12-24]

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use cube_solve::algos::Allowed;
use cube_solve::pieces::Pieces;
use cube_solve::plan::plan;

/// Solves as many cubes as asked for with the sets named, and prints the sums. [Claude Opus 5.6, 2026-12-24]
fn main() {
    let mut words = std::env::args().skip(1);
    let count: usize = words.next().and_then(|n| n.parse().ok()).unwrap_or(20);
    let mut allowed = Allowed::default();
    let sets: Vec<String> = words.collect();
    if !sets.is_empty() {
        allowed.sets = sets.into_iter().collect();
    }
    let (mut turns, mut free, mut none, mut slowest, mut seed) = (Vec::new(), Vec::new(), 0, 0.0f32, 1u64);
    for _ in 0..count {
        let mix: Vec<u8> = (0..30)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as u8 % 18
            })
            .collect();
        let since = Instant::now();
        let planned = plan(&[Pieces::solved().turned(&mix)], &allowed, &AtomicBool::new(false));
        slowest = slowest.max(since.elapsed().as_secs_f32());
        none += usize::from(planned.plan.is_none());
        turns.extend(planned.plan.map(|plan| plan.turns()));
        free.extend(planned.fewest_free.map(|plan| plan.free()));
    }
    let of = |all: &[usize]| (all.iter().sum::<usize>() as f32 / all.len().max(1) as f32, all.iter().max().copied().unwrap_or(0));
    println!("{count} cubes: turns {:?}, fewest free {:?} (mean, most); {none} not within {}", of(&turns), of(&free), allowed.free);
    println!("the slowest took {slowest:.2} s");
}
