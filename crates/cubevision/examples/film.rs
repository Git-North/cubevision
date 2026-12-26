//! A film of a cube that is scrambled, looked at and solved, drawn: 30 pictures a second, RGBA, to standard output.
//!
//!   cargo run --release -p cubevision --example film | ffmpeg -f rawvideo -pix_fmt rgba -s 480x480 -r 30 -i - film.mp4
//!
//! Why: the timer can then be tried from the picture to the time without a camera (`a_filmed_solve_is_timed`). A layer takes three
//! pictures to turn; no hand is in sight, so a real solve is harder. [Claude Opus 5.6, 2026-12-26]

use std::io::Write;

use cube_core::Cube;
use cube_view::geometry::{Turning, view};
use drawn::picture;

// Its other pictures are for other examples
#[allow(dead_code)]
#[path = "common/drawn.rs"]
mod drawn;

/// As in `a_filmed_solve_is_timed`
const SCRAMBLE: &str = "R U2 F' L D2 B R' U F2 L' D B'";
const SOLUTION: &str = "B D' L F2 U' R B' D2 L' F U2 R'";
/// Pictures from one turn to the next
const EACH: usize = 12;

/// A turn of which this share is made
fn on_its_way(turn: &str, share: f32) -> Turning {
    let quarters = match &turn[1..] {
        "2" => 2.0,
        "'" => -1.0,
        _ => 1.0,
    };
    let face = "URFDLB".find(&turn[..1]).expect("a turn begins with its side's letter");
    Turning::of_face(face, quarters * share * std::f32::consts::FRAC_PI_2)
}

fn main() -> anyhow::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let (mut cube, mut seed, mut shown) = (Cube::solved(), 5u64, 0usize);
    let mut film = |cube: &Cube, turning: Option<Turning>, seed: &mut u64| -> std::io::Result<()> {
        // The hand is never still; held so that three sides are seen, and now and then the other three
        let t = shown as f32 / 30.0;
        shown += 1;
        let placed = view(-32.0 + 9.0 * (t * 0.7).sin(), 26.0 + 6.0 * (t * 0.9).cos());
        out.write_all(&picture(&cube.colors(), turning, &placed, &[[1.0; 3]; 6], seed))
    };
    for _ in 0..75 {
        film(&cube, None, &mut seed)?;
    }
    for (turns, after) in [(SCRAMBLE, 45), (SOLUTION, 60)] {
        for turn in turns.split(' ') {
            for i in 0..EACH {
                let turning = (i < 3).then(|| on_its_way(turn, (i + 1) as f32 / 4.0));
                if i == 3 {
                    cube = cube.apply(turn);
                }
                film(&cube, turning, &mut seed)?;
            }
        }
        for _ in 0..after {
            film(&cube, None, &mut seed)?;
        }
    }
    Ok(())
}
