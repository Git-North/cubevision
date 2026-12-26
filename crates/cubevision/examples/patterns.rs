//! What the released models make of cubes whose stickers have shapes or pictures on them: is the cube found, its hold told, its
//! colours read?
//!
//!   CUBE_MODELS=<models' folder> cargo run --release -p cubevision --example patterns -- [cubes] [picture.rgba]
//!
//! Why: before such cubes are planned for it has to be known what works already. Drawn, not filmed. [Claude Opus 5.6, 2026-12-26]

use cube_decode::orientation::{Mat3, angle_between, holds, mul, nearest_rotation};
use cube_decode::state::{ROT, apply_move, solved_state};
use cube_infer::Frame;
use cube_infer::follow::CubeFollower;
use cube_infer::geometry::square_crop;
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_view::geometry::{COLOURS, sticker, view};
use drawn::{SIDE, dice};

// Its own picture is drawn here: of the other examples' only the dice are used
#[allow(dead_code)]
#[path = "common/drawn.rs"]
mod drawn;

/// The eye's distance and a cubie's share of the picture, as `cube_view` draws
const EYE: f32 = 11.0;
const UNIT: f32 = 0.62 / 3.7;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Design {
    Plain,
    /// A dark shape on each coloured sticker, another one for each side
    Shapes,
    /// White stripes and dots over half of each coloured sticker
    Patterns,
    /// The shapes on white stickers all over
    ShapesOnly,
    /// A picture over each side
    Pictures,
}

/// Whether a shape covers this point of a sticker (-1..1)
fn shape(kind: usize, u: f32, v: f32) -> bool {
    let r = (u * u + v * v).sqrt();
    match kind % 6 {
        0 => r < 0.5,
        1 => u.abs() < 0.18 && v.abs() < 0.7 || v.abs() < 0.18 && u.abs() < 0.7,
        2 => (u + v).abs() < 0.25,
        3 => v > -0.5 && v < 0.6 && u.abs() < (v + 0.5) * 0.55,
        4 => (0.35..0.62).contains(&r),
        _ => u.abs().max(v.abs()) < 0.45,
    }
}

/// The colour of a point: the piece's own side, its cell there and the place on the sticker
fn colour(design: Design, piece: usize, u: f32, v: f32) -> [f32; 3] {
    let side = piece / 9;
    let base = COLOURS[side].map(f32::from);
    match design {
        Design::Plain => base,
        Design::Shapes => {
            if shape(side, u, v) {
                [25.0; 3]
            } else {
                base
            }
        }
        Design::Patterns => {
            let over = if side.is_multiple_of(2) { (u * 9.0).sin() > 0.0 } else { (u * 8.0).sin() * (v * 8.0).sin() > 0.1 };
            if over { [235.0, 235.0, 228.0] } else { base }
        }
        Design::ShapesOnly => {
            if shape(side, u, v) {
                [25.0; 3]
            } else {
                [238.0; 3]
            }
        }
        Design::Pictures => {
            // Waves of three colours over the whole side: as smooth and as mixed as a photograph
            let (x, y) = ((piece % 3) as f32 * 2.0 + u, (piece % 9 / 3) as f32 * 2.0 + v);
            let wave = |a: f32, b: f32, c: f32| {
                128.0 + 110.0 * ((x * a + y * b + c * (side as f32 + 1.0) * 2.1).sin() * (y * a - x * b + c).cos())
            };
            [wave(1.1, 0.4, 0.7), wave(0.5, 1.3, 1.9), wave(0.9, -0.8, 3.1)]
        }
    }
}

/// The cube before a grey wall, each point worked out from the ray that meets it
fn picture(design: Design, state: &[usize; 54], placed: &[[f32; 3]; 3], seed: &mut u64) -> Vec<u8> {
    let stickers: Vec<_> = (0..54).map(sticker).collect();
    let light: [f32; 3] = std::array::from_fn(|_| 0.8 + 0.25 * dice(seed) as f32);
    let back = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| (0..3).map(|k| placed[k][i] * p[k]).sum()) };
    let (eye, half) = (back([0.0, 0.0, EYE]), SIDE as f32 / 2.0);
    let mut out = Vec::with_capacity(SIDE * SIDE * 4);
    for i in 0..SIDE * SIDE {
        let at = [((i % SIDE) as f32 + 0.5 - half) / half / UNIT, -((i / SIDE) as f32 + 0.5 - half) / half / UNIT];
        let way = back([at[0], at[1], -EYE]);
        // The nearest side the ray enters through
        let mut near: Option<(f32, usize, f32)> = None;
        for axis in 0..3 {
            let sign = -way[axis].signum();
            let t = (1.5 * sign - eye[axis]) / way[axis];
            let inside = (0..3).all(|k| k == axis || (eye[k] + t * way[k]).abs() <= 1.5);
            if inside && t > 0.0 && near.is_none_or(|(best, ..)| t < best) {
                near = Some((t, axis, sign));
            }
        }
        let shade = near.map_or([90.0, 85.0, 80.0], |(t, axis, sign)| {
            let p: [f32; 3] = std::array::from_fn(|k| eye[k] + t * way[k]);
            let place =
                stickers.iter().position(|s| s.normal[axis] == sign && (0..3).all(|k| k == axis || (p[k] - s.centre[k]).abs() <= 0.5));
            let Some(place) = place else { return [0.0; 3] };
            let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
            let (u, v) = ((p[a] - stickers[place].centre[a]) / 0.44, (p[b] - stickers[place].centre[b]) / 0.44);
            if u.abs() > 1.0 || v.abs() > 1.0 {
                return [6.0; 3];
            }
            colour(design, state[place], u, v).map(|c| c * light[axis])
        });
        out.extend(shade.map(|c| (c + (dice(seed) as f32 - 0.5) * 18.0).clamp(0.0, 255.0) as u8));
        out.push(255);
    }
    out
}

/// The picture with every point the mean of those around it: a pattern melts into one colour. [Claude Opus 5.6, 2026-12-26]
fn blurred(picture: &[u8], reach: usize) -> Vec<u8> {
    let mut out = picture.to_vec();
    // Along the lines, then along the columns
    for (step, line) in [(4, SIDE * 4), (SIDE * 4, 4)] {
        let from = out.clone();
        for start in 0..SIDE {
            for c in 0..3 {
                let at = |i: usize| start * line + i * step + c;
                for i in 0..SIDE {
                    let near = i.saturating_sub(reach)..(i + reach + 1).min(SIDE);
                    let n = near.len() as u32;
                    out[at(i)] = (near.map(|k| u32::from(from[at(k)])).sum::<u32>() / n) as u8;
                }
            }
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cubes: usize = args.first().map_or(Ok(80), |n| n.parse())?;
    let folder = std::env::var_os("CUBE_MODELS").ok_or_else(|| anyhow::anyhow!("CUBE_MODELS names the models' folder"))?;
    let Models { detector, mut reader, .. } = Models::load(std::path::Path::new(&folder), None)?;
    let mut follower = CubeFollower::new(detector, 1);
    println!("{:<11} {:>20} {:>12} {:>12} {:>14} {:>14}", "", "found, by blur", "sides read", "wrong", "hold, median", "within 10 deg");
    for design in [Design::Plain, Design::Shapes, Design::Patterns, Design::ShapesOnly, Design::Pictures] {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let (mut found, mut sides, mut seen, mut wrong, mut off) = ([0usize; 4], 0, 0, 0, Vec::new());
        for n in 0..cubes {
            // Which piece's sticker is where: a turn moves them as `cube_core` says
            let turns: Vec<usize> = (0..25).map(|_| (dice(&mut seed) * 18.0) as usize % 18).collect();
            let names: Vec<&str> = turns.iter().map(|&m| cube_decode::state::MOVES[m]).collect();
            let pieces = cube_core::Cube::solved().apply(&names.join(" ")).stickers().map(usize::from);
            let state = turns.iter().fold(solved_state(), |s, &m| apply_move(&s, m));
            let placed = view(360.0 * dice(&mut seed) as f32, 100.0 * (dice(&mut seed) as f32 - 0.5));
            let shown = picture(design, &pieces, &placed, &mut seed);
            if let (0, Some(path)) = (n, args.get(1)) {
                std::fs::write(format!("{path}-{design:?}.rgba"), &shown)?;
            }
            let frame = Frame { data: &shown, width: SIDE, height: SIDE };
            let mut first = None;
            for (k, reach) in [0, 2, 4, 7].into_iter().enumerate() {
                let soft = blurred(&shown, reach);
                follower.boxes.reset();
                let boxed = follower.crop(&Frame { data: &soft, width: SIDE, height: SIDE })?;
                found[k] += usize::from(boxed.is_some());
                first = first.or(boxed);
            }
            let Some(boxed) = first else { continue };
            let out = reader.read(&[&square_crop(&frame, &boxed, reader.size())])?.remove(0);
            if let Some(told) = out.orientation64() {
                let truth: Mat3 = std::array::from_fn(|i| f64::from(placed[i / 3][i % 3]));
                // How the hold is written differs by a turn that is always the same; and a cube without colours looks alike 24 ways
                let told = nearest_rotation(&told);
                off.push(holds().iter().map(|hold| angle_between(&told, &mul(&truth, &hold.matrix))).fold(f64::MAX, f64::min));
            }
            for face in readings_from_output(&out, reader.ordered(), false) {
                sides += 1;
                let f = face.center as usize;
                let missed = |turn: &[usize; 9]| {
                    let cells = (0..9).filter_map(|i| Some((i, face.stickers[i]?)));
                    cells.filter(|(i, p)| (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b])) != Some(state[f * 9 + turn[*i]] as usize)).count()
                };
                seen += face.stickers.iter().flatten().count();
                wrong += (0..4).map(|r| missed(&ROT[r])).min().unwrap_or(0);
            }
        }
        off.sort_by(f64::total_cmp);
        let within = off.iter().filter(|angle| **angle < 10.0).count();
        println!(
            "{:<11} {:>20} {:>12.2} {:>10.1} % {:>10.1} deg {:>12} %",
            format!("{design:?}"),
            format!("{:?} %", found.map(|n| 100 * n / cubes)),
            sides as f64 / cubes as f64,
            100.0 * wrong as f64 / f64::from(seen.max(1) as u32),
            off.get(off.len() / 2).copied().unwrap_or(f64::NAN),
            100 * within / off.len().max(1)
        );
    }
    Ok(())
}
