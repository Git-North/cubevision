//! Whether stickers are told apart better by comparing them with the cube's own middles (`cube_infer::relative`).
//!
//!   CUBE_MODELS=<models' folder> cargo run --release -p cubevision --example relative -- [cubes] [seed]
//!
//! Why its own pictures: with flat colours, as `lamp` draws them, comparing would look better than it is. Here each side has a
//! gradient and a tint of its own, some have a glare, the white middle has a logo, and every cube other shades. Still drawn:
//! a real cube is harder. [Claude Opus 5.6, 2026-12-26]

use cube_decode::state::{ROT, apply_move, solved_state};
use cube_infer::Frame;
use cube_infer::follow::{CubeFollower, Detector};
use cube_infer::geometry::square_crop;
use cube_infer::light::Light;
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_infer::relative::Middles;
use cube_view::geometry::{COLOURS, sticker, view};
use drawn::{SIDE, dice};

// Its own picture is drawn here: of the other examples' only the dice are used
#[allow(dead_code)]
#[path = "common/drawn.rs"]
mod drawn;

/// The eye's distance and a cubie's share of the picture, as `cube_view` draws
const EYE: f32 = 11.0;
const UNIT: f32 = 0.62 / 3.7;
/// Pictures of each cube, from all around
const VIEWS: usize = 12;

/// How a cube is lit: a tint for each side, the way it gets darker, and a glare on some
struct Scene {
    shades: [[f32; 3]; 6],
    tints: [[f32; 3]; 6],
    fall: [[f32; 2]; 6],
    glare: [Option<[f32; 2]>; 6],
}

fn scene(lamp: [f32; 3], other: [f32; 3], seed: &mut u64) -> Scene {
    let mut any = |low: f32, high: f32| low + (high - low) * dice(seed) as f32;
    Scene {
        shades: COLOURS.map(|shade| shade.map(|v| f32::from(v) * any(0.88, 1.08) + any(0.0, 12.0))),
        tints: std::array::from_fn(|_| {
            // Every side gets its own share of the two lamps
            let (share, bright) = (any(0.0, 1.0), any(0.65, 1.1));
            std::array::from_fn(|c| bright * (lamp[c] * share + other[c] * (1.0 - share)) * any(0.96, 1.04))
        }),
        fall: std::array::from_fn(|_| [any(-0.07, 0.07), any(-0.07, 0.07)]),
        glare: std::array::from_fn(|_| (any(0.0, 1.0) < 0.35).then(|| [any(-1.3, 1.3), any(-1.3, 1.3)])),
    }
}

fn picture(state: &[u8; 54], scene: &Scene, placed: &[[f32; 3]; 3], seed: &mut u64) -> Vec<u8> {
    let stickers: Vec<_> = (0..54).map(sticker).collect();
    let back = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| (0..3).map(|k| placed[k][i] * p[k]).sum()) };
    let (eye, half) = (back([0.0, 0.0, EYE]), SIDE as f32 / 2.0);
    let mut out = Vec::with_capacity(SIDE * SIDE * 4);
    for i in 0..SIDE * SIDE {
        let at = [((i % SIDE) as f32 + 0.5 - half) / half / UNIT, -((i / SIDE) as f32 + 0.5 - half) / half / UNIT];
        let way = back([at[0], at[1], -EYE]);
        // The side the ray enters through
        let met = (0..3).find_map(|axis| {
            let sign = -way[axis].signum();
            let t = (1.5 * sign - eye[axis]) / way[axis];
            let inside = (0..3).all(|k| k == axis || (eye[k] + t * way[k]).abs() <= 1.5);
            (inside && t > 0.0 && eye[axis] * sign > 1.5).then_some((t, axis, sign))
        });
        let wall: [f32; 3] = std::array::from_fn(|c| [90.0, 85.0, 80.0][c] * scene.tints[0][c]);
        let shade = met.map_or(wall, |(t, axis, sign)| {
            let p: [f32; 3] = std::array::from_fn(|k| eye[k] + t * way[k]);
            let near = |k: usize, centre: f32| (p[k] - centre).abs() <= 0.5;
            let place = stickers.iter().position(|s| s.normal[axis] == sign && (0..3).all(|k| k == axis || near(k, s.centre[k])));
            let Some(place) = place else { return [0.0; 3] };
            let (a, b) = [(1, 2), (0, 2), (0, 1)][axis];
            let (u, v) = (p[a] - stickers[place].centre[a], p[b] - stickers[place].centre[b]);
            let side = place / 9;
            let mut base = scene.shades[state[place] as usize];
            if u.abs().max(v.abs()) > 0.44 {
                base = [14.0; 3];
            } else if place == 4 && (u * u + v * v).sqrt() < 0.16 {
                base = [40.0, 60.0, 150.0]; // the logo on the white middle
            }
            let fall = 1.0 + scene.fall[side][0] * p[a] + scene.fall[side][1] * p[b];
            // A glare adds the lamp's own light, whatever the sticker's colour
            let glare = scene.glare[side].map_or(0.0, |g| 130.0 * (-((p[a] - g[0]).powi(2) + (p[b] - g[1]).powi(2)) / 0.35).exp());
            std::array::from_fn(|c| (base[c] * fall + glare) * scene.tints[side][c])
        });
        out.extend(shade.map(|c| (c + (dice(seed) as f32 - 0.5) * 18.0).clamp(0.0, 255.0) as u8));
        out.push(255);
    }
    out
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cubes: usize = args.first().map_or(Ok(15), |n| n.parse())?;
    let first: u64 = args.get(1).map_or(Ok(1), |n| n.parse())?;
    let folder = std::env::var_os("CUBE_MODELS").ok_or_else(|| anyhow::anyhow!("CUBE_MODELS names the models' folder"))?;
    let Models { detector, mut reader, .. } = Models::load(std::path::Path::new(&folder), None)?;
    let margin = detector.crop_margin();
    let mut follower = CubeFollower::new(detector, 1);
    let day = [1.0, 1.0, 1.0];
    let lamps: [(&str, [f32; 3], [f32; 3]); 8] = [
        ("daylight", day, day),
        ("warm", [1.15, 1.0, 0.75], [1.15, 1.0, 0.75]),
        ("lamp", [1.3, 1.0, 0.55], [1.3, 1.0, 0.55]),
        ("candle", [1.5, 0.95, 0.35], [1.5, 0.95, 0.35]),
        ("cool", [0.8, 1.0, 1.25], [0.8, 1.0, 1.25]),
        ("green tube", [0.85, 1.2, 0.8], [0.85, 1.2, 0.8]),
        ("dim lamp", [0.65, 0.5, 0.3], [0.65, 0.5, 0.3]),
        ("two lights", [1.3, 1.0, 0.55], [0.9, 1.0, 1.15]),
    ];
    // The light known exactly is the best that "Learn my colours" can reach
    let ways = ["reader", "+ compared", "light told", "+ compared", "light known", "+ compared"];
    println!("wrong stickers, %\n{:<11} {:>6} {}", "", "sides", ways.map(|way| format!("{way:>12}")).join(""));
    let mut spent = (std::time::Duration::ZERO, 0u32);
    for (name, lamp, other) in lamps {
        let mut seed = first.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mean: [f32; 3] = std::array::from_fn(|c| (lamp[c] + other[c]) / 2.0);
        let known = Light::new(mean.map(|gain| 1.0 / gain)).unwrap_or_default();
        let (mut sides, mut seen, mut wrong) = (0usize, [0usize; 6], [0usize; 6]);
        for _ in 0..cubes {
            let state = (0..25).fold(solved_state(), |s, _| apply_move(&s, (dice(&mut seed) * 18.0) as usize % 18));
            let lit = scene(lamp, other, &mut seed);
            let mut middles = [Middles::default(), Middles::default(), Middles::default()];
            let views: [_; VIEWS] = std::array::from_fn(|_| {
                let placed = view(360.0 * dice(&mut seed) as f32, 100.0 * (dice(&mut seed) as f32 - 0.5));
                (placed, (dice(&mut seed) * 1e15) as u64 | 1)
            });
            // Drawn side by side: a picture takes longer to draw than to read
            let drawn: Vec<Vec<u8>> = std::thread::scope(|scope| {
                let (state, lit) = (&state, &lit);
                let own = |(placed, mut seed)| scope.spawn(move || picture(state, lit, &placed, &mut seed));
                views.map(own).into_iter().map(|one| one.join().expect("a picture")).collect()
            });
            for shown in drawn {
                let frame = Frame { data: &shown, width: SIDE, height: SIDE };
                follower.boxes.reset();
                let Some(boxed) = follower.crop(&frame)? else { continue };
                let raw = square_crop(&frame, &boxed, reader.size());
                for (k, light) in [Light::default(), middles[1].light(), known].iter().enumerate() {
                    let mut crop = raw.clone();
                    light.remove(&mut crop);
                    let out = reader.read(&[&crop])?.remove(0);
                    let plain = readings_from_output(&out, reader.ordered(), false);
                    let mut compared = plain.clone();
                    let began = std::time::Instant::now();
                    if let Some(orientation) = out.orientation64() {
                        // The middles are looked at in the picture as it came: the light is theirs to tell
                        middles[k].compare(&mut compared, &raw, &orientation, margin);
                    }
                    spent = (spent.0 + began.elapsed(), spent.1 + 1);
                    sides += if k == 0 { plain.len() } else { 0 };
                    for (way, faces) in [(2 * k, &plain), (2 * k + 1, &compared)] {
                        for face in faces {
                            let f = face.center as usize;
                            // As it lies best: a side read a quarter turn off is another mistake
                            let missed = |turn: &[usize; 9]| {
                                let cells = (0..9).filter(|&i| i != 4).filter_map(|i| Some((i, face.stickers[i]?)));
                                let likely = |p: &[f32; 6]| (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b]));
                                cells.filter(|(i, p)| likely(p) != Some(state[f * 9 + turn[*i]] as usize)).count()
                            };
                            seen[way] += (0..9).filter(|&i| i != 4 && face.stickers[i].is_some()).count();
                            wrong[way] += (0..4).map(|r| missed(&ROT[r])).min().unwrap_or(0);
                        }
                    }
                }
            }
        }
        let share = |k: usize| format!("{:>12.1}", 100.0 * wrong[k] as f64 / seen[k].max(1) as f64);
        println!("{name:<11} {:>6.2} {}", sides as f64 / (cubes * VIEWS) as f64, [0, 1, 2, 3, 4, 5].map(share).join(""));
    }
    println!("{:.3} ms a picture for comparing", spent.0.as_secs_f64() * 1000.0 / f64::from(spent.1.max(1)));
    Ok(())
}
