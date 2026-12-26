//! How well cubes are read under coloured lamps, before and after the light was learnt from a solved cube.
//!
//!   CUBE_MODELS=<models' folder> cargo run --release -p cubevision --example lamp -- [cubes] [seed]
//!
//! Why: "wrong colours" is a feeling until it is counted. The cubes are drawn: this tells whether the correction undoes a
//! lamp, not how well a real cube is read. [Claude Opus 5.6, 2026-12-26]

use cube_decode::state::{ROT, apply_move, solved_state};
use cube_infer::BoxF;
use cube_infer::Frame;
use cube_infer::geometry::{reader_crop, square_crop};
use cube_infer::light::{Light, Sample, learn, score};
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_view::geometry::view;
use drawn::{SIDE, dice, picture};

#[path = "common/drawn.rs"]
mod drawn;

/// The crop a detector would give: the cube fills about half of the picture
fn crop(shown: &[u8], size: usize) -> Vec<u8> {
    let half = SIDE as f64 / 2.0;
    let boxed = reader_crop(&BoxF { x: half - 85.0, y: half - 85.0, w: 170.0, h: 170.0 }, 1.5);
    square_crop(&Frame { data: shown, width: SIDE, height: SIDE }, &boxed, size)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cubes: usize = args.first().map_or(Ok(60), |n| n.parse())?;
    let mut seed: u64 = args.get(1).map_or(Ok(1), |n| n.parse())?;
    seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let folder = std::env::var_os("CUBE_MODELS").ok_or_else(|| anyhow::anyhow!("CUBE_MODELS names the models' folder"))?;
    let asked = std::env::var("CUBE_DEVICE").ok().map(|name| name.parse()).transpose()?;
    let Models { mut reader, .. } = Models::load(std::path::Path::new(&folder), asked)?;
    let size = reader.size();
    let lamps: [(&str, [f32; 3]); 8] = [
        ("daylight", [1.0, 1.0, 1.0]),
        ("warm", [1.15, 1.0, 0.75]),
        ("lamp", [1.3, 1.0, 0.55]),
        ("candle", [1.5, 0.95, 0.35]),
        ("cool", [0.8, 1.0, 1.25]),
        ("green tube", [0.85, 1.2, 0.8]),
        ("pink", [1.25, 0.85, 1.1]),
        ("dim lamp", [0.65, 0.5, 0.3]),
    ];
    println!("{:<11} {:>14} {:>14} {:>14} {:>14}  gains, time", "", "sides before", "after", "wrong before", "after");
    for (name, lamp) in lamps {
        let lights = |seed: &mut u64| -> [[f32; 3]; 6] {
            std::array::from_fn(|_| {
                let bright = 0.8 + 0.3 * dice(seed) as f32;
                lamp.map(|gain| gain * bright)
            })
        };
        // Each side of a solved cube held to the camera, not quite straight. Which side it is: the middle's colour in daylight
        let solved = solved_state();
        let mut samples = Vec::new();
        for (yaw, pitch) in [(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (270.0, 0.0), (0.0, 90.0), (0.0, -90.0)] {
            for _ in 0..2 {
                let (yaw, pitch) = (yaw + 24.0 * (dice(&mut seed) as f32 - 0.5), pitch + 24.0 * (dice(&mut seed) as f32 - 0.5));
                let placed = view(yaw, pitch);
                let plain = picture(&solved, None, &placed, &[[1.0; 3]; 6], &mut 1);
                let (light, middle) = (lights(&mut seed), (SIDE / 2 * SIDE + SIDE / 2) * 4);
                let near = |colour: usize| -> i32 {
                    let shade = cube_view::geometry::COLOURS[colour];
                    (0..3).map(|c| (i32::from(shade[c]) - i32::from(plain[middle + c])).pow(2)).sum()
                };
                let side = (0..6).min_by_key(|&colour| near(colour)).unwrap_or(0) as u8;
                samples.push(Sample { side, crop: crop(&picture(&solved, None, &placed, &light, &mut seed), size) });
            }
        }
        let began = std::time::Instant::now();
        let learnt = learn(&mut reader, &samples.iter().collect::<Vec<_>>(), |_| ())?;
        let took = began.elapsed().as_secs_f64();
        let (mut sides, mut seen, mut wrong) = ([0usize; 2], [0usize; 2], [0usize; 2]);
        for _ in 0..cubes {
            let state = (0..25).fold(solved, |s, _| apply_move(&s, (dice(&mut seed) * 18.0) as usize % 18));
            let placed = view(360.0 * dice(&mut seed) as f32, 90.0 * (dice(&mut seed) as f32 - 0.5));
            let light = lights(&mut seed);
            let shown = crop(&picture(&state, None, &placed, &light, &mut seed), size);
            for (k, light) in [Light::default(), learnt].iter().enumerate() {
                let mut shown = shown.clone();
                light.remove(&mut shown);
                let out = reader.read(&[&shown])?.remove(0);
                for face in readings_from_output(&out, reader.ordered(), false) {
                    sides[k] += 1;
                    let f = face.center as usize;
                    // As it lies best: a side read a quarter turn off is another mistake
                    let missed = |turn: &[usize; 9]| {
                        let cells = (0..9).filter_map(|i| Some((i, face.stickers[i]?)));
                        cells
                            .filter(|(i, p)| (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b])) != Some(state[f * 9 + turn[*i]] as usize))
                            .count()
                    };
                    seen[k] += face.stickers.iter().flatten().count();
                    wrong[k] += (0..4).map(|r| missed(&ROT[r])).min().unwrap_or(0);
                }
            }
        }
        let share = |k: usize| 100.0 * wrong[k] as f64 / seen[k].max(1) as f64;
        let [a, b] = [0, 1].map(|k| sides[k] as f64 / cubes as f64);
        println!("{name:<11} {a:>14.2} {b:>14.2} {:>12.1} % {:>12.1} %  {:.2?}, {took:.1} s", share(0), share(1), learnt.gains);
        let all: Vec<&Sample> = samples.iter().collect();
        let [plain, better] = [Light::default(), learnt].map(|light| score(&mut reader, &all, &light).unwrap_or(f64::NAN));
        println!("{:<11} score {plain:.3} and {better:.3}", "");
    }
    Ok(())
}
