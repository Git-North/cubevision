//! Mixed cubes drawn, turned about before a camera that is not there, and worked out by the real models and `Watch`.
//!
//!   CUBE_MODELS=<models' folder> cargo run --release -p cubevision --example mixed_cube -- [cubes] [seed] [picture.rgba] [hand]
//!
//! Why: it tries the whole way from a picture to a cube, each side in a light of its own, without a camera. The pictures
//! are drawn, without blur: a real cube is harder. With `hand` as the last word a hand passes over the cube, the cube is gone
//! for half a second now and then, and one layer is turned on the way. CUBE_DEVICE names the device to run on, to compare two.
//! CUBE_LAMP gives the lamp's red, green and blue ("1.3,1,0.55"), CUBE_COMPARE=1 compares stickers with each other
//! (`cube_infer::relative`). [Claude Opus 5.6, 2026-12-26]

use cube_decode::state::{apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_infer::Frame;
use cube_infer::follow::{CubeFollower, Detector};
use cube_infer::geometry::square_crop;
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_infer::relative::Middles;
use cube_view::geometry::view;
use drawn::{SIDE, dice, picture};

#[path = "common/drawn.rs"]
mod drawn;

/// A hand: a round patch the colour of skin, somewhere on the cube
fn cover(picture: &mut [u8], [x, y]: [f32; 2], radius: f32) {
    for (i, pixel) in picture.chunks_exact_mut(4).enumerate() {
        let (dx, dy) = ((i % SIDE) as f32 - x, (i / SIDE) as f32 - y);
        if dx * dx + dy * dy < radius * radius {
            pixel[..3].copy_from_slice(&[214, 160, 130]);
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let hand = args.last().is_some_and(|word| word == "hand");
    let cubes: usize = args.first().map_or(Ok(4), |n| n.parse())?;
    let mut seed: u64 = args.get(1).map_or(Ok(1), |n| n.parse())?;
    seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let folder = std::env::var_os("CUBE_MODELS").ok_or_else(|| anyhow::anyhow!("CUBE_MODELS names the models' folder"))?;
    let asked = std::env::var("CUBE_DEVICE").ok().map(|name| name.parse()).transpose()?;
    let start = std::time::Instant::now();
    let Models { detector, mut reader, device, .. } = Models::load(std::path::Path::new(&folder), asked)?;
    println!("on {}, open after {:.2} s", device.name(), start.elapsed().as_secs_f64());
    let (mut reading, mut pictures) = (std::time::Duration::ZERO, 0u32);
    let lamp: Vec<f32> = std::env::var("CUBE_LAMP").map_or(Ok(vec![1.0; 3]), |lamp| lamp.split(',').map(str::parse).collect())?;
    anyhow::ensure!(lamp.len() == 3, "CUBE_LAMP: three numbers");
    let compare = std::env::var("CUBE_COMPARE").is_ok_and(|on| on == "1");
    let margin = detector.crop_margin();
    let mut follower = CubeFollower::new(detector, 3);
    for cube in 0..cubes {
        let mut state = (0..25).fold(solved_state(), |s, _| apply_move(&s, (dice(&mut seed) * 18.0) as usize % 18));
        let light: [[f32; 3]; 6] = std::array::from_fn(|_| {
            let bright = 0.55 + 0.6 * dice(&mut seed) as f32;
            let warm = 0.2 * dice(&mut seed) as f32;
            [bright * (1.0 + warm) * lamp[0], bright * lamp[1], bright * (1.0 - warm) * lamp[2]]
        });
        let mut watch = Watch::new(solved_state());
        follower.boxes = cube_infer::follow::BoxTracker::new(cubevision::live::REMEMBER, 0.6);
        let (mut answer, mut early, mut middles) = (None, 0, Middles::default());
        for i in 0..360 {
            // Round once with the top in sight, then once with the bottom, in eight seconds
            let turn = i as f32 / 120.0;
            let pitch = if turn < 1.0 { 32.0 } else { -32.0 };
            if hand && i == 50 {
                state = apply_move(&state, (dice(&mut seed) * 18.0) as usize % 18);
            }
            let mut shown = picture(&state, None, &view(20.0 + 360.0 * turn, pitch), &light, &mut seed);
            if hand {
                let along = (i as f32 * 0.11).sin();
                cover(&mut shown, [240.0 + 110.0 * along, 270.0 + 40.0 * (i as f32 * 0.07).cos()], 38.0);
                if i % 70 > 55 {
                    shown.chunks_exact_mut(4).for_each(|pixel| pixel[..3].copy_from_slice(&[95, 88, 80]));
                }
            }
            if let (0, 0, Some(path)) = (cube, i, args.get(2)) {
                std::fs::write(path, &shown)?;
            }
            let frame = Frame { data: &shown, width: SIDE, height: SIDE };
            let start = std::time::Instant::now();
            let Some(boxed) = follower.crop(&frame)? else { continue };
            let crop = square_crop(&frame, &boxed, reader.size());
            let faces = if compare {
                middles.read(&mut reader, &crop, margin)?.1
            } else {
                let out = reader.read(&[&crop])?.remove(0);
                readings_from_output(&out, reader.ordered(), false)
            };
            (reading, pictures) = (reading + start.elapsed(), pictures + 1);
            follower.read(!faces.is_empty());
            let found = watch.update(&faces, f64::from(i) / 30.0);
            early += usize::from(watch.known() && !found && answer.is_none());
            if found {
                answer = Some((i, *watch.start()));
                break;
            }
        }
        match answer {
            Some((i, found)) if found == state => {
                println!("right after {:.1} s, {early} frames taken for known before", f64::from(i) / 30.0)
            }
            Some((i, _)) => println!("WRONG after {:.1} s", f64::from(i) / 30.0),
            None => println!("open: {} sides seen, fit {:?}, known {}", watch.sides(), watch.state() == &state, watch.known()),
        }
    }
    println!("{:.1} ms a picture, over {pictures} with a cube", reading.as_secs_f64() * 1000.0 / f64::from(pictures.max(1)));
    Ok(())
}
