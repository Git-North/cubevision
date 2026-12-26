//! Mixed cubes drawn, turned about before a camera that is not there, and worked out by the real models and `Watch`.
//!
//!   CUBE_MODELS=<models' folder> cargo run --release -p cubevision --example mixed_cube -- [cubes] [seed] [picture.rgba] [hand]
//!
//! Why: it tries the whole way from a picture to a cube, each side in a light of its own, without a camera. The pictures
//! are drawn, without blur: a real cube is harder. With `hand` as the last word a hand passes over the cube, the cube is gone
//! for half a second now and then, and one layer is turned on the way. CUBE_DEVICE names the device to run on, to compare two.
//! [Claude Opus 5.6, 2026-12-24]

use cube_decode::state::{apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_infer::Frame;
use cube_infer::follow::CubeFollower;
use cube_infer::geometry::square_crop;
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_view::geometry::{quads, view};

const SIDE: usize = 480;

/// Numbers that look random and are the same for a seed
fn dice(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// The cube on a grey ground, noise on it, `light`: how much of red, green and blue each side gives back
fn picture(colours: &[u8; 54], placed: &[[f32; 3]; 3], light: &[[f32; 3]; 6], seed: &mut u64) -> Vec<u8> {
    let mut out: Vec<u8> = (0..SIDE * SIDE).flat_map(|i| [90 + (i / SIDE / 12) as u8, 85, 80, 255]).collect();
    let shades: Vec<[u8; 3]> = quads(colours, None, placed).iter().map(|quad| quad.colour).collect();
    for (quad, shade) in quads(colours, None, placed).iter().zip(shades) {
        let points = quad.points.map(|[x, y]| [(x * 0.62 + 1.0) * SIDE as f32 / 2.0, (y * 0.62 + 1.0) * SIDE as f32 / 2.0]);
        // Which way the piece looks tells its side's light: the longer edge's slope is enough to tell three sides apart
        let edge = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
        let other = [points[3][0] - points[0][0], points[3][1] - points[0][1]];
        let lit = &light[((edge[0].abs() * 7.0 + other[1].abs() * 3.0) as usize / 60) % 6];
        let (low, high) = points
            .iter()
            .fold(([f32::MAX; 2], [0f32; 2]), |(l, h), p| ([l[0].min(p[0]), l[1].min(p[1])], [h[0].max(p[0]), h[1].max(p[1])]));
        for y in low[1].max(0.0) as usize..=(high[1] as usize).min(SIDE - 1) {
            for x in low[0].max(0.0) as usize..=(high[0] as usize).min(SIDE - 1) {
                let side = |k: usize| {
                    let (a, b) = (points[k], points[(k + 1) % 4]);
                    (b[0] - a[0]) * (y as f32 - a[1]) - (b[1] - a[1]) * (x as f32 - a[0])
                };
                let sides = [side(0), side(1), side(2), side(3)];
                if sides.iter().all(|s| *s >= 0.0) || sides.iter().all(|s| *s <= 0.0) {
                    let shade: [f32; 3] = std::array::from_fn(|c| f32::from(shade[c]) * lit[c]);
                    (0..3).for_each(|c| out[(y * SIDE + x) * 4 + c] = shade[c].min(255.0) as u8);
                }
            }
        }
    }
    for (i, v) in out.iter_mut().enumerate().filter(|(i, _)| i % 4 != 3) {
        let _ = i;
        *v = (f64::from(*v) + (dice(seed) - 0.5) * 24.0).clamp(0.0, 255.0) as u8;
    }
    out
}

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
    let mut follower = CubeFollower::new(detector, 3);
    for cube in 0..cubes {
        let mut state = (0..25).fold(solved_state(), |s, _| apply_move(&s, (dice(&mut seed) * 18.0) as usize % 18));
        let light: [[f32; 3]; 6] = std::array::from_fn(|_| {
            let bright = 0.55 + 0.6 * dice(&mut seed) as f32;
            let warm = 0.2 * dice(&mut seed) as f32;
            [bright * (1.0 + warm), bright, bright * (1.0 - warm)]
        });
        let mut watch = Watch::new(solved_state());
        follower.boxes = cube_infer::follow::BoxTracker::new(cubevision::live::REMEMBER, 0.6);
        let (mut answer, mut early) = (None, 0);
        for i in 0..360 {
            // Round once with the top in sight, then once with the bottom, in eight seconds
            let turn = i as f32 / 120.0;
            let pitch = if turn < 1.0 { 32.0 } else { -32.0 };
            if hand && i == 50 {
                state = apply_move(&state, (dice(&mut seed) * 18.0) as usize % 18);
            }
            let mut shown = picture(&state, &view(20.0 + 360.0 * turn, pitch), &light, &mut seed);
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
            let out = reader.read(&[&square_crop(&frame, &boxed, reader.size())])?.remove(0);
            (reading, pictures) = (reading + start.elapsed(), pictures + 1);
            let faces = readings_from_output(&out, reader.ordered(), false);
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
