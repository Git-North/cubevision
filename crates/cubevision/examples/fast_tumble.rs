//! A mixed cube tumbled fast before a camera that is not there: how long until it is worked out, and what is lost on the way.
//! Why: "show the cube and turn it round really fast" has three possible limits (frames a second, motion blur, the rules on
//! how often a side must be read), and this tells them apart. Drawn, without hands: a real cube is harder.
//! Arguments: degrees a second, frames a second, exposure in ms, cubes, radius of the fingers and way the hand shakes (pixels),
//! first cube. CUBE_DUMP: a file for what was read, all six seconds of it, to try other rules on (`tumble_rules`).
//! CUBE_LAMP: the lamp's colour, as "1.3,1,0.55".
//! CUBE_TURNS: seconds between two turns of a layer, made from the second second on while the cube is tumbled; the film is then
//! eight seconds long. [Claude Opus 5.6, 2026-12-26]

use std::io::Write;

use cube_decode::state::{apply_move, solved_state};
use cube_decode::watch::Watch;
use cube_infer::Frame;
use cube_infer::follow::{BoxTracker, CubeFollower};
use cube_infer::geometry::square_crop;
use cube_infer::models::Models;
use cube_infer::output::{Reader, readings_from_output};
use cube_view::geometry::Turning;
use drawn::{SIDE, dice, picture};

#[path = "common/drawn.rs"]
mod drawn;

type Mat = [[f32; 3]; 3];

fn times(a: &Mat, b: &Mat) -> Mat {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// A turn by `angle` radians about a unit axis (Rodrigues)
fn about(axis: [f32; 3], angle: f32) -> Mat {
    let (s, c) = angle.sin_cos();
    let [x, y, z] = axis;
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn axis(seed: &mut u64) -> [f32; 3] {
    let v: [f32; 3] = std::array::from_fn(|_| dice(seed) as f32 * 2.0 - 1.0);
    let long = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-3);
    v.map(|x| x / long)
}

/// The picture moved by the hand's shake, with two fingertips on the cube's rim that go along with it.
/// Why: bare drawn cubes were read at any speed, real ones are held. [Claude Opus 5.6, 2026-12-26]
fn held(bare: &[u8], [dx, dy]: [f32; 2], fingers: &[[f32; 2]; 2], radius: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(bare.len());
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (u, v) = (x as f32 - dx, y as f32 - dy);
            let on = fingers.iter().any(|[a, b]| (u - a).powi(2) + (v - b).powi(2) < radius * radius);
            let from = (v.clamp(0.0, SIDE as f32 - 1.0) as usize * SIDE + u.clamp(0.0, SIDE as f32 - 1.0) as usize) * 4;
            out.extend_from_slice(if on { &[214, 160, 130, 255] } else { &bare[from..from + 4] });
        }
    }
    out
}

fn main() -> anyhow::Result<()> {
    let args: Vec<f32> = std::env::args().skip(1).map(|a| a.parse()).collect::<Result<_, _>>()?;
    let (speed, fps, exposure, cubes) = (args[0].to_radians(), args[1], args[2] / 1000.0, args[3] as usize);
    let (radius, shake) = (args.get(4).copied().unwrap_or(0.0), args.get(5).copied().unwrap_or(0.0));
    let first = args.get(6).copied().unwrap_or(0.0) as usize;
    let mut dump = std::env::var_os("CUBE_DUMP").map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
    let lamp: Vec<f32> = std::env::var("CUBE_LAMP").map_or(Ok(vec![1.0; 3]), |told| told.split(',').map(str::parse).collect())?;
    let turns: Option<f32> = std::env::var("CUBE_TURNS").ok().map(|told| told.parse()).transpose()?;
    anyhow::ensure!(lamp.len() == 3, "CUBE_LAMP is three numbers: red, green, blue");
    let mut unsolved = Vec::new();
    let folder = std::env::var_os("CUBE_MODELS").ok_or_else(|| anyhow::anyhow!("CUBE_MODELS names the models' folder"))?;
    let device = std::env::var("CUBE_DEVICE").ok().map(|name| name.parse()).transpose()?;
    let Models { detector, mut reader, .. } = Models::load(std::path::Path::new(&folder), device)?;
    let mut follower = CubeFollower::new(detector, 3);
    let (mut right, mut wrong, mut took) = (0, 0, Vec::new());
    let (mut frames, mut boxes, mut read, mut sides, mut fits, mut spent) = (0u32, 0u32, 0u32, 0usize, Vec::new(), 0.0);
    for cube in first..first + cubes {
        let mut seed = (cube as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut state = (0..25).fold(solved_state(), |s, _| apply_move(&s, (dice(&mut seed) * 18.0) as usize % 18));
        let light: [[f32; 3]; 6] = std::array::from_fn(|_| {
            let bright = 0.7 + 0.4 * dice(&mut seed) as f32;
            std::array::from_fn(|c| bright * lamp[c])
        });
        let mut watch = Watch::new(solved_state());
        if let Some(dump) = &mut dump {
            write!(dump, "cube {fps}")?;
            state.iter().try_for_each(|c| write!(dump, " {c}"))?;
            writeln!(dump)?;
        }
        follower.boxes = BoxTracker::new(cubevision::live::REMEMBER, 0.6);
        let mut fingers = [[0f32; 2]; 2];
        let mut solved = false;
        let (mut placed, mut spin) = (about(axis(&mut seed), dice(&mut seed) as f32 * 6.0), axis(&mut seed));
        let mut last = 0;
        for i in 0..(if turns.is_some() { 8.0 } else { 6.0 } * fps) as usize {
            // The hand changes its mind about the direction twice a second
            if i % (fps / 2.0) as usize == 0 {
                spin = axis(&mut seed);
                // Opposite each other on the rim, as a cube is held
                let a = dice(&mut seed) as f32 * std::f32::consts::TAU;
                fingers = [a, a + 2.6].map(|a| [240.0 + 105.0 * a.cos(), 240.0 + 105.0 * a.sin()]);
            }
            // A turn takes a tenth of a second, and the last one is over a second before the end
            let each = turns.map_or(0, |turns| (turns * fps) as usize).max(1);
            let (since, whole) = (i.wrapping_sub((2.0 * fps) as usize), (fps / 10.0) as usize);
            let turned = turns.is_some() && i >= (2.0 * fps) as usize && i < (7.0 * fps) as usize - each;
            if turned && since.is_multiple_of(each) {
                let mv = (dice(&mut seed) * 15.0) as usize % 15;
                // Never the same side twice
                last = if mv / 3 >= last / 3 { mv + 3 } else { mv };
            }
            let turning = (turned && since % each < whole).then(|| {
                let quarters = [1.0, 2.0, -1.0][last % 3];
                Turning::of_face(last / 3, quarters * (since % each + 1) as f32 / (whole + 1) as f32 * std::f32::consts::FRAC_PI_2)
            });
            if turned && since % each == whole {
                state = apply_move(&state, last);
                if let Some(dump) = &mut dump {
                    writeln!(dump, "turn {last}")?;
                }
            }
            let away = |t: f32| [shake * (t * 13.0).sin(), shake * 0.7 * (t * 17.0).cos()];
            // The light gathered while the shutter is open: a picture about every 3 degrees, their mean
            let parts = ((speed * exposure).to_degrees() / 3.0).max(shake * 13.0 * exposure / 3.0).ceil().max(1.0) as usize;
            let poses: Vec<Mat> = (0..parts).map(|p| times(&about(spin, speed * exposure * p as f32 / parts as f32), &placed)).collect();
            let seeds: Vec<u64> = (0..parts).map(|_| (dice(&mut seed) * 1e15) as u64 | 1).collect();
            let drawn: Vec<Vec<u8>> = std::thread::scope(|scope| {
                let jobs: Vec<_> = poses
                    .iter()
                    .zip(seeds)
                    .enumerate()
                    .map(|(p, (pose, mut own))| {
                        scope.spawn({
                            let (state, light, fingers) = (&state, &light, &fingers);
                            let moved = away(i as f32 / fps + exposure * p as f32 / parts as f32);
                            move || held(&picture(state, turning, pose, light, &mut own), moved, fingers, radius)
                        })
                    })
                    .collect();
                jobs.into_iter().map(|job| job.join().unwrap()).collect()
            });
            let shown: Vec<u8> =
                (0..SIDE * SIDE * 4).map(|k| (drawn.iter().map(|d| u32::from(d[k])).sum::<u32>() / parts as u32) as u8).collect();
            placed = times(&about(spin, speed / fps), &placed);
            let frame = Frame { data: &shown, width: SIDE, height: SIDE };
            frames += 1;
            let start = std::time::Instant::now();
            let boxed = follower.crop(&frame)?;
            let mut hold = None;
            let faces = match &boxed {
                Some(boxed) => {
                    let out = reader.read(&[&square_crop(&frame, boxed, reader.size())])?.remove(0);
                    hold = out.orientation64();
                    readings_from_output(&out, reader.ordered(), false)
                }
                None => Vec::new(),
            };
            spent += start.elapsed().as_secs_f64();
            boxes += u32::from(boxed.is_some());
            read += u32::from(!faces.is_empty());
            sides += faces.len();
            fits.extend(cubevision::label::fit(&state, &faces));
            if boxed.is_some() {
                follower.read(!faces.is_empty());
            }
            if let Some(dump) = &mut dump {
                writeln!(dump, "frame{}", hold.map_or(String::new(), |hold| hold.map(|v| format!(" {v:.4}")).concat()))?;
                for face in &faces {
                    write!(dump, "side {}", face.center)?;
                    let told = |p: &[f32]| p.iter().map(|p| format!(" {p:.4}")).collect::<String>();
                    face.stickers.iter().try_for_each(|s| write!(dump, " |{}", s.map_or(String::new(), |p| told(&p))))?;
                    writeln!(dump, " |{}", face.rotation.map_or(String::new(), |p| told(&p)))?;
                }
            }
            if !solved && watch.update(&faces, i as f64 / f64::from(fps)) {
                if *watch.start() == state {
                    right += 1
                } else {
                    wrong += 1
                }
                took.push(i as f32 / fps);
                solved = true;
                if dump.is_none() {
                    break;
                }
            }
        }
        if !solved {
            unsolved.push(watch.sides());
        }
    }
    took.sort_by(f32::total_cmp);
    print!("fingers {radius:>2.0} shake {shake:>2.0} | open with sides seen {unsolved:?} | ");
    let n = f64::from(frames.max(1));
    println!(
        "{:>5.0} deg/s {fps:>3.0} fps {:>4.0} ms open | right {right:>2}/{cubes} wrong {wrong} | median {:>4} s | cube found {:>3.0}% read {:>3.0}% sides a frame {:.2} stickers right {:>3.0}% | {:.1} ms",
        args[0],
        args[2],
        took.get(took.len() / 2).map_or("-".into(), |t| format!("{t:.1}")),
        f64::from(boxes) / n * 100.0,
        f64::from(read) / n * 100.0,
        sides as f64 / n,
        fits.iter().sum::<f64>() / fits.len().max(1) as f64 * 100.0,
        spent / n * 1000.0
    );
    Ok(())
}
