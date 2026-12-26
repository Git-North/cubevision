//! What `fast_tumble` read, run through the rules of `Watch` again: how long until each cube is worked out, and how many wrongly.
//! Why apart: reading takes minutes and these rules milliseconds, so a change of them is tried on the very same readings.
//! Arguments: the files written with CUBE_DUMP. [Claude Opus 5.6, 2026-12-26]

use anyhow::Context;
use cube_decode::reading::{FaceReading, State};
use cube_decode::state::solved_state;
use cube_decode::watch::Watch;

type Cube = (f64, State, Vec<Vec<FaceReading>>);

fn numbers(part: &str) -> anyhow::Result<Vec<f32>> {
    Ok(part.split_whitespace().map(str::parse).collect::<Result<_, _>>()?)
}

/// A line "side 3 | six numbers | ... | four numbers": the nine stickers and how the side lies, empty where not told
fn side(line: &str) -> anyhow::Result<FaceReading> {
    let mut parts = line.split('|');
    let center = parts.next().context("no side")?.trim().parse()?;
    let parts = parts.map(numbers).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(parts.len() == 10, "a side of {} parts", parts.len());
    Ok(FaceReading {
        center,
        stickers: std::array::from_fn(|i| parts[i].clone().try_into().ok()),
        rotation: parts[9].clone().try_into().ok(),
    })
}

fn cubes(text: &str) -> anyhow::Result<Vec<Cube>> {
    let mut found: Vec<Cube> = Vec::new();
    for line in text.lines() {
        if let Some(told) = line.strip_prefix("cube ") {
            let told = numbers(told)?;
            anyhow::ensure!(told.len() == 55, "a cube of {} numbers", told.len());
            found.push((f64::from(told[0]), std::array::from_fn(|i| told[i + 1] as u8), Vec::new()));
        } else {
            let frames = &mut found.last_mut().context("no cube before the first frame")?.2;
            match line.strip_prefix("side ") {
                Some(line) => frames.last_mut().context("no frame before the first side")?.push(side(line)?),
                None => frames.push(Vec::new()),
            }
        }
    }
    Ok(found)
}

fn main() -> anyhow::Result<()> {
    for path in std::env::args().skip(1) {
        let cubes = cubes(&std::fs::read_to_string(&path)?)?;
        let (mut took, mut wrong, mut later, mut sides, mut longest) = (Vec::new(), 0, 0, [0; 7], 0.0f64);
        let (mut spent, mut pictures) = (0.0, 0u32);
        // When all six sides had been read once, and when the rules called all six seen
        let (mut once, mut seen) = (Vec::new(), Vec::new());
        for (fps, state, frames) in &cubes {
            let (mut watch, mut found) = (Watch::new(solved_state()), None);
            let (mut middles, mut read, mut all) = ([false; 6], false, false);
            for (i, faces) in frames.iter().enumerate() {
                faces.iter().for_each(|face| middles[face.center as usize % 6] = true);
                if !read && middles == [true; 6] {
                    read = true;
                    once.push(i as f64 / fps);
                }
                let started = std::time::Instant::now();
                let new = watch.update(faces, i as f64 / fps);
                if found.is_none() {
                    longest = longest.max(started.elapsed().as_secs_f64());
                    (spent, pictures) = (spent + started.elapsed().as_secs_f64(), pictures + 1);
                }
                if !all && watch.sides() == 6 {
                    all = true;
                    seen.push(i as f64 / fps);
                }
                if new && found.is_none() {
                    found = Some(i as f64 / fps);
                    wrong += u32::from(watch.start() != state);
                }
            }
            // Nobody turned a layer: at the end it must still be this cube
            later += u32::from(found.is_some() && !(watch.known() && watch.state() == state));
            match found {
                Some(t) => took.push(t),
                None => sides[watch.sides()] += 1,
            }
        }
        [&mut took, &mut once, &mut seen].into_iter().for_each(|times| times.sort_by(f64::total_cmp));
        let half = |times: &[f64]| times.get(times.len() / 2).copied().unwrap_or(f64::NAN);
        let part = |share: f64| took.get((took.len() as f64 * share) as usize).copied().unwrap_or(f64::NAN);
        println!(
            "{path}: {}/{} worked out, {wrong} wrong | half within {:.2} s, 9 of 10 within {:.2} s (all six sides read once {:.2} s, seen {:.2} s) | not so at the end {later} | open, by sides seen {sides:?} | a picture {:.2} ms, the longest {:.1}",
            took.len(),
            cubes.len(),
            part(0.5),
            part(0.9),
            half(&once),
            half(&seen),
            spent / f64::from(pictures.max(1)) * 1000.0,
            longest * 1000.0
        );
    }
    Ok(())
}
