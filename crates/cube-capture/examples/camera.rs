//! Lists the cameras and reads one for a few seconds, printing its format and frame rate.
//!   cargo run -p cube-capture --release --example camera -- [index] [seconds]
//! Why: the camera is the one part the tests cannot run without a camera plugged in (and, on macOS, allowed to
//! the terminal), so this is how a person checks it on their own PC. Replaces the prototype's `camera` command.
//! [Claude Sonnet 5.5, 2026-12-18]

use std::time::{Duration, Instant};

use cube_capture::{Camera, CameraRequest};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let index: u32 = args.next().map_or(Ok(0), |a| a.parse())?;
    let seconds: f64 = args.next().map_or(Ok(5.0), |a| a.parse())?;
    let found = cube_capture::cameras();
    println!("{} camera(s)", found.len());
    for (i, name) in &found {
        println!("  {i}: {name}");
    }
    let camera = Camera::open(&CameraRequest { index, ..CameraRequest::default() })?;
    let f = camera.format().clone();
    println!("opened {} as {}×{} {} at {} fps", f.name, f.width, f.height, f.pixels, f.fps);
    let (mut frames, started) = (0u32, Instant::now());
    while started.elapsed().as_secs_f64() < seconds {
        if camera.wait(Duration::from_millis(500))?.is_some() {
            frames += 1;
        }
    }
    println!("{frames} frames in {seconds} s: {:.1} fps, {} skipped", f64::from(frames) / seconds, camera.dropped());
    Ok(())
}
