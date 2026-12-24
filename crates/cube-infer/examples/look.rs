//! One picture (raw RGBA) through the detector and the reader, all their numbers printed.
//! Why: to see what the models make of a real camera's picture, apart from the tracking. [Claude Opus 5.6, 2026-12-24]
use cube_infer::Frame;
use cube_infer::follow::Detector;
use cube_infer::follow::detect_with_zoom;
use cube_infer::geometry::{reader_crop, square_crop};
use cube_infer::models::Models;
use cube_infer::output::Reader;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (width, height) = (a[1].parse()?, a[2].parse()?);
    let device = a.get(3).map(|d| d.parse()).transpose()?;
    let data = std::fs::read(&a[0])?;
    let frame = Frame { data: &data, width, height };
    let Models { mut detector, mut reader, device, .. } = Models::load(std::path::Path::new(&std::env::var("CUBE_MODELS")?), device)?;
    let found = detect_with_zoom(&mut detector, &frame, None)?;
    println!("{} {found:?}", device.name());
    let Some(found) = found else { return Ok(()) };
    let square = reader_crop(&found.boxed, detector.crop_margin());
    let out = reader.read(&[&square_crop(&frame, &square, reader.size())])?.remove(0);
    println!("ordered {} turning {:.2}", reader.ordered(), out.turning);
    for (f, name) in ["U white", "R red", "F green", "D yellow", "L orange", "B blue"].iter().enumerate() {
        let cells: Vec<String> = (0..9)
            .map(|i| {
                let p = &out.stickers[(f * 9 + i) * 7..][..7];
                let best = (0..7).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
                format!("{}{:.2}", ["W", "R", "G", "Y", "O", "B", "-"][best], p[best])
            })
            .collect();
        println!("{name:9} present {:.2}  {}", out.present[f], cells.join(" "));
    }
    // Columns: the cube's x (red side), y (white side) and z (green side) axes, as the camera sees them
    println!("orientation {:.2?}", out.orientation);
    Ok(())
}
