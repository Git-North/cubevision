//! The light a cube is seen in, learnt from the cube itself, and taken out of the picture before it is read.
//!
//! Why: the reader was trained on pictures whose red, green and blue were off by 12 % at most (`training/cubevision/augment.py`).
//! A warm lamp takes far more blue away, and orange is then read as red. Once the six sides of a solved cube were shown, it
//! is known what each should read as, and the gains under which the reader says so are looked for with the reader itself.
//! [Claude Opus 5.6, 2026-12-26]

use anyhow::Result;

use crate::output::{Reader, ReaderOutput};

/// How much red, green and blue are multiplied by before a crop is read
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub gains: [f32; 3],
}

impl Default for Light {
    fn default() -> Self {
        Light { gains: [1.0; 3] }
    }
}

/// Gains no lamp needs: what a file says beyond them is a mistake
const LEAST: f32 = 0.25;
const MOST: f32 = 4.0;

impl Light {
    /// None where a gain is no number, or one no lamp needs. [Claude Opus 5.6, 2026-12-26]
    pub fn new(gains: [f32; 3]) -> Option<Light> {
        gains.iter().all(|gain| (LEAST..=MOST).contains(gain)).then_some(Light { gains })
    }

    pub fn is_none(&self) -> bool {
        *self == Light::default()
    }

    /// What: an RGBA crop as it would look without this light. Why tables: a crop has 50,000 pixels and a channel only 256
    /// values. [Claude Opus 5.6, 2026-12-26]
    pub fn remove(&self, crop: &mut [u8]) {
        if self.is_none() {
            return;
        }
        let tables = self.gains.map(|gain| -> [u8; 256] { std::array::from_fn(|v| (v as f32 * gain).round().min(255.0) as u8) });
        for pixel in crop.as_chunks_mut::<4>().0 {
            for (value, table) in pixel.iter_mut().zip(&tables) {
                *value = table[*value as usize];
            }
        }
    }
}

/// A reader that sees every crop without the light. [Claude Opus 5.6, 2026-12-26]
pub struct Unlit<R> {
    pub reader: R,
    pub light: Light,
}

impl<R: Reader> Reader for Unlit<R> {
    fn size(&self) -> usize {
        self.reader.size()
    }
    fn ordered(&self) -> bool {
        self.reader.ordered()
    }
    fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
        if self.light.is_none() {
            return self.reader.read(crops);
        }
        let mut crops: Vec<Vec<u8>> = crops.iter().map(|crop| crop.to_vec()).collect();
        crops.iter_mut().for_each(|crop| self.light.remove(crop));
        self.reader.read(&crops.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }
}

/// A crop of a solved cube with a known side to the camera
pub struct Sample {
    /// The side's colour, by the reader's numbers
    pub side: u8,
    pub crop: Vec<u8>,
}

/// How surely the reader sees that side, all in its colour, 0 to 1. [Claude Opus 5.6, 2026-12-26]
fn surely(out: &ReaderOutput, side: usize) -> f64 {
    let stickers = (0..9).map(|cell| f64::from(out.stickers[(side * 9 + cell) * 7 + side])).sum::<f64>() / 9.0;
    let sure = f64::from(out.present[side]) * stickers;
    if sure.is_finite() { sure.clamp(0.0, 1.0) } else { 0.0 }
}

/// What: how well the samples are read with the light taken out: the mean of the logarithms. Why logarithms: one side never
/// read is worse than all sides read a little less surely. [Claude Opus 5.6, 2026-12-26]
pub fn score(reader: &mut dyn Reader, samples: &[&Sample], light: &Light) -> Result<f64> {
    let crops: Vec<Vec<u8>> = samples
        .iter()
        .map(|sample| {
            let mut crop = sample.crop.clone();
            light.remove(&mut crop);
            crop
        })
        .collect();
    let out = reader.read(&crops.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
    let sum: f64 = out.iter().zip(samples).map(|(out, sample)| (surely(out, sample.side as usize) + FLOOR).ln()).sum();
    Ok(sum / samples.len().max(1) as f64)
}

/// Added to each sample's share, as nothing has no logarithm
const FLOOR: f64 = 0.01;

/// How surely the samples were read on the whole, 0 to 1, from their score. Why what was added is taken off again: a perfect
/// reading was told as 101 %. [Claude Opus 5.6, 2026-12-26]
pub fn share(score: f64) -> f64 {
    (score.exp() - FLOOR).clamp(0.0, 1.0)
}

/// Steps of the first look, as powers of this
const STEP: f32 = 1.25;
/// How far it looks each way, in steps
const REACH: i32 = 3;

/// How much better than the plain picture a light has to read
const CLEARLY: f64 = 0.03;

/// What: the light under which the reader reads the samples best. Why the mean with its neighbours decides, not the best alone:
/// the lamp's light changes a little with every turn of the cube, so the middle of what works is wanted, not its edge.
/// `told` hears how far it is, 0 to 1. [Claude Opus 5.6, 2026-12-26]
pub fn learn(reader: &mut dyn Reader, samples: &[&Sample], mut told: impl FnMut(f32)) -> Result<Light> {
    let across = (2 * REACH + 1) as usize;
    let steps = (across * across + 9 + 5 + 1) as f32;
    let mut done = 0.0;
    let mut tried = |reader: &mut dyn Reader, light: &Light| {
        done += 1.0;
        told(done / steps);
        score(reader, samples, light)
    };
    let plain = tried(reader, &Light::default())?;
    // Red and blue against green, then finer around the best, then how bright
    let mut best = (0.0f32, 0.0f32);
    for (reach, step) in [(REACH, 1.0f32), (1, 0.5)] {
        let side = (2 * reach + 1) as usize;
        let at = |x: usize, y: usize| (best.0 + (x as i32 - reach) as f32 * step, best.1 + (y as i32 - reach) as f32 * step);
        let mut scores = vec![0.0; side * side];
        for y in 0..side {
            for x in 0..side {
                let (red, blue) = at(x, y);
                scores[y * side + x] = tried(reader, &level(STEP.powf(red), STEP.powf(blue), 1.0))?;
            }
        }
        let around = |x: usize, y: usize| {
            let near = (y.saturating_sub(1)..=(y + 1).min(side - 1))
                .flat_map(|b| (x.saturating_sub(1)..=(x + 1).min(side - 1)).map(move |a| (a, b)));
            let (sum, n) = near.fold((0.0, 0.0), |(sum, n), (a, b)| (sum + scores[b * side + a], n + 1.0));
            // Near equals: the light that changes least
            sum / n + scores[y * side + x] - 0.01 * f64::from(at(x, y).0.abs() + at(x, y).1.abs())
        };
        let (x, y) = (0..side * side)
            .map(|i| (i % side, i / side))
            .max_by(|&(a, b), &(c, d)| around(a, b).total_cmp(&around(c, d)))
            .unwrap_or((0, 0));
        best = at(x, y);
    }
    let mut bright = (f64::NEG_INFINITY, Light::default());
    for by in [1.0, 0.85, 1.2, 0.7, 1.4] {
        let light = level(STEP.powf(best.0), STEP.powf(best.1), by);
        let found = tried(reader, &light)?;
        if found > bright.0 + 0.02 {
            bright = (found, light);
        }
    }
    // A picture read well as it is stays as it is: measured in daylight, a change that only looked better on the six sides made
    // one sticker in a hundred more wrong. [Claude Opus 5.6, 2026-12-26]
    Ok(if bright.0 > plain + CLEARLY { bright.1 } else { Light::default() })
}

/// Gains for red and blue against green, as bright on the whole as before, times `by`. [Claude Opus 5.6, 2026-12-26]
pub(crate) fn level(red: f32, blue: f32, by: f32) -> Light {
    let whole = 0.299 * red + 0.587 + 0.114 * blue;
    Light { gains: [red, 1.0, blue].map(|gain| (gain / whole * by).clamp(LEAST, MOST)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader that is sure of a side only while its one pixel is near what daylight shows
    struct Daylight;

    impl Reader for Daylight {
        fn size(&self) -> usize {
            1
        }
        fn ordered(&self) -> bool {
            true
        }
        fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
            let told = |crop: &&[u8]| {
                let off: f32 = crop[..3].iter().map(|&v| (f32::from(v) / 120.0 - 1.0).abs()).sum();
                let sure = (1.0 - off).clamp(0.02, 0.95);
                ReaderOutput { present: [1.0; 6], stickers: vec![sure; 6 * 9 * 7], turning: 0.0, orientation: None }
            };
            Ok(crops.iter().map(told).collect())
        }
    }

    fn samples(pixel: [u8; 3]) -> Vec<Sample> {
        (0..6).map(|side| Sample { side, crop: vec![pixel[0], pixel[1], pixel[2], 255] }).collect()
    }

    /// Breaks if a warm lamp's light is not found and taken out, or is taken out of a picture that needs nothing.
    #[test]
    fn a_warm_light_is_found_and_daylight_left_alone() {
        let warm = samples([150, 115, 62]);
        let warm: Vec<&Sample> = warm.iter().collect();
        let mut heard = Vec::new();
        let light = learn(&mut Daylight, &warm, |share| heard.push(share)).unwrap();
        assert!(light.gains[2] > 1.5 && light.gains[0] < 1.0, "{light:?}");
        assert!(heard.windows(2).all(|pair| pair[0] < pair[1]) && heard.last() == Some(&1.0), "{heard:?}");
        let [before, after] = [Light::default(), light].map(|light| score(&mut Daylight, &warm, &light).unwrap());
        assert!(after > before + 0.5, "{before} {after}");
        // The wrapped reader reads as if the light were not there
        let plain = Daylight.read(&[&warm[0].crop]).unwrap().remove(0);
        let mut unlit = Unlit { reader: Daylight, light };
        assert!(unlit.read(&[&warm[0].crop]).unwrap()[0].stickers[0] > plain.stickers[0] + 0.3);
        assert_eq!((unlit.size(), unlit.ordered()), (1, true));
        unlit.light = Light::default();
        assert_eq!(unlit.read(&[&warm[0].crop]).unwrap()[0], plain);

        let day = samples([120, 120, 120]);
        assert!(learn(&mut Daylight, &day.iter().collect::<Vec<_>>(), |_| ()).unwrap().is_none());
    }

    /// Breaks if a value passes white and starts from black again, if the alpha changes, or if gains no lamp needs are taken.
    #[test]
    fn a_light_is_taken_out_of_every_pixel() {
        let mut crop = vec![200, 100, 100, 7, 0, 10, 255, 9];
        Light::new([2.0, 0.5, 1.5]).unwrap().remove(&mut crop);
        assert_eq!(crop, [255, 50, 150, 7, 0, 5, 255, 9]);
        Light::default().remove(&mut crop);
        assert_eq!(crop[..3], [255, 50, 150]);
        for wrong in [0.0, -1.0, 9.0, f32::NAN, f32::INFINITY] {
            assert_eq!(Light::new([1.0, wrong, 1.0]), None);
        }
    }
}
