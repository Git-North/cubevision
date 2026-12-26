//! Stickers told apart by comparing them with each other and with the cube's own six middles, instead of with colours learnt
//! beforehand.
//!
//! Why: a lamp moves all colours of a cube the same way. Orange looks red under a warm one, but it still looks like the orange
//! middle and unlike the red one. Why the sides are named first: measured on drawn cubes, most mistakes in such light were no
//! single stickers. The whole cube was taken for one held half a turn round, red for orange and green for blue.
//! Why beside the reader and not in its place: the reader finds the sides and sees fingers, and its word still counts. Off
//! unless switched on, as only drawn cubes were tried. [Claude Opus 5.6, 2026-12-26]

use std::sync::OnceLock;

use anyhow::Result;
use cube_decode::FaceReading;
use cube_decode::orientation::{FACE_NORMALS, Mat3, holds, mul, nearest_rotation, transpose};

use crate::light::{Light, level};
use crate::output::{Reader, ReaderOutput, readings_from_output};

/// A colour as compared: red against green, blue against green, and how bright, in logarithms. Why logarithms: a lamp then adds
/// the same to every colour
type Shade = [f64; 3];

/// Stickers as they mostly look in daylight (U R F D L B): what the first pictures are compared with
const USUAL: [[f64; 3]; 6] =
    [[240.0, 240.0, 240.0], [195.0, 35.0, 42.0], [0.0, 155.0, 80.0], [250.0, 212.0, 10.0], [250.0, 115.0, 5.0], [0.0, 80.0, 185.0]];
/// Added to each channel: near black the logarithm would be all noise
const DARK: f64 = 12.0;
/// How much brightness counts beside the two colours: the sides of a cube are never lit alike
const BRIGHT: f64 = 0.8;
/// How far a sticker lies from its colour as a rule, and the most one sticker can speak against a colour: a glare is no proof
const SPREAD: f64 = 0.18;
const FAR: f64 = 7.0;
/// Pictures of a middle that the usual shade counts for, and how many are remembered at most
const USUAL_WORTH: f64 = 1.0;
const MOST: f64 = 12.0;
/// How far a lamp moves the three as a rule, and how far once the middles were seen this often
const LAMP: Shade = [0.6, 0.9, 0.8];
const SETTLED: f64 = 0.15;
const SEEN: f64 = 6.0;
/// How far a middle lies from its colour, when the lamp is worked out from it
const MIDDLE: f64 = 0.2;
/// What a sticker that is no middle counts when the sides are named
const OTHERS: f64 = 0.3;
/// How much better other names than the reader's must fit; far more with one middle alone, which any lamp can explain
const RENAME: f64 = 10.0;
const ALONE: f64 = 60.0;
/// The share of a side's own brightness that is taken from its middle in the same picture
const OWN: f64 = 0.5;
/// Seen flatter than this (cosine) a side's stickers are too thin to be looked at
const FLAT: f64 = 0.4;
/// The eye's distance in cubies: a cube at arm's length from a webcam
const EYE: f64 = 18.0;
/// Half of a sticker looked at, in cubies, and points along and across it; the same while the place is looked for
const PATCH: (f64, usize) = (0.24, 5);
const SEARCH: (f64, usize) = (0.36, 3);
/// Points of one sticker that differ more than this share are no one colour: an edge, a finger, a glare
const MIXED: f64 = 0.18;
/// How far the lamp must have moved red or blue against green, over how many middles, before anything is changed. Why: the reader
/// learnt to put up with 12 % either way. Without this limit daylight was read worse than by the reader alone (6.4 % of the
/// stickers wrong instead of 3.1 %)
const STRONG: f64 = 0.33;
const KNOWN: usize = 3;
/// What the first guess of the lamp counts beside the middles seen: of red, orange and yellow alone nobody could tell its blue
const GUESS: f64 = 60.0;
/// No colour is ever ruled out
const FLOOR: f64 = 0.02;

/// Where the middle of a sticker is, a cubie being 1 wide: each side row by row, as the reader gives them
fn place(face: usize, cell: usize) -> [f64; 3] {
    let (row, col) = ((cell / 3) as f64 - 1.0, (cell % 3) as f64 - 1.0);
    match face {
        0 => [col, 1.5, row],
        1 => [1.5, -row, -col],
        2 => [col, -row, 1.5],
        3 => [col, -1.5, -row],
        4 => [-1.5, -row, col],
        _ => [-col, -row, -1.5],
    }
}

fn turned(m: &Mat3, p: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| m[i * 3 + k] * p[k]).sum())
}

/// What: the 24 ways a cube can be taken for itself turned as a whole, and where each takes every sticker (side * 9 + cell).
/// The first is the one that changes nothing. [Claude Opus 5.6, 2026-12-26]
fn names() -> &'static [(Mat3, [usize; 54])] {
    static NAMES: OnceLock<Vec<(Mat3, [usize; 54])>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let places: [[f64; 3]; 54] = std::array::from_fn(|i| place(i / 9, i % 9));
        let near = |p: [f64; 3]| places.iter().position(|q| (0..3).all(|k| (p[k] - q[k]).abs() < 0.1)).unwrap_or(0);
        let mut all: Vec<_> =
            holds().iter().map(|hold| (hold.matrix, std::array::from_fn(|i| near(turned(&hold.matrix, &places[i]))))).collect();
        all.sort_by_key(|(_, to): &(Mat3, [usize; 54])| (0..54).filter(|&i| to[i] != i).count());
        all
    })
}

/// A sticker (side * 9 + cell) and the points of it that are looked at
type Looked = (usize, Vec<[f64; 2]>);

/// What: where the points looked at lie in a crop, from its middle: for each sticker in sight, side * 9 + cell. The cube's
/// corners fill the detector's box, which the crop has in its middle. Also a cubie's size in pixels. [Claude Opus 5.6, 2026-12-26]
fn points(hold: &Mat3, wide: f64, (half, n): (f64, usize)) -> (Vec<Looked>, f64) {
    let seen = |p: &[f64; 3]| {
        let p = turned(hold, p);
        let near = EYE / (EYE - p[2]);
        [p[0] * near, -p[1] * near]
    };
    let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
    for corner in 0..8 {
        let p = seen(&std::array::from_fn(|k| if corner >> k & 1 == 0 { -1.5 } else { 1.5 }));
        for k in 0..2 {
            (low[k], high[k]) = (low[k].min(p[k]), high[k].max(p[k]));
        }
    }
    let scale = wide / (high[0] - low[0]).max(high[1] - low[1]);
    let step = |i: usize| half * (2.0 * i as f64 / (n - 1) as f64 - 1.0);
    let of = |sticker: usize| {
        let (middle, normal) = (place(sticker / 9, sticker % 9), FACE_NORMALS[sticker / 9]);
        let across: Vec<usize> = (0..3).filter(|&k| normal[k] == 0.0).collect();
        let point = |i: usize| {
            let mut p = middle;
            p[across[0]] += step(i % n);
            p[across[1]] += step(i / n);
            let p = seen(&p);
            std::array::from_fn(|k| (p[k] - (low[k] + high[k]) / 2.0) * scale)
        };
        (sticker, (0..n * n).map(point).collect())
    };
    let in_sight = |sticker: &usize| turned(hold, &FACE_NORMALS[sticker / 9])[2] > FLAT;
    ((0..54).filter(in_sight).map(of).collect(), scale)
}

fn shade(rgb: [f64; 3]) -> Shade {
    let [r, g, b] = rgb.map(|v| (v + DARK).ln());
    [r - g, b - g, (r + g + b) / 3.0]
}

/// The colour a shade was made of
fn rgb([red, blue, bright]: &Shade) -> [f64; 3] {
    let green = bright - (red + blue) / 3.0;
    [red + green, green, blue + green].map(|v| (v.exp() - DARK).max(0.0))
}

/// What: the shade of each sticker in sight, None where it is hidden or no one colour. Why the place is looked for: the
/// detector's box is off by a few pixels, and a sticker seen flat is only a few wide. It is right where each sticker is most of
/// one colour. [Claude Opus 5.6, 2026-12-26]
fn looked_at(crop: &[u8], size: usize, hold: &Mat3, margin: f64) -> [Option<Shade>; 54] {
    let middle = size as f64 / 2.0;
    let pixel = |[x, y]: [f64; 2]| -> [f64; 3] {
        let on = |v: f64| (middle + v).clamp(0.0, size as f64 - 1.0) as usize;
        let from = (on(y) * size + on(x)) * 4;
        std::array::from_fn(|c| f64::from(crop[from + c]))
    };
    let moved = |[x, y]: [f64; 2], (zoom, dx, dy): (f64, f64, f64)| [x * zoom + dx, y * zoom + dy];
    let (around, scale) = points(hold, size as f64 / margin, SEARCH);
    let uneven = |by: (f64, f64, f64)| -> f64 {
        let one = |points: &Vec<[f64; 2]>| {
            let centre = pixel(moved(points[points.len() / 2], by));
            points.iter().map(|&p| pixel(moved(p, by)).iter().zip(centre).map(|(a, b)| (a - b).abs()).sum::<f64>().min(60.0)).sum::<f64>()
        };
        around.iter().map(|(_, points)| one(points)).sum()
    };
    let mut best = (1.0, 0.0, 0.0);
    for step in [0.16, 0.08] {
        let from = best;
        // A little better is chance: then it stays
        let mut least = uneven(from) * 0.98;
        for i in (0..27).filter(|&i| i != 13) {
            let by = |k: i32| f64::from(i / k % 3 - 1) * step;
            let to = (from.0 + by(9) / 3.0, from.1 + by(3) * scale, from.2 + by(1) * scale);
            let now = uneven(to);
            if now < least {
                (least, best) = (now, to);
            }
        }
    }
    let mut out = [None; 54];
    for (sticker, points) in points(hold, size as f64 / margin, PATCH).0 {
        let mut seen: [Vec<f64>; 3] = Default::default();
        for p in points {
            seen.iter_mut().zip(pixel(moved(p, best))).for_each(|(all, v)| all.push(v));
        }
        seen.iter_mut().for_each(|all| all.sort_by(f64::total_cmp));
        // Between the quarters: a few odd points (a logo, a spark of light) say nothing against the rest. The median before the
        // logarithm, not after: the noise of a dark channel would count as another colour
        let (n, rgb) = (seen[0].len(), std::array::from_fn(|c| seen[c][seen[c].len() / 2]));
        let spread = seen.iter().map(|all| all[n * 3 / 4] - all[n / 4]).fold(0.0, f64::max);
        let bright = rgb.iter().copied().fold(0.0, f64::max);
        out[sticker] = (spread <= MIXED * (bright + DARK)).then(|| shade(rgb));
    }
    out
}

/// How much speaks against a sticker having a colour
fn against(seen: &Shade, colour: &Shade) -> f64 {
    let far: f64 = (0..3).map(|k| (if k == 2 { BRIGHT } else { 1.0 } * (seen[k] - colour[k])).powi(2)).sum();
    (far / (2.0 * SPREAD * SPREAD)).min(FAR)
}

/// The sides named one way: what speaks against it, and the six colours in the light that follows from it
struct Named {
    against: f64,
    way: usize,
    colours: [Shade; 6],
}

/// What the six middles look like in the light there is now. [Claude Opus 5.6, 2026-12-26]
#[derive(Clone, Debug, Default)]
pub struct Middles {
    seen: [Shade; 6],
    times: [f64; 6],
}

impl Middles {
    pub fn reset(&mut self) {
        *self = Middles::default();
    }

    /// How far the light has moved the middles seen from the usual ones; None: too few seen. [Claude Opus 5.6, 2026-12-26]
    fn moved(&self) -> Option<Shade> {
        let known: Vec<usize> = (0..6).filter(|&c| self.times[c] > 0.0).collect();
        let usual = USUAL.map(shade);
        let mean = |k: usize| known.iter().map(|&c| self.seen[c][k] - usual[c][k]).sum::<f64>() / known.len() as f64;
        (!known.is_empty()).then(|| std::array::from_fn(mean))
    }

    /// Whether the light is one the reader was not trained for. [Claude Opus 5.6, 2026-12-26]
    pub fn strong(&self) -> bool {
        let enough = self.times.iter().filter(|times| **times > 0.0).count() >= KNOWN;
        enough && self.moved().is_some_and(|moved| moved[0].abs().max(moved[1].abs()) > STRONG)
    }

    /// What: the gains that undo the lamp, as the middles tell it; none in a light the reader puts up with. Why: with the light taken
    /// out first, the reader also tells right how the cube is held. Why from the colours themselves and not from `moved` alone: near
    /// black a logarithm hides most of the lamp, and only half of a candle's was taken out. [Claude Opus 5.6, 2026-12-26]
    pub fn light(&self) -> Light {
        let Some(moved) = self.moved().filter(|_| self.strong()) else { return Light::default() };
        let known: Vec<usize> = (0..6).filter(|&c| self.times[c] > 0.0).collect();
        // Red, green and blue of the middles seen, against the usual ones
        let gain = |channel: usize, guess: f64| {
            let seen: f64 = known.iter().map(|&c| rgb(&self.seen[c])[channel]).sum();
            let usual: f64 = known.iter().map(|&c| USUAL[c][channel]).sum();
            (seen + GUESS * guess) / (usual + GUESS)
        };
        let [red, green, blue] = [gain(0, moved[0].exp()), gain(1, 1.0), gain(2, moved[1].exp())];
        level((green / red) as f32, (green / blue) as f32, 1.0)
    }

    /// The six colours as known so far. One whose middle was not seen yet: the usual one, moved as the others were. [Claude Opus 5.6, 2026-12-26]
    fn colours(&self) -> [Shade; 6] {
        let usual = USUAL.map(shade);
        let moved = self.moved().unwrap_or_default();
        let worth = |c: usize, k: usize| USUAL_WORTH * (usual[c][k] + moved[k]) + self.times[c] * self.seen[c][k];
        std::array::from_fn(|c| std::array::from_fn(|k| worth(c, k) / (USUAL_WORTH + self.times[c])))
    }

    /// What: the sides named in one of the 24 ways. The middles, named so, tell the lamp; then it counts how far that lamp is from
    /// a usual one, and how near the middles and all other stickers come to a colour of the cube in it. [Claude Opus 5.6, 2026-12-26]
    fn named(&self, way: usize, known: &[Shade; 6], seen: &[Option<Shade>; 54], middles: &[(usize, Shade)]) -> Named {
        let to = &names()[way].1;
        let settled = self.times.iter().sum::<f64>() >= SEEN;
        let (weight, mut off) = (1.0 / (MIDDLE * MIDDLE), 0.0);
        let moved: Shade = std::array::from_fn(|k| {
            let usual = if settled { SETTLED } else { LAMP[k] };
            let sum: f64 = middles.iter().map(|(f, seen)| seen[k] - known[to[f * 9 + 4] / 9][k]).sum();
            let moved = sum * weight / (middles.len() as f64 * weight + 1.0 / (usual * usual));
            off += (moved / usual).powi(2) / 2.0;
            moved
        });
        let colours: [Shade; 6] = known.map(|colour| std::array::from_fn(|k| colour[k] + moved[k]));
        off += middles.iter().map(|(f, seen)| against(seen, &colours[to[f * 9 + 4] / 9])).sum::<f64>();
        for (i, one) in seen.iter().enumerate().filter(|(i, _)| i % 9 != 4) {
            let Some(one) = one else { continue };
            let one = evened(one, seen, i / 9, &colours[to[i / 9 * 9 + 4] / 9]);
            off += OTHERS * colours.iter().map(|colour| against(&one, colour)).fold(f64::MAX, f64::min);
        }
        if way != 0 {
            off += if middles.len() > 1 { RENAME } else { ALONE };
        }
        Named { against: off, way, colours }
    }

    /// What: a crop read with the lamp's light taken out, as far as it is known from the crops before, and what was read compared. The
    /// output's orientation is the one after comparing. [Claude Opus 5.6, 2026-12-26]
    pub fn read(&mut self, reader: &mut dyn Reader, crop: &[u8], margin: f64) -> Result<(ReaderOutput, Vec<FaceReading>)> {
        let mut lit = crop.to_vec();
        self.light().remove(&mut lit);
        let mut out = reader.read(&[&lit])?.remove(0);
        let mut faces = readings_from_output(&out, reader.ordered(), false);
        if let Some(orientation) = out.orientation64() {
            // The middles are looked at in the crop as it came: the light is theirs to tell
            let hold = self.compare(&mut faces, crop, &orientation, margin);
            out.orientation = Some(hold.map(|v| v as f32));
        }
        Ok((out, faces))
    }

    /// What: the sides read, named and their stickers weighed again by how they compare. `crop`: what the reader read, RGBA,
    /// `margin` times the detector's box; `orientation`: how the reader says the cube is held. Gives back how it is held after
    /// this. Nothing is changed unless the light is a strongly coloured one. A sticker that can't be looked at stays as the reader has it. [Claude Opus 5.6, 2026-12-26]
    pub fn compare(&mut self, faces: &mut [FaceReading], crop: &[u8], orientation: &Mat3, margin: f64) -> Mat3 {
        let (size, hold) = ((crop.len() / 4).isqrt(), nearest_rotation(orientation));
        if size == 0 || faces.is_empty() || hold.iter().any(|v| !v.is_finite()) {
            return *orientation;
        }
        let seen = looked_at(crop, size, &hold, margin);
        let middles: Vec<(usize, Shade)> = (0..6).filter_map(|f| Some((f, seen[f * 9 + 4]?))).collect();
        let known = self.colours();
        let ways = if middles.is_empty() { 1 } else { names().len() };
        let best = (0..ways).map(|way| self.named(way, &known, &seen, &middles)).min_by(|a, b| a.against.total_cmp(&b.against));
        let Some(Named { way, colours, .. }) = best else { return *orientation };
        let (matrix, to) = &names()[way];
        for (f, shade) in &middles {
            let c = to[f * 9 + 4] / 9;
            self.times[c] = (self.times[c] + 1.0).min(MOST);
            (0..3).for_each(|k| self.seen[c][k] += (shade[k] - self.seen[c][k]) / self.times[c]);
        }
        if !self.strong() {
            return *orientation;
        }
        for face in faces.iter_mut() {
            let f = face.center as usize;
            let name = to[f * 9 + 4] / 9;
            let mut stickers = [None; 9];
            for (i, read) in face.stickers.iter().enumerate() {
                stickers[to[f * 9 + i] % 9] = read.map(|read| match &seen[f * 9 + i] {
                    Some(one) => weighed(&read, &evened(one, &seen, f, &colours[name]), &colours),
                    None => read,
                });
            }
            face.stickers = stickers;
            face.center = name as u8;
            if way != 0 && middles.len() < 2 {
                // One middle tells which side it is, not how it lies
                face.rotation = None;
            }
        }
        mul(&hold, &transpose(matrix))
    }
}

/// A sticker as bright as if its side were lit like the others, by the side's middle
fn evened(one: &Shade, seen: &[Option<Shade>; 54], face: usize, middle: &Shade) -> Shade {
    let own = seen[face * 9 + 4].map_or(0.0, |own| OWN * (own[2] - middle[2]));
    [one[0], one[1], one[2] - own]
}

/// The reader's word on a sticker together with how near it comes to each colour. [Claude Opus 5.6, 2026-12-26]
fn weighed(read: &[f32; 6], seen: &Shade, colours: &[Shade; 6]) -> [f32; 6] {
    let logs: [f64; 6] = std::array::from_fn(|c| f64::from(read[c]).max(1e-6).ln() - against(seen, &colours[c]));
    let most = logs.iter().copied().fold(f64::MIN, f64::max);
    let sum: f64 = logs.iter().map(|log| (log - most).exp()).sum();
    logs.map(|log| (FLOOR + (1.0 - 6.0 * FLOOR) * (log - most).exp() / sum) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_decode::orientation::{IDENTITY, angle_between};

    const SIZE: usize = 200;
    const MARGIN: f64 = 1.5;
    const LAMP: [f64; 3] = [1.4, 0.95, 0.4];

    /// Side f of the cube shows these colours; each has all six somewhere
    fn state(f: usize, cell: usize) -> usize {
        if cell == 4 { f } else { (f * 2 + cell * 5 + cell / 3) % 6 }
    }

    /// A cube held so, under a lamp, before a grey wall
    fn crop(hold: &Mat3, lamp: [f64; 3]) -> Vec<u8> {
        let mut out: Vec<u8> = [90, 85, 80, 255].repeat(SIZE * SIZE);
        for (half, black) in [(0.5, true), (0.44, false)] {
            for (i, points) in points(hold, SIZE as f64 / MARGIN, (half, 45)).0 {
                let colour = if black { [10.0; 3] } else { USUAL[state(i / 9, i % 9)] };
                for [x, y] in points {
                    let from = ((SIZE as f64 / 2.0 + y) as usize * SIZE + (SIZE as f64 / 2.0 + x) as usize) * 4;
                    (0..3).for_each(|c| out[from + c] = (colour[c] * lamp[c]).min(255.0) as u8);
                }
            }
        }
        out
    }

    /// Two sides to the camera, or three; and the same turned about the upright axis
    fn view(yaw: f64, pitch: f64) -> Mat3 {
        let ((s, c), (t, d)) = (yaw.to_radians().sin_cos(), pitch.to_radians().sin_cos());
        mul(&[1.0, 0.0, 0.0, 0.0, d, -t, 0.0, t, d], &[c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c])
    }

    fn surely(colour: usize) -> [f32; 6] {
        std::array::from_fn(|c| if c == colour { 0.9 } else { 0.02 })
    }

    /// What a reader fooled by the lamp says of a cube held so: orange is red, and the whole cube is half a turn round
    fn fooled(hold: &Mat3) -> (Vec<FaceReading>, Mat3) {
        let (matrix, to) = names().iter().find(|(m, _)| *m == [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0]).expect("half a turn");
        let told = mul(hold, matrix);
        let faces = (0..6).filter(|&f| turned(&told, &FACE_NORMALS[f])[2] > FLAT).map(|f| FaceReading {
            center: f as u8,
            stickers: std::array::from_fn(|cell| {
                let true_one = to[f * 9 + cell];
                Some(surely([0, 1, 2, 3, 1, 2][state(true_one / 9, true_one % 9)]))
            }),
            rotation: Some([0.97, 0.01, 0.01, 0.01]),
        });
        (faces.collect(), told)
    }

    fn likeliest(p: &[f32; 6]) -> usize {
        (0..6).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap()
    }

    /// Breaks if under a strong lamp the sides keep the wrong names, orange stays red, or the hold is told as it was read.
    #[test]
    fn a_cube_taken_for_one_turned_about_is_put_right() {
        let mut middles = Middles::default();
        for i in 0..8 {
            let hold = view(35.0 + 45.0 * f64::from(i), if i % 2 == 0 { 30.0 } else { -30.0 });
            let (mut faces, told) = fooled(&hold);
            let after = middles.compare(&mut faces, &crop(&hold, LAMP), &told, MARGIN);
            // The first pictures only teach it the middles
            if i < 4 {
                continue;
            }
            assert!(middles.strong());
            assert!(angle_between(&after, &hold) < 1.0, "{i}: held otherwise");
            for face in &faces {
                let f = face.center as usize;
                assert!(turned(&hold, &FACE_NORMALS[f])[2] > FLAT, "{i}: side {f} is not in sight");
                for (cell, read) in face.stickers.iter().enumerate() {
                    assert_eq!(likeliest(&read.unwrap()), state(f, cell), "{i}: side {f}, sticker {cell}");
                }
            }
        }
        // The lamp is told: red has to go down, blue up
        let light = middles.light();
        assert!(light.gains[0] < 0.85 && light.gains[2] > 1.7, "{light:?}");
        middles.reset();
        assert!(!middles.strong() && middles.light().is_none());
    }

    /// Breaks if anything is changed in daylight, which the reader reads better alone; or without a cube or a hold to go by.
    #[test]
    fn daylight_is_left_to_the_reader() {
        let mut middles = Middles::default();
        for i in 0..8 {
            let hold = view(35.0 + 45.0 * f64::from(i), if i % 2 == 0 { 30.0 } else { -30.0 });
            let (before, told) = fooled(&hold);
            let mut faces = before.clone();
            assert_eq!(middles.compare(&mut faces, &crop(&hold, [1.05, 1.0, 0.92]), &told, MARGIN), told);
            assert_eq!(faces, before);
        }
        assert!(!middles.strong() && middles.light().is_none());
        let mut middles = Middles::default();
        let (before, _) = fooled(&IDENTITY);
        for (crop, hold) in [(Vec::new(), IDENTITY), (crop(&IDENTITY, LAMP), [f64::NAN; 9])] {
            let mut faces = before.clone();
            middles.compare(&mut faces, &crop, &hold, MARGIN);
            assert_eq!(faces, before);
        }
        middles.compare(&mut [], &crop(&IDENTITY, LAMP), &IDENTITY, MARGIN);
        assert_eq!(middles.times, [0.0; 6]);
    }

    /// Breaks if a sticker half covered is taken for one colour, or a hidden one is given one.
    #[test]
    fn a_sticker_half_covered_is_not_looked_at() {
        let hold = view(35.0, 30.0);
        let mut seen = crop(&hold, [1.0; 3]);
        let whole = looked_at(&seen, SIZE, &hold, MARGIN);
        assert_eq!(whole.iter().flatten().count(), points(&hold, 100.0, PATCH).0.len());
        let front = 2 * 9 + 4;
        let at = points(&hold, SIZE as f64 / MARGIN, (0.3, 31)).0.into_iter().find(|(i, _)| *i == front).unwrap().1;
        for (_, [x, y]) in at.into_iter().enumerate().filter(|(i, _)| i % 31 < 15) {
            let from = ((SIZE as f64 / 2.0 + y) as usize * SIZE + (SIZE as f64 / 2.0 + x) as usize) * 4;
            seen[from..from + 3].copy_from_slice(&[214, 160, 130]);
        }
        let covered = looked_at(&seen, SIZE, &hold, MARGIN);
        assert!(whole[front].is_some() && covered[front].is_none());
    }

    /// Breaks if the reader is given the lamp's light once it is known, or its hold is handed on uncorrected.
    #[test]
    fn the_reader_sees_the_cube_without_the_lamp() {
        struct Fooled(Mat3, Vec<u8>);
        impl Reader for Fooled {
            fn size(&self) -> usize {
                SIZE
            }
            fn ordered(&self) -> bool {
                true
            }
            fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
                self.1 = crops[0].to_vec();
                let (faces, told) = fooled(&self.0);
                let mut out = ReaderOutput {
                    present: [0.0; 6],
                    stickers: vec![0.0; 6 * 9 * 7],
                    turning: 0.0,
                    orientation: Some(told.map(|v| v as f32)),
                };
                for face in faces {
                    let f = face.center as usize;
                    out.present[f] = 1.0;
                    for (cell, read) in face.stickers.iter().enumerate() {
                        out.stickers[(f * 9 + cell) * 7..][..6].copy_from_slice(&read.unwrap());
                    }
                }
                Ok(vec![out])
            }
        }
        let mut middles = Middles::default();
        for i in 0..8 {
            let hold = view(35.0 + 45.0 * f64::from(i), if i % 2 == 0 { 30.0 } else { -30.0 });
            let raw = crop(&hold, LAMP);
            let mut reader = Fooled(hold, Vec::new());
            let known = middles.strong();
            let (out, faces) = middles.read(&mut reader, &raw, MARGIN).unwrap();
            assert_eq!(reader.1 != raw, known, "{i}");
            if known {
                assert!(angle_between(&out.orientation64().unwrap(), &hold) < 1.0 && faces.len() > 1);
            }
        }
        assert!(middles.strong());
    }
}
