//! Where the cube is, frame after frame (`detector.ts`): the detector's box, a second and closer look at a small
//! cube, the box smoothed and kept a few frames when the cube is lost, and the square the reader reads.

use anyhow::Result;

use crate::Frame;
use crate::geometry::{BoxF, reader_crop};

/// The cube found in a frame
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// In frame pixels
    pub boxed: BoxF,
    pub score: f32,
}

/// A frame, or a region of it, to look at
#[derive(Clone, Copy, Debug)]
pub struct Look<'a> {
    pub frame: &'a Frame<'a>,
    pub region: Option<BoxF>,
}

/// What finds the cube: the trained detector, or a stand-in in tests
pub trait Detector {
    /// The reader's square: the box's longer side times this
    fn crop_margin(&self) -> f64;
    /// One look at each frame (or region of it), all in one run, without the closer look: the cube when sure enough
    fn look(&mut self, looks: &[Look]) -> Result<Vec<Option<Detection>>>;
}

/// Below this share of the frame's longer side, a cube is looked at a second time, closer
pub const SMALL_CUBE: f64 = 0.25;
/// The closer look: a square of the box's longer side times this, around the box
pub const ZOOM: f64 = 4.0;

/// A cube too small in the frame for the detector to read it well at once
pub fn is_small(frame: &Frame, boxed: &BoxF) -> bool {
    boxed.w.max(boxed.h) < SMALL_CUBE * frame.width.max(frame.height) as f64
}

/// The closer look's square around a small cube
pub fn zoom_region(near: &BoxF) -> BoxF {
    let side = near.w.max(near.h) * ZOOM;
    BoxF { x: near.x + near.w / 2.0 - side / 2.0, y: near.y + near.h / 2.0 - side / 2.0, w: side, h: side }
}

fn one(detector: &mut (impl Detector + ?Sized), frame: &Frame, region: Option<BoxF>) -> Result<Option<Detection>> {
    Ok(detector.look(&[Look { frame, region }])?.pop().flatten())
}

/// One look at the whole frame, and a second, closer one when the cube found there, or the box followed so far
/// (`hint`) if none was, is small in the frame: the detector reads a cube of a few dozen pixels poorly once the
/// frame is shrunk to its input
pub fn detect_with_zoom(detector: &mut (impl Detector + ?Sized), frame: &Frame, hint: Option<&BoxF>) -> Result<Option<Detection>> {
    let found = one(detector, frame, None)?;
    match found.map(|d| d.boxed).or(hint.copied()) {
        Some(near) if is_small(frame, &near) => Ok(one(detector, frame, Some(zoom_region(&near)))?.or(found)),
        _ => Ok(found),
    }
}

/// How far each point of a softened picture is mixed with those around it, as shares of the picture's longer side; tried in turn.
/// Why two: large shapes on the stickers need the stronger one, and a small cube is lost in it
const SOFT: [f64; 2] = [1.0 / 180.0, 1.0 / 90.0];
/// Of so many pictures without a cube, one is looked at again softened: that look costs as much as the first
const AGAIN: u32 = 3;
/// How sure the detector must be of a cube in a softened picture. Why more than usual: of 612 photographs without a cube it saw one in
/// 34 more once they were softened, never surer than 0.7; of the drawn cubes found so nearly all were above 0.8
const SURELY: f32 = 0.8;
/// The longer side a picture is shrunk towards before it is softened, by whole steps: more than the detector sees of it
const ENOUGH: usize = 640;

/// A picture shrunk to one in so many points each way, each the mean of those it stands for. [Claude Opus 5.6, 2026-12-26]
fn shrunk(frame: &Frame, by: usize) -> (Vec<u8>, usize, usize) {
    let (width, height) = (frame.width / by, frame.height / by);
    let mut out = vec![255; width * height * 4];
    for (y, row) in out.chunks_exact_mut(width * 4).enumerate() {
        for (x, point) in row.chunks_exact_mut(4).enumerate() {
            for (c, v) in point.iter_mut().take(3).enumerate() {
                let lines = (0..by).map(|dy| ((y * by + dy) * frame.width + x * by) * 4 + c);
                let sum: u32 = lines.flat_map(|from| (0..by).map(move |dx| from + dx * 4)).map(|i| u32::from(frame.data[i])).sum();
                *v = (sum / (by * by) as u32) as u8;
            }
        }
    }
    (out, width, height)
}

/// What: a picture with each point the mean of those up to `reach` away. Why: shapes and patterns on the stickers melt into their
/// colour, and the detector, which learnt cubes of plain stickers, finds them. How: a sum that moves along each line and column, so
/// that it takes as long for any reach. [Claude Opus 5.6, 2026-12-26]
pub fn softened(frame: &Frame, reach: usize) -> Vec<u8> {
    let (width, height) = (frame.width, frame.height);
    let mut out = frame.data.to_vec();
    // Along the lines, then a line at a time down the columns, as a picture lies in memory
    for (row, from) in out.chunks_exact_mut(width * 4).zip(frame.data.chunks_exact(width * 4)) {
        let mut sum = [0u32; 3];
        let near = |i: usize| i.saturating_sub(reach)..(i + reach + 1).min(width);
        near(0).for_each(|k| (0..3).for_each(|c| sum[c] += u32::from(from[k * 4 + c])));
        for i in 0..width {
            let n = near(i).len() as u32;
            (0..3).for_each(|c| row[i * 4 + c] = (sum[c] / n) as u8);
            for c in 0..3 {
                sum[c] += from.get((i + reach + 1) * 4 + c).map_or(0, |v| u32::from(*v));
                sum[c] -= if i >= reach { u32::from(from[(i - reach) * 4 + c]) } else { 0 };
            }
        }
    }
    let from = out.clone();
    let line = |y: usize| &from[y * width * 4..][..width * 4];
    let mut sums = vec![0u32; width * 4];
    (0..(reach + 1).min(height)).for_each(|y| sums.iter_mut().zip(line(y)).for_each(|(sum, v)| *sum += u32::from(*v)));
    for (y, row) in out.chunks_exact_mut(width * 4).enumerate() {
        let n = ((y + reach + 1).min(height) - y.saturating_sub(reach)) as u32;
        row.iter_mut().zip(&sums).for_each(|(v, sum)| *v = (sum / n) as u8);
        if y + reach + 1 < height {
            sums.iter_mut().zip(line(y + reach + 1)).for_each(|(sum, v)| *sum += u32::from(*v));
        }
        if y >= reach {
            sums.iter_mut().zip(line(y - reach)).for_each(|(sum, v)| *sum -= u32::from(*v));
        }
    }
    out
}

fn iou(a: &BoxF, b: &BoxF) -> f64 {
    let ix = ((a.x + a.w).min(b.x + b.w) - a.x.max(b.x)).max(0.0);
    let iy = ((a.y + a.h).min(b.y + b.h) - a.y.max(b.y)).max(0.0);
    let union = a.w * a.h + b.w * b.h - ix * iy;
    (ix * iy) / if union == 0.0 { 1.0 } else { union }
}

/// The box followed from frame to frame: smoothed, kept a few frames when the cube is lost
#[derive(Clone, Debug)]
pub struct BoxTracker {
    boxed: Option<BoxF>,
    missed: u32,
    keep: u32,
    follow: f64,
}

impl Default for BoxTracker {
    fn default() -> Self {
        BoxTracker::new(8, 0.6)
    }
}

impl BoxTracker {
    /// `keep`: frames the box is kept without a cube; `follow`: share of the way to the new box at each frame
    pub fn new(keep: u32, follow: f64) -> Self {
        BoxTracker { boxed: None, missed: 0, keep, follow }
    }

    /// The box to read in this frame, given where the cube was found in it. A box no frame can hold (not
    /// finite, empty) counts as no cube: the site would follow it and never come back.
    pub fn update(&mut self, found: Option<BoxF>) -> Option<BoxF> {
        let Some(found) = found.filter(BoxF::is_real) else {
            if self.boxed.is_some() {
                self.missed += 1;
                if self.missed <= self.keep {
                    return self.boxed;
                }
            }
            self.boxed = None;
            return None;
        };
        self.missed = 0;
        // A jump (another place, a new cube): follow it at once; else smooth the jitter
        self.boxed = Some(match self.boxed {
            Some(last) if iou(&last, &found) >= 0.3 => {
                let ease = |from: f64, to: f64| from + (to - from) * self.follow;
                BoxF { x: ease(last.x, found.x), y: ease(last.y, found.y), w: ease(last.w, found.w), h: ease(last.h, found.h) }
            }
            _ => found,
        });
        self.boxed
    }

    /// The box followed so far (a hint for the next frame)
    pub fn current(&self) -> Option<BoxF> {
        self.boxed
    }

    pub fn reset(&mut self) {
        self.boxed = None;
        self.missed = 0;
    }
}

/// The square the reader reads, frame after frame: the detector looks at every frame until the reader reads the
/// cube, then only every `every` frames while it goes on reading it in the box followed (the cube moves little
/// from one frame to the next, and the detector costs as much as the reader)
pub struct CubeFollower<D: Detector> {
    pub boxes: BoxTracker,
    detector: D,
    every: u32,
    since: u32,
    reading: bool,
    /// Pictures in a row without a cube, if they are looked at again softened (`look_again`)
    without: Option<u32>,
    /// Which of `SOFT` found the cube last, or is tried next
    soft: usize,
}

impl<D: Detector> CubeFollower<D> {
    /// `every`: 3 live, as the site; 1 for a video, where every frame is looked at
    pub fn new(detector: D, every: u32) -> Self {
        CubeFollower { boxes: BoxTracker::default(), detector, every, since: 0, reading: false, without: None, soft: 0 }
    }

    /// What: from now on some of the pictures in which no cube is found are looked at a second time, softened, so that cubes with
    /// shapes or patterns on their stickers are found too. Why not always: videos are read as ChronoCube reads them.
    /// [Claude Opus 5.6, 2026-12-26]
    pub fn look_again(mut self) -> Self {
        self.without = Some(0);
        self
    }

    /// The cube in a picture softened, if it is this one's turn. [Claude Opus 5.6, 2026-12-26]
    fn again(&mut self, frame: &Frame, hint: Option<&BoxF>) -> Result<Option<Detection>> {
        let Some(without) = &mut self.without else { return Ok(None) };
        *without += 1;
        // A cube followed is looked for at once, as each of its pictures counts
        if hint.is_none() && !without.is_multiple_of(AGAIN) {
            return Ok(None);
        }
        let by = (frame.width.max(frame.height) / ENOUGH).max(1);
        let (small, width, height) = shrunk(frame, by);
        let reach = (SOFT[self.soft] * width.max(height) as f64).round().max(1.0) as usize;
        let soft = softened(&Frame { data: &small, width, height }, reach);
        let scaled = |b: &BoxF, by: f64| BoxF { x: b.x * by, y: b.y * by, w: b.w * by, h: b.h * by };
        let hint = hint.map(|b| scaled(b, 1.0 / by as f64));
        let found = detect_with_zoom(&mut self.detector, &Frame { data: &soft, width, height }, hint.as_ref())?;
        let found = found.filter(|found| found.score >= SURELY);
        if found.is_none() {
            self.soft = (self.soft + 1) % SOFT.len();
        }
        Ok(found.map(|found| Detection { boxed: scaled(&found.boxed, by as f64), ..found }))
    }

    pub fn detector(&self) -> &D {
        &self.detector
    }

    pub fn detector_mut(&mut self) -> &mut D {
        &mut self.detector
    }

    fn square(&self, boxed: Option<BoxF>) -> Option<BoxF> {
        boxed.map(|b| reader_crop(&b, self.detector.crop_margin()))
    }

    /// The reader's square in this frame (None: no cube)
    pub fn crop(&mut self, frame: &Frame) -> Result<Option<BoxF>> {
        let followed = self.reading && self.boxes.current().is_some() && {
            self.since += 1;
            self.since < self.every
        };
        let found = if followed {
            self.boxes.current()
        } else {
            self.since = 0;
            let hint = self.boxes.current();
            let detection = match detect_with_zoom(&mut self.detector, frame, hint.as_ref())? {
                Some(found) => Some(found),
                None => self.again(frame, hint.as_ref())?,
            };
            self.boxes.update(detection.map(|d| d.boxed))
        };
        self.reading = false;
        Ok(self.square(found))
    }

    /// The reader's squares in several frames in a row, as `crop` frame after frame would find them, the
    /// detector run on them all at once: every frame looked at (`every` 1), then the small cubes closer, at
    /// once too, but where the cube was lost (the closer look then goes where the box followed so far is)
    pub fn crop_batch(&mut self, frames: &[Frame]) -> Result<Vec<Option<BoxF>>> {
        if self.every != 1 {
            return frames.iter().map(|frame| self.crop(frame)).collect();
        }
        let whole: Vec<Look> = frames.iter().map(|frame| Look { frame, region: None }).collect();
        let found = if whole.is_empty() { Vec::new() } else { self.detector.look(&whole)? };
        let ahead: Vec<Look> = frames
            .iter()
            .zip(&found)
            .filter_map(|(frame, d)| d.filter(|d| is_small(frame, &d.boxed)).map(|d| Look { frame, region: Some(zoom_region(&d.boxed)) }))
            .collect();
        let mut closer = if ahead.is_empty() { Vec::new() } else { self.detector.look(&ahead)? }.into_iter();
        let mut out = Vec::with_capacity(frames.len());
        for (frame, first) in frames.iter().zip(found) {
            let detection = match first {
                Some(d) if is_small(frame, &d.boxed) => closer.next().flatten().or(first),
                Some(_) => first,
                None => match self.boxes.current() {
                    Some(hint) if is_small(frame, &hint) => one(&mut self.detector, frame, Some(zoom_region(&hint)))?,
                    _ => None,
                },
            };
            let boxed = self.boxes.update(detection.map(|d| d.boxed));
            out.push(self.square(boxed));
        }
        self.since = 0;
        self.reading = false;
        Ok(out)
    }

    /// Whether the reader read the cube in the last square (a layer mid-turn counts: the cube is there)
    pub fn read(&mut self, cube: bool) {
        self.reading = cube;
    }
}

/// A detector lent: a caller keeps its models across solves
impl<T: Detector + ?Sized> Detector for &mut T {
    fn crop_margin(&self) -> f64 {
        (**self).crop_margin()
    }
    fn look(&mut self, looks: &[Look]) -> Result<Vec<Option<Detection>>> {
        (**self).look(looks)
    }
}
