//! A picture that shows what the last one read showed need not be read again.
//!
//! What: tells such pictures while the cube lies still. Why: reading 30 pictures a second draws 5 W on an M2 Max, and most of
//! the time a window is open nothing moves. Why no turn is missed: every picture is compared with the one the rest began with, not
//! with the one before it, so a slow turn adds up; the first that differs is read at once; and none is left out until the turns
//! made are settled. [Claude Opus 5.6, 2026-12-25]

use cube_infer::{BoxF, Frame};

/// The picture is compared as so many cells each way, by the mean of each of their colours
const SIDE: usize = 16;
/// How much the mean of a cell may change, of 255. A camera's noise moves one by 2 or so, another sticker by 20 and more
const NOISE: f32 = 8.0;
/// Pictures alike that are read before any is left out: longer than the tracker takes to settle a turn
const SETTLED: u32 = 30;
/// Of the pictures alike after that, one in so many is read all the same
const EVERY: u32 = 5;

type Cells = Vec<[f32; 3]>;

/// The picture the rest began with, where the cube was in it, and how many alike came since
#[derive(Default)]
pub struct Rest {
    first: Option<(Option<BoxF>, Cells)>,
    alike: u32,
}

/// What: the cells of the part of a frame where the cube is, or of all of it. Why colours, not grey: a red sticker in the place
/// of a green one can be as bright. [Claude Opus 5.6, 2026-12-25]
fn cells(frame: &Frame, part: Option<&BoxF>) -> Cells {
    let (width, height) = (frame.width as f64, frame.height as f64);
    let (x0, y0, x1, y1) = part.map_or((0.0, 0.0, width, height), |b| (b.x, b.y, b.x + b.w, b.y + b.h));
    let (x0, y0) = (x0.clamp(0.0, width) as usize, y0.clamp(0.0, height) as usize);
    let (x1, y1) = (x1.clamp(0.0, width) as usize, y1.clamp(0.0, height) as usize);
    let (w, h) = (x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1));
    let mut sums = vec![([0u32; 3], 0u32); SIDE * SIDE];
    // Some hundred and fifty pixels a cell are enough for a mean
    let step = (w.min(h) / (SIDE * 12)).max(1);
    for y in (y0..y1).step_by(step) {
        let row = (y - y0) * SIDE / h * SIDE;
        for x in (x0..x1).step_by(step) {
            let (sum, count) = &mut sums[row + (x - x0) * SIDE / w];
            let at = (y * frame.width + x) * 4;
            (0..3).for_each(|c| sum[c] += u32::from(frame.data[at + c]));
            *count += 1;
        }
    }
    sums.into_iter().map(|(sum, count)| sum.map(|sum| sum as f32 / count.max(1) as f32)).collect()
}

impl Rest {
    /// Whether this picture may be left out. `settled`: no turn is waiting to be settled, and nothing is being worked out
    pub fn skips(&mut self, frame: &Frame, settled: bool) -> bool {
        let alike = self.first.as_ref().is_some_and(|(part, first)| {
            let now = cells(frame, part.as_ref());
            now.iter().zip(first).all(|(now, first)| now.iter().zip(first).all(|(a, b)| (a - b).abs() <= NOISE))
        });
        self.alike = if alike && settled { self.alike + 1 } else { 0 };
        self.alike > SETTLED && !(self.alike - SETTLED).is_multiple_of(EVERY)
    }

    /// This picture was read, and the cube was found there. The next are compared with it, unless it was itself like the first
    pub fn read(&mut self, frame: &Frame, part: Option<&BoxF>) {
        if self.alike == 0 {
            self.first = Some((part.copied(), cells(frame, part)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 320;
    const HEIGHT: usize = 240;

    /// A picture of coloured squares with a camera's noise; `turned`: how far one of them has gone to another colour, 0 to 1
    fn picture(seed: &mut u32, turned: f32) -> Vec<u8> {
        let mut noise = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((*seed >> 20) % 25) as f32 - 12.0
        };
        let colours = [[200.0, 30.0, 40.0], [40.0, 160.0, 70.0], [240.0, 240.0, 235.0]];
        let mut out = Vec::with_capacity(WIDTH * HEIGHT * 4);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let square = (x / 24 + y / 24) % 3;
                let (from, to) = (colours[square], colours[(square + 1) % 3]);
                let moved = if (120..144).contains(&x) && (96..120).contains(&y) { turned } else { 0.0 };
                out.extend((0..3).map(|c| (from[c] + (to[c] - from[c]) * moved + noise()).clamp(0.0, 255.0) as u8));
                out.push(255);
            }
        }
        out
    }

    /// Goes through a picture as the live screen does; whether it was left out
    fn shown(rest: &mut Rest, data: &[u8], settled: bool) -> bool {
        let frame = Frame { data, width: WIDTH, height: HEIGHT };
        let skipped = rest.skips(&frame, settled);
        if !skipped {
            rest.read(&frame, Some(&BoxF { x: 60.0, y: 40.0, w: 170.0, h: 170.0 }));
        }
        skipped
    }

    /// Breaks if a cube that lies still is read 30 times a second, or one sticker that changed is not read at once: a turn would
    /// be missed. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_cube_at_rest_is_read_now_and_then_and_a_change_at_once() {
        let (mut rest, mut seed) = (Rest::default(), 1);
        let left_out = (0..130).filter(|_| shown(&mut rest, &picture(&mut seed, 0.0), true)).count();
        assert_eq!(left_out, 80, "of the last hundred, one in five is read");
        assert!(!shown(&mut rest, &picture(&mut seed, 1.0), true), "a sticker changed");
        // What follows is read for a while: the turn has to settle
        assert!((0..SETTLED).all(|_| !shown(&mut rest, &picture(&mut seed, 1.0), true)));
    }

    /// Breaks if a change so slow that no picture differs from the one before is left out to its end, or pictures are left out
    /// while a turn is unsettled. [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_slow_change_adds_up_and_nothing_is_left_out_before_it_is_settled() {
        let (mut rest, mut seed) = (Rest::default(), 2);
        (0..60).for_each(|_| {
            shown(&mut rest, &picture(&mut seed, 0.0), true);
        });
        // A sticker's change in 200 pictures: less than the noise from one to the next. Yet it is seen long before half of it
        let first = (1..=200).map(|i| i as f32 / 200.0).find(|&turned| {
            shown(&mut rest, &picture(&mut seed, turned), true);
            rest.alike == 0
        });
        assert!(first.is_some_and(|first| first < 0.3), "{first:?}");
        // A turn that waits to be settled
        let mut rest = Rest::default();
        assert!((0..100).all(|_| !shown(&mut rest, &picture(&mut seed, 0.0), false)));
    }
}
