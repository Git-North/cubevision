//! How many pictures a second live mode reads.
//!
//! What: every picture of a quick camera while a cube not known yet is turned about fast, and about 30 a second otherwise. Why:
//! at 60 a side that flashes by is seen twice as often, and less blurred (drawn cubes at 720 degrees a second: known after 0.8 s,
//! not 1.2), but reading 60 draws 2.5 W and 30 draws 1.2 W (M2 Max). A known cube is followed at the 30 its rules were made for. [Claude Opus 5.6, 2026-12-26]

use cube_decode::orientation::{Mat3, angle_between};

/// Pictures a second asked of the camera, and about how many are read when there is no hurry
pub const QUICK: u32 = 60;
const CALM: f64 = 30.0;
/// Degrees a second from which the whole cube is turned fast, and over how long that is measured, seconds. Why not from one
/// picture to the next: the reader's word on the hold is off by a few degrees, which looks like 100 a second and more
const FAST: f64 = 120.0;
const OVER: f64 = 0.15;
/// How long it stays quick after the last fast turn, seconds: a hand stops for a moment to grip anew
const LINGER: f64 = 0.7;
/// Share of the time between two pictures that reading one may take
const FITS: f64 = 0.8;

/// What one picture showed
pub struct Sight {
    /// Whether the cube is in it, and a side of it was read
    pub cube: bool,
    pub read: bool,
    /// How the cube is held, where the reader tells it
    pub hold: Option<Mat3>,
    /// Whether the cube followed is the one in front of the camera
    pub known: bool,
}

#[derive(Default)]
pub struct Pace {
    /// A hold, and when it was seen
    from: Option<(Mat3, f64)>,
    /// When the cube was last turned fast
    fast: Option<f64>,
    /// How long reading a picture takes, seconds, smoothed
    takes: Option<f64>,
}

impl Pace {
    /// What: one in how many pictures to read from now on, of a camera that gives `fps`, after one that showed this at `t` and
    /// took so long to read, both in seconds
    pub fn one_in(&mut self, sight: &Sight, fps: f64, t: f64, took: f64) -> u32 {
        let takes = self.takes.map_or(took, |takes| takes + (took - takes) * 0.1);
        self.takes = Some(takes);
        if let Some(hold) = sight.hold {
            match self.from {
                Some((from, at)) if t - at >= OVER => {
                    if angle_between(&from, &hold) >= FAST * (t - at) {
                        self.fast = Some(t);
                    }
                    self.from = Some((hold, t));
                }
                None => self.from = Some((hold, t)),
                Some(_) => {}
            }
        }
        // In sight and yet nothing read: blurred
        if sight.cube && !sight.read {
            self.fast = Some(t);
        }
        let hurry = sight.cube && !sight.known && self.fast.is_some_and(|fast| t - fast <= LINGER);
        if hurry && takes * fps <= FITS { 1 } else { calm(fps) }
    }
}

/// One in how many pictures of a camera makes about 30 a second
pub fn calm(fps: f64) -> u32 {
    (fps / CALM).round().max(1.0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn about_y(degrees: f64) -> Mat3 {
        let (s, c) = degrees.to_radians().sin_cos();
        [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
    }

    /// The last word after a second of a cube turned at this speed, 60 pictures a second, each read in `took`
    fn after(speed: f64, known: bool, took: f64) -> u32 {
        let mut pace = Pace::default();
        let sight = |t: f64| Sight { cube: true, read: true, hold: Some(about_y(speed * t)), known };
        (0..60).map(|i| f64::from(i) / 60.0).map(|t| pace.one_in(&sight(t), 60.0, t, took)).last().unwrap()
    }

    /// Breaks if a cube tumbled fast is read at the slow rate, or battery is spent where the high one gains nothing: a cube that
    /// is known, lies still or is out of sight, or a computer that can't keep up. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn quick_only_while_an_unknown_cube_is_turned_fast() {
        assert_eq!(after(360.0, false, 0.008), 1);
        assert_eq!(after(360.0, true, 0.008), 2);
        assert_eq!(after(20.0, false, 0.008), 2);
        assert_eq!(after(360.0, false, 0.025), 2, "it can't keep up");
        let mut pace = Pace::default();
        let blurred = Sight { cube: true, read: false, hold: None, known: false };
        assert_eq!(pace.one_in(&blurred, 60.0, 0.0, 0.008), 1);
        let gone = Sight { cube: false, ..blurred };
        assert_eq!(pace.one_in(&gone, 60.0, 0.1, 0.008), 2);
        let still = Sight { cube: true, read: true, hold: Some(about_y(0.0)), known: false };
        assert_eq!(pace.one_in(&still, 60.0, 0.5, 0.008), 1, "a hand that grips anew");
        assert_eq!(pace.one_in(&still, 60.0, 1.0, 0.008), 2);
    }

    /// Breaks if a usual camera loses pictures, or a quicker one is not brought to about 30
    #[test]
    fn a_calm_camera_gives_about_thirty() {
        assert_eq!([15.0, 24.0, 30.0, 50.0, 60.0, 120.0].map(calm), [1, 1, 1, 2, 2, 4]);
    }
}
