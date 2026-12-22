//! How the whole cube is held, frame after frame, while it is filmed: what the live mode needs to turn the cube on screen
//! as the one in the hands. Why apart from `orientation`: that one looks at a whole solve, back and forth, and can undo a
//! slip once it has seen what came after; here each frame is answered as it comes. [Claude Opus 5.6, 2026-12-23]

use crate::orientation::{IDENTITY, Mat3, angle_between, holds, mean_rotation, mul, nearest_rotation, snap, transpose};

/// Frames held still, white on top and green in front, that the camera's place is learnt from
const START: usize = 8;
/// They count as still within this angle of their mean, degrees
const STILL: f64 = 12.0;
/// How fast a hand turns the whole cube, degrees per ms (as `orientation`'s)
const HAND_SPEED: f64 = 0.6;
/// A jump past what a hand does by this much is not believed at once, degrees
const JUMP: f64 = 45.0;
/// It is a slip of the reader when one of the cube's symmetries brings it back this near, degrees
const NEAR: f64 = 25.0;
/// A slip that lasts longer was a real turn nobody saw, ms
const SLIP: f64 = 700.0;

/// What: the cube's hold as its cuber sees it, from the reader's orientations. Why the first frames: the camera may stand
/// anywhere, and they tell where, as the live mode starts with white on top and green in front.
#[derive(Clone, Debug, Default)]
pub struct Spin {
    /// Takes the cuber's frame to the camera's, once learnt
    camera: Option<Mat3>,
    first: Vec<Mat3>,
    /// The last orientation believed, in the camera's frame, and when
    last: Option<(f64, Mat3)>,
    /// Since when the reader has been slipping
    slipping: Option<f64>,
}

impl Spin {
    /// The cube is held white on top, green in front, again: the camera's place is learnt anew
    pub fn reset(&mut self) {
        *self = Spin::default();
    }

    /// One frame's orientation in the camera's frame, at `t` ms: how the cube is held then
    pub fn update(&mut self, orientation: &Mat3, t: f64) -> Option<Mat3> {
        let seen = nearest_rotation(orientation);
        if seen.iter().any(|v| !v.is_finite()) {
            return self.held();
        }
        if self.camera.is_none() {
            self.learn(seen);
        }
        self.camera?;
        let believed = self.believe(seen, t);
        self.last = Some((t, believed));
        self.held()
    }

    /// The first frames' mean, once enough of them in a row agree
    fn learn(&mut self, seen: Mat3) {
        self.first.push(seen);
        let mean = mean_rotation(&self.first);
        if self.first.iter().any(|one| angle_between(one, &mean) > STILL) {
            self.first = vec![seen];
        } else if self.first.len() >= START {
            self.camera = Some(mean);
            self.first.clear();
        }
    }

    /// The orientation seen, or the symmetry of it that a hand could have reached: looking straight at a face, the reader
    /// takes the cube at times for one turned by 90° or 180° about it
    fn believe(&mut self, seen: Mat3, t: f64) -> Mat3 {
        let Some((before, last)) = self.last else { return seen };
        let free = HAND_SPEED * (t - before).max(0.0);
        if angle_between(&last, &seen) - free <= JUMP {
            self.slipping = None;
            return seen;
        }
        let since = *self.slipping.get_or_insert(t);
        let nearest = holds()
            .iter()
            .map(|hold| mul(&seen, &transpose(&hold.matrix)))
            .min_by(|a, b| angle_between(&last, a).total_cmp(&angle_between(&last, b)))
            .expect("24 holds");
        if t - since <= SLIP && angle_between(&last, &nearest) - free <= NEAR {
            return nearest;
        }
        self.slipping = None;
        seen
    }

    /// How the cube is held now, as its cuber sees it (x right, y up, z towards them); None until the camera's place is known
    pub fn held(&self) -> Option<Mat3> {
        let camera = self.camera?;
        Some(self.last.map_or(IDENTITY, |(_, last)| mul(&transpose(&camera), &last)))
    }

    /// The nearest straight hold is how the cube is held now: for a camera moved, or a first hold that was not straight
    pub fn straighten(&mut self) {
        if let (Some(held), Some((_, last))) = (self.held(), self.last) {
            self.camera = Some(mul(&last, &transpose(&holds()[snap(&held).0].matrix)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orientation::rotation_of;

    /// A turn of `degrees` about the vertical, as a y (clockwise from above)
    fn yaw(degrees: f64) -> Mat3 {
        let (s, c) = (-degrees.to_radians()).sin_cos();
        [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
    }

    /// A camera that stands somewhere, tilted
    fn camera() -> Mat3 {
        let (s, c) = 0.5f64.sin_cos();
        mul(&[1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c], &yaw(35.0))
    }

    /// A spin that has seen the cube held still from 0 ms, a frame every 33 ms, and the time of the next frame
    fn started() -> (Spin, f64) {
        let mut spin = Spin::default();
        for i in 0..START {
            let told = spin.update(&camera(), i as f64 * 33.0);
            assert_eq!(told.is_some(), i + 1 == START, "frame {i}");
        }
        (spin, START as f64 * 33.0)
    }

    fn near(a: &Mat3, b: &Mat3) -> bool {
        angle_between(a, b) < 0.5
    }

    /// Breaks if where the camera stands changes what is shown, or a whole turn of the cube is not followed.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_whole_turn_is_followed_wherever_the_camera_stands() {
        let (mut spin, mut t) = started();
        assert!(near(&spin.held().unwrap(), &IDENTITY));
        for degrees in (0..=360).step_by(6) {
            let held = spin.update(&mul(&camera(), &yaw(f64::from(degrees))), t).unwrap();
            assert!(near(&held, &yaw(f64::from(degrees))), "{degrees}°");
            t += 33.0;
        }
        assert!(near(&yaw(90.0), &rotation_of("y")), "the test's own turn is a y");
    }

    /// Breaks if a slip of the reader makes the cube on screen jump, or a turn made out of sight is never believed.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_slip_is_undone_and_a_turn_out_of_sight_is_believed_in_the_end() {
        let (mut spin, start) = started();
        let slipped = mul(&camera(), &rotation_of("z"));
        for i in 0..15 {
            let held = spin.update(&slipped, start + f64::from(i) * 33.0).unwrap();
            assert!(near(&held, &IDENTITY), "frame {i} jumped");
        }
        // Back as it was, then turned for good between two frames
        let t = start + 15.0 * 33.0;
        assert!(near(&spin.update(&camera(), t).unwrap(), &IDENTITY));
        let last = (1..40).map(|i| spin.update(&slipped, t + f64::from(i) * 33.0).unwrap()).last().unwrap();
        assert!(near(&last, &rotation_of("z")), "still not believed");
    }

    /// Breaks if a cube that moves while the camera's place is learnt gives a crooked start, if a value that is no number is
    /// taken, or if straightening does not go to the nearest hold. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_start_waits_for_a_still_cube_and_can_be_straightened() {
        let mut spin = Spin::default();
        for i in 0..30 {
            assert_eq!(spin.update(&mul(&camera(), &yaw(f64::from(i) * 15.0)), f64::from(i) * 33.0), None, "frame {i}");
        }
        let (mut spin, t) = started();
        assert!(near(&spin.update(&[f64::NAN; 9], t).unwrap(), &IDENTITY));
        // Held 20° askew
        spin.update(&mul(&camera(), &yaw(20.0)), t + 33.0);
        spin.straighten();
        assert!(near(&spin.held().unwrap(), &IDENTITY));
        spin.update(&mul(&camera(), &yaw(110.0)), t + 200.0);
        assert!(near(&spin.held().unwrap(), &yaw(90.0)), "from there on, turns count from the straightened hold");
        spin.reset();
        assert_eq!(spin.held(), None);
    }
}
