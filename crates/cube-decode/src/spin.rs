//! How the whole cube is held, frame after frame, while it is filmed: what the live mode needs to turn the cube on screen
//! as the one in the hands. Why apart from `orientation`: that one looks at a whole solve, back and forth, and can undo a
//! slip once it has seen what came after; here each frame is answered as it comes. Why as the camera sees it: the cube on
//! screen stands beside the camera's picture. It was shown as its cuber sees it before, learnt from a start with white on top
//! and green in front, and with any other start it showed other sides than the picture. [Claude Opus 5.6, 2026-12-24]

use crate::naming::names;
use crate::orientation::{Mat3, angle_between, holds, mul, nearest_rotation, transpose};

/// How fast a hand turns the whole cube, degrees per ms (as `orientation`'s)
const HAND_SPEED: f64 = 0.6;
/// A jump past what a hand does by this much is not believed at once, degrees
const JUMP: f64 = 45.0;
/// It is a slip of the reader when one of the cube's symmetries brings it back this near, degrees
const NEAR: f64 = 25.0;
/// A slip that lasts longer was a real turn nobody saw, ms
const SLIP: f64 = 700.0;

/// How long a layer may be on its way, ms: a slow quarter turn. [Claude Opus 5.6, 2026-12-26]
const LAYER: f64 = 500.0;

/// What: the cube's hold as the camera sees it, from the reader's orientations. [Claude Opus 5.6, 2026-12-24]
#[derive(Clone, Debug, Default)]
pub struct Spin {
    /// The last orientation believed, and when
    last: Option<(f64, Mat3)>,
    /// Since when the reader has been slipping
    slipping: Option<f64>,
    /// When sides of a known cube were read last, and how the reader took the cube to be held then (`naming::names`)
    read: Option<(f64, usize)>,
}

impl Spin {
    /// Another cube, or the same one after a while: what was seen before says nothing
    pub fn reset(&mut self) {
        *self = Spin::default();
    }

    /// One frame's orientation at `t` ms: how the cube is held then
    pub fn update(&mut self, orientation: &Mat3, t: f64) -> Option<Mat3> {
        let seen = nearest_rotation(orientation);
        if seen.iter().all(|v| v.is_finite()) {
            self.last = Some((t, self.believe(seen, t)));
        }
        self.held()
    }

    /// What: the hold of a cube that is known, `way` as its stickers have it (`Watch::way`), None where no side was read.
    /// Why: while a layer turns no side can be read, and the reader's hold slides along with the layer, so the cube on the screen
    /// turned over as a whole. It now stays as it is until sides are read again, or for `LAYER` at most: a cube turned too fast to
    /// be read must not stand still. [Claude Opus 5.6, 2026-12-26]
    pub fn follow(&mut self, told: &Mat3, way: Option<usize>, t: f64) -> Option<Mat3> {
        self.read = way.map(|way| (t, way)).or(self.read);
        let (at, way) = self.read.unwrap_or((f64::NEG_INFINITY, 0));
        if t - at > 0.0 && t - at <= LAYER {
            return self.held();
        }
        self.update(&mul(&nearest_rotation(told), &transpose(&names()[way].0)), t)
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

    /// How the cube is held now, as the camera sees it (x right, y up, z towards it); None until a cube was seen
    pub fn held(&self) -> Option<Mat3> {
        self.last.map(|(_, last)| last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orientation::rotation_of;

    /// A cube held somehow, tilted, then turned `degrees` about the camera's vertical
    fn held(degrees: f64) -> Mat3 {
        let (s, c) = 0.5f64.sin_cos();
        let (sy, cy) = (-(degrees + 35.0).to_radians()).sin_cos();
        mul(&[cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy], &[1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c])
    }

    fn near(a: &Mat3, b: &Mat3) -> bool {
        angle_between(a, b) < 0.5
    }

    /// Breaks if the cube on screen shows other sides than the camera's picture: from the first frame, however the cube is
    /// held, and through a whole turn of it. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_cube_is_held_as_the_camera_sees_it() {
        let mut spin = Spin::default();
        assert_eq!(spin.held(), None);
        for (frame, degrees) in (0..=360).step_by(6).enumerate() {
            let told = spin.update(&held(f64::from(degrees)), frame as f64 * 33.0).unwrap();
            assert!(near(&told, &held(f64::from(degrees))), "{degrees}°");
        }
        let before = spin.held();
        assert_eq!(spin.update(&[f64::NAN; 9], 9000.0), before, "no number is no hold");
        spin.reset();
        assert_eq!(spin.held(), None);
    }

    /// Breaks if a slip of the reader makes the cube on screen jump, or a turn made out of sight is never believed.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_slip_is_undone_and_a_turn_out_of_sight_is_believed_in_the_end() {
        let (straight, slipped) = (held(0.0), mul(&held(0.0), &rotation_of("z")));
        let mut spin = Spin::default();
        spin.update(&straight, 0.0);
        for i in 1..16 {
            assert!(near(&spin.update(&slipped, f64::from(i) * 33.0).unwrap(), &straight), "frame {i} jumped");
        }
        // Back as it was, then turned for good between two frames
        assert!(near(&spin.update(&straight, 16.0 * 33.0).unwrap(), &straight));
        let last = (17..56).map(|i| spin.update(&slipped, f64::from(i) * 33.0).unwrap()).last().unwrap();
        assert!(near(&last, &slipped), "still not believed");
    }

    /// Breaks if the cube on the screen turns over while a layer is turned: "it thinks i just flipped the cube".
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_layer_on_its_way_does_not_turn_the_cube_over() {
        let mut spin = Spin::default();
        let straight = held(0.0);
        spin.follow(&straight, Some(0), 0.0);
        // The reader's hold slides along with the layer
        for i in 1..=9 {
            let (s, c) = (f64::from(i) * 10.0).to_radians().sin_cos();
            let slid = mul(&straight, &[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]);
            assert!(near(&spin.follow(&slid, None, f64::from(i) * 33.0).unwrap(), &straight), "frame {i}");
        }
        // Read again, and taken for held another way: the stickers put it right
        for way in 0..24 {
            let told = mul(&straight, &names()[way].0);
            assert!(near(&spin.follow(&told, Some(way), 330.0 + way as f64 * 33.0).unwrap(), &straight), "way {way}");
        }
        // Not read for long: the cube is on the move, and is shown so
        let away = held(80.0);
        assert!(near(&spin.follow(&mul(&away, &names()[23].0), None, 2000.0).unwrap(), &away));
    }
}
