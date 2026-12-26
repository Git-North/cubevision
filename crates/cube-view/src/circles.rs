//! The cube as nine circles that cross in 54 points: a circle for each layer, a point for each sticker. A sticker lies in
//! two layers, so it is where their two circles cross, and a turn slides the points along the circles. Why worked out from
//! the stickers' places in space and not from a table of points: the picture then turns with the same numbers as the cube
//! beside it. [Claude Opus 5.6, 2026-12-23]

use std::f32::consts::{FRAC_PI_2, TAU};

use crate::geometry::{FACE_NORMALS, Turning, apply, sticker, turn};

/// Where the circles of the layers across each axis have their centre (y down, as on the screen): right and left, top and
/// bottom, front and back. One apart from each other, so that each circle crosses the six of the other two axes
const CENTRES: [[f32; 2]; 3] = [[0.5, 0.288_675], [0.0, -0.577_35], [-0.5, 0.288_675]];
/// How much larger the circle of the next layer is, the middle one being 1. This keeps the points furthest apart
const STEP: f32 = 0.25;
/// What brings the whole picture into a square from -1 to 1, and up into its middle
const SCALE: f32 = 1.0 / 1.78;
const RAISED: f32 = 0.145;

/// A circle on the square from -1 to 1
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub centre: [f32; 2],
    pub radius: f32,
}

/// The circle of the layer `along` this axis: 1 for the right, the top and the front, 0 for the middle, -1 for the others
pub fn circle(axis: usize, along: f32) -> Circle {
    let [x, y] = CENTRES[axis];
    Circle { centre: [x * SCALE, (y + RAISED) * SCALE], radius: (1.0 + STEP * along) * SCALE }
}

/// The axis a face lies across
fn across(face: usize) -> usize {
    FACE_NORMALS[face].iter().position(|part| *part != 0.0).unwrap_or(0)
}

/// The two circles a sticker lies on, as axis and layer
pub fn circles_of(index: usize) -> [(usize, f32); 2] {
    let axis = across(index / 9);
    let at = sticker(index).centre;
    [(axis + 1) % 3, (axis + 2) % 3].map(|other| (other, at[other]))
}

/// Where a place of the cube's surface is on the picture: where the circles of its two layers cross, at the crossing nearer the
/// middle of the picture for the top, the right and the front, and at the other one for the faces opposite
fn place(face: usize, at: &[f32; 3]) -> [f32; 2] {
    let axis = across(face);
    let (one, other) = ((axis + 1) % 3, (axis + 2) % 3);
    let (one, other) = (circle(one, at[one]), circle(other, at[other]));
    let away = [other.centre[0] - one.centre[0], other.centre[1] - one.centre[1]];
    let far = away[0].hypot(away[1]);
    let along = (far * far + one.radius * one.radius - other.radius * other.radius) / (2.0 * far);
    let aside = (one.radius * one.radius - along * along).max(0.0).sqrt();
    let unit = [away[0] / far, away[1] / far];
    // To the side of the third centre, which is the middle's
    let third = circle(axis, 0.0).centre;
    let towards = (third[0] - one.centre[0]) * -unit[1] + (third[1] - one.centre[1]) * unit[0];
    let side = if (towards > 0.0) == (face < 3) { aside } else { -aside };
    [one.centre[0] + unit[0] * along - unit[1] * side, one.centre[1] + unit[1] * along + unit[0] * side]
}

/// The circles of the layers on their way, as axis and layer. [Claude Opus 5.6, 2026-12-23]
pub fn turning_circles(turning: &Turning) -> impl Iterator<Item = (usize, f32)> {
    let (axis, side) = (across(turning.face), if turning.face < 3 { 1.0 } else { -1.0 });
    let layers = turning.layers;
    (0..3).filter(move |&layer| layers[layer]).map(move |layer| (axis, side * (1.0 - layer as f32)))
}

/// What: where the 54 stickers are on the square from -1 to 1, with layers on their way or none. Those on a face that turns go
/// round its middle; those round it slide along their circle, from one quarter turn to the next. [Claude Opus 5.6, 2026-12-23]
pub fn places(turning: Option<Turning>) -> [[f32; 2]; 54] {
    std::array::from_fn(|index| {
        let (face, at) = (index / 9, sticker(index).centre);
        let Some(Turning { face: turned, angle, .. }) = turning.filter(|turning| turning.carries(&at)) else { return place(face, &at) };
        if across(face) == across(turned) {
            return place(face, &apply(&turn(turned, angle), &at));
        }
        let quarters = (angle.abs() / FRAC_PI_2 + 1e-4).floor();
        let stop = |quarters: f32| {
            let by = turn(turned, quarters * FRAC_PI_2 * angle.signum());
            let normal = apply(&by, &FACE_NORMALS[face]);
            let onto = (0..6).max_by(|&a, &b| facing(a, &normal).total_cmp(&facing(b, &normal))).unwrap_or(face);
            place(onto, &apply(&by, &at))
        };
        let axis = across(turned);
        let round = circle(axis, at[axis]);
        let angle_of = |p: [f32; 2]| (p[1] - round.centre[1]).atan2(p[0] - round.centre[0]);
        let from = angle_of(stop(quarters));
        // Clockwise on the picture for a clockwise turn of the top, the right and the front; the others are seen from behind
        let way = if turned < 3 { angle.signum() } else { -angle.signum() };
        let far = ((angle_of(stop(quarters + 1.0)) - from) * way).rem_euclid(TAU);
        let (sin, cos) = (from + way * far * (angle.abs() / FRAC_PI_2 - quarters).max(0.0)).sin_cos();
        [round.centre[0] + round.radius * cos, round.centre[1] + round.radius * sin]
    })
}

fn facing(face: usize, way: &[f32; 3]) -> f32 {
    (0..3).map(|i| FACE_NORMALS[face][i] * way[i]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widget::sliding;
    use cube_core::Cube;

    fn apart(a: [f32; 2], b: [f32; 2]) -> f32 {
        (a[0] - b[0]).hypot(a[1] - b[1])
    }

    /// Breaks if a sticker is off one of its two circles, two stickers lie on each other or the picture leaves its square.
    #[test]
    fn every_sticker_is_where_two_circles_cross() {
        let at = places(None);
        for (index, place) in at.iter().enumerate() {
            for (axis, along) in circles_of(index) {
                let round = circle(axis, along);
                assert!((apart(*place, round.centre) - round.radius).abs() < 1e-4, "sticker {index}");
            }
            assert!((0..index).all(|other| apart(*place, at[other]) > 0.12), "sticker {index} is on another");
        }
        for axis in 0..3 {
            for along in [-1.0, 0.0, 1.0] {
                let on = (0..54).filter(|&index| circles_of(index).contains(&(axis, along))).count();
                let Circle { centre, radius } = circle(axis, along);
                assert_eq!(on, 12);
                assert!(centre.iter().all(|c| c.abs() + radius <= 1.0), "{axis} {along}");
            }
        }
    }

    /// Every turn that slides, as written: faces, slices and wide moves, each a quarter, a half and back
    fn turns() -> impl Iterator<Item = String> {
        let names = ["U", "R", "F", "D", "L", "B", "M", "E", "S", "u", "Rw", "f", "Dw", "l", "b", "2R", "2-3U", "3Fw"];
        names.into_iter().flat_map(|name| ["", "2", "'"].map(|more| format!("{name}{more}")))
    }

    /// Breaks if a turn on the picture is another one than on the cube: each sticker has to end where the cube has its colour
    /// then, for every face, slice and wide move, and a quarter, a half and a turn back. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_turn_ends_where_the_cube_does() {
        let rest = places(None);
        let numbered = Cube::from_stickers(std::array::from_fn(|i| i as u8));
        for turn in turns() {
            let (face, layers, quarters) = sliding(&turn).unwrap();
            let turned = numbered.apply(&turn);
            let moved = places(Some(Turning { face, layers, angle: quarters * FRAC_PI_2 }));
            for (to, &from) in turned.stickers().iter().enumerate() {
                let off = apart(moved[from as usize], rest[to]);
                assert!(off < 1e-2, "{turn}: sticker {from} is {off} from place {to}");
            }
        }
    }

    /// Breaks if a point jumps while its layer turns, leaves its circle, goes the long way round, or moves with a layer at rest,
    /// or if other circles are lit up than those turning. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_points_slide_along_their_circle() {
        for turn in turns() {
            let (face, layers, quarters) = sliding(&turn).unwrap();
            let mut last = places(None);
            for step in 1..=200 {
                let turning = Turning { face, layers, angle: quarters * step as f32 / 200.0 * FRAC_PI_2 };
                let (now, lit) = (places(Some(turning)), turning_circles(&turning).collect::<Vec<_>>());
                assert_eq!(lit.len(), layers.iter().filter(|layer| **layer).count());
                for index in 0..54 {
                    assert!(apart(last[index], now[index]) < 0.03, "{turn}, step {step}: sticker {index} jumps");
                    match circles_of(index).into_iter().find(|on| lit.contains(on)) {
                        Some((axis, along)) => {
                            let round = circle(axis, along);
                            assert!((apart(now[index], round.centre) - round.radius).abs() < 1e-3, "{turn}: {index} leaves its circle");
                        }
                        // On no circle that turns: at rest, or on the face of a layer that does
                        None => assert!(turning.carries(&sticker(index).centre) || now[index] == last[index], "{turn}: {index} moves"),
                    }
                }
                last = now;
            }
        }
    }
}
