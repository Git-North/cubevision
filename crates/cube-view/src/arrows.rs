//! Arrows on the cube that show a turn to be made: round the face that turns where it is in sight, and along the layer on the
//! sides that are. Why both: a turn of the bottom or the back shows on the sides only. [Claude Opus 5.6, 2026-12-24]

use crate::geometry::{EYE, FACE_NORMALS, Mat3, UNIT, apply, cross, dot};

/// A turn to show: the face its layers are counted from, which of the three turn, and its quarter turns, clockwise seen from
/// that face (`widget::sliding` gives them for a move as written)
pub type Hint = (usize, [bool; 3], f32);

/// A line on the square screen (-1..1, y down) with its head at the end
#[derive(Clone, Debug, PartialEq)]
pub struct Arrow {
    pub points: Vec<[f32; 2]>,
    /// The three corners of its head
    pub head: [[f32; 2]; 3],
    /// Of a half turn: where that is written
    pub twice: Option<[f32; 2]>,
}

/// How far an arrow stands off the stickers, so that it is never level with them
const OFF: f32 = 0.02;
/// Half the length of an arrow along a layer, the radius of one round a face, and the share of the circle that one goes
const HALF: f32 = 1.05;
const ROUND: f32 = 0.95;
const PART: f32 = 0.72;
/// Half the width of a head, and its length
const HEAD: f32 = 0.26;

/// A point of space on the screen. [Claude Opus 5.6, 2026-12-24]
fn screen(point: &[f32; 3], placed: &Mat3) -> [f32; 2] {
    let p = apply(placed, point);
    let scale = EYE / (EYE - p[2]) * UNIT;
    [p[0] * scale, -p[1] * scale]
}

/// How far a face at this place, looking this way, is turned to the eye: 1 straight at it, under 0 away from it.
/// [Claude Opus 5.6, 2026-12-24]
fn towards_eye(centre: &[f32; 3], normal: &[f32; 3], placed: &Mat3) -> f32 {
    let (c, n) = (apply(placed, centre), apply(placed, normal));
    let to_eye = [-c[0], -c[1], EYE - c[2]];
    dot(&n, &to_eye) / dot(&to_eye, &to_eye).sqrt()
}

/// `a` and `b` in some amounts added to `from`. [Claude Opus 5.6, 2026-12-24]
fn at(from: &[f32; 3], a: &[f32; 3], x: f32, b: &[f32; 3], y: f32) -> [f32; 3] {
    std::array::from_fn(|k| from[k] + a[k] * x + b[k] * y)
}

/// An arrow through points of space, all on a flat face with this normal. [Claude Opus 5.6, 2026-12-24]
fn arrow(line: &[[f32; 3]], normal: &[f32; 3], placed: &Mat3) -> Arrow {
    let (end, before) = (line[line.len() - 1], line[line.len() - 2]);
    let along: [f32; 3] = std::array::from_fn(|k| end[k] - before[k]);
    let along = along.map(|v| v / dot(&along, &along).sqrt());
    let side = cross(normal, &along);
    let tip = at(&end, &along, HEAD * 1.3, &side, 0.0);
    let head = [tip, at(&end, &along, 0.0, &side, HEAD), at(&end, &along, 0.0, &side, -HEAD)];
    Arrow { points: line.iter().map(|p| screen(p, placed)).collect(), head: head.map(|p| screen(&p, placed)), twice: None }
}

/// What: the arrows of a turn on a cube held so. A half turn has the place of a 2 on one of them; two heads on an arrow were
/// taken for one. [Claude Opus 5.6, 2026-12-24]
pub fn arrows((face, layers, quarters): Hint, placed: &Mat3) -> Vec<Arrow> {
    let normal = FACE_NORMALS[face];
    let clockwise = if quarters < 0.0 { -1.0 } else { 1.0 };
    let twice = quarters.abs() > 1.5;
    let mut out = Vec::new();
    let mut add = |line: &dyn Fn(f32) -> [f32; 3], normal: &[f32; 3], steps: usize, two: &[f32; 3]| {
        let points: Vec<[f32; 3]> = (0..=steps).map(|i| line(i as f32 / steps as f32)).collect();
        out.push(Arrow { twice: twice.then(|| screen(two, placed)), ..arrow(&points, normal, placed) });
    };
    let centre = normal.map(|v| v * (1.5 + OFF));
    let in_sight = towards_eye(&centre, &normal, placed);
    if layers[0] && in_sight > 0.25 {
        // Round the face: from the side nearest to the eye's left, which leaves the gap at the back
        let one = FACE_NORMALS[(face + 1) % 3];
        let two = cross(&normal, &one).map(|v| -v * clockwise);
        let start = std::f32::consts::TAU * 0.125;
        let round = |far: f32| {
            let (s, c) = (start + far * PART * std::f32::consts::TAU).sin_cos();
            at(&centre, &one, ROUND * c, &two, ROUND * s)
        };
        add(&round, &normal, 28, &centre);
        if !layers[1] {
            return out;
        }
    }
    for (layer, _) in layers.iter().enumerate().filter(|(_, turns)| **turns) {
        for side in FACE_NORMALS.iter().filter(|side| dot(side, &normal) == 0.0) {
            let middle = at(&normal.map(|v| v * (1.0 - layer as f32)), side, 1.5 + OFF, side, 0.0);
            if towards_eye(&middle, side, placed) < 0.2 {
                continue;
            }
            // Clockwise seen from the face, this side goes this way
            let way = cross(&normal, side).map(|v| -v * clockwise);
            add(&|far| at(&middle, &way, (far * 2.0 - 1.0) * HALF, side, 0.0), side, 1, &middle);
        }
    }
    // Only the longest one on the screen says it: on a side seen edge-on it hid the arrow
    let long = |arrow: &Arrow| arrow.points.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f32>();
    let longest = out.iter().map(long).fold(0.0, f32::max);
    let mut told = false;
    for arrow in &mut out {
        arrow.twice = arrow.twice.filter(|_| !told && long(arrow) >= longest);
        told |= arrow.twice.is_some();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Turning, default_view, sticker, view};
    use crate::widget::sliding;

    /// Breaks if an arrow points against the turn it stands for: the end of each must be where the layer, a little on its way,
    /// carries its start's neighbourhood. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn arrows_point_the_way_the_layer_goes() {
        for placed in [default_view(), view(140.0, -30.0), view(60.0, 10.0)] {
            for turn in ["U", "U'", "R", "R'", "F", "F'", "D", "D'", "L", "L'", "B", "B'", "M", "E'", "S", "r", "u'"] {
                let hint = sliding(turn).unwrap();
                let shown = arrows(hint, &placed);
                assert!(!shown.is_empty(), "{turn} shows nothing");
                let turning = Turning { face: hint.0, layers: hint.1, angle: hint.2 * 0.05 };
                for arrow in &shown {
                    // The sticker in sight nearest to the middle of the arrow's last piece moves the way the piece points
                    let [a, b] = [arrow.points[arrow.points.len() - 2], arrow.points[arrow.points.len() - 1]];
                    let middle = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                    let near = (0..54)
                        .map(|i| (i, sticker(i)))
                        // Not the middle of the face that turns: it stays where it is
                        .filter(|(i, s)| turning.carries(&s.centre) && (i % 9 != 4 || i / 9 % 3 != hint.0 % 3))
                        .filter(|(_, s)| towards_eye(&s.centre, &s.normal, &placed) > 0.0)
                        .min_by(|(_, one), (_, other)| {
                            let far = |centre| {
                                let [x, y] = screen(centre, &placed);
                                (x - middle[0]).hypot(y - middle[1])
                            };
                            far(&one.centre).total_cmp(&far(&other.centre))
                        })
                        .unwrap()
                        .1;
                    let (from, to) = (screen(&near.centre, &placed), screen(&apply(&turning.rotation(), &near.centre), &placed));
                    let along = (to[0] - from[0]) * (b[0] - a[0]) + (to[1] - from[1]) * (b[1] - a[1]);
                    assert!(along > 0.0, "{turn}: the arrow goes against the layer");
                }
            }
        }
    }

    /// Breaks if a half turn cannot be told from a quarter turn, or says so twice. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_half_turn_says_so_once() {
        let count = |turn: &str| {
            let shown = arrows(sliding(turn).unwrap(), &default_view());
            (shown.len(), shown.iter().filter(|arrow| arrow.twice.is_some()).count())
        };
        assert_eq!((count("U"), count("U2"), count("D"), count("D2")), ((1, 0), (1, 1), (2, 0), (2, 1)));
    }
}
