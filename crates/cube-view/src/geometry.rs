//! The cube's stickers in space, a layer mid-turn, the whole seen from a side and flattened for the screen.
//!
//! The cube is 3 wide, centred on the origin: x to the right (R), y up (U), z towards the viewer (F). Stickers
//! are numbered as cube-core does: faces U R F D L B, nine each, row by row.

pub type Mat3 = [[f32; 3]; 3];

/// Outward direction of the faces U R F D L B
pub const FACE_NORMALS: [[f32; 3]; 6] =
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];

/// The colours of the faces U R F D L B, the WCA's: white, red, green, yellow, orange, blue
pub const COLOURS: [[u8; 3]; 6] = [[245, 245, 245], [200, 36, 44], [0, 158, 84], [255, 214, 0], [255, 122, 0], [0, 84, 190]];

/// The colour number of a sticker that does not matter, and how it is drawn. [Claude Opus 5.6, 2026-12-23]
pub const ANY: u8 = 6;
const GREY: [u8; 3] = [74, 77, 84];

/// How a sticker's colour number is drawn
pub fn colour(number: u8) -> [u8; 3] {
    COLOURS.get(number as usize).copied().unwrap_or(GREY)
}

/// A sticker's place: its centre and the way it faces
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sticker {
    pub centre: [f32; 3],
    pub normal: [f32; 3],
}

/// Where sticker `index` (0..54) sits on a cube at rest
pub fn sticker(index: usize) -> Sticker {
    let (face, row, col) = (index / 9, (index % 9 / 3) as f32, (index % 3) as f32);
    let centre = match face {
        0 => [col - 1.0, 1.5, row - 1.0],  // seen from above, the front at the bottom
        1 => [1.5, 1.0 - row, 1.0 - col],  // seen from the right, the front on the left
        2 => [col - 1.0, 1.0 - row, 1.5],  // seen from the front
        3 => [col - 1.0, -1.5, 1.0 - row], // seen from below, the front at the top
        4 => [-1.5, 1.0 - row, col - 1.0], // seen from the left, the front on the right
        _ => [1.0 - col, 1.0 - row, -1.5], // seen from behind
    };
    Sticker { centre, normal: FACE_NORMALS[face] }
}

pub(crate) fn dot(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The direction at right angles to two, by the right hand. [Claude Opus 5.6, 2026-12-24]
pub(crate) fn cross(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn apply(m: &Mat3, v: &[f32; 3]) -> [f32; 3] {
    [dot(&m[0], v), dot(&m[1], v), dot(&m[2], v)]
}

pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A rotation about a unit axis, counter-clockwise seen from its tip
pub fn rotation(axis: &[f32; 3], angle: f32) -> Mat3 {
    let (s, c) = angle.sin_cos();
    let [x, y, z] = *axis;
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// Layers of the cube on their way round, all by the same angle. [Claude Opus 5.6, 2026-12-23]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turning {
    /// The face the layers are counted from, and clockwise is seen from
    pub face: usize,
    /// Which layers turn: the face's own, the middle one, the one opposite
    pub layers: [bool; 3],
    /// How far, clockwise, in radians
    pub angle: f32,
}

impl Turning {
    /// The turn of a face alone
    pub fn of_face(face: usize, angle: f32) -> Self {
        Turning { face, layers: [true, false, false], angle }
    }

    /// The layer a point of the cube's surface lies in, counted from the face
    fn layer(&self, point: &[f32; 3]) -> usize {
        match dot(&FACE_NORMALS[self.face], point) {
            out if out > 0.5 => 0,
            out if out < -0.5 => 2,
            _ => 1,
        }
    }

    /// Whether a point of the cube's surface is carried along
    pub fn carries(&self, point: &[f32; 3]) -> bool {
        self.layers[self.layer(point)]
    }

    /// The turn as a rotation
    pub fn rotation(&self) -> Mat3 {
        turn(self.face, self.angle)
    }
}

/// A face's layer turned clockwise (seen from outside) by `angle` radians
pub fn turn(face: usize, angle: f32) -> Mat3 {
    rotation(&FACE_NORMALS[face], -angle)
}

/// The cube seen from the front, a little from above and from the right: white on top, green in front, red on the right
pub fn default_view() -> Mat3 {
    view(-30.0, 25.0)
}

/// The cube turned `yaw` degrees about the vertical, then tilted `pitch` degrees towards the viewer
pub fn view(yaw: f32, pitch: f32) -> Mat3 {
    mul(&rotation(&[1.0, 0.0, 0.0], pitch.to_radians()), &rotation(&[0.0, 1.0, 0.0], yaw.to_radians()))
}

/// A flat piece to draw: its corners on a square screen (-1..1, y down), its colour, how near it is
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    pub points: [[f32; 2]; 4],
    pub colour: [u8; 3],
    pub depth: f32,
}

/// How far the eye is from the cube's centre, and the share of the screen's half-side a unit takes
pub(crate) const EYE: f32 = 11.0;
pub(crate) const UNIT: f32 = 1.0 / 3.7;
/// Half-side of a sticker, in cubies: the rest of its cell is the black plastic
const STICKER: f32 = 0.44;

/// Two directions along a face, at right angles
fn along(normal: &[f32; 3]) -> ([f32; 3], [f32; 3]) {
    if normal[0] != 0.0 {
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    } else if normal[1] != 0.0 {
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    } else {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    }
}

/// A square in space, seen: None when it faces away
fn seen(centre: &[f32; 3], normal: &[f32; 3], half: f32, colour: [u8; 3], placed: &Mat3) -> Option<Quad> {
    let (a, b) = along(normal);
    let (c, n) = (apply(placed, centre), apply(placed, normal));
    if dot(&n, &[-c[0], -c[1], EYE - c[2]]) <= 0.0 {
        return None;
    }
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(u, v): (f32, f32)| {
        let p = apply(placed, &std::array::from_fn(|k| centre[k] + half * (u * a[k] + v * b[k])));
        let scale = EYE / (EYE - p[2]) * UNIT;
        [p[0] * scale, -p[1] * scale]
    });
    Some(Quad { points: corners, colour, depth: c[2] })
}

/// What: in what order the three layers are drawn when some turn, the farthest from the eye first: a rank for each layer. Why
/// not only by how near the middle of each piece is, as before: from some sides that drew a corner of a hidden piece over
/// another. Between two layers lies a flat cut, and nothing on the eye's side of it is hidden by what is beyond. [Claude Opus 5.6, 2026-12-23]
fn ranks(turning: &Turning, view: &Mat3) -> [usize; 3] {
    let out = apply(view, &FACE_NORMALS[turning.face]);
    match out[2] * EYE {
        eye if eye > 0.5 => [2, 1, 0],
        eye if eye < -0.5 => [0, 1, 2],
        // Level with the middle layer, which then hides a little of both others
        _ => [0, 2, 1],
    }
}

/// What: the cube as flat pieces, the farthest first: each sticker on its black cell, and the black cuts beside the layers
/// mid-turn. `colours`: the 54 stickers' colours (0..6); `turning`: the layers on their way; `view`: how the whole cube is
/// turned. [Claude Opus 5.6, 2026-12-23]
pub fn quads(colours: &[u8; 54], turning: Option<Turning>, view: &Mat3) -> Vec<Quad> {
    let turned = turning.map(|turning| (turning, mul(view, &turning.rotation()), ranks(&turning, view)));
    let mut out: Vec<(usize, Quad)> = Vec::with_capacity(120);
    for (i, &colour) in colours.iter().enumerate() {
        let s = sticker(i);
        let (placed, rank) = match &turned {
            Some((turning, placed, ranks)) => (if turning.carries(&s.centre) { placed } else { view }, ranks[turning.layer(&s.centre)]),
            None => (view, 0),
        };
        if let Some(cell) = seen(&s.centre, &s.normal, 0.5, [0, 0, 0], placed) {
            out.push((rank, cell));
            out.extend(seen(&s.centre, &s.normal, STICKER, self::colour(colour), placed).map(|quad| (rank, quad)));
        }
    }
    if let Some((turning, placed, ranks)) = &turned {
        let normal = FACE_NORMALS[turning.face];
        for upper in 0..2 {
            if turning.layers[upper] == turning.layers[upper + 1] {
                continue;
            }
            // The cut between a layer that turns and one that does not: black on both sides
            let centre = normal.map(|v| v * (0.5 - upper as f32));
            for (layer, faces) in [(upper, normal.map(|v| -v)), (upper + 1, normal)] {
                let placed = if turning.layers[layer] { placed } else { view };
                out.extend(seen(&centre, &faces, 1.5, [0, 0, 0], placed).map(|quad| (ranks[layer], quad)));
            }
        }
    }
    // Stable: a sticker stays after its cell
    out.sort_by(|(a, one), (b, other)| a.cmp(b).then(one.depth.total_cmp(&other.depth)));
    out.into_iter().map(|(_, quad)| quad).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The colour a straight line from the eye meets first, worked out in space and not from the pieces' order: None beside
    /// the cube or too near an edge to tell
    fn met(at: [f32; 2], colours: &[u8; 54], turning: &Turning, view: &Mat3) -> Option<[u8; 3]> {
        let way = [at[0] / UNIT, -at[1] / UNIT, -EYE];
        let turned = mul(view, &turning.rotation());
        // Each square, its half side, its layer, and its colour if it is a sticker's
        let mut squares: Vec<(Sticker, f32, usize, Option<u8>)> =
            (0..54).map(|i| (sticker(i), 0.5, turning.layer(&sticker(i).centre), Some(colours[i]))).collect();
        for layer in 0..3 {
            let normal = FACE_NORMALS[turning.face];
            for out in [1.5, 0.5] {
                squares.push((Sticker { centre: normal.map(|v| v * (out - layer as f32)), normal }, 1.5, layer, None));
            }
        }
        let mut near: Option<(f32, Option<[u8; 3]>)> = None;
        for (Sticker { centre, normal }, half, layer, colour) in squares {
            let placed = if turning.layers[layer] { &turned } else { view };
            let (c, n) = (apply(placed, &centre), apply(placed, &normal));
            let slope = dot(&n, &way);
            if slope.abs() < 1e-4 {
                continue;
            }
            let far = dot(&n, &[c[0], c[1], c[2] - EYE]) / slope;
            let hit: [f32; 3] = std::array::from_fn(|k| [0.0, 0.0, EYE][k] + far * way[k] - c[k]);
            let (a, b) = along(&normal);
            let off = dot(&hit, &apply(placed, &a)).abs().max(dot(&hit, &apply(placed, &b)).abs());
            if off > half + 0.02 {
                continue;
            }
            // Two squares lie on the outside of an end layer: its stickers count, not the plate they are on
            let found = match colour {
                Some(_) if (off - STICKER).abs() < 0.02 || off > half - 0.02 => None,
                Some(colour) if off < STICKER => Some(self::colour(colour)),
                _ if off > half - 0.02 => None,
                _ => Some([0, 0, 0]),
            };
            if near.is_none_or(|(before, _)| far < before - 1e-3 || (far < before + 1e-3 && colour.is_some())) {
                near = Some((far, found));
            }
        }
        near.and_then(|(_, colour)| colour)
    }

    fn inside(quad: &Quad, at: [f32; 2]) -> bool {
        let side = |i: usize| {
            let (a, b) = (quad.points[i], quad.points[(i + 1) % 4]);
            (b[0] - a[0]) * (at[1] - a[1]) - (b[1] - a[1]) * (at[0] - a[0])
        };
        (0..4).all(|i| side(i) > 0.0) || (0..4).all(|i| side(i) < 0.0)
    }

    /// Breaks if a piece is drawn over one that hides it, for any layer or two turning, from any side: what is drawn last at a
    /// place has to be what a line from the eye meets first. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn what_is_in_front_is_drawn_in_front() {
        let colours: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
        let mut compared = 0;
        for face in 0..6 {
            for layers in [[true, false, false], [false, true, false], [true, true, false], [true, false, true]] {
                for (yaw, pitch, angle) in [
                    (-30.0, 25.0, 0.6),
                    (150.0, -25.0, 0.9),
                    (2.0, 1.0, 0.4),
                    (75.0, 60.0, -1.2),
                    (34.0, 26.0, 0.95), // where the order by nearness alone went wrong
                    (-100.0, -3.0, 2.5),
                ] {
                    let (turning, view) = (Turning { face, layers, angle }, view(yaw, pitch));
                    let pieces = quads(&colours, Some(turning), &view);
                    for i in 0..60 * 60 {
                        let at = [(i % 60) as f32 / 30.0 - 0.973, (i / 60) as f32 / 30.0 - 0.971];
                        let drawn = pieces.iter().rev().find(|quad| inside(quad, at));
                        if let (Some(want), Some(quad)) = (met(at, &colours, &turning, &view), drawn) {
                            assert_eq!(quad.colour, want, "face {face}, {layers:?}, seen from {yaw} {pitch}, turned {angle}, at {at:?}");
                            compared += 1;
                        }
                    }
                }
            }
        }
        assert!(compared > 80_000, "only {compared} places compared");
    }
}
