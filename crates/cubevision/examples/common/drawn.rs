//! A cube drawn as a camera might see it, for the examples that try the models without one. [Claude Opus 5.6, 2026-12-26]

use cube_view::geometry::{Turning, quads};

pub const SIDE: usize = 480;

/// Numbers that look random and are the same for a seed
pub fn dice(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// The cube on a grey ground, noise on it, a layer on its way if one turns. `light`: how much of red, green and blue each side
/// gives back
pub fn picture(colours: &[u8; 54], turning: Option<Turning>, placed: &[[f32; 3]; 3], light: &[[f32; 3]; 6], seed: &mut u64) -> Vec<u8> {
    let mut out: Vec<u8> = (0..SIDE * SIDE).flat_map(|i| [90 + (i / SIDE / 12) as u8, 85, 80, 255]).collect();
    let shades: Vec<[u8; 3]> = quads(colours, turning, placed).iter().map(|quad| quad.colour).collect();
    for (quad, shade) in quads(colours, turning, placed).iter().zip(shades) {
        let points = quad.points.map(|[x, y]| [(x * 0.62 + 1.0) * SIDE as f32 / 2.0, (y * 0.62 + 1.0) * SIDE as f32 / 2.0]);
        // Which way the piece looks tells its side's light: the longer edge's slope is enough to tell three sides apart
        let edge = [points[1][0] - points[0][0], points[1][1] - points[0][1]];
        let other = [points[3][0] - points[0][0], points[3][1] - points[0][1]];
        let lit = &light[((edge[0].abs() * 7.0 + other[1].abs() * 3.0) as usize / 60) % 6];
        let (low, high) = points
            .iter()
            .fold(([f32::MAX; 2], [0f32; 2]), |(l, h), p| ([l[0].min(p[0]), l[1].min(p[1])], [h[0].max(p[0]), h[1].max(p[1])]));
        for y in low[1].max(0.0) as usize..=(high[1] as usize).min(SIDE - 1) {
            for x in low[0].max(0.0) as usize..=(high[0] as usize).min(SIDE - 1) {
                let side = |k: usize| {
                    let (a, b) = (points[k], points[(k + 1) % 4]);
                    (b[0] - a[0]) * (y as f32 - a[1]) - (b[1] - a[1]) * (x as f32 - a[0])
                };
                let sides = [side(0), side(1), side(2), side(3)];
                if sides.iter().all(|s| *s >= 0.0) || sides.iter().all(|s| *s <= 0.0) {
                    let shade: [f32; 3] = std::array::from_fn(|c| f32::from(shade[c]) * lit[c]);
                    (0..3).for_each(|c| out[(y * SIDE + x) * 4 + c] = shade[c].min(255.0) as u8);
                }
            }
        }
    }
    for (i, v) in out.iter_mut().enumerate().filter(|(i, _)| i % 4 != 3) {
        let _ = i;
        *v = (f64::from(*v) + (dice(seed) - 0.5) * 24.0).clamp(0.0, 255.0) as u8;
    }
    out
}
