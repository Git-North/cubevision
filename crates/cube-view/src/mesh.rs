//! The cube's flat pieces as triangles for the GPU: each piece is opaque inside its outline moved half a pixel in,
//! and fades to nothing at its outline moved half a pixel out, so its edges are smooth without multisampling and
//! look as egui's own painter draws them (an edge pixel half covered is half opaque).
//!
//! Why this file has no wgpu: the buffers' contents are made and tested on any machine; `gpu.rs` only uploads
//! them. [Claude Sonnet 5.5, 2026-12-18]

use crate::geometry::Quad;

/// Pieces one cube can need: 54 stickers on their cells, and the two faces of a layer's cut; rounded up
pub const MAX_QUADS: usize = 128;
pub const VERTICES_PER_QUAD: usize = 8;
pub const INDICES_PER_QUAD: usize = 30;

/// A corner: its place on the widget's square (-1..1, y down) and its colour (alpha 255 inside, 0 on the fringe)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 2],
    pub colour: [u8; 4],
}

/// A piece's 8 corners: its outline moved half a pixel in (opaque), then half a pixel out (clear). `side` is the
/// widget's side in pixels, so that the fringe is a pixel wide and not a widget's width. A piece thinner than a pixel, seen
/// from its edge, is only as strong as it is thick: its outline moved in crossed itself, and drew a dashed line. [Claude Opus 5.6, 2026-12-23]
pub fn corners(quad: &Quad, side: f32) -> [Vertex; VERTICES_PER_QUAD] {
    let to_pixels = |p: &[f32; 2]| [(p[0] + 1.0) * 0.5 * side, (p[1] + 1.0) * 0.5 * side];
    let points = quad.points.map(|p| to_pixels(&p));
    // Which way is out depends on how the corners wind on screen
    let area: f32 = (0..4).map(|i| points[i][0] * points[(i + 1) % 4][1] - points[(i + 1) % 4][0] * points[i][1]).sum();
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let edge_normal = |i: usize| {
        let (a, b) = (points[i], points[(i + 1) % 4]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy).max(1e-6);
        [sign * dy / length, -sign * dx / length]
    };
    let longest = (0..4).map(|i| (points[(i + 1) % 4][0] - points[i][0]).hypot(points[(i + 1) % 4][1] - points[i][1])).fold(1e-6, f32::max);
    let thick = (area.abs() / 2.0 / longest).min(1.0);
    let [r, g, b] = quad.colour;
    let mut out = [Vertex { position: [0.0; 2], colour: [r, g, b, (255.0 * thick).round() as u8] }; VERTICES_PER_QUAD];
    for i in 0..4 {
        let (before, after) = (edge_normal((i + 3) % 4), edge_normal(i));
        // The corner moves along the bisector far enough to be half a pixel from both edges, in and out
        let sum = [before[0] + after[0], before[1] + after[1]];
        let length = sum[0].hypot(sum[1]).max(1e-6);
        let along = [sum[0] / length, sum[1] / length];
        let cos = (along[0] * after[0] + along[1] * after[1]).max(0.2);
        let reach = 0.5 / cos;
        let from_pixels = |p: [f32; 2]| [p[0] / side * 2.0 - 1.0, p[1] / side * 2.0 - 1.0];
        let within = reach * thick;
        out[i].position = from_pixels([points[i][0] - along[0] * within, points[i][1] - along[1] * within]);
        out[4 + i] =
            Vertex { position: from_pixels([points[i][0] + along[0] * reach, points[i][1] + along[1] * reach]), colour: [r, g, b, 0] };
    }
    out
}

/// The triangles joining a piece's 8 corners: the inside, then the fringe round it
pub fn quad_indices(first: u16) -> [u16; INDICES_PER_QUAD] {
    let mut out = [0u16; INDICES_PER_QUAD];
    out[..6].copy_from_slice(&[0, 1, 2, 0, 2, 3]);
    for i in 0..4u16 {
        let (j, k) = (i, (i + 1) % 4);
        let at = 6 + 6 * i as usize;
        out[at..at + 6].copy_from_slice(&[j, k, 4 + k, j, 4 + k, 4 + j]);
    }
    out.map(|i| first + i)
}

/// The indices for `MAX_QUADS` pieces: the same for every frame, so made once
pub fn all_indices() -> Vec<u16> {
    (0..MAX_QUADS).flat_map(|q| quad_indices((q * VERTICES_PER_QUAD) as u16)).collect()
}

/// Fills `out` with the corners of the pieces, in the order given (the farthest first, as `geometry::quads`
/// does); returns how many indices draw them. Pieces past `MAX_QUADS` are left out.
pub fn build(quads: &[Quad], side: f32, out: &mut Vec<Vertex>) -> u32 {
    out.clear();
    let quads = &quads[..quads.len().min(MAX_QUADS)];
    for quad in quads {
        out.extend(corners(quad, side));
    }
    (quads.len() * INDICES_PER_QUAD) as u32
}
