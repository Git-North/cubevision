//! The cube's triangles: what breaks if one fails is the shape or the order of what the GPU is handed.
//! [Claude Sonnet 5.5, 2026-12-18]

use cube_view::geometry::{Quad, Turning, default_view, quads, view};
use cube_view::mesh::{INDICES_PER_QUAD, MAX_QUADS, VERTICES_PER_QUAD, Vertex, all_indices, build, corners, quad_indices};

fn square() -> Quad {
    Quad { points: [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], colour: [10, 20, 30], depth: 0.0 }
}

#[test]
fn a_piece_is_opaque_half_a_pixel_in_and_clear_half_a_pixel_out() {
    // 100 pixels wide: the square spans 25..75, the fringe 25.5 and 74.5 (opaque), 24.5 and 75.5 (clear): ±0.49 and ±0.51
    let c = corners(&square(), 100.0);
    for (i, v) in c.iter().enumerate() {
        assert_eq!(v.colour, [10, 20, 30, if i < 4 { 255 } else { 0 }]);
    }
    for i in 0..4 {
        let inner = c[i].position;
        assert!((inner[0].abs() - 0.49).abs() < 1e-4 && (inner[1].abs() - 0.49).abs() < 1e-4, "{inner:?}");
        // Each outer corner lies on the diagonal, past the piece's own: half a pixel from both edges
        let out = c[4 + i].position;
        let own = square().points[i];
        assert!((out[0].abs() - 0.51).abs() < 1e-4 && (out[1].abs() - 0.51).abs() < 1e-4, "{out:?}");
        assert_eq!((out[0] * own[0]).signum(), 1.0);
        assert_eq!((out[1] * own[1]).signum(), 1.0);
    }
}

#[test]
fn the_fringe_goes_outward_whichever_way_the_corners_wind() {
    let mut flipped = square();
    flipped.points.reverse();
    let (a, b) = (corners(&square(), 64.0), corners(&flipped, 64.0));
    // The outer corner beside corner i of one is the outer corner beside the same place in the other
    for i in 0..4 {
        assert_eq!(a[4 + i].position, b[4 + (3 - i)].position, "corner {i}");
    }
}

#[test]
fn a_thin_sliver_does_not_throw_its_fringe_far() {
    // A piece seen almost edge-on: the miter is capped, so the fringe stays within a few pixels
    let sliver = Quad { points: [[0.0, 0.0], [0.9, 0.0], [0.9, 0.001], [0.0, 0.001]], colour: [1, 2, 3], depth: 0.0 };
    for v in corners(&sliver, 100.0) {
        assert!(v.position.iter().all(|p| p.abs() < 1.0), "{v:?}");
    }
    // And it is drawn as faint as it is thin, a twentieth of a pixel here, not as a full line. [Claude Opus 5.6, 2026-12-23]
    assert!(corners(&sliver, 100.0)[..4].iter().all(|v| v.colour[3] < 20), "{:?}", corners(&sliver, 100.0));
}

#[test]
fn indices_join_the_inside_and_the_fringe_of_each_piece() {
    let one = quad_indices(0);
    assert_eq!(one.len(), INDICES_PER_QUAD);
    assert_eq!(&one[..6], &[0, 1, 2, 0, 2, 3]);
    assert!(one.iter().all(|&i| (i as usize) < VERTICES_PER_QUAD));
    // Every edge has a strip of two triangles between an inner pair and the matching outer pair
    assert_eq!(&one[6..12], &[0, 1, 5, 0, 5, 4]);
    assert_eq!(&one[24..30], &[3, 0, 4, 3, 4, 7]);
    let all = all_indices();
    assert_eq!(all.len(), MAX_QUADS * INDICES_PER_QUAD);
    assert_eq!(all[INDICES_PER_QUAD], VERTICES_PER_QUAD as u16);
    // The last triangle ends on the last piece's fringe
    assert!(*all.last().unwrap() as usize >= MAX_QUADS * VERTICES_PER_QUAD - 4);
}

#[test]
fn a_cube_at_rest_and_one_mid_turn_fit_the_buffer() {
    let colours: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
    let mut out = Vec::new();
    // At rest, seen from a corner: three faces, each sticker on its cell
    let rest = quads(&colours, None, &default_view());
    let count = build(&rest, 400.0, &mut out);
    assert_eq!(out.len(), rest.len() * VERTICES_PER_QUAD);
    assert_eq!(count as usize, rest.len() * INDICES_PER_QUAD);
    assert!(rest.len() <= 54 * 2 + 2);
    // Mid-turn, from the front, from every side: never more than the buffer holds
    for yaw in (0..360).step_by(30) {
        for pitch in [-89.0, 0.0, 89.0] {
            let turning = quads(&colours, Some(Turning::of_face(1, 0.7)), &view(yaw as f32, pitch));
            assert!(turning.len() <= MAX_QUADS);
            build(&turning, 400.0, &mut out);
            assert!(out.len() <= MAX_QUADS * VERTICES_PER_QUAD);
        }
    }
    // A piece too many is left out, not written past the end
    let many = vec![square(); MAX_QUADS + 5];
    assert_eq!(build(&many, 100.0, &mut out) as usize, MAX_QUADS * INDICES_PER_QUAD);
    assert_eq!(out.len(), MAX_QUADS * VERTICES_PER_QUAD);
}

#[test]
fn a_vertex_is_twelve_bytes_as_the_pipeline_reads_it() {
    // The pipeline's layout: two f32s, then a colour at byte 8. A change here must change gpu.rs too.
    assert_eq!(size_of::<Vertex>(), 12);
    assert_eq!(std::mem::offset_of!(Vertex, colour), 8);
}
