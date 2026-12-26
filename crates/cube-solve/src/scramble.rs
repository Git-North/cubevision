//! Scrambles: turns to a cube drawn by chance, every cube as likely as any other.
//!
//! Why not a row of random turns: 25 of them favour some cubes, and competitions draw the cube first for that reason. The turns are
//! then those of a short solution, backwards. [Claude Opus 5.6, 2026-12-26]

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::pieces::Pieces;
use crate::quick::{quick, undo};

/// A cube by chance. `dice(n)`: a number below `n`, each as likely. [Claude Opus 5.6, 2026-12-26]
pub fn drawn(mut dice: impl FnMut(usize) -> usize) -> Pieces {
    let mut out = Pieces::solved();
    let mut odd = false;
    let mut shuffle = |order: &mut [u8]| {
        for i in (1..order.len()).rev() {
            let j = dice(i + 1);
            order.swap(i, j);
            odd ^= i != j;
        }
    };
    shuffle(&mut out.corners);
    shuffle(&mut out.edges);
    // A cube's corners and edges are swapped an even number of times together: half of the draws are put right by one more swap
    if odd {
        out.edges.swap(0, 1);
    }
    // The last corner's twist and the last edge's flip follow from the others
    let mut twist = 0;
    for corner in &mut out.twists[..7] {
        *corner = dice(3) as u8;
        twist += *corner;
    }
    out.twists[7] = (3 - twist % 3) % 3;
    let mut flip = 0;
    for edge in &mut out.flips[..11] {
        *edge = dice(2) as u8;
        flip ^= *edge;
    }
    out.flips[11] = flip;
    out
}

/// What: turns that lead from one cube to the other, as few as are found by `until`. Why not only from a solved one: who made a
/// wrong turn goes on from there. [Claude Opus 5.6, 2026-12-26]
pub fn between(from: &Pieces, to: &Pieces, until: Instant) -> Option<Vec<u8>> {
    // What is left once `to` is undone and `from` made is solved by the turns wanted
    quick(&[to.inverse().then(from)], until, &AtomicBool::new(false), &|_| ()).map(|way| way.turns)
}

/// The turns that mix a solved cube so. [Claude Opus 5.6, 2026-12-26]
pub fn to(cube: &Pieces, until: Instant) -> Option<Vec<u8>> {
    quick(&[*cube], until, &AtomicBool::new(false), &|_| ()).map(|way| undo(&way.turns))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn dice(seed: u64) -> impl FnMut(usize) -> usize {
        let mut at = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        move |n| {
            at ^= at << 13;
            at ^= at >> 7;
            at ^= at << 17;
            ((at >> 11) % n as u64) as usize
        }
    }

    /// Breaks if a cube is drawn that no turns lead to, or the scramble told does not lead to it.
    #[test]
    fn a_scramble_leads_to_the_cube_drawn() {
        for seed in 1..25 {
            let cube = drawn(dice(seed));
            let turns = to(&cube, Instant::now()).expect("every cube has a solution");
            assert_eq!(Pieces::solved().turned(&turns), cube, "seed {seed}");
            assert!(turns.len() <= 30, "{}", turns.len());
        }
    }

    /// Breaks if the way from one mixed cube to another does not end there.
    #[test]
    fn a_way_goes_on_from_any_cube() {
        for seed in 1..15 {
            let (from, to) = (drawn(dice(seed)), drawn(dice(seed + 100)));
            assert_eq!(from.turned(&between(&from, &to, Instant::now()).unwrap()), to, "seed {seed}");
        }
        let cube = drawn(dice(3));
        assert_eq!(between(&cube, &cube, Instant::now() + Duration::from_millis(5)).unwrap(), []);
    }

    /// Breaks if some places or twists are drawn more often than others.
    #[test]
    fn every_place_is_as_likely() {
        let (mut dice, mut first, mut last, mut twists) = (dice(7), [0; 8], [0; 12], [0; 3]);
        for _ in 0..24_000 {
            let cube = drawn(&mut dice);
            first[cube.corners[0] as usize] += 1;
            last[cube.edges[11] as usize] += 1;
            twists[cube.twists[7] as usize] += 1;
        }
        // Six times the spread that chance gives
        assert!(first.iter().all(|n| (2700..3300).contains(n)), "{first:?}");
        assert!(last.iter().all(|n| (1740..2260).contains(n)), "{last:?}");
        assert!(twists.iter().all(|n| (7560..8440).contains(n)), "{twists:?}");
    }
}
