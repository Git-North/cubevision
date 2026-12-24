//! How many turns every way the corners are twisted, the edges flipped and the middle layer's edges placed is from none of
//! that: 2,217,093,120 ways, kept as 140,908,410 because sixteen ways to look at the cube make them alike. Half a byte each,
//! so 70 MB. Why this table: along each of the three axes it says how many turns are needed at least, and the exhaustive search
//! needs that to pass over nearly everything. Why it is made anew in each run and never kept on the disk: on an M2 Max it takes
//! 0.56 s with 11 threads (1.2 s with 4, 4.1 s with one) against 0.1 s to load and check a file, and that once in a run, while a
//! first solution is shown already. [Claude Opus 5.6, 2026-12-24]

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Duration;

use crate::pieces::{FLIPS, Pieces, SLICES, TWISTS, ways};
use crate::quick::Turned;

/// The ways to look at the cube that keep its top and bottom on their axis
const ALIKE: usize = 16;
/// Not known yet
const NONE: u8 = 15;

pub struct Table {
    /// Two distances in a byte
    pub(crate) far: Vec<AtomicU8>,
    /// For each flip and slice (`slice * FLIPS + flip`): its class, and in the lower four bits the way that shows it as the
    /// class's first one
    pub(crate) class: Vec<u32>,
    /// A twist seen each of the sixteen ways
    pub(crate) twist: Vec<[u16; ALIKE]>,
    /// How many of the 2,217,093,120 ways are at each distance
    pub rings: Vec<u64>,
}

/// The classes while the table is made: the first flip and slice of each, and the ways that show that one as itself
struct Classes {
    first: Vec<u32>,
    itself: Vec<u16>,
}

/// Parts of the work a thread takes at a time
const PART: usize = 128;

impl Table {
    /// What: the table, made at the first call and kept. None: `stop` was set before it was there. Why kept for the whole run:
    /// the next cube then starts at once. [Claude Opus 5.6, 2026-12-24]
    pub fn get(stop: &AtomicBool, threads: usize) -> Option<Arc<Table>> {
        static KEPT: Mutex<Option<Arc<Table>>> = Mutex::new(None);
        loop {
            // Another search may be making it: this one can still be stopped meanwhile
            let mut kept = match KEPT.try_lock() {
                Ok(kept) => kept,
                Err(TryLockError::Poisoned(kept)) => kept.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    if stop.load(Ordering::Relaxed) {
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
            };
            if kept.is_none() {
                *kept = Table::make(stop, threads).map(Arc::new);
            }
            return kept.clone();
        }
    }

    /// The table worked out, ring after ring from the solved ways. [Claude Opus 5.6, 2026-12-24]
    fn make(stop: &AtomicBool, threads: usize) -> Option<Table> {
        let twist = (0..TWISTS)
            .map(|t| {
                let cube = Pieces::with_twist(t);
                std::array::from_fn(|way| cube.seen(&ways()[way]).twist() as u16)
            })
            .collect();
        let (class, classes) = classes();
        let far = (0..(classes.first.len() * TWISTS).div_ceil(2)).map(|_| AtomicU8::new(NONE << 4 | NONE)).collect();
        let mut table = Table { far, class, twist, rings: vec![1] };
        table.set(0, 0);
        loop {
            let steps = table.rings.len() as u8 - 1;
            let known: u64 = table.rings.iter().sum();
            // Once more are known than not, those not known look for a neighbour, and mostly find one at the first turns
            let back = known > (TWISTS * FLIPS * SLICES / 3) as u64;
            let ring = table.ring(&classes, steps, back, stop, threads);
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            if ring == 0 {
                return Some(table);
            }
            table.rings.push(ring);
        }
    }

    /// The next ring: every place not known that is one turn from one at `steps`. How many ways those stand for.
    /// [Claude Opus 5.6, 2026-12-24]
    fn ring(&self, classes: &Classes, steps: u8, back: bool, stop: &AtomicBool, threads: usize) -> u64 {
        let (next, all) = (AtomicUsize::new(0), AtomicU64::new(0));
        let work = || {
            let mut found = 0;
            loop {
                let from = next.fetch_add(PART, Ordering::Relaxed);
                if from >= classes.first.len() || stop.load(Ordering::Relaxed) {
                    break;
                }
                for class in from..(from + PART).min(classes.first.len()) {
                    found += if back { self.look_back(classes, class, steps) } else { self.go_on(classes, class, steps) };
                }
            }
            all.fetch_add(found, Ordering::Relaxed);
        };
        std::thread::scope(|scope| (0..threads.max(1)).for_each(|_| drop(scope.spawn(work))));
        all.into_inner()
    }

    /// Where each of the 18 turns leads from a class's first flip and slice: the class, and the way it is seen.
    /// [Claude Opus 5.6, 2026-12-24]
    fn neighbours(&self, classes: &Classes, class: usize) -> [(usize, usize); 18] {
        let (turned, first) = (Turned::get(), classes.first[class] as usize);
        std::array::from_fn(|m| {
            let (flip, slice) = (turned.flip[first % FLIPS][m] as usize, turned.slice[first / FLIPS][m] as usize);
            let to = self.class[slice * FLIPS + flip];
            ((to >> 4) as usize, (to & 15) as usize)
        })
    }

    /// From the places of a class at `steps`, one turn on. [Claude Opus 5.6, 2026-12-24]
    fn go_on(&self, classes: &Classes, class: usize, steps: u8) -> u64 {
        let (turned, near, mut found) = (Turned::get(), self.neighbours(classes, class), 0);
        for twist in (0..TWISTS).filter(|twist| self.at(class * TWISTS + twist) == steps) {
            for (m, &(to, way)) in near.iter().enumerate() {
                let there = self.twist[turned.twist[twist][m] as usize][way] as usize;
                if self.at(to * TWISTS + there) != NONE {
                    continue;
                }
                // A class that some ways show as itself has a twist's place several times
                let itself = classes.itself[to];
                for same in (0..ALIKE).filter(|same| itself >> same & 1 == 1) {
                    if self.set(to * TWISTS + self.twist[there][same] as usize, steps + 1) {
                        found += weight(itself);
                    }
                }
            }
        }
        found
    }

    /// The places of a class not known yet that have a neighbour at `steps`. [Claude Opus 5.6, 2026-12-24]
    fn look_back(&self, classes: &Classes, class: usize, steps: u8) -> u64 {
        let (turned, near, mut found) = (Turned::get(), self.neighbours(classes, class), 0);
        for twist in (0..TWISTS).filter(|twist| self.at(class * TWISTS + twist) == NONE) {
            let at_steps = |(m, &(to, way)): (usize, &(usize, usize))| {
                self.at(to * TWISTS + self.twist[turned.twist[twist][m] as usize][way] as usize) == steps
            };
            if near.iter().enumerate().any(at_steps) && self.set(class * TWISTS + twist, steps + 1) {
                found += weight(classes.itself[class]);
            }
        }
        found
    }

    /// A place's distance, or `NONE`. [Claude Opus 5.6, 2026-12-24]
    fn at(&self, place: usize) -> u8 {
        self.far[place >> 1].load(Ordering::Relaxed) >> (place % 2 * 4) & 15
    }

    /// What: a place's distance, if it had none; whether it had none. Why one step and no lock: two threads that come to a
    /// place at the same time bring the same distance. [Claude Opus 5.6, 2026-12-24]
    fn set(&self, place: usize, steps: u8) -> bool {
        let shift = place % 2 * 4;
        let before = self.far[place >> 1].fetch_and(steps << shift | 15 << (4 - shift), Ordering::Relaxed);
        before >> shift & 15 == NONE
    }

    /// The fewest turns that bring this twist, flip and slice to none. [Claude Opus 5.6, 2026-12-24]
    #[inline]
    pub fn far(&self, twist: usize, flip: usize, slice: usize) -> u8 {
        let class = self.class[slice * FLIPS + flip];
        self.at((class >> 4) as usize * TWISTS + self.twist[twist][(class & 15) as usize] as usize)
    }
}

/// How many of all the ways one place of a class stands for. [Claude Opus 5.6, 2026-12-24]
fn weight(itself: u16) -> u64 {
    ALIKE as u64 / u64::from(itself.count_ones())
}

/// The class of each flip and slice, and the classes. [Claude Opus 5.6, 2026-12-24]
fn classes() -> (Vec<u32>, Classes) {
    let back: [usize; ALIKE] = std::array::from_fn(|way| {
        let there = Pieces::solved().turned(&[3, 0, 8, 10, 13]);
        (0..ALIKE).find(|&other| there.seen(&ways()[way]).seen(&ways()[other]) == there).expect("each way has a way back")
    });
    let mut class = vec![u32::MAX; FLIPS * SLICES];
    let mut classes = Classes { first: Vec::new(), itself: Vec::new() };
    for first in 0..class.len() {
        if class[first] != u32::MAX {
            continue;
        }
        let (number, cube) = (classes.first.len() as u32, Pieces::with_flip_and_slice(first % FLIPS, first / FLIPS));
        let mut itself = 0u16;
        for (way, back) in back.iter().enumerate() {
            let seen = cube.seen(&ways()[way]);
            let there = seen.slice() * FLIPS + seen.flip();
            if class[there] == u32::MAX {
                class[there] = number << 4 | *back as u32;
            }
            itself |= u16::from(there == first) << way;
        }
        classes.first.push(first as u32);
        classes.itself.push(itself);
    }
    (class, classes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if one distance of the table is wrong. How many ways there are at each is known (Rokicki's count of the cosets of
    /// the group of the second phase, 2010); a distance too large would let the search say "proven" of a solution that is not
    /// the shortest. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_table_has_the_known_number_of_ways_at_each_distance() {
        let table = Table::get(&AtomicBool::new(false), 4).unwrap();
        let known = [1, 4, 50, 592, 7156, 87236, 1_043_817, 12_070_278, 124_946_368, 821_605_960, 1_199_128_738, 58_202_444, 476];
        assert_eq!(table.rings, known);
        assert_eq!(table.rings.iter().sum::<u64>(), 2_217_093_120);
        assert_eq!((table.class.iter().max().map(|c| c >> 4), table.far.len()), (Some(64429), 70_454_205));
        let far = |turns: &[u8]| {
            let cube = Pieces::solved().turned(turns);
            table.far(cube.twist(), cube.flip(), cube.slice())
        };
        // U2 and F2 bring nothing off, and an R is undone in one turn whatever came before it
        assert_eq!((far(&[1, 7]), far(&[1, 3]), far(&[3, 0]), far(&[3, 0, 6])), (0, 1, 2, 3));
    }

    /// Breaks if a table given up half way is kept as if it were whole. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_table_stopped_is_none() {
        assert!(Table::make(&AtomicBool::new(true), 2).is_none());
    }
}
