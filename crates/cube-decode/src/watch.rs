//! The cube in front of a camera, whether it started solved or mixed: the turns followed (`delayed`), and the cube worked
//! out from its sides (`scan`) when the turns alone do not tell it.
//!
//! Why the two together: following turns is quick and needs only the sides in sight, but it needs the right start, and one
//! turn missed puts it wrong for good. The sides tell the cube without a start, but all of them must be shown.
//! [Claude Opus 5.6, 2026-12-24]

use std::sync::Arc;

use crate::delayed::{DelayedTracker, LAG};
use crate::kind::Kind;
use crate::naming::in_way;
use crate::orientation::Mat3;
use crate::reading::{FaceReading, State};
use crate::scan::{SURE, Scan};

/// Share of the stickers seen that must be as the cube followed has them for it to be believed, and under which it is not
const BELIEVED: f64 = 0.95;
const DOUBTED: f64 = 0.8;
/// How long it must be so, seconds: to believe, less than to doubt, as a turn being made looks like doubt
const BELIEVE_AFTER: f64 = 0.4;
const DOUBT_AFTER: f64 = 1.0;
/// Frames read it must be so as well before a cube is doubted. Why: a turn is written after LAG frames, and on a computer
/// that reads 6 a second that is longer than DOUBT_AFTER; doubted before, the cube from before the turn came back
const DOUBT_FRAMES: u32 = 2 * LAG as u32;
/// Turns it may be away from the start when it is first believed. Why a limit: with enough turns the tracker finds a way to
/// explain any two sides
const AWAY: usize = 3;
/// Share of the stickers read a cube worked out must have
const AGREES: f64 = 0.85;
/// Frames read between two tries to work the cube out: one takes a few milliseconds. Why not after each: that found a tumbled cube
/// 0.03 s sooner, for three times the work, and 3 of 7500 wrongly where this gave 1. [Claude Opus 5.6, 2026-12-26]
const EVERY: u32 = 4;

/// Seconds, and the frames read by then
type Moment = (f64, u32);

pub struct Watch {
    tracker: DelayedTracker,
    scan: Scan,
    kind: Arc<Kind>,
    /// What the turns written are counted from: the cube as told, or as worked out
    start: State,
    /// The turns written before the tracker's own: those kept when one was taken back
    kept: Vec<usize>,
    known: bool,
    /// The cube as last believed
    last: Option<State>,
    /// Turns there were when the cube was last doubted
    then: usize,
    /// Since when it has been explained well while in doubt, or badly while believed
    since: Option<Moment>,
    /// Since when some sticker seen is not as it should be
    off: Option<Moment>,
    /// Frames read
    frames: u32,
    waited: u32,
}

impl Watch {
    /// A cube that should start as `start`, of the usual pieces
    pub fn new(start: State) -> Self {
        Watch::of(Arc::default(), start)
    }

    /// The same for a cube made of other pieces
    pub fn of(kind: Arc<Kind>, start: State) -> Self {
        Watch {
            tracker: DelayedTracker::new(start),
            scan: Scan::new(kind.clone()),
            kind,
            start,
            kept: Vec::new(),
            known: false,
            last: None,
            then: 0,
            since: None,
            off: None,
            frames: 0,
            waited: 0,
        }
    }

    /// The cube should be `start` now: everything seen before is forgotten
    pub fn reset(&mut self, start: State) {
        *self = Watch::of(self.kind.clone(), start);
    }

    /// Whether the cube followed is the one in front of the camera, as far as can be told
    pub fn known(&self) -> bool {
        self.known
    }

    pub fn start(&self) -> &State {
        &self.start
    }

    /// The cube now, turns not settled yet included
    pub fn state(&self) -> &State {
        self.tracker.state()
    }

    /// How the reader took the cube to be held in the last picture (`naming::names`), if it is the one followed.
    /// [Claude Opus 5.6, 2026-12-26]
    pub fn way(&self) -> usize {
        self.tracker.way()
    }

    /// The turns written, from the start
    pub fn written(&self) -> Vec<usize> {
        self.kept.iter().chain(self.tracker.confirmed()).copied().collect()
    }

    /// The turns seen that may still change
    pub fn pending(&self) -> &[usize] {
        self.tracker.pending()
    }

    /// Sides of the cube seen since it last changed, and their stickers
    pub fn sides(&self) -> usize {
        self.scan.seen()
    }

    /// The sides still to be shown, by the colour number of their middle. [Claude Opus 5.6, 2026-12-26]
    pub fn unseen(&self) -> Vec<u8> {
        self.scan.unseen()
    }

    /// What to show while the cube is not known: a cube that can exist, as far as it was seen or follows from that, and the
    /// rest as it was when it last was known. Why not grey then: a cube does not vanish because it is doubted.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn colours(&self) -> State {
        self.scan.completed(self.last.as_ref())
    }

    /// The turns written are these, and the cube is `state` after them: one was taken back
    pub fn rewrite(&mut self, kept: Vec<usize>, state: State) {
        self.tracker.reset(state);
        self.scan.clear();
        (self.kept, self.since, self.off) = (kept, None, None);
    }

    fn turns(&self) -> usize {
        self.kept.len() + self.tracker.confirmed().len() + self.tracker.pending().len()
    }

    /// One frame's readings at `t` seconds. True when the cube was worked out from its sides and is not the one followed:
    /// the turns are counted from there on
    pub fn update(&mut self, faces: &[FaceReading], t: f64) -> bool {
        self.update_held(faces, None, t)
    }

    /// The same with how the reader tells the cube to be held, also in a frame where no side is read. [Claude Opus 5.6, 2026-12-26]
    pub fn update_held(&mut self, faces: &[FaceReading], hold: Option<&Mat3>, t: f64) -> bool {
        // While the cube is not known its sides are named by those seen before: the reader's word on the hold is of other names
        let hold = hold.filter(|_| self.known);
        // The sides seen so far tell better than the reader which side is which. A cube that is known tells it itself: the tracker
        // looks for the turns and the hold together. [Claude Opus 5.6, 2026-12-26]
        let named = (!self.known).then(|| self.scan.named(faces));
        let faces = named.as_deref().unwrap_or(faces);
        let settled = self.tracker.update_held(faces, hold);
        let renamed = (self.known && self.tracker.way() != 0).then(|| in_way(faces, self.tracker.way()));
        let faces = renamed.as_deref().unwrap_or(faces);
        if faces.is_empty() {
            return false;
        }
        self.scan.update(faces);
        self.frames += 1;
        if self.known && !settled.is_empty() {
            self.carry(&settled);
        }
        let now = (t, self.frames);
        let Some(fit) = self.scan.fit(self.tracker.state()) else { return false };
        let lenient = if self.known { self.scan.fit_in_any_light(self.tracker.state()) } else { None };
        self.judge(lenient.unwrap_or(fit), now);
        self.waited += 1;
        self.off = if fit < BELIEVED { self.off.or(Some(now)) } else { None };
        // A cube believed is worked out again only when stickers have been wrong for a while: just after a turn the sides
        // still show the cube before it, and that one would take its place
        if self.waited < EVERY || (self.known && !self.off.is_some_and(|off| doubtful(off, now))) {
            return false;
        }
        self.waited = 0;
        // Taken for one held another way, a cube can pass for another one that exists. [Claude Opus 5.6, 2026-12-26]
        if !self.scan.agreed() {
            return false;
        }
        let Some(found) = self.scan.solve().filter(|found| found.margin >= SURE && found.agreement >= AGREES) else { return false };
        (self.known, self.since, self.off) = (true, None, None);
        if found.state == *self.tracker.state() {
            return false;
        }
        self.tracker.reset(found.state);
        self.kept.clear();
        self.start = found.state;
        true
    }

    /// What: the sides remembered are turned as the turns just written, if they were not yet. Why: the sides in sight may differ
    /// too little for the scan to notice a turn, and those out of sight still show the cube before it: together they gave that
    /// cube back, and the turns written were lost. [Claude Opus 5.6, 2026-12-24]
    fn carry(&mut self, settled: &[usize]) {
        let turned = settled.iter().fold(self.scan.clone(), |scan, &mv| scan.turned(mv));
        let fit = |scan: &Scan| scan.fit(self.tracker.state()).unwrap_or(0.0);
        let (before, after) = (fit(&self.scan), fit(&turned));
        if after > before {
            self.scan = turned;
        }
        if before.max(after) < BELIEVED {
            self.scan.clear();
        }
        (self.since, self.off) = (None, None);
    }

    /// Whether the cube followed is believed, from how well it explains the sides seen
    fn judge(&mut self, fit: f64, now: Moment) {
        let turns = self.turns();
        let change = if self.known { fit < DOUBTED } else { fit >= BELIEVED && turns.saturating_sub(self.then) <= AWAY };
        if !change {
            self.since = None;
            return;
        }
        let since = *self.since.get_or_insert(now);
        let lasted = if self.known { doubtful(since, now) } else { now.0 - since.0 >= BELIEVE_AFTER };
        if lasted {
            if self.known {
                self.last = Some(*self.tracker.state());
            }
            self.known = !self.known;
            (self.then, self.since) = (turns, None);
        }
    }
}

/// Whether something wrong since then has lasted long enough to doubt the cube
fn doubtful(since: Moment, now: Moment) -> bool {
    now.0 - since.0 >= DOUBT_AFTER && now.1 - since.1 >= DOUBT_FRAMES
}
