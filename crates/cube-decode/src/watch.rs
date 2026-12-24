//! The cube in front of a camera, whether it started solved or mixed: the turns followed (`delayed`), and the cube worked
//! out from its sides (`scan`) when the turns alone do not tell it.
//!
//! Why the two together: following turns is quick and needs only the sides in sight, but it needs the right start, and one
//! turn missed puts it wrong for good. The sides tell the cube without a start, but all of them must be shown.
//! [Claude Opus 5.6, 2026-12-24]

use crate::delayed::DelayedTracker;
use crate::reading::{FaceReading, State};
use crate::scan::{SURE, Scan};

/// Share of the stickers seen that must be as the cube followed has them for it to be believed, and under which it is not
const BELIEVED: f64 = 0.95;
const DOUBTED: f64 = 0.8;
/// How long it must be so, seconds: to believe, less than to doubt, as a turn being made looks like doubt
const BELIEVE_AFTER: f64 = 0.4;
const DOUBT_AFTER: f64 = 1.0;
/// Turns it may be away from the start when it is first believed. Why a limit: with enough turns the tracker finds a way to
/// explain any two sides
const AWAY: usize = 3;
/// Share of the stickers read a cube worked out must have
const AGREES: f64 = 0.85;
/// Frames read between two tries to work the cube out: one takes a few milliseconds
const EVERY: u32 = 4;

pub struct Watch {
    tracker: DelayedTracker,
    scan: Scan,
    /// What the turns written are counted from: the cube as told, or as worked out
    start: State,
    /// The turns written before the tracker's own: those kept when one was taken back
    kept: Vec<usize>,
    known: bool,
    /// Turns there were when the cube was last doubted
    then: usize,
    /// Since when it has been explained well while in doubt, or badly while believed
    since: Option<f64>,
    /// Since when some sticker seen is not as it should be
    off: Option<f64>,
    waited: u32,
}

impl Watch {
    /// A cube that should start as `start`
    pub fn new(start: State) -> Self {
        Watch {
            tracker: DelayedTracker::new(start),
            scan: Scan::default(),
            start,
            kept: Vec::new(),
            known: false,
            then: 0,
            since: None,
            off: None,
            waited: 0,
        }
    }

    /// The cube should be `start` now: everything seen before is forgotten
    pub fn reset(&mut self, start: State) {
        *self = Watch::new(start);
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

    pub fn colours(&self) -> State {
        self.scan.colours()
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
        self.tracker.update(faces);
        if faces.is_empty() {
            return false;
        }
        self.scan.update(faces);
        let Some(fit) = self.scan.fit(self.tracker.state()) else { return false };
        self.judge(fit, t);
        self.waited += 1;
        self.off = if fit < BELIEVED { self.off.or(Some(t)) } else { None };
        // A cube believed is worked out again only when stickers have been wrong for a while: just after a turn the sides
        // still show the cube before it, and that one would take its place
        if self.waited < EVERY || (self.known && self.off.is_none_or(|off| t - off < DOUBT_AFTER)) {
            return false;
        }
        self.waited = 0;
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

    /// Whether the cube followed is believed, from how well it explains the sides seen
    fn judge(&mut self, fit: f64, t: f64) {
        let turns = self.turns();
        let change = if self.known { fit < DOUBTED } else { fit >= BELIEVED && turns.saturating_sub(self.then) <= AWAY };
        if !change {
            self.since = None;
            return;
        }
        let since = *self.since.get_or_insert(t);
        if t - since >= if self.known { DOUBT_AFTER } else { BELIEVE_AFTER } {
            self.known = !self.known;
            (self.then, self.since) = (turns, None);
        }
    }
}
