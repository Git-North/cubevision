//! A cube painted by hand: what it looks like solved, how it is now, what follows from that, and what is wrong with it. Why
//! apart from its screen: all of it can be tried without one. [Claude Opus 5.6, 2026-12-24]

use std::sync::Arc;

use cube_core::Cube;
use cube_decode::kind::Kind;
use cube_decode::reading::State;
use cube_decode::scan::{UNSEEN, deduced};

/// The colours painted, as numbers of the reader's (white, red, green, yellow, orange, blue), `UNSEEN` for none
pub struct Painting {
    /// What the cube looks like solved
    pub look: State,
    /// How it is now, as painted
    pub now: State,
    kind: Arc<Kind>,
    /// How it is now, with every sticker that follows from those painted
    filled: State,
    problem: Option<String>,
}

/// The sticker in the middle of a side. [Claude Opus 5.6, 2026-12-24]
fn middle(sticker: usize) -> bool {
    sticker % 9 == 4
}

/// A usual cube with these colours on its sides. [Claude Opus 5.6, 2026-12-24]
fn sides(colours: [u8; 6]) -> State {
    std::array::from_fn(|sticker| colours[sticker / 9])
}

impl Painting {
    /// `look`: what the cube looks like solved; nothing of how it is now is known yet. [Claude Opus 5.6, 2026-12-24]
    pub fn new(look: State) -> Painting {
        let mut painting = Painting { look, now: [UNSEEN; 54], kind: Arc::default(), filled: [UNSEEN; 54], problem: None };
        painting.clear();
        painting
    }

    /// The usual cube. [Claude Opus 5.6, 2026-12-24]
    pub fn usual() -> State {
        sides([0, 1, 2, 3, 4, 5])
    }

    /// The cube with blue opposite white and yellow opposite green, red, white and green lying as on the usual one.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn blue_opposite_white() -> State {
        sides([0, 1, 2, 5, 4, 3])
    }

    /// Another look: what was painted of how the cube is now stays, as far as it is not a middle. [Claude Opus 5.6, 2026-12-24]
    pub fn set_look(&mut self, look: State) {
        self.look = look;
        self.refresh();
    }

    /// A sticker of the solved cube painted. [Claude Opus 5.6, 2026-12-24]
    pub fn paint_look(&mut self, sticker: usize, colour: u8) {
        if self.look[sticker] != colour {
            self.look[sticker] = colour;
            self.refresh();
        }
    }

    /// A sticker of the cube as it is now painted; the middles are those of the solved cube. [Claude Opus 5.6, 2026-12-24]
    pub fn paint_now(&mut self, sticker: usize, colour: u8) {
        if !middle(sticker) && self.now[sticker] != colour {
            self.now[sticker] = colour;
            self.refresh();
        }
    }

    /// Nothing of how it is now is known. [Claude Opus 5.6, 2026-12-24]
    pub fn clear(&mut self) {
        self.now = [UNSEEN; 54];
        self.refresh();
    }

    /// It is now as the solved cube after these turns. [Claude Opus 5.6, 2026-12-24]
    pub fn mix(&mut self, turns: &str) {
        let cube = cube_teach::upright(&Cube::solved().apply(turns)).unwrap_or_else(Cube::solved);
        self.now = cube.stickers().map(|sticker| self.look[sticker as usize]);
        self.refresh();
    }

    /// What follows from the colours painted. [Claude Opus 5.6, 2026-12-24]
    fn refresh(&mut self) {
        (0..54).filter(|&sticker| middle(sticker)).for_each(|sticker| self.now[sticker] = self.look[sticker]);
        self.problem = None;
        if !self.look_done() {
            self.filled = self.now;
            return;
        }
        if self.kind.shown(&self.kind.look) != self.look {
            self.kind = Arc::new(Kind::painted(&self.look));
        }
        let own = self.now.map(|colour| self.kind.own(colour));
        self.problem = self.kind.problem(&own);
        self.filled = if self.problem.is_some() { self.now } else { self.kind.shown(&deduced(&own, &self.kind)) };
    }

    /// Whether every sticker of the solved cube is painted. [Claude Opus 5.6, 2026-12-24]
    pub fn look_done(&self) -> bool {
        !self.look.contains(&UNSEEN)
    }

    /// The pieces of the cube, once `look_done`. [Claude Opus 5.6, 2026-12-24]
    pub fn kind(&self) -> &Arc<Kind> {
        &self.kind
    }

    /// The cube as it is now, with what follows. [Claude Opus 5.6, 2026-12-24]
    pub fn filled(&self) -> &State {
        &self.filled
    }

    /// Why the cube cannot be as it is painted. [Claude Opus 5.6, 2026-12-24]
    pub fn problem(&self) -> Option<&str> {
        self.problem.as_deref()
    }

    /// How many stickers are not known yet. [Claude Opus 5.6, 2026-12-24]
    pub fn missing(&self) -> usize {
        self.filled.iter().filter(|&&colour| colour == UNSEEN).count()
    }

    /// The cube to solve, in the numbers of its kind; None while something is missing or wrong. [Claude Opus 5.6, 2026-12-24]
    pub fn whole(&self) -> Option<State> {
        let done = self.look_done() && self.problem.is_none() && self.missing() == 0;
        done.then(|| self.filled.map(|colour| self.kind.own(colour)))
    }

    /// How many stickers of a colour a state has. [Claude Opus 5.6, 2026-12-24]
    pub fn count(state: &State, colour: u8) -> usize {
        state.iter().filter(|&&c| c == colour).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if what follows from the stickers painted is not filled in, or is still there once one of them is painted over: the
    /// cube's own colours, not guesses, are what is solved. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn what_follows_is_filled_in_and_goes_again() {
        let mut painting = Painting::new(Painting::usual());
        assert_eq!((painting.missing(), painting.whole()), (48, None));
        let mixed = Cube::solved().apply("R U2 F' L D B2").colors();
        // All but the back and the bottom
        (0..54).filter(|sticker| !matches!(sticker / 9, 3 | 5)).for_each(|sticker| painting.paint_now(sticker, mixed[sticker]));
        assert!(painting.missing() < 16, "{} missing", painting.missing());
        assert!((0..54).all(|i| painting.filled()[i] == UNSEEN || painting.filled()[i] == mixed[i]));
        (27..36).for_each(|sticker| painting.paint_now(sticker, mixed[sticker]));
        assert_eq!((painting.missing(), painting.whole()), (0, Some(mixed)), "the back follows from the other five");
        painting.paint_now(0, UNSEEN);
        painting.paint_now(1, UNSEEN);
        assert_eq!(painting.now[0], UNSEEN);
        painting.clear();
        assert_eq!(painting.missing(), 48);
        painting.paint_now(4, 1);
        assert_eq!(painting.now[4], 0, "a middle is what the cube has");
    }

    /// Breaks if a cube that cannot be is let through, or the reason is not told. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn an_impossible_cube_is_told() {
        let mut painting = Painting::new(Painting::usual());
        painting.mix("");
        assert_eq!((painting.problem(), painting.missing()), (None, 0));
        for (sticker, colour) in [(8, 1), (9, 2), (20, 0)] {
            painting.paint_now(sticker, colour);
        }
        assert!(painting.problem().unwrap().contains("twisted") && painting.whole().is_none());
    }

    /// Breaks if a cube with other stickers is counted, filled in or solved as the usual one, or a look half painted is used.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_cube_may_have_any_stickers() {
        let mut painting = Painting::new(Painting::usual());
        painting.paint_look(8, 1);
        painting.paint_look(46, 1);
        assert_eq!((Painting::count(&painting.look, 1), Painting::count(&painting.look, 0)), (11, 8));
        painting.mix("R U2 F' x");
        assert_eq!((painting.problem(), painting.missing()), (None, 0));
        let own = painting.whole().unwrap();
        assert_eq!(painting.kind().cubes(&own, 1).len(), 1);
        painting.set_look(Painting::blue_opposite_white());
        painting.mix("D");
        assert_eq!((painting.filled()[27], painting.whole().unwrap()[27]), (5, 3), "blue, which is this cube's bottom");
        painting.paint_look(0, UNSEEN);
        assert!(!painting.look_done() && painting.whole().is_none());
        // Two white middles
        painting.set_look(sides([0, 1, 2, 0, 4, 5]));
        painting.mix("R2 U2");
        assert!(painting.whole().is_some() && !painting.kind().told_by_middles);
    }
}
