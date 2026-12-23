//! What cubers learn: the popular sets of algorithms, every one checked on the cube itself (`sets`, `goal`), which case
//! a cube shows, and lessons to go with them (`lessons`). No dependency but the cube. [Claude Opus 5.6, 2026-12-23]

pub mod goal;
pub mod lessons;
pub mod sets;

pub use goal::{Goal, Slot, TOP_TURNS, held, last_layer_up, two_layers_but, upright};
pub use lessons::{Lesson, Part, lessons};
pub use sets::{NOTICE, Case, Level, Set, before, length, set, sets, tidy};
