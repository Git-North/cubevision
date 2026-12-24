//! What cubers learn: the popular sets of algorithms, every one checked on the cube itself (`sets`, `goal`), which case
//! a cube shows, lessons to go with them (`lessons`), and the cube as a graph (`map`). No dependency but the cube. [Claude Opus 5.6, 2026-12-23]

pub mod goal;
pub mod lessons;
pub mod map;
pub mod sets;

pub use goal::{Goal, Slot, TOP_TURNS, held, last_layer_up, two_layers_but, upright};
pub use lessons::{Lesson, Part, chapters, lessons};
pub use map::{Cross, Map};
pub use sets::{Case, Level, NOTICE, Set, before, face_turns, length, plain, plain_each, set, set_up, sets, tidy};
