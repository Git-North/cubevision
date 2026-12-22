//! What cubers learn: the popular sets of algorithms, every one checked on the cube itself (`sets`, `goal`), and which case
//! a cube shows. No dependency but the cube. [Claude Opus 5.6, 2026-12-23]

pub mod goal;
pub mod sets;

pub use goal::{Goal, Slot, TOP_TURNS, two_layers_but, upright};
pub use sets::{Case, Level, Set, length, set, sets, tidy};
