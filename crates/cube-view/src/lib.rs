//! The cube on screen: its stickers in space, turned and projected (`geometry`), the same as triangles for the
//! GPU (`mesh`, `gpu`), arrows that show a turn to be made (`arrows`), and the widget that plays moves in an egui window
//! (`widget`).

pub mod arrows;
pub mod circles;
pub mod geometry;
pub mod gpu;
pub mod mesh;
pub mod widget;

pub use arrows::Hint;
pub use geometry::{ANY, IDENTITY};
pub use widget::{CubeView, USUAL, still, top};
