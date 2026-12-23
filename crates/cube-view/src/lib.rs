//! The cube on screen: its stickers in space, turned and projected (`geometry`), the same as triangles for the
//! GPU (`mesh`, `gpu`), and the widget that plays moves in an egui window (`widget`).

pub mod circles;
pub mod geometry;
pub mod gpu;
pub mod mesh;
pub mod widget;

pub use geometry::{ANY, IDENTITY};
pub use widget::{CubeView, still, top};
