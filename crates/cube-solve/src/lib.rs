//! Solves a cube two ways: in the fewest turns there are (`fewest`: a short solution at once from `quick`, then every shorter
//! length searched with the help of `table`), and with the algorithms its cuber knows (`plan`, with `algos`). No window and no
//! camera: it is told the cube and gives the turns. [Claude Opus 5.6, 2026-12-24]

pub mod algos;
pub mod fewest;
pub mod follow;
mod gpu;
pub mod pieces;
pub mod plan;
pub mod quick;
pub mod scramble;
pub mod table;
