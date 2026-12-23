//! The program's parts: a video or a camera read frame after frame as ChronoCube's
//! workers do (`worker.ts`, `liveWorker.ts`), and the result written out.

pub mod app;
pub mod check;
pub mod coach;
pub mod colours;
pub mod cubes;
pub mod example;
pub mod fetch;
pub mod json;
pub mod label;
pub mod label_window;
pub mod learn_window;
pub mod live;
pub mod map_window;
pub mod needs;
pub mod platform;
pub mod progress;
pub mod read;
pub mod replay;
pub mod replay_window;
pub mod serve;
pub mod settings;
pub mod solve;
pub mod theme;
pub mod tools;
pub mod window;
