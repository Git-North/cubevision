//! The program's parts: a video or a camera read frame after frame as ChronoCube's
//! workers do (`worker.ts`, `liveWorker.ts`), and the result written out.

pub mod app;
pub mod build_window;
pub mod check;
pub mod choices;
pub mod coach;
pub mod colours;
pub mod cubes;
pub mod demo;
pub mod example;
pub mod fetch;
pub mod finished;
pub mod guide;
pub mod guide_view;
pub mod json;
pub mod label;
pub mod label_window;
pub mod lamp;
pub mod learn_window;
pub mod live;
pub mod map_window;
pub mod needs;
pub mod pace;
pub mod painting;
#[cfg(test)]
mod pictured;
pub mod platform;
pub mod progress;
pub mod progress_view;
pub mod read;
pub mod replay;
pub mod replay_window;
pub mod rest;
pub mod saving;
pub mod serve;
pub mod settings;
pub mod solve;
pub mod solves_window;
pub mod stats;
pub mod theme;
pub mod timer;
pub mod tools;
pub mod waiting;
pub mod window;

/// What the tests of each screen ask of its texts; the tests beside the crate use the same file. [Claude Opus 5.6, 2026-12-23]
#[cfg(test)]
#[path = "../tests/common/legible.rs"]
mod legible;
