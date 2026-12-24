//! A screen drawn without a window, at the smallest size there is: its texts, a click on one, a key. Why in a file of its own:
//! the tests of several screens use it. [Claude Opus 5.6, 2026-12-24]

// Not every test that takes this file in uses all of it
#![allow(dead_code)]

use cubevision::window::{Next, Screen};
use eframe::egui;

#[path = "legible.rs"]
mod legible;

pub struct Rig<S> {
    pub ctx: egui::Context,
    pub screen: S,
    time: f64,
    pub drawn: Vec<(String, egui::Rect, egui::Rect)>,
    /// A place of the window nothing was painted on
    pub bare: Option<egui::Pos2>,
    /// The texts in sight that are cut short
    pub cut: Vec<String>,
}

/// The texts of a shape, each with where it is and what it is cut to. [Claude Opus 5.6, 2026-12-24]
fn texts(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<(String, egui::Rect, egui::Rect)>) {
    match shape {
        egui::Shape::Text(text) => out.push((text.galley.text().to_owned(), text.visual_bounding_rect(), clip)),
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| texts(shape, clip, out)),
        _ => {}
    }
}

/// Where something that cannot be seen through is painted. [Claude Opus 5.6, 2026-12-24]
fn painted(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<egui::Rect>) {
    match shape {
        egui::Shape::Rect(rect) if rect.fill.is_opaque() => out.push(rect.rect.intersect(clip)),
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| painted(shape, clip, out)),
        _ => {}
    }
}

/// The texts in sight that end in dots for want of room. [Claude Opus 5.6, 2026-12-24]
fn cut_short(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(text) if text.galley.elided && clip.contains(text.visual_bounding_rect().center()) => {
            out.push(text.galley.text().to_owned());
        }
        egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| cut_short(shape, clip, out)),
        _ => {}
    }
}

impl<S: Screen> Rig<S> {
    /// The screen after its first two frames: egui measures in one and draws in the next. [Claude Opus 5.6, 2026-12-24]
    pub fn new(screen: S) -> Self {
        let ctx = egui::Context::default();
        cubevision::theme::install(&ctx);
        let mut rig = Rig { ctx, screen, time: 0.0, drawn: Vec::new(), bare: None, cut: Vec::new() };
        rig.frame(Vec::new());
        rig.frame(Vec::new());
        rig
    }

    /// One frame with these events; the texts must be readable. [Claude Opus 5.6, 2026-12-24]
    pub fn frame(&mut self, events: Vec<egui::Event>) -> Next {
        self.time += 0.1;
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0));
        let input = egui::RawInput { screen_rect: Some(size), time: Some(self.time), events, ..Default::default() };
        let mut next = Next::Stay;
        let shapes = self.ctx.run(input, |ctx| next = self.screen.show(ctx)).shapes;
        self.drawn.clear();
        shapes.iter().for_each(|clipped| texts(&clipped.shape, clipped.clip_rect, &mut self.drawn));
        assert_eq!(legible::hard_to_read(&shapes), [""; 0]);
        self.cut.clear();
        shapes.iter().for_each(|clipped| cut_short(&clipped.shape, clipped.clip_rect, &mut self.cut));
        let mut covers = Vec::new();
        shapes.iter().for_each(|clipped| painted(&clipped.shape, clipped.clip_rect, &mut covers));
        let places = (0..150 * 100).map(|i| egui::pos2((i % 150) as f32 * 6.0 + 3.0, (i / 150) as f32 * 6.0 + 3.0));
        self.bare = places.into_iter().find(|&at| !covers.iter().any(|cover| cover.contains(at)));
        next
    }

    /// A key pressed and let go. [Claude Opus 5.6, 2026-12-24]
    pub fn key(&mut self, key: egui::Key) -> Next {
        let press = |pressed| egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() };
        let next = self.frame(vec![press(true), press(false)]);
        self.frame(Vec::new());
        next
    }

    /// Whether a text in the last frame holds these words. [Claude Opus 5.6, 2026-12-24]
    pub fn says(&self, words: &str) -> bool {
        self.drawn.iter().any(|(text, _, _)| text.contains(words))
    }

    /// A click on the first text that is exactly this. [Claude Opus 5.6, 2026-12-24]
    pub fn click(&mut self, words: &str) {
        let at = self.drawn.iter().find(|(text, at, clip)| text == words && clip.contains(at.center()));
        let pos = at.unwrap_or_else(|| panic!("{words} is not shown: {:?}", self.all())).1.center();
        let button =
            |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        self.frame(vec![egui::Event::PointerMoved(pos), button(true)]);
        self.frame(vec![button(false)]);
        self.frame(Vec::new());
    }

    /// Every text of the last frame. [Claude Opus 5.6, 2026-12-24]
    pub fn all(&self) -> Vec<&str> {
        self.drawn.iter().map(|(text, _, _)| text.as_str()).collect()
    }

    /// No text past the edge of the smallest window. [Claude Opus 5.6, 2026-12-24]
    pub fn fits(&self, page: &str) {
        for (words, at, _) in self.drawn.iter().filter(|(words, _, _)| !words.is_empty()) {
            assert!(at.right() <= 900.5 && at.left() >= -0.5, "{page}: {words:?} is past the edge: {at:?}");
        }
        // And none runs into another. [Claude Opus 5.6, 2026-12-23]
        let seen: Vec<_> = self.drawn.iter().map(|(words, at, clip)| (words, at.intersect(*clip).shrink(1.0))).collect();
        let seen: Vec<_> = seen.into_iter().filter(|(words, at)| !words.trim().is_empty() && at.is_positive()).collect();
        for (i, (one, at)) in seen.iter().enumerate() {
            for (other, there) in &seen[i + 1..] {
                assert!(!at.intersects(*there), "{page}: {one:?} at {at:?} and {other:?} at {there:?} lie on each other");
            }
        }
    }
}
