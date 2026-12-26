//! The window of a solve found in a video: the 3D cube playing it, a bar to move through it, what was measured

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cube_capture::{Image, Latest, VideoOptions, VideoReader};
use cube_decode::pipeline::VisionResult;
use cube_view::CubeView;
use eframe::egui;

use cube_decode::reconstruct::{PAUSE, Phase};

use crate::coach::{self, Lesson};
use crate::cubes::{self, Look};
use crate::learn_window::drawn;
use crate::map_window::cross_chart;
use crate::replay::{Change, Playback, Replay, Stage, finished_with, link, pauses, stages, stillness, written};
use crate::theme::{self, Chip};
use crate::window::{Next, Screen, Snapshot};

/// What the window shows besides the result itself
pub struct Shown {
    /// The video, shown next to the cube (None: the example, which has none)
    pub video: Option<PathBuf>,
    pub title: String,
    pub scramble: String,
    pub device: String,
    /// Milliseconds a frame took to read, when known
    pub ms_per_frame: Option<f64>,
    pub mirrored: bool,
    pub warning: Option<String>,
    pub result: VisionResult,
    /// Said at the foot in place of what was measured while reading, where there is no video
    pub about: String,
    pub snapshot: Snapshot,
}

/// Widest picture of the video shown
const PICTURE: u32 = 640;

/// The video's frames for the window, in a thread of its own: it keeps to the replay's clock (the time wanted,
/// ms), reading on while the clock moves forward and starting again from there when it jumps
fn pictures(video: PathBuf, wanted: Arc<Mutex<f64>>, out: Latest<Image>, stop: Arc<AtomicBool>, ctx: egui::Context) {
    let mut reader: Option<VideoReader> = None;
    // The time of the last frame read, and whether the video ended there
    let (mut at, mut ended) = (f64::NEG_INFINITY, false);
    while !stop.load(Ordering::Relaxed) {
        let target = *wanted.lock().unwrap();
        // Behind the last frame, or far ahead of it: read again from there (a little before, to show a frame at once)
        if reader.is_none() || target < at - 60.0 || target > at + 1500.0 {
            let options = VideoOptions { max_width: Some(PICTURE), start: (target - 40.0).max(0.0) / 1000.0, ..VideoOptions::default() };
            match VideoReader::open(&video, &options) {
                Ok(opened) => reader = Some(opened),
                Err(e) => return out.fail(format!("{e:#}")),
            }
            (at, ended) = (target - 41.0, false);
        }
        if ended || at >= target {
            std::thread::sleep(Duration::from_millis(4));
            continue;
        }
        match reader.as_mut().unwrap().next_image() {
            Ok(Some(image)) => {
                at = image.t;
                // The frames on the way to the time wanted are not shown
                if image.t >= target - 45.0 {
                    out.put(image);
                    ctx.request_repaint();
                }
            }
            // The end of the video, or a start past it: the last picture stays
            Ok(None) | Err(_) => ended = true,
        }
    }
}

/// The speeds offered, slowest first (1: as filmed)
const SPEEDS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];

/// The speed one step faster or slower than `speed` among those offered; the last one stays. [Claude Opus 5.6, 2026-12-22]
fn next_speed(speed: f64, faster: bool) -> f64 {
    let found = if faster { SPEEDS.iter().find(|&&s| s > speed) } else { SPEEDS.iter().rev().find(|&&s| s < speed) };
    found.copied().unwrap_or(speed)
}

/// What the keys do, as told on the screen. Why there: the arrows were told only by buttons' tooltips. Why their names:
/// the window's fonts have no arrows, which were drawn as empty boxes. [Claude Opus 5.6, 2026-12-22]
const KEYS: [(&str, &str); 5] =
    [("Space", "play"), ("Left Right", "a move"), ("Up Down", "speed"), ("Home End", "the ends"), ("Esc", "leave")];

/// The colour a stage is drawn in: the cross white as most cubers make it, the pairs green, the last layer's
/// two steps yellow then orange
fn stage_colour(phase: Phase) -> egui::Color32 {
    match phase {
        Phase::Cross => theme::WHITE,
        Phase::F2l1 | Phase::F2l2 | Phase::F2l3 | Phase::F2l4 => theme::GREEN,
        Phase::Oll => theme::YELLOW,
        Phase::Pll => theme::ORANGE,
    }
}

/// The solve as a bar: its stages one after the other in their colours, a mark at each turn, a line at the
/// time shown. The time asked for by a click or a drag.
fn timeline(ui: &mut egui::Ui, stages: &[Stage], turns: &[f64], (from, to): (f64, f64), clock: f64) -> Option<f64> {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 46.0), egui::Sense::click_and_drag());
    let bar = egui::Rect::from_min_max(rect.min + egui::vec2(0.0, 4.0), egui::pos2(rect.right(), rect.top() + 26.0));
    let x_of = |t: f64| bar.left() + ((t - from) / (to - from).max(1.0)).clamp(0.0, 1.0) as f32 * bar.width();
    let painter = ui.painter_at(rect);
    painter.rect_filled(bar, 6.0, theme::RAISED);
    for stage in stages {
        let (left, right) = (x_of(stage.from) + 1.0, x_of(stage.to) - 1.0);
        if right <= left {
            continue;
        }
        let colour = stage_colour(stage.phase);
        let whole = egui::Rect::from_min_max(egui::pos2(left, bar.top()), egui::pos2(right, bar.bottom()));
        painter.rect_filled(whole, 4.0, colour.gamma_multiply(0.32));
        let reached = x_of(clock).min(right);
        if reached > left {
            painter.rect_filled(egui::Rect::from_min_max(whole.min, egui::pos2(reached, bar.bottom())), 4.0, colour);
        }
        let now = clock >= stage.from && clock < stage.to;
        let name = painter.layout_no_wrap(
            stage.name().to_owned(),
            egui::FontId::new(12.5, theme::medium()),
            if now { theme::TEXT } else { theme::FAINT },
        );
        if name.size().x + 4.0 <= right - left {
            painter.galley(egui::pos2(left + 2.0, bar.bottom() + 3.0), name, theme::FAINT);
        }
    }
    for &t in turns {
        let x = x_of(t);
        painter.line_segment(
            [egui::pos2(x, bar.bottom() - 6.0), egui::pos2(x, bar.bottom())],
            egui::Stroke::new(1.0_f32, theme::PLASTIC.gamma_multiply(0.7)),
        );
    }
    // The pauses, as a pale line along the top. [Claude Opus 5.6, 2026-12-23]
    let pauses = pauses(turns);
    for &(start, end) in &pauses {
        let still = egui::Rect::from_min_max(egui::pos2(x_of(start) + 1.0, bar.top()), egui::pos2(x_of(end) - 1.0, bar.top() + 4.0));
        painter.rect_filled(still, 2.0, theme::TEXT.gamma_multiply(0.8));
    }
    let x = x_of(clock);
    painter.line_segment(
        [egui::pos2(x, bar.top() - 4.0), egui::pos2(x, bar.bottom() + 4.0)],
        egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
    );
    let time_at = |x: f32| from + f64::from(((x - bar.left()) / bar.width()).clamp(0.0, 1.0)) * (to - from);
    let asked = (response.clicked() || response.dragged()).then(|| response.interact_pointer_pos()).flatten().map(|at| time_at(at.x));
    if let Some(at) = response.hover_pos() {
        let t = time_at(at.x);
        if let Some(stage) = stages.iter().find(|stage| t >= stage.from && t < stage.to) {
            let still = pauses.iter().find(|(start, end)| t >= *start && t < *end);
            let still = still.map_or(String::new(), |(start, end)| format!("\nPaused here for {:.2} s", (end - start) / 1000.0));
            response.on_hover_text_at_pointer(format!(
                "{}: {:.2} s, {} moves{still}",
                stage.name(),
                (stage.to - stage.from) / 1000.0,
                stage.moves
            ));
        }
    }
    asked
}

/// What the solve can teach: its cross next to the shortest one, and the cases it met with a way to solve each. [Claude Opus 5.6, 2026-12-23]
fn teach(ui: &mut egui::Ui, lesson: &Lesson) {
    if lesson.cross.is_none() && lesson.met.is_empty() {
        return;
    }
    ui.add_space(10.0);
    ui.label(theme::title("How to improve this solve"));
    if let Some(found) = &lesson.cross {
        ui.add(egui::Label::new(theme::muted(coach::cross_words(found))).wrap());
        if found.made.len() > found.best.len() {
            cross_chart(ui, found, 96.0);
            ui.add(egui::Label::new(theme::faint("Turns left until the cross is done. The green line is the shortest solution")).wrap());
        }
    }
    for met in &lesson.met {
        ui.horizontal_top(|ui| {
            let colours = drawn(met.set, &met.case.cube());
            if met.set.open.is_none() {
                cube_view::top(ui, 62.0, &colours, egui::Sense::hover());
            } else {
                cube_view::still(ui, 62.0, &colours, egui::Sense::hover());
            }
            ui.vertical(|ui| {
                ui.add(egui::Label::new(theme::muted(met.words())).wrap());
                ui.add(egui::Label::new(egui::RichText::new(&met.case.algs[0]).monospace().size(13.0)).wrap());
            });
        });
    }
}

pub struct ReplayScreen {
    shown: Shown,
    /// The time of the video the picture should show, its frames as they come, the one on screen
    wanted: Arc<Mutex<f64>>,
    frames: Latest<Image>,
    picture: Option<egui::TextureHandle>,
    stop: Arc<AtomicBool>,
    replay: Replay,
    stages: Vec<Stage>,
    /// What the solve can teach
    lesson: Lesson,
    cube: CubeView,
    look: Arc<Look>,
    /// Where the replay stands
    play: Playback,
    last: Option<f64>,
    /// When the solve was last copied, in the window's clock: said for a moment
    copied: Option<f64>,
    /// The turn the list of moves was last brought to, and the room the list had then
    in_view: (usize, egui::Vec2),
}

impl ReplayScreen {
    pub fn new(shown: Shown, look: Arc<Look>, ctx: &egui::Context) -> Self {
        let replay = Replay::new(&shown.scramble, &shown.result);
        let cube = CubeView::new(replay.cube_at(0));
        let clock = replay.span().0;
        let (wanted, frames, stop) = (Arc::new(Mutex::new(clock)), Latest::new(), Arc::new(AtomicBool::new(false)));
        if let Some(video) = shown.video.clone() {
            let (wanted, frames, stop, ctx) = (wanted.clone(), frames.clone(), stop.clone(), ctx.clone());
            std::thread::spawn(move || pictures(video, wanted, frames, stop, ctx));
        }
        let stages = stages(&shown.result.reconstruction);
        let lesson = coach::lesson(&replay, &shown.result);
        ReplayScreen {
            shown,
            wanted,
            frames,
            picture: None,
            stop,
            play: Playback::new(&replay),
            replay,
            stages,
            lesson,
            cube,
            look,
            last: None,
            copied: None,
            in_view: (0, egui::Vec2::ZERO),
        }
    }

    /// The cube does what the playback's move asks
    fn follow(&mut self, change: Change) {
        match change {
            Change::Nothing => {}
            Change::Play(turns) => self.replay.turns[turns].iter().for_each(|t| self.cube.play(t)),
            Change::Set(made) => self.cube.set(self.replay.cube_at(made)),
        }
    }

    /// The cube set to a time at once
    fn seek(&mut self, clock: f64) {
        let change = self.play.seek(&self.replay, clock);
        self.follow(change);
    }

    /// One move forward (played) or back (at once)
    fn step(&mut self, forward: bool) {
        let change = self.play.step(&self.replay, forward);
        self.follow(change);
    }

    fn tick(&mut self, now: f64) {
        let elapsed = self.last.map_or(0.0, |last| now - last);
        self.last = Some(now);
        let change = self.play.tick(&self.replay, elapsed);
        self.follow(change);
    }
}

impl Screen for ReplayScreen {
    fn leave(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    fn show(&mut self, ctx: &egui::Context) -> Next {
        self.shown.snapshot.tick(ctx);
        let now = ctx.input(|i| i.time);
        self.tick(now);
        self.cube.held = if self.look.spin() { self.replay.orientation(self.play.clock) } else { self.replay.still() };
        *self.wanted.lock().unwrap() = self.play.clock;
        if let Some(image) = self.frames.take() {
            let picture = egui::ColorImage::from_rgba_unmultiplied([image.width, image.height], &image.data);
            match &mut self.picture {
                Some(texture) => texture.set(picture, egui::TextureOptions::LINEAR),
                None => self.picture = Some(ctx.load_texture("video", picture, egui::TextureOptions::LINEAR)),
            }
        }
        if self.play.playing {
            ctx.request_repaint();
        }
        let (space, left, right, escape) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::Escape),
            )
        });
        if left || right {
            self.step(right);
        }
        let solve_start = self.shown.result.reconstruction.start;
        let (from, to) = self.replay.span();
        let (up, down, first, last) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::ArrowDown),
                i.key_pressed(egui::Key::Home),
                i.key_pressed(egui::Key::End),
            )
        });
        if up || down {
            self.play.speed = next_speed(self.play.speed, up);
        }
        if first || last {
            self.seek(if first { from } else { to });
        }

        let title = self.shown.title.clone();
        let name = if self.shown.video.is_some() { "Video" } else { "Replay" };
        let home = theme::top_bar(ctx, name, theme::VIDEO, |ui| {
            let why_not = (!self.replay.follows()).then_some("This solve has no information on how the cube was held");
            self.look.controls(ui, why_not);
            ui.add(egui::Label::new(theme::faint(title)).truncate());
        });
        let facts = if self.shown.video.is_some() {
            vec![
                crate::solve::models_line(&self.shown.device, self.shown.ms_per_frame),
                format!("Frames read: {} of {}", self.shown.result.read_frames, self.shown.result.frames),
                format!("Stickers that match the moves: {:.1} %", self.shown.result.agreement * 100.0),
                if self.shown.mirrored { "The video is mirrored".to_owned() } else { String::new() },
            ]
        } else {
            vec![self.shown.about.clone()]
        };
        theme::foot(ctx, &facts);

        let bar = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left: 18, right: 18, top: 2, bottom: 6 });
        egui::TopBottomPanel::bottom("bar").frame(bar).show_separator_line(false).show(ctx, |ui| {
            if let Some(clock) = timeline(ui, &self.stages, &self.replay.times, (from, to), self.play.clock) {
                self.seek(clock);
            }
            ui.horizontal(|ui| {
                let restart = !self.play.playing && self.play.clock >= to;
                let label = if self.play.playing {
                    "Pause"
                } else if restart {
                    "Play again"
                } else {
                    "Play"
                };
                if theme::primary(ui, true, label, theme::VIDEO).on_hover_text("Space").clicked() || space {
                    if restart {
                        self.seek(from);
                    }
                    self.play.playing = !self.play.playing;
                }
                if ui.button("Previous move").on_hover_text("Left arrow").clicked() {
                    self.step(false);
                }
                if ui.button("Next move").on_hover_text("Right arrow").clicked() {
                    self.step(true);
                }
                ui.add_space(8.0);
                ui.label(theme::faint("Speed"));
                for speed in SPEEDS {
                    if ui.selectable_label(self.play.speed == speed, format!("×{speed}")).clicked() {
                        self.play.speed = speed;
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let all = self.shown.result.reconstruction.time / 1000.0;
                    let at = ((self.play.clock - solve_start).max(0.0) / 1000.0).min(all);
                    ui.label(theme::muted(format!("of {all:.2} s")));
                    ui.label(theme::strong(format!("{at:.2}"), 18.0));
                });
            });
        });

        let mut stage_asked = None;
        let side = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left: 6, right: 18, top: 4, bottom: 4 });
        egui::SidePanel::right("facts")
            .frame(side)
            .show_separator_line(false)
            .resizable(false)
            .exact_width((ctx.screen_rect().width() * 0.36).clamp(340.0, 520.0))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let r = &self.shown.result;
                    let rec = &r.reconstruction;
                    ui.horizontal(|ui| {
                        ui.label(theme::strong(format!("{:.2}", rec.time / 1000.0), 34.0));
                        ui.label(theme::muted("seconds"));
                    });
                    ui.label(theme::muted(format!("{} moves, {:.2} turns a second", rec.moves, rec.tps)));
                    ui.label(theme::muted(stillness(rec)))
                        .on_hover_text("Pauses of half a second or more. They're the pale lines on the bar below");
                    if let Some(warning) = &self.shown.warning {
                        theme::banner(ui, theme::WARNING, "Some moves are missing", |ui| {
                            ui.add(egui::Label::new(warning.as_str()).wrap());
                        });
                    }
                    ui.add_space(6.0);
                    let mut go = None;
                    theme::card(ui, None, |ui| {
                        ui.set_width(ui.available_width());
                        egui::Grid::new("stages").num_columns(4).spacing([14.0, 8.0]).show(ui, |ui| {
                            for (i, (stage, split)) in self.stages.iter().zip(&rec.splits).enumerate() {
                                let now = self.play.clock >= stage.from && self.play.clock < stage.to;
                                ui.horizontal(|ui| {
                                    let (sticker, _) = ui.allocate_exact_size(egui::Vec2::splat(10.0), egui::Sense::hover());
                                    ui.painter().rect_filled(sticker, 3.0, stage_colour(stage.phase));
                                    let name = egui::RichText::new(stage.name()).color(if now { theme::TEXT } else { theme::MUTED });
                                    if ui
                                        .add(egui::Label::new(name).sense(egui::Sense::click()))
                                        .on_hover_text("Go to this stage")
                                        .clicked()
                                    {
                                        go = Some(stage.from);
                                    }
                                });
                                if let Some(before) = finished_with(&self.stages, i) {
                                    ui.label(theme::faint("with"));
                                    ui.label(theme::faint(before.name())).on_hover_text("It was already solved when that step ended");
                                    ui.end_row();
                                    continue;
                                }
                                ui.label(format!("{:.2} s", split.duration / 1000.0));
                                // Never cut: a column of a grid starts narrow, and "moves" was broken in two. [Claude Opus 5.6, 2026-12-23]
                                let moves = egui::Label::new(theme::muted(format!("{} moves", split.moves))).extend();
                                if stage.still < PAUSE {
                                    ui.add(moves);
                                } else {
                                    ui.vertical(|ui| {
                                        ui.spacing_mut().item_spacing.y = 1.0;
                                        ui.add(moves);
                                        let still = theme::faint(format!("{:.2} s pause", stage.still / 1000.0));
                                        ui.add(egui::Label::new(still).extend())
                                            .on_hover_text("The pause before the first turn of this step");
                                    });
                                }
                                ui.add(egui::Label::new(theme::faint(split.alg.as_str())).wrap());
                                ui.end_row();
                            }
                        });
                    });
                    stage_asked = go;
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Copy the solve").on_hover_text("Copy the scramble and the moves as text").clicked() {
                            ctx.copy_text(written(&self.shown.scramble, rec));
                            self.copied = Some(now);
                        }
                        // To show the solve to someone without the video. [Claude Opus 5.6, 2026-12-23]
                        if ui.button("Copy a link").on_hover_text("Copy a link that plays this solve on the Twizzle website").clicked() {
                            ctx.copy_text(link(&r.hold, &self.shown.scramble, rec));
                            self.copied = Some(now);
                        }
                        if self.copied.is_some_and(|at| now - at < 2.0) {
                            ui.label(egui::RichText::new("Copied").color(theme::GOOD));
                            ctx.request_repaint();
                        }
                    });
                    ui.add_space(6.0);
                    ui.label(theme::faint("Scramble"));
                    ui.add(egui::Label::new(theme::muted(self.shown.scramble.as_str())).wrap());
                    ui.add_space(6.0);
                    if let Some(orientation) = &r.orientation {
                        ui.label(theme::faint(format!("Rotations of the whole cube: {}", orientation.rotations)));
                    }
                    let (wide, slices) = self.replay.written.iter().flatten().fold((0, 0), |(wide, slices), t| {
                        (
                            wide + (t.contains('w') || t.starts_with(|c: char| c.is_ascii_lowercase() && !"xyz".contains(c))) as usize,
                            slices + t.starts_with(['M', 'E', 'S']) as usize,
                        )
                    });
                    ui.label(theme::faint(format!("Wide moves: {wide}; slices: {slices}")));
                    if !r.gaps.is_empty() {
                        let at: Vec<String> = r.gaps.iter().map(|g| format!("{:.1} s", g / 1000.0)).collect();
                        ui.label(theme::faint(format!("Some turns may be missing around {}", at.join(", "))));
                    }
                    teach(ui, &self.lesson);
                });
            });

        if let Some(clock) = stage_asked {
            self.seek(clock);
        }
        let centre = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left: 18, right: 12, top: 4, bottom: 4 });
        egui::CentralPanel::default().frame(centre).show(ctx, |ui| {
            // Under the moves, always in view: at the foot of the facts, all but the first were out of it. Two rows where
            // one is too narrow. [Claude Opus 5.6, 2026-12-22]
            egui::TopBottomPanel::bottom("keys").frame(egui::Frame::new()).show_separator_line(false).show_inside(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                let in_a_row = if ui.available_width() < 640.0 { 3 } else { KEYS.len() };
                for row in KEYS.chunks(in_a_row) {
                    ui.horizontal(|ui| row.iter().for_each(|(name, does)| theme::key(ui, name, does)));
                }
            });
            // The video and the cube side by side, the same height, in the middle together. [Claude Opus 5.6, 2026-12-23]
            let height = (ui.available_height() * 0.6).min(ui.available_width() * 0.5);
            let (second, still) = (self.look.second(), self.replay.still());
            ui.horizontal(|ui| {
                if let Some(picture) = &self.picture {
                    let size = picture.size_vec2();
                    // Two cubes take what a wide picture leaves, and at least 40 % of the width. [Claude Opus 5.6, 2026-12-23]
                    let cubes = if second == cubes::Second::None { height } else { height.max(ui.available_width() * 0.4) };
                    let scale = (height / size.y).min((ui.available_width() - cubes) / size.x).max(0.05);
                    let left = ui.available_width() - size.x * scale - ui.spacing().item_spacing.x;
                    let cubes = if second == cubes::Second::None { height } else { left.min(height * 2.0) };
                    let both = size.x * scale + ui.spacing().item_spacing.x + cubes;
                    ui.add_space(((ui.available_width() - both) / 2.0).max(0.0));
                    ui.add(egui::Image::new(egui::load::SizedTexture::new(picture.id(), size * scale)).corner_radius(10.0));
                } else if let Some(error) = self.frames.error() {
                    ui.add_sized(
                        [ui.available_width() - height, height],
                        egui::Label::new(theme::muted(format!("Can't show the video. {error}"))).wrap(),
                    );
                }
                let two = second != cubes::Second::None;
                let width = if self.shown.video.is_none() || two { ui.available_width() } else { height.min(ui.available_width()) };
                cubes::show(ui, &mut self.cube, egui::vec2(width, height), second, &still);
            });
            ui.add_space(4.0);
            let mut go = None;
            let room = ui.available_size();
            // However little room is left, no more than that: egui's least height ran over the keys. [Claude Opus 5.6, 2026-12-23]
            egui::ScrollArea::vertical().min_scrolled_height(0.0).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    for (i, moves) in self.replay.written.iter().enumerate() {
                        let kind = match i + 1 {
                            n if n == self.play.made => Chip::Now,
                            n if n < self.play.made => Chip::Done,
                            _ => Chip::Ahead,
                        };
                        for token in moves {
                            let chip = theme::chip(ui, token, kind);
                            // The list follows the replay: in a small window the move being made was out of view.
                            // Only as it changes, or the window does, so the list can still be scrolled by hand. [Claude Opus 5.6, 2026-12-23]
                            if i + 1 == self.play.made && self.in_view != (self.play.made, room) {
                                chip.scroll_to_me(None);
                                self.in_view = (self.play.made, room);
                            }
                            if chip.on_hover_text("Go to this move").clicked() {
                                go = Some(i + 1);
                            }
                        }
                    }
                });
            });
            if let Some(made) = go {
                self.play.playing = false;
                self.seek(self.replay.time_of(made));
            }
        });
        if home || escape { Next::Home } else { Next::Stay }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if the keys are told with signs the window's fonts lack: they were drawn as empty boxes. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_keys_can_be_drawn() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |_| {});
        let drawn = |text: &str| ctx.fonts(|fonts| fonts.has_glyphs(&egui::FontId::new(12.5, theme::medium()), text));
        for (name, does) in KEYS {
            assert!(drawn(name) && drawn(does), "{name}: {does}");
        }
        assert!(!drawn("←"), "the fonts have arrows now: they could be used");
    }

    /// Breaks if the keys skip a speed or go past the fastest or the slowest. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_speed_goes_one_step_at_a_time() {
        let steps = |from: f64, faster| std::iter::successors(Some(from), |&s| Some(next_speed(s, faster))).take(5).collect::<Vec<_>>();
        assert_eq!(steps(0.25, true), [0.25, 0.5, 1.0, 2.0, 2.0]);
        assert_eq!(steps(2.0, false), [2.0, 1.0, 0.5, 0.25, 0.25]);
    }

    /// Breaks if the up arrow does not play faster, or the down arrow slower. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn the_arrows_change_the_speed() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = ReplayScreen::new(crate::example::shown(), Arc::default(), &ctx);
        let mut press = |key| {
            let event = egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
            let _ = ctx.run(egui::RawInput { events: vec![event], ..Default::default() }, |ctx| assert_eq!(screen.show(ctx), Next::Stay));
            screen.play.speed
        };
        assert_eq!([egui::Key::ArrowUp, egui::Key::ArrowDown, egui::Key::ArrowDown].map(&mut press), [2.0, 1.0, 0.5]);
    }

    /// Breaks if, beside a tall video, the cubes hang lower than it or the moves run over the names of the keys, as they did
    /// in the smallest window; or if the moves do so in a window made smaller still. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_tall_video_leaves_room_for_the_moves() {
        fn texts(shape: &egui::Shape, clip: egui::Rect, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) => out.push((text.galley.text().to_owned(), text.visual_bounding_rect().intersect(clip))),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| texts(shape, clip, out)),
                _ => {}
            }
        }
        let ctx = egui::Context::default();
        theme::install(&ctx);
        for (size, second) in [
            (egui::vec2(900.0, 600.0), cubes::Second::Behind),
            (egui::vec2(1240.0, 780.0), cubes::Second::Behind),
            (egui::vec2(900.0, 420.0), cubes::Second::None),
        ] {
            let mut screen = ReplayScreen::new(crate::example::shown(), Arc::new(cubes::Look::new(true, second)), &ctx);
            let picture = egui::ColorImage::filled([108, 192], egui::Color32::GRAY);
            screen.picture = Some(ctx.load_texture("a tall video", picture, Default::default()));
            let mut out = Vec::new();
            for _ in 0..3 {
                let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)), ..Default::default() };
                let shapes = ctx.run(input, |ctx| assert_eq!(screen.show(ctx), Next::Stay)).shapes;
                out.clear();
                shapes.iter().for_each(|clipped| texts(&clipped.shape, clipped.clip_rect, &mut out));
                assert_eq!(crate::legible::hard_to_read(&shapes), [""; 0]);
            }
            let at = |name: &str| out.iter().find(|(text, _)| text == name).unwrap_or_else(|| panic!("no {name}: {out:?}")).1;
            let keys = at("Space").top();
            // The first moves of the example, left of the facts
            for (text, seen) in out.iter().filter(|(text, seen)| ["z2", "D2", "L", "R2"].contains(&text.as_str()) && seen.is_positive()) {
                assert!(seen.bottom() <= keys, "{size}: {text} at {seen:?} is over the keys at {keys}");
            }
            if second == cubes::Second::Behind {
                assert!(at("Front").bottom() < size.y * 0.55, "{size}: the cubes hang low, {:?}", at("Front"));
            }
        }
    }
}
