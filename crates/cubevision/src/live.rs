//! The live mode: the camera read frame after frame in a thread of its own (ChronoCube's `liveWorker.ts`,
//! without a scramble to follow), the moves written with a delay, the 3D cube playing them.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use cube_capture::{Camera, CameraRequest, Image, VideoOptions, VideoReader};
use cube_core::Cube;
use cube_decode::kind::Kind;
use cube_decode::orientation::{IDENTITY, Mat3};
use cube_decode::reading::State;
use cube_decode::spin::Spin;
use cube_decode::state::{MOVES, apply_move};
use cube_decode::watch::Watch;
use cube_infer::device::Device;
use cube_infer::follow::{BoxTracker, CubeFollower, Detector};
use cube_infer::geometry::square_crop;
use cube_infer::models::Models;
use cube_infer::output::{Reader, TURNING, readings_from_output};
use cube_infer::relative::Middles;
use cube_infer::{BoxF, Frame};
use cube_view::CubeView;
use cube_view::geometry::ANY;
use eframe::egui;

use crate::colours::COLOURS;
use crate::cubes::{self, Glide, Look};
use crate::finished::Finished;
use crate::guide::Guide;
use crate::lamp::{self, Lamp, Stage};
use crate::pace::{self, Pace, Sight};
use crate::rest::Rest;
use crate::saving::Saver;
use crate::theme::{self, Chip};
use crate::timer::{self, Phase, Timer};
use crate::window::{Next, Screen, Snapshot};

/// Where the frames come from
#[derive(Clone, Debug)]
pub enum Source {
    Camera(CameraRequest),
    /// A video played at its own pace, as a camera would show it: to try the live mode without one
    Video(PathBuf),
}

pub struct LiveOptions {
    pub source: Source,
    pub models: PathBuf,
    pub device: Option<Device>,
    /// The camera shown as a mirror; the screen's button changes it
    pub mirror: Arc<AtomicBool>,
    /// Stickers compared with each other in a strongly coloured light; a switch under "Colours". [Claude Opus 5.6, 2026-12-26]
    pub compare: Arc<AtomicBool>,
    /// Whether the cube on screen turns as the one filmed, and the second one
    pub look: Arc<Look>,
    /// The scramble the cube starts from, held white on top and green in front (None: solved)
    pub start: Option<String>,
    /// Where it is kept how to solve, and which cube is followed; None: nowhere. [Claude Opus 5.6, 2026-12-24]
    pub choices: Option<PathBuf>,
    /// Where finished solves go; None: they are not kept
    pub saver: Option<Saver>,
    /// Where the light learnt is kept; None: nowhere. [Claude Opus 5.6, 2026-12-26]
    pub light: Option<PathBuf>,
    pub snapshot: Snapshot,
}

/// How well what the camera reads fits the cube followed, smoothed over the frames read. Whether the two still match is
/// told by `Watch`, which looks at each side by itself. [Claude Opus 5.6, 2026-12-24]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Agreement {
    level: Option<f64>,
}

impl Agreement {
    /// One frame: the share of its stickers that fit (None: none read)
    pub fn update(&mut self, fit: Option<f64>) {
        let Some(fit) = fit else { return };
        self.level = Some(self.level.map_or(fit, |level| level + (fit - level) * 0.05));
    }

    pub fn level(&self) -> Option<f64> {
        self.level
    }

    pub fn reset(&mut self) {
        *self = Agreement::default();
    }
}

/// The moves written once the last one is taken back, and the cube's state then; None: none to take back
pub fn take_back(start: &State, written: &[usize]) -> Option<(Vec<usize>, State)> {
    let kept = written.split_last()?.1.to_vec();
    let state = kept.iter().fold(*start, |state, &m| apply_move(&state, m));
    Some((kept, state))
}

/// Frames the cube's place in the picture is kept without seeing it: most of a second. Why longer than the videos' 8: a hand
/// passes in front of a cube held to a camera, and what is misread there meanwhile no longer does harm (see
/// `cube_decode::scan`). [Claude Opus 5.6, 2026-12-24]
pub const REMEMBER: u32 = 24;

/// Widest picture of the camera handed to the window
const PREVIEW: usize = 640;

/// What the reading thread shows the window
#[derive(Default)]
struct Shared {
    /// What is going on before frames come: "loading the models…"
    status: String,
    error: Option<String>,
    /// The latest frame, shrunk (RGBA), taken by the window when it draws
    preview: Option<(Vec<u8>, usize, usize)>,
    /// The reader's square in that frame, as shares of its width and height
    boxed: Option<[f32; 4]>,
    /// Faces read in that frame
    faces: usize,
    turning: bool,
    /// How the cube is held, once known; whether the reader tells it at all (None: no cube read yet)
    held: Option<Mat3>,
    tells_hold: Option<bool>,
    confirmed: Vec<usize>,
    pending: Vec<usize>,
    /// Frames read a second, and the time one takes (ms), smoothed
    fps: f32,
    read_ms: f32,
    /// Since when the cube is in sight without a face read
    unread_since: Option<Instant>,
    /// Share of the stickers read that fit the cube followed, smoothed
    fit: Option<f64>,
    /// Whether the cube followed is the one filmed; while it is not, the sides seen and their stickers
    known: bool,
    sides: usize,
    /// The colours of the middles of the sides not seen yet. [Claude Opus 5.6, 2026-12-26]
    unseen: Vec<u8>,
    colours: Option<State>,
    /// The cube the moves are counted from, once worked out from its sides, and how many times that was done
    start: Option<State>,
    found: usize,
    source: String,
    device: String,
    note: Option<String>,
    dropped: u64,
    /// The lesson in the cube's colours, while there is one, and whether a light learnt is taken out. [Claude Opus 5.6, 2026-12-26]
    lesson: Option<Stage>,
    corrected: bool,
    /// Whether stickers are being compared with each other: the light asks for it. [Claude Opus 5.6, 2026-12-26]
    compared: bool,
    /// The camera is off because nobody can see the window. [Claude Opus 5.6, 2026-12-26]
    paused: bool,
    /// Where the solve under the timer is, while the timer is on. [Claude Opus 5.6, 2026-12-26]
    timed: Option<Phase>,
}

impl Shared {
    /// The cube and its moves forgotten, for a new start. [Claude Opus 5.6, 2026-12-24]
    fn forget(&mut self) {
        self.confirmed.clear();
        self.pending.clear();
        self.unseen.clear();
        (self.known, self.sides, self.colours, self.start, self.held, self.fit) = (false, 0, None, None, None, None);
    }
}

pub(crate) struct Frames {
    camera: Option<Camera>,
    video: Option<(VideoReader, Instant)>,
}

impl Frames {
    pub(crate) fn open(source: &Source) -> Result<(Frames, String)> {
        match source {
            Source::Camera(request) => {
                let camera = Camera::open(request)?;
                let f = camera.format();
                let name = format!("{} {}×{} at {} fps", f.name, f.width, f.height, f.fps);
                Ok((Frames { camera: Some(camera), video: None }, name))
            }
            Source::Video(path) => {
                let video = VideoReader::open(path, &VideoOptions::default())?;
                let name =
                    format!("{} {}×{}", path.file_name().unwrap_or_default().to_string_lossy(), video.info().width, video.info().height);
                Ok((Frames { camera: None, video: Some((video, Instant::now())) }, name))
            }
        }
    }

    /// The next frame to read: the camera's latest, or the video's next one when its time has come.
    /// None: none yet (or the video is over).
    pub(crate) fn next(&mut self) -> Result<Option<Image>> {
        if let Some(camera) = &self.camera {
            return camera.wait(Duration::from_millis(200));
        }
        let Some((video, started)) = &mut self.video else { return Ok(None) };
        match video.next_image()? {
            Some(image) => {
                let due = *started + Duration::from_secs_f64(image.t.max(0.0) / 1000.0);
                std::thread::sleep(due.saturating_duration_since(Instant::now()));
                Ok(Some(image))
            }
            None => {
                std::thread::sleep(Duration::from_millis(200));
                Ok(None)
            }
        }
    }

    /// What: one in so many of a camera's pictures from now on; a video is played as it was filmed. [Claude Opus 5.6, 2026-12-26]
    fn one_in(&self, share: u32) {
        if let Some(camera) = &self.camera {
            camera.one_in(share);
        }
    }

    /// Pictures a second, as the source says; a camera's usual 30 where it says none
    fn fps(&self) -> f64 {
        let told =
            self.camera.as_ref().map(|camera| f64::from(camera.format().fps)).or(self.video.as_ref().map(|(video, _)| video.info().fps));
        told.filter(|fps| *fps >= 1.0).unwrap_or(30.0)
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.camera.as_ref().map_or(0, Camera::dropped)
    }
}

/// The frame shrunk for the window: one pixel in so many, flipped left to right when `mirror` (a camera facing
/// its user is watched as a mirror)
pub(crate) fn preview(image: &Image, mirror: bool) -> (Vec<u8>, usize, usize) {
    let step = image.width.div_ceil(PREVIEW).max(1);
    let (width, height) = (image.width / step, image.height / step);
    let mut out = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let from = if mirror { width - 1 - x } else { x };
            let i = (y * step * image.width + from * step) * 4;
            out.extend_from_slice(&image.data[i..i + 4]);
        }
    }
    (out, width, height)
}

/// Where a box of the frame is in the picture shown, as shares of its width and height
fn in_picture(boxed: &BoxF, image: &Image, mirror: bool) -> [f32; 4] {
    let (w, h) = (image.width as f64, image.height as f64);
    let x = if mirror { 1.0 - (boxed.x + boxed.w) / w } else { boxed.x / w };
    [x as f32, (boxed.y / h) as f32, (boxed.w / w) as f32, (boxed.h / h) as f32]
}

/// What a cube shows whose pieces are of this kind, in the kind's colour numbers. [Claude Opus 5.6, 2026-12-24]
fn shown_by(kind: &Kind, cube: &Cube) -> State {
    cube.stickers().map(|sticker| kind.look[sticker as usize])
}

/// What the window asks of the reading thread
#[derive(Default)]
struct Asked {
    reset: AtomicBool,
    undo: AtomicBool,
    stop: AtomicBool,
    /// Nobody can see the window: it is minimized, or others cover it whole
    hidden: AtomicBool,
    lamp: Mutex<Vec<lamp::Ask>>,
    /// A scramble for the timer; `Some(None)`: it is switched off. [Claude Opus 5.6, 2026-12-26]
    timer: Mutex<Option<Option<timer::Path>>>,
}

/// How long the window is hidden, and the cube not turned, before the camera is let go. Why not at once: a solve goes on with a
/// timer over the window, and one looks at another window for a moment. [Claude Opus 5.6, 2026-12-26]
const UNWATCHED: Duration = Duration::from_secs(30);

/// Since when nobody has needed the camera. [Claude Opus 5.6, 2026-12-26]
#[derive(Default)]
struct Unwatched {
    since: Option<Instant>,
    turns: usize,
}

impl Unwatched {
    /// Whether the camera can be let go, `now` that the window is `hidden` or not and so many turns were seen
    fn long(&mut self, hidden: bool, turns: usize, now: Instant) -> bool {
        if !hidden || turns != self.turns {
            (self.since, self.turns) = (None, turns);
        }
        hidden && now.duration_since(*self.since.get_or_insert(now)) >= UNWATCHED
    }
}

fn reading(options: &LiveOptions, kind: &Arc<Kind>, shared: &Mutex<Shared>, asked: &Asked, ctx: &egui::Context) -> Result<()> {
    let say = |status: &str| {
        shared.lock().unwrap().status = status.to_owned();
        ctx.request_repaint();
    };
    let start = match &options.start {
        Some(scramble) => {
            crate::colours::scramble(scramble).context("the scramble the cube starts from")?;
            shown_by(kind, &Cube::solved().apply(scramble))
        }
        None => kind.look,
    };
    say("Loading the models…");
    let models = Models::load(&options.models, options.device)?;
    {
        let mut shared = shared.lock().unwrap();
        shared.device = models.device.name().to_owned();
        shared.note = models.fallback.clone();
    }
    let Models { detector, mut reader, .. } = models;
    say("Opening the camera…");
    let (mut frames, name) = Frames::open(&options.source)?;
    shared.lock().unwrap().source = name;
    say("");
    // As the site's live mode: the detector looks at one frame in 3 while the reader reads the cube
    let margin = detector.crop_margin();
    let mut follower = CubeFollower::new(detector, 3).look_again();
    follower.boxes = BoxTracker::new(REMEMBER, 0.6);
    let mut watch = Watch::of(kind.clone(), start);
    let mut agreement = Agreement::default();
    let mut spin = Spin::default();
    let mut finished = Finished::default();
    // What need not be read again, and what need not be drawn again
    let (mut rest, mut view, mut in_sight) = (Rest::default(), Rest::default(), false);
    let (began, mut last) = (Instant::now(), Instant::now());
    let mut lamp = Lamp::new(options.light.clone());
    // What the middles look like: a cube with other middles can't be compared with the usual ones
    let (mut middles, mut comparing) = (Middles::default(), false);
    let mut unwatched = Unwatched::default();
    let mut paced = Pace::default();
    frames.one_in(pace::calm(frames.fps()));
    let mut timer: Option<Timer> = None;
    while !asked.stop.load(Ordering::Relaxed) {
        // Nobody watches: the camera is closed, its light goes out, and it opens again with the window. A mixed cube is then
        // worked out anew by itself if it was turned meanwhile. [Claude Opus 5.6, 2026-12-26]
        let turns = watch.written().len() + watch.pending().len();
        if frames.camera.is_some() && unwatched.long(asked.hidden.load(Ordering::Relaxed), turns, Instant::now()) {
            frames.camera = None;
            shared.lock().unwrap().paused = true;
            while asked.hidden.load(Ordering::Relaxed) && !asked.stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
            }
            if asked.stop.load(Ordering::Relaxed) {
                break;
            }
            frames = Frames::open(&options.source)?.0;
            frames.one_in(pace::calm(frames.fps()));
            shared.lock().unwrap().paused = false;
            follower.boxes.reset();
            (rest, view, last, unwatched) = (Rest::default(), Rest::default(), Instant::now(), Unwatched::default());
        }
        let Some(image) = frames.next()? else { continue };
        let taught = lamp.teaching();
        lamp.heed(&asked.lamp);
        if let Some(note) = lamp.note.take() {
            shared.lock().unwrap().note = Some(note);
        }
        let compare = options.compare.load(Ordering::Relaxed) && kind.is_usual();
        if taught != lamp.teaching() || compare != comparing {
            rest = Rest::default();
            middles.reset();
            comparing = compare;
        }
        if asked.reset.load(Ordering::Relaxed) {
            // Both under the lock: the window heeds nothing it is told until this is done (see `LiveScreen::show`).
            // [Claude Opus 5.6, 2026-12-24]
            let mut shared = shared.lock().unwrap();
            shared.forget();
            asked.reset.store(false, Ordering::Relaxed);
            drop(shared);
            watch.reset(start);
            agreement.reset();
            follower.boxes.reset();
            spin.reset();
            middles.reset();
            (rest, finished, timer) = (Rest::default(), Finished::default(), None);
        }
        if let Some(path) = asked.timer.lock().unwrap().take() {
            finished.expect(path.as_ref().map(|path| (path.scramble.clone(), *path.target())));
            timer = path.map(Timer::new);
        }
        if asked.undo.swap(false, Ordering::Relaxed)
            && let Some((fewer, state)) = take_back(watch.start(), &watch.written())
        {
            watch.rewrite(fewer, state);
            agreement.reset();
            rest = Rest::default();
        }
        let mirror = options.mirror.load(Ordering::Relaxed);
        let started = Instant::now();
        let frame = Frame { data: &image.data, width: image.width, height: image.height };
        // The cube did not move, no turn is waiting to be settled, and the cube is known or out of sight: not read again. Drawn
        // again only if something else in the picture moved. [Claude Opus 5.6, 2026-12-25]
        let settled = !lamp.teaching() && watch.pending().is_empty() && (watch.known() || !in_sight);
        if rest.skips(&frame, settled) {
            last = Instant::now();
            if !view.skips(&frame, true) {
                view.read(&frame, None);
                shared.lock().unwrap().preview = Some(preview(&image, mirror));
                ctx.request_repaint();
            }
            continue;
        }
        let boxed = follower.crop(&frame)?;
        in_sight = boxed.is_some();
        rest.read(&frame, boxed.as_ref());
        // The six sides shown in a lesson are no solve: they are not followed. [Claude Opus 5.6, 2026-12-26]
        if lamp.teaching() {
            frames.one_in(pace::calm(frames.fps()));
            let crop = boxed.as_ref().map(|boxed| square_crop(&frame, boxed, reader.size()));
            {
                let mut shared = shared.lock().unwrap();
                shared.preview = Some(preview(&image, mirror));
                shared.boxed = boxed.map(|b| in_picture(&b, &image, mirror));
            }
            lamp.see(crop, &mut reader, |stage| {
                shared.lock().unwrap().lesson = Some(stage);
                ctx.request_repaint();
            })?;
            continue;
        }
        let (mut faces, mut turning, mut tells_hold, mut hold) = (Vec::new(), false, None, None);
        if let Some(boxed) = &boxed {
            let mut crop = square_crop(&frame, boxed, reader.size());
            lamp.light.remove(&mut crop);
            let (out, read) = if comparing {
                middles.read(&mut reader, &crop, margin)?
            } else {
                let out = reader.read(&[&crop])?.remove(0);
                let read = readings_from_output(&out, reader.ordered(), false);
                (out, read)
            };
            faces = read.into_iter().map(|face| kind.reading(face)).collect();
            turning = out.turning > TURNING;
            follower.read(!faces.is_empty() || turning);
            // A layer mid-turn does not hide how the whole cube is held; a crop where nothing is read says nothing of it.
            // [Claude Opus 5.6, 2026-12-23]
            if !faces.is_empty() || turning {
                // It learnt that from usual cubes: of one with other middles it says nothing true
                let told = out.orientation64().filter(|_| kind.usual_middles());
                (tells_hold, hold) = (Some(told.is_some()), told);
            }
        }
        let found = watch.update_held(&faces, hold.as_ref().filter(|_| !faces.is_empty()), began.elapsed().as_secs_f64());
        if let Some(told) = hold {
            // As the stickers have it, where the reader took the cube for one held another way, and still while a layer turns: it
            // turned over on the screen before. [Claude Opus 5.6, 2026-12-26]
            let now = began.elapsed().as_secs_f64() * 1000.0;
            if watch.known() {
                spin.follow(&told, (!faces.is_empty()).then(|| watch.way()), now);
            } else {
                spin.update(&told, now);
            }
        }
        if found {
            agreement.reset();
        }
        let now = began.elapsed().as_secs_f64();
        let seen = match watch.known() {
            true => finished.update((watch.start(), found), &watch.written(), watch.pending(), &kind.look, now),
            false => None,
        };
        if let Some(timer) = timer.as_mut().filter(|_| watch.known()) {
            match &seen {
                Some(seen) if !seen.scramble.is_empty() && seen.scramble == timer.path.scramble => {
                    timer.phase = Phase::Solved(seen.seconds());
                }
                _ if finished.missed() => timer.phase = Phase::Missed,
                _ => timer.update(watch.state(), finished.turns(), finished.begun(), now),
            }
        }
        if let (Some(saver), Some(seen)) = (&options.saver, seen) {
            // A known cube is read at the calm rate. [Claude Opus 5.6, 2026-12-26]
            let fps = frames.fps();
            match seen.solve(cube_solves::solve::now(), fps / f64::from(frames.camera.as_ref().map_or(1, |_| pace::calm(fps)))) {
                Ok(solve) => saver.save(solve),
                Err(e) => eprintln!("note: a solve was not saved: {e:#}"),
            }
        }
        // A layer mid-turn is read between two states: it says nothing of how well the cube is followed
        if !turning {
            agreement.update(crate::label::fit(watch.state(), &faces));
        }
        let read_ms = started.elapsed().as_secs_f32() * 1000.0;
        let sight = Sight { cube: boxed.is_some(), read: !faces.is_empty() || turning, hold, known: watch.known() };
        frames.one_in(paced.one_in(&sight, frames.fps(), now, f64::from(read_ms) / 1000.0));
        let between = last.elapsed().as_secs_f32().max(1e-3);
        last = Instant::now();

        let mut shared = shared.lock().unwrap();
        shared.preview = Some(preview(&image, mirror));
        shared.boxed = boxed.map(|b| in_picture(&b, &image, mirror));
        (shared.lesson, shared.corrected, shared.compared) = (None, !lamp.light.is_none(), comparing && middles.strong());
        shared.timed = timer.as_ref().map(|timer| timer.phase.clone());
        shared.faces = faces.len();
        shared.turning = turning;
        shared.held = spin.held();
        shared.tells_hold = tells_hold.or(shared.tells_hold);
        shared.unread_since = match (boxed.is_some() && faces.is_empty() && !turning, shared.unread_since) {
            (true, since) => since.or(Some(Instant::now())),
            (false, _) => None,
        };
        shared.fit = agreement.level();
        shared.known = watch.known();
        shared.sides = watch.sides();
        shared.unseen = watch.unseen().into_iter().map(|side| kind.names[usize::from(side)]).collect();
        shared.colours = (!watch.known()).then(|| watch.colours());
        if found {
            shared.start = Some(*watch.start());
            shared.found += 1;
        }
        // While the cube is not known its turns are made up to fit: the list stays as it was. [Claude Opus 5.6, 2026-12-24]
        shared.pending.clear();
        if watch.known() {
            shared.confirmed = watch.written();
            shared.pending = watch.pending().to_vec();
        }
        shared.fps += (1.0 / between - shared.fps) * 0.1;
        shared.read_ms += (read_ms - shared.read_ms) * 0.1;
        shared.dropped = frames.dropped();
        drop(shared);
        ctx.request_repaint();
    }
    Ok(())
}

/// A reading thread asked to stop is waited for a moment, so that the camera is free for the next screen
pub(crate) fn wait_for(worker: Option<std::thread::JoinHandle<()>>) {
    let Some(worker) = worker else { return };
    let since = Instant::now();
    while !worker.is_finished() && since.elapsed() < Duration::from_millis(1500) {
        std::thread::sleep(Duration::from_millis(10));
    }
    if worker.is_finished() {
        let _ = worker.join();
    }
}

/// What: what to say when the reading thread is over though nobody stopped it and it told no error: it panicked. Why:
/// the screen kept its last picture for ever, as if the camera had frozen. To ask before the thread's own error is
/// read: a thread seen over has told it by then. [Claude Opus 5.6, 2026-12-22]
pub(crate) fn died(worker: Option<&std::thread::JoinHandle<()>>) -> Option<String> {
    worker.is_some_and(std::thread::JoinHandle::is_finished).then(|| CRASHED.to_owned())
}

/// Said of work that ended without a word of its own
pub(crate) const CRASHED: &str =
    "Something went wrong inside cubevision. Go Home and start again. If you opened it from a terminal, there are details there.";

/// The camera's picture drawn as large as fits above `below` points of text, its corners rounded; where it is
pub(crate) fn picture(ui: &mut egui::Ui, texture: &egui::TextureHandle, below: f32) -> egui::Rect {
    let size = texture.size_vec2();
    let scale = (ui.available_width() / size.x).min((ui.available_height() - below) / size.y).max(0.1);
    let image = egui::Image::new(egui::load::SizedTexture::new(texture.id(), size * scale)).corner_radius(10.0);
    ui.add(image).rect
}

/// The square the reader reads, drawn on the picture
pub(crate) fn frame_box(ui: &egui::Ui, rect: egui::Rect, [x, y, w, h]: [f32; 4], colour: egui::Color32) {
    let found = egui::Rect::from_min_size(
        rect.min + egui::vec2(x * rect.width(), y * rect.height()),
        egui::vec2(w * rect.width(), h * rect.height()),
    );
    ui.painter_at(rect).rect_stroke(found, 8.0, egui::Stroke::new(2.5_f32, colour), egui::StrokeKind::Inside);
}

/// What is going on, as a dot of its colour and a sentence
pub(crate) fn state_line(ui: &mut egui::Ui, colour: egui::Color32, text: &str) {
    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(egui::Vec2::splat(10.0), egui::Sense::hover());
        ui.painter().circle_filled(dot.center(), 5.0, colour);
        ui.label(egui::RichText::new(text).size(16.0));
    });
}

/// What: which sides the camera still has to see, each as a patch of its middle's colour with the name in it; with all six seen,
/// what helps then. Why patches: someone who tumbles a cube glances at the screen and reads nothing. [Claude Opus 5.6, 2026-12-26]
fn unseen(ui: &mut egui::Ui, colours: &[u8]) {
    if colours.is_empty() {
        ui.add(egui::Label::new("Keep turning the cube. Some stickers aren't clear yet.").wrap());
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Still to show:");
        for &colour in colours {
            theme::chip_in(ui, COLOURS[usize::from(colour) % 6], theme::sticker_colour(colour), Chip::Now);
        }
    });
}

pub struct LiveScreen {
    shared: Arc<Mutex<Shared>>,
    asked: Arc<Asked>,
    worker: Option<std::thread::JoinHandle<()>>,
    mirror: Arc<AtomicBool>,
    compare: Arc<AtomicBool>,
    /// Whether the frames come from a camera (a video is not shown as a mirror)
    camera: bool,
    start: Cube,
    cube: CubeView,
    look: Arc<Look>,
    glide: Glide,
    /// The cube it starts from when nothing else was seen: solved, or the scramble told
    told: Cube,
    /// Moves written already handed to the 3D cube, and how many times the cube had been worked out then
    played: usize,
    found: usize,
    picture: Option<egui::TextureHandle>,
    /// The pieces of the cube followed, and its solution. [Claude Opus 5.6, 2026-12-24]
    kind: Arc<Kind>,
    guide: Guide,
    saver: Option<Saver>,
    /// The scramble, the clock and the best solve beside it. [Claude Opus 5.6, 2026-12-26]
    timer: timer::Panel,
    snapshot: Snapshot,
}

impl LiveScreen {
    pub fn new(options: LiveOptions, ctx: &egui::Context) -> Self {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let asked = Arc::new(Asked::default());
        let snapshot = options.snapshot.clone();
        let camera = matches!(options.source, Source::Camera(_));
        let (mirror, look, saver) = (options.mirror.clone(), options.look.clone(), options.saver.clone());
        let compare = options.compare.clone();
        if !camera {
            mirror.store(false, Ordering::Relaxed);
        }
        // A scramble that cannot be read is told by the reading thread
        let start =
            options.start.as_deref().filter(|s| crate::colours::scramble(s).is_ok()).map_or(Cube::solved(), |s| Cube::solved().apply(s));
        let (kind, guide) = guide_of(options.choices.clone());
        let worker = {
            let (shared, asked, ctx, kind) = (shared.clone(), asked.clone(), ctx.clone(), kind.clone());
            std::thread::spawn(move || {
                if let Err(e) = reading(&options, &kind, &shared, &asked, &ctx) {
                    shared.lock().unwrap().error = Some(format!("{e:#}"));
                    ctx.request_repaint();
                }
            })
        };
        LiveScreen {
            shared,
            asked,
            worker: Some(worker),
            mirror,
            compare,
            camera,
            cube: CubeView::new(start.clone()),
            look,
            glide: Glide::default(),
            told: start.clone(),
            start,
            played: 0,
            found: 0,
            picture: None,
            kind,
            guide,
            saver,
            timer: timer::Panel::default(),
            snapshot,
        }
    }

    /// What: the screen without a camera or models behind it: nothing seen yet, or, with `mixed`, a cube worked out that was
    /// mixed so. Why outside the tests too: the screen is looked at this way (`--try-live`) where there is no camera.
    /// [Claude Opus 5.6, 2026-12-24]
    pub fn staged(look: Arc<Look>, mixed: Option<&Cube>, choices: Option<PathBuf>) -> Self {
        let (kind, guide) = guide_of(choices);
        let mut shared = Shared::default();
        if let Some(mixed) = mixed {
            (shared.known, shared.start, shared.found) = (true, Some(shown_by(&kind, mixed)), 1);
            (shared.sides, shared.preview) = (6, Some(([48, 52, 58, 255].repeat(PREVIEW * 360), PREVIEW, 360)));
        }
        LiveScreen {
            shared: Arc::new(Mutex::new(shared)),
            asked: Arc::default(),
            worker: None,
            mirror: Arc::default(),
            compare: Arc::default(),
            camera: true,
            start: Cube::solved(),
            told: Cube::solved(),
            found: 0,
            cube: CubeView::new(Cube::solved()),
            look,
            glide: Glide::default(),
            played: 0,
            picture: None,
            kind,
            guide,
            saver: None,
            timer: timer::Panel::default(),
            snapshot: Snapshot::default(),
        }
    }

    /// What: something asked of the lesson in the cube's colours. The cube is looked at anew after it: what was read in the light
    /// before is worth nothing. [Claude Opus 5.6, 2026-12-26]
    fn ask_lamp(&mut self, ask: lamp::Ask) {
        self.asked.lamp.lock().unwrap().push(ask);
        if matches!(ask, lamp::Ask::Leave | lamp::Ask::Forget) {
            self.shared.lock().unwrap().lesson = None;
            self.start_again();
        }
    }

    fn start_again(&mut self) {
        self.asked.reset.store(true, Ordering::Relaxed);
        // Its scramble waits for the cube too. [Claude Opus 5.6, 2026-12-26]
        if self.timer.on {
            self.timer.wait();
            *self.asked.timer.lock().unwrap() = None;
        }
        self.start = self.told.clone();
        self.cube.set(self.start.clone());
        self.played = 0;
        self.guide.forget();
        self.shared.lock().unwrap().forget();
    }

    /// The solution brought to where the cube is, if it is shown and the cube known. [Claude Opus 5.6, 2026-12-24]
    fn lead(&mut self, known: bool, ctx: &egui::Context) {
        let leads = known && self.guide.choices.shown;
        if leads {
            self.guide.follow(&shown_by(&self.kind, &self.cube.cube()), ctx.input(|i| i.time), ctx);
        }
        self.cube.look = self.guide.look();
        self.cube.hint = self.guide.hint().filter(|_| leads);
    }

    /// The timer switched on or off; the solution makes room for it: nobody wants to be told it then. [Claude Opus 5.6, 2026-12-26]
    fn switch_timer(&mut self, on: bool, ctx: &egui::Context) {
        let folder = self.saver.as_ref().and_then(|_| crate::saving::folder());
        let known = self.shared.lock().unwrap().known && !self.asked.reset.load(Ordering::Relaxed);
        self.timer.switch(on, known.then(|| self.cube.cube()).as_ref(), folder, ctx);
        if on {
            self.guide.choices.shown = false;
            self.guide.forget();
        } else {
            *self.asked.timer.lock().unwrap() = Some(None);
        }
    }

    /// The way into the lesson, and back to the colours as the camera gives them. Only for the usual cube: of another it isn't
    /// known here what each side should look like. [Claude Opus 5.6, 2026-12-26]
    fn colours_menu(&mut self, ui: &mut egui::Ui, corrected: bool, ready: bool) {
        let usual = self.kind.is_usual();
        ui.add_enabled_ui(ready && usual, |ui| {
            let menu = ui.menu_button("Colours", |ui| {
                if ui
                    .button("Learn my colours")
                    .on_hover_text("Show a solved cube, side by side, so its colours are read right in your light")
                    .clicked()
                {
                    self.ask_lamp(lamp::Ask::Begin);
                    ui.close();
                }
                if corrected && ui.button("Forget what was learnt").clicked() {
                    self.ask_lamp(lamp::Ask::Forget);
                    ui.close();
                }
                let mut compare = self.compare.load(Ordering::Relaxed);
                let help =
                    "Under a warm or coloured lamp, go by how the stickers differ from the six middles. Try it if orange is read as red.";
                if ui.checkbox(&mut compare, "Compare stickers with each other").on_hover_text(help).changed() {
                    self.compare.store(compare, Ordering::Relaxed);
                }
            });
            if !usual {
                menu.response.on_disabled_hover_text("Choose the usual cube in the cube builder first");
            }
        });
    }

    /// The moves written, those that may still change in grey. [Claude Opus 5.6, 2026-12-24]
    fn moves(&self, ui: &mut egui::Ui, confirmed: &[usize], pending: &[usize], known: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
            let colour = |m: usize| theme::sticker_colour(self.guide.colour(m as u8 / 3));
            for (i, &m) in confirmed.iter().enumerate() {
                theme::chip_in(ui, MOVES[m], colour(m), if i + 1 == confirmed.len() { Chip::Now } else { Chip::Done });
            }
            // Seen, not settled yet: they may still change
            for &m in pending {
                theme::chip_in(ui, MOVES[m], colour(m), Chip::Unsettled);
            }
        });
        if known && confirmed.is_empty() && pending.is_empty() {
            ui.label(theme::muted("Your moves will show up here."));
        }
    }
}

/// What: the pieces of the cube that was painted, and the guide for it. The usual cube where a camera cannot follow that one:
/// its sides are told apart by their middles, so no two may be alike. [Claude Opus 5.6, 2026-12-24]
fn guide_of(choices: Option<PathBuf>) -> (Arc<Kind>, Guide) {
    let mut guide = Guide::new(choices, true);
    let kind = Arc::new(Some(guide.choices.kind()).filter(|kind| kind.told_by_middles).unwrap_or_default());
    guide.set_kind(kind.clone());
    (kind, guide)
}

impl Screen for LiveScreen {
    fn show(&mut self, ctx: &egui::Context) -> Next {
        self.snapshot.tick(ctx);
        // Drawn again without a frame too, or a thread that died would be seen only once the mouse moves
        ctx.request_repaint_after(Duration::from_millis(500));
        let died = died(self.worker.as_ref());
        // Under the timer Space is for the next scramble. [Claude Opus 5.6, 2026-12-26]
        let space = !self.timer.on;
        let (again, back, escape) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::R) || space && i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
            )
        });
        // In a lesson the keys are its own. [Claude Opus 5.6, 2026-12-26]
        let lesson = self.shared.lock().unwrap().lesson.clone();
        if let Some(stage) = &lesson {
            let space = ctx.input(|i| i.key_pressed(egui::Key::Space));
            match stage {
                Stage::Side { .. } if space => self.ask_lamp(lamp::Ask::Take),
                Stage::Side { .. } if back => self.ask_lamp(lamp::Ask::Back),
                Stage::Over(_) if space => self.ask_lamp(lamp::Ask::Leave),
                _ => {}
            }
        } else if again {
            self.start_again();
        }
        if let Some(path) = self.timer.ready() {
            self.shared.lock().unwrap().timed = None;
            *self.asked.timer.lock().unwrap() = Some(Some(path));
        }
        if back && lesson.is_none() {
            self.asked.undo.store(true, Ordering::Relaxed);
        }
        let (
            held,
            tells_hold,
            status,
            error,
            boxed,
            faces,
            turning,
            confirmed,
            pending,
            fps,
            read_ms,
            unread,
            fit,
            known,
            sides,
            colours,
            worked_out,
            source,
            device,
            note,
            dropped,
        ) = {
            let mut s = self.shared.lock().unwrap();
            // The thread has not started again yet: what it told since is about the cube to forget. Why: a frame under way
            // when the button was pressed could bring that cube back as the start. [Claude Opus 5.6, 2026-12-24]
            if self.asked.reset.load(Ordering::Relaxed) {
                s.forget();
            }
            if let Some((data, width, height)) = s.preview.take() {
                let image = egui::ColorImage::from_rgba_unmultiplied([width, height], &data);
                match &mut self.picture {
                    Some(texture) => texture.set(image, egui::TextureOptions::LINEAR),
                    None => self.picture = Some(ctx.load_texture("camera", image, egui::TextureOptions::LINEAR)),
                }
            }
            (
                s.held,
                s.tells_hold,
                s.status.clone(),
                s.error.clone(),
                s.boxed,
                s.faces,
                s.turning,
                s.confirmed.clone(),
                s.pending.clone(),
                s.fps,
                s.read_ms,
                s.unread_since.is_some_and(|since| since.elapsed() > Duration::from_secs(2)),
                s.fit,
                s.known,
                s.sides,
                s.colours,
                (s.found, s.start),
                s.source.clone(),
                s.device.clone(),
                s.note.clone(),
                s.dropped,
            )
        };
        let error = error.or(died);
        // Worked out from its sides: the moves are counted from that cube. [Claude Opus 5.6, 2026-12-24]
        if let (found, Some(start)) = worked_out
            && found != self.found
            && let Some(start) = self.kind.cubes(&start, 1).pop()
        {
            self.cube.set(start.clone());
            (self.start, self.found, self.played) = (start, found, 0);
        }
        // The moves written since the last frame go to the 3D cube; fewer than played: a new start, or one taken back
        if confirmed.len() < self.played {
            let made: Vec<&str> = confirmed.iter().map(|&m| MOVES[m]).collect();
            self.cube.set(self.start.apply(&made.join(" ")));
        } else {
            for &m in &confirmed[self.played..] {
                self.cube.play(MOVES[m]);
            }
        }
        self.played = confirmed.len();
        if known && self.timer.stale {
            self.switch_timer(true, ctx);
        }
        let mut mirror = self.mirror.load(Ordering::Relaxed);
        // Turned as the camera sees it, flipped if its picture is, or white on top and green in front. [Claude Opus 5.6, 2026-12-24]
        let seen = held.filter(|_| self.look.spin());
        self.cube.camera = seen.map(|_| mirror);
        // The stickers read so far until the cube is known. [Claude Opus 5.6, 2026-12-24]
        self.cube.read = if known { None } else { Some(colours.map_or([ANY; 54], |colours| self.kind.shown(&colours))) };
        self.lead(known, ctx);
        if self.glide.towards(&seen.unwrap_or(IDENTITY), ctx.input(|i| i.time)) {
            ctx.request_repaint();
        }
        self.cube.held = self.glide.held();

        let camera = self.camera;
        let (corrected, compared) = {
            let shared = self.shared.lock().unwrap();
            (shared.corrected, shared.compared)
        };
        let mut timing = self.timer.on;
        let home = theme::top_bar(ctx, "Live", theme::LIVE, |ui| {
            self.colours_menu(ui, corrected, lesson.is_none() && error.is_none() && !device.is_empty());
            if camera && ui.toggle_value(&mut mirror, "Mirror").on_hover_text("Flip the picture like a mirror").changed() {
                self.mirror.store(mirror, Ordering::Relaxed);
            }
            let why_not = match self.kind.usual_middles() {
                true => "These models can't tell how the cube is held",
                false => "The models can't tell how a cube with these colours is held",
            };
            self.look.controls(ui, (tells_hold == Some(false)).then_some(why_not));
            // A scramble is told for the usual cube held the usual way
            ui.add_enabled_ui(self.kind.is_usual(), |ui| {
                ui.toggle_value(&mut timing, "Timer").on_hover_text("Get a scramble, and be timed from your first turn to the last");
            });
            let solution = ui.toggle_value(&mut self.guide.choices.shown, "Solution");
            if solution.on_hover_text("Solve your cube from where it is, and follow the solution").changed() {
                // Only one of the two has room
                timing &= !self.guide.choices.shown;
                // Hidden, it is not searched for either: that takes most of the processors
                self.guide.forget();
                self.guide.save();
            }
        });
        if self.timer.on != timing {
            self.switch_timer(timing, ctx);
        }
        let mut facts = Vec::new();
        if !device.is_empty() {
            facts.push(format!("Models on {device}"));
            facts.push(format!("{fps:.0} frames a second, {read_ms:.0} ms each"));
            facts.push(source.clone());
            if dropped > 0 {
                facts.push(format!("{dropped} frames skipped"));
            }
        }
        facts.extend(note.clone());
        if !self.kind.is_usual() {
            facts.push("Following the cube you painted".to_owned());
        }
        if corrected {
            facts.push("Colours corrected for your light".to_owned());
        }
        if self.compare.load(Ordering::Relaxed) && self.kind.is_usual() {
            // Told either way: a switch that seems to do nothing looks broken
            let told = if compared { "Comparing stickers with each other" } else { "Stickers are only compared under a coloured lamp" };
            facts.push(told.to_owned());
        }
        facts.extend(self.saver.as_ref().and_then(Saver::last));
        theme::foot(ctx, &facts);

        let side = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left: 6, right: 18, top: 4, bottom: 8 });
        egui::SidePanel::right("cube")
            .frame(side)
            .show_separator_line(false)
            .resizable(false)
            .exact_width((ctx.screen_rect().width() * 0.42).clamp(340.0, 580.0))
            .show(ctx, |ui| {
                if let Some(stage) = &lesson {
                    if let Some(ask) = lamp::panel(ui, stage, boxed.is_some()) {
                        self.ask_lamp(ask);
                    }
                    return;
                }
                let shown = self.guide.choices.shown;
                let room = egui::vec2(ui.available_width(), ui.available_height() * if shown { 0.38 } else { 0.5 });
                cubes::show(ui, &mut self.cube, room, self.look.second(), &cube_view::IDENTITY);
                ui.horizontal(|ui| {
                    ui.label(theme::strong(confirmed.len().to_string(), 30.0));
                    ui.label(theme::muted(if confirmed.len() == 1 { "move" } else { "moves" }));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Start again").on_hover_text("Forget the moves and look at the cube anew (R)").clicked() {
                            self.start_again();
                        }
                        let take = ui.add_enabled(!confirmed.is_empty(), egui::Button::new("Take back"));
                        if take.on_hover_text("Remove the last move if you didn't make it (Backspace)").clicked() {
                            self.asked.undo.store(true, Ordering::Relaxed);
                        }
                    });
                });
                if !known && sides > 0 {
                    // What to do while the cube is not known. Why not at once: a solved cube is known after a moment, and the
                    // words would only flash. [Claude Opus 5.6, 2026-12-24]
                    theme::banner(ui, theme::LIVE, &format!("Reading your cube: {sides} of 6 sides seen"), |ui| {
                        unseen(ui, &self.shared.lock().unwrap().unseen);
                        // Then two cubes can show the same six sides (see `Kind::reading`). [Claude Opus 5.6, 2026-12-24]
                        if sides == 6 && !self.kind.usual_middles() {
                            let words = "Still reading after a full turn? Turn one layer and show every side again.";
                            ui.add(egui::Label::new(words).wrap());
                        }
                    });
                }
                ui.add_space(2.0);
                if self.timer.on {
                    let phase = self.shared.lock().unwrap().timed.clone();
                    let cube = self.cube.cube();
                    let area = egui::ScrollArea::vertical().id_salt("timer").auto_shrink([false, false]);
                    area.show(ui, |ui| self.timer.show(ui, phase.as_ref(), &cube, known));
                    return;
                }
                if shown && known {
                    egui::ScrollArea::vertical().id_salt("solution").auto_shrink([false, false]).show(ui, |ui| self.guide.panel(ui));
                    return;
                }
                egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| self.moves(ui, &confirmed, &pending, known));
            });
        let centre = egui::Frame::new().fill(theme::PLASTIC).inner_margin(egui::Margin { left: 18, right: 12, top: 4, bottom: 8 });
        egui::CentralPanel::default().frame(centre).show(ctx, |ui| {
            if let Some(error) = &error {
                theme::failure(ui, "The live mode stopped", error);
                return;
            }
            let Some(texture) = &self.picture else {
                ui.centered_and_justified(|ui| {
                    ui.label(theme::title(if status.is_empty() { "Waiting for the camera…" } else { &status }))
                });
                return;
            };
            let rect = picture(ui, texture, 40.0);
            if let Some(boxed) = boxed {
                frame_box(ui, rect, boxed, if faces > 0 { theme::GOOD } else { theme::WARNING });
            }
            ui.add_space(4.0);
            let paused = self.shared.lock().unwrap().paused;
            let (colour, what) = match (boxed.is_some(), faces, turning) {
                _ if paused => (theme::FAINT, "Opening the camera again…".to_owned()),
                (false, _, _) => (theme::FAINT, "Can't see a cube".to_owned()),
                (true, 0, true) => (theme::BLUE, "A layer is turning".to_owned()),
                (true, 0, false) if unread => {
                    (theme::WARNING, "The colours aren't clear. Try more light, or hold the cube still for a moment".to_owned())
                }
                (true, 0, false) => (theme::WARNING, "Found the cube".to_owned()),
                (true, n, _) => (theme::GOOD, format!("{n} face{} read", if n == 1 { "" } else { "s" })),
            };
            ui.horizontal(|ui| {
                state_line(ui, colour, &what);
                if let Some(fit) = fit {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(theme::faint(format!("{:.0} % of the stickers match the cube on screen", fit * 100.0)));
                    });
                }
            });
        });
        if home || escape { Next::Home } else { Next::Stay }
    }

    fn hidden(&mut self, hidden: bool) {
        self.asked.hidden.store(hidden, Ordering::Relaxed);
    }

    fn leave(&mut self) {
        self.asked.stop.store(true, Ordering::Relaxed);
        wait_for(self.worker.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubes::Second;
    use cube_decode::orientation::rotation_of;
    use cube_decode::state::{solved_state, state_of};

    /// The live screen without a camera or a model: a frame of it drawn, and its words
    fn drawn(screen: &mut LiveScreen, ctx: &egui::Context, time: f64) -> String {
        fn text(shape: &egui::Shape, out: &mut String) {
            match shape {
                egui::Shape::Text(text) => out.push_str(&format!("{}\n", text.galley.text())),
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| text(shape, out)),
                _ => {}
            }
        }
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0));
        let input = egui::RawInput { screen_rect: Some(size), time: Some(time), ..Default::default() };
        let mut out = String::new();
        let shapes = ctx.run(input, |ctx| assert_eq!(screen.show(ctx), Next::Stay)).shapes;
        shapes.iter().for_each(|clipped| text(&clipped.shape, &mut out));
        assert_eq!(crate::legible::hard_to_read(&shapes), [""; 0]);
        out
    }

    /// A click on a text of the screen. [Claude Opus 5.6, 2026-12-24]
    fn click(screen: &mut LiveScreen, ctx: &egui::Context, words: &str) {
        fn find(shape: &egui::Shape, words: &str) -> Option<egui::Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == words => Some(text.visual_bounding_rect().center()),
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, words)),
                _ => None,
            }
        }
        let size = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 600.0));
        let mut frame = |events| {
            let input = egui::RawInput { screen_rect: Some(size), time: Some(5.5), events, ..Default::default() };
            ctx.run(input, |ctx| assert_eq!(screen.show(ctx), Next::Stay)).shapes
        };
        let pos = frame(Vec::new()).iter().find_map(|clipped| find(&clipped.shape, words)).expect("the text is shown");
        let button =
            |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        frame(vec![egui::Event::PointerMoved(pos), button(true)]);
        frame(vec![button(false)]);
        frame(Vec::new());
    }

    /// Breaks if the cube on screen does not turn as the one filmed, or does though the switch is off; if the second cube is
    /// not shown; or if models that do not tell the hold leave the switch as if they did. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn the_cube_on_screen_is_held_as_the_one_filmed() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::Behind)), None, None);
        drawn(&mut screen, &ctx, 0.0);
        assert_eq!(screen.cube.held, cube_view::IDENTITY);
        screen.shared.lock().unwrap().held = Some(rotation_of("y"));
        let words = (1..60).map(|i| drawn(&mut screen, &ctx, f64::from(i) / 30.0)).last().unwrap();
        // The front goes to the left: what pointed at the eye (z) points along -x
        assert!((screen.cube.held[0][2] + 1.0).abs() < 0.01, "{:?}", screen.cube.held);
        for said in ["Front", "Back", "Front and back"] {
            assert!(words.lines().any(|line| line == said), "{said} is not shown:\n{words}");
        }
        screen.look = Arc::new(Look::new(false, Second::None));
        let words = (60..120).map(|i| drawn(&mut screen, &ctx, f64::from(i) / 30.0)).last().unwrap();
        assert!((screen.cube.held[0][0] - 1.0).abs() < 0.01, "switched off, it stays still: {:?}", screen.cube.held);
        assert!(!words.lines().any(|line| line == "Back"), "{words}");
    }

    /// Breaks if the timer can't be switched on, its scramble does not reach the reading thread, or it stays on beside the solution.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn the_timer_is_switched_on_and_off() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), Some(&Cube::solved()), None);
        drawn(&mut screen, &ctx, 1.0);
        click(&mut screen, &ctx, "Timer");
        assert!(screen.timer.on);
        let since = Instant::now();
        let path = loop {
            drawn(&mut screen, &ctx, 6.0);
            if let Some(Some(path)) = screen.asked.timer.lock().unwrap().take() {
                break path;
            }
            assert!(since.elapsed().as_secs() < 20, "no scramble was asked for");
        };
        screen.shared.lock().unwrap().timed = Some(Phase::Scrambling { done: 0, half: false });
        assert!(drawn(&mut screen, &ctx, 7.0).contains("Scramble your cube"));
        assert!(path.turns.len() > 10);
        // Looked at anew, the cube gets a scramble of its own, but only once it is known
        click(&mut screen, &ctx, "Start again");
        drawn(&mut screen, &ctx, 6.0);
        assert!(screen.timer.stale && screen.asked.timer.lock().unwrap().is_none());
        screen.asked.reset.store(false, Ordering::Relaxed);
        screen.shared.lock().unwrap().known = true;
        while screen.asked.timer.lock().unwrap().is_none() {
            drawn(&mut screen, &ctx, 6.0);
            assert!(since.elapsed().as_secs() < 20, "no scramble was asked for");
        }
        click(&mut screen, &ctx, "Solution");
        assert!(!screen.timer.on && screen.guide.choices.shown);
        assert_eq!(screen.asked.timer.lock().unwrap().take(), Some(None));
    }

    /// What: the timer from the film of a cube to its time, with the real models: scrambled, looked at, solved. Breaks if any part of the
    /// way fails that the other tests try alone. CUBE_FILM names a film made by the example `film`. [Claude Opus 5.6, 2026-12-26]
    #[test]
    #[ignore = "needs CUBE_FILM, CUBE_MODELS and ORT_DYLIB_PATH"]
    fn a_filmed_solve_is_timed() {
        let named = |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")));
        // As in the example
        let scramble: Vec<usize> =
            "R U2 F' L D2 B R' U F2 L' D B'".split(' ').map(|m| MOVES.iter().position(|n| *n == m).unwrap()).collect();
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let options = LiveOptions {
            source: Source::Video(named("CUBE_FILM")),
            models: named("CUBE_MODELS"),
            device: None,
            mirror: Arc::default(),
            compare: Arc::default(),
            look: Arc::new(Look::new(true, Second::None)),
            start: None,
            choices: None,
            saver: None,
            light: None,
            snapshot: Snapshot::default(),
        };
        let mut screen = LiveScreen::new(options, &ctx);
        *screen.asked.timer.lock().unwrap() = Some(Some(timer::Path::along(&scramble)));
        let (since, mut phases) = (Instant::now(), Vec::new());
        loop {
            drawn(&mut screen, &ctx, since.elapsed().as_secs_f64());
            let (phase, error) = {
                let shared = screen.shared.lock().unwrap();
                (shared.timed.clone(), shared.error.clone())
            };
            assert_eq!(error, None);
            let new = |phase: &Phase| {
                phases.last().is_none_or(|last| {
                    std::mem::discriminant(last) != std::mem::discriminant(phase)
                        || matches!(phase, Phase::Scrambling { .. }) && last != phase
                })
            };
            if let Some(phase) = phase.filter(new) {
                println!("{:.1} s: {phase:?}", since.elapsed().as_secs_f64());
                phases.push(phase);
            }
            if let Some(Phase::Solved(seconds)) = phases.last() {
                // Eleven turns after the first, 0.4 s each
                assert!((seconds - 4.4).abs() < 0.3, "{seconds}");
                break;
            }
            assert!(since.elapsed().as_secs() < 40, "no time was told");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(phases.contains(&Phase::Ready), "{phases:?}");
        assert!(!phases.iter().any(|phase| matches!(phase, Phase::Astray { .. } | Phase::Missed)), "{phases:?}");
        screen.leave();
    }

    /// Pictures of the timer, to look at: CUBE_PICTURES names their folder. [Claude Opus 5.6, 2026-12-26]
    #[test]
    #[ignore = "needs CUBE_PICTURES and a GPU"]
    fn pictures_of_the_timer() {
        let folder = PathBuf::from(std::env::var("CUBE_PICTURES").expect("CUBE_PICTURES names a folder"));
        let since = Instant::now() - Duration::from_millis(6400);
        for (i, phase) in
            [Phase::Scrambling { done: 6, half: false }, Phase::Solving { since }, Phase::Solved(11.32)].into_iter().enumerate()
        {
            let ctx = egui::Context::default();
            theme::install(&ctx);
            let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), Some(&Cube::solved()), None);
            screen.timer = timer::Panel::staged(&ctx);
            screen.shared.lock().unwrap().timed = Some(phase);
            crate::pictured::picture(&ctx, &folder.join(format!("timer{i}.png")), [1100, 760], |ctx| _ = screen.show(ctx)).unwrap();
        }
    }

    /// Pictures of a cube half seen, to look at: CUBE_PICTURES names their folder. [Claude Opus 5.6, 2026-12-26]
    #[test]
    #[ignore = "needs CUBE_PICTURES and a GPU"]
    fn pictures_of_the_sides_to_show() {
        let folder = PathBuf::from(std::env::var("CUBE_PICTURES").expect("CUBE_PICTURES names a folder"));
        for (i, unseen) in [vec![3], vec![1, 3, 4, 5], vec![]].into_iter().enumerate() {
            let ctx = egui::Context::default();
            theme::install(&ctx);
            let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), Some(&Cube::solved().apply("R U2 F'")), None);
            {
                let mut shared = screen.shared.lock().unwrap();
                let mut colours = state_of(&Cube::solved().apply("R U2 F'"));
                unseen.iter().for_each(|&f| colours[usize::from(f) * 9..][..9].fill(ANY));
                (shared.known, shared.start, shared.colours) = (false, None, Some(colours));
                (shared.sides, shared.unseen) = (6 - unseen.len(), unseen);
            }
            crate::pictured::picture(&ctx, &folder.join(format!("unseen{i}.png")), [1100, 760], |ctx| _ = screen.show(ctx)).unwrap();
        }
    }

    /// Pictures of the lesson, to look at: CUBE_PICTURES names their folder. [Claude Opus 5.6, 2026-12-26]
    #[test]
    #[ignore = "needs CUBE_PICTURES and a GPU"]
    fn pictures_of_the_lesson() {
        let folder = PathBuf::from(std::env::var("CUBE_PICTURES").expect("CUBE_PICTURES names a folder"));
        let stages =
            [Stage::Side { side: 4, taken: 4, taking: false }, Stage::Learning(0.4), Stage::Over(lamp::Outcome::Better(0.31, 0.88))];
        for (i, stage) in stages.into_iter().enumerate() {
            let ctx = egui::Context::default();
            theme::install(&ctx);
            let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), Some(&Cube::solved()), None);
            {
                let mut shared = screen.shared.lock().unwrap();
                (shared.device, shared.lesson, shared.boxed) = ("cpu".to_owned(), Some(stage), Some([0.3, 0.2, 0.4, 0.6]));
            }
            crate::pictured::picture(&ctx, &folder.join(format!("lesson{i}.png")), [1100, 700], |ctx| _ = screen.show(ctx)).unwrap();
        }
    }

    /// Breaks if the camera is let go while someone looks or turns the cube, or never is. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn the_camera_rests_when_nobody_watches() {
        let (start, mut unwatched) = (Instant::now(), Unwatched::default());
        let mut at = |hidden, turns, seconds| unwatched.long(hidden, turns, start + Duration::from_secs(seconds));
        assert!(!at(false, 0, 0) && !at(true, 0, 100) && !at(true, 0, 129));
        assert!(at(true, 0, 130), "half a minute unseen");
        assert!(!at(true, 1, 131) && !at(true, 1, 160), "a turn: the solve goes on without the window");
        assert!(at(true, 1, 161));
        assert!(!at(false, 1, 162) && !at(true, 1, 163));
    }

    /// Breaks if the lesson in the colours can't be started, gone through with the keys, or left, or if its words can't be read.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn the_colours_are_learnt_from_the_screen() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), None, None);
        screen.shared.lock().unwrap().device = "cpu".to_owned();
        let asked = |screen: &LiveScreen| std::mem::take(&mut *screen.asked.lamp.lock().unwrap());
        click(&mut screen, &ctx, "Colours");
        click(&mut screen, &ctx, "Learn my colours");
        assert_eq!(asked(&screen), [lamp::Ask::Begin]);
        let set = |screen: &LiveScreen, stage| screen.shared.lock().unwrap().lesson = Some(stage);
        set(&screen, Stage::Side { side: 4, taken: 4, taking: false });
        let words = drawn(&mut screen, &ctx, 6.0);
        assert!(words.contains("Hold the orange side") && words.contains("Side 5 of 6") && words.contains("can't see a cube"), "{words}");
        let press = |screen: &mut LiveScreen, key| {
            let event = egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() };
            let _ = ctx.run(egui::RawInput { events: vec![event], ..Default::default() }, |ctx| {
                screen.show(ctx);
            });
            asked(screen)
        };
        assert_eq!(press(&mut screen, egui::Key::Space), [lamp::Ask::Take]);
        assert_eq!(press(&mut screen, egui::Key::Backspace), [lamp::Ask::Back]);
        assert!(!screen.asked.reset.load(Ordering::Relaxed) && !screen.asked.undo.load(Ordering::Relaxed), "the cube's keys rest");
        set(&screen, Stage::Learning(0.4));
        assert!(drawn(&mut screen, &ctx, 7.0).contains("Learning your colours"));
        for (outcome, said) in [
            (lamp::Outcome::Better(0.31, 0.88), "31 % surely before, and 88 % now"),
            (lamp::Outcome::Fine(0.9), "nothing was changed"),
            (lamp::Outcome::Unclear, "aren't clear"),
        ] {
            set(&screen, Stage::Over(outcome));
            let words = drawn(&mut screen, &ctx, 8.0);
            assert!(words.contains(said), "{words}");
        }
        click(&mut screen, &ctx, "Done");
        assert_eq!(asked(&screen), [lamp::Ask::Leave]);
        assert!(screen.shared.lock().unwrap().lesson.is_none() && screen.asked.reset.load(Ordering::Relaxed));
    }

    /// Breaks if the switch for comparing stickers is on at first, does nothing, or does not say what it is doing. [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn comparing_stickers_is_a_switch() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::None)), None, None);
        screen.shared.lock().unwrap().device = "cpu".to_owned();
        assert!(!drawn(&mut screen, &ctx, 1.0).contains("compared") && !crate::settings::Settings::default().compare);
        click(&mut screen, &ctx, "Colours");
        click(&mut screen, &ctx, "Compare stickers with each other");
        assert!(screen.compare.load(Ordering::Relaxed));
        assert!(drawn(&mut screen, &ctx, 6.0).contains("only compared under a coloured lamp"));
        screen.shared.lock().unwrap().compared = true;
        assert!(drawn(&mut screen, &ctx, 6.1).contains("Comparing stickers with each other"));
    }

    /// Breaks if a mixed cube is shown as a solved one while it is being read, if the screen does not say what to do then, or if
    /// the cube worked out and the turns after it are not the ones drawn. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_mixed_cube_is_shown_as_far_as_it_is_read() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mut screen = LiveScreen::staged(Arc::new(Look::new(true, Second::Circles)), None, None);
        let mixed = state_of(&Cube::solved().apply("R U2 F' L D B2 R'"));
        let mut half = mixed;
        half[27..].fill(ANY);
        {
            let mut shared = screen.shared.lock().unwrap();
            (shared.sides, shared.colours, shared.held) = (3, Some(half), Some(rotation_of("x")));
            shared.unseen = vec![3, 4];
        }
        screen.mirror.store(true, Ordering::Relaxed);
        let words = drawn(&mut screen, &ctx, 0.0);
        assert!(words.contains("Reading your cube: 3 of 6 sides seen") && !words.contains("Your moves will show up here"), "{words}");
        // The sides still to show are named, and only those
        assert!(
            words.contains("Still to show") && words.contains("yellow") && words.contains("orange") && !words.contains("green"),
            "{words}"
        );
        screen.shared.lock().unwrap().unseen.clear();
        assert!(drawn(&mut screen, &ctx, 0.05).contains("Keep turning the cube"));
        assert_eq!((screen.cube.read, screen.cube.camera), (Some(half), Some(true)));
        {
            let mut shared = screen.shared.lock().unwrap();
            (shared.known, shared.colours, shared.start, shared.found) = (true, None, Some(mixed), 1);
        }
        let words = drawn(&mut screen, &ctx, 0.1);
        assert!(!words.contains("Reading your cube") && words.contains("Your moves will show up here"), "{words}");
        assert_eq!((screen.cube.read, state_of(&screen.cube.cube())), (None, mixed));
        screen.shared.lock().unwrap().confirmed = vec![3];
        drawn(&mut screen, &ctx, 0.2);
        assert_eq!(state_of(&screen.cube.cube()), apply_move(&mixed, 3));
        // Start again forgets the cube worked out too
        screen.start_again();
        assert_eq!(state_of(&screen.cube.cube()), solved_state());
        // A frame under way then may still tell of the old cube, until the reading thread starts again
        let old_news = |screen: &LiveScreen| {
            let mut shared = screen.shared.lock().unwrap();
            (shared.known, shared.start, shared.found, shared.confirmed) = (true, Some(mixed), 2, vec![3]);
        };
        old_news(&screen);
        drawn(&mut screen, &ctx, 0.3);
        assert_eq!(state_of(&screen.cube.cube()), solved_state());
        screen.asked.reset.store(false, Ordering::Relaxed);
        old_news(&screen);
        drawn(&mut screen, &ctx, 0.4);
        assert_eq!(state_of(&screen.cube.cube()), apply_move(&mixed, 3), "once it has, it is heeded again");
    }

    /// Breaks if the solution is not shown when it is asked for, is of another cube than the one followed, does not go on with
    /// the moves the camera tells, or stays after a new start. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn the_solution_goes_with_the_cube_followed() {
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mixed = Cube::solved().apply("R U2 F'");
        let mut screen = LiveScreen::staged(Arc::default(), Some(&mixed), None);
        let words = drawn(&mut screen, &ctx, 0.0);
        assert!(words.contains("Solution") && !words.contains("Fewest moves") && screen.cube.hint.is_none(), "{words}");
        screen.guide.choices.shown = true;
        let since = Instant::now();
        while screen.guide.plan().is_none() || screen.guide.searching() {
            // Only a hang takes so long: the tables take a minute where the tests are measured. [Claude Opus 5.6, 2026-12-26]
            assert!(since.elapsed() < Duration::from_secs(300), "no solution");
            drawn(&mut screen, &ctx, 0.1);
        }
        let words = drawn(&mut screen, &ctx, 0.2);
        assert!(words.contains("3 moves. There is no shorter solution") && words.contains("Turn the front side clockwise"), "{words}");
        assert_eq!(screen.cube.hint, Some((2, [true, false, false], 1.0)));
        // F, then U: the wrong one, then U2 more
        let play = |screen: &mut LiveScreen, moves: &[usize], time: f64| {
            screen.shared.lock().unwrap().confirmed = moves.to_vec();
            drawn(screen, &ctx, time);
            drawn(screen, &ctx, time)
        };
        assert!(play(&mut screen, &[6], 1.0).contains("Turn the top twice"));
        assert!(play(&mut screen, &[6, 9], 2.0).contains("That turn wasn't the next one"));
        assert!(play(&mut screen, &[6, 9, 11], 3.0).contains("Turn the top twice"));
        assert!(play(&mut screen, &[6, 9, 11, 0], 4.0).contains("The turn isn't finished yet"));
        assert!(play(&mut screen, &[6, 9, 11, 0, 0, 5], 5.0).contains("Your cube is solved"));
        // Hidden, it is not searched for any more; shown again, it is another one from where the cube is
        for shown in [false, true] {
            click(&mut screen, &ctx, "Solution");
            let there = screen.guide.searching() || screen.guide.plan().is_some();
            assert_eq!((screen.guide.choices.shown, there), (shown, shown));
        }
        screen.start_again();
        assert!(screen.guide.plan().is_none());
        // While the cube is not known there is nothing to solve
        let words = drawn(&mut screen, &ctx, 6.0);
        assert!(!words.contains("Fewest moves") && screen.cube.hint.is_none(), "{words}");
    }

    /// Breaks if a cube with other stickers is followed or drawn as the usual one, or one whose middles are alike is taken for
    /// one a camera can follow. [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn a_painted_cube_is_followed_as_what_it_is() {
        let file = std::env::temp_dir().join(format!("cubevision-live-{}", std::process::id())).join("solving.json");
        let keep = |look: State| {
            crate::choices::Choices { look: Some(look), shown: true, ..Default::default() }.save(&file).unwrap();
        };
        // Blue opposite white
        let look: State = std::array::from_fn(|i| [0, 1, 2, 5, 4, 3][i / 9]);
        keep(look);
        let ctx = egui::Context::default();
        theme::install(&ctx);
        let mixed = Cube::solved().apply("R U2 D'");
        let mut screen = LiveScreen::staged(Arc::default(), Some(&mixed), Some(file.clone()));
        let words = drawn(&mut screen, &ctx, 0.0);
        assert!(words.contains("Following the cube you painted"), "{words}");
        assert_eq!((screen.cube.look, screen.cube.cube()), (look, mixed));
        assert_eq!((screen.guide.colour(3), screen.guide.colour(5)), (5, 3));
        let mut twins = look;
        twins[27 + 4] = 0;
        keep(twins);
        let screen = LiveScreen::staged(Arc::default(), None, Some(file.clone()));
        assert!(screen.kind.is_usual());
        std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }

    /// Breaks if a reading thread that panicked is not told from one at work (the screen would freeze without a word).
    /// [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn a_reading_thread_that_died_is_noticed() {
        assert_eq!(died(None), None);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let _ = wait.recv();
        });
        assert_eq!(died(Some(&worker)), None);
        drop(go);
        let since = Instant::now();
        while died(Some(&worker)).is_none() {
            assert!(since.elapsed() < Duration::from_secs(10), "the end went unnoticed");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(died(Some(&worker)).as_deref(), Some(CRASHED));
    }
}
