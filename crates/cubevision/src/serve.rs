//! `cubevision serve`: a localhost API a speedcubing timer drives. The timer arms it with the scramble shown,
//! tells it when the solve starts and stops, and gets the solve's moves and CFOP splits back.
//!
//! The camera is read here, not by the browser: its frames go to the models as they come, during the solve
//! (a GPU reads them far faster than the camera gives them), so the result is ready a moment after the stop.
//!
//! - `POST /arm {"scramble"}`: the camera opens (if it is not open yet) and waits for this scramble's solve
//! - `POST /start`: the solve started now; the frames from a moment before on are read
//! - `POST /stop`: the solve stopped now; answers, once read and decoded, with the result. On a computer slower than its
//!   camera the frames wait, in memory and then on the disk, and are read after the stop: the answer takes that much longer
//! - `POST /cancel`: the solve under way is dropped
//! - `GET /status`: with `reading` (`framesLeft`, `secondsLeft`) while a solve's frames wait to be read, `GET /frame.jpg` (the camera's latest frame, to frame the cube), `GET /stream.mjpg` (the
//!   camera live, as an MJPEG stream an `<img>` shows, at half size)

use std::collections::VecDeque;
use std::io::Read as _;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cube_capture::{Camera as Capture, CameraRequest, CameraShape, Image, Shot, VideoOptions, VideoReader};
use cube_decode::pipeline::{AnalyzeOptions, VisionResult, analyze_readings};
use cube_infer::follow::Detector;
use cube_infer::light::Unlit;
use cube_infer::models::Models;
use cube_infer::output::Reader;
use cube_solves::How;
use serde_json::{Value, json};

use crate::colours::{colour, hold};
use crate::read::FrameLoop;
use crate::saving::Saver;
use crate::waiting::{Fate, Kept, LIMITS, Waiting};

/// Frames read from this long before the start: the timer is started a moment after the hands leave it
const PREROLL: Duration = Duration::from_millis(500);
/// And until this long after the stop: the camera shows a frame later than it happened
const POSTROLL: Duration = Duration::from_millis(400);
/// A solve longer than this is dropped (a stop that never came)
const LONGEST: Duration = Duration::from_secs(300);
/// The camera closes after this long without a word from the timer
const IDLE: Duration = Duration::from_secs(600);

#[derive(Clone, Debug)]
pub struct CameraConfig {
    /// /dev/video<index>
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// The part of the frame read, W:H:X:Y (None: all of it)
    pub crop: Option<(u32, u32, u32, u32)>,
    /// Set with v4l2-ctl before the camera opens (`name=value,name=value`): the camera forgets them unplugged
    pub controls: Option<String>,
    /// A video played at its own pace in place of the camera, to try it without one
    pub source: Option<std::path::PathBuf>,
}

pub struct ServeOptions {
    pub port: u16,
    /// The pages that may drive it (their Origin); requests from others are refused
    pub origins: Vec<String>,
    pub camera: CameraConfig,
}

/// The reader with the light learnt in live mode taken out: the timer's camera is the same one. Looked up for each solve, so
/// that what was just learnt counts. [Claude Opus 5.6, 2026-12-26]
fn unlit<R: Reader>(reader: R) -> Unlit<R> {
    Unlit { reader, light: crate::lamp::load(crate::lamp::file().as_deref()) }
}

/// Parses W:H:X:Y
pub fn parse_crop(text: &str) -> Result<(u32, u32, u32, u32)> {
    let parts: Vec<u32> = text.split(':').map(str::parse).collect::<std::result::Result<_, _>>().context("--crop is W:H:X:Y")?;
    match parts[..] {
        [w, h, x, y] if w > 0 && h > 0 => Ok((w, h, x, y)),
        _ => bail!("--crop is W:H:X:Y, four numbers, the size not 0"),
    }
}

impl CameraConfig {
    /// The size of the frames read: the crop, then at most 1280 wide as a video is read
    fn output(&self) -> (u32, u32) {
        let (w, h) = self.crop.map_or((self.width, self.height), |(w, h, _, _)| (w, h));
        if w <= 1280 {
            return (w, h);
        }
        (1280, ((h as f64 * 1280.0 / w as f64 / 2.0).round() as u32) * 2)
    }

    /// What: refuses a size that leaves frames of nothing. Why: reading an empty frame succeeds at once, so the
    /// camera's thread would spin and queue frames without end. [Claude Sonnet 5.5, 2026-12-10]
    fn check(&self) -> Result<()> {
        match self.output() {
            (0, _) | (_, 0) => bail!("--width, --height and --crop must leave a picture: a side of the frames read would be 0"),
            _ => Ok(()),
        }
    }
}

/// `/stop` gives up when nothing was read for this long: the decoder alone may take a minute, with no frame left to count
const STUCK: Duration = Duration::from_secs(120);
/// The longest the finding of a solve's moves is waited for: minutes on a slow computer, for a long solve
const FINDING: Duration = Duration::from_secs(900);
/// How often the terminal is told how much is left to read
const TOLD_EVERY: Duration = Duration::from_secs(2);

enum Msg {
    /// When it came, and the frame where it waits
    Frame(Instant, Kept),
    CameraEnded(String),
    Arm(String, Sender<Result<Value>>),
    /// When, and the solve's number among `Waiting`'s
    Start(Instant, u64, Sender<Result<Value>>),
    Stop(Instant, Sender<Result<Value>>),
    Cancel(Sender<Result<Value>>),
    Status(Sender<Result<Value>>),
}

/// The camera's latest frame, for the preview
type Latest = Arc<Mutex<Option<Shot>>>;

/// What: the camera that is open: the thread that reads its frames, or none in a test's stand-in. Why a flag and
/// a join: dropping it must let the camera go before the next one is opened, and the thread looks at the flag
/// every quarter of a second. [Claude Sonnet 5.5, 2026-12-18]
struct Camera {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Camera {
    /// A camera that reads nothing, for a test's stand-in
    #[cfg(test)]
    fn none() -> Camera {
        Camera { stop: Arc::default(), thread: None }
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What a frame source gives the pump
enum Next {
    Frame(Shot),
    /// Nothing yet: the source is asked again
    Idle,
    /// The source is over
    End,
}

/// Why the pump returned
#[derive(Debug, PartialEq, Eq)]
enum Pumped {
    /// The source ended or failed, with its words
    Source(String),
    /// Nobody listens any more
    Deaf,
    /// It was asked to stop
    Stopped,
}

/// What: asks `next` for frames and sends each on, as the latest and as a message; returns once the source ends or
/// fails, nobody listens, or `stop` is set. Why a closure: the camera and a video played in its place are two
/// sources of the same kind, and a test can drive it with frames made up. Why some are held back here: while the frames of
/// one solve are still being read, those after it belong to none, and only the last second of them may matter, to a solve
/// that starts next. [Claude Opus 5.6, 2026-12-23]
fn pump(mut next: impl FnMut() -> Result<Next>, to: &Sender<Msg>, latest: &Latest, stop: &AtomicBool, waiting: &Waiting) -> Pumped {
    let mut held: VecDeque<(Instant, Shot)> = VecDeque::new();
    while !stop.load(Ordering::Relaxed) {
        match next() {
            Ok(Next::Frame(shot)) => {
                *latest.lock().unwrap() = Some(shot.clone());
                let at = Instant::now();
                held.push_back((at, shot));
                let mut again = VecDeque::new();
                for (at, shot) in held.drain(..) {
                    match if again.is_empty() { waiting.keep(shot, at) } else { Err(shot) } {
                        Ok(kept) => {
                            if to.send(Msg::Frame(at, kept)).is_err() {
                                return Pumped::Deaf;
                            }
                        }
                        Err(shot) => again.push_back((at, shot)),
                    }
                }
                again.retain(|(then, _)| at.duration_since(*then) <= PREROLL * 2);
                held = again;
            }
            Ok(Next::Idle) => {}
            Ok(Next::End) => return Pumped::Source("the video ended".into()),
            Err(e) => return Pumped::Source(format!("{e:#}")),
        }
    }
    Pumped::Stopped
}

/// What: the part of a frame asked for (W:H:X:Y, cut to the frame) shrunk to `out` by taking the nearest pixels.
/// Why: a video played in place of the camera is read as filmed, and the camera's own crop and scale are done by
/// GStreamer; this is the cheap stand-in for the video, so no filter is asked of the video reader.
/// [Claude Sonnet 5.5, 2026-12-18]
fn cut(image: &Image, crop: Option<(u32, u32, u32, u32)>, (out_w, out_h): (u32, u32)) -> Image {
    // An empty frame cannot be cut (and `width - 1` below would underflow): handed on as it is
    if image.width == 0 || image.height == 0 {
        return image.clone();
    }
    let (x0, y0) = crop.map_or((0, 0), |(_, _, x, y)| ((x as usize).min(image.width - 1), (y as usize).min(image.height - 1)));
    let (w, h) = crop.map_or((image.width, image.height), |(w, h, _, _)| (w as usize, h as usize));
    let (w, h) = (w.min(image.width - x0).max(1), h.min(image.height - y0).max(1));
    let (out_w, out_h) = (out_w as usize, out_h as usize);
    let mut data = Vec::with_capacity(out_w * out_h * 4);
    for y in 0..out_h {
        let from = ((y0 + y * h / out_h) * image.width + x0) * 4;
        for x in 0..out_w {
            let at = from + (x * w / out_w) * 4;
            data.extend_from_slice(&image.data[at..at + 4]);
        }
    }
    Image { data, width: out_w, height: out_h, t: image.t }
}

/// What: sets the camera's controls with `v4l2-ctl`, and only notes a failure. Why: controls are an optional extra
/// (Linux has the program, the other systems do not); the camera is read without them. [Claude Sonnet 5.5, 2026-12-18]
fn set_controls(index: u32, controls: &str) -> bool {
    let device = format!("/dev/video{index}");
    match Command::new("v4l2-ctl").args(["-d", &device, &format!("--set-ctrl={controls}")]).status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            eprintln!("note: v4l2-ctl --set-ctrl={controls} failed ({s})");
            false
        }
        Err(e) => {
            eprintln!("note: cannot run v4l2-ctl ({e}): the camera's controls are left as they are");
            false
        }
    }
}

/// What: opens the camera (or the video that stands in for it) and starts the thread that reads its frames; the
/// first frame is waited for, so an error comes from here. Why `v4l2-ctl` stays: camera controls are an optional
/// extra, tried on any system and only noted when the program is missing or fails. Why GStreamer: it is the one
/// way every system's cameras are read. [Claude Sonnet 5.5, 2026-12-18]
fn open_camera(config: &CameraConfig, to: Sender<Msg>, latest: Latest, waiting: Waiting) -> Result<Camera> {
    if let Some(controls) = config.controls.as_ref().filter(|_| config.source.is_none()) {
        set_controls(config.index, controls);
    }
    let out = config.output();
    let stop = Arc::new(AtomicBool::new(false));
    let (name, thread) = match &config.source {
        Some(video) => {
            // As filmed, at its own pace; cut to the crop and size below
            let options = VideoOptions { max_width: None, realtime: true, ..VideoOptions::default() };
            let mut reader = VideoReader::open(video, &options)?;
            // The flag also ends a wait for a frame, so dropping this camera never waits for a stuck decoder
            reader.stop_when(stop.clone());
            let (crop, flag) = (config.crop, stop.clone());
            let thread = std::thread::spawn(move || {
                let next = || Ok(reader.next_image()?.map_or(Next::End, |image| Next::Frame(cut(&image, crop, out).into())));
                let ended = pump(next, &to, &latest, &flag, &waiting);
                said(ended, &to);
            });
            (video.display().to_string(), thread)
        }
        None => {
            let request = CameraRequest { index: config.index, width: config.width, height: config.height, fps: config.fps };
            let shape = CameraShape { crop: config.crop, out: Some(out) };
            let camera = Capture::open_shaped(&request, &shape)?;
            let name = camera.format().name.clone();
            let flag = stop.clone();
            let thread = std::thread::spawn(move || {
                let next = || Ok(camera.shot(Duration::from_millis(250))?.map_or(Next::Idle, Next::Frame));
                let ended = pump(next, &to, &latest, &flag, &waiting);
                said(ended, &to);
            });
            (name, thread)
        }
    };
    eprintln!("camera {name} open, read at {}×{}", out.0, out.1);
    Ok(Camera { stop, thread: Some(thread) })
}

/// What: tells the worker the camera is gone, unless it was asked to stop or nobody listens. Why: the timer would
/// otherwise wait for a camera that is no more. [Claude Sonnet 5.5, 2026-12-18]
fn said(ended: Pumped, to: &Sender<Msg>) {
    if let Pumped::Source(why) = ended {
        let _ = to.send(Msg::CameraEnded(format!("the camera stopped ({why})")));
    }
}

/// The JSON the timer gets: the moves and splits, times in ms from the timer's start
fn result(r: &VisionResult, mismatch: bool, start_at: f64, device: &str, seconds: f64, frames: usize, found: usize) -> Value {
    let full = crate::json::result(r, mismatch);
    let rec = &r.reconstruction;
    // The clock of the moves counts from the first frame read, PREROLL before the timer's start
    let first = rec.start - start_at;
    let steps: Vec<Value> = rec
        .splits
        .iter()
        .map(|s| {
            json!({
                "step": s.phase.name(), "end": first + s.end, "duration": s.duration,
                "recognition": s.recognition, "moves": s.moves, "alg": s.alg,
            })
        })
        .collect();
    let warning = if mismatch {
        Some("the scramble doesn't seem to match this solve")
    } else if !r.solved {
        Some("the moves found don't end on a solved cube, so some turns are missing")
    } else {
        None
    };
    json!({
        "solved": r.solved && !mismatch,
        "warning": warning,
        "agreement": full["agreement"],
        "firstMove": first,
        "time": rec.time,
        "moves": rec.moves,
        "tps": full["reconstruction"]["tps"],
        "pause": rec.pause,
        "solution": if mismatch { Value::Null } else { json!(rec.solution) },
        "steps": if mismatch { json!([]) } else { json!(steps) },
        "gaps": r.gaps.iter().map(|g| g - start_at).collect::<Vec<_>>(),
        "frames": frames,
        "cubeFound": found,
        "device": device,
        "seconds": seconds,
    })
}

/// What: a solve that was read whole goes to the saved ones, with the timer's own time. Why not the time of its turns: it is the
/// one the cuber saw on the timer. [Claude Opus 5.6, 2026-12-25]
fn keep(saver: Option<&Saver>, r: &VisionResult, scramble: &str, mismatch: bool, took: Duration, fps: u32) {
    let Some(saver) = saver.filter(|_| !mismatch) else { return };
    let from = (How::Timer, cube_solves::solve::now(), f64::from(fps.max(1)));
    match crate::finished::of_result(r, scramble, from, PREROLL.as_secs_f64() * 1000.0, took.as_secs_f64() * 1000.0) {
        Some(Ok(solve)) => saver.save(solve),
        Some(Err(e)) => eprintln!("the solve was not saved: {e:#}"),
        None => {}
    }
}

struct Armed {
    scramble: String,
    hold: &'static str,
}

/// What opens the camera: `open_camera`, or a stand-in in a test
type Opener = fn(&CameraConfig, Sender<Msg>, Latest, Waiting) -> Result<Camera>;

/// What: the detector and reader, driven by the messages: the frames, and the timer's words. Why: generic over the
/// two models and given the camera's opener so a test can drive it with stand-ins; `serve` passes the trained models
/// and `open_camera`. [Claude Sonnet 5.5, 2026-12-18]
fn work<D: Detector, R: Reader>(
    (detector, reader): (&mut D, &mut R),
    device: String,
    config: CameraConfig,
    (inbox, to_self): (Receiver<Msg>, Sender<Msg>),
    (latest, waiting): (Latest, Waiting),
    (open, saver): (Opener, Option<Saver>),
) {
    let mut camera: Option<Camera> = None;
    let mut camera_error: Option<String> = None;
    let mut armed: Option<Armed> = None;
    // As the camera sent them: most are dropped a second later, and need no picture made of them. [Claude Opus 5.6, 2026-12-25]
    let mut ring: VecDeque<(Instant, Shot)> = VecDeque::new();
    let mut heard = Instant::now();

    struct Solve<'m, D: Detector, R: Reader> {
        number: u64,
        frames: FrameLoop<&'m mut D, Unlit<&'m mut R>>,
        scramble: String,
        hold: &'static str,
        origin: Instant,
        stop: Option<(Instant, Sender<Result<Value>>)>,
        error: Option<anyhow::Error>,
    }
    let mut solve: Option<Solve<D, R>> = None;
    let mut told = Instant::now();

    loop {
        let message = match inbox.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => Some(m),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let now = Instant::now();
        // The solve ends once the frames after the stop are in, or the camera went quiet
        let ended = match (&solve, &message) {
            (Some(Solve { stop: Some((at, _)), .. }), Some(Msg::Frame(t, ..))) => *t > *at + POSTROLL,
            // Another word than a frame says nothing of the frames: they may wait behind it. [Claude Opus 5.6, 2026-12-23]
            (Some(Solve { stop: Some((at, _)), .. }), None | Some(Msg::CameraEnded(_))) => now > *at + POSTROLL + Duration::from_secs(1),
            _ => false,
        };
        if ended {
            let s = solve.take().expect("a solve");
            let (at, reply) = s.stop.expect("stopped");
            let answer = match s.error {
                Some(e) => Err(e),
                None => {
                    let decoding = Instant::now();
                    waiting.finding(true);
                    let read = s.frames.finish();
                    let options = AnalyzeOptions { hold: Some(s.hold.to_string()), ..AnalyzeOptions::default() };
                    match analyze_readings(&read.frames, &s.scramble, &options) {
                        None => Err(anyhow::anyhow!(
                            "no face of the cube could be read ({} frames, the cube found in {})",
                            read.frames.len(),
                            read.found
                        )),
                        Some(r) => {
                            let mismatch = crate::json::mismatch(&r);
                            let start_at = PREROLL.as_secs_f64() * 1000.0;
                            let seconds = decoding.elapsed().as_secs_f64();
                            eprintln!(
                                "solve read: {} frames, solved {}, {} moves, decoded in {seconds:.1} s",
                                read.frames.len(),
                                r.solved,
                                r.reconstruction.moves
                            );
                            keep(saver.as_ref(), &r, &s.scramble, mismatch, at.saturating_duration_since(s.origin + PREROLL), config.fps);
                            Ok(result(&r, mismatch, start_at, &device, seconds, read.frames.len(), read.found))
                        }
                    }
                }
            };
            waiting.finding(false);
            waiting.over(s.number);
            let _ = reply.send(answer);
        }
        // By when its frames came, not by when they are read: a slow computer may read a short solve for minutes. [Claude Opus 5.6, 2026-12-23]
        let filmed = if let Some(Msg::Frame(at, _)) = &message { *at } else { now };
        if let Some(s) = &solve
            && s.stop.is_none()
            && (waiting.left() == 0 || matches!(message, Some(Msg::Frame(..))))
            && filmed.saturating_duration_since(s.origin) > LONGEST
        {
            eprintln!("a solve ran past {} s without a stop: dropped", LONGEST.as_secs());
            waiting.over(s.number);
            solve = None;
        }
        if camera.is_some() && solve.is_none() && heard.elapsed() > IDLE {
            eprintln!("camera closed: nothing heard for {} s", IDLE.as_secs());
            camera = None;
            ring.clear();
            *latest.lock().unwrap() = None;
        }
        let Some(message) = message else { continue };
        if !matches!(message, Msg::Frame(..) | Msg::CameraEnded(_) | Msg::Status(_)) {
            heard = now;
        }
        match message {
            Msg::Frame(at, kept) => match &mut solve {
                // Filmed before the start's moment: held back by the camera's thread, and sent once the solve began
                Some(s) if at < s.origin => {}
                Some(s) if s.stop.as_ref().is_none_or(|(stop, _)| at <= *stop + POSTROLL) => {
                    // A solve that failed or was cancelled meanwhile is not read on: its frames only give their places back
                    if s.error.is_none() {
                        s.error = waiting.fate(s.number).map(|fate| match fate {
                            Fate::Cancelled => anyhow::anyhow!("the solve was cancelled"),
                            Fate::Failed(why) => anyhow::anyhow!("{why}"),
                        });
                    }
                    if s.error.is_none() {
                        let reading = Instant::now();
                        // A broken picture is no reason to lose the solve: the frames beside it show the same turn
                        let read = kept.image().and_then(|image| {
                            let Some(mut image) = image else { return Ok(()) };
                            image.t = at.duration_since(s.origin).as_secs_f64() * 1000.0;
                            s.frames.push(&image).map(drop)
                        });
                        waiting.read_in(reading.elapsed());
                        s.error = read.err();
                    }
                    let left = waiting.left();
                    if s.stop.is_some() && left > 0 && told.elapsed() > TOLD_EVERY {
                        told = Instant::now();
                        eprintln!("still reading the solve: {left} frames left, about {} s", waiting.time_left().as_secs() + 1);
                    }
                }
                _ => {
                    if let Some(shot) = kept.shot() {
                        ring.push_back((at, shot));
                    }
                    while ring.front().is_some_and(|(t, _)| at.duration_since(*t) > PREROLL * 2) {
                        ring.pop_front();
                    }
                }
            },
            Msg::CameraEnded(why) => {
                eprintln!("{why}");
                camera = None;
                camera_error = Some(why);
                ring.clear();
                *latest.lock().unwrap() = None;
            }
            Msg::Arm(scramble, reply) => {
                let answer = (|| -> Result<Value> {
                    crate::colours::scramble(&scramble)?;
                    if camera.is_none() {
                        camera = Some(open(&config, to_self.clone(), latest.clone(), waiting.clone())?);
                        camera_error = None;
                    }
                    armed = Some(Armed { scramble, hold: hold(colour("white")?, colour("green")?)? });
                    Ok(json!({ "armed": true }))
                })();
                let _ = reply.send(answer);
            }
            Msg::Start(at, number, reply) => {
                let answer = match (&armed, &camera) {
                    (None, _) => Err(anyhow::anyhow!("no scramble armed: POST /arm first")),
                    (_, None) => Err(anyhow::anyhow!("the camera is not open ({})", camera_error.as_deref().unwrap_or("arm again"))),
                    (Some(a), Some(_)) => {
                        // A solve under way is dropped: its stop never came
                        if let Some(dropped) = solve.take() {
                            waiting.over(dropped.number);
                            if let Some((_, reply)) = dropped.stop {
                                let _ = reply.send(Err(anyhow::anyhow!("another solve started")));
                            }
                        }
                        let origin = at.checked_sub(PREROLL).unwrap_or(at);
                        let mut s = Solve {
                            number,
                            frames: FrameLoop::new(&mut *detector, unlit(&mut *reader), &a.scramble, Some(a.hold), 1),
                            scramble: a.scramble.clone(),
                            hold: a.hold,
                            origin,
                            stop: None,
                            error: None,
                        };
                        for (t, shot) in ring.drain(..) {
                            if t < origin {
                                continue;
                            }
                            let read = shot.image().and_then(|image| {
                                let Some(mut image) = image else { return Ok(()) };
                                image.t = t.duration_since(origin).as_secs_f64() * 1000.0;
                                s.frames.push(&image).map(drop)
                            });
                            if let Err(e) = read {
                                s.error = Some(e);
                                break;
                            }
                        }
                        solve = Some(s);
                        Ok(json!({ "started": true }))
                    }
                };
                if answer.is_err() {
                    waiting.over(number);
                }
                let _ = reply.send(answer);
            }
            Msg::Stop(at, reply) => match &mut solve {
                Some(s) if s.stop.is_none() => s.stop = Some((at, reply)),
                _ => {
                    let _ = reply.send(Err(anyhow::anyhow!("no solve under way: POST /start first")));
                }
            },
            Msg::Cancel(reply) => {
                if let Some(dropped) = solve.take() {
                    waiting.over(dropped.number);
                    if let Some((_, reply)) = dropped.stop {
                        let _ = reply.send(Err(anyhow::anyhow!("the solve was cancelled")));
                    }
                }
                let _ = reply.send(Ok(json!({ "cancelled": true })));
            }
            Msg::Status(reply) => {
                let _ = reply.send(Ok(json!({
                    "device": device,
                    "camera": camera.is_some(),
                    "cameraError": camera_error,
                    "armed": armed.as_ref().map(|a| a.scramble.clone()),
                    "solving": solve.is_some(),
                })));
            }
        }
    }
}

fn allowed_origin(request: &tiny_http::Request, origins: &[String]) -> Result<Option<String>, ()> {
    let origin = request.headers().iter().find(|h| h.field.equiv("Origin")).map(|h| h.value.as_str().to_owned());
    match origin {
        None => Ok(None),
        Some(o) if origins.iter().any(|allowed| allowed == "*" || *allowed == o) => Ok(Some(o)),
        Some(_) => Err(()),
    }
}

/// What: whether a request was addressed to this computer, or to the site of a page that may drive the camera (one
/// that passes the requests on). Why: a web page can make its own name lead to 127.0.0.1 ("DNS rebinding"); the
/// browser then takes the answers for the page's own, sends no Origin, and the page could watch the camera. Its name
/// is still in Host. [Claude Opus 5.6, 2026-12-22]
fn allowed_host(host: Option<&str>, origins: &[String]) -> bool {
    let Some(host) = host else { return false };
    // Without the port; an IPv6 address keeps its brackets
    let name = |host: &str| match host.rfind(':') {
        Some(at) if !host[at..].contains(']') => host[..at].to_ascii_lowercase(),
        _ => host.to_ascii_lowercase(),
    };
    let host = name(host);
    ["localhost", "127.0.0.1", "[::1]"].contains(&host.as_str())
        || origins.iter().any(|origin| origin == "*" || origin.split_once("://").is_some_and(|(_, site)| name(site) == host))
}

fn header(name: &str, value: &str) -> tiny_http::Header {
    tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("a valid header")
}

fn respond(request: tiny_http::Request, origin: Option<String>, status: u16, body: Vec<u8>, kind: &str) {
    let mut response = tiny_http::Response::from_data(body).with_status_code(status).with_header(header("Content-Type", kind));
    response.add_header(header("Cache-Control", "no-store"));
    if let Some(origin) = origin {
        response.add_header(header("Access-Control-Allow-Origin", &origin));
        response.add_header(header("Vary", "Origin"));
    }
    let _ = request.respond(response);
}

fn reply_json(request: tiny_http::Request, origin: Option<String>, answer: Result<Value>) {
    match answer {
        Ok(value) => respond(request, origin, 200, value.to_string().into_bytes(), "application/json"),
        Err(e) => respond(request, origin, 409, json!({ "error": format!("{e:#}") }).to_string().into_bytes(), "application/json"),
    }
}

fn ask(to: &Sender<Msg>, make: impl FnOnce(Sender<Result<Value>>) -> Msg, wait: Duration) -> Result<Value> {
    let (tx, rx) = channel();
    to.send(make(tx)).map_err(|_| anyhow::anyhow!("the reader stopped"))?;
    rx.recv_timeout(wait).map_err(|_| anyhow::anyhow!("no answer within {} s", wait.as_secs()))?
}

/// What: the same for a stop, whose answer comes once every frame is read: it waits as long as the reading goes on. Why no
/// fixed time: a slow computer needs minutes, and the result was lost to a limit of two. [Claude Opus 5.6, 2026-12-23]
fn ask_until_read(to: &Sender<Msg>, make: impl FnOnce(Sender<Result<Value>>) -> Msg, waiting: &Waiting, stuck: Duration) -> Result<Value> {
    let (tx, rx) = channel();
    to.send(make(tx)).map_err(|_| anyhow::anyhow!("the reader stopped"))?;
    let (mut left, mut since) = (waiting.left(), Instant::now());
    let asked = Instant::now();
    loop {
        match rx.recv_timeout(stuck.min(Duration::from_millis(500))) {
            Ok(answer) => return answer,
            Err(RecvTimeoutError::Disconnected) => bail!("the reader stopped"),
            Err(RecvTimeoutError::Timeout) => {}
        }
        // Finding the moves counts as going on too: it has no frames to count, and may take longer than an answer is waited
        // for otherwise, so that arming the next solve failed meanwhile. Not for ever: it may be stuck itself. [Claude Opus 5.6, 2026-12-23]
        if waiting.left() != left || (waiting.is_finding() && asked.elapsed() < FINDING) {
            (left, since) = (waiting.left(), Instant::now());
        }
        if since.elapsed() >= stuck {
            bail!("no answer within {} s", stuck.as_secs());
        }
    }
}

/// What: the status, with how much of a solve waits to be read. Why not asked of the reader while frames wait: the question
/// would wait behind them, and the one thing to tell then is that it is still reading. [Claude Opus 5.6, 2026-12-23]
fn status(to: &Sender<Msg>, waiting: &Waiting, quick: Duration) -> Result<Value> {
    let left = waiting.left();
    if left <= BEHIND && !waiting.is_finding() {
        return ask(to, Msg::Status, quick);
    }
    let seconds = waiting.time_left().as_secs() + 1;
    Ok(json!({ "camera": true, "solving": true, "reading": { "framesLeft": left, "secondsLeft": seconds } }))
}

/// More frames waiting than this, and the reader is behind the camera: a third of a second
const BEHIND: usize = 10;

fn jpeg(image: &Image) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, 80).encode(&image.data, image.width as u16, image.height as u16, jpeg_encoder::ColorType::Rgba)?;
    Ok(out)
}

/// The image at half its size (every other pixel of every other row): enough to frame the cube
fn half(image: &Image) -> Image {
    let (width, height) = (image.width / 2, image.height / 2);
    let mut data = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        let row = &image.data[(y * 2 * image.width) * 4..][..image.width * 4];
        for x in 0..width {
            data.extend_from_slice(&row[x * 8..x * 8 + 4]);
        }
    }
    Image { data, width, height, t: image.t }
}

/// The camera's frames as a multipart MJPEG body, about ten a second; it ends once the camera has given no frame
/// for a while (the page then asks again)
struct Mjpeg {
    latest: Latest,
    part: Vec<u8>,
    at: usize,
    sent: Instant,
    /// When a frame was last sent, or the stream began
    shown: Instant,
}

const MJPEG_EVERY: Duration = Duration::from_millis(100);
const BOUNDARY: &str = "cubevisionframe";

impl std::io::Read for Mjpeg {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at == self.part.len() {
            let wait = MJPEG_EVERY.saturating_sub(self.sent.elapsed());
            std::thread::sleep(wait);
            self.sent = Instant::now();
            let shot = self.latest.lock().unwrap().clone();
            let Some(image) = shot.and_then(|shot| shot.image().ok().flatten()) else {
                if self.shown.elapsed() > Duration::from_secs(5) {
                    return Ok(0);
                }
                continue;
            };
            self.shown = Instant::now();
            let Ok(bytes) = jpeg(&half(&image)) else { continue };
            self.part = format!("--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n", bytes.len()).into_bytes();
            self.part.extend_from_slice(&bytes);
            self.part.extend_from_slice(b"\r\n");
            self.at = 0;
        }
        let n = out.len().min(self.part.len() - self.at);
        out[..n].copy_from_slice(&self.part[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

fn handle(mut request: tiny_http::Request, origins: &[String], to: &Sender<Msg>, (latest, waiting): (&Latest, &Waiting)) {
    // The moment of a start or stop is when it came, before anything else is done
    let at = Instant::now();
    let Ok(origin) = allowed_origin(&request, origins) else {
        respond(request, None, 403, b"{\"error\":\"this origin may not drive the camera\"}".to_vec(), "application/json");
        return;
    };
    let host = request.headers().iter().find(|h| h.field.equiv("Host")).map(|h| h.value.as_str());
    if !allowed_host(host, origins) {
        respond(request, None, 403, b"{\"error\":\"this address may not drive the camera: use localhost\"}".to_vec(), "application/json");
        return;
    }
    let method = request.method().clone();
    let path = request.url().split('?').next().unwrap_or("").to_owned();
    if method == tiny_http::Method::Options {
        let mut response = tiny_http::Response::empty(204);
        if let Some(origin) = origin {
            response.add_header(header("Access-Control-Allow-Origin", &origin));
            response.add_header(header("Access-Control-Allow-Methods", "GET, POST, OPTIONS"));
            response.add_header(header("Access-Control-Allow-Headers", "content-type"));
            response.add_header(header("Access-Control-Allow-Private-Network", "true"));
            response.add_header(header("Access-Control-Max-Age", "600"));
            response.add_header(header("Vary", "Origin"));
        }
        let _ = request.respond(response);
        return;
    }
    let quick = Duration::from_secs(20);
    match (method, path.as_str()) {
        (tiny_http::Method::Get, "/status") => reply_json(request, origin, status(to, waiting, quick)),
        (tiny_http::Method::Get, "/frame.jpg") => {
            let shot = latest.lock().unwrap().clone();
            match shot.and_then(|shot| shot.image().ok().flatten()).map(|i| jpeg(&i)) {
                Some(Ok(bytes)) => respond(request, origin, 200, bytes, "image/jpeg"),
                _ => respond(request, origin, 404, b"{\"error\":\"the camera is not open\"}".to_vec(), "application/json"),
            }
        }
        (tiny_http::Method::Get, "/stream.mjpg") => {
            let mut headers = vec![
                header("Content-Type", &format!("multipart/x-mixed-replace; boundary={BOUNDARY}")),
                header("Cache-Control", "no-store"),
            ];
            if let Some(origin) = origin {
                headers.push(header("Access-Control-Allow-Origin", &origin));
            }
            let body = Mjpeg { latest: latest.clone(), part: Vec::new(), at: 0, sent: Instant::now() - MJPEG_EVERY, shown: Instant::now() };
            let _ = request.respond(tiny_http::Response::new(tiny_http::StatusCode(200), headers, body, None, None));
        }
        (tiny_http::Method::Post, "/arm") => {
            let mut body = String::new();
            let scramble = request
                .as_reader()
                .take(4096)
                .read_to_string(&mut body)
                .ok()
                .and_then(|_| serde_json::from_str::<Value>(&body).ok())
                .and_then(|v| v["scramble"].as_str().map(str::to_owned));
            match scramble {
                // Armed for the next solve while this one is still read: answered in its turn
                Some(scramble) => reply_json(request, origin, ask_until_read(to, |r| Msg::Arm(scramble, r), waiting, quick)),
                None => reply_json(request, origin, Err(anyhow::anyhow!("the body is {{\"scramble\": \"…\"}}"))),
            }
        }
        // The camera's thread is told at once which frames to keep; the reader may still be busy with those before. [Claude Opus 5.6, 2026-12-23]
        (tiny_http::Method::Post, "/start") => {
            let number = waiting.start(at.checked_sub(PREROLL).unwrap_or(at));
            reply_json(request, origin, ask_until_read(to, |r| Msg::Start(at, number, r), waiting, quick));
        }
        (tiny_http::Method::Post, "/stop") => {
            waiting.stop(at + POSTROLL + Duration::from_millis(100));
            reply_json(request, origin, ask_until_read(to, |r| Msg::Stop(at, r), waiting, STUCK));
        }
        (tiny_http::Method::Post, "/cancel") => {
            waiting.cancel();
            reply_json(request, origin, ask_until_read(to, Msg::Cancel, waiting, quick));
        }
        _ => respond(request, origin, 404, b"{\"error\":\"not found\"}".to_vec(), "application/json"),
    }
}

pub fn serve(models: Models, options: ServeOptions) -> Result<()> {
    options.camera.check()?;
    let address = format!("127.0.0.1:{}", options.port);
    let server = tiny_http::Server::http(&address).map_err(|e| anyhow::anyhow!("cannot listen on {address}: {e}"))?;
    eprintln!("cubevision serve: http://{address} (models on {}), for {}", models.device.name(), options.origins.join(", "));
    let (to, inbox) = channel();
    let latest: Latest = Arc::new(Mutex::new(None));
    let cache = crate::platform::cache_dir(std::env::consts::OS, |name| std::env::var_os(name)).map(|dir| dir.join("cubevision"));
    let waiting = Waiting::new(LIMITS, cache);
    {
        let (to, latest, waiting, camera) = (to.clone(), latest.clone(), waiting.clone(), options.camera.clone());
        let saver = Saver::usual(|told| eprintln!("saved solves: {told}"));
        std::thread::spawn(move || {
            let mut models = models;
            let device = models.device.name().to_owned();
            work((&mut models.detector, &mut models.reader), device, camera, (inbox, to), (latest, waiting), (open_camera, saver));
        });
    }
    let origins = Arc::new(options.origins);
    for request in server.incoming_requests() {
        let (origins, to, latest, waiting) = (origins.clone(), to.clone(), latest.clone(), waiting.clone());
        std::thread::spawn(move || handle(request, &origins, &to, (&latest, &waiting)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::waiting::Limits;
    use cube_core::Cube;
    use cube_infer::follow::{Detection, Look};
    use cube_infer::output::ReaderOutput;
    use cube_infer::{BoxF, Frame};
    use std::io::Write as _;
    use std::net::TcpStream;

    const SCRAMBLE: &str = "R U2 F' L D2 B R' U F2 L'";
    /// Only what hangs takes so long: a computer busy with other tests was seen to need more than 10. [Claude Opus 5.6, 2026-12-26]
    const LONG: Duration = Duration::from_secs(60);

    fn config(width: usize, height: usize, crop: Option<(u32, u32, u32, u32)>) -> CameraConfig {
        CameraConfig { index: 0, width: width as u32, height: height as u32, fps: 30, crop, controls: None, source: None }
    }

    /// Stand-in detector: no cube when a frame's first byte is 0, an error when it is 1, a cube in the middle else.
    /// What breaks if it is wrong: every test below that reads frames. [Claude Sonnet 5.5, 2026-12-18]
    struct Middle;

    impl Detector for Middle {
        fn crop_margin(&self) -> f64 {
            1.5
        }

        fn look(&mut self, looks: &[Look]) -> Result<Vec<Option<Detection>>> {
            let mut found = Vec::new();
            for look in looks {
                let Frame { data, width, height } = *look.frame;
                if data[0] == 1 {
                    bail!("the detector failed");
                }
                found.push((data[0] != 0).then(|| Detection {
                    boxed: BoxF { x: width as f64 / 4.0, y: height as f64 / 4.0, w: width as f64 / 2.0, h: height as f64 / 2.0 },
                    score: 0.9,
                }));
            }
            Ok(found)
        }
    }

    /// Stand-in reader: reads the faces U, R and F of the scrambled cube, surely. Why: same idea as `Sure` in
    /// tests/read.rs, which a unit test of this file cannot import. [Claude Sonnet 5.5, 2026-12-18]
    struct Sure;

    impl Reader for Sure {
        fn size(&self) -> usize {
            16
        }

        fn ordered(&self) -> bool {
            true
        }

        fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
            let state = Cube::solved().apply(SCRAMBLE).colors();
            Ok(crops
                .iter()
                .map(|_| {
                    let mut stickers = vec![0.0; 6 * 9 * 7];
                    for face in 0..3 {
                        for cell in 0..9 {
                            stickers[(face * 9 + cell) * 7 + state[face * 9 + cell] as usize] = 1.0;
                        }
                    }
                    ReaderOutput {
                        present: [0.9, 0.9, 0.9, 0.0, 0.0, 0.0],
                        stickers,
                        turning: 0.1,
                        orientation: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                    }
                })
                .collect())
        }
    }

    /// The picture the preview would show
    fn shown(latest: &Latest) -> Option<Image> {
        latest.lock().unwrap().clone().and_then(|shot| shot.image().unwrap())
    }

    /// A frame of 64×48 that differs a little from the one before; `mark` goes in the first byte (see `Middle`)
    fn frame(i: usize, mark: u8) -> Image {
        let (width, height) = (64, 48);
        let mut data = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let v = if x < width / 2 { 200 } else { 40 } + ((x * 7 + y * 3 + i * 11) % 23) as u8;
                data.extend([v, v / 2, 255 - v, 255]);
            }
        }
        data[0] = mark;
        Image { data, width, height, t: i as f64 * 33.0 }
    }

    /// Breaks if a frame size of nothing gets through: the camera's thread would then spin and fill the memory.
    /// [Claude Sonnet 5.5, 2026-12-10]
    #[test]
    fn a_frame_size_of_nothing_is_refused() {
        let config = |width, height, crop| CameraConfig { index: 0, width, height, fps: 30, crop, controls: None, source: None };
        assert!(config(1280, 720, None).check().is_ok());
        assert!(config(0, 720, None).check().is_err());
        assert!(config(1280, 0, None).check().is_err());
        // So wide a crop that, shrunk to 1280, no row is left
        assert!(config(1280, 720, Some((10_000, 1, 0, 0))).check().is_err());
    }

    /// Breaks if a good --crop is refused or a bad one (not four numbers, a size of 0) gets through. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_crop_is_four_numbers() {
        assert_eq!(parse_crop("640:480:10:20").unwrap(), (640, 480, 10, 20));
        for bad in ["640:480:10", "a:b:c:d", "0:480:1:1", "640:0:1:1", "1:2:3:4:5", ""] {
            assert!(parse_crop(bad).is_err(), "{bad:?}");
        }
    }

    /// Breaks if the size read is not the crop's, or a wide picture is not shrunk to 1280 with an even height.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_size_read_is_the_crop_shrunk_to_1280() {
        assert_eq!(config(640, 480, None).output(), (640, 480));
        assert_eq!(config(1920, 1080, None).output(), (1280, 720));
        assert_eq!(config(1920, 1080, Some((400, 300, 5, 5))).output(), (400, 300));
        assert_eq!(config(1280, 720, Some((2560, 1441, 0, 0))).output(), (1280, 720));
    }

    /// Breaks if the part of a video's frame kept for a stand-in camera is not the one asked for (the crop), or its
    /// size, or a crop past the frame panics. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_frame_is_cut_and_shrunk() {
        // 4×4 frame whose pixel (x, y) is [x, y, 0, 255]
        let mut data = Vec::new();
        for y in 0..4u8 {
            for x in 0..4u8 {
                data.extend([x, y, 0, 255]);
            }
        }
        let image = Image { data, width: 4, height: 4, t: 9.0 };
        let whole = cut(&image, None, (4, 4));
        assert_eq!((whole.data == image.data, whole.t), (true, 9.0));
        // The 2×2 part at (1, 2), as it is
        let part = cut(&image, Some((2, 2, 1, 2)), (2, 2));
        assert_eq!(part.data.chunks(4).map(|p| (p[0], p[1])).collect::<Vec<_>>(), [(1, 2), (2, 2), (1, 3), (2, 3)]);
        // Shrunk to 1×1: its first pixel
        assert_eq!(cut(&image, Some((2, 2, 1, 2)), (1, 1)).data, [1, 2, 0, 255]);
        // A crop reaching past the frame, or starting outside it, is cut to the frame
        let past = cut(&image, Some((10, 10, 3, 3)), (2, 2));
        assert_eq!((past.width, past.height, past.data.len()), (2, 2, 16));
        assert_eq!(cut(&image, Some((2, 2, 9, 9)), (1, 1)).data, [3, 3, 0, 255]);
        // An empty frame is handed on, not cut (it would underflow)
        let empty = Image { data: Vec::new(), width: 0, height: 0, t: 1.0 };
        assert_eq!(cut(&empty, Some((2, 2, 0, 0)), (2, 2)), empty);
    }

    /// Breaks if the controls' program missing or failing stops the camera (it must only be noted), or a success
    /// is reported as a failure. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn camera_controls_that_cannot_be_set_are_only_noted() {
        // Device 99999 is nowhere: v4l2-ctl is missing here, or fails on it; either way, false and no panic
        assert!(!set_controls(99999, "brightness=1"));
    }

    /// Breaks if the timer's JSON loses its fields or its warning: a mismatched scramble must give no solution,
    /// and moves that do not end solved must say so. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_result_for_the_timer_has_its_fields_and_warnings() {
        let mut frames = FrameLoop::new(Middle, Sure, SCRAMBLE, None, 1);
        for i in 0..30 {
            frames.push(&frame(i, 200)).unwrap();
        }
        let read = frames.finish();
        let r = analyze_readings(&read.frames, SCRAMBLE, &AnalyzeOptions::default()).expect("faces were read");
        let ok = result(&r, false, 500.0, "cpu", 1.5, 30, 30);
        for key in ["solved", "warning", "agreement", "firstMove", "time", "moves", "tps", "pause", "solution", "steps", "gaps"] {
            assert!(ok.get(key).is_some(), "{key} missing: {ok}");
        }
        assert_eq!((ok["frames"].as_u64(), ok["cubeFound"].as_u64(), ok["device"].as_str()), (Some(30), Some(30), Some("cpu")));
        assert_eq!(ok["seconds"].as_f64(), Some(1.5));
        if !r.solved {
            assert!(ok["warning"].as_str().unwrap().contains("some turns are missing"), "{ok}");
        }
        let odd = result(&r, true, 500.0, "cpu", 1.5, 30, 30);
        assert_eq!((odd["solved"].as_bool(), odd["steps"].as_array().map(Vec::len)), (Some(false), Some(0)));
        assert!(odd["solution"].is_null());
        assert!(odd["warning"].as_str().unwrap().contains("scramble"), "{odd}");
    }

    /// Breaks if a timer's solve is not saved with the timer's own time and its scramble, or one that was not read whole is.
    /// [Claude Opus 5.6, 2026-12-25]
    #[test]
    fn a_timers_solve_is_saved() {
        let folder = std::env::temp_dir().join(format!("cubevision-serve-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let saver = Saver::start(folder.clone(), None, |_| ());
        let shown = crate::example::shown();
        let r = shown.result;
        let took = Duration::from_millis(61_230);
        keep(Some(&saver), &r, &shown.scramble, false, took, 30);
        keep(Some(&saver), &r, &shown.scramble, true, took, 30);
        keep(Some(&saver), &VisionResult { solved: false, ..r.clone() }, &shown.scramble, false, took, 30);
        keep(None, &r, &shown.scramble, false, took, 30);
        saver.finish();
        let kept = cube_solves::Shelf::new(folder.clone(), 10.0).open(0).unwrap().solves;
        assert_eq!(kept.len(), 1);
        assert_eq!((kept[0].ms, kept[0].how, kept[0].count()), (61_230, How::Timer, r.timed.len()));
        assert_eq!(kept[0].scramble(), shown.scramble);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Breaks if frames are not sent on as the latest and as messages, a source that ends or fails is not told with
    /// its words, a reader that went away does not stop the loop, or a stop flag is ignored.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn frames_are_pumped_from_a_source_until_it_ends() {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let stop = AtomicBool::new(false);
        let mut left = vec![Next::Frame(frame(1, 5).into()), Next::Idle, Next::Frame(frame(2, 5).into()), Next::End];
        left.reverse();
        let waiting = Waiting::new(LIMITS, None);
        let ended = pump(|| Ok(left.pop().expect("asked again after the end")), &to, &latest, &stop, &waiting);
        assert_eq!(ended, Pumped::Source("the video ended".into()));
        let frames: Vec<Image> =
            inbox.try_iter().filter_map(|m| if let Msg::Frame(_, kept) = m { kept.image().ok().flatten() } else { None }).collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(shown(&latest).map(|i| i.t), Some(frames[1].t));
        // A failing source: its words are kept
        let failed = pump(|| bail!("unplugged"), &to, &latest, &stop, &waiting);
        assert_eq!(failed, Pumped::Source("unplugged".into()));
        // Nobody listens: it stops at the first frame
        drop(inbox);
        assert_eq!(pump(|| Ok(Next::Frame(frame(3, 5).into())), &to, &latest, &stop, &waiting), Pumped::Deaf);
        // Asked to stop: not even asked for a frame
        stop.store(true, Ordering::Relaxed);
        assert_eq!(pump(|| bail!("not asked"), &to, &latest, &stop, &waiting), Pumped::Stopped);
    }

    /// A camera of 500 frames a second, counted, for a reader far slower than it
    static FILMED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn quick_camera(_: &CameraConfig, to: Sender<Msg>, latest: Latest, waiting: Waiting) -> Result<Camera> {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::spawn(move || {
            let next = || {
                std::thread::sleep(Duration::from_millis(2));
                let n = FILMED.fetch_add(1, Ordering::Relaxed);
                Ok(Next::Frame(frame(n, 200).into()))
            };
            pump(next, &to, &latest, &flag, &waiting);
        });
        Ok(Camera { stop, thread: Some(thread) })
    }

    /// As `Sure`, but it takes its time: five times the camera's, and each frame is read twice, as in a mirror too. No longer: some 250
    /// frames wait by the time the solve stops, and with 20 ms the answer came after the client had left. [Claude Opus 5.6, 2026-12-26]
    struct Slow;

    impl Reader for Slow {
        fn size(&self) -> usize {
            Sure.size()
        }
        fn ordered(&self) -> bool {
            Sure.ordered()
        }
        fn read(&mut self, crops: &[&[u8]]) -> Result<Vec<ReaderOutput>> {
            std::thread::sleep(Duration::from_millis(10));
            Sure.read(crops)
        }
    }

    /// What: a server whose reader is slower than its camera, five frames of memory and `disk` more on the disk; its address
    fn slow_server(name: &str, disk: u64) -> (std::net::SocketAddr, Waiting, std::path::PathBuf) {
        let bytes = frame(0, 5).data.len() as u64;
        let folder = std::env::temp_dir().join(format!("cubevision-serve-{}-{name}", std::process::id()));
        let waiting = Waiting::new(Limits { memory: bytes * 5, disk: bytes * disk, leave: 0 }, Some(folder.clone()));
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        {
            let (to, latest, waiting) = (to.clone(), latest.clone(), waiting.clone());
            std::thread::spawn(move || {
                work((&mut Middle, &mut Slow), "test".into(), config(64, 48, None), (inbox, to), (latest, waiting), (quick_camera, None));
            });
        }
        let told = waiting.clone();
        std::thread::spawn(move || {
            for request in server.incoming_requests() {
                let (to, latest, waiting) = (to.clone(), latest.clone(), waiting.clone());
                std::thread::spawn(move || handle(request, &[], &to, (&latest, &waiting)));
            }
        });
        (addr, told, folder)
    }

    /// Waits until something is so. Why not a fixed time: how much is filmed in one depends on the computer.
    /// [Claude Opus 5.6, 2026-12-26]
    fn until(what: &str, so: impl Fn() -> bool) {
        let since = Instant::now();
        while !so() {
            assert!(since.elapsed() < Duration::from_secs(20), "{what}: not within 20 seconds");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Breaks if a reader slower than the camera loses frames of a solve, `/status` does not say at once that it is still
    /// reading, a next solve cannot be armed meanwhile, a full disk is not told, or a cancelled solve is read on.
    /// One test for all: the camera's count is shared. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_slow_computer_reads_every_frame_later() {
        let (addr, waiting, folder) = slow_server("whole", 5000);
        let arm = post("/arm", &format!("{{\"scramble\": \"{SCRAMBLE}\"}}"));
        assert!(http(addr, &arm).starts_with("HTTP/1.1 200"));
        assert!(http(addr, &post("/start", "")).contains("\"started\":true"));
        let before = FILMED.load(Ordering::Relaxed);
        until("filming", || FILMED.load(Ordering::Relaxed) > before + 60 && waiting.left() > 20);
        let during = FILMED.load(Ordering::Relaxed) - before;
        let stopped = std::thread::spawn(move || http(addr, &post("/stop", "")));
        std::thread::sleep(Duration::from_millis(100));
        let asked = Instant::now();
        let status = http(addr, &get("/status", ""));
        assert!(status.contains("framesLeft") && status.contains("secondsLeft") && status.contains("\"solving\":true"), "{status}");
        assert!(asked.elapsed() < Duration::from_secs(1), "the status waited behind the frames");
        // Armed for the next one while this one is read
        let armed = std::thread::spawn(move || http(addr, &arm));
        let answer = stopped.join().unwrap();
        assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
        let read: Value = serde_json::from_str(answer.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let read = read["frames"].as_u64().unwrap() as usize;
        assert!(during > 60 && read >= during, "{read} frames read of the {during} and more that were filmed");
        assert!(armed.join().unwrap().starts_with("HTTP/1.1 200"));

        // Cancelled: over at once, though its frames would take seconds
        assert!(http(addr, &post("/start", "")).contains("\"started\":true"));
        until("frames waiting to be read", || waiting.left() > 20);
        let asked = Instant::now();
        assert!(http(addr, &post("/cancel", "")).contains("\"cancelled\":true"));
        assert!(asked.elapsed() < Duration::from_millis(900), "{:?}: its frames were read on", asked.elapsed());
        assert_eq!(std::fs::read_dir(&folder).map_or(0, |files| if cfg!(windows) { 0 } else { files.count() }), 0, "no file to be seen");

        // No room for the frames: the solve says so, and the next one is not harmed
        let (addr, _, full) = slow_server("full", 10);
        assert!(http(addr, &post("/arm", &format!("{{\"scramble\": \"{SCRAMBLE}\"}}"))).starts_with("HTTP/1.1 200"));
        assert!(http(addr, &post("/start", "")).contains("\"started\":true"));
        let before = FILMED.load(Ordering::Relaxed);
        until("filming more than fits", || FILMED.load(Ordering::Relaxed) > before + 60);
        let failed = http(addr, &post("/stop", ""));
        assert!(failed.starts_with("HTTP/1.1 409") && failed.contains("cannot be kept"), "{failed}");
        assert!(http(addr, &post("/start", "")).contains("\"started\":true"));
        std::thread::sleep(Duration::from_millis(15));
        let short = http(addr, &post("/stop", ""));
        assert!(!short.contains("the solve was cancelled"), "{short}");
        for dir in [folder, full] {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Breaks if a page that made its own name lead to this computer could watch the camera, or the timer's own
    /// requests are refused. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn a_request_must_be_addressed_to_this_computer() {
        let origins = ["https://timer.test:8443".to_string()];
        for host in ["localhost", "localhost:4731", "LOCALHOST:4731", "127.0.0.1:4731", "[::1]:4731", "[::1]", "timer.test"] {
            assert!(allowed_host(Some(host), &origins), "{host}");
        }
        for host in ["evil.test:4731", "localhost.evil.test", "127.0.0.1.evil.test:4731", ""] {
            assert!(!allowed_host(Some(host), &origins), "{host}");
        }
        assert!(!allowed_host(None, &origins));
        // Any page may drive it: whatever its name
        assert!(allowed_host(Some("evil.test"), &["*".to_string()]));
    }

    /// Breaks if the worker is not told the camera is gone (the timer would wait for it), or is told when it was
    /// itself that stopped it. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_worker_is_told_a_camera_is_gone() {
        let (to, inbox) = channel();
        said(Pumped::Source("unplugged".into()), &to);
        said(Pumped::Stopped, &to);
        said(Pumped::Deaf, &to);
        let told: Vec<String> = inbox.try_iter().filter_map(|m| if let Msg::CameraEnded(why) = m { Some(why) } else { None }).collect();
        assert_eq!(told, ["the camera stopped (unplugged)"]);
    }

    /// A tiny video made by GStreamer (20 frames, 128×96, h264), once for all the tests that need one.
    fn tiny_video() -> std::path::PathBuf {
        static MADE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
        MADE.get_or_init(|| {
            use gstreamer::prelude::*;
            cube_capture::init().unwrap();
            let path = std::env::temp_dir().join(format!("cubevision-serve-{}.mp4", std::process::id()));
            let launch = format!(
                "videotestsrc num-buffers=20 pattern=ball ! video/x-raw,width=128,height=96,framerate=30/1 ! videoconvert ! \
                 x264enc tune=zerolatency speed-preset=ultrafast ! h264parse ! mp4mux faststart=true ! filesink location=\"{}\"",
                path.display().to_string().replace('\\', "/")
            );
            let pipeline = gstreamer::parse::launch(&launch).unwrap();
            pipeline.set_state(gstreamer::State::Playing).unwrap();
            let done = pipeline.bus().unwrap().timed_pop_filtered(gstreamer::ClockTime::from_seconds(60), &[gstreamer::MessageType::Eos]);
            pipeline.set_state(gstreamer::State::Null).unwrap();
            assert!(done.is_some(), "the test video was not written");
            path
        })
        .clone()
    }

    /// Breaks if a video played in place of the camera is not read at its own pace, cut to the crop and size
    /// asked, sent frame by frame, and then reported as ended; or if dropping the camera does not let it go.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_video_stands_in_for_the_camera() {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let config = CameraConfig { source: Some(tiny_video()), ..config(128, 96, Some((64, 48, 8, 8))) };
        let started = Instant::now();
        let camera = open_camera(&config, to, latest.clone(), Waiting::new(LIMITS, None)).unwrap();
        let mut frames = 0;
        let ended = loop {
            match inbox.recv_timeout(LONG).expect("the video ends with a word") {
                Msg::Frame(_, kept) => {
                    let image = kept.image().unwrap().unwrap();
                    assert_eq!((image.width, image.height, image.data.len()), (64, 48, 64 * 48 * 4));
                    frames += 1;
                }
                Msg::CameraEnded(why) => break why,
                _ => panic!("another message"),
            }
        };
        assert_eq!(frames, 20);
        assert!(started.elapsed() > Duration::from_millis(400), "twenty frames at 30 fps took {:?}", started.elapsed());
        assert_eq!(ended, "the camera stopped (the video ended)");
        assert_eq!(shown(&latest).map(|i| i.width), Some(64));
        drop(camera);
    }

    /// Breaks if dropping a camera whose video is still playing hangs, or leaves its thread running.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_camera_dropped_while_reading_lets_go() {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let config = CameraConfig { source: Some(tiny_video()), ..config(128, 96, None) };
        let camera = open_camera(&config, to, latest, Waiting::new(LIMITS, None)).unwrap();
        assert!(matches!(inbox.recv_timeout(LONG), Ok(Msg::Frame(..))));
        let dropped = Instant::now();
        drop(camera);
        assert!(dropped.elapsed() < Duration::from_secs(5));
        // The thread is joined, not detached: it held the only sender, so once the frames sent before are read out
        // the channel is closed at once (a thread still running would leave it open)
        loop {
            match inbox.try_recv() {
                Ok(_) => {}
                Err(e) => {
                    assert_eq!(e, std::sync::mpsc::TryRecvError::Disconnected, "the camera's thread is still running");
                    break;
                }
            }
        }
    }

    /// Breaks if a stand-in video that cannot be read is not said at opening, with its name.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_video_that_cannot_be_read_is_reported_at_once() {
        let (to, _inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let missing = CameraConfig { source: Some("no-such-video.mp4".into()), ..config(64, 48, None) };
        let error = open_camera(&missing, to, latest, Waiting::new(LIMITS, None)).err().expect("no such video");
        assert!(format!("{error:#}").contains("no-such-video.mp4"), "{error:#}");
    }

    /// Breaks if the preview is not a half-size picture of every other pixel, or the JPEG does not start as one.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_preview_is_half_size_and_a_jpeg() {
        let mut data = Vec::new();
        for y in 0..4u8 {
            for x in 0..6u8 {
                data.extend([x, y, 0, 255]);
            }
        }
        let small = half(&Image { data, width: 6, height: 4, t: 7.0 });
        assert_eq!((small.width, small.height, small.t), (3, 2, 7.0));
        assert_eq!(&small.data[..8], &[0, 0, 0, 255, 2, 0, 0, 255]);
        assert_eq!(&small.data[12..16], &[0, 2, 0, 255]);
        let bytes = jpeg(&frame(0, 200)).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
    }

    /// Breaks if the live stream does not give multipart JPEG parts in small reads, or does not end when the camera
    /// has been quiet for long. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_live_stream_gives_parts_and_ends_when_quiet() {
        let latest: Latest = Arc::new(Mutex::new(Some(frame(0, 200).into())));
        let mut stream = Mjpeg { latest: latest.clone(), part: Vec::new(), at: 0, sent: Instant::now(), shown: Instant::now() };
        let mut head = [0u8; 40];
        let n = std::io::Read::read(&mut stream, &mut head).unwrap();
        assert_eq!(n, 40);
        assert_eq!(&head[..], &format!("--{BOUNDARY}\r\nContent-Type: image/jpeg").as_bytes()[..40]);
        // The rest of the part comes in further reads
        let mut rest = [0u8; 100_000];
        assert!(std::io::Read::read(&mut stream, &mut rest).unwrap() > 0);
        *latest.lock().unwrap() = None;
        let quiet = Instant::now().checked_sub(Duration::from_secs(6)).unwrap_or_else(Instant::now);
        let mut ended = Mjpeg { latest, part: Vec::new(), at: 0, sent: Instant::now(), shown: quiet };
        if quiet.elapsed() > Duration::from_secs(5) {
            assert_eq!(std::io::Read::read(&mut ended, &mut rest).unwrap(), 0);
        }
    }

    /// Breaks if a worker that is gone or silent is not reported to the page as an error. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn asking_a_worker_that_is_gone_or_silent_is_an_error() {
        let (to, inbox) = channel();
        let silent = ask(&to, Msg::Status, Duration::from_millis(20)).unwrap_err();
        assert!(format!("{silent}").contains("no answer"), "{silent}");
        drop(inbox);
        let gone = ask(&to, Msg::Status, Duration::from_millis(20)).unwrap_err();
        assert!(format!("{gone}").contains("reader stopped"), "{gone}");
    }

    /// Breaks if a next solve cannot be armed while the moves of the last one are found, or a reader that is stuck is waited
    /// for all the same. [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn an_answer_is_waited_for_while_the_moves_are_found() {
        let waiting = Waiting::new(LIMITS, None);
        let (to, inbox) = channel::<Msg>();
        let finder = waiting.clone();
        waiting.finding(true);
        let worker = std::thread::spawn(move || {
            let Ok(Msg::Arm(_, reply)) = inbox.recv() else { panic!("armed") };
            std::thread::sleep(Duration::from_millis(400));
            finder.finding(false);
            reply.send(Ok(json!({ "armed": true }))).unwrap();
            // The next question is never answered
            let _kept = inbox.recv();
            std::thread::sleep(Duration::from_millis(400));
        });
        let short = Duration::from_millis(100);
        assert_eq!(ask_until_read(&to, |r| Msg::Arm(SCRAMBLE.into(), r), &waiting, short).unwrap()["armed"], true);
        let stuck = ask_until_read(&to, |r| Msg::Arm(SCRAMBLE.into(), r), &waiting, short).unwrap_err();
        assert!(format!("{stuck}").contains("no answer"), "{stuck}");
        worker.join().unwrap();
    }

    /// One HTTP exchange on the connection: the whole answer as text (the server closes after it)
    fn http(addr: std::net::SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(LONG)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut answer = Vec::new();
        let _ = stream.read_to_end(&mut answer);
        String::from_utf8_lossy(&answer).into_owned()
    }

    fn get(path: &str, extra: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{extra}\r\n")
    }

    fn post(path: &str, body: &str) -> String {
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len())
    }

    /// Breaks if a route answers wrongly, an origin that may not drive the camera is let in, or CORS headers are
    /// missing for one that may. The worker is a stand-in that answers every message. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn the_routes_answer_and_the_origin_is_checked() {
        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let (to, inbox) = channel::<Msg>();
        let latest: Latest = Arc::new(Mutex::new(None));
        std::thread::spawn(move || {
            for message in inbox {
                let _ = match message {
                    Msg::Status(r) => r.send(Ok(json!({ "camera": false }))),
                    Msg::Arm(scramble, r) => r.send(Ok(json!({ "armed": scramble }))),
                    Msg::Start(_, _, r) => r.send(Ok(json!({ "started": true }))),
                    Msg::Stop(_, r) => r.send(Err(anyhow::anyhow!("no solve under way"))),
                    Msg::Cancel(r) => r.send(Ok(json!({ "cancelled": true }))),
                    Msg::Frame(..) | Msg::CameraEnded(_) => Ok(()),
                };
            }
        });
        let origins = Arc::new(vec!["https://timer.test".to_string()]);
        {
            let (to, latest) = (to.clone(), latest.clone());
            std::thread::spawn(move || {
                for request in server.incoming_requests() {
                    let (origins, to, latest) = (origins.clone(), to.clone(), latest.clone());
                    std::thread::spawn(move || handle(request, &origins, &to, (&latest, &Waiting::new(LIMITS, None))));
                }
            });
        }
        let allowed = "Origin: https://timer.test\r\n";

        let status = http(addr, &get("/status?x=1", allowed));
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        assert!(status.to_lowercase().contains("access-control-allow-origin: https://timer.test"), "{status}");
        assert!(status.contains("\"camera\":false"), "{status}");
        // No Origin header (curl): allowed, no CORS header
        assert!(!http(addr, &get("/status", "")).to_lowercase().contains("access-control-allow-origin"));
        let refused = http(addr, &get("/status", "Origin: https://evil.test\r\n"));
        assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
        // A page whose name was made to lead here: no Origin, its own name in Host
        let rebound = http(addr, &get("/frame.jpg", "").replace("Host: localhost", "Host: evil.test"));
        assert!(rebound.starts_with("HTTP/1.1 403"), "{rebound}");

        let preflight = http(addr, &format!("OPTIONS /arm HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{allowed}\r\n"));
        assert!(preflight.starts_with("HTTP/1.1 204"), "{preflight}");
        assert!(preflight.to_lowercase().contains("access-control-allow-methods: get, post, options"), "{preflight}");
        assert!(http(addr, "OPTIONS /arm HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").starts_with("HTTP/1.1 204"));

        assert!(http(addr, &get("/frame.jpg", "")).starts_with("HTTP/1.1 404"));
        *latest.lock().unwrap() = Some(frame(0, 200).into());
        let picture = http(addr, &get("/frame.jpg", allowed));
        assert!(picture.starts_with("HTTP/1.1 200") && picture.contains("image/jpeg"), "{picture:.200}");

        let armed = http(addr, &post("/arm", &format!("{{\"scramble\": \"{SCRAMBLE}\"}}")));
        assert!(armed.starts_with("HTTP/1.1 200") && armed.contains(SCRAMBLE), "{armed}");
        for body in ["not json", "{}", "{\"scramble\": 4}"] {
            let bad = http(addr, &post("/arm", body));
            assert!(bad.starts_with("HTTP/1.1 409") && bad.contains("\"error\""), "{bad}");
        }
        assert!(http(addr, &post("/start", "")).contains("\"started\":true"));
        let stopped = http(addr, &post("/stop", ""));
        assert!(stopped.starts_with("HTTP/1.1 409") && stopped.contains("no solve under way"), "{stopped}");
        assert!(http(addr, &post("/cancel", "")).contains("\"cancelled\":true"));
        assert!(http(addr, &get("/nothing", "")).starts_with("HTTP/1.1 404"));

        // The live stream: a multipart answer that starts with a part
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(LONG)).unwrap();
        stream.write_all(get("/stream.mjpg", allowed).as_bytes()).unwrap();
        let mut first = vec![0u8; 400];
        stream.read_exact(&mut first).unwrap();
        let first = String::from_utf8_lossy(&first).to_lowercase();
        assert!(first.contains("multipart/x-mixed-replace; boundary=cubevisionframe"), "{first}");
    }

    /// What it drives: `work` with stand-in models and a camera that has no process
    struct Rig {
        to: Sender<Msg>,
        latest: Latest,
    }

    fn fake_camera(_: &CameraConfig, _: Sender<Msg>, _: Latest, _: Waiting) -> Result<Camera> {
        Ok(Camera::none())
    }

    fn no_camera(_: &CameraConfig, _: Sender<Msg>, _: Latest, _: Waiting) -> Result<Camera> {
        bail!("no camera here")
    }

    /// Starts `work` on a thread of its own, as `serve` does. The thread ends with the process: `work` keeps a sender
    /// to itself, so its inbox never closes. Why: unknown whether `serve` needs it ended, none ever ends it.
    fn rig(open: Opener) -> Rig {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let (to_self, latest_work) = (to.clone(), latest.clone());
        std::thread::spawn(move || {
            let (mut detector, mut reader) = (Middle, Sure);
            work(
                (&mut detector, &mut reader),
                "test".to_string(),
                config(64, 48, None),
                (inbox, to_self),
                (latest_work, Waiting::new(LIMITS, None)),
                (open, None),
            );
        });
        Rig { to, latest }
    }

    impl Rig {
        fn ask(&self, make: impl FnOnce(Sender<Result<Value>>) -> Msg) -> Result<Value> {
            ask(&self.to, make, LONG)
        }

        fn arm(&self) -> Result<Value> {
            self.ask(|r| Msg::Arm(SCRAMBLE.to_string(), r))
        }

        /// A solve from `at` for a second, a frame every 33 ms, the stop and the first frame after its post-roll
        /// with `mark` in each frame (see `Middle`); the answer to the stop
        fn solve(&self, at: Instant, mark: u8) -> Result<Value> {
            assert_eq!(self.ask(|r| Msg::Start(at, 1, r)).unwrap()["started"], true);
            for i in 0..30 {
                self.to.send(Msg::Frame(at + Duration::from_millis(i * 33), frame(i as usize, mark).into())).unwrap();
            }
            let stop = at + Duration::from_secs(1);
            let (tx, rx) = channel();
            self.to.send(Msg::Stop(stop, tx)).unwrap();
            self.to.send(Msg::Frame(stop + POSTROLL + Duration::from_millis(10), frame(31, mark).into())).unwrap();
            rx.recv_timeout(LONG).expect("an answer to the stop")
        }
    }

    /// Breaks if the worker lets a solve start before a scramble is armed or a camera is open, accepts a bad
    /// scramble, or does not say why the camera is closed. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_solve_needs_a_scramble_and_a_camera() {
        let rig = rig(no_camera);
        let early = rig.ask(|r| Msg::Start(Instant::now(), 1, r)).unwrap_err();
        assert!(format!("{early}").contains("no scramble armed"), "{early}");
        let bad = rig.ask(|r| Msg::Arm("Q Q".to_string(), r)).unwrap_err();
        assert!(!format!("{bad}").is_empty());
        let closed = rig.arm().unwrap_err();
        assert!(format!("{closed}").contains("no camera here"), "{closed}");
        let status = rig.ask(Msg::Status).unwrap();
        assert_eq!((status["camera"].as_bool(), status["armed"].is_null(), status["solving"].as_bool()), (Some(false), true, Some(false)));
        assert_eq!(status["device"], "test");
    }

    /// Breaks if the worker does not read a solve from the frames it is given and answer the stop with the moves
    /// found, using the frames from before the start too. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_solve_is_read_from_the_frames_and_answered_at_the_stop() {
        let rig = rig(fake_camera);
        assert_eq!(rig.arm().unwrap()["armed"], true);
        let status = rig.ask(Msg::Status).unwrap();
        assert_eq!((status["camera"].as_bool(), status["armed"].as_str()), (Some(true), Some(SCRAMBLE)));
        // Frames before the start wait in the ring: the old one is dropped, the one in the pre-roll is read
        let now = Instant::now() + Duration::from_secs(10);
        for (i, back) in [2000u64, 1500, 300].into_iter().enumerate() {
            rig.to.send(Msg::Frame(now - Duration::from_millis(back), frame(i, 200).into())).unwrap();
        }
        let answer = rig.solve(now, 200).expect("the solve is read");
        assert!(answer["frames"].as_u64().unwrap() >= 30, "{answer}");
        assert_eq!(answer["device"], "test");
        assert!(answer["cubeFound"].as_u64().unwrap() > 0);
        assert_eq!(rig.ask(Msg::Status).unwrap()["solving"], false);
        // Stopping with no solve under way, and cancelling a solve that is
        let none = rig.ask(|r| Msg::Stop(Instant::now(), r)).unwrap_err();
        assert!(format!("{none}").contains("no solve under way"), "{none}");
        assert_eq!(rig.ask(|r| Msg::Start(Instant::now(), 1, r)).unwrap()["started"], true);
        assert_eq!(rig.ask(Msg::Status).unwrap()["solving"], true);
        // A start while one is under way drops the first
        assert_eq!(rig.ask(|r| Msg::Start(Instant::now(), 1, r)).unwrap()["started"], true);
        assert_eq!(rig.ask(Msg::Cancel).unwrap()["cancelled"], true);
        assert_eq!(rig.ask(Msg::Status).unwrap()["solving"], false);
    }

    /// Breaks if a solve in which no cube was found does not answer with an error saying so, or a failing model
    /// is hidden from the timer. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_solve_with_no_cube_or_a_failing_model_answers_an_error() {
        let rig = rig(fake_camera);
        rig.arm().unwrap();
        assert!(rig.solve(Instant::now() + Duration::from_secs(10), 200).is_ok(), "a cube in the middle is read");
        let nothing = rig.solve(Instant::now() + Duration::from_secs(20), 0).unwrap_err();
        assert!(format!("{nothing}").contains("no face of the cube could be read"), "{nothing}");
        let failed = rig.solve(Instant::now() + Duration::from_secs(30), 1).unwrap_err();
        assert!(format!("{failed}").contains("the detector failed"), "{failed}");
    }

    /// Breaks if a stop whose frames never come is not answered after a moment (the camera went quiet).
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_stop_is_answered_when_the_camera_goes_quiet() {
        let rig = rig(fake_camera);
        rig.arm().unwrap();
        let now = Instant::now();
        assert_eq!(rig.ask(|r| Msg::Start(now, 1, r)).unwrap()["started"], true);
        let (tx, rx) = channel();
        rig.to.send(Msg::Stop(now, tx)).unwrap();
        let answer = rx.recv_timeout(LONG).expect("an answer");
        assert!(format!("{}", answer.unwrap_err()).contains("no face of the cube could be read"));
    }

    /// Breaks if a camera that ended is not noted, or the preview keeps its last frame after it. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_camera_that_ended_is_noted_and_the_preview_cleared() {
        let rig = rig(fake_camera);
        rig.arm().unwrap();
        *rig.latest.lock().unwrap() = Some(frame(0, 200).into());
        rig.to.send(Msg::CameraEnded("the camera stopped (unplugged)".to_string())).unwrap();
        let status = rig.ask(Msg::Status).unwrap();
        assert_eq!((status["camera"].as_bool(), status["cameraError"].as_str()), (Some(false), Some("the camera stopped (unplugged)")));
        assert!(rig.latest.lock().unwrap().is_none());
        let start = rig.ask(|r| Msg::Start(Instant::now(), 1, r)).unwrap_err();
        assert!(format!("{start}").contains("unplugged"), "{start}");
    }
}
