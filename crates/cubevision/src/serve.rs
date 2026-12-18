//! `cubevision serve`: a localhost API a speedcubing timer drives. The timer arms it with the scramble shown,
//! tells it when the solve starts and stops, and gets the solve's moves and CFOP splits back.
//!
//! The camera is read here, not by the browser: its frames go to the models as they come, during the solve
//! (a GPU reads them far faster than the camera gives them), so the result is ready a moment after the stop.
//!
//! - `POST /arm {"scramble"}`: the camera opens (if it is not open yet) and waits for this scramble's solve
//! - `POST /start`: the solve started now; the frames from a moment before on are read
//! - `POST /stop`: the solve stopped now; answers, once read and decoded, with the result
//! - `POST /cancel`: the solve under way is dropped
//! - `GET /status`, `GET /frame.jpg` (the camera's latest frame, to frame the cube), `GET /stream.mjpg` (the
//!   camera live, as an MJPEG stream an `<img>` shows, at half size)

use std::collections::VecDeque;
use std::io::Read as _;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cube_capture::Image;
use cube_decode::pipeline::{AnalyzeOptions, VisionResult, analyze_readings};
use cube_infer::follow::Detector;
use cube_infer::models::Models;
use cube_infer::output::Reader;
use serde_json::{Value, json};

use crate::colours::{colour, hold};
use crate::read::FrameLoop;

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

    fn arguments(&self) -> Vec<String> {
        let (out_w, out_h) = self.output();
        let mut filters = Vec::new();
        if let Some((w, h, x, y)) = self.crop {
            filters.push(format!("crop={w}:{h}:{x}:{y}"));
        }
        filters.push(format!("scale={out_w}:{out_h}"));
        let input: Vec<String> = match &self.source {
            Some(video) => vec!["-re".into(), "-i".into(), video.display().to_string()],
            None => [
                "-f",
                "v4l2",
                "-input_format",
                "mjpeg",
                "-video_size",
                &format!("{}x{}", self.width, self.height),
                "-framerate",
                &self.fps.to_string(),
                "-i",
                &format!("/dev/video{}", self.index),
            ]
            .map(String::from)
            .to_vec(),
        };
        let mut arguments: Vec<String> = ["-nostdin", "-v", "error"].map(String::from).to_vec();
        arguments.extend(input);
        arguments
            .extend(["-vf", &filters.join(","), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-"].map(String::from));
        arguments
    }
}

enum Msg {
    Frame(Instant, Image),
    CameraEnded(String),
    Arm(String, Sender<Result<Value>>),
    Start(Instant, Sender<Result<Value>>),
    Stop(Instant, Sender<Result<Value>>),
    Cancel(Sender<Result<Value>>),
    Status(Sender<Result<Value>>),
}

/// The camera's latest frame, for the preview
type Latest = Arc<Mutex<Option<Image>>>;

/// What: the camera that is open: ffmpeg's process, or none in a test's stand-in. Why: `work` is tried with a camera
/// that has no process to kill. [Claude Sonnet 5.5, 2026-12-18]
struct Camera {
    child: Option<Child>,
}

impl Drop for Camera {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// What: reads whole frames of `width`×`height` RGBA from `input` and sends each on, as the latest and as a message;
/// returns once the input ends or nobody listens. Why: split from `open_camera` so it can be tried on bytes in a test,
/// without ffmpeg or a camera. [Claude Sonnet 5.5, 2026-12-18]
fn pump(mut input: impl std::io::Read, width: usize, height: usize, to: &Sender<Msg>, latest: &Latest) -> bool {
    let mut data = vec![0; width * height * 4];
    loop {
        if input.read_exact(&mut data).is_err() {
            return true;
        }
        let image = Image { data: data.clone(), width, height, t: 0.0 };
        *latest.lock().unwrap() = Some(image.clone());
        if to.send(Msg::Frame(Instant::now(), image)).is_err() {
            return false;
        }
    }
}

fn open_camera(config: &CameraConfig, to: Sender<Msg>, latest: Latest) -> Result<Camera> {
    let device = format!("/dev/video{}", config.index);
    if let Some(controls) = config.controls.as_ref().filter(|_| config.source.is_none()) {
        let done = Command::new("v4l2-ctl").args(["-d", &device, &format!("--set-ctrl={controls}")]).status();
        match done {
            Ok(s) if s.success() => {}
            Ok(s) => eprintln!("note: v4l2-ctl --set-ctrl={controls} failed ({s})"),
            Err(e) => eprintln!("note: cannot run v4l2-ctl ({e}): the camera's controls are left as they are"),
        }
    }
    let mut child = Command::new("ffmpeg")
        .args(config.arguments())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("cannot run ffmpeg, which reads the camera: is it installed?")?;
    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = child.stderr.take().expect("piped");
    let (width, height) = config.output();
    let (width, height) = (width as usize, height as usize);
    std::thread::spawn(move || {
        if pump(&mut stdout, width, height, &to, &latest) {
            let mut said = String::new();
            let _ = stderr.read_to_string(&mut said);
            let said = said.lines().last().unwrap_or("no message").trim().to_string();
            let _ = to.send(Msg::CameraEnded(format!("the camera stopped ({said})")));
        }
    });
    eprintln!("camera {device} open, read at {width}×{height}");
    Ok(Camera { child: Some(child) })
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
        Some("the scramble does not seem to be this solve's")
    } else if !r.solved {
        Some("some turns could not be followed: the moves found do not end on a solved cube")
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

struct Armed {
    scramble: String,
    hold: &'static str,
}

/// What opens the camera: `open_camera`, or a stand-in in a test
type Opener = fn(&CameraConfig, Sender<Msg>, Latest) -> Result<Camera>;

/// What: the detector and reader, driven by the messages: the frames, and the timer's words. Why: generic over the
/// two models and given the camera's opener so a test can drive it with stand-ins; `serve` passes the trained models
/// and `open_camera`. [Claude Sonnet 5.5, 2026-12-18]
fn work<D: Detector, R: Reader>(
    (detector, reader): (&mut D, &mut R),
    device: String,
    config: CameraConfig,
    (inbox, to_self): (Receiver<Msg>, Sender<Msg>),
    latest: Latest,
    open: Opener,
) {
    let mut camera: Option<Camera> = None;
    let mut camera_error: Option<String> = None;
    let mut armed: Option<Armed> = None;
    let mut ring: VecDeque<(Instant, Image)> = VecDeque::new();
    let mut heard = Instant::now();

    struct Solve<'m, D: Detector, R: Reader> {
        frames: FrameLoop<&'m mut D, &'m mut R>,
        scramble: String,
        hold: &'static str,
        origin: Instant,
        stop: Option<(Instant, Sender<Result<Value>>)>,
        error: Option<anyhow::Error>,
    }
    let mut solve: Option<Solve<D, R>> = None;

    loop {
        let message = match inbox.recv_timeout(Duration::from_millis(250)) {
            Ok(m) => Some(m),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let now = Instant::now();
        // The solve ends once the frames after the stop are in, or the camera went quiet
        let ended = match (&solve, &message) {
            (Some(Solve { stop: Some((at, _)), .. }), Some(Msg::Frame(t, _))) => *t > *at + POSTROLL,
            (Some(Solve { stop: Some((at, _)), .. }), _) => now > *at + POSTROLL + Duration::from_secs(1),
            _ => false,
        };
        if ended {
            let s = solve.take().expect("a solve");
            let (_, reply) = s.stop.expect("stopped");
            let answer = match s.error {
                Some(e) => Err(e),
                None => {
                    let decoding = Instant::now();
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
                            Ok(result(&r, mismatch, start_at, &device, seconds, read.frames.len(), read.found))
                        }
                    }
                }
            };
            let _ = reply.send(answer);
        }
        if let Some(s) = &solve
            && s.stop.is_none()
            && now.duration_since(s.origin) > LONGEST
        {
            eprintln!("a solve ran past {} s without a stop: dropped", LONGEST.as_secs());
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
            Msg::Frame(at, mut image) => match &mut solve {
                Some(s) if s.stop.as_ref().is_none_or(|(stop, _)| at <= *stop + POSTROLL) => {
                    image.t = at.duration_since(s.origin).as_secs_f64() * 1000.0;
                    if s.error.is_none()
                        && let Err(e) = s.frames.push(&image)
                    {
                        s.error = Some(e);
                    }
                }
                _ => {
                    ring.push_back((at, image));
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
                        camera = Some(open(&config, to_self.clone(), latest.clone())?);
                        camera_error = None;
                    }
                    armed = Some(Armed { scramble, hold: hold(colour("white")?, colour("green")?)? });
                    Ok(json!({ "armed": true }))
                })();
                let _ = reply.send(answer);
            }
            Msg::Start(at, reply) => {
                let answer = match (&armed, &camera) {
                    (None, _) => Err(anyhow::anyhow!("no scramble armed: POST /arm first")),
                    (_, None) => Err(anyhow::anyhow!("the camera is not open ({})", camera_error.as_deref().unwrap_or("arm again"))),
                    (Some(a), Some(_)) => {
                        // A solve under way is dropped: its stop never came
                        drop(solve.take());
                        let origin = at.checked_sub(PREROLL).unwrap_or(at);
                        let mut s = Solve {
                            frames: FrameLoop::new(&mut *detector, &mut *reader, &a.scramble, Some(a.hold), 1),
                            scramble: a.scramble.clone(),
                            hold: a.hold,
                            origin,
                            stop: None,
                            error: None,
                        };
                        for (t, mut image) in ring.drain(..) {
                            if t < origin {
                                continue;
                            }
                            image.t = t.duration_since(origin).as_secs_f64() * 1000.0;
                            if let Err(e) = s.frames.push(&image) {
                                s.error = Some(e);
                                break;
                            }
                        }
                        solve = Some(s);
                        Ok(json!({ "started": true }))
                    }
                };
                let _ = reply.send(answer);
            }
            Msg::Stop(at, reply) => match &mut solve {
                Some(s) if s.stop.is_none() => s.stop = Some((at, reply)),
                _ => {
                    let _ = reply.send(Err(anyhow::anyhow!("no solve under way: POST /start first")));
                }
            },
            Msg::Cancel(reply) => {
                solve = None;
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
            let image = self.latest.lock().unwrap().clone();
            let Some(image) = image else {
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

fn handle(mut request: tiny_http::Request, origins: &[String], to: &Sender<Msg>, latest: &Latest) {
    // The moment of a start or stop is when it came, before anything else is done
    let at = Instant::now();
    let Ok(origin) = allowed_origin(&request, origins) else {
        respond(request, None, 403, b"{\"error\":\"this origin may not drive the camera\"}".to_vec(), "application/json");
        return;
    };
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
        (tiny_http::Method::Get, "/status") => reply_json(request, origin, ask(to, Msg::Status, quick)),
        (tiny_http::Method::Get, "/frame.jpg") => {
            let image = latest.lock().unwrap().clone();
            match image.map(|i| jpeg(&i)) {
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
                Some(scramble) => reply_json(request, origin, ask(to, |r| Msg::Arm(scramble, r), quick)),
                None => reply_json(request, origin, Err(anyhow::anyhow!("the body is {{\"scramble\": \"…\"}}"))),
            }
        }
        (tiny_http::Method::Post, "/start") => reply_json(request, origin, ask(to, |r| Msg::Start(at, r), quick)),
        (tiny_http::Method::Post, "/stop") => reply_json(request, origin, ask(to, |r| Msg::Stop(at, r), Duration::from_secs(120))),
        (tiny_http::Method::Post, "/cancel") => reply_json(request, origin, ask(to, Msg::Cancel, quick)),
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
    {
        let (to, latest, camera) = (to.clone(), latest.clone(), options.camera.clone());
        std::thread::spawn(move || {
            let mut models = models;
            let device = models.device.name().to_owned();
            work((&mut models.detector, &mut models.reader), device, camera, (inbox, to), latest, open_camera);
        });
    }
    let origins = Arc::new(options.origins);
    for request in server.incoming_requests() {
        let (origins, to, latest) = (origins.clone(), to.clone(), latest.clone());
        std::thread::spawn(move || handle(request, &origins, &to, &latest));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cube_core::Cube;
    use cube_infer::follow::{Detection, Look};
    use cube_infer::output::ReaderOutput;
    use cube_infer::{BoxF, Frame};
    use std::io::Write as _;
    use std::net::TcpStream;

    const SCRAMBLE: &str = "R U2 F' L D2 B R' U F2 L'";
    const LONG: Duration = Duration::from_secs(10);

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

    /// Breaks if ffmpeg is told the wrong input (camera, or a video at its own pace), crop or size.
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn ffmpeg_is_told_what_to_read() {
        let camera = config(1280, 720, Some((640, 360, 10, 20))).arguments();
        let line = camera.join(" ");
        assert!(line.contains("-f v4l2 -input_format mjpeg -video_size 1280x720 -framerate 30 -i /dev/video0"), "{line}");
        assert!(line.contains("-vf crop=640:360:10:20,scale=640:360 "), "{line}");
        assert!(line.ends_with("-f rawvideo -pix_fmt rgba -"), "{line}");
        let video = CameraConfig { source: Some("clip.mp4".into()), ..config(1920, 1080, None) }.arguments().join(" ");
        assert!(video.contains("-re -i clip.mp4"), "{video}");
        assert!(video.contains("-vf scale=1280:720 "), "{video}");
        assert!(!video.contains("v4l2"), "{video}");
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
            assert!(ok["warning"].as_str().unwrap().contains("could not be followed"), "{ok}");
        }
        let odd = result(&r, true, 500.0, "cpu", 1.5, 30, 30);
        assert_eq!((odd["solved"].as_bool(), odd["steps"].as_array().map(Vec::len)), (Some(false), Some(0)));
        assert!(odd["solution"].is_null());
        assert!(odd["warning"].as_str().unwrap().contains("scramble"), "{odd}");
    }

    /// Breaks if the camera's bytes are not cut into whole frames, or the latest frame is not kept for the preview,
    /// or a reader that went away does not stop the loop. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn frames_are_cut_from_the_camera_bytes() {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        // Two whole frames of 2×1 and 3 bytes over: the last, partial frame is dropped
        let bytes: Vec<u8> = (0..19).collect();
        assert!(pump(&bytes[..], 2, 1, &to, &latest), "the input ended");
        let frames: Vec<Image> = inbox.try_iter().filter_map(|m| if let Msg::Frame(_, image) = m { Some(image) } else { None }).collect();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].data, (8..16).collect::<Vec<u8>>());
        assert_eq!(latest.lock().unwrap().as_ref().map(|i| (i.width, i.height)), Some((2, 1)));
        drop(inbox);
        assert!(!pump(&bytes[..], 2, 1, &to, &latest), "nobody listens");
    }

    /// Breaks if a camera that cannot be read ends without telling the worker: the timer would wait for a camera
    /// that is gone. Either ffmpeg is missing (an error at once) or it ends on the missing video (a message).
    /// [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_camera_that_cannot_be_read_is_reported() {
        let (to, inbox) = channel();
        let latest: Latest = Arc::new(Mutex::new(None));
        let missing = CameraConfig { source: Some("no-such-video.mp4".into()), ..config(64, 48, None) };
        match open_camera(&missing, to.clone(), latest.clone()) {
            Err(e) => assert!(format!("{e:#}").contains("ffmpeg"), "{e:#}"),
            Ok(_camera) => match inbox.recv_timeout(LONG) {
                Ok(Msg::CameraEnded(why)) => assert!(why.starts_with("the camera stopped"), "{why}"),
                _ => panic!("the camera ended without a word"),
            },
        }
        // A camera with controls to set: v4l2-ctl is missing or fails, which is only noted
        let with_controls = CameraConfig { controls: Some("brightness=1".into()), ..config(64, 48, None) };
        match open_camera(&with_controls, to, latest) {
            Err(e) => assert!(format!("{e:#}").contains("ffmpeg"), "{e:#}"),
            Ok(_camera) => assert!(matches!(inbox.recv_timeout(LONG), Ok(Msg::CameraEnded(_)))),
        }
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
        let latest: Latest = Arc::new(Mutex::new(Some(frame(0, 200))));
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
        format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n{extra}\r\n")
    }

    fn post(path: &str, body: &str) -> String {
        format!("POST {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len())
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
                    Msg::Start(_, r) => r.send(Ok(json!({ "started": true }))),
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
                    std::thread::spawn(move || handle(request, &origins, &to, &latest));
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

        let preflight = http(addr, &format!("OPTIONS /arm HTTP/1.1\r\nHost: x\r\nConnection: close\r\n{allowed}\r\n"));
        assert!(preflight.starts_with("HTTP/1.1 204"), "{preflight}");
        assert!(preflight.to_lowercase().contains("access-control-allow-methods: get, post, options"), "{preflight}");
        assert!(http(addr, "OPTIONS /arm HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").starts_with("HTTP/1.1 204"));

        assert!(http(addr, &get("/frame.jpg", "")).starts_with("HTTP/1.1 404"));
        *latest.lock().unwrap() = Some(frame(0, 200));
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

    fn fake_camera(_: &CameraConfig, _: Sender<Msg>, _: Latest) -> Result<Camera> {
        Ok(Camera { child: None })
    }

    fn no_camera(_: &CameraConfig, _: Sender<Msg>, _: Latest) -> Result<Camera> {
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
            work((&mut detector, &mut reader), "test".to_string(), config(64, 48, None), (inbox, to_self), latest_work, open);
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
            assert_eq!(self.ask(|r| Msg::Start(at, r)).unwrap()["started"], true);
            for i in 0..30 {
                self.to.send(Msg::Frame(at + Duration::from_millis(i * 33), frame(i as usize, mark))).unwrap();
            }
            let stop = at + Duration::from_secs(1);
            let (tx, rx) = channel();
            self.to.send(Msg::Stop(stop, tx)).unwrap();
            self.to.send(Msg::Frame(stop + POSTROLL + Duration::from_millis(10), frame(31, mark))).unwrap();
            rx.recv_timeout(LONG).expect("an answer to the stop")
        }
    }

    /// Breaks if the worker lets a solve start before a scramble is armed or a camera is open, accepts a bad
    /// scramble, or does not say why the camera is closed. [Claude Sonnet 5.5, 2026-12-18]
    #[test]
    fn a_solve_needs_a_scramble_and_a_camera() {
        let rig = rig(no_camera);
        let early = rig.ask(|r| Msg::Start(Instant::now(), r)).unwrap_err();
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
            rig.to.send(Msg::Frame(now - Duration::from_millis(back), frame(i, 200))).unwrap();
        }
        let answer = rig.solve(now, 200).expect("the solve is read");
        assert!(answer["frames"].as_u64().unwrap() >= 30, "{answer}");
        assert_eq!(answer["device"], "test");
        assert!(answer["cubeFound"].as_u64().unwrap() > 0);
        assert_eq!(rig.ask(Msg::Status).unwrap()["solving"], false);
        // Stopping with no solve under way, and cancelling a solve that is
        let none = rig.ask(|r| Msg::Stop(Instant::now(), r)).unwrap_err();
        assert!(format!("{none}").contains("no solve under way"), "{none}");
        assert_eq!(rig.ask(|r| Msg::Start(Instant::now(), r)).unwrap()["started"], true);
        assert_eq!(rig.ask(Msg::Status).unwrap()["solving"], true);
        // A start while one is under way drops the first
        assert_eq!(rig.ask(|r| Msg::Start(Instant::now(), r)).unwrap()["started"], true);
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
        assert_eq!(rig.ask(|r| Msg::Start(now, r)).unwrap()["started"], true);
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
        *rig.latest.lock().unwrap() = Some(frame(0, 200));
        rig.to.send(Msg::CameraEnded("the camera stopped (unplugged)".to_string())).unwrap();
        let status = rig.ask(Msg::Status).unwrap();
        assert_eq!((status["camera"].as_bool(), status["cameraError"].as_str()), (Some(false), Some("the camera stopped (unplugged)")));
        assert!(rig.latest.lock().unwrap().is_none());
        let start = rig.ask(|r| Msg::Start(Instant::now(), r)).unwrap_err();
        assert!(format!("{start}").contains("unplugged"), "{start}");
    }
}
