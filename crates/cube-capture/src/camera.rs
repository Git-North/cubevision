//! The camera through GStreamer: `DeviceMonitor` lists the cameras (it gives the right source element on every
//! system: mfvideosrc, v4l2src, avfvideosrc), the mode closest to the one asked is set on the source, and
//! the frames come out of an appsink as RGBA. The pipeline is the same on Windows, Linux and macOS; nothing here
//! names a system. It replaces nokhwa (Windows), ffmpeg on V4L2 (Linux) and the missing macOS camera.
//! [Claude Sonnet 5.5, 2026-12-18]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;

use crate::media::{self, Shape, Stopped};
use crate::shot::{Developer, Shot};
use crate::{Image, Latest};

/// The camera asked for; it gives the closest format it has
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraRequest {
    /// Which camera: 0 is the system's first
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

impl Default for CameraRequest {
    fn default() -> Self {
        CameraRequest { index: 0, width: 1280, height: 720, fps: 30 }
    }
}

/// What the camera opened gives
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraFormat {
    pub name: String,
    pub width: usize,
    pub height: usize,
    /// Frames a second it was asked for; in poor light many cameras give fewer
    pub fps: u32,
    /// How the camera encodes its frames (MJPEG, YUY2, NV12…), as it tells
    pub pixels: String,
}

/// What is done to the frames before they are handed over, for a reader that wants a part of the picture or a
/// fixed size (`cubevision serve`). The frames are first scaled to the size of the request, then cropped, then
/// scaled to `out`; with none of these they come as the camera gives them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CameraShape {
    /// W, H, X, Y of the part kept
    pub crop: Option<(u32, u32, u32, u32)>,
    /// The size of the frames handed over
    pub out: Option<(u32, u32)>,
}

/// One way a camera can deliver its frames
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Mode {
    width: u32,
    height: u32,
    fps: u32,
    /// The encoding, by preference: 0 is the one that keeps its rate best at this size (MJPEG)
    encoding: u8,
}

/// The mode closest to the one asked, among those the camera has: one that keeps at least half the rate asked (of 30 at most),
/// then the closest size, then one as quick as asked, then the preferred encoding, then the closest rate. A camera without
/// MJPEG, or without the exact size asked, still opens. Why 30 at most: a camera that gives 25 pictures of the size asked must
/// not be opened at a smaller size because 60 were asked for. Why quick before the encoding: some give 60 only raw.
/// [Claude Opus 5.6, 2026-12-26]
fn choose(modes: &[Mode], request: &CameraRequest) -> Option<usize> {
    let key = |m: &Mode| {
        let (dx, dy) = (i64::from(m.width) - i64::from(request.width), i64::from(m.height) - i64::from(request.height));
        (m.fps * 2 < request.fps.min(30), dx * dx + dy * dy, m.fps < request.fps, m.encoding, m.fps.abs_diff(request.fps))
    };
    (0..modes.len()).min_by_key(|&i| key(&modes[i]))
}

/// A mode of a device with what is needed to ask for it
#[derive(Clone, Debug)]
struct Candidate {
    mode: Mode,
    /// image/jpeg or video/x-raw
    media: &'static str,
    /// The exact rate to ask for
    rate: gst::Fraction,
    /// MJPEG, or the raw format's name (NV12, YUY2…; "raw" when the device lists several)
    pixels: String,
}

/// How long a camera may take to open and give its first frame (a permission prompt may be waiting)
const OPENING: Duration = Duration::from_secs(15);
/// All the cameras tried to open one may take together, a little under the 20 s a timer waits for `/arm`: past it
/// the caller has given up, and a camera opened then would be held for nobody. [Claude Sonnet 5.5, 2026-12-22]
const OPEN_BUDGET: Duration = Duration::from_secs(18);
/// A camera that gave frames and then none for this long has stalled
const STALLED: Duration = Duration::from_secs(3);

/// The rate in `low..=high` closest to the one wanted, as a fraction (the whole rate wanted when it is inside)
fn rate_in(low: gst::Fraction, high: gst::Fraction, fps: u32) -> gst::Fraction {
    let per_second = |f: gst::Fraction| f64::from(f.numer()) / f64::from(f.denom().max(1));
    let wanted = f64::from(fps);
    if wanted < per_second(low) {
        low
    } else if wanted > per_second(high) {
        high
    } else {
        gst::Fraction::new(fps as i32, 1)
    }
}

/// What: a size field of a mode: the number, or for a span the size inside it closest to the one wanted (on the
/// span's step). Why: some cameras (virtual ones) give a span, and skipping it left them to negotiate their own
/// default mode. [Claude Sonnet 5.5, 2026-12-22]
fn size_in(structure: &gst::StructureRef, field: &str, wanted: u32) -> Option<i32> {
    if let Ok(one) = structure.get::<i32>(field) {
        return Some(one);
    }
    let span = structure.get::<gst::IntRange<i32>>(field).ok()?;
    let near = i32::try_from(wanted).unwrap_or(i32::MAX).clamp(span.min(), span.max());
    let step = span.step().max(1);
    Some(near - (near - span.min()) % step)
}

/// What: the modes in a device's caps that arrive in ordinary memory and that a pipeline can use: MJPEG, and
/// raw video of any format (`videoconvert` turns it into RGBA). Why leave the others out: frames in GPU memory
/// (GLMemory) cannot be read by the appsink without an extra download step; a span of sizes is taken at the size closest to the request. [Claude Sonnet 5.5, 2026-12-18]
fn candidates(caps: &gst::CapsRef, request: &CameraRequest) -> Vec<Candidate> {
    let mut found: Vec<Candidate> = Vec::new();
    for (structure, features) in caps.iter_with_features() {
        if !features.is_empty() && !features.contains("memory:SystemMemory") {
            continue;
        }
        let (media, encoding) = match structure.name().as_str() {
            "image/jpeg" => ("image/jpeg", 0),
            "video/x-raw" => ("video/x-raw", 1),
            _ => continue,
        };
        let (Some(width), Some(height)) = (size_in(structure, "width", request.width), size_in(structure, "height", request.height)) else {
            continue;
        };
        if width <= 0 || height <= 0 {
            continue;
        }
        let rates: Vec<gst::Fraction> = if let Ok(one) = structure.get::<gst::Fraction>("framerate") {
            vec![one]
        } else if let Ok(span) = structure.get::<gst::FractionRange>("framerate") {
            vec![rate_in(span.min(), span.max(), request.fps)]
        } else if let Ok(list) = structure.get::<gst::List>("framerate") {
            list.iter().filter_map(|v| v.get::<gst::Fraction>().ok()).collect()
        } else {
            continue;
        };
        let pixels = match media {
            "image/jpeg" => "MJPEG".to_string(),
            _ => structure.get::<&str>("format").map_or_else(|_| "raw".to_string(), str::to_owned),
        };
        for rate in rates.into_iter().filter(|r| r.numer() > 0 && r.denom() > 0) {
            let fps = (f64::from(rate.numer()) / f64::from(rate.denom())).round() as u32;
            let mode = Mode { width: width as u32, height: height as u32, fps, encoding };
            found.push(Candidate { mode, media, rate, pixels: pixels.clone() });
        }
    }
    found
}

/// The caps that ask a source for one candidate
fn asked(candidate: &Candidate) -> gst::Caps {
    let caps = gst::Caps::builder(candidate.media)
        .field("width", candidate.mode.width as i32)
        .field("height", candidate.mode.height as i32)
        .field("framerate", candidate.rate);
    // The raw format too, so the one reported is the one that arrives (a device may list several for a size)
    let named = candidate.media == "video/x-raw" && candidate.pixels != "raw";
    if named { caps.field("format", candidate.pixels.as_str()).build() } else { caps.build() }
}

/// What: the cameras GStreamer finds. Why DeviceMonitor: one call on every system, and each device builds its
/// own source element, so no system's element is named here. [Claude Sonnet 5.5, 2026-12-18]
fn devices() -> Result<Vec<gst::Device>> {
    media::init()?;
    let monitor = gst::DeviceMonitor::new();
    monitor
        .add_filter(Some("Video/Source"), None)
        .with_context(|| format!("GStreamer is missing the plugin that finds cameras. {}", media::INCOMPLETE))?;
    monitor.start().context("GStreamer couldn't look for cameras. Start cubevision again")?;
    let found = monitor.devices().into_iter().collect();
    monitor.stop();
    Ok(found)
}

/// The cameras of this PC: their index and name
pub fn cameras() -> Vec<(u32, String)> {
    // A device monitor that fails is said on stderr: the list is then empty, as for a PC without a camera
    let found = devices().unwrap_or_else(|e| {
        eprintln!("note: couldn't look for cameras. {e:#}");
        Vec::new()
    });
    found.iter().enumerate().map(|(i, d)| (i as u32, d.display_name().to_string())).collect()
}

/// What: what is said when no camera opened: the one asked for, those found (`names`), and why the first one tried failed.
/// Why apart: a test of it must not open the computer's real camera. [Claude Opus 5.6, 2026-12-22]
fn not_opened(index: u32, names: &[String], problem: Option<String>) -> String {
    let found = names.join(", ");
    match problem {
        Some(why) if (index as usize) < names.len() => format!(
            "Camera {index} couldn't be opened. Check that it's plugged in, that no other app is using it and that cubevision is \
             allowed to use it. (Cameras found: {found}. The reason given: {why})"
        ),
        Some(why) => format!(
            "There's no camera {index}, and none of the others could be opened. Check that no other app is using them and that \
             cubevision is allowed to use them. (Cameras found: {found}. The reason given: {why})"
        ),
        None => format!(
            "No camera was found. Plug one in and try again. Under WSL this won't help, because Windows keeps the cameras to itself. \
             (Camera {index} was asked for)"
        ),
    }
}

/// What to say of a camera that worked and then fell silent, and why. [Claude Opus 5.6, 2026-12-23]
fn stopped(index: u32, why: &str) -> String {
    format!(
        "Camera {index} stopped sending pictures. Check that it's still plugged in and that no other app is using it, then start again. ({why})"
    )
}

/// The camera's frames cannot be made pictures later; they still can on the way. [Claude Opus 5.6, 2026-12-24]
#[derive(Debug)]
struct OnTheWay(String);

impl std::fmt::Display for OnTheWay {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OnTheWay {}

pub struct Camera {
    latest: Latest<Shot>,
    format: CameraFormat,
    /// One in so many of the camera's frames is made a picture
    share: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    /// Stopped (the camera let go) when the camera is dropped
    _pipeline: Stopped,
}

impl Camera {
    /// Opens the camera and waits for its first frame; frames come as the camera gives them
    pub fn open(request: &CameraRequest) -> Result<Camera> {
        Camera::open_first(request, &CameraShape::default(), false)
    }

    /// What: as `open`, the frames shaped, and kept as the camera sends them until `shot` and `Shot::image` make pictures of
    /// them. Why: for a reader that may be far behind, whose frames wait (`cubevision serve`). [Claude Opus 5.6, 2026-12-24]
    pub fn open_shaped(request: &CameraRequest, shape: &CameraShape) -> Result<Camera> {
        Camera::open_first(request, shape, true)
    }

    /// What: opens the camera asked for, or else the first other one that gives a frame, and waits for its first
    /// frame. Why the others: on many laptops camera 0 is the infrared one, which has no colour format.
    /// `as_sent`: its frames are kept as it sends them, where they can be. [Claude Opus 5.6, 2026-12-24]
    fn open_first(request: &CameraRequest, shape: &CameraShape, as_sent: bool) -> Result<Camera> {
        let found = devices()?;
        let names: Vec<String> = found.iter().enumerate().map(|(i, d)| format!("{i}: {}", d.display_name())).collect();
        let first = request.index as usize;
        let order = std::iter::once(first).filter(|&i| i < found.len()).chain((0..found.len()).filter(|&i| i != first));
        let mut problem = None;
        let began = Instant::now();
        for index in order {
            let left = OPEN_BUDGET.saturating_sub(began.elapsed());
            if left.is_zero() {
                problem.get_or_insert(format!("the cameras took longer than {} s to open", OPEN_BUDGET.as_secs()));
                break;
            }
            let device = &found[index];
            let open = |as_sent| {
                device.create_element(Some("source")).context("GStreamer has nothing to read this camera with").and_then(|source| {
                    let modes = device.caps().map(|caps| candidates(&caps, request)).unwrap_or_default();
                    let patience = (STALLED, OPENING.min(left));
                    Camera::run(source, index as u32, &device.display_name(), &modes, request, (shape, as_sent), patience)
                })
            };
            let opened = match open(as_sent) {
                Err(e) if e.is::<OnTheWay>() => {
                    eprintln!("note: this camera's pictures can't be kept as it sends them, so the ones that wait take more memory. ({e})");
                    open(false)
                }
                opened => opened,
            };
            match opened {
                Ok(camera) => return Ok(camera),
                Err(e) => {
                    problem.get_or_insert(format!("{e:#}"));
                }
            }
        }
        bail!(not_opened(request.index, &names, problem))
    }

    /// What: runs a pipeline from `source` in the best of `modes` and waits for its first frame. Why a source
    /// given and not a device: a test can put a test pattern (or one that fails) in its place. With `as_sent` the pipeline ends
    /// before the decoder, and the first frame is made a picture to prove it can be done apart (`OnTheWay` when not).
    /// `stalled` is how long a silent camera is waited for, `opening` how long for its first frame. [Claude Sonnet 5.5, 2026-12-18]
    fn run(
        source: gst::Element,
        index: u32,
        name: &str,
        modes: &[Candidate],
        request: &CameraRequest,
        (shape, as_sent): (&CameraShape, bool),
        (stalled, opening): (Duration, Duration),
    ) -> Result<Camera> {
        if request.width == 0 || request.height == 0 || request.width > 16384 || request.height > 16384 {
            bail!("A camera can't give pictures of {}×{}. Choose another size.", request.width, request.height);
        }
        let pick = choose(&modes.iter().map(|c| c.mode).collect::<Vec<_>>(), request).map(|i| &modes[i]);
        // Left to itself, a device without modes may send a video whose frames need each other: decoded on the way
        let as_sent = as_sent && pick.is_some();
        let pipeline = gst::Pipeline::new();
        // Only the newest frame is kept: a slow reader must skip frames, not fall behind
        let sink = gst_app::AppSink::builder().max_buffers(1).drop(true).sync(false).build();
        let touched = shape.crop.is_some() || shape.out.is_some();
        let tail_shape =
            Shape { upright: false, frame: touched.then_some((request.width, request.height)), crop: shape.crop, out: shape.out };
        pipeline.add(&source)?;
        let end: gst::Element = if as_sent {
            pipeline.add(&sink)?;
            sink.clone().upcast()
        } else {
            let decode = gst::ElementFactory::make("decodebin")
                .build()
                .with_context(|| format!("GStreamer is missing its part decodebin. {}", media::INCOMPLETE))?;
            let head = media::tail(&pipeline, &sink, &tail_shape)?;
            pipeline.add(&decode)?;
            media::link_video(&decode, &head);
            decode
        };
        match pick {
            Some(candidate) => {
                let filter = gst::ElementFactory::make("capsfilter").property("caps", asked(candidate)).build()?;
                pipeline.add(&filter)?;
                gst::Element::link_many([&source, &filter, &end])?;
            }
            // A device that lists no mode is left to negotiate by itself
            None => source.link(&end)?,
        }

        let share = Arc::new(AtomicU32::new(1));
        // Left out before they are decoded. A device without modes may send frames that need each other: those all go on.
        // [Claude Opus 5.6, 2026-12-26]
        if let Some(pad) = pick.and_then(|_| source.static_pad("src")) {
            let (share, came) = (share.clone(), AtomicU32::new(0));
            pad.add_probe(gst::PadProbeType::BUFFER, move |_, _| {
                let passes = came.fetch_add(1, Ordering::Relaxed).is_multiple_of(share.load(Ordering::Relaxed).max(1));
                if passes { gst::PadProbeReturn::Ok } else { gst::PadProbeReturn::Drop }
            });
        }

        let latest = Latest::new();
        let stop = Arc::new(AtomicBool::new(false));
        let (opened, seen) = (Instant::now(), Arc::new(AtomicU64::new(u64::MAX)));
        let size = Arc::new(AtomicU64::new(0));
        let callbacks = {
            let (latest, seen, size) = (latest.clone(), seen.clone(), size.clone());
            let mut developer: Option<(gst::Caps, Arc<Developer>)> = None;
            // A picture, or the frame as sent; None: a broken one, left out
            let mut taken = move |sample: &gst::Sample, t: f64| -> Result<Option<Shot>> {
                if !as_sent {
                    let (data, width, height) = media::pixels(sample)?;
                    size.store(((width as u64) << 32) | height as u64, Ordering::Relaxed);
                    return Ok(Some(Image { data, width, height, t }.into()));
                }
                let caps = sample.caps().context("a sample without caps")?;
                if developer.as_ref().is_none_or(|(before, _)| *before != *caps) {
                    developer = Some((caps.to_owned(), Arc::new(Developer::new(caps.to_owned(), tail_shape.clone()))));
                }
                let (_, developer) = developer.as_ref().expect("made above");
                developer.shot(sample, t)
            };
            gst_app::AppSinkCallbacks::builder()
                .new_sample(move |sink| {
                    let sample = sink.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                    let t = opened.elapsed();
                    match taken(&sample, t.as_secs_f64() * 1000.0) {
                        Ok(shot) => {
                            seen.store(t.as_millis() as u64, Ordering::Relaxed);
                            shot.into_iter().for_each(|shot| latest.put(shot));
                            Ok(gst::FlowSuccess::Ok)
                        }
                        Err(e) => {
                            latest.fail(format!(
                                "Camera {index} sent a picture that can't be read. Start again, or use another camera. ({e:#})"
                            ));
                            Err(gst::FlowError::Error)
                        }
                    }
                })
                .build()
        };
        sink.set_callbacks(callbacks);

        let bus = pipeline.bus().context("the pipeline has no bus")?;
        let camera = Camera {
            latest: latest.clone(),
            format: CameraFormat {
                name: name.to_string(),
                width: pick.map_or(request.width as usize, |c| c.mode.width as usize),
                height: pick.map_or(request.height as usize, |c| c.mode.height as usize),
                fps: pick.map_or(request.fps, |c| c.mode.fps),
                pixels: pick.map_or_else(|| "?".to_string(), |c| c.pixels.clone()),
            },
            share,
            stop: stop.clone(),
            _pipeline: Stopped(pipeline.clone()),
        };
        if pipeline.set_state(gst::State::Playing).is_err() {
            bail!("{}", media::bus_error(&bus).unwrap_or_else(|| "GStreamer didn't start the camera and gave no reason".into()));
        }
        watch(bus, latest, stop, seen, opened, (index, stalled));

        // The first frame proves the camera delivers: opening alone does not (another app may hold it)
        let waiting = Instant::now();
        let mut camera = camera;
        while camera.latest.dropped() == 0 && !camera.latest.has_value() {
            if let Some(error) = camera.latest.error() {
                bail!("{error}");
            }
            if waiting.elapsed() > opening {
                bail!("it opened, but sent no picture within {} s", opening.as_secs());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        if as_sent {
            let image = match camera.latest.peek().map(Shot::image) {
                Some(Ok(Some(image))) => image,
                Some(Err(e)) => bail!(OnTheWay(format!("{e:#}"))),
                Some(Ok(None)) | None => bail!(OnTheWay("its first picture couldn't be read".into())),
            };
            (camera.format.width, camera.format.height) = (image.width, image.height);
        }
        let packed = size.load(Ordering::Relaxed);
        if packed != 0 {
            (camera.format.width, camera.format.height) = ((packed >> 32) as usize, (packed & 0xffff_ffff) as usize);
        }
        Ok(camera)
    }

    pub fn format(&self) -> &CameraFormat {
        &self.format
    }

    /// What: from now on one in `share` of the camera's frames is made a picture, and the others cost nothing more. Why not
    /// another mode of the camera: that closes it and opens it again, and the picture stands still meanwhile.
    /// [Claude Opus 5.6, 2026-12-26]
    pub fn one_in(&self, share: u32) {
        self.share.store(share.max(1), Ordering::Relaxed);
    }

    /// What: an error once the camera stopped and nothing is left of it, else the picture of the shot
    fn checked(&self, shot: Option<Shot>) -> Result<Option<Image>> {
        match self.alive(shot)? {
            Some(shot) => shot.image(),
            None => Ok(None),
        }
    }

    fn alive(&self, shot: Option<Shot>) -> Result<Option<Shot>> {
        match (shot, self.latest.error()) {
            (None, Some(error)) => bail!("{error}"),
            (shot, _) => Ok(shot),
        }
    }

    /// The most recent frame, if a new one came since the last call (those in between are dropped); an error
    /// once the camera stopped
    pub fn latest(&self) -> Result<Option<Image>> {
        self.checked(self.latest.take())
    }

    /// The most recent frame as soon as there is a new one, waiting at most `timeout`
    pub fn wait(&self, timeout: Duration) -> Result<Option<Image>> {
        self.checked(self.latest.wait(timeout))
    }

    /// As `wait`, the frame not made a picture yet. [Claude Opus 5.6, 2026-12-24]
    pub fn shot(&self, timeout: Duration) -> Result<Option<Shot>> {
        self.alive(self.latest.wait(timeout))
    }

    /// Frames the camera gave that were never read: the reader was slower than the camera
    pub fn dropped(&self) -> u64 {
        self.latest.dropped()
    }
}

impl Drop for Camera {
    /// What: lets the watcher go; the pipeline is stopped by its guard. Why: the watcher checks the flag every
    /// 100 ms and ends, so a dropped camera leaves no thread behind. [Claude Sonnet 5.5, 2026-12-18]
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// What: a thread that listens to the pipeline's bus and to the silence: an error, the end of the stream, or no
/// frame for `stalled` after the first ones is a failure, told to whoever reads the frames. Why a thread of its
/// own: GStreamer reports a camera that was unplugged or taken by another app on the bus, and a stalled one may
/// say nothing at all. Why the stop flag: the thread must end with the camera. [Claude Sonnet 5.5, 2026-12-18]
fn watch(
    bus: gst::Bus,
    latest: Latest<Shot>,
    stop: Arc<AtomicBool>,
    seen: Arc<AtomicU64>,
    opened: Instant,
    (index, stalled): (u32, Duration),
) {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let message = bus.timed_pop_filtered(gst::ClockTime::from_mseconds(100), &[gst::MessageType::Error, gst::MessageType::Eos]);
            if let Some(message) = message {
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let why = match message.view() {
                    gst::MessageView::Error(e) => {
                        let from = message.src().map_or_else(|| "?".into(), |s| s.name().to_string());
                        format!("{} (from {from})", e.error())
                    }
                    _ => "it ended the video by itself".to_string(),
                };
                latest.fail(stopped(index, &why));
                return;
            }
            let last = seen.load(Ordering::Relaxed);
            if last != u64::MAX && opened.elapsed().saturating_sub(Duration::from_millis(last)) > stalled {
                latest.fail(stopped(index, &format!("no picture for {} s", stalled.as_secs_f64().round())));
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    const fn mode(width: u32, height: u32, fps: u32, encoding: u8) -> Mode {
        Mode { width, height, fps, encoding }
    }

    /// Breaks if a camera that did not open is not told by its number, with the ones found and the reason. [Claude Opus 5.6, 2026-12-22]
    #[test]
    fn a_camera_that_did_not_open_is_explained() {
        let names = ["0: Infrared".to_string(), "1: Webcam".to_string()];
        let none = not_opened(99, &[], None);
        assert!(none.starts_with("No camera was found. Plug one in") && none.contains("99"), "{none}");
        let busy = not_opened(1, &names, Some("in use".into()));
        assert!(
            busy.starts_with("Camera 1 couldn't be opened. Check") && busy.contains("in use") && busy.contains("0: Infrared, 1: Webcam"),
            "{busy}"
        );
        let other = not_opened(2, &names, Some("in use".into()));
        assert!(other.starts_with("There's no camera 2, and none") && other.contains("in use"), "{other}");
    }

    #[test]
    fn a_camera_without_mjpeg_still_gives_a_mode() {
        let modes = [mode(640, 480, 30, 2), mode(1280, 720, 30, 1)];
        assert_eq!(choose(&modes, &CameraRequest::default()), Some(1));
    }

    #[test]
    fn a_camera_without_the_size_asked_gives_its_closest() {
        let modes = [mode(640, 480, 30, 0), mode(1920, 1080, 30, 0), mode(960, 540, 30, 0)];
        assert_eq!(choose(&modes, &CameraRequest::default()), Some(2));
    }

    #[test]
    fn mjpeg_is_preferred_at_the_same_size() {
        let modes = [mode(1280, 720, 30, 2), mode(1280, 720, 30, 0), mode(1280, 720, 60, 0)];
        assert_eq!(choose(&modes, &CameraRequest::default()), Some(1));
    }

    #[test]
    fn a_mode_far_too_slow_gives_way_to_a_smaller_one() {
        let modes = [mode(1280, 720, 10, 2), mode(640, 480, 30, 2)];
        assert_eq!(choose(&modes, &CameraRequest::default()), Some(1));
    }

    /// Breaks if a camera that gives 60 pictures a second is not asked for them, or one that does not loses its size over it.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn sixty_pictures_are_taken_where_they_cost_no_size() {
        let request = CameraRequest { fps: 60, ..CameraRequest::default() };
        assert_eq!(choose(&[mode(1280, 720, 30, 0), mode(1280, 720, 60, 1)], &request), Some(1));
        assert_eq!(choose(&[mode(1280, 720, 30, 1), mode(640, 480, 60, 0)], &request), Some(0));
        assert_eq!(choose(&[mode(1280, 720, 25, 1), mode(640, 480, 60, 0)], &request), Some(0));
        assert_eq!(choose(&[mode(1280, 720, 120, 0), mode(1280, 720, 60, 0)], &request), Some(1));
    }

    #[test]
    fn no_mode_no_choice() {
        assert_eq!(choose(&[], &CameraRequest::default()), None);
    }

    /// A source made of a pipeline description, standing in for a camera's source element. Why a bin with a
    /// ghost pad: that is what `Device::create_element` gives, one element with a source pad.
    fn source(description: &str) -> gst::Element {
        media::init().unwrap();
        gst::parse::bin_from_description(description, true).unwrap().upcast()
    }

    fn raw(width: u32, height: u32) -> Candidate {
        Candidate {
            mode: Mode { width, height, fps: 30, encoding: 1 },
            media: "video/x-raw",
            rate: gst::Fraction::new(30, 1),
            pixels: "I420".into(),
        }
    }

    fn open(source: &str, modes: &[Candidate], shape: &CameraShape) -> Result<Camera> {
        let request = CameraRequest { index: 0, width: 320, height: 240, fps: 30 };
        Camera::run(super::tests::source(source), 0, "test camera", modes, &request, (shape, false), (Duration::from_millis(400), OPENING))
    }

    /// Breaks if the modes of a device are read wrong: a size, a list or a span of rates, the memory of the
    /// frames, or the encodings a pipeline cannot use.
    #[test]
    fn the_modes_of_a_device_are_read_from_its_caps() {
        media::init().unwrap();
        let caps = gst::Caps::from_str(
            "image/jpeg, width=1280, height=720, framerate=(fraction){ 30/1, 15/1 }; \
             video/x-raw, format=NV12, width=640, height=480, framerate=(fraction)[ 1/1, 60/1 ]; \
             video/x-raw(memory:GLMemory), format=RGBA, width=640, height=480, framerate=(fraction)30/1; \
             video/x-h264, width=1920, height=1080, framerate=(fraction)30/1; \
             video/x-raw, format=YUY2, width=[ 160, 1920 ], height=480, framerate=(fraction)30/1; \
             video/x-raw, format=UYVY, width=320, height=240",
        )
        .unwrap();
        let found = candidates(&caps, &CameraRequest::default());
        let seen: Vec<(u32, u32, u32, u8, &str)> =
            found.iter().map(|c| (c.mode.width, c.mode.height, c.mode.fps, c.mode.encoding, c.pixels.as_str())).collect();
        // MJPEG at both rates, then the raw mode with the rate wanted inside its span, then the span of widths at the
        // one nearest the request (the default asks 1920); no GL memory, no H.264, no mode without a rate
        let width = i32::try_from(CameraRequest::default().width).unwrap().clamp(160, 1920) as u32;
        assert_eq!(
            seen,
            [(1280, 720, 30, 0, "MJPEG"), (1280, 720, 15, 0, "MJPEG"), (640, 480, 30, 1, "NV12"), (width, 480, 30, 1, "YUY2")]
        );
        // A span is taken at the size nearest the one wanted, on its step
        let spans = gst::Caps::from_str("video/x-raw, width=[ 100, 1000, 10 ], height=[ 100, 400 ]").unwrap();
        let structure = spans.structure(0).unwrap();
        assert_eq!(size_in(structure, "width", 5000), Some(1000));
        assert_eq!(size_in(structure, "width", 10), Some(100));
        assert_eq!(size_in(structure, "width", 457), Some(450));
        assert_eq!(size_in(structure, "height", 240), Some(240));
        assert_eq!(size_in(structure, "missing", 240), None);
        // A span the rate wanted is outside of gives its nearest end
        assert_eq!(rate_in(gst::Fraction::new(1, 1), gst::Fraction::new(15, 1), 30), gst::Fraction::new(15, 1));
        assert_eq!(rate_in(gst::Fraction::new(24, 1), gst::Fraction::new(60, 1), 10), gst::Fraction::new(24, 1));
        // The raw format asked is the one listed, so the one reported arrives
        let named = asked(&found[2]).to_string();
        assert!(named.contains("format=(string)NV12"), "{named}");
        let asked = asked(&found[0]).to_string();
        assert!(asked.contains("image/jpeg") && asked.contains("width=(int)1280") && asked.contains("framerate=(fraction)30/1"), "{asked}");
    }

    /// Breaks if a camera's raw frames do not reach the reader as RGBA of the size the camera gives, or the
    /// frames are not kept as the latest only.
    #[test]
    fn a_raw_camera_gives_rgba_frames() {
        let camera = open("videotestsrc is-live=true", &[raw(320, 240)], &CameraShape::default()).unwrap();
        assert_eq!((camera.format().width, camera.format().height, camera.format().pixels.as_str()), (320, 240, "I420"));
        let image = camera.wait(Duration::from_secs(5)).unwrap().expect("a frame");
        assert_eq!((image.width, image.height, image.data.len()), (320, 240, 320 * 240 * 4));
        assert!(image.data.chunks(4).all(|px| px[3] == 255));
        std::thread::sleep(Duration::from_millis(300));
        let later = camera.latest().unwrap().expect("a newer frame");
        assert!(later.t > image.t);
        assert!(camera.dropped() > 0, "frames nobody read are dropped");
    }

    /// Breaks if a camera told to give fewer pictures gives them all, stops, or does not give them all again when told to.
    /// [Claude Opus 5.6, 2026-12-26]
    #[test]
    fn a_camera_gives_one_picture_in_so_many() {
        let quick = Candidate { mode: Mode { fps: 60, ..raw(320, 240).mode }, rate: gst::Fraction::new(60, 1), ..raw(320, 240) };
        let camera = open("videotestsrc is-live=true", &[quick], &CameraShape::default()).unwrap();
        // The time between the pictures as they come, the middle of 21: a busy computer may be late with some
        let between = || {
            let mut times: Vec<f64> = (0..22).map(|_| camera.wait(Duration::from_secs(5)).unwrap().expect("a frame").t).collect();
            times = times.windows(2).map(|two| two[1] - two[0]).collect();
            times.sort_by(f64::total_cmp);
            times[10]
        };
        let all = between();
        camera.one_in(4);
        let fewer = between();
        camera.one_in(1);
        let again = between();
        assert!((10.0..30.0).contains(&all) && (50.0..90.0).contains(&fewer) && (10.0..30.0).contains(&again), "{all} {fewer} {again}");
    }

    /// Breaks if an MJPEG camera (most webcams at a high rate) is not decoded on the way.
    #[test]
    fn an_mjpeg_camera_is_decoded() {
        let jpeg = Candidate { media: "image/jpeg", pixels: "MJPEG".into(), ..raw(320, 240) };
        let camera = open("videotestsrc is-live=true ! jpegenc", &[jpeg], &CameraShape::default()).unwrap();
        let image = camera.wait(Duration::from_secs(5)).unwrap().expect("a frame");
        assert_eq!((image.width, image.height, camera.format().pixels.as_str()), (320, 240, "MJPEG"));
    }

    /// Breaks if a camera whose frames are kept as sent does not give them, its size is told wrong, the picture of one is not
    /// what is asked for, or a camera whose frames cannot be read apart is not tried the other way.
    /// [Claude Opus 5.6, 2026-12-24]
    #[test]
    fn frames_kept_as_sent_become_the_pictures_asked_for() {
        let request = CameraRequest { index: 0, width: 320, height: 240, fps: 30 };
        let shape = CameraShape { crop: Some((160, 120, 40, 20)), out: Some((160, 120)) };
        let open = |description: &str, modes: &[Candidate]| {
            Camera::run(source(description), 0, "test camera", modes, &request, (&shape, true), (STALLED, OPENING))
        };
        let jpeg = Candidate { media: "image/jpeg", pixels: "MJPEG".into(), ..raw(320, 240) };
        let camera = open("videotestsrc is-live=true ! jpegenc", std::slice::from_ref(&jpeg)).unwrap();
        assert_eq!((camera.format().width, camera.format().height), (160, 120));
        let shot = camera.shot(Duration::from_secs(5)).unwrap().expect("a frame");
        assert!(matches!(shot, Shot::Sent(_)) && shot.size() < 160 * 120 * 4, "{} bytes", shot.size());
        let image = shot.image().unwrap().expect("a picture");
        assert_eq!((image.width, image.height, image.data.len()), (160, 120, 160 * 120 * 4));
        assert!(image.t > 0.0);
        // Not a JPEG at all, though it says so
        let error = open(
            "fakesrc is-live=true sizetype=fixed sizemax=99 filltype=zero ! capssetter caps=image/jpeg,width=320,height=240,framerate=30/1",
            &[jpeg],
        );
        assert!(error.err().unwrap().is::<OnTheWay>());
        // A device that lists no mode is decoded on the way
        let shot = open("videotestsrc is-live=true", &[]).unwrap().shot(Duration::from_secs(5)).unwrap().unwrap();
        assert!(matches!(shot, Shot::Read(_)));
    }

    /// Breaks if a part asked of the picture (`cubevision serve`'s crop) is not the part handed over, or its size.
    #[test]
    fn the_part_asked_for_is_cropped_and_sized() {
        let shape = CameraShape { crop: Some((160, 120, 40, 20)), out: Some((80, 60)) };
        let camera = open("videotestsrc is-live=true", &[raw(640, 480)], &shape).unwrap();
        let image = camera.wait(Duration::from_secs(5)).unwrap().expect("a frame");
        // The frames were brought to the request's size (320×240) first, then cropped, then sized
        assert_eq!((image.width, image.height), (80, 60));
        let plain = CameraShape { crop: None, out: Some((100, 50)) };
        let image = open("videotestsrc is-live=true", &[raw(320, 240)], &plain).unwrap().wait(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!((image.width, image.height), (100, 50));
        // A crop reaching past the frame is cut to it
        // The part is the one at the place asked: its pixels are those of the whole frame at that place (a still
        // pattern with different colours in different places, so a wrong origin shows)
        let whole = open("videotestsrc pattern=smpte is-live=true", &[raw(320, 240)], &CameraShape::default())
            .unwrap()
            .wait(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        let at = CameraShape { crop: Some((40, 20, 100, 60)), out: None };
        let part =
            open("videotestsrc pattern=smpte is-live=true", &[raw(320, 240)], &at).unwrap().wait(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!((part.width, part.height), (40, 20));
        for row in 0..20 {
            let (from, to) = (((60 + row) * 320 + 100) * 4, row * 40 * 4);
            assert_eq!(part.data[to..to + 160], whole.data[from..from + 160], "row {row}");
        }
        let past = CameraShape { crop: Some((1000, 1000, 300, 200)), out: None };
        let image = open("videotestsrc is-live=true", &[raw(320, 240)], &past).unwrap().wait(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!((image.width, image.height), (20, 40));
    }

    /// Breaks if a device that lists no mode cannot be opened (it is left to negotiate), or a size no camera
    /// gives is accepted.
    #[test]
    fn a_device_without_modes_still_opens_and_absurd_sizes_are_refused() {
        let camera = open("videotestsrc is-live=true", &[], &CameraShape::default()).unwrap();
        assert!(camera.wait(Duration::from_secs(5)).unwrap().is_some());
        assert_eq!(camera.format().pixels, "?");
        let request = CameraRequest { index: 0, width: 0, height: 240, fps: 30 };
        let refused =
            Camera::run(source("videotestsrc is-live=true"), 0, "t", &[], &request, (&CameraShape::default(), false), (STALLED, OPENING));
        assert!(format!("{:#}", refused.err().unwrap()).contains("0×240"));
    }

    /// Breaks if a camera that fails (unplugged, taken by another app) does not tell its reader: it would wait
    /// for frames that never come.
    #[test]
    fn a_camera_that_fails_says_so() {
        let camera = open("videotestsrc is-live=true ! identity error-after=3", &[raw(320, 240)], &CameraShape::default()).unwrap();
        let started = Instant::now();
        let error = loop {
            match camera.wait(Duration::from_millis(200)) {
                Err(e) => break format!("{e:#}"),
                Ok(_) if started.elapsed() > Duration::from_secs(10) => panic!("no word of the failure"),
                Ok(_) => {}
            }
        };
        assert!(error.starts_with("Camera 0 stopped sending pictures. Check"), "{error}");
        // A stream that just ends is a failure too
        let ends = open("videotestsrc is-live=true num-buffers=3", &[raw(320, 240)], &CameraShape::default()).unwrap();
        let started = Instant::now();
        while ends.wait(Duration::from_millis(200)).is_ok() {
            assert!(started.elapsed() < Duration::from_secs(10), "no word of the end");
        }
    }

    /// Breaks if a camera that goes quiet without a word (no error, no end) is waited for for ever.
    #[test]
    fn a_camera_gone_quiet_is_noticed() {
        let camera = open("videotestsrc is-live=true ! valve name=tap", &[raw(320, 240)], &CameraShape::default()).unwrap();
        assert!(camera.wait(Duration::from_secs(5)).unwrap().is_some());
        let tap = camera._pipeline.0.by_name("tap").expect("the valve");
        tap.set_property("drop", true);
        let started = Instant::now();
        let error = loop {
            match camera.wait(Duration::from_millis(200)) {
                Err(e) => break format!("{e:#}"),
                Ok(_) if started.elapsed() > Duration::from_secs(10) => panic!("the silence went unnoticed"),
                Ok(_) => {}
            }
        };
        assert!(error.contains("no picture for"), "{error}");
    }
}
