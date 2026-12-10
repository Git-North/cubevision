//! What: lists cameras, reads one and measures its frame rate, and decodes a video file, all through GStreamer;
//! cameras and files end in the same RGBA appsink.
//! Why: a prototype of the media layer meant to replace ffmpeg and nokhwa in `cube-capture`, with no code that
//! depends on the system. RGBA because that is what `cube-capture`'s `Image` holds.
//! [Claude Sonnet 5.5, 2026-12-10]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::VideoFrameExt;

const USAGE: &str = "usage:
  gst-media list
  gst-media camera [--device N] [--size WxH] [--fps N] [--seconds S]
  gst-media video <file> [--max-width W] [--realtime] [--save-frame out.rgba]";

/// How long a source may take to give its first frame (a permission prompt may be waiting for an answer)
const OPENING: Duration = Duration::from_secs(15);
/// A source that gave frames and then none for this long has stalled
const STALLED: Duration = Duration::from_secs(3);

mod platform;

/// What: starts the program through the system's wrapper. [Claude Sonnet 5.5, 2026-12-10]
fn main() -> Result<()> {
    platform::run(command)
}

/// What: reads the command and runs it. Why by hand: three commands do not earn an argument parser in a
/// prototype. [Claude Sonnet 5.5, 2026-12-10]
fn command() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!("{USAGE}");
    }
    let command = args.remove(0);
    gst::init().context("GStreamer did not start: is it installed?")?;
    match command.as_str() {
        "list" => list(),
        "camera" => {
            let device = option(&mut args, "--device")?.map_or(Ok(0), |v| v.parse::<usize>())?;
            let size = option(&mut args, "--size")?.unwrap_or_else(|| "1280x720".into());
            let (width, height) = size.split_once('x').context("--size takes WxH, such as 1280x720")?;
            let fps = option(&mut args, "--fps")?.map_or(Ok(30), |v| v.parse::<i32>())?;
            let seconds = option(&mut args, "--seconds")?.map_or(Ok(10.0), |v| v.parse::<f64>())?;
            no_more(&args)?;
            camera(device, (width.parse()?, height.parse()?, fps), Duration::try_from_secs_f64(seconds)?)
        }
        "video" => {
            let max_width = option(&mut args, "--max-width")?.map_or(Ok(1280), |v| v.parse::<i32>())?;
            let save = option(&mut args, "--save-frame")?.map(PathBuf::from);
            let realtime = flag(&mut args, "--realtime");
            if args.len() != 1 {
                bail!("{USAGE}");
            }
            video(&PathBuf::from(&args[0]), max_width, realtime, save)
        }
        _ => bail!("{USAGE}"),
    }
}

/// What: takes `name value` out of the arguments. [Claude Sonnet 5.5, 2026-12-10]
fn option(args: &mut Vec<String>, name: &str) -> Result<Option<String>> {
    let Some(at) = args.iter().position(|a| a == name) else { return Ok(None) };
    if at + 1 >= args.len() {
        bail!("{name} needs a value\n{USAGE}");
    }
    let value = args.remove(at + 1);
    args.remove(at);
    Ok(Some(value))
}

/// What: takes a switch out of the arguments, and says whether it was there. [Claude Sonnet 5.5, 2026-12-10]
fn flag(args: &mut Vec<String>, name: &str) -> bool {
    let before = args.len();
    args.retain(|a| a != name);
    args.len() != before
}

/// What: refuses arguments nobody took. Why: a mistyped option must not be silently ignored.
/// [Claude Sonnet 5.5, 2026-12-10]
fn no_more(args: &[String]) -> Result<()> {
    if args.is_empty() { Ok(()) } else { bail!("unknown arguments {args:?}\n{USAGE}") }
}

/// What: the cameras GStreamer finds. Why DeviceMonitor: one call on every system, and each device builds its
/// own source element, so no system's element is named here. [Claude Sonnet 5.5, 2026-12-10]
fn cameras() -> Result<Vec<gst::Device>> {
    let monitor = gst::DeviceMonitor::new();
    monitor.add_filter(Some("Video/Source"), None).context("no plugin of GStreamer can list cameras")?;
    monitor.start().context("GStreamer's device monitor did not start")?;
    let devices = monitor.devices().into_iter().collect();
    monitor.stop();
    Ok(devices)
}

/// One size a camera offers, with the rates it has at it
#[derive(Clone)]
struct Mode {
    /// video/x-raw, image/jpeg…
    media: String,
    width: i32,
    height: i32,
    /// Lowest and highest of each span of rates; a single rate is a span of one
    rates: Vec<(gst::Fraction, gst::Fraction)>,
}

fn per_second(f: gst::Fraction) -> f64 {
    f64::from(f.numer()) / f64::from(f.denom().max(1))
}

/// What: the modes in a device's caps that arrive in ordinary memory. Why leave the others out: frames in GPU
/// memory (GLMemory on macOS) cannot be read by the appsink without an extra download step.
/// A span of sizes (some virtual cameras) is skipped: not handled here. [Claude Sonnet 5.5, 2026-12-10]
fn modes(device: &gst::Device) -> Vec<Mode> {
    let Some(caps) = device.caps() else { return Vec::new() };
    let mut found: Vec<Mode> = Vec::new();
    for (structure, features) in caps.iter_with_features() {
        if !features.is_empty() && !features.contains("memory:SystemMemory") {
            continue;
        }
        let (Ok(width), Ok(height)) = (structure.get::<i32>("width"), structure.get::<i32>("height")) else { continue };
        let rates = if let Ok(one) = structure.get::<gst::Fraction>("framerate") {
            vec![(one, one)]
        } else if let Ok(span) = structure.get::<gst::FractionRange>("framerate") {
            vec![(span.min(), span.max())]
        } else if let Ok(list) = structure.get::<gst::List>("framerate") {
            list.iter().filter_map(|v| v.get::<gst::Fraction>().ok()).map(|f| (f, f)).collect()
        } else {
            continue;
        };
        let media = structure.name().to_string();
        match found.iter_mut().find(|m| m.media == media && m.width == width && m.height == height) {
            Some(mode) => mode.rates.extend(rates.into_iter().filter(|r| !mode.rates.contains(r)).collect::<Vec<_>>()),
            None => found.push(Mode { media, width, height, rates }),
        }
    }
    found.sort_by_key(|m| (m.width * m.height, m.width));
    found
}

fn rates_text(mode: &Mode) -> String {
    let one = |v: f64| if (v - v.round()).abs() < 0.005 { format!("{v:.0}") } else { format!("{v:.2}") };
    mode.rates
        .iter()
        .map(|&(low, high)| {
            let (low, high) = (per_second(low), per_second(high));
            if low == high { one(high) } else { format!("{}-{}", one(low), one(high)) }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// What: prints every camera with its source element, sizes and frame rates. [Claude Sonnet 5.5, 2026-12-10]
fn list() -> Result<()> {
    let devices = cameras()?;
    println!("{} camera(s)", devices.len());
    for (index, device) in devices.iter().enumerate() {
        let element = device.create_element(None).ok().and_then(|e| e.factory()).map(|f| f.name().to_string());
        println!("{index}: {} (source element: {})", device.display_name(), element.as_deref().unwrap_or("?"));
        for mode in modes(device) {
            println!("     {:>4}x{:<4} {:<12} {} fps", mode.width, mode.height, mode.media, rates_text(&mode));
        }
    }
    Ok(())
}

/// What: the mode closest to the size and rate asked, and the exact rate to use in it. Why this order (at least
/// half the rate, then size, then rate): the same preference as `cube-capture`'s `choose`.
/// [Claude Sonnet 5.5, 2026-12-10]
fn choose(modes: &[Mode], (width, height, fps): (i32, i32, i32)) -> Option<(&Mode, gst::Fraction)> {
    let wanted = f64::from(fps);
    modes
        .iter()
        .filter_map(|mode| {
            let rate = mode
                .rates
                .iter()
                .map(|&(low, high)| {
                    if wanted < per_second(low) {
                        low
                    } else if wanted > per_second(high) {
                        high
                    } else {
                        gst::Fraction::new(fps, 1)
                    }
                })
                .min_by(|a, b| (per_second(*a) - wanted).abs().total_cmp(&(per_second(*b) - wanted).abs()))?;
            Some((mode, rate))
        })
        .min_by_key(|(mode, rate)| {
            let (dx, dy) = (i64::from(mode.width - width), i64::from(mode.height - height));
            (per_second(*rate) * 2.0 < wanted, dx * dx + dy * dy, (per_second(*rate) - wanted).abs() as i64)
        })
}

/// What: opens a camera in the closest mode and counts its frames for the time asked. Why decodebin after the
/// source: a webcam may only give MJPEG at the size wanted, and raw frames pass through it unchanged.
/// [Claude Sonnet 5.5, 2026-12-10]
fn camera(index: usize, wanted: (i32, i32, i32), length: Duration) -> Result<()> {
    let devices = cameras()?;
    let device = devices.get(index).with_context(|| format!("there is no camera {index}: {} found", devices.len()))?;
    let modes = modes(device);
    let (mode, rate) = choose(&modes, wanted).context("the camera tells no mode this prototype can use")?;
    println!(
        "camera {index}: {}, asking {}x{} {} at {:.2} fps",
        device.display_name(),
        mode.width,
        mode.height,
        mode.media,
        per_second(rate)
    );

    let source = device.create_element(Some("source")).context("the camera's source element cannot be made")?;
    let asked =
        gst::Caps::builder(mode.media.as_str()).field("width", mode.width).field("height", mode.height).field("framerate", rate).build();
    let filter = gst::ElementFactory::make("capsfilter").property("caps", &asked).build()?;
    let decode = gst::ElementFactory::make("decodebin").build()?;

    // Only the newest frame is kept: a slow reader must skip frames, not fall behind
    let sink = gst_app::AppSink::builder().max_buffers(1).drop(true).sync(false).build();
    let pipeline = gst::Pipeline::new();
    let head = tail(&pipeline, &sink, None)?;
    pipeline.add_many([&source, &filter, &decode])?;
    gst::Element::link_many([&source, &filter, &decode])?;
    link_video(&decode, &head);

    let stats = run(&pipeline, &sink, Some(length), None)?;
    if let Some(caps) = source.static_pad("src").and_then(|pad| pad.current_caps()) {
        println!("the source gave: {caps}");
    }
    stats.report("camera");
    Ok(())
}

/// What: decodes a whole video file into the appsink and says how fast and with which decoder. Why uridecodebin:
/// it picks the demuxer and the best decoder the system has (hardware where there is one) by itself.
/// [Claude Sonnet 5.5, 2026-12-10]
fn video(path: &std::path::Path, max_width: i32, realtime: bool, save: Option<PathBuf>) -> Result<()> {
    let path = std::path::absolute(path)?;
    let uri = gst::glib::filename_to_uri(&path, None).with_context(|| format!("{} cannot be made a URI", path.display()))?;
    let decode = gst::ElementFactory::make("uridecodebin")
        .property("uri", uri.as_str())
        // The sound is left alone: only video streams are decoded and given a pad
        .property("caps", gst::Caps::builder("video/x-raw").any_features().build())
        .property("expose-all-streams", false)
        .build()?;
    // Every frame is wanted: the decoder waits when the reader is behind
    let sink = gst_app::AppSink::builder().max_buffers(4).drop(false).sync(realtime).build();
    let pipeline = gst::Pipeline::new();
    let head = tail(&pipeline, &sink, Some(max_width))?;
    pipeline.add(&decode)?;
    link_video(&decode, &head);

    println!("video: {}", path.display());
    let stats = run(&pipeline, &sink, None, save)?;
    stats.report("video");
    Ok(())
}

/// What: the end shared by cameras and files: upright (by the file's rotation tag), no wider than asked, RGBA,
/// into the appsink. Returns the element to feed. Why videoflip: phones film sideways and only tag the
/// rotation; ffmpeg turned such frames upright, so this must too. [Claude Sonnet 5.5, 2026-12-10]
fn tail(pipeline: &gst::Pipeline, sink: &gst_app::AppSink, max_width: Option<i32>) -> Result<gst::Element> {
    let make = |name: &str| gst::ElementFactory::make(name).build().with_context(|| format!("GStreamer has no {name}"));
    let first = make("videoconvert")?;
    let upright = make("videoflip")?;
    upright.set_property_from_str("video-direction", "auto");
    let scale = make("videoscale")?;
    let convert = make("videoconvert")?;
    let mut caps = gst::Caps::builder("video/x-raw").field("format", "RGBA").field("pixel-aspect-ratio", gst::Fraction::new(1, 1));
    if let Some(max) = max_width {
        caps = caps.field("width", gst::IntRange::new(1, max.max(2)));
    }
    sink.set_caps(Some(&caps.build()));
    pipeline.add_many([&first, &upright, &scale, &convert, sink.upcast_ref()])?;
    gst::Element::link_many([&first, &upright, &scale, &convert, sink.upcast_ref()])?;
    Ok(first)
}

/// What: links a decoder's video pad, once it appears, to the next element. Why a callback: the pad exists only
/// after the decoder has seen what the stream is. A failed link is reported on the bus like any other error.
/// [Claude Sonnet 5.5, 2026-12-10]
fn link_video(from: &gst::Element, to: &gst::Element) {
    let to = to.downgrade();
    from.connect_pad_added(move |from, pad| {
        let Some(sink) = to.upgrade().and_then(|to| to.static_pad("sink")) else { return };
        let caps = pad.current_caps().unwrap_or_else(|| pad.query_caps(None));
        if sink.is_linked() || !caps.structure(0).is_some_and(|s| s.name().starts_with("video/")) {
            return;
        }
        if let Err(e) = pad.link(&sink) {
            gst::element_error!(from, gst::CoreError::Negotiation, ("the video cannot be linked: {e}"));
        }
    });
}

/// What a run gave
#[derive(Default)]
struct Stats {
    frames: u64,
    width: usize,
    height: usize,
    /// First and last frame, by the clock on the wall
    arrived: Option<(Instant, Instant)>,
    longest_gap: Duration,
    /// First and last frame, by the times in the stream
    times: Option<(gst::ClockTime, gst::ClockTime)>,
    /// Average of the colour bytes of the last frame, 0 to 255: shows the frames are not blank
    brightness: f64,
    decoders: Vec<String>,
}

impl Stats {
    fn report(&self, what: &str) {
        println!("{what}: {} frames of {}x{} RGBA", self.frames, self.width, self.height);
        if let Some((first, last)) = self.arrived {
            let seconds = (last - first).as_secs_f64();
            if self.frames > 1 && seconds > 0.0 {
                println!(
                    "  measured {:.2} fps over {seconds:.2} s, longest gap {:.0} ms",
                    (self.frames - 1) as f64 / seconds,
                    self.longest_gap.as_secs_f64() * 1000.0
                );
            }
        }
        if let Some((first, last)) = self.times {
            println!("  frame times {} ms to {} ms", first.mseconds(), last.mseconds());
        }
        println!("  average brightness of the last frame: {:.1} of 255", self.brightness);
        if !self.decoders.is_empty() {
            println!("  decoders used: {}", self.decoders.join(", "));
        }
    }
}

/// Stops the pipeline however the run ends, so a camera is always let go
struct Stopped<'a>(&'a gst::Pipeline);

impl Drop for Stopped<'_> {
    fn drop(&mut self) {
        let _ = self.0.set_state(gst::State::Null);
    }
}

/// What: the error waiting on the bus, if any; warnings are printed. Why: GStreamer reports what went wrong
/// (camera unplugged, file unreadable, missing decoder) there, not from the calls. [Claude Sonnet 5.5, 2026-12-10]
fn bus_error(bus: &gst::Bus) -> Option<anyhow::Error> {
    while let Some(message) = bus.pop() {
        let from = || message.src().map_or_else(|| "?".into(), |s| s.name().to_string());
        match message.view() {
            gst::MessageView::Error(e) => {
                let detail = e.debug().map(|d| format!("\n  {d}")).unwrap_or_default();
                return Some(anyhow!("{} (from {}){detail}", e.error(), from()));
            }
            gst::MessageView::Warning(w) => eprintln!("warning: {} (from {})", w.error(), from()),
            _ => {}
        }
    }
    None
}

/// What: plays the pipeline, pulling frames until the file ends or `length` has passed since the first frame.
/// Errors come from the bus; silence is caught by a timer, since a stalled camera may post nothing.
/// [Claude Sonnet 5.5, 2026-12-10]
fn run(pipeline: &gst::Pipeline, sink: &gst_app::AppSink, length: Option<Duration>, mut save: Option<PathBuf>) -> Result<Stats> {
    let bus = pipeline.bus().context("the pipeline has no bus")?;
    let _stopped = Stopped(pipeline);
    if pipeline.set_state(gst::State::Playing).is_err() {
        return Err(bus_error(&bus).unwrap_or_else(|| anyhow!("the pipeline did not start, and said nothing")));
    }
    let mut stats = Stats::default();
    let mut heard = Instant::now();
    loop {
        if let Some(error) = bus_error(&bus) {
            return Err(error);
        }
        if let Some(sample) = sink.try_pull_sample(gst::ClockTime::from_mseconds(50)) {
            let now = Instant::now();
            let (data, width, height) = rgba(&sample)?;
            (stats.width, stats.height) = (width, height);
            stats.frames += 1;
            let (first, last) = stats.arrived.unwrap_or((now, now));
            stats.longest_gap = stats.longest_gap.max(now - last);
            stats.arrived = Some((first, now));
            heard = now;
            if let Some(t) = stream_time(&sample) {
                stats.times = Some((stats.times.map_or(t, |(first, _)| first), t));
            }
            let colours: u64 = data.as_chunks::<4>().0.iter().map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])).sum();
            stats.brightness = colours as f64 / (width * height * 3).max(1) as f64;
            if let Some(path) = save.take() {
                std::fs::write(&path, &data).with_context(|| format!("writing {}", path.display()))?;
                println!("first frame saved to {} ({width}x{height} RGBA)", path.display());
            }
        } else if sink.is_eos() {
            // An error may have ended the stream: it comes before the end is believed
            if let Some(error) = bus_error(&bus) {
                return Err(error);
            }
            break;
        } else if stats.frames == 0 && heard.elapsed() > OPENING {
            bail!("no frame within {} s of starting", OPENING.as_secs());
        } else if stats.frames > 0 && heard.elapsed() > STALLED {
            bail!("stalled: no frame for {} s after {} frames", STALLED.as_secs(), stats.frames);
        }
        if let (Some(length), Some((first, _))) = (length, stats.arrived)
            && first.elapsed() >= length
        {
            break;
        }
    }
    if stats.frames == 0 {
        bail!("the stream ended without a single frame");
    }
    stats.decoders = decoders(pipeline);
    Ok(stats)
}

/// What: a sample's pixels as tightly packed RGBA rows. Why copy row by row: GStreamer may pad each row (the
/// stride), and the app's `Image` has no padding. [Claude Sonnet 5.5, 2026-12-10]
fn rgba(sample: &gst::Sample) -> Result<(Vec<u8>, usize, usize)> {
    let buffer = sample.buffer().context("a sample without a buffer")?;
    let info = gst_video::VideoInfo::from_caps(sample.caps().context("a sample without caps")?)?;
    let frame = gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &info)?;
    let (width, height) = (info.width() as usize, info.height() as usize);
    let stride = usize::try_from(frame.plane_stride()[0]).context("a frame stored bottom up")?;
    let mut data = Vec::with_capacity(width * height * 4);
    for row in frame.plane_data(0)?.chunks(stride).take(height) {
        data.extend_from_slice(row.get(..width * 4).context("a frame shorter than its size says")?);
    }
    Ok((data, width, height))
}

/// What: when a frame is shown, counted from the start of the stream. [Claude Sonnet 5.5, 2026-12-10]
fn stream_time(sample: &gst::Sample) -> Option<gst::ClockTime> {
    let segment = sample.segment()?.downcast_ref::<gst::ClockTime>()?;
    segment.to_stream_time(sample.buffer()?.pts()?)
}

/// What: the names of the video decoders the pipeline ended up with. Why: to see whether the hardware one was
/// taken. [Claude Sonnet 5.5, 2026-12-10]
fn decoders(pipeline: &gst::Pipeline) -> Vec<String> {
    pipeline
        .iterate_recurse()
        .into_iter()
        .flatten()
        .filter_map(|element| element.factory())
        .filter(|f| f.metadata("klass").is_some_and(|k| k.split('/').any(|p| p == "Decoder") && k.contains("Video")))
        .map(|f| f.name().to_string())
        .collect()
}
