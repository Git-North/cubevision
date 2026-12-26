//! Frames out of a video file through GStreamer: `Discoverer` for its size, rate, rotation and codec, then
//! `uridecodebin` (the system's best decoder, hardware where there is one) into an RGBA appsink, each frame with
//! the time it is shown. Replaces the ffprobe and ffmpeg of the first version. [Claude Sonnet 5.5, 2026-12-18]

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_pbutils as pbutils;
use gstreamer_pbutils::prelude::*;

use crate::Image;
use crate::media::{self, Shape, Stopped};

/// How a video is read
#[derive(Clone, Debug, PartialEq)]
pub struct VideoOptions {
    /// Wider videos are shrunk to this width, as ChronoCube reads them (1280); None: as filmed
    pub max_width: Option<u32>,
    /// Where to start in the video, seconds: the frames before are left out, the times stay the video's
    pub start: f64,
    /// Frames are given at the pace of the video, as a camera would: for a stand-in of one
    pub realtime: bool,
}

impl Default for VideoOptions {
    fn default() -> Self {
        VideoOptions { max_width: Some(1280), start: 0.0, realtime: false }
    }
}

/// What a video is, as its frames are handed over
#[derive(Clone, Debug, PartialEq)]
pub struct VideoInfo {
    /// Size of the frames read: upright, and shrunk when the video is wider than asked
    pub width: usize,
    pub height: usize,
    /// Frames a second, on average
    pub fps: f64,
    /// What GStreamer calls the video's codec ("H.264 / AVC", "H.265 / HEVC"…)
    pub codec: String,
    /// The rotation the file asks for, degrees clockwise (the frames come upright)
    pub rotation: i32,
    /// Seconds, when the file tells
    pub duration: Option<f64>,
    /// Frames, worked out from the duration and the rate (GStreamer does not count them before decoding): about
    /// right, for a progress bar
    pub frames: Option<u64>,
}

pub struct VideoReader {
    pipeline: Stopped,
    sink: gst_app::AppSink,
    info: VideoInfo,
    path: PathBuf,
    /// Where the reading started, seconds
    start: f64,
    /// Why the decoder stopped, once it said so: the frames it made before are still handed over
    failed: Option<String>,
    /// Whether there is nothing more to read: the end or a failure was reached, which stays so for later calls
    empty: bool,
    read: u64,
    /// Where to drop frames before, ms, when the seek to `start` was refused: the file is then read from its beginning
    skip_before: Option<f64>,
    /// Set by the caller to end a wait for a frame early (the camera that plays this video is being dropped)
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

/// How long a file may take to be looked at before it is read
const DISCOVERING: Duration = Duration::from_secs(15);
/// A decoder that gives no frame, no error and no end for this long has hung (a paced video may wait for the next
/// frame, but not this long)
const HUNG: Duration = Duration::from_secs(60);

/// JavaScript's Math.round: halves go up
fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

/// The size the frames are read at: at most `max_width` wide, the height even, as ChronoCube asks ffmpeg
fn scaled(width: u32, height: u32, max_width: Option<u32>) -> (u32, u32) {
    match max_width {
        Some(max) => {
            let w = width.min(max.max(2));
            (w, (js_round(height as f64 * w as f64 / width as f64 / 2.0) * 2.0).max(2.0) as u32)
        }
        None => (width, height),
    }
}

/// The degrees clockwise a file's orientation tag asks for, and whether it also flips: "rotate-90", "flip-rotate-270"…
/// Why only the rotation is kept: the size swaps with it, and `videoflip` does the flipping itself.
fn rotation(tag: &str) -> i32 {
    match tag.rsplit('-').next().and_then(|d| d.parse::<i32>().ok()) {
        Some(degrees) if tag.starts_with("rotate-") || tag.starts_with("flip-rotate-") => degrees,
        _ => 0,
    }
}

impl VideoReader {
    /// What: looks at the file, then starts decoding it. Errors say which file and why (no such file, no video
    /// stream, a codec the system lacks). Why look first: the frames' size must be known to ask for it, and
    /// "no video in this file" is better said before a decoder is chosen. [Claude Sonnet 5.5, 2026-12-18]
    pub fn open(path: &Path, options: &VideoOptions) -> Result<VideoReader> {
        media::init()?;
        let start = if options.start.is_finite() { options.start.max(0.0) } else { 0.0 };
        // Said here: GStreamer's own word for it is "Resource not found". [Claude Opus 5.6, 2026-12-23]
        if matches!(path.try_exists(), Ok(false)) {
            bail!("There's no file at {}. If it was moved or renamed, choose it again.", path.display());
        }
        let unusable = || format!("GStreamer can't open a file at {}. Move it to another folder and choose it again", path.display());
        let absolute = std::path::absolute(path).with_context(unusable)?;
        let uri = gst::glib::filename_to_uri(&absolute, None).with_context(unusable)?;
        let info = Self::look(path, &uri, options)?;

        let decode = gst::ElementFactory::make("uridecodebin")
            .property("uri", uri.as_str())
            // Any memory: with only system memory asked, macOS's hardware decoder (GL textures) is chosen and then
            // refused, and the file fails with "missing decoder". The sound is left alone: only video is exposed.
            .property("caps", gst::Caps::builder("video/x-raw").any_features().build())
            .property("expose-all-streams", false)
            .build()
            .with_context(|| format!("GStreamer is missing its part uridecodebin. {}", media::INCOMPLETE))?;
        // Every frame is wanted: the decoder waits when the reader is behind; the clock only paces when asked
        let sink = gst_app::AppSink::builder().max_buffers(4).drop(false).sync(options.realtime).build();
        let pipeline = gst::Pipeline::new();
        let shape = Shape { upright: true, out: Some((info.width as u32, info.height as u32)), ..Shape::default() };
        let head = media::tail(&pipeline, &sink, &shape)?;
        pipeline.add(&decode)?;
        media::link_video(&decode, &head);
        let mut reader = VideoReader {
            pipeline: Stopped(pipeline),
            sink,
            info,
            path: path.to_path_buf(),
            start,
            failed: None,
            empty: false,
            read: 0,
            skip_before: None,
            stop: None,
        };
        reader.begin()?;
        Ok(reader)
    }

    /// What: what the file holds, from the Discoverer. [Claude Sonnet 5.5, 2026-12-18]
    fn look(path: &Path, uri: &str, options: &VideoOptions) -> Result<VideoInfo> {
        let discoverer = pbutils::Discoverer::new(gst::ClockTime::from_seconds(DISCOVERING.as_secs()))?;
        let found = discoverer.discover_uri(uri).map_err(|e| {
            anyhow::anyhow!(
                "{} couldn't be opened as a video. If other apps can play it, install all of GStreamer's plugins. If they can't, \
                 the file is damaged or isn't a video. {}",
                path.display(),
                media::said(e.message())
            )
        })?;
        let Some(stream) = found.video_streams().into_iter().next() else {
            bail!("There's no video in {}, only sound or other data. Choose another file.", path.display());
        };
        let (mut width, mut height) = (stream.width(), stream.height());
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            bail!(
                "{} can't be read, because it gives {width}×{height} as the size of its picture. Try to export the video again.",
                path.display()
            );
        }
        let tagged = stream.tags().and_then(|tags| tags.get::<gst::tags::ImageOrientation>().map(|v| v.get().to_string()));
        let rotation = tagged.as_deref().map_or(0, rotation);
        if rotation.abs() % 180 == 90 {
            std::mem::swap(&mut width, &mut height); // the frames come upright
        }
        let (out_width, out_height) = scaled(width, height, options.max_width);
        let rate = stream.framerate();
        let fps = if rate.numer() > 0 && rate.denom() > 0 { f64::from(rate.numer()) / f64::from(rate.denom()) } else { 30.0 };
        let duration = found.duration().map(|d| d.nseconds() as f64 / 1e9).filter(|s| *s > 0.0);
        Ok(VideoInfo {
            width: out_width as usize,
            height: out_height as usize,
            fps,
            codec: stream.caps().map_or_else(|| "?".into(), |caps| pbutils::pb_utils_get_codec_description(&caps).to_string()),
            rotation,
            duration,
            frames: duration.map(|seconds| (seconds * fps).round() as u64),
        })
    }

    /// What: prerolls the pipeline, jumps to the start asked, and plays. Why preroll first: a seek needs the
    /// pipeline ready, and a file GStreamer cannot decode fails here with its reason on the bus.
    /// [Claude Sonnet 5.5, 2026-12-18]
    fn begin(&mut self) -> Result<()> {
        let pipeline = &self.pipeline.0;
        let bus = pipeline.bus().context("the pipeline has no bus")?;
        let said = |bus: &gst::Bus, path: &Path| unreadable(path, media::bus_error(bus));
        if pipeline.set_state(gst::State::Paused).is_err() {
            return Err(said(&bus, &self.path));
        }
        // Waits for the first frame (or the failure to have one)
        if pipeline.state(gst::ClockTime::from_seconds(DISCOVERING.as_secs())).0.is_err() {
            return Err(said(&bus, &self.path));
        }
        if self.start > 0.0 {
            let to = gst::ClockTime::from_nseconds((self.start * 1e9) as u64);
            // A file that refuses the seek is read from its beginning, its frames before the start dropped (slower, but
            // read); one whose start is past its end then ends without a frame. [Claude Sonnet 5.5, 2026-12-22]
            if pipeline.seek_simple(gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE, to).is_err() {
                self.skip_before = Some(self.start * 1000.0);
            }
        }
        if pipeline.set_state(gst::State::Playing).is_err() {
            return Err(said(&bus, &self.path));
        }
        Ok(())
    }

    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    /// What: lets a flag end the wait for the next frame (it then reads as the end). Why: a reader that stands in
    /// for a camera is dropped by waiting for its thread, which may be waiting here for a stuck decoder.
    /// [Claude Sonnet 5.5, 2026-12-22]
    pub fn stop_when(&mut self, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        self.stop = Some(stop);
    }

    /// When the frame just read is shown, ms: its own timestamp, or its rank at the video's rate when it has none
    fn time(&self, sample: &gst::Sample) -> f64 {
        match media::stream_ms(sample) {
            Some(ms) => js_round(ms),
            None => js_round(self.start * 1000.0 + self.read as f64 * 1000.0 / self.info.fps),
        }
    }

    /// What: the next whole frame; None at the end. Why the bus is read only when no frame waits: the frames the
    /// decoder made before it failed (a file cut short) are still read, and the failure comes after them.
    /// [Claude Sonnet 5.5, 2026-12-18]
    pub fn next_image(&mut self) -> Result<Option<Image>> {
        let bus = self.pipeline.0.bus().context("the pipeline has no bus")?;
        let waiting = std::time::Instant::now();
        while !self.empty {
            if self.stop.as_ref().is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed)) {
                return Ok(None);
            }
            if waiting.elapsed() > HUNG {
                self.empty = true;
                bail!(
                    "Reading {} got stuck, with no new picture for {} s. Try again. If it stops at the same place, the file is probably damaged there.",
                    self.path.display(),
                    HUNG.as_secs()
                );
            }
            // Whether the decoder is done is asked before the queue is looked at: asked after, a frame that came in between,
            // with the end or a failure right behind it, was thrown away. [Claude Opus 5.6, 2026-12-23]
            if self.failed.is_none() {
                self.failed = media::bus_error(&bus);
            }
            let over = self.failed.is_some() || self.sink.is_eos();
            let wait = if over { gst::ClockTime::ZERO } else { gst::ClockTime::from_mseconds(50) };
            if let Some(sample) = self.sink.try_pull_sample(wait) {
                if dropped(self.skip_before, media::stream_ms(&sample)) {
                    continue;
                }
                let (data, width, height) = media::pixels(&sample).with_context(|| {
                    format!("A picture of {} couldn't be read. Try again, or export the video again", self.path.display())
                })?;
                let t = self.time(&sample);
                self.read += 1;
                return Ok(Some(Image { data, width, height, t }));
            }
            if over {
                break;
            }
        }
        // The end stays the end: a caller that asks again gets it at once, not after another wait
        self.empty = true;
        // Before the first frame an end is a failure; after it, a cut-off file ends as a whole one does
        match (self.read, self.failed.take()) {
            // A file cut off (or broken) after some frames still ends, as before; the reason is not lost
            (n, Some(why)) if n > 0 => {
                eprintln!("note: {} ended early after {n} frames: {why}", self.path.display());
                Ok(None)
            }
            (0, why) => Err(unreadable(&self.path, why)),
            _ => Ok(None),
        }
    }
}

/// What to say of a file that is a video, but whose pictures don't come: why, in GStreamer's words, when it gave any. [Claude Opus 5.6, 2026-12-23]
fn unreadable(path: &Path, why: Option<String>) -> anyhow::Error {
    let why = why.map_or_else(|| "(GStreamer gave no reason)".to_owned(), |why| media::said(&why));
    anyhow::anyhow!(
        "No picture could be read from {}. If other apps can play it, install all of GStreamer's plugins. If they can't, the file \
         is damaged. {why}",
        path.display()
    )
}

/// What: whether a frame at `ms` comes before the start asked, when the file could not be sought (`before` is that
/// start). A frame without a time is kept: nothing says it is early. [Claude Sonnet 5.5, 2026-12-22]
fn dropped(before: Option<f64>, ms: Option<f64>) -> bool {
    matches!((before, ms), (Some(before), Some(ms)) if ms < before)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if frames before the start are kept after a refused seek (the reading would begin at the file's
    /// start), or a frame at the start, or one without a time, is dropped.
    #[test]
    fn frames_before_the_start_are_dropped_only_after_a_refused_seek() {
        assert!(!dropped(None, Some(0.0)));
        assert!(dropped(Some(2000.0), Some(1999.9)));
        assert!(!dropped(Some(2000.0), Some(2000.0)));
        assert!(!dropped(Some(2000.0), None));
    }

    /// Breaks if a frame is not at most as wide as asked, or its height is not even (as ChronoCube makes it).
    #[test]
    fn frames_are_read_at_most_as_wide_as_asked_with_an_even_height() {
        assert_eq!(scaled(1920, 1080, Some(1280)), (1280, 720));
        assert_eq!(scaled(640, 480, Some(1280)), (640, 480));
        assert_eq!(scaled(1080, 1920, Some(1280)), (1080, 1920));
        // 853.3 rows: 854, as Math.round(h / 2) * 2
        assert_eq!(scaled(1920, 1280, Some(1280)), (1280, 854));
        assert_eq!(scaled(641, 479, Some(1280)), (641, 480));
        assert_eq!(scaled(1920, 1081, None), (1920, 1081));
        assert_eq!(scaled(4000, 2, Some(0)), (2, 2));
    }

    /// Breaks if a phone's rotation tag is read as no rotation (its frames would be left sideways), or a flip as one.
    #[test]
    fn a_rotation_tag_is_degrees() {
        assert_eq!(rotation("rotate-90"), 90);
        assert_eq!(rotation("rotate-270"), 270);
        assert_eq!(rotation("flip-rotate-90"), 90);
        assert_eq!(rotation("rotate-0"), 0);
        assert_eq!(rotation("flip-rotate-0"), 0);
        assert_eq!(rotation("flip-rotate-180"), 180);
        assert_eq!(rotation("nonsense"), 0);
        assert_eq!(rotation(""), 0);
    }
}
