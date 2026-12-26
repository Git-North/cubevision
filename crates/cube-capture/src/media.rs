//! What cameras and video files share: starting GStreamer, checking its parts are there, the end of the pipeline
//! (upright, sized, RGBA, into an appsink), the errors on the bus, and a frame's pixels as an `Image`.
//! Why one file: the port's rule is one code path on every system. Nothing here names a system; the camera's source
//! element comes from the device, the file's decoder from `uridecodebin`. [Claude Sonnet 5.5, 2026-12-18]

use std::sync::OnceLock;

use anyhow::{Context, Result, anyhow, bail};
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::VideoFrameExt;

/// The elements the media layer builds its pipelines from, and the GStreamer package that has each, in the words
/// of the platform's installers (Homebrew has them all in one formula)
const NEEDED: [(&str, &str); 6] = [
    ("uridecodebin", "gst-plugins-base"),
    ("videoconvert", "gst-plugins-base"),
    ("videoscale", "gst-plugins-base"),
    ("appsink", "gst-plugins-base"),
    ("videoflip", "gst-plugins-good"),
    ("videocrop", "gst-plugins-good"),
];

/// What: starts GStreamer once, whoever asks first, and says the same thing to everyone after. Why a `OnceLock`:
/// `gst::init` may be called again, but a second failure would not carry the first one's words. The libraries are
/// checked first (Windows loads them late), and a failure there is tried again at the next call.
/// [Claude Sonnet 5.5, 2026-12-18]
pub fn init() -> Result<()> {
    // The libraries are looked for before every call until they are found (not cached): see `libs`
    crate::libs::ensure()?;
    static START: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    let start = || {
        gst::init().map_err(|e| format!("GStreamer did not start: {e}. Is it installed?"))?;
        software_first();
        Ok(())
    };
    START.get_or_init(start).clone().map_err(|e| anyhow!(e))
}

/// The hardware decoders that lose frames (macOS's; no other system has them)
const LOSING: [&str; 2] = ["vtdec_hw", "vtdec"];

/// What: puts those decoders behind every other, so that they are only taken for a video nothing else can read. Why: on a
/// busy Mac about one read in a hundred lacked the video's last frame, which may show a solve's last move, and some never
/// ended; the software decoder lost none in 2,000, and was as fast (76 frames a second against 68 at 1080p, 25 against 19
/// at 4K, H.265 on an M2 Max). GST_PLUGIN_FEATURE_RANK, GStreamer's own setting, still has the last word. [Claude Opus 5.6, 2026-12-23]
fn software_first() {
    if std::env::var_os("GST_PLUGIN_FEATURE_RANK").is_some() {
        return;
    }
    for decoder in LOSING.iter().filter_map(|name| gst::ElementFactory::find(name)) {
        decoder.set_rank(gst::Rank::MARGINAL);
    }
}

/// What: whether GStreamer starts and has the elements this crate needs; the error says which are missing.
/// Why: the app checks this when it starts, to tell the user what to install instead of failing on the first
/// camera or video. [Claude Sonnet 5.5, 2026-12-18]
pub fn check() -> Result<()> {
    init()?;
    let missing: Vec<String> = NEEDED
        .iter()
        .filter(|(name, _)| gst::ElementFactory::find(name).is_none())
        .map(|(name, package)| format!("{name} ({package})"))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        bail!("GStreamer is missing some parts: {}. Install the packages named in brackets.", missing.join(", "))
    }
}

/// Stops the pipeline however the run ends, so a camera is always let go
pub(crate) struct Stopped(pub gst::Pipeline);

impl Drop for Stopped {
    fn drop(&mut self) {
        let _ = self.0.set_state(gst::State::Null);
    }
}

/// What: the error waiting on the bus, as text, if any; warnings are kept out of the way (they are logged by
/// GStreamer itself). Why: GStreamer reports what went wrong (camera unplugged, file unreadable, missing decoder)
/// there, not from the calls. [Claude Sonnet 5.5, 2026-12-18]
pub(crate) fn bus_error(bus: &gst::Bus) -> Option<String> {
    while let Some(message) = bus.pop_filtered(&[gst::MessageType::Error]) {
        if let gst::MessageView::Error(e) = message.view() {
            let from = message.src().map_or_else(|| "?".into(), |s| s.name().to_string());
            let detail = e.debug().map(|d| format!(" [{d}]")).unwrap_or_default();
            return Some(format!("{} (from {from}){detail}", e.error()));
        }
    }
    None
}

/// What: GStreamer's own words, for the end of a message. Why in brackets and last: what happened and what to do come first, and
/// these help whoever looks for the fault. [Claude Opus 5.6, 2026-12-23]
pub(crate) fn said(words: &str) -> String {
    format!("(GStreamer said: {})", words.trim().trim_end_matches('.'))
}

/// What to do where GStreamer lacks a part. [Claude Opus 5.6, 2026-12-23]
pub(crate) const INCOMPLETE: &str = "Install GStreamer again, with all its plugins.";

/// How a pipeline's pictures are shaped on the way to the appsink, in this order: made upright by the file's
/// rotation tag, scaled to `frame`, cropped, scaled to `out`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shape {
    /// Phones film sideways and only tag the rotation: turn the frames by it (files only)
    pub upright: bool,
    /// The size the frames are first brought to
    pub frame: Option<(u32, u32)>,
    /// W, H, X, Y of the part kept, in the frame's pixels; needs `frame`
    pub crop: Option<(u32, u32, u32, u32)>,
    /// The size of the frames handed over
    pub out: Option<(u32, u32)>,
}

/// What: the end shared by cameras and files, from the first element returned to the appsink: colour conversion,
/// the turn, the scaling and cropping asked, RGBA. Returns the element to feed. Why `videoscale` always: it
/// passes frames through when the sizes agree, and one chain for every case is one code path.
/// [Claude Sonnet 5.5, 2026-12-18]
pub(crate) fn tail(pipeline: &gst::Pipeline, sink: &gst_app::AppSink, shape: &Shape) -> Result<gst::Element> {
    let make =
        |name: &str| gst::ElementFactory::make(name).build().with_context(|| format!("GStreamer is missing its part {name}. {INCOMPLETE}"));
    let sized = |size: Option<(u32, u32)>| -> Result<Option<gst::Element>> {
        let Some((w, h)) = size else { return Ok(None) };
        let caps = gst::Caps::builder("video/x-raw").field("width", w as i32).field("height", h as i32).build();
        Ok(Some(gst::ElementFactory::make("capsfilter").property("caps", caps).build()?))
    };
    let mut chain: Vec<gst::Element> = vec![make("videoconvert")?];
    if shape.upright {
        let flip = make("videoflip")?;
        flip.set_property_from_str("video-direction", "auto");
        chain.push(flip);
    }
    if let Some(frame) = sized(shape.frame)? {
        chain.extend([make("videoscale")?, frame]);
    }
    if let (Some((w, h, x, y)), Some((fw, fh))) = (shape.crop, shape.frame) {
        // What: RGBA before the crop. Why: left to itself the negotiation picked A444_16LE here, which videocrop
        // does not support, and the pipeline failed with a data stream error. [Claude Sonnet 5.5, 2026-12-18]
        let rgba =
            gst::ElementFactory::make("capsfilter").property("caps", gst::Caps::builder("video/x-raw").field("format", "RGBA").build());
        chain.extend([make("videoconvert")?, rgba.build()?]);
        let crop = make("videocrop")?;
        // The sides cut away; a crop reaching past the frame is cut to it, not refused
        let (w, h) = (w.min(fw.saturating_sub(x)), h.min(fh.saturating_sub(y)));
        crop.set_property("left", x.min(fw) as i32);
        crop.set_property("top", y.min(fh) as i32);
        crop.set_property("right", fw.saturating_sub(x).saturating_sub(w) as i32);
        crop.set_property("bottom", fh.saturating_sub(y).saturating_sub(h) as i32);
        chain.push(crop);
    }
    if let Some(out) = sized(shape.out)? {
        chain.extend([make("videoscale")?, out]);
    }
    chain.push(make("videoconvert")?);
    sink.set_caps(Some(&gst::Caps::builder("video/x-raw").field("format", "RGBA").build()));
    chain.push(sink.clone().upcast());
    pipeline.add_many(&chain)?;
    gst::Element::link_many(&chain)?;
    Ok(chain.swap_remove(0))
}

/// What: links a decoder's video pad, once it appears, to the next element. Why a callback: the pad exists only
/// after the decoder has seen what the stream is. A failed link is reported on the bus like any other error.
/// Copied from the prototype in `spikes/gst-media`. [Claude Sonnet 5.5, 2026-12-18]
pub(crate) fn link_video(from: &gst::Element, to: &gst::Element) {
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

/// What: a sample's pixels as tightly packed RGBA rows. Why copy row by row: GStreamer may pad each row (the
/// stride), and `Image` has no padding. [Claude Sonnet 5.5, 2026-12-18]
pub(crate) fn pixels(sample: &gst::Sample) -> Result<(Vec<u8>, usize, usize)> {
    let buffer = sample.buffer().context("a sample without a buffer")?;
    let info = gst_video::VideoInfo::from_caps(sample.caps().context("a sample without caps")?)?;
    let frame = gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &info)?;
    let (width, height) = (info.width() as usize, info.height() as usize);
    let stride = usize::try_from(frame.plane_stride()[0]).map_err(|_| anyhow!("a frame stored bottom up"))?;
    let mut data = Vec::with_capacity(width * height * 4);
    for row in frame.plane_data(0)?.chunks(stride).take(height) {
        data.extend_from_slice(row.get(..width * 4).context("a frame shorter than its size says")?);
    }
    Ok((data, width, height))
}

/// What: when a frame is shown, counted from the start of the stream, in ms. Why stream time: after a seek it
/// stays the video's own time, which is what the readers of a video are given. [Claude Sonnet 5.5, 2026-12-18]
pub(crate) fn stream_ms(sample: &gst::Sample) -> Option<f64> {
    let segment = sample.segment()?.downcast_ref::<gst::ClockTime>()?;
    let t = segment.to_stream_time(sample.buffer()?.pts()?)?;
    Some(t.nseconds() as f64 / 1_000_000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Breaks if a decoder that loses frames is chosen before the ones that do not. Says nothing on a system without it.
    /// [Claude Opus 5.6, 2026-12-23]
    #[test]
    fn a_decoder_that_loses_frames_comes_last() {
        init().unwrap();
        let sound = ["avdec_h264", "avdec_h265"].map(|name| gst::ElementFactory::find(name).map(|decoder| decoder.rank()));
        for losing in LOSING.iter().filter_map(|name| gst::ElementFactory::find(name)) {
            for sound in sound.iter().flatten() {
                assert!(losing.rank() < *sound, "{} comes first", losing.name());
            }
        }
    }

    /// Breaks if GStreamer cannot be started twice (the app and a test both ask) or says nothing when a part lacks.
    #[test]
    fn gstreamer_starts_and_has_what_is_needed() {
        init().unwrap();
        init().unwrap();
        check().unwrap();
    }
}
